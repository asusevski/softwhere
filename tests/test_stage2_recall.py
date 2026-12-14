"""Offline checks for the Stage 2 ADE semantic-component diagnostic."""

import hashlib

import numpy as np
from PIL import Image
import pytest
import torch

from device_utils import DistributedContext
import stage2_recall as recall
from stage2_model import Stage2Model
from ablation_features import _select
from test_ablation_features import weights  # noqa: F401


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batches = []

    def selector(self, images, *, fp32_resize):
        assert fp32_resize and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
        assert images.shape[1:] == (3, 518, 518)
        self.batches.append(len(images))
        control = images.new_ones(len(images), 1369)
        control[:, 20 * 37 + 3] = 10
        return {"selector_map": control, "patch_tokens": images[:, :, 0, 0]}

    def maps(self, tokens, resolution):
        assert resolution == 37
        maps = tokens.new_ones(len(tokens), 4, 1369)
        maps[:, 0, 20 * 37 + 2] = 20
        maps[:, 0, 20 * 37] = 15  # Two hits on the same region count once.
        maps[:, 1, 20 * 37 + 3] = 20  # Suppressed across maps by the first pick.
        maps[:, 1, 26 * 37 + 8] = 10
        maps[:, 2, 30 * 37 + 8] = 10
        return maps


def _pair(root, index, labels):
    name = f"ADE_val_{index:08}"
    for folder in ("images", "annotations"):
        (root / folder / "validation").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (518, 518)).save(root / "images/validation" / f"{name}.jpg")
    raw = labels.repeat(14, axis=0).repeat(14, axis=1)
    Image.fromarray(raw).save(root / "annotations/validation" / f"{name}.png")


@pytest.fixture
def split(tmp_path, monkeypatch):
    monkeypatch.setattr(recall, "_VAL_IMAGES", 5)
    for index, n in [(5, 5), (4, 0), (2, 4), (3, 2), (1, 3)]:
        labels = np.zeros((37, 37), dtype=np.uint8)
        for row, col, value in [(20, 0, 1), (20, 3, 2), (26, 8, 1), (30, 8, 2), (33, 5, 1)][:n]:
            labels[row, col:col + 3] = value
        _pair(tmp_path, index, labels)
    return tmp_path


def _ctx(rank=0, world=1):
    return DistributedContext(world > 1, rank, rank, world, None, torch.device("cpu"))


def test_matched_counts_padding_macro_and_epoch_repeat(split):
    model = _Model().eval()
    state = torch.get_rng_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = recall.evaluate_recall(model, _ctx(), split, 3, 0)
    assert torch.equal(torch.get_rng_state(), state)
    assert model.batches == [3, 3]
    assert result["totals"] == [3, 4, 0, 0, 5]
    assert result["hits"] == [2, 3, 0, 0, 3]
    assert result["nms_hits"] == [1, 1, 0, 0, 1]
    assert result["eligible_images"] == 3
    assert result["macro_recall_pct"] == pytest.approx(100 * (2/3 + 3/4 + 3/5) / 3)
    assert result["nms_macro_recall_pct"] == pytest.approx(100 * (1/3 + 1/4 + 1/5) / 3)
    ids = "\n".join(f"validation/ADE_val_{i:08}.jpg" for i in range(1, 6))
    assert result["sha256"] == hashlib.sha256(ids.encode()).hexdigest()
    assert recall.evaluate_recall(model, _ctx(), split, 2, 1) == result


def test_four_shards_sum_once_without_padding_duplicates(split, monkeypatch):
    model = _Model().eval()
    shards = []

    def capture(local):
        shards.append(local)
        return shards[0]  # The first, single-rank call supplies the known full sum.

    monkeypatch.setattr(recall, "all_reduce_sum", capture)
    expected = recall.evaluate_recall(model, _ctx(), split, 5, 0)
    for rank in range(4):
        result = recall.evaluate_recall(model, _ctx(rank, 4), split, 2, 0)
        assert result == (expected if rank == 0 else None)
    assert model.batches == [5, 2, 2, 2, 2]
    total = torch.stack(shards[1:]).sum(0)
    assert torch.equal(total, shards[0])
    monkeypatch.setattr(recall, "all_reduce_sum", lambda _: total * 2)
    with pytest.raises(RuntimeError, match="exactly once"):
        recall.evaluate_recall(model, _ctx(0, 4), split, 2, 0)


def test_four_connected_nonvoid_inclusive_bounds_and_pair_integrity(tmp_path, monkeypatch):
    grid = np.zeros((37, 37), dtype=np.uint8)
    grid[0, :3] = grid[1, 3:6] = 1  # Same class, diagonal contact only.
    grid[3:8, :5] = 150
    grid[10, :26] = 2
    grid[11, :2] = 3
    _pair(tmp_path, 1, grid)
    with pytest.raises(ValueError, match="2000 paired"):
        recall._Validation(tmp_path)
    monkeypatch.setattr(recall, "_VAL_IMAGES", 1)
    _, _, comps = recall._Validation(tmp_path)[0]
    assert sorted(map(len, comps)) == [3, 3, 25]
    mask = next((tmp_path / "annotations/validation").glob("*.png"))
    mask.rename(mask.with_name("another.png"))
    with pytest.raises(ValueError, match="paired"):
        recall._Validation(tmp_path)


def test_rejects_training_and_nonfinite_scores(split, monkeypatch):
    model = _Model()
    with pytest.raises(ValueError, match="eval model"):
        recall.evaluate_recall(model, _ctx(), split, 5, 0)
    monkeypatch.setattr(model, "maps", lambda x, r: torch.full((len(x), 4, 1369), float("nan")))
    with pytest.raises(ValueError, match="Nonfinite"):
        recall.evaluate_recall(model.eval(), _ctx(), split, 5, 0)


@torch.no_grad()
def test_real_stage2_selector_matches_coverage_nms(weights):
    model = Stage2Model(*weights, num_classes=10).eval()
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(42))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = recall._selections(model, images, 72)
    selected = model.selector(images, fp32_resize=True)
    maps = model.maps(selected["patch_tokens"], 37)
    for picks, policy in zip(actual, (maps, selected["selector_map"][:, None]), strict=True):
        expected, _ = _select(policy, 72)
        assert torch.equal(torch.tensor(picks).sort(1).values, expected[1])
