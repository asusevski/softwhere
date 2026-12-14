"""CPU checks for the untimed ADE spatial pass and shared transfer selections."""

import json

import pytest
import torch

from patch_selection import select_per_map_nms_batched
import sparsity_spatial as spatial
from stage2_model import Stage2Model
import stage2_recall as recall
from stage2_transfer import Stage2Transfer, grid_ids
from test_ablation_features import weights  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401
from test_stage2_transfer import source


LABELS = ("f42", "b42", "b43", "f43")
METHODS = ("lookwhere", "lookwhere_nms", "grid", *(f"{name}_d2" for name in LABELS))


@pytest.mark.parametrize("k", [16, 72, 128])
@pytest.mark.parametrize("mode", ["host", "native", "compiled"])
@torch.no_grad()
def test_transfer_ids_and_recall_match_without_extraction(weights, tmp_path, split, monkeypatch, k, mode):
    checkpoint, _, device = weights
    sources = {name: tmp_path / name for name in reversed(LABELS)}
    for folder in sources.values():
        source(folder, checkpoint)

    def compile_spy(fn, **options):
        assert options["fullgraph"] is True and options["dynamic"] is False
        return fn

    monkeypatch.setattr(torch, "compile", compile_spy)
    model = Stage2Transfer(checkpoint, sources, device, (2,), native_nms=mode != "host",
                           compile_nms=mode == "compiled")
    inputs = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(25))
    captured = []
    model.model.extractor.register_forward_pre_hook(lambda _, args: captured.append(args[2].clone()))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(inputs, torch.zeros(2, 10, dtype=torch.long), (k,))
    assert len(captured) == 7
    model.model.extractor.register_forward_pre_hook(lambda *_: pytest.fail("spatial pass invoked extractor"))
    batches = []
    model.model.selector.register_forward_pre_hook(lambda _, args: batches.append(len(args[0])))
    ids, maps = model.spatial_selections(inputs, k)
    for name, expected in zip(model.methods, captured, strict=True):
        assert torch.equal(ids[name], expected)
    for label in LABELS:
        assert torch.equal(ids[f"{label}_d2"], select_per_map_nms_batched(maps[label], k, 37))

    scores, counts = spatial.evaluate_spatial(model, _ctx(), split, 3, 0, k)
    assert batches == [2, 3, 3]  # The last real-image batch has two rows plus one blank.
    assert set(scores) == set(counts) == {f"{name}_k{k}" for name in METHODS}
    json.dumps([scores, counts], allow_nan=False)
    if mode == "compiled":
        # Two batch shapes, three signatures each. The four learned heads share a graph.
        stats = model.compiled_nms.counters()
        assert (stats["specializations"], stats["calls"]) == (6, 24)
    reference = Stage2Model(*weights, num_classes=10, k=k).eval()
    reference.head = model.heads[0]
    reference.fresh_head = True  # Enable the existing pre-NMS reference diagnostics.
    expected = recall.evaluate_recall(reference, _ctx(), split, 3, 0, k=k)
    key = f"{model.labels[0]}_d2_k{k}"
    assert counts[key]["spatial_hits"] == expected["hits"]
    assert counts[key]["spatial_totals"] == expected["totals"]
    assert counts[f"lookwhere_nms_k{k}"]["spatial_hits"] == expected["nms_hits"]
    assert scores[key]["spatial_crowded_recall_pct"] == 0.0
    for field in ("mean_pairwise_jaccard", "peak_collision_fraction", "mean_normalized_entropy"):
        assert scores[key][f"spatial_{field}"] == expected[field]
        assert f"spatial_{field}" not in scores[f"grid_k{k}"]
    model.heads[0].sr_refine[-1].bias[0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        model.spatial_selections(inputs, k)


class _Rows:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        total, hits = [(0, 0), (3, 3), (6, 2), (7, 4), (0, 0)][i % 5] if i < self.n else (0, 0)
        # Each covered component contains two teacher picks, but earns only one hit.
        regions = [set(range(4 * j, 4 * j + 3)) for j in range(hits)]
        regions.extend(set(range(400 + 4 * j, 403 + 4 * j)) for j in range(total - hits))
        return torch.tensor(float(total)), i, regions


class _Policies:
    training = False
    methods = METHODS

    def __init__(self):
        self.batches = []

    def spatial_selections(self, images, k):
        assert k == 16 and not torch.is_grad_enabled()
        self.batches.append(len(images))
        teacher = torch.arange(0, 32, 2).repeat(len(images), 1)
        grid = grid_ids(k).repeat(len(images), 1)
        ids = dict(lookwhere=torch.arange(k).repeat(len(images), 1), lookwhere_nms=teacher, grid=grid)
        maps = {}
        # The two real zero-component rows have identical maps. All other
        # images have disjoint top-four sites and distinct peaks.
        scores = torch.zeros(len(images), 4, 37**2)
        for i in range(4):
            scores[:, i, 4*i:4*i+4] = images[:, None]
        for name in LABELS:
            ids[f"{name}_d2"] = teacher if name.startswith("f") else grid
            maps[name] = scores if name.startswith("f") else torch.zeros_like(scores)
        return ids, maps


@pytest.mark.parametrize("name", ["lookwhere_nms", "b43_d2"])
def test_d2_exhaustion_is_impossible(name):
    with torch.no_grad():
        ids, maps = _Policies().spatial_selections(torch.ones(2), 16)
    ids[name] = ids["lookwhere"]
    with pytest.raises(ValueError, match="spacing violation"):
        list(spatial._batch_rows(ids, maps, [[], []], 2, 16))


def test_full_split_pooled_crowded_overlap_and_collapse(monkeypatch):
    monkeypatch.setattr(recall, "_Validation", lambda _: _Rows(2000))
    model = _Policies()
    scores, counts = spatial.evaluate_spatial(model, _ctx(), None, 32, 0, 16)
    assert model.batches == [32] * 63
    row = scores["f42_d2_k16"]
    assert row["spatial_images"] == 2000 and row["spatial_eligible_images"] == 1200
    assert row["spatial_components"] == 16 * 400 and row["spatial_hits"] == 9 * 400
    assert row["spatial_recall_pct"] == pytest.approx(100 * 9 / 16)
    assert row["spatial_crowded_images"] == 800
    assert row["spatial_crowded_recall_pct"] == pytest.approx(100 * 6 / 13)
    assert row["spatial_teacher_overlap_pct"] == 100 and row["spatial_grid_overlap_pct"] == 0
    assert row["spatial_spacing_violation_pct"] == 0
    assert row["spatial_mean_pairwise_jaccard"] == row["spatial_peak_collision_fraction"] == 0.4
    assert scores["b42_d2_k16"]["spatial_mean_pairwise_jaccard"] == 1
    assert scores["b43_d2_k16"]["spatial_grid_overlap_pct"] == 100
    assert scores["lookwhere_k16"]["spatial_teacher_overlap_pct"] == 50
    assert scores["lookwhere_k16"]["spatial_spacing_violation_pct"] == 100 * 15 / 16
    assert counts["f43_d2_k16"]["spatial_hits"] == [0, 3, 2, 4, 0] * 400
    assert counts["f43_d2_k16"]["spatial_peak_collision"] == [1, 0, 0, 0, 1] * 400
    for fields in counts.values():
        assert fields["spatial_totals"] == [0, 3, 6, 7, 0] * 400
        assert all(len(values) == 2000 for values in fields.values())


def test_four_shards_with_blank_tail_and_one_owner_per_row(monkeypatch):
    monkeypatch.setattr(recall, "_VAL_IMAGES", 5)
    monkeypatch.setattr(recall, "_Validation", lambda _: _Rows(5))
    model = _Policies()
    contributions = []

    def gather(rows):
        contributions.append(rows)
        return contributions[0]

    monkeypatch.setattr(spatial, "all_reduce_sum", gather)
    expected = spatial.evaluate_spatial(model, _ctx(), None, 5, 0, 16)
    for rank in range(4):
        actual = spatial.evaluate_spatial(model, _ctx(rank, 4), None, 1, 0, 16)
        assert actual == (expected if rank == 0 else None)
    assert model.batches == [5] + [1] * 8
    assert torch.equal(torch.stack(contributions[1:]).sum(0), contributions[0])
    for owners in (0, 2):
        monkeypatch.setattr(spatial, "all_reduce_sum", lambda rows: rows * owners)
        with pytest.raises(RuntimeError, match="exactly once"):
            spatial.evaluate_spatial(model, _ctx(), None, 5, 0, 16)


def test_reject_wrong_budget_policies_split_and_duplicate_ids(monkeypatch):
    model = _Policies()
    for k in (True, 0, 32):
        with pytest.raises(ValueError, match="16, 72 or 128"):
            spatial.evaluate_spatial(model, _ctx(), None, 1, 0, k)
    model.methods = METHODS[:-1]
    with pytest.raises(ValueError, match="seven"):
        spatial.evaluate_spatial(model, _ctx(), None, 1, 0, 16)
    model.methods = METHODS
    monkeypatch.setattr(recall, "_Validation", lambda _: _Rows(5))
    with pytest.raises(ValueError, match="full ADE"):
        spatial.evaluate_spatial(model, _ctx(), None, 1, 0, 16)
    monkeypatch.setattr(recall, "_VAL_IMAGES", 5)
    with torch.no_grad():
        ids, maps = model.spatial_selections(torch.zeros(5), 16)
    ids["lookwhere"].zero_()
    monkeypatch.setattr(model, "spatial_selections", lambda *args: (ids, maps))
    with pytest.raises(ValueError, match="unique"):
        spatial.evaluate_spatial(model, _ctx(), None, 5, 0, 16)


def test_reordered_rows_fail_even_with_one_owner_each(monkeypatch):
    class Reordered(_Rows):
        def __getitem__(self, index):
            return super().__getitem__(4 - index)

    monkeypatch.setattr(recall, "_VAL_IMAGES", 5)
    monkeypatch.setattr(recall, "_Validation", lambda _: Reordered(5))
    with pytest.raises(ValueError, match="unshuffled"):
        spatial.evaluate_spatial(_Policies(), _ctx(), None, 5, 0, 16)
