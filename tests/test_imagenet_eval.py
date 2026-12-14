"""CPU-only checks for ImageNet evaluation, including a simulated four-rank tail."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from lookwhere import imagenet_eval as evaluation


CPU = SimpleNamespace(rank=0, world_size=1, device=torch.device("cpu"))


def _batch(start, n=50_000):
    rows = torch.arange(start, start + 8)
    valid = rows < n
    rows[~valid] = -1
    labels = torch.tensor([0, 4, 5])[rows % 3].masked_fill(~valid, -1)
    images = rows.float().view(8, 1, 1, 1).expand(8, 3, 518, 518)
    return images, labels, rows, valid


class _Model(nn.Module):
    """Encode row IDs as pixels to check that prefixes, logits and masks stay paired."""

    temperature = .7
    logit_offset = 3.

    def __init__(self):
        super().__init__()
        self.selector = nn.Linear(1, 1).eval()
        self.extractor = nn.Module()
        self.extractor.head = nn.Identity()
        self.dense_calls = 0
        self.calls = []
        self.refreshes = 0

    def refresh_betas(self):
        self.betas = (.5, 1.)
        self.refreshes += 1

    def select(self, images):
        assert not torch.is_grad_enabled() and not self.training and self.refreshes
        rows = images[:, 0, 0, 0]
        # Row 0 falls back to site 7. Only row 9 exceeds the 128-site bucket.
        logits = torch.full((8, 1369), -1000.)
        logits[rows > 0, :3] = 1000.
        logits[rows == 9, :180] = 1000.
        logits[rows == 0, 7] = -900.
        logits[rows < 0] = torch.nan
        return rows[:, None], logits

    def dense_cls(self, images, prefix):
        self.dense_calls += 1
        return self._scores(images, prefix)

    def classify(self, images, prefix, ids, mask):
        assert mask[:, 0].all() and not ids[~mask].any()
        self.calls.append((ids, mask))
        return self._scores(images, prefix)

    @staticmethod
    def _scores(images, prefix):
        assert torch.equal(prefix[:, 0], images[:, 0, 0, 0])
        scores = torch.zeros(8, 1000)
        scores[:, :5] = torch.arange(5., 0., -1.)
        scores[prefix[:, 0] < 0] = torch.nan
        return scores


def test_dense_smoke_metrics_limit_and_training_state():
    model = _Model()
    before = torch.random.get_rng_state()

    def stream():
        torch.rand(1)  # Simulate loader initialization.
        yield _batch(0)
        yield _batch(8, 12)
        pytest.fail("Smoke evaluation consumed more than two batches")

    stats = evaluation.evaluate(model, stream(), CPU, dense=True, smoke=True)
    assert model.training and not model.selector.training and model.refreshes == 1
    assert torch.equal(before, torch.random.get_rng_state())
    assert stats["images"] == 12 and stats["batches"] == 2
    assert stats["correct"] == 4 and stats["correct5"] == 8
    assert stats["top1_pct"] == pytest.approx(100 / 3) and stats["top5_pct"] == pytest.approx(200 / 3)
    scores = torch.zeros(1000)
    scores[:5] = torch.arange(5., 0., -1.)
    assert stats["ce"] == pytest.approx(float(scores.logsumexp(0) - 2))
    assert stats["seconds"] > 0 and stats["images_per_second"] == 12 / stats["seconds"]
    assert stats["mean_k"] == stats["mean_capacity"] == 1369
    assert not any(key.startswith("disjoint_") for key in stats)
    assert stats["fallback"] == stats["sparsity_pct"] == 0
    assert model.dense_calls == 2 and not model.calls


def test_native_stream_is_keyed_by_seed_and_full_validation_id():
    model = _Model()
    model.refresh_betas()
    rows = torch.tensor([49_999, 0, 2, 3, 4, 5, 6, 7])
    valid = torch.ones(8, dtype=torch.bool)
    logits = torch.linspace(-2, 2, 1369).repeat(8, 1)
    ids, mask, forced = evaluation._native(logits, rows, valid, model, 42, CPU)
    rng = torch.Generator().manual_seed(42 * 50_000 + 49_999)
    for i, grid in enumerate((6, 18, 37)):
        z = F.adaptive_avg_pool2d(logits[0].view(1, 1, 37, 37), grid)
        if i:
            z -= model.betas[i - 1] * (1 - F.interpolate(chosen, size=grid, mode="nearest"))
        chosen = torch.bernoulli((z / model.temperature).sigmoid(), generator=rng)
    assert torch.equal(ids[0, mask[0]], chosen.flatten().nonzero().flatten())
    assert not forced.any()
    reverse = evaluation._native(logits.flip(0), rows.flip(0), valid, model, 42, CPU)
    for first, second in zip((ids, mask, forced), reverse, strict=True):
        assert torch.equal(first, second.flip(0))


def test_four_ranks_share_width_and_include_empty_tail_ranks(monkeypatch):
    # Two steps, with the same 16 valid and 16 masked final slots as 50,000 rows.
    monkeypatch.setattr(evaluation, "_IMAGES", 48)
    barrier, parts = Barrier(4, timeout=10), []

    def reduce_sum(value):
        parts.append(value)
        barrier.wait()
        total = torch.stack(parts).sum(0)
        if barrier.wait() == 0:
            parts.clear()
        barrier.wait()
        return total

    monkeypatch.setattr(evaluation, "all_reduce_sum", reduce_sum)
    models = [_Model() for _ in range(4)]
    overlap = torch.zeros(48, dtype=torch.bool)
    overlap[[0, 9, 34]] = True  # Exclude the fallback, the widest sample and one tail image.

    def rank_eval(rank):
        ctx = SimpleNamespace(rank=rank, world_size=4, device=CPU.device)
        loader = [_batch(base + rank * 8, 48) for base in (0, 32)]
        return evaluation.evaluate(models[rank], loader, ctx, dense=False, overlap=overlap)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(rank_eval, range(4)))
    assert all(row == results[0] for row in results)
    stats = results[0]
    assert (stats["images"], stats["correct"], stats["correct5"]) == (48, 16, 32)
    assert stats["fallback"] == 1 and models[0].calls[0][0][0, 0] == 7
    assert stats["mean_k"] == (1 + 180 + 46 * 3) / 48
    assert stats["sparsity_pct"] == pytest.approx(100 * (1 - stats["mean_k"] / 1369))
    assert stats["mean_capacity"] == (32 * 256 + 16 * 128) / 48
    assert stats["disjoint_images"] == 45
    assert stats["disjoint_top1_pct"] == pytest.approx(100 * 14 / 45)
    assert stats["disjoint_top5_pct"] == pytest.approx(100 * 29 / 45)
    assert stats["disjoint_sparsity_pct"] == pytest.approx(100 * (1 - 3 / 1369))
    assert stats["disjoint_ce"] == pytest.approx(stats["ce"] + 2 - 85 / 45)
    for model in models:
        assert [ids.shape for ids, _ in model.calls] == [(8, 256), (8, 128)]


def test_single_batch_smoke_and_reject_incomplete_or_duplicate_rows():
    import imagenet_eval as direct

    model = _Model()
    data = _batch(49_992)
    result = direct.evaluate(model, [data], CPU, dense=False, smoke=True)
    assert result["images"] == 8 and result["batches"] == 1
    with pytest.raises(ValueError, match="Missing or duplicate"):
        evaluation.evaluate(model, [data], CPU, dense=True)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        evaluation.evaluate(model, [data, data], CPU, dense=False, smoke=True)
    assert model.training and not model.selector.training


def test_rejects_corrupt_valid_rows_and_restores_mode():
    model = _Model()
    data = _batch(0)
    data[1][5] = 1000
    with pytest.raises(ValueError, match="validation batch"):
        evaluation.evaluate(model, [data], CPU, dense=True, smoke=True)
    data = _batch(0)
    data[0][4, 0, 0, 0] = -1  # Model produces NaN, but this is a valid slot.
    with pytest.raises(ValueError, match="selector logits"):
        evaluation.evaluate(model, [data], CPU, dense=False, smoke=True)
    with pytest.raises(ValueError, match="validation scores"):
        evaluation.evaluate(model, [data], CPU, dense=True, smoke=True)
    assert model.training and not model.selector.training


def test_overlap_mask_validation_and_agreement(monkeypatch):
    model = _Model()
    for mask in (torch.zeros(50_000), torch.zeros(49_999, dtype=torch.bool),
                 torch.zeros(50_000, dtype=torch.bool, device="meta")):
        with pytest.raises(ValueError, match="CPU bool"):
            evaluation.evaluate(model, [_batch(0)], CPU, dense=True, smoke=True, overlap=mask)
    assert model.dense_calls == 0
    mask = torch.zeros(50_000, dtype=torch.bool)
    mask[:8] = True
    with pytest.raises(ValueError, match="No disjoint"):
        evaluation.evaluate(model, [_batch(0)], CPU, dense=True, smoke=True, overlap=mask)
    ctx = SimpleNamespace(rank=0, world_size=2, device=CPU.device)
    monkeypatch.setattr(evaluation, "all_reduce_sum", lambda x: torch.ones_like(x))
    with pytest.raises(ValueError, match="masks differ"):
        evaluation.evaluate(model, [_batch(0)], ctx, dense=True, smoke=True, overlap=mask)
