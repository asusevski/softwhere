"""CPU checks of deterministic transfer search, including the untimed boundary column."""

from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

from lookwhere import native_knn
from lookwhere.transfer_scores import score_transfer


def _dense(task, features, labels, train):
    """Independent oracle. Stable sorting preserves original row order on ties."""
    if task == "hr":
        keys = queries = features.float()
        k, eligible = 3, len(keys) - 1
    else:
        keys = features[:train].flatten(0, 1).float()
        queries = features[train:][labels[train:] != -1].float()
        labels = labels[:train].flatten()
        k, eligible = 20, int((labels != -1).sum())
    scores = F.normalize(queries) @ F.normalize(keys).T
    if task == "hr":
        scores.fill_diagonal_(-torch.inf)
    else:
        scores[:, labels == -1] = -torch.inf
    ids = scores.argsort(dim=1, descending=True, stable=True)[:, :min(k + 1, eligible)]
    votes = labels[ids[:, :k]]
    if task == "ade":
        votes = F.one_hot(votes, 150)
    return votes.long().sum(1).argmax(1), ids, scores.gather(1, ids)


def _check(task, x, y, train, q, b, device="cpu"):
    expected, ids, scores = _dense(task, x, y, train)
    options = dict(device=device, deterministic=True, query_chunk_size=q, bank_chunk_size=b)
    timed, observed, evidence, rows = {}, {}, {}, {}
    result = score_transfer(task, x, y, train, predictions=timed, **options)
    diagnostic = score_transfer(task, x, y, train, predictions=observed, diagnostics=evidence,
                                per_image=rows, **options)
    assert result == diagnostic
    assert timed.keys() == observed.keys() == {"labels"}
    assert evidence.keys() == {"ids", "scores"}
    for tensor, target in ((timed["labels"], expected), (observed["labels"], expected),
                           (evidence["ids"], ids), (evidence["scores"], scores)):
        assert tensor.device.type == "cpu" and tensor.dtype == target.dtype
        assert torch.equal(tensor, target)
    return timed["labels"], evidence, rows


@pytest.mark.parametrize("q,b", [(1, 1), (3, 2), (4, 5), (7, 8), (30, 30)])
@pytest.mark.parametrize("zero", [True, False])
def test_hr_ties_exclude_self_including_when_absent_from_shortlist(q, b, zero):
    x = torch.full((11, 4), 0.0 if zero else 1.0, dtype=torch.bfloat16)
    y = F.one_hot(torch.tensor([17, 7, 17, 7, 3, 3, 3, 3, 3, 3, 3]), 1000).bool()
    pred, evidence, _ = _check("hr", x, y, 0, q, b)
    assert pred.tolist() == [7, 17, 7] + [17] * 8
    assert evidence["ids"][0].tolist() == [1, 2, 3, 4]
    assert evidence["ids"][-1].tolist() == [0, 1, 2, 3]


def test_hr_minimum_bank_multihot_vote_and_no_extra_column():
    x = torch.eye(4)
    y = F.one_hot(torch.tensor([13, 2, 9, 7]), 1000).bool()
    y[:2, 999] = True
    pred, evidence, _ = _check("hr", x, y, 0, 3, 3, device=None)
    assert pred.tolist() == [2, 7, 999, 999]
    assert evidence["ids"].shape == (4, 3)


@pytest.mark.parametrize("task", ["hr", "ade"])
def test_mixed_tie_groups_keep_global_order_across_chunk_shapes(task):
    # Signed basis vectors give exactly representable scores in {-1, 0, 1}
    # even when the matrix multiplication shape changes.
    rng = torch.Generator().manual_seed(42)
    basis = torch.cat([torch.eye(3), -torch.eye(3), torch.zeros(1, 3)])
    if task == "hr":
        x = basis[torch.randint(7, (53,), generator=rng)]
        y = F.one_hot(torch.randint(17, (53,), generator=rng), 1000).bool()
        y[::5, 900] = True
        train = 0
    else:
        x = basis[torch.randint(7, (13, 10), generator=rng)]
        y = torch.randint(17, (13, 10), generator=rng)
        y.flatten()[::7] = -1
        x[y == -1] = torch.nan
        train = 10
    for q, b in ((8, 13), (5, 32), (64, 128)):
        _check(task, x, y, train, q, b, device=torch.device("cpu"))


@pytest.mark.parametrize("q,b", [(1, 2), (3, 7), (5, 21), (4, 32), (2, 50)])
@pytest.mark.parametrize("eligible", [20, 33])
def test_ade_negative_cutoff_skips_void_blocks_and_padded_tails(q, b, eligible):
    x = torch.full((8, 10, 2), torch.nan)
    y = torch.full((8, 10), -1, dtype=torch.long)
    # Include an entirely void first tile, gaps and a 10-to-10 class tie.
    ids = torch.tensor([i for i in range(11, 50) if i % 7 != 0][:eligible])
    x[:5].flatten(0, 1)[ids] = torch.tensor([-1., 0.])
    y[:5].flatten()[ids[:10]] = 5
    y[:5].flatten()[ids[10:]] = 149
    x[5, 0], x[7, :3] = torch.tensor([1., 0.]), torch.tensor([[0., 0.], [-1., 0.], [0., 1.]])
    y[5, 0], y[7, :3] = 5, 149
    pred, evidence, rows = _check("ade", x, y, 5, q, b)
    assert pred.tolist() == [5] * 4  # The optional 21st key would give class 149 a majority.
    assert torch.equal(evidence["ids"], ids[:21].expand(4, -1))
    assert evidence["scores"][:, 0].tolist() == [-1., 0., 1., 0.]
    assert rows["queries"].tolist() == [1, 0, 3]


@pytest.mark.parametrize("b", [1, 6, 11, 20, 21, 22, 29, 30])
def test_one_ulp_at_ade_cutoff_beats_lower_ids_without_score_changes(b):
    # Norms of [2**-14, 1] and its successor round to 1 in FP32.
    lo = torch.tensor(2.0**-14)
    hi = torch.nextafter(lo, torch.ones_like(lo))
    x = torch.zeros(4, 10, 2)
    keys = x[:3].flatten(0, 1)
    keys[:19, 0] = 1
    keys[19:, 0], keys[19:, 1] = lo, 1
    keys[29, 0] = hi
    x[3, :, 0] = 1
    y = torch.full((4, 10), 5, dtype=torch.long)
    y.flatten()[10:19], y.flatten()[29] = 1, 1
    pred, evidence, _ = _check("ade", x, y, 3, 4, b)
    assert pred.tolist() == [1] * 10
    assert evidence["ids"][0].tolist() == [*range(19), 29, 19]
    assert torch.equal(evidence["scores"][0, -2:], torch.stack([hi, lo]))


def test_timed_search_has_static_fp32_tiles_and_only_one_label_copy(monkeypatch):
    x = torch.zeros(9, 10, 8, dtype=torch.bfloat16)
    y = torch.zeros(9, 10, dtype=torch.long)
    y[-1, 1:] = -1
    copies, shapes, budgets, steps = [], [], [], []
    cpu, matmul, search = torch.Tensor.cpu, torch.Tensor.__matmul__, native_knn._deterministic_topk

    def host(t, *args, **kwargs):
        copies.append(tuple(t.shape))
        return cpu(t, *args, **kwargs)

    def product(left, right):
        values = matmul(left, right)
        assert values.dtype == left.dtype == right.dtype == torch.float32
        shapes.append(tuple(values.shape))
        return values

    def record(query, blocks, k, query_ids):
        budgets.append(k)
        return search(query, blocks, k, query_ids)

    @contextmanager
    def step(i):
        steps.append(i)
        yield

    monkeypatch.setattr(torch.Tensor, "cpu", host)
    monkeypatch.setattr(torch.Tensor, "__matmul__", product)
    monkeypatch.setattr(native_knn, "_deterministic_topk", record)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = score_transfer("ade", x, y, 7, device="cpu", deterministic=True, step_context=step,
                                query_chunk_size=4, bank_chunk_size=32)
    assert result["correct"] == 11
    assert copies == [(11,)] and budgets == [20] * 3
    assert shapes == [(4, 32)] * 9 and steps == [0, 1, 2]


@pytest.mark.parametrize("device", [None, "cpu"])
def test_legacy_default_does_not_call_deterministic_search(monkeypatch, device):
    def unexpected(*args):
        pytest.fail("unexpected deterministic search")

    monkeypatch.setattr(native_knn, "_deterministic_topk", unexpected)
    x = torch.eye(5)
    y = F.one_hot(torch.arange(5), 1000).bool()
    for kwargs in ({}, {"deterministic": False}):
        score_transfer("hr", x, y, 0, device=device, **kwargs)


@pytest.mark.parametrize("kwargs,error", [
    (dict(deterministic=1), TypeError),
    (dict(deterministic=True, diagnostics=[]), TypeError),
    (dict(diagnostics={}), ValueError),
])
def test_diagnostics_options(kwargs, error):
    with pytest.raises(error):
        score_transfer("hr", torch.eye(4), torch.ones(4, 1000, dtype=torch.bool), 0, **kwargs)
