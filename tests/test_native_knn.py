"""Exact-label diagnostics and static native scoring, exercised on CPU."""

from contextlib import contextmanager
import math

import pytest
import torch
import torch.nn.functional as F

from lookwhere import native_knn
from lookwhere.transfer_scores import score_transfer


def _inputs(task):
    rng = torch.Generator().manual_seed(73)
    if task == "hr":
        features = torch.randn(29, 17, generator=rng)
        labels = F.one_hot(torch.arange(29) % 7, 1000).bool()
        labels[::3, 631] = True
        return features, labels, 0
    features = torch.randn(11, 10, 17, generator=rng)
    labels = torch.randint(0, 11, (11, 10), generator=rng)
    labels.flatten()[::7] = -1
    labels[8] = -1
    features[labels == -1] = torch.nan
    return features, labels, 7


def _dense(task, x, y, train):
    if task == "hr":
        unit = F.normalize(x.float())
        scores = unit @ unit.T
        scores.fill_diagonal_(-torch.inf)
        votes = y[scores.topk(3).indices].sum(1)
    else:
        keep = y[:train] >= 0
        bank = F.normalize(x[:train][keep].float())
        queries = F.normalize(x[train:][y[train:] >= 0].float())
        keys = (queries @ bank.T).topk(20).indices
        votes = F.one_hot(y[:train][keep][keys], num_classes=150).sum(1)
    return votes.argmax(1)


@pytest.mark.parametrize("task", ["hr", "ade"])
@pytest.mark.parametrize("q,b", [(1, 3), (7, 22), (64, 128)])
def test_predictions_match_independent_dense_and_reference(task, q, b):
    x, y, train = _inputs(task)
    before = x.clone()
    expected = _dense(task, x, y, train)
    recorded = []
    for device in (None, torch.device("cpu")):
        pred, rows = {}, {}
        result = score_transfer(task, x, y, train, device=device, predictions=pred, per_image=rows,
                                query_chunk_size=q, bank_chunk_size=b)
        assert set(pred) == {"labels"} and set(rows) == {"correct", "queries"}
        assert pred["labels"].device.type == "cpu" and pred["labels"].dtype == torch.long
        assert torch.equal(pred["labels"], expected)
        assert len(expected) == result["queries"] == int(rows["queries"].sum())
        assert result["correct"] == int(rows["correct"].sum())
        if task == "ade":
            assert rows["queries"][1] == rows["correct"][1] == 0
        recorded.append((result, {k: v.tolist() for k, v in rows.items()}))
    assert recorded[0] == recorded[1]
    torch.testing.assert_close(x, before, equal_nan=True)


@pytest.mark.parametrize("task", ["hr", "ade"])
def test_fp32_static_matmul_and_profile_scope(task, monkeypatch):
    x, y, train = _inputs(task)
    x = x.bfloat16()
    expected = _dense(task, x, y, train)
    q, b = 6, 13
    blocks = math.ceil((train*10 if train else len(x)) / b)
    events = []
    original, original_vote = torch.Tensor.__matmul__, native_knn._vote

    @contextmanager
    def step(i):
        events.append(("enter", i))
        yield
        events.append(("exit", i))

    def matmul(left, right):
        result = original(left, right)
        assert left.dtype == right.dtype == result.dtype == torch.float32
        assert result.shape == (q, b)
        events.append("search")
        return result

    def vote(*args):
        events.append("vote")
        return original_vote(*args)

    monkeypatch.setattr(torch.Tensor, "__matmul__", matmul)
    monkeypatch.setattr(native_knn, "_vote", vote)
    pred = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        score_transfer(task, x, y, train, predictions=pred, device="cpu", step_context=step,
                       query_chunk_size=q, bank_chunk_size=b)
    assert torch.equal(pred["labels"], expected)
    wanted = []
    for i in range(math.ceil(len(expected) / q)):
        wanted.extend([("enter", i), *(["search"] * blocks), "vote", ("exit", i)])
    assert events == wanted


@pytest.mark.parametrize("device", [None, "cpu"])
def test_hr_tied_neighbors_still_exclude_self_and_break_vote_ties(device):
    y = F.one_hot(torch.tensor([13, 2, 9, 7]), 1000).bool()
    pred = {}
    score_transfer("hr", torch.zeros(4, 3), y, 0, device=device, predictions=pred,
                   query_chunk_size=3, bank_chunk_size=3)
    assert pred["labels"].tolist() == [2, 7, 2, 2]
    y[:3, 999] = True
    score_transfer("hr", torch.zeros(4, 3), y, 0, device=device, predictions=pred)
    assert pred["labels"].tolist() == [999]*4


@pytest.mark.parametrize("device", [None, "cpu"])
def test_negative_similarities_beat_ignored_keys_and_padding(device):
    x = torch.ones(7, 10, 4)
    y = torch.full((7, 10), -1, dtype=torch.long)
    x[2:4] = -1
    x[0] = torch.nan
    y[2], y[3] = 149, 5
    y[4, 9], y[6, 1:3] = 149, 5
    pred, rows = {}, {}
    result = score_transfer("ade", x, y, 4, predictions=pred, per_image=rows,
                            device=device, query_chunk_size=2, bank_chunk_size=13)
    assert result["keys"] == 20 and pred["labels"].tolist() == [5, 5, 5]
    assert rows["queries"].tolist() == [1, 0, 2]
    assert rows["correct"].tolist() == [0, 0, 2]


def test_default_native_blocks_and_single_prediction_return(monkeypatch):
    x = torch.randn(1692, 10, 8, generator=torch.Generator().manual_seed(17))
    y = torch.zeros(1692, 10, dtype=torch.long)
    seen, copies = [], []
    original, cpu = torch.Tensor.__matmul__, torch.Tensor.cpu

    def matmul(left, right):
        seen.append((len(left), right.size(1)))
        return original(left, right)

    def host(tensor, *args, **kwargs):
        copies.append(tuple(tensor.shape))
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "__matmul__", matmul)
    monkeypatch.setattr(torch.Tensor, "cpu", host)
    result = score_transfer("ade", x, y, 1640, device="cpu")
    assert result["correct"] == 520
    assert seen == [(512, 16384)] * 4 and copies == [(520,)]


@pytest.mark.parametrize("kwargs,exception", [
    ({"query_chunk_size": False}, ValueError), ({"bank_chunk_size": 1.5}, ValueError),
    ({"query_chunk_size": 0}, ValueError), ({"bank_chunk_size": -1}, ValueError),
    ({"predictions": []}, TypeError), ({"step_context": True}, TypeError),
])
def test_options_checked_before_transfer(kwargs, exception):
    with pytest.raises(exception):
        score_transfer("hr", *_inputs("hr"), device="cpu", **kwargs)


def test_native_validates_cpu_inputs_before_scoring():
    x, y, train = _inputs("ade")
    x[0, 1] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        score_transfer("ade", x, y, train, device="cpu")
    y[:train] = -1
    with pytest.raises(ValueError, match="eligible"):
        score_transfer("ade", x, y, train, device="cpu")
