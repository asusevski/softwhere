"""Exercise scheduling, sharding and fail-closed training on tiny CPU fixtures."""
from types import SimpleNamespace
import json

import pytest
import torch

from lookwhere import imagenet_train as it


class Rows:
    epoch = 0

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return index, index % 1000, index


def batches(source, rank, start=0, batch=16, shuffle=True):
    sampler = it.Batches(source, SimpleNamespace(rank=rank, world_size=4), batch, shuffle)
    sampler.start = start
    return list(sampler)


def test_mask_tail_restart_and_reshuffle():
    rows = Rows(64 * 3 + 15)
    rank_batches = [batches(rows, i) for i in range(4)]
    assert [sum(r >= 0 for r in b[-1]) for b in rank_batches] == [15, 0, 0, 0]
    assert sorted(i for b in rank_batches for s in b for i in s if i >= 0) == list(range(len(rows)))
    assert it.Padded(rows)[-1] == (0, 0, 0, False)
    assert it.Padded(rows)[0] == (0, 0, 0, True)
    for rank, ordered in enumerate(rank_batches):
        assert batches(rows, rank, 1) == ordered[1:]
    rows.epoch += 1
    assert batches(rows, 0) != rank_batches[0]
    with pytest.raises(ValueError):
        batches(rows, 0, start=-1)


def test_validation_tail():
    rows = Rows(50_000)
    parts = [batches(rows, i, start=1562, batch=8, shuffle=False)[0] for i in range(4)]
    assert sum(parts, []) == list(range(49_984, 50_000)) + [-1] * 16


def test_guard_identity_and_phases(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(revision=it.REVISION, source_sha256="stale")))
    with pytest.raises(ValueError):
        it.config(tmp_path, "train")
    assert it.STARTS == [0, 300285, 433745, 567205]
    assert [it.phase(i) for i in it.STARTS] == ["dense", "grpo6", "grpo18", "grpo37"]


def test_host_failure_is_collective(monkeypatch):
    ctx = SimpleNamespace(device=torch.device("cpu"))
    assert it.collectively(ctx, lambda: 3) == 3
    with pytest.raises(RuntimeError, match="one rank") as raised:
        it.collectively(ctx, lambda: next(iter([])))
    assert isinstance(raised.value.__cause__, StopIteration)
    monkeypatch.setattr(it, "all_reduce_sum", lambda t: t + 1)
    with pytest.raises(RuntimeError, match="one rank"):
        it.collectively(ctx, lambda: 3)


def test_invalid_loss_fails_on_every_rank(monkeypatch):
    monkeypatch.setattr(it, "update", lambda *a, **kw: dict(loss=torch.tensor(float("nan"))))
    with pytest.raises(FloatingPointError):
        it.run_batch(None, None, [torch.zeros(1)] * 4, SimpleNamespace(device="cpu"), 0)
