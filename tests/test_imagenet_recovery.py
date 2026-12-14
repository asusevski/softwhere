"""Small CPU-only restart and interruption checks for the ImageNet trainer."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from threading import Barrier

import pytest
import torch

from lookwhere import imagenet_recovery as recovery
from lookwhere.device_utils import DistributedContext
from tpu.rank_checkpoint import state_digest


CONFIG = {"seed": 42, "data": {"sha256": "a" * 64}, "stages": (6, 18, 37)}


def _ctx(rank=0, world=1):
    return DistributedContext(world > 1, rank, rank, world, None, torch.device("cpu"))


def _fixture(seed=7):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    model.register_buffer("marker", torch.tensor([0.5], dtype=torch.bfloat16))
    model.temperature, model.logit_offset = 1.0, 3.0
    opts = tuple(torch.optim.AdamW(layer.parameters(), lr=lr, foreach=False)
                 for layer, lr in zip(model, (0.01, 0.02), strict=True))
    return model, opts


def _update(model, opts):
    model.zero_grad(set_to_none=True)
    loss = model(torch.arange(12, dtype=torch.float32).view(4, 3)).square().mean()
    loss.backward()
    for opt in opts:
        opt.step()
    return loss.item()


def _digest(model, opts):
    return state_digest({"model": model.state_dict(), "opts": [o.state_dict() for o in opts]})


def _index(root):
    return json.loads((root / "recovery/latest.json").read_bytes())


def test_exact_resume_next_update_and_portable_dtypes(tmp_path, monkeypatch):
    original = _fixture()
    assert recovery.restore(tmp_path, *original, CONFIG, _ctx()) == 0
    assert not list(tmp_path.iterdir())
    _update(*original)
    original[0].temperature = 0.3
    before = _digest(*original)
    recovery.save(tmp_path, *original, 1, CONFIG, _ctx())
    restored = _fixture(seed=13)
    load = torch.load

    def portable(*args, **kwargs):
        assert kwargs["weights_only"] is True and kwargs["map_location"] == "cpu"
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", portable)
    assert recovery.restore(tmp_path, *restored, dict(reversed(CONFIG.items())), _ctx()) == 1
    assert _digest(*restored) == before
    assert restored[0].marker.dtype == torch.bfloat16
    assert restored[0].temperature == 0.3
    for opt in restored[1]:
        assert all(s["step"].item() == 1 and s["exp_avg"].dtype == torch.float32
                   and s["exp_avg_sq"].device.type == "cpu" for s in opt.state.values())
    assert _update(*original) == _update(*restored)
    assert _digest(*restored) == _digest(*original)


def test_rolling_slots_and_raw_milestones(tmp_path):
    model, opts = _fixture()
    expected = {}
    for step in (1, 300285, 300286, 600000, 700665):
        _update(model, opts)
        model.temperature = 0.3 if step == 700665 else 1.0
        recovery.save(tmp_path, model, opts, step, CONFIG, _ctx())
        if step in (300285, 700665):
            expected["warmup" if step == 300285 else "final"] = state_digest(model.state_dict())
    root = tmp_path / "recovery"
    assert sorted(p.name for p in root.glob("*.pt")) == ["checkpoint-0.pt", "checkpoint-1.pt",
                                                         "final.pt", "warmup.pt"]
    assert {torch.load(p, map_location="cpu", weights_only=True)["completed"]
            for p in root.glob("checkpoint-*.pt")} == {600000, 700665}
    for name, digest in expected.items():
        path = root / f"{name}.pt"
        meta = _index(tmp_path)["milestones"][name]
        assert meta["sha256"] == sha256(path.read_bytes()).hexdigest()
        assert meta["temperature"] == (1.0 if name == "warmup" else 0.3)
        assert meta["logit_offset"] == 3.0
        assert state_digest(torch.load(path, map_location="cpu", weights_only=True)) == digest
    assert recovery.restore(tmp_path, *_fixture(), CONFIG, _ctx()) == 700665
    (root / "warmup.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        recovery.restore(tmp_path, *_fixture(), CONFIG, _ctx())


def test_dense_to_grpo_keeps_extractor_moments_and_starts_selector(tmp_path):
    model, opts = _fixture()
    model[0].requires_grad_(False)
    _update(model, opts)
    assert not opts[0].state and opts[1].state
    recovery.save(tmp_path, model, opts, 300285, CONFIG, _ctx())
    recovery.save(tmp_path, model, opts, 300285, CONFIG, _ctx())
    restored = _fixture(seed=5)
    assert recovery.restore(tmp_path, *restored, CONFIG, _ctx()) == 300285
    model[0].requires_grad_(True)
    assert _update(*restored) == _update(model, opts)
    assert _digest(*restored) == _digest(model, opts)


@pytest.mark.parametrize("step", [-1, 0, True, 1.5, 700666])
def test_invalid_boundary(tmp_path, step):
    with pytest.raises(ValueError, match="update count"):
        recovery.save(tmp_path, *_fixture(), step, CONFIG, _ctx())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", ["data", "type", "dtype", "order", "world"])
def test_incompatible_identity_rejected_before_loading(tmp_path, change):
    recovery.save(tmp_path, *_fixture(), 1, CONFIG, _ctx())
    model, opts = _fixture(seed=13)
    config, ctx = dict(CONFIG), _ctx()
    if change == "data":
        config["data"] = {"sha256": "b" * 64}
    elif change == "type":
        config["seed"] = 42.0
    elif change == "dtype":
        model.double()
    elif change == "order":
        opts = opts[::-1]
    else:
        ctx = _ctx(world=2)
    old = _digest(model, opts)
    with pytest.raises(ValueError, match="protocol"):
        recovery.restore(tmp_path, model, opts, config, ctx)
    assert _digest(model, opts) == old


@pytest.mark.parametrize("target", ["pointer", "payload"])
def test_sha_mismatch_rejected_before_unpickling(tmp_path, monkeypatch, target):
    recovery.save(tmp_path, *_fixture(), 1, CONFIG, _ctx())
    root = tmp_path / "recovery"
    index = _index(tmp_path)
    if target == "pointer":
        index["sha256"] = "0" * 64
        (root / "latest.json").write_text(json.dumps(index))
    else:
        with (root / f"checkpoint-{index['slot']}.pt").open("ab") as stream:
            stream.write(b"bad suffix")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unverified payload loaded"))
    with pytest.raises(ValueError, match="SHA-256"):
        recovery.restore(tmp_path, *_fixture(), CONFIG, _ctx())


def test_failure_before_commit_keeps_previous_update(tmp_path, monkeypatch):
    fit = _fixture()
    _update(*fit)
    recovery.save(tmp_path, *fit, 1, CONFIG, _ctx())
    before, index = _digest(*fit), _index(tmp_path)
    _update(*fit)
    replace = os.replace

    def interrupt(src, dst):
        if dst.name == "latest.json":
            raise OSError("interrupted")
        replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            recovery.save(tmp_path, *fit, 2, CONFIG, _ctx())
    assert _index(tmp_path) == index
    restored = _fixture(seed=11)
    assert recovery.restore(tmp_path, *restored, CONFIG, _ctx()) == 1
    assert _digest(*restored) == before
    recovery.save(tmp_path, *fit, 2, CONFIG, _ctx())
    with pytest.raises(ValueError, match="progress"):
        recovery.save(tmp_path, *restored, 1, CONFIG, _ctx())
    assert recovery.restore(tmp_path, *restored, CONFIG, _ctx()) == 2


@pytest.mark.parametrize("alias", ["directory", "symlink", "hardlink"])
def test_writes_stay_in_generation_directory(tmp_path, alias):
    foreign = tmp_path / "unrelated"
    foreign.mkdir()
    target = foreign / "checkpoint-0.pt"
    target.write_bytes(b"keep me")
    root = tmp_path / "recovery"
    if alias == "directory":
        root.symlink_to(foreign, target_is_directory=True)
    else:
        root.mkdir()
        path = root / target.name
        if alias == "symlink":
            path.symlink_to(target)
        else:
            path.hardlink_to(target)
    with pytest.raises((ValueError, OSError)):
        recovery.save(tmp_path, *_fixture(), 1, CONFIG, _ctx())
    assert target.read_bytes() == b"keep me"


def test_replica_agreement_rank_zero_only_and_write_failure(tmp_path, monkeypatch):
    # In-memory two-rank SUM, with the same collective ordering as the TPU path.
    gate, parts = Barrier(2, timeout=10), []

    def reduce(rows):
        parts.append(rows)
        gate.wait()
        result = torch.stack(parts).sum(0)
        if gate.wait() == 0:
            parts.clear()
        gate.wait()
        return result

    monkeypatch.setattr(recovery, "all_reduce_sum", reduce)
    replicas = [_fixture(), _fixture()]
    for fit in replicas:
        _update(*fit)
    with ThreadPoolExecutor(max_workers=2) as pool:
        def save_pair(step):
            return [pool.submit(recovery.save, tmp_path, *fit, step, CONFIG, _ctx(r, 2))
                    for r, fit in enumerate(replicas)]

        commits = []
        commit = recovery._commit

        def track(*args):
            commits.append(args[1]["completed"])
            commit(*args)

        monkeypatch.setattr(recovery, "_commit", track)
        for job in save_pair(1):
            job.result()
        assert commits == [1]
        next(iter(replicas[1][1][0].state.values()))["exp_avg"].add_(1)
        for job in save_pair(2):
            with pytest.raises(ValueError, match="differed"):
                job.result()
        assert commits == [1]
        jobs = [pool.submit(recovery.restore, tmp_path, *fit, CONFIG, _ctx(r, 2))
                for r, fit in enumerate(replicas)]
        assert [j.result() for j in jobs] == [1, 1]
        assert _digest(*replicas[0]) == _digest(*replicas[1])

        def fail(*args):
            raise OSError("disk full")

        monkeypatch.setattr(recovery, "_commit", fail)
        writer, peer = save_pair(2)
        with pytest.raises(OSError, match="disk full"):
            writer.result()
        with pytest.raises(ValueError, match="failed"):
            peer.result()
        assert _index(tmp_path)["completed"] == 1
