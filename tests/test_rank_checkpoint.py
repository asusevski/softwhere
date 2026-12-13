"""Offline POSIX checkpoint tests with replicated CPU AdamW state."""

from hashlib import sha256
import json
import os
import stat

import pytest
import torch

from tpu import rank_checkpoint as ckpt


IDENTITY = {"study": "test", "data": {"seed": 42, "rows": 509}, "batch": 64}


def _fit(stop=8, state=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82)
        model = torch.nn.Linear(5, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, foreach=False)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    losses = []
    for step in range(0 if state is None else 8, stop):
        gen = torch.Generator().manual_seed(42 + step)
        x = torch.randn(12, 5, generator=gen)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), torch.arange(12) % 3)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return {"model": model.state_dict(), "optimizer": opt.state_dict()}, losses


@pytest.fixture
def state():
    return _fit()[0]


def _write(root, state, world=2):
    for rank in range(world):
        ckpt.write_rank(root, rank, world, 8, state)


def test_commit_and_exact_adamw_replay(tmp_path, state):
    _write(tmp_path, state, 4)
    with pytest.raises(ValueError, match="manifest"):
        ckpt.load_rank(tmp_path, 0, 4, 8, IDENTITY)
    digest = ckpt.commit(tmp_path, 4, 8, IDENTITY)
    data = (tmp_path / "manifest.json").read_bytes()
    assert sha256(data).hexdigest() == digest
    index = json.loads(data)
    assert index["state_sha256"] == ckpt.state_digest(state)
    assert index["identity"] == IDENTITY
    assert set(index["shards"]) == {f"rank-{r:04d}.pt" for r in range(4)}
    for name, checksum in index["shards"].items():
        assert checksum == sha256((tmp_path / name).read_bytes()).hexdigest()
    expected, trajectory = _fit(16)
    for rank in range(4):
        saved = ckpt.load_rank(tmp_path, rank, 4, 8, dict(reversed(IDENTITY.items())))
        assert ckpt.state_digest(saved) == ckpt.state_digest(state)
        assert saved["model"]["weight"].device.type == "cpu"
        assert saved["optimizer"]["state"][0]["step"].item() == 8
        actual, losses = _fit(16, saved)
        assert losses == trajectory[8:]
        assert ckpt.state_digest(actual) == ckpt.state_digest(expected)


def test_typed_digest_ignores_storage_layout_and_mapping_order():
    x = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).T
    digest = ckpt.state_digest
    assert digest({0: x, "0": 5}) == digest({"0": 5, 0: x.contiguous()})
    assert digest({0: x}) != digest({"0": x})
    assert digest({0: x}) != digest({0: x.flatten()})
    assert digest({0: x}) != digest({0: x.view(torch.int16)})
    assert digest({0: x}) != digest({0: x + 1})
    assert digest({"x": (1, False)}) != digest({"x": [1, False]})
    assert digest({"x": (1, False)}) != digest({"x": (1, 0)})
    assert digest({"x": torch.tensor(8.)}) != digest({"x": torch.tensor([8.])})
    with pytest.raises(ValueError, match="Nonfinite"):
        digest({"x": torch.tensor(float("nan"))})


@pytest.mark.parametrize("field", ["model", "step", "exp_avg", "exp_avg_sq", "lr", "betas", "params"])
def test_commit_rejects_replica_drift(tmp_path, state, field):
    ckpt.write_rank(tmp_path, 0, 2, 8, state)
    opt = state["optimizer"]
    group = opt["param_groups"][0]
    if field == "model":
        state["model"]["weight"][0, 0] += 1
    elif field in ("step", "exp_avg", "exp_avg_sq"):
        opt["state"][0][field].add_(1)
    elif field == "params":
        group[field].reverse()
    elif field == "betas":
        group[field] = (0.5, 0.9)
    else:
        group[field] *= 2
    ckpt.write_rank(tmp_path, 1, 2, 8, state)
    with pytest.raises(ValueError, match="differs at rank 1"):
        ckpt.commit(tmp_path, 2, 8, IDENTITY)
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("problem", ["missing", "extra", "rank", "world", "step", "state", "corrupt"])
def test_bad_shard_prevents_publication(tmp_path, state, problem):
    _write(tmp_path, state)
    path = tmp_path / "rank-0001.pt"
    if problem == "missing":
        path.unlink()
    elif problem == "extra":
        (tmp_path / "rank-0002.pt").write_bytes(path.read_bytes())
    elif problem == "corrupt":
        path.write_bytes(b"partial")
    else:
        record = torch.load(path, map_location="cpu", weights_only=True)
        if problem == "state":
            record["state"]["optimizer"]["param_groups"][0]["eps"] *= 2
        else:
            record[problem] += 1
        torch.save(record, path)
    with pytest.raises(ValueError):
        ckpt.commit(tmp_path, 2, 8, IDENTITY)
    assert not (tmp_path / "manifest.json").exists()


def test_fresh_publication_fsync_and_retry_after_failed_commit(tmp_path, state, monkeypatch):
    events = []
    sync, link = os.fsync, os.link

    def track_sync(fd):
        events.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        sync(fd)

    def track_link(src, dst):
        events.append(dst.name)
        link(src, dst)

    monkeypatch.setattr(os, "fsync", track_sync)
    monkeypatch.setattr(os, "link", track_link)
    _write(tmp_path, state, 1)
    assert events == ["file", "rank-0000.pt", "dir"]
    original = (tmp_path / "rank-0000.pt").read_bytes()
    with pytest.raises(FileExistsError):
        ckpt.write_rank(tmp_path, 0, 1, 8, state)
    assert (tmp_path / "rank-0000.pt").read_bytes() == original

    def interrupt(src, dst):
        raise OSError("interrupted before publish")

    with monkeypatch.context() as local:
        local.setattr(os, "link", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            ckpt.commit(tmp_path, 1, 8, IDENTITY)
    assert [p.name for p in tmp_path.iterdir()] == ["rank-0000.pt"]
    first = ckpt.commit(tmp_path, 1, 8, IDENTITY)
    assert events[-3:] == ["file", "manifest.json", "dir"]
    with pytest.raises(FileExistsError):
        ckpt.commit(tmp_path, 1, 8, {"other": True})
    assert sha256((tmp_path / "manifest.json").read_bytes()).hexdigest() == first


def test_reader_checks_identity_layout_and_entire_manifest(tmp_path, state):
    _write(tmp_path, state)
    ckpt.commit(tmp_path, 2, 8, IDENTITY)
    for rank, world, step, identity in [
        (0, 2, 8, IDENTITY | {"batch": 32}), (0, 2, 8, IDENTITY | {"batch": 64.0}),
        (0, 1, 8, IDENTITY), (0, 2, 7, IDENTITY), (2, 2, 8, IDENTITY),
    ]:
        with pytest.raises(ValueError):
            ckpt.load_rank(tmp_path, rank, world, step, identity)
    path = tmp_path / "manifest.json"
    data = path.read_bytes()
    checksum = json.loads(data)["shards"]["rank-0001.pt"]
    path.write_bytes(data.replace(checksum.encode(), b"0" * 64))
    with pytest.raises(ValueError, match="manifest"):
        ckpt.load_rank(tmp_path, 0, 2, 8, IDENTITY)


def test_reader_verifies_local_bytes_before_deserialization(tmp_path, state, monkeypatch):
    _write(tmp_path, state)
    ckpt.commit(tmp_path, 2, 8, IDENTITY)
    path = tmp_path / "rank-0001.pt"
    path.write_bytes(path.read_bytes() + b"trailing bytes")
    # Each worker reads only its own payload. The harness requires all to succeed.
    ckpt.load_rank(tmp_path, 0, 2, 8, IDENTITY)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unverified shard"))
    with pytest.raises(ValueError, match="SHA-256"):
        ckpt.load_rank(tmp_path, 1, 2, 8, IDENTITY)


def test_missing_shard_digest_cannot_disable_verification(tmp_path, state, monkeypatch):
    _write(tmp_path, state)
    ckpt.commit(tmp_path, 2, 8, IDENTITY)
    path = tmp_path / "manifest.json"
    index = json.loads(path.read_bytes())
    index["shards"]["rank-0001.pt"] = None
    del index["body_sha256"]
    index["body_sha256"] = sha256(ckpt._json(index)).hexdigest()
    path.write_bytes(ckpt._json(index) + b"\n")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unverified shard"))
    with pytest.raises(ValueError, match="SHA-256"):
        ckpt.load_rank(tmp_path, 1, 2, 8, IDENTITY)


@pytest.mark.parametrize("name", ["manifest.json", "rank-0000.pt"])
def test_reader_disallows_symlink_substitution(tmp_path, state, name):
    _write(tmp_path, state)
    ckpt.commit(tmp_path, 2, 8, IDENTITY)
    path = tmp_path / name
    backup = path.rename(tmp_path / "old")
    path.symlink_to(backup)
    with pytest.raises(ValueError, match="invalid checkpoint file"):
        ckpt.load_rank(tmp_path, 0, 2, 8, IDENTITY)
