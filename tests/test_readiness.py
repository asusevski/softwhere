"""Restart invariants without hardware, cloud access or saved datasets."""

from copy import deepcopy

import pytest
import torch

from tpu import readiness as probe


def test_masked_tail_matches_unpadded_reference():
    x, y, net, opt = probe.fixture("cpu")
    for step in range(16):
        ids = torch.tensor(probe.batch_ids(step, 0, 1))
        ix = ids.clamp_min(0)
        stats = probe.update(net, opt, x[ix], y[ix], ids.ge(0).float(), lambda v: v)
        assert stats[1] == (61 if step in (7, 15) else 64)
    assert probe.cpu_reference(net.state_dict()) < 1e-6


def example():
    config = dict(role="full", world_size=4, hosts=2, updates=16)
    workers = []
    for rank in range(4):
        steps = [dict(update=i+1, ids=probe.batch_ids(i, rank, 4), loss=float(16-i),
                      valid=61 if i % 8 == 7 else 64, ms=rank+1,
                      state_sha256=str(i+1), optimizer_sha256="opt", model_sha256="model")
                 for i in range(16)]
        workers.append(dict(rank=rank, host=rank//2, hosts=2, world_size=4, local_rank=rank%2,
                            local_world_size=2, steps=steps, manifest_sha256="committed",
                            initial_sha256="0", profile_sha256="16", checkpoint_seconds=rank+0.5))
    resumed = deepcopy(workers)
    for record in resumed:
        record.update(initial_sha256="8", steps=record["steps"][8:])
    return dict(config=config, ranks=workers), dict(config=dict(config, role="resume", updates=8),
                                                   ranks=resumed)


def test_stats_ignore_padding_and_include_slowest_rank():
    full, resumed = example()
    a = probe.check_replay(**full)
    b = probe.check_replay(**resumed, baseline=full)
    assert a["epochs"][1:] == b["epochs"]
    assert a["elapsed_seconds"] == 0.064
    assert a["samples_per_second"] == b["samples_per_second"] == 1018 / 0.064
    assert b["warm_samples_per_second"] == pytest.approx(445 / 0.028)
    assert b["checkpoint_seconds"] == 3.5


@pytest.mark.parametrize("key", ["initial_sha256", "profile_sha256", "manifest_sha256",
                                 "model_sha256", "optimizer_sha256", "state_sha256",
                                 "loss", "ms", "update", "valid", "ids", "host", "rank"])
def test_duplicate_missing_or_corrupted_replay_is_rejected(key):
    full, replay = example()
    for worker in replay["ranks"]:
        if key in worker:
            worker[key] = 99
        elif key == "ids":
            worker["steps"][-1][key][-1] = 509
        else:
            worker["steps"][-1][key] = 0
    with pytest.raises(ValueError):
        probe.check_replay(**replay, baseline=full)


def test_detect_disagreement_on_one_worker():
    full, _ = example()
    full["ranks"][1]["steps"][3]["optimizer_sha256"] = "stale"
    with pytest.raises(ValueError, match="optimizer"):
        probe.check_replay(**full)


def test_registered_launcher_rejects_gloo(tmp_path, monkeypatch):
    from types import SimpleNamespace
    for name, x in dict(RANK=0, WORLD_SIZE=4, GROUP_RANK=0, LOCAL_RANK=0,
                        LOCAL_WORLD_SIZE=4, SOFTWHERE_REQUIRE_4T=1).items():
        monkeypatch.setenv(name, str(x))
    world = SimpleNamespace(rank=0, world_size=4, backend="gloo", enabled=True, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="four TPU chips"):
        probe.run(world, "full", tmp_path / "full")
    assert not any(tmp_path.iterdir())
