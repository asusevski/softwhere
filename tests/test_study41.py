"""Offline PR41 trials. The CLI fixture contains only a synthetic process launcher."""

import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tpu import study41 as study


def test_six_counterbalanced_disjoint_windows():
    starts = set()
    for label, phase in [("sync", "dense"), *(("primary", phase) for phase in study.PHASES)]:
        jobs = list(study.pairs(label, phase, dict(batch=40, variant="scheduled", features=[])))
        assert "".join(job["arm"] for job in jobs) == "ABBAABBAABBA"
        for i in range(6):
            a, b = sorted(jobs[2*i:2*i+2], key=lambda j: j["arm"])
            assert a["variant"] == "reference" and a["batch"] == 16 and b["batch"] == 40
            assert a["pair"] == b["pair"] == i + 1 and a["offset"] == b["offset"]
            assert a["images"] == b["images"] == 7680 and a["warmup"] == b["warmup"] == 3
            assert a["offset"] not in starts and a["offset"] % 7680 == 0
            starts.add(a["offset"])
    for batch in study.BATCHES:
        assert study.SCREEN % (4 * batch) == 0 and study.WINDOW % (4 * batch) == 0


@pytest.mark.parametrize("peaks,expected", [
    ([9] * 4, "ok"), ([1, 5, 9.001, 1], "headroom"), ([], "missing_peak"),
    ([5, 5, 5], "missing_peak"), ([None] * 4, "missing_peak"), ([0] * 4, "missing_peak"),
    ([float("nan")] * 4, "missing_peak"), ([True] * 4, "missing_peak"),
])
def test_four_rank_measured_headroom(peaks, expected):
    row = dict(peak_gib=peaks, capacity_gib=[10] * 4, peak_scope=["runtime_process"] * 4)
    assert study.safety(row) == expected
    assert study.safety(dict(row, peak_scope=["hbm_util"] * 4)) == "missing_peak"
    assert study.safety(dict(row, capacity_gib=[10] * 3)) == "missing_peak"


def test_only_smoke_accepts_a_short_probe():
    row = dict(peak_gib=[8] * 4, capacity_gib=[10] * 4)
    assert study.safety(row) == "missing_peak"
    row.update(peak_scope=["runtime_process", "xprof_lifetime"] * 2, probe_seconds=1.)
    assert study.safety(row) == "ok"
    row["peak_scope"][2] = "xprof_probe"
    assert study.safety(row) == "missing_peak"
    assert study.safety(row, allow_probe=True) == "ok"
    row["peak_gib"][2] = 9.5
    assert study.safety(row, allow_probe=True) == "headroom"


@pytest.fixture
def configured(tmp_path, monkeypatch):
    values = {}
    for key in ("STUDY41_ROOT", "MANIFEST41", "IMAGENET_PACK", "DINO_WEIGHTS", "RECOVERY41", "LOCK41"):
        path = tmp_path / key
        if key in ("LOCK41", "DINO_WEIGHTS"):
            path.write_text("fixture")
        else:
            path.mkdir(mode=0o700)
            if key in ("MANIFEST41", "IMAGENET_PACK"):
                (path / "manifest.json").write_text("{}")
            if key == "RECOVERY41":
                (path / "recovery").mkdir()
                (path / "recovery/latest.json").write_text('{"completed": 8000}')
        values[key] = str(path)
        monkeypatch.setenv(key, str(path))
    return values


@pytest.mark.parametrize("slow_pair", [True, False])
def test_all_selects_only_six_strict_gains_and_stops_scaling(configured, slow_pair):
    root = Path(configured["STUDY41_ROOT"])
    queue = study.Study(root, (), 600)
    seen = []

    def simulate(job):
        seen.append(job)
        if job["batch"] == 40:
            return None
        speed = 100 + job["batch"] - 16
        if job["variant"] != "reference":
            speed += 2
        if job["variant"] == "combined":
            assert not {"compile", "compile-step"} <= set(job["features"])
            speed += 4
        if slow_pair and job["pair"] == 3 and job["arm"] == "B":
            speed = 105
        return {**study.settings(job), "ips": speed, "digest": "a" * 64}

    queue.trial = simulate
    queue.run("all")
    assert seen[0]["mode"] == "restore" and seen[0]["recovery"] == configured["RECOVERY41"]
    assert len([job for job in seen if job["mode"] == "confirm"]) == 60
    assert all(job["batch"] != 48 for job in seen)
    winners = study.read(root / "winner.json")
    assert set(winners) == set(study.PHASES)
    assert all(c["source_sha256"] == queue.source for c in queue.index["comparisons"].values())
    for phase in study.PHASES:
        rows = [job for job in seen if job["phase"] == phase and job["mode"] == "screen"]
        assert [j["batch"] for j in rows if j["variant"] == "reference"] == [16, 24, 32, 40]
        assert {j["variant"] for j in rows} == (set(study.VARIANTS) | {"combined"}) - (
            {"pack"} if phase == "dense" else {"scheduled"})
        winner = winners[phase]
        assert set(winner) == {"batch", "variant", "features", "ips"}
        assert winner["variant"] == ("reference" if slow_pair else "combined")
        assert winner["batch"] == (16 if slow_pair else 32)
    queue.run("profile")
    assert len(seen[-8:]) == 8
    assert all(j["mode"] == "profile" and j["images"] == 20*j["batch"] for j in seen[-8:])
    assert all(study.settings(j) == study.settings(winners[j["phase"]]) for j in seen[-8:] if j["arm"] == "B")


WORKER = r"""
from pathlib import Path
import fcntl, json, os, sys, time
assert sys.argv[1:3] == ["lookwhere/imagenet_perf.py", "--spec"]
spec = json.loads(Path(sys.argv[3]).read_text())
out = Path(spec["output"])
assert out == Path(sys.argv[3]).parent and out.is_absolute()
assert Path(os.environ["TMPDIR"]).stat().st_mode & 0o077 == 0
assert os.environ["WANDB_DIR"] == str(out / "wandb")
assert os.environ["SOFTWHERE_BACKEND"] == "tpu"
with open(os.environ["LOCK41"]) as f:
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise RuntimeError("No physical lock")
if spec["mode"] == "tune":
    assert os.environ["WANDB_RUN_ID"] == "agent-run"
else:
    assert "WANDB_RUN_ID" not in os.environ and "WANDB_SWEEP_ID" not in os.environ
print("==> Launching torchrun --nproc_per_node=4 fixture", flush=True)
fault = os.getenv("FAULT", "")
if fault in ("orphan", "detached_timeout", "ignore_term"):
    import signal
    # Mimic a detached TorchElastic session that outlives torchrun.
    if not os.fork():
        os.setsid()
        os.closerange(3, 256)
        def stop(*_):
            time.sleep(.1)
            with open(os.environ["LOCK41"]) as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    (out / "locked").touch()
            os._exit(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN if fault == "ignore_term" else stop)
        (out / "session").write_text(str(os.getpid()))
        time.sleep(10)
        os._exit(2)
    while not (out / "session").exists():
        time.sleep(.01)
if fault in ("timeout", "detached_timeout", "ignore_term"):
    time.sleep(90)
if fault == "exit":
    raise SystemExit(9)
if fault == "fatal":
    print("SLICE_FAILURE")
for rank in range(3 if fault == "cleanup" else 4):
    print("Completed ImageNet trial rank=" + str(rank))
metrics = dict(spec, status="ok", seconds=spec["images"]/100, ips=100, loss=1., timings={},
               digest="a"*64, peak_scope=["runtime_process","xprof_lifetime"]*2, probe_seconds=1.5,
               peak_gib=[1,2,3,4], capacity_gib=[10]*4, replay_verified=1, start_update=8000)
if fault == "short":
    metrics["peak_scope"] = ["xprof_probe"]*4
full, tail = divmod(spec["images"], 4 * spec["batch"])
metrics["updates"] = full + bool(tail)
for i in range(4):
    metrics["timings"][f"rank{i}_seconds"] = metrics["seconds"]
    b = spec["batch"]
    metrics["timings"][f"rank{i}_images"] = full*b + min(b, max(0, tail-i*b))
if fault == "duration":
    metrics["timings"]["rank2_seconds"] += 1
if fault == "count":
    metrics["timings"]["rank1_images"] += 1
if fault == "replay":
    metrics["replay_verified"] = 0
if fault == "restore":
    metrics["start_update"] -= 100
if fault == "missing":
    metrics["peak_gib"][0] = None
if fault == "nonfinite":
    metrics["peak_gib"][3] = float("nan")
if fault == "scope":
    del metrics["peak_scope"]
if fault == "probe":
    del metrics["probe_seconds"]
if fault == "mismatch":
    metrics["images"] += 1
(out / "result.json").write_text(json.dumps(metrics))
"""


@pytest.fixture
def cli(configured, tmp_path):
    tpu = tmp_path / "tpu"
    tpu.mkdir()
    shutil.copy(study.REPO / "tpu/throughput41.sh", tpu)
    code = Path(study.__file__).read_text()
    code = code.replace("shutil.disk_usage(directory).free", "30 * 2**30")
    (tpu / "study41.py").write_text(code.replace("SHUTDOWN_GRACE = 45", "SHUTDOWN_GRACE = .4"))
    fake = tpu / "run_tpu_dist.sh"
    fake.write_text(f"#!{sys.executable} -IB\n" + WORKER)
    fake.chmod(0o700)
    for name in study.SOURCES:
        path = tmp_path / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
    check = tmp_path / "pgrep"
    check.write_text('#!/bin/bash\n[[ $FAULT == busy ]] && exit 0\nexit 1\n')
    check.chmod(0o700)

    def run(*args, fault="", fd=None):
        env = dict(configured, PY=sys.executable, PATH=f"{tmp_path}:/usr/bin:/bin", WANDB_MODE="disabled",
                   WANDB_SWEEP_ID="sweep", WANDB_RUN_ID="agent-run", FAULT=fault)
        if fd is not None:
            env["LOCK41_FD"] = str(fd)
        return subprocess.run([tpu / "throughput41.sh", *args], cwd=tmp_path, env=env, capture_output=True,
                              text=True, pass_fds=() if fd is None else (fd,), timeout=20)

    return run


def test_cli_smoke_isolated(configured, cli):
    result = cli("smoke", fault="short")
    assert result.returncode == 0, result.stderr
    root = Path(configured["STUDY41_ROOT"])
    rows = study.read(root / "index.json")["trials"]
    assert [r["mode"] for r in rows] == ["restore", "smoke", "smoke", "smoke", "smoke"]
    for row in rows:
        assert row["status"] == "ok" and row["probe_seconds"] == 1.5 and row["wall_seconds"] > 0
        assert row == study.read(root / row["output"] / "receipt.json")
    assert not list(root.parent.glob(".w-*"))


@pytest.mark.parametrize("mode", ["batch", "sync", "all"])
def test_probe_only_cannot_promote(configured, cli, mode):
    result = cli(mode, fault="short")
    assert result.returncode != 0
    root = Path(configured["STUDY41_ROOT"])
    rows = study.read(root / "index.json")["trials"]
    assert len(rows) == 1 and rows[0]["status"] == "missing_peak"
    assert not (root / "winner.json").exists()


@pytest.mark.parametrize("fault", ["orphan", "detached_timeout", "ignore_term"])
def test_detached_sessions_reaped_before_unlock(configured, cli, fault):
    assert 30 < study.SHUTDOWN_GRACE < study.SHUTDOWN_MARGIN
    result = cli("smoke", "--max-seconds", "1", fault=fault)
    assert result.returncode != 0
    root = Path(configured["STUDY41_ROOT"])
    row, = study.read(root / "index.json")["trials"]
    out = root / row["output"]
    assert row["status"] == ("aborted" if fault == "orphan" else "timeout")
    assert not (Path("/proc") / (out / "session").read_text()).exists()
    if fault != "ignore_term":
        assert (out / "locked").exists()
    with open(configured["LOCK41"]) as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("fault", ["cleanup", "missing", "mismatch", "exit", "fatal", "timeout",
                                   "duration", "count", "replay", "restore", "nonfinite", "scope", "probe"])
def test_cli_failure_receipt(configured, cli, fault):
    result = cli("smoke", "--max-seconds", "1" if fault == "timeout" else "30", fault=fault)
    assert result.returncode != 0
    rows = study.read(Path(configured["STUDY41_ROOT"]) / "index.json")["trials"]
    assert len(rows) == 1 and rows[0]["status"] not in ("ok", "running")
    if fault == "timeout":
        assert rows[0]["status"] == "timeout"


def test_sync_windows_are_sealed_and_never_counted_twice(configured, cli, tmp_path):
    root = Path(configured["STUDY41_ROOT"])
    assert cli("sync").returncode == 0
    assert cli("sync", fault="exit").returncode == 0
    index = study.read(root / "index.json")
    trials = index["trials"]
    assert len(trials) == 12
    assert all(t["source_sha256"] == index["source_sha256"] for t in trials)
    for name in ("lookwhere/imagenet_train.py", "lookwhere/imagenet_perf_log.py", "tpu/throughput41.sh",
                 "uv.lock", "MANIFEST41/manifest.json", "IMAGENET_PACK/manifest.json"):
        source = tmp_path / name
        before = source.read_bytes()
        source.write_bytes(before + b"\n")
        assert "Changed or unsealed" in cli("sync").stderr
        source.write_bytes(before)
    path = root / trials[-1]["output"] / "result.json"
    study.write(path, dict(study.read(path), digest="b" * 64))
    assert cli("sync").returncode != 0
    assert len(study.read(root / "index.json")["trials"]) == 12


def test_manifest_and_lock_cannot_be_substituted(configured, cli, tmp_path):
    shared = tmp_path / "personal" / "tpu-study.lock"
    shared.parent.mkdir()
    shared.touch()
    assert cli("smoke").returncode != 0
    assert not (Path(configured["STUDY41_ROOT"]) / "index.json").exists()
    configured["LOCK41"] = str(shared)
    assert cli("smoke").returncode == 0
    study.write(Path(configured["MANIFEST41"]) / "manifest.json", {"changed": True})
    assert cli("smoke").returncode != 0


def test_sweep_lock_identity_exclusivity_and_reuse(configured, cli):
    root = Path(configured["STUDY41_ROOT"])
    spec = study.spec_for("tune-H3", "tune", "dense", images=61440)
    target = root / "sweep" / "tune-H3"
    target.mkdir(mode=0o700, parents=True)
    spec.update(output=str(target), data=configured["IMAGENET_PACK"], weights=configured["DINO_WEIGHTS"],
                manifest=configured["MANIFEST41"])
    path = target / "spec.json"
    study.write(path, spec)
    args = ("trial", "--spec", str(path))
    assert cli("smoke", fault="busy").returncode != 0
    assert not (root / "index.json").exists()
    assert cli("smoke").returncode == 0
    study.write(root / "winner.json", {"dense": study.settings(spec)})
    with open(configured["LOCK41"]) as parent, open(configured["DINO_WEIGHTS"]) as other:
        assert cli(*args, fd=parent.fileno()).returncode != 0
        fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cli("smoke").returncode != 0
        assert cli(*args, fd=other.fileno()).returncode != 0
        assert not (target / "launch.log").exists()
        trial = cli(*args, fd=parent.fileno())
        assert trial.returncode == 0, trial.stderr
        assert cli(*args, fd=parent.fileno()).returncode != 0
        with open(configured["LOCK41"]) as contender, pytest.raises(BlockingIOError):
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
