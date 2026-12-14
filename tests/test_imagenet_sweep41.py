"""Synthetic pack and offline sweep integration. No data, network or accelerator access."""

from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from lookwhere import imagenet_partitions as part
from tools import imagenet_sweep41 as sweep


@pytest.fixture
def pack(monkeypatch, tmp_path):
    root = tmp_path / "pack"
    root.mkdir()
    monkeypatch.setattr(part.packed, "CLASSES", 2)
    sizes = {"train": 80, "val": 4}
    monkeypatch.setattr(part.packed, "COUNTS", sizes)
    train = [(i % 2, i) for i in range(80)]
    order = torch.randperm(80, generator=torch.Generator().manual_seed(42)).tolist()
    # One duplicate of a consumed row and one duplicate group in the remaining pool.
    train[order[20]] = train[order[0]]
    train[order[21]] = train[order[22]]
    val = [train[order[23]], (0, 200), (1, 201), (1, 202)]
    splits = {}
    for name, rows in (("train", train), ("val", val)):
        raw = b"".join(part.packed.RECORD.pack(0, i, 1, label, sha256(bytes([content])).digest())
                       for i, (label, content) in enumerate(rows))
        (root / f"{name}.idx").write_bytes(raw)
        splits[name] = dict(images=len(rows), classes=2, sha256=sha256(raw).hexdigest())
    monkeypatch.setattr(part, "_PINS", {k: v["sha256"] for k, v in splits.items()})
    (root / "manifest.json").write_text(json.dumps(dict(format=part.packed.FORMAT, splits=splits)))
    return root, train, order


def test_private_splits_disjoint_by_content_and_unseen(pack, tmp_path):
    root, train, order = pack
    path = tmp_path / "rows"
    meta = part.build(root, path, 20)
    assert meta == part.build(root, path, 20) == part.build(root, tmp_path / "repeat", 20)
    assert meta["duplicate_rows"] == 4 and meta["validation_overlap_rows"] == 1
    seen = set()
    for split in ("tune", "confirm", "train"):
        rows = part.rows_for(path, split)
        assert rows.dtype == np.int64 and rows.ndim == 1
        if split != "train":
            assert not set(rows) & set(order[:20])
            assert np.bincount([train[i][0] for i in rows]).tolist() == [5, 5]
        content = {train[i][1] for i in rows}
        assert len(content) == len(rows) and not seen & content
        assert not content & {train[i][1] for i in order[20:24]}
        seen.update(content)
    assert len(seen) == 75
    with pytest.raises(ValueError, match="differs"):
        part.build(root, path, 21)
    with pytest.raises(ValueError, match="Insufficient"):
        part.build(root, tmp_path / "unsafe", 70)
    with pytest.raises(ValueError):
        part.rows_for(path, "val")
    (path / "confirm.npy").write_bytes((path / "tune.npy").read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        part.rows_for(path, "confirm")
    (root / "val.idx").write_bytes(bytes(4 * part.packed.RECORD.size))
    with pytest.raises(ValueError, match="index hash"):
        part.build(root, tmp_path / "bad", 20)


def test_real_manifest_requires_conservative_exposure_prefix(tmp_path):
    path = tmp_path / "held"
    path.mkdir(mode=0o700)
    meta = dict(version=1, seed=42, per_class=5, exclude_first=1_031_423,
                index_sha256=part._PINS, splits=dict.fromkeys(("train", "tune", "confirm")))
    (path / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="1031424"):
        part.metadata(path)
    with pytest.raises(ValueError, match="1031424"):
        part._partition(range(1_281_167), None, 1_031_423)
    meta.update(exclude_first=1_031_424)
    (path / "manifest.json").write_text(json.dumps(meta))
    assert part.metadata(path) == meta


def _assignment(tmp, lr, wd, rid="fresh"):
    path = tmp / "params.yaml"
    path.write_text(yaml.safe_dump(dict(wandb_version=1, lr=dict(value=lr), weight_decay=dict(value=wd))))
    return dict(WANDB_RUN_ID=rid, WANDB_SWEEP_ID="grid41", WANDB_SWEEP_PARAM_PATH=str(path))


def test_agent_parameters_stale_id_and_unsupported_config(tmp_path):
    env = _assignment(tmp_path, 5e-5, .01)
    assert sweep._assignment("grid41", env) == ("H3", "fresh")
    for bad in (dict(env, WANDB_RESUME="must"), dict(env, WANDB_SWEEP_ID="old"), {},
                _assignment(tmp_path, .3, .01)):
        with pytest.raises(ValueError):
            sweep._assignment("grid41", bad)


def test_original_deadline_and_ambiguous_creation(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    monkeypatch.setattr(sweep.time, "time", lambda: 100.)
    state = sweep._admit(path, {})
    assert state["deadline"] == 14_500
    assert sweep._admit(path, {}) == state  # Local preflight failed before sweep creation.
    state["creation_pending"] = True
    sweep._save(path, state)
    with pytest.raises(ValueError, match="fork"):
        sweep._admit(path, {})
    state.update(sweep_id="grid41", creation_pending=False)
    sweep._save(path, state)
    monkeypatch.setattr(sweep.time, "time", lambda: 14_499.)
    assert sweep._admit(path, {})["deadline"] == 14_500
    with pytest.raises(ValueError, match="inputs"):
        sweep._admit(path, {"changed": True})
    monkeypatch.setattr(sweep.time, "time", lambda: 14_500.)
    with pytest.raises(TimeoutError):
        sweep._admit(path, {})


def test_source_admission_and_hard_cap(tmp_path):
    paths = {"root": tmp_path, "data": tmp_path, "manifest": tmp_path}
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    digest = sweep.study41.source_sha256(paths)
    sweep._save(tmp_path / "index.json", {})
    with pytest.raises(ValueError, match="unsealed"):
        sweep._source(paths)
    sweep._save(tmp_path / "index.json", {"source_sha256": digest})
    assert sweep._source(paths) == digest
    manifest.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="source"):
        sweep._source(paths)
    with pytest.raises(TimeoutError), sweep._budget(sweep.time.time() + 300):
        try:
            sweep._alarm()
        except Exception:
            pytest.fail("SDK retries swallowed the alarm")


def test_worker_schedule_and_paired_rows(tmp_path, monkeypatch):
    from lookwhere import imagenet_perf as worker

    paths = {key: tmp_path / key for key in ("data", "weights", "manifest", "root")}
    train = np.random.default_rng(42).permutation(245_760)
    monkeypatch.setattr(worker, "rows_for", lambda path, split: {"train": train}[split])
    assert worker._HELD_OUT == {"tune": "tune", "verify": "confirm"}
    for batch in sweep.study41.BATCHES:
        for mode, size in (("tune", 61_440), ("verify", 245_760)):
            steps, tail = divmod(size, 4 * batch)
            assert tail == 0
            slots = np.stack([worker._slots(size, batch, r) for r in range(4)], axis=1)
            assert np.array_equal(slots.ravel(), np.arange(size))
            for name, (lr, wd) in sweep._GRID.items():
                dense = dict(variant="scheduled", features=[], batch=batch)
                spec = sweep._spec(paths, dense, mode, name)
                assert worker._validate(spec) == {"scheduled"} and "recovery" not in spec
                assert np.array_equal(worker._rows(spec, "train"), train[:size])
                ramp = (steps + 9) // 10
                for i, expected in ((0, lr / ramp), (ramp - 1, lr), (steps - 1, 1e-6)):
                    plan = worker._plan(spec, i, 0)
                    assert plan["lr_extractor"] == pytest.approx(expected)
                    assert plan["weight_decay"] == wd and plan["grid"] == 0


def test_challenger_order_and_thresholds():
    trials = {key: dict(ce=1., top1_pct=80., ips=100., eligible=True) for key in sweep._GRID}
    trials["H2"].update(ce=.1, eligible=False)
    trials["H5"].update(top1_pct=81.)
    trials["H6"].update(top1_pct=81., ips=101.)
    assert sweep._challenger(trials) == "H6"
    trials["H4"]["ce"] = .9
    assert sweep._challenger(trials) == "H4"
    checks = dict(H3=trials["H3"], H4=dict(trials["H4"], ips=95.))
    ci = {"top1_pp": {"low": -.5}}
    assert sweep._decision(trials, checks, "H4", ci)["recommendation"] == "H4"
    for field, value in (("ips", 94.999), ("eligible", False), ("ce", 1.1)):
        check = dict(checks, H4=dict(checks["H4"], **{field: value}))
        assert sweep._decision(trials, check, "H4", ci)["recommendation"] == "H3"
    ci["top1_pp"]["low"] = -.5001
    assert sweep._decision(trials, checks, "H4", ci)["recommendation"] == "H3"
    del trials["H1"]
    with pytest.raises(ValueError, match="Incomplete"):
        sweep._challenger(trials)


def test_paired_image_intervals_match_direct_resampling():
    a = np.array([[1, .1], [0, 1.2], [0, 1.5], [1, .3], [1, .15]])
    b = np.array([[0, .9], [0, 1.3], [1, .4], [1, .4], [0, .6]])
    report = sweep._bootstrap(a, b)
    ids = np.random.default_rng(42).integers(5, size=(20_000, 5))
    for i, key in enumerate(("top1_pp", "ce")):
        diff = (a[:, i] - b[:, i]) * (100 if not i else 1)
        lo, hi = np.quantile(diff[ids].mean(axis=1), [.025, .975])
        assert report[key] == pytest.approx(dict(delta=diff.mean(), low=lo, high=hi))


def test_offline_agent_one_grid_two_confirms_no_duplicate_runs(tmp_path, monkeypatch):
    import wandb
    from wandb.agents.pyagent import Agent as NativeAgent, Job, RunStatus
    from lookwhere import imagenet_perf_log as log

    # Exercise the installed SDK's worker-thread callback, without login, API or heartbeat.
    monkeypatch.setattr(wandb, "Api", object)
    for key in ("teardown", "finish", "termlog"):
        monkeypatch.setattr(wandb, key, lambda *args, **kwargs: None)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    launcher = sweep.study41
    paths = {k: tmp_path / k for k in ("manifest", "data", "weights")}
    paths["root"] = tmp_path
    paths["data"].mkdir()
    (paths["data"] / "manifest.json").write_text("{}")
    paths["manifest"].mkdir()
    (paths["manifest"] / "manifest.json").write_text("{}")
    paths["weights"].write_bytes(b"init")
    monkeypatch.setattr(sweep, "_DINO", sha256(b"init").hexdigest())
    monkeypatch.setattr(part, "metadata", lambda _: dict(exclude_first=1_031_424, splits={"train": {"count": 300000}}))
    monkeypatch.setattr(part, "build", lambda *args: None)
    monkeypatch.setattr(part, "rows_for", lambda _, split: np.arange(20) + (100 if split == "tune" else 200))
    dense = dict(batch=24, variant="scheduled", features=[], ips=100.)
    sweep._save(tmp_path / "winner.json", {"dense": dense})
    sweep._save(tmp_path / "index.json", dict(trials=[], comparisons={}, source_sha256=launcher.source_sha256(paths)))
    calls = []

    class Agent:
        def sweep(self, cfg, **kwargs):
            assert cfg["metric"] == dict(name="tuning/cross_entropy", goal="minimize")
            assert cfg["method"] == "grid" and not calls
            return "grid41"

        def agent(self, sid, function, count, **kwargs):
            assert sid == "grid41" and count == 6 and not calls
            inspect.signature(wandb.agent).bind(sid, function=function, count=count, **kwargs)
            agent = NativeAgent(sid, function=function, count=count, **kwargs)
            agent._init()
            agent._sweep_id = sid
            for name in reversed(sweep._GRID):
                lr, wd = sweep._GRID[name]
                args = dict(lr=dict(value=lr), weight_decay=dict(value=wd))
                agent._run_status[name] = RunStatus.QUEUED
                agent._queue.put(Job(dict(type="run", run_id=name, args=args)))
            agent._run_jobs_from_queue()
            assert not agent._exceptions

    def launch(path, fd, deadline, tune):
        assert fd == 10 and (sweep._read(path)["mode"] == "tune") == tune
        launcher.Study(tmp_path, (), 60).run("trial", sweep._read(path))

    def execute(spec, fds, scratch, deadline):
        path = Path(spec["output"]) / "spec.json"
        tune = spec["mode"] == "tune"
        calls.append(spec["name"])
        assert spec["batch"] == 24 and spec["phase"] == "dense"
        assert spec["offset"] == 0 and spec["seed"] == 42
        assert spec["images"] == (61_440 if tune else 245_760)
        assert spec["mode"] == ("tune" if tune else "verify")
        role = spec["name"].split("-")[1]
        assert (spec["lr"], spec["weight_decay"]) == sweep._GRID[role]
        run_id = os.environ["WANDB_RUN_ID"] if tune else spec["name"]
        ce = .5 if role == "H1" else .6
        rows = part.rows_for(None, "tune" if tune else "confirm")
        order = np.arange(len(rows)) if role == "H1" else np.arange(len(rows))[::-1]
        np.savez(path.parent / "predictions.npz", rows=rows[order], correct=rows[order] % 2, ce=np.full(20, ce))
        timings = {f"rank{i}_seconds": spec["images"]/128 for i in range(4)}
        timings.update({f"rank{i}_images": spec["images"]//4 for i in range(4)})
        updates = spec["images"] // (spec["batch"] * 4)
        result = dict(status="ok", loss=1., digest="0"*64, timings=timings, ce=ce, top1_pct=50., top5_pct=75.,
                      start_update=0, updates=updates, ips=128., seconds=spec["images"]/128.)
        ranks = dict(peak_gib=[20]*4, capacity_gib=[32]*4, rank_step_seconds=[1.]*4,
                     peak_scope=["runtime_process"]*4)
        tracker = log.Tracker41(spec, SimpleNamespace(is_main=True, world_size=4))
        for i in range(updates):
            tracker.log(i+1, {"train/loss": 1., "valid": 4 * spec["batch"]})
        run = SimpleNamespace(settings=SimpleNamespace(mode="online"), id=run_id,
                              sweep_id=os.getenv("WANDB_SWEEP_ID"), summary={}, log=lambda row: None,
                              url="https://wandb.ai/demo/project/runs/" + run_id)
        out = tracker._publish(run, result, ranks)
        assert run.summary.get("tuning/cross_entropy") == (ce if tune else None)
        sweep._save(path.parent / "result.json", out)
        (path.parent / "launch.log").write_text("==> Launching torchrun --nproc_per_node=4\n" +
            "".join(f"Completed ImageNet trial rank={r}\n" for r in range(4)))
        return 0

    for key, var in (("manifest", "MANIFEST41"), ("data", "IMAGENET_PACK"), ("weights", "DINO_WEIGHTS")):
        monkeypatch.setenv(var, str(paths[key]))
    monkeypatch.setattr(launcher, "execute", execute)
    monkeypatch.setattr(launcher, "idle", lambda: None)
    monkeypatch.setattr(launcher.Study, "guard", lambda *_: None)
    monkeypatch.setattr(sweep, "_launch", launch)
    for key in (*sweep._AGENT_KEYS, *sweep._RESUME_KEYS):
        monkeypatch.delenv(key, raising=False)
    for _ in range(2):
        result = sweep._run(paths, 10, Agent(), "project", "demo")
        assert result["recommendation"] == "H1" and result["status"] == "complete"
        assert result["bootstrap"]["top1_pp"] == dict(low=0, high=0, delta=0)
        assert len(calls) == 8 and calls[-2:] == ["verify-H3", "verify-H1"]
        assert str(tmp_path) not in (tmp_path / "sweep.json").read_text()
    folder = tmp_path / "sweep/verify-H1"
    for file, reason in (("history.ndjson", "history"), ("receipt.json", "launcher receipt")):
        target = folder / file
        original = target.read_bytes()
        target.write_bytes(b"" if file.startswith("history") else original.replace(b'"ok"', b'"failed"'))
        with pytest.raises(ValueError, match=reason):
            sweep._run(paths, 10, Agent(), "project", "demo")
        target.write_bytes(original)
    evidence = folder / "predictions.npz"
    np.savez(evidence, rows=np.arange(20)+100, correct=np.arange(20)%2, ce=np.full(20, .5))
    with pytest.raises(ValueError, match="evaluation IDs"):
        sweep._run(paths, 10, Agent(), "project", "demo")
    assert len(calls) == 8
    assert sweep._read(tmp_path / "sweep.json")["status"] == "inconclusive"


def test_launch_inherits_lock_and_only_screen_gets_agent(monkeypatch, tmp_path):
    path = tmp_path / "spec.json"
    lock = tmp_path / "physical.lock"
    lock.touch()
    assignment = _assignment(tmp_path, 1e-4, .01)
    for k, v in assignment.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("WANDB_SERVICE", "parent")
    monkeypatch.setenv("WANDB_RESUME", "old")
    monkeypatch.setattr(sweep.time, "time", lambda: 40.)
    calls = []

    class Child:
        def __init__(self, cmd, **opts):
            env = opts["env"]
            assert opts["pass_fds"] == (int(env["LOCK41_FD"]),)
            assert cmd[:4] == ["tpu/throughput41.sh", "trial", "--spec", str(path)]
            assert cmd[4] == "--max-seconds" and 0 < int(cmd[5]) <= 160 - 40 - 60
            assert "WANDB_RESUME" not in env and "WANDB_SERVICE" not in env
            mode = "verify" if calls else "tune"
            with monkeypatch.context() as mp:
                mp.setattr(os, "environ", env)
                child = sweep.study41.environment(dict(output=str(tmp_path), mode=mode), tmp_path / "scratch")
            calls.append({k: child[k] for k in assignment if k in child})

        def wait(self, timeout):
            assert 0 < timeout < 120
            return 0

    monkeypatch.setattr(sweep.subprocess, "Popen", Child)
    with sweep._locked(lock) as fd:
        with pytest.raises(BlockingIOError), sweep._locked(lock):
            pytest.fail("duplicate admission")
        sweep._launch(path, fd, 160., True)
        sweep._launch(path, fd, 160., False)
        with pytest.raises(TimeoutError):
            sweep._launch(path, fd, 100., True)
    assert calls == [assignment, {}]

    class TimedOut(Child):
        def wait(self, timeout):
            if not hasattr(self, "terminating"):
                self.first_wait = timeout
                raise sweep.subprocess.TimeoutExpired("launcher", timeout)
            assert timeout >= sweep.study41.SHUTDOWN_GRACE
            assert self.first_wait + timeout < 120

        def poll(self):
            return None

        def terminate(self):
            self.terminating = True

    monkeypatch.setattr(sweep.subprocess, "Popen", TimedOut)
    with sweep._locked(lock) as fd, pytest.raises(sweep.subprocess.TimeoutExpired):
        sweep._launch(path, fd, 160., False)
