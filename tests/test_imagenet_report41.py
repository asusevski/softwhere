"""CPU-only PR41 fixtures. Never start a W&B service or a device profiler."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch

from lookwhere import imagenet_perf_log as log
from tools import imagenet_report41 as report


CPU = SimpleNamespace(device=torch.device("cpu"), rank=0, world_size=1, is_main=True, enabled=False)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(log.wb, "init_wandb_run", Mock(side_effect=AssertionError("Unexpected SDK call")))
    monkeypatch.setattr(log.wb.wandb, "teardown", Mock())


def spec(output, mode="screen", **kwargs):
    public = dict(name="pilot", phase="dense", mode=mode, arm="trial", variant="reference", features=[],
                  pair=0, seed=42, offset=0, lr=5e-5, weight_decay=.01, batch=16, images=1920, warmup=3)
    return dict(public, output=str(output), data="/private/inputs", weights="/private/model") | kwargs


def result(s, rate=100.):
    identity = {k: s[k] for k in ("mode", "arm", "phase", "pair", "batch", "variant", "images")}
    return dict(**identity, status="ok", seconds=s["images"]/rate, ips=rate, loss=4.2,
                timings=dict(loader=.08, update=.21, rank0_seconds=10.), digest="a"*64)


def test_runtime_and_capacity_are_independent(monkeypatch):
    mem = torch.accelerator.memory
    monkeypatch.setattr(mem, "max_memory_allocated", lambda: 9*2**30)
    monkeypatch.setattr(mem, "get_memory_info", lambda: (1, 30*2**30))
    assert log._memory(SimpleNamespace(type="tpu")) == (9, 30)
    assert log._memory(CPU.device) == (None, None)


def test_runtime_skips_probe_and_does_not_log_data(tmp_path, monkeypatch):
    s = spec(tmp_path)
    monkeypatch.setattr(log, "_memory", lambda device: (9., 32.))
    t = log.Tracker41(s, CPU)
    t.start()
    with t.step(0):
        pass
    with pytest.raises(ValueError):
        t.log(0, {"train/labels": 3})
    t.log(1, {"train/loss": 4., "valid": 64})
    t.probe(lambda i: pytest.fail("unexpected probe"))
    out = t.finish(dict(result(s), raw_labels=[0], data=s["data"], private_path="private"))
    assert out["peak_gib"] == [9] and out["capacity_gib"] == [32]
    assert out["rank_imbalance_pct"] == 0
    assert not out["run_url"] and out["peak_scope"] == ["runtime_process"]
    assert not set(out).intersection(("raw_labels", "data", "private_path", "output"))
    assert "private" not in (tmp_path/"result.json").read_text()
    assert json.loads((tmp_path/"history.ndjson").read_text())["train/step"] == 1


class Capture:
    def __init__(self, device, name, total_steps, **options):
        self.profile_dir = Path(options["profile_dir"])
        self.total = total_steps
        assert options["start_step"] == 0 and options["active_steps"] == total_steps

    def __enter__(self):
        f = self.profile_dir/"test.xplane.pb"
        f.touch()
        (self.profile_dir/"link.xplane.pb").symlink_to(f.name)
        return self

    def __exit__(self, *args):
        pass

    def step_context(self, i, label):
        assert 0 <= i < self.total
        return nullcontext()

    def log_to_wandb(self, run, perf_tracker, title):
        assert self.total == len(perf_tracker.step_ms) == 5
        (self.profile_dir/"xprof_summary.json").write_text("{}")
        for name in report.PLOTS:
            Image.new("RGB", (5, 4)).save(self.profile_dir/name)
        if run:
            run.log_artifact("trace")
        return {"xprof/duty_cycle_pct": 43., **perf_tracker.summary()}


@pytest.mark.parametrize("memory,scope", [
    (dict(peakStats={"peakBytesInUse": str(12*2**30)}), "xprof_probe"),
    (dict(peakBytesUsageLifetime=12*2**30), "xprof_lifetime"),
    (dict(peakStats={"peakBytesInUse": 8*2**30}, peakBytesUsageLifetime="12884901888"), "xprof_lifetime"),
    (dict(peakStats={"peakBytesInUse": 12*2**30}, peakBytesUsageLifetime=12*2**30), "xprof_lifetime"),
    (dict(peakStats={"peakBytesInUse": 12*2**30}, peakBytesUsageLifetime=8*2**30), "xprof_probe"),
    (dict(memoryProfileSnapshots=[{"bytesInUse": 4}]), "unavailable"),
])
def test_disposable_probe_separate_from_trace(tmp_path, memory, scope, monkeypatch):
    monkeypatch.setattr(log.wb, "XProfCapture", Capture)
    paths = []
    def read(files, tool):
        assert len(files) == 1 and tool == "memory_profile"
        paths.append(Path(files[0]))
        return {"memoryProfilePerAllocator": {"0": {"profileSummary": dict(memory, memoryCapacity=30*2**30)}}}
    monkeypatch.setattr(log.wb, "_run_xprof_tool", read)
    s = spec(tmp_path, "profile", images=320)
    t = log.Tracker41(s, CPU)
    t.start()
    for i in range(5):
        with t.step(i):
            pass
    calls = []
    t.probe(calls.append)
    out = t.finish(result(s))
    assert calls == [0] and not paths[0].parent.exists()
    assert out["peak_scope"] == [scope] and out["peak_gib"] == [None if scope == "unavailable" else 12.]
    assert out["peak_reliable"] == (scope == "xprof_lifetime")
    assert out["trace_count"] == 1
    assert out["profile_complete"] and (tmp_path/"profile"/"test.xplane.pb").exists()
    assert out["xprof"]["perf/total_steps"] == 5
    assert "perf/compile_warmup_ms" not in out["xprof"]


def test_four_rank_slots_and_scope(monkeypatch):
    ctx = SimpleNamespace(device=CPU.device, rank=2, world_size=4)
    def gather(t):
        assert t[2].tolist() == [9, 30, 3, 2]
        return torch.tensor([[5,30,1,2], [6,30,2,2], [9,30,3,2], [8,30,4,3]])
    monkeypatch.setattr(log, "all_reduce_sum", gather)
    out = log._ranks(ctx, 3., (9., 30., 2))
    assert out["peak_gib"] == [5, 6, 9, 8] and out["peak_scope"][-1] == "xprof_lifetime"


@pytest.mark.parametrize("failure", ["run", "sweep", "none"])
def test_agent_binding_and_objective(tmp_path, monkeypatch, failure):
    s = spec(tmp_path, "tune")
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("WANDB_SWEEP_ID", "grid")
    monkeypatch.setenv("WANDB_RUN_ID", "agent")
    run = Mock(id="wrong" if failure == "run" else "agent", sweep_id="bad" if failure == "sweep" else "grid",
               settings=SimpleNamespace(mode="online"), summary={}, url="https://example.invalid/runs/agent")
    def opened(**opts):
        assert "data" not in opts["config"] and "output" not in opts["config"] and "run_id" not in opts
        assert not sys.argv[1:]
        return run
    monkeypatch.setattr(log.wb, "init_wandb_run", opened)
    t = log.Tracker41(s, CPU)
    state = dict(result(s), ce=4., top1_pct=2., top5_pct=12.)
    if failure != "none":
        with pytest.raises(RuntimeError, match="Wrong W&B"):
            t.finish(state)
        run.finish.assert_called_once_with(exit_code=1)
        assert not (tmp_path/"result.json").exists()
    else:
        r = t.finish(state)
        assert r["run_id"] == "agent" and r["sweep_id"] == "grid"
        assert run.summary["tuning/cross_entropy"] == 4.
        assert [Path(c.args[0]).name for c in run.save.call_args_list] == ["result.json"]
        run.finish.assert_called_once_with(exit_code=0)


def _write(path, d):
    path.write_text(json.dumps(d))


def _seal(out, r):
    _write(out/"result.json", r)
    _write(out/"receipt.json", dict(status="ok", exit_code=0, wall_seconds=r["seconds"]+40,
                                    spec_sha256=report._sha(out/"spec.json"),
                                    result_sha256=report._sha(out/"result.json")))


def _trial(root, name, mode, rate, **kw):
    out = root/name
    out.mkdir(parents=True)
    s = spec(out, mode, name=name, **kw)
    _write(out/"spec.json", s)
    r = dict(result(s, rate), peak_gib=[11., 12., 13., 12.5], capacity_gib=[31.24]*4,
             peak_scope=["runtime_process"]*4, rank_imbalance_pct=2.1, probe_seconds=1.,
             timings=dict(loader=.1, transfer=.2, update=10., metrics=.4, sync=.5, setup_including_warmup=3.))
    full, tail = divmod(s["images"], s["batch"] * 4)
    r.update({k: s[k] for k in log._PUBLIC}, updates=full + bool(tail))
    for i in range(4):
        r["timings"][f"rank{i}_images"] = full*s["batch"] + min(s["batch"], max(0, tail-i*s["batch"]))
        r["timings"][f"rank{i}_seconds"] = r["seconds"] * (1-.01*i)
    if mode in ("smoke", "restore"):
        r["replay_verified"] = 1
    _seal(out, r)
    return out, r


def _journal(root):
    path = root/"history.ndjson"
    events = [
        {"step": 0, "val/seconds": 32.5},
        {"step": 1, "train/loss": 6.9, "train/images_per_second": 32., "train/window_images": 64},
        {"step": 100, "train/loss": 6.6, "train/images_per_second": 64., "train/window_images": 6336},
        {"step": 100, "checkpoint/seconds": 8},
        {"step": 200, "train/loss": 9., "train/images_per_second": 40., "train/window_images": 6400},
        {"step": 100, "train/starting_update": 100},
        {"step": 150, "train/loss": 6.4, "train/images_per_second": 64., "train/window_images": 3200},
    ]
    path.write_text("".join(json.dumps(e)+"\n" for e in events)+'{"step":')
    return path


def _study(root):
    wins = {}
    for i in range(1, 7):
        for arm in "AB":
            _trial(root, f"sync-dense-{i}-{arm}", "confirm", 104 if arm == "B" else 100,
                   arm=arm, images=7680, offset=i*7680, pair=i, variant="scheduled" if arm == "B" else "reference")
    for phase in report.PHASES:
        for n in (16, 24, 32, 40, 48):
            _trial(root, f"batch-{phase}-{n}", "screen", 94+n, batch=n, phase=phase)
        for variant in report.VARIANTS[1:]:
            _trial(root, f"{variant}-{phase}", "screen", 174., variant=variant, batch=32, phase=phase)
        for arm in "AB":
            selected = arm == "B"
            options = dict(variant="scheduled" if selected else "reference", batch=32 if selected else 16)
            for i in range(1, 7):
                gain = 4 if phase == "grpo6" else 10+i
                _trial(root, f"primary-{phase}-{i}-{arm}", "confirm", 100+gain*selected, phase=phase,
                       arm=arm, images=7680, offset=(6+6*report.PHASES.index(phase)+i)*7680, pair=i, **options)
            if phase == "grpo6":
                options = dict(variant="reference", batch=16)
            folder, profile = _trial(root, f"profile-{phase}-{arm}", "profile", 100,
                                     arm=arm, phase=phase, images=5*4*options["batch"], **options)
            profile.update(xprof={"perf/mean_step_ms": 308., "xprof/peak_hbm_gib": 13.1,
                                  "xprof/duty_cycle_pct": 50., "xprof/hbm_bw_gibs": 318.,
                                  "xprof/roofline_efficiency_pct": 20.}, profile_complete=True)
            _seal(folder, profile)
            (folder/"profile").mkdir()
            for name in report.PLOTS:
                Image.new("RGB", (6, 4)).save(folder/"profile"/name)
        wins[phase] = dict(options, features=[], ips=100 if phase == "grpo6" else 6/sum(1/(110+i) for i in range(1, 7)))
    _write(root/"winner.json", wins)
    for mode, count in (("tune", 61440), ("verify", 245760)):
        for i, (lr, wd) in enumerate(report.LEVELS, 1):
            if mode == "verify" and i not in (3, 4):
                continue
            folder, row = _trial(root, f"{mode}-H{i}", mode, 100, images=count, lr=lr, weight_decay=wd,
                                 variant="scheduled", batch=32)
            ce = 3. if i == 4 else 4.
            _seal(folder, dict(row, top1_pct=10., top5_pct=25., ce=ce))
            if mode == "verify":
                ids = np.arange(5000)
                if i == 4:
                    ids = ids[::-1]
                np.savez(folder/"predictions.npz", rows=ids, correct=ids < 500, ce=np.full(5000, ce))
    _write(root/"sweep.json", dict(status="complete", challenger="H4", recommendation="H4", elapsed_seconds=9000.))


def test_bootstrap_and_guard():
    rows = [dict(status="ok", images=7680, phase="dense", seed=42, arm=arm, pair=i, offset=i*7680,
                 batch=16, variant="reference" if arm == "A" else "scheduled", safe=True,
                 seconds=7680/rate, ips=rate)
            for i in range(1, 7) for arm, rate in (("A",100.), ("B",105. if i == 6 else 110.))]
    a = report._paired(rows)
    assert report.fmt(a["a_ips"]) == "100.00" and report.fmt(a["low"]) != "—"
    assert a["decision"] == "A" and a["low"] > 1.05 and len(a["ratios"]) == 6
    assert report._paired(rows[:-1])["decision"] == "incomplete"
    rows[-1]["offset"] += 1
    assert report._paired(rows)["decision"] == "unmatched"


def test_full_cli_and_public_inventory(tmp_path, monkeypatch):
    root = tmp_path/"root"
    _study(root)
    path = _journal(root)
    original = path.read_bytes()
    dest = tmp_path/"figures"
    monkeypatch.setattr(sys, "argv", ["report", "--root", str(root), "--output", str(dest), "--history40", str(path)])
    report.main()
    assert path.read_bytes() == original
    summary = (dest/"report41.json").read_text()
    assert str(root) not in summary and "private" not in summary and "predictions.npz" not in summary
    data = json.loads(summary)
    assert data["history40"]["committed"] == 100 and data["history40"]["last"] == 150
    assert data["history40"]["ips"] == pytest.approx(9600/151)
    assert data["optimizer"]["decision"] == "H4" and data["optimizer"]["ce"]["delta"] == -1
    assert data["optimizer"]["top1_pp"]["low"] == 0.
    assert data["comparisons"]["dense"]["decision"] == "B"
    assert data["comparisons"]["sync"]["decision"] == "A"
    assert data["comparisons"]["grpo6"]["decision"] == "A"
    b_profiles = {t["phase"]: t["profile_setting"] for t in data["trials"] if t["mode"] == "profile" and t["arm"] == "B"}
    assert b_profiles == dict(dense="Selected", grpo6="Repeat of A", grpo18="Selected", grpo37="Selected")
    fresh = data["forecast"]["fresh"]
    assert fresh["reference_hours"] == pytest.approx(35*1281167/100/3600)
    assert sum(fresh["examples"].values()) == 35 * 1281167
    assert fresh["examples"]["dense"] - data["forecast"]["continue"]["examples"]["dense"] == 6400
    inventory = json.loads((dest/"figures.json").read_text())
    assert len(inventory["panels"]) == 7 and len(inventory["media"]) == 24
    for e in [*inventory["panels"], *inventory["media"], inventory["pdf"]]:
        assert report._sha(dest/e["path"]) == e["sha256"]
    assert (dest/"report41.pdf").read_bytes().startswith(b"%PDF")
    assert Image.open(dest/"review-1.png").size == (2304, 1584)


def test_partial_and_mismatched_evidence(tmp_path):
    folder, r = _trial(tmp_path, "attempt", "screen", 72.)
    _seal(folder, dict(r, peak_gib=[12., None, 12., 12.]))
    data = report.analyze(tmp_path)
    assert not data["trials"][0]["safe"]
    assert data["forecast"]["fresh"]["selected_hours"] is None
    _write(folder/"receipt.json", dict(status="ok", result_sha256="0"*64))
    with pytest.raises(ValueError, match="Altered"):
        report.analyze(tmp_path)


@pytest.mark.parametrize("defect", ["receipt", "status", "exit_code", "missing_exit", "spec_sha256", "result_sha256",
                                    "counts", "wall", "probe_only", "no_probe_time"])
def test_unverified_window_blocks_selection(tmp_path, defect):
    for i in range(1, 7):
        for arm in "AB":
            folder, r = _trial(tmp_path, f"primary-dense-{i}-{arm}", "confirm", 111 if arm == "B" else 100,
                               images=7680, offset=7680*i, pair=i, arm=arm,
                               variant="scheduled" if arm == "B" else "reference")
    assert report.analyze(tmp_path)["comparisons"]["dense"]["decision"] == "B"
    path = folder/"receipt.json"
    receipt = json.loads(path.read_bytes())
    if defect == "receipt":
        path.unlink()
    elif defect in ("status", "exit_code", "missing_exit", "spec_sha256", "result_sha256"):
        if defect == "exit_code":
            receipt["exit_code"] = 1
        elif defect == "status":
            receipt["status"] = "worker_failed"
        else:
            receipt.pop("exit_code" if defect == "missing_exit" else defect)
        _write(path, receipt)
    else:
        if defect == "counts":
            r["timings"]["rank0_images"] += 1
            r["timings"]["rank1_images"] -= 1
        elif defect == "wall":
            r["timings"]["rank3_seconds"] += 100
        elif defect == "probe_only":
            r["peak_scope"][1] = "xprof_probe"
        else:
            r["peak_scope"][1] = "xprof_lifetime"
            del r["probe_seconds"]
        _seal(folder, r)
    data = report.analyze(tmp_path)
    assert data["comparisons"]["dense"]["decision"] == "incomplete"
    assert data["optimizer"]["decision"] == "inconclusive"
    assert data["forecast"]["fresh"]["selected"]["dense"] is None


def test_profile_challenger_and_masked_counts(tmp_path):
    for i in range(1, 7):
        for arm in "AB":
            _trial(tmp_path, f"primary-dense-{i}-{arm}", "confirm", 102 if arm == "B" else 100,
                   images=7680, offset=7680*i, pair=i, arm=arm, variant="scheduled" if arm == "B" else "reference")
    _trial(tmp_path, "profile-dense-B", "profile", 100, arm="B", images=320, variant="scheduled")
    folder, r = _trial(tmp_path, "tail", "smoke", 50, images=79)
    r["peak_scope"] = ["xprof_lifetime"] * 4
    _seal(folder, r)
    rows = {t["name"]: t for t in report.analyze(tmp_path)["trials"]}
    assert rows["tail"]["safe"] and rows["tail"]["timings"]["rank3_images"] == 16
    assert rows["profile-dense-B"]["profile_setting"] == "Challenger"


def test_standalone_probe_smoke_is_diagnostic_only(tmp_path):
    out, r = _trial(tmp_path, "smoke-dense", "smoke", 100, images=79, warmup=0)
    r.update(peak_scope=["xprof_probe"]*4, probe_seconds=1.)
    _seal(out, r)
    path = out/"receipt.json"
    receipt = json.loads(path.read_bytes())
    _write(path, dict(receipt, scope="smoke"))
    row, = report.analyze(tmp_path)["trials"]
    assert row["status"] == "ok" and not row["safe"] and not row["peak_reliable"]
    _write(path, dict(receipt, scope="all"))
    row, = report.analyze(tmp_path)["trials"]
    assert row["status"] == "missing_peak" and not row["safe"]


def test_profile_parser_limits_remain_visible_even_with_complete_artifact(tmp_path):
    folder, _ = _trial(tmp_path, "profile-dense-A", "profile", 100, arm="A", images=320)
    assert report.parser_warnings(tmp_path, folder) is None
    _write(tmp_path/"profile-warnings.json", {folder.name: {"count": 1}})
    assert report._trials(tmp_path)[0]["trace_limit_warnings"] == 1
    (folder/"launch.log").write_bytes(b"other output\n")
    assert report.parser_warnings(tmp_path, folder) == 0
    (folder/"launch.log").write_bytes(b"Hit maximum event limit of 1000000, truncating trace parsing\n")
    assert report.parser_warnings(tmp_path, folder) == 1
