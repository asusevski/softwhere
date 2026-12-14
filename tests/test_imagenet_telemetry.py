"""Offline CPU tests of ImageNet-1K evidence, including restart and rank ownership."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lookwhere import imagenet_telemetry as telemetry

wb = telemetry.wb
Tracker = telemetry.Tracker
CPU = SimpleNamespace(device=torch.device("cpu"), is_main=True, enabled=False)
WORKER = SimpleNamespace(device=CPU.device, is_main=False, enabled=True)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    monkeypatch.delenv("SOFTWHERE_BENCHMARK_RESULT", raising=False)
    monkeypatch.setattr(wb, "init_wandb_run", Mock(side_effect=AssertionError("unexpected SDK call")))
    monkeypatch.setattr(wb, "finish_distributed_run", Mock())
    monkeypatch.setattr(wb.wandb, "teardown", Mock())


@pytest.fixture
def runs(monkeypatch):
    created = []

    def start(**kwargs):
        assert sys.argv[1:] == []
        assert os.environ["WANDB_CONSOLE"] == "off"
        assert os.environ["WANDB__DISABLE_META"] == "true"
        run = Mock(id=kwargs["run_id"], settings=SimpleNamespace(mode=os.environ["WANDB_MODE"]),
                   summary={}, url="https://example.invalid/runs/" + kwargs["run_id"], options=kwargs)
        run.log_artifact.return_value.wait.return_value = SimpleNamespace(
            id="artifact-id", url=run.url + "/artifacts/example", state="COMMITTED")
        created.append(run)
        return run

    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setattr(wb, "init_wandb_run", start)
    monkeypatch.setenv("WANDB_LOG_ARTIFACT", "1")
    monkeypatch.setattr(wb.wandb, "Artifact", Mock())
    monkeypatch.setattr(wb, "log_checkpoint_artifact", Mock(wraps=wb.log_checkpoint_artifact))
    monkeypatch.setattr(wb.wandb, "Image", Mock(return_value="image"))
    return created


def test_training_and_rollback(tmp_path, runs, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["imagenet_train.py", "--root", "/private"])
    log = tmp_path / "history.ndjson"
    cfg = dict(seed=42, grid_stages=[6, 18, 37], dino_sha256="a" * 64, root="/private",
               data="/private", nested={"path": "private"}, token=123, users=list(range(20)))
    first = Tracker(tmp_path, cfg, CPU)
    first.log(1, {"train/loss": 4.0, "train/images_per_second": 64.5})
    first.log(3, {"val/top1_pct": 99.0})
    first.finish(False)
    assert sys.argv[1:] == ["--root", "/private"]
    assert runs[0].options["config"] == dict(seed=42, grid_stages=[6, 18, 37], dino_sha256="a" * 64, phase="train", hostname="four-chip-v6e")
    runs[0].finish.assert_called_once_with(exit_code=1)
    runs[0].log.assert_any_call({"train/step": 1, "train/loss": 4.0, "train/images_per_second": 64.5})
    with log.open("ab") as f:
        f.write(b'{"step":')
    resumed = Tracker(tmp_path, cfg, CPU)
    resumed.log(2, {"train/keep": 130, "train/reward": -1.5, "train/loss": 3.0})
    scores = {"val/top1_pct": 50.0, "val/top5_pct": 70.0, "val/mean_k": 136, "val/mean_capacity": 256,
              "val/disjoint_top1_pct": 49.0, "val/disjoint_top5_pct": 69.0, "val/images_per_second": 80.0,
              "val/ce": 2.5, "val/seconds": 10.2, "timing/epoch_seconds": 86.0}
    resumed.log(2, scores)
    resumed.log(2, scores)
    resumed.finish(True)
    resumed.finish(True)
    run = runs[1]
    assert run.options["resume"] == "allow" and run.id == runs[0].id
    run.log.assert_any_call({"train/step": 2, **scores})
    run.finish.assert_called_once_with(exit_code=0)
    assert [json.loads(row)["step"] for row in log.read_text().splitlines()] == [1, 3, 2, 2]
    assert list(telemetry._read_history(log)) == [1, 2]
    receipt = json.loads((tmp_path / "telemetry.json").read_text())
    assert receipt["wandb_url"] == run.url and receipt["success"] is True
    assert receipt["summary"] == run.summary
    assert run.summary["final/best_top1_pct"] == 50.0
    assert run.summary["final/train/loss"] == 3.0
    assert run.summary["final/val/disjoint_top1_pct"] == 49.0
    assert (tmp_path / "progress.png").read_bytes().startswith(b"\x89PNG")
    assert {Path(c.args[0]).name for c in run.save.call_args_list} == {"telemetry.json", "progress.png", log.name}
    wb.log_checkpoint_artifact.assert_not_called()
    assert wb.wandb.teardown.call_count == 2


def test_only_weights_milestones(tmp_path, runs):
    folder = tmp_path / "recovery"
    folder.mkdir()
    tracker = Tracker(tmp_path, {}, CPU)
    tracker.log(0, {"train/starting_update": 0})
    for step, name in ((300285, "warmup"), (700665, "final")):
        path = folder / f"{name}.pt"
        path.touch()
        with pytest.raises(ValueError):
            tracker.log(step - 1, {"checkpoint/milestone": name})
        with pytest.raises(ValueError):
            tracker.log(step, {"checkpoint/milestone": name, "checkpoint/path": folder / "checkpoint-0.pt"})
        tracker.log(step, {"checkpoint/milestone": True, "checkpoint/seconds": 1.2})
        tracker.log(step, {"checkpoint/milestone": name, "checkpoint/path": path})
        tracker.log(step, {"checkpoint/milestone": name})
        assert wb.log_checkpoint_artifact.call_args.args[1] == path
        wb.wandb.Artifact.return_value.add_file.assert_called_with(str(path), name=path.name)
    tracker.finish(True)
    assert wb.log_checkpoint_artifact.call_count == 2
    assert str(tmp_path) not in (tmp_path / "history.ndjson").read_text()


@pytest.mark.parametrize("metrics", [{"train/loss": float("nan")}, {"train/loss": [1, 2]},
                                     {"train/phase": "/private"}, {"api_key": 42}, {"train/step": 1}])
def test_invalid_public_metrics(tmp_path, metrics):
    tracker = Tracker(tmp_path, {}, CPU)
    with pytest.raises(ValueError):
        tracker.log(1, metrics)
    assert not list(tmp_path.iterdir())


def test_disabled_cpu_and_nonmain(tmp_path):
    tracker = Tracker(tmp_path, {}, CPU)
    seen = []
    receipt = tracker.profile("dense", seen.append)
    assert seen == list(range(8))
    assert receipt["xprof"] is False and receipt["wandb_url"] is None
    assert receipt["pngs"] == ["perf_step_latency.png"]
    assert receipt["metrics"]["perf/total_steps"] == 8
    with pytest.raises(RuntimeError):
        tracker.log(1, {"train/loss": 0.1})
    tracker.finish(True)
    out = tmp_path / "worker"
    worker = Tracker(out, {}, WORKER)
    worker.log(1, {"train/loss": 0.1})
    worker.finish(True)
    seen.clear()
    peer = Tracker(out, {}, WORKER)
    assert peer.profile("grpo", seen.append) is None
    peer.finish(True)
    assert not out.exists() and seen == list(range(8))
    assert wb.finish_distributed_run.call_count == 2


def test_distinct_profile_jobs(tmp_path, runs, monkeypatch):
    events = []

    class Capture:
        def __init__(self, device, name, total, **opts):
            assert total == 8 and opts["start_step"] == 3 and opts["active_steps"] == 5
            self.path = opts["profile_dir"]

        def __enter__(self):
            events.append("start")

        def __exit__(self, *unused):
            events.append("stop")

        @contextmanager
        def step_context(self, i, label):
            assert i in range(3, 8)
            yield

        def log_to_wandb(self, run, perf_tracker, title):
            assert perf_tracker.total_images == 8 * 16
            for name in ("trace.xplane.pb", "xprof_summary.json", "perf_step_latency.png",
                         "xprof_dashboard.png", "xprof_roofline.png"):
                (self.path / name).touch()
            run.log_artifact("trace")
            return {"xprof/duty_cycle_pct": 90.0}

    monkeypatch.setattr(wb, "XProfCapture", Capture)
    monkeypatch.setenv("WANDB_LOG_XPROF_ARTIFACT", "1")
    phases = ["dense", "grpo6", "grpo18", "grpo37", "grpo37"]
    tracker = Tracker(tmp_path, {"batch_per_rank": 16}, CPU)
    for phase in phases:
        receipt = tracker.profile(phase, events.append)
        assert receipt["phase"] == phase
        run = runs[-1]
        assert receipt["artifact"] == f"xprof-{run.id}" and receipt["wandb_url"] == run.url
        assert receipt["artifact_url"] == run.url + "/artifacts/example"
        assert receipt["metrics"]["xprof/duty_cycle_pct"] == 90.0
        assert len(receipt["pngs"]) == 3 and run.options["job_type"] == "imagenet-profile"
        run.finish.assert_called_once_with(exit_code=0)
    tracker.finish(True)
    assert events == [0, 1, 2, "start", 3, 4, 5, 6, 7, "stop"] * len(phases)
    assert len(list(tmp_path.glob("profiles/*/receipt.json"))) == len(phases)
    assert not (tmp_path / "history.ndjson").exists()
    monkeypatch.setenv("WANDB_MODE", "offline")
    train = Tracker(tmp_path, {}, CPU)
    train.log(1, {"train/epoch": 1})
    train.finish(True)
    assert len({run.id for run in runs}) == len(phases) + 1
    assert runs[-1].options["job_type"] == "imagenet-train"
    assert json.loads((tmp_path / "telemetry.json").read_text())["wandb_url"] is None


def test_disabled_writes_local_journal_only(tmp_path, runs):
    tracker = Tracker(tmp_path, {}, CPU, enabled=False)
    tracker.log(50, {"train/phase": "dense", "train/epoch": 1})
    with pytest.raises(ValueError):
        tracker.log(49, {"train/epoch": 1})
    tracker.finish(True)
    assert not runs
    assert json.loads((tmp_path / "history.ndjson").read_text())["step"] == 50
    assert json.loads((tmp_path / "telemetry.json").read_text())["wandb_url"] is None


def test_render_error_still_closes_uploader(tmp_path, runs, monkeypatch):
    monkeypatch.setattr(telemetry, "_progress", Mock(side_effect=OSError("plot failed")))
    tracker = Tracker(tmp_path, {}, CPU)
    tracker.log(20, {"train/loss": 0.5})
    with pytest.raises(OSError, match="plot failed"):
        tracker.finish(True)
    runs[0].finish.assert_called_once_with(exit_code=1)
    wb.wandb.teardown.assert_called_once()


def test_failed_profile_and_service_order(tmp_path, runs, monkeypatch):
    fail = Mock(side_effect=RuntimeError("parse failed"))
    monkeypatch.setattr(wb.XProfCapture, "log_to_wandb", fail)
    tracker = Tracker(tmp_path, {}, CPU)
    with pytest.raises(RuntimeError, match="parse failed"):
        tracker.profile("warmup", lambda i: None)
    tracker.finish(False)
    runs[0].finish.assert_called_once_with(exit_code=1)
    wb.wandb.teardown.assert_called_once()
    assert not list(tmp_path.glob("profiles/*/receipt.json"))


def test_resume_after_journal_before_submission(tmp_path, runs, monkeypatch):
    folder = tmp_path / "recovery"
    folder.mkdir()
    (folder / "warmup.pt").touch()
    (folder / "final.pt").touch()  # future weights must not be submitted
    state = tmp_path / "telemetry.json"
    first = Tracker(tmp_path, {}, CPU)
    first.log(0, {"train/starting_update": 0})
    monkeypatch.setenv("WANDB_LOG_ARTIFACT", "0")
    with pytest.raises(RuntimeError, match="Missing W&B artifact"):
        first.log(300285, {"checkpoint/milestone": True})
    first.finish(False)
    assert "warmup" in (tmp_path / "history.ndjson").read_text()
    assert not json.loads(state.read_text())["confirmed_milestones"]

    monkeypatch.setenv("WANDB_LOG_ARTIFACT", "1")
    retry = Tracker(tmp_path, {}, CPU)
    retry.log(302000, {"train/starting_update": 302000})
    retry.finish(True)
    runs[-1].log_artifact.return_value.wait.assert_called_once()
    ack = json.loads(state.read_text())["confirmed_milestones"]
    assert list(ack) == ["warmup"] and ack["warmup"]["id"] == "artifact-id"
    assert ack["warmup"]["step"] == 300285

    final = Tracker(tmp_path, {}, CPU)
    final.log(700665, {"train/starting_update": 700665})
    final.log(700665, {"checkpoint/milestone": True})
    final.finish(True)
    runs[-1].log_artifact.assert_called_once()
    assert set(json.loads(state.read_text())["confirmed_milestones"]) == {"warmup", "final"}


def test_uncommitted_upload_retried_at_identical_step(tmp_path, runs):
    path = tmp_path / "recovery" / "warmup.pt"
    path.parent.mkdir()
    path.touch()
    first = Tracker(tmp_path, {}, CPU)
    first.log(0, {"train/starting_update": 0})
    runs[0].log_artifact.return_value.wait.return_value.state = "PENDING"
    with pytest.raises(RuntimeError, match="not committed"):
        first.log(300285, {"checkpoint/milestone": True})
    first.finish(False)
    retry = Tracker(tmp_path, {}, CPU)
    retry.log(300285, {"checkpoint/milestone": True})
    retry.finish(True)
    runs[-1].log_artifact.assert_called_once()
    assert (tmp_path / "history.ndjson").read_text().count("warmup") == 1


@pytest.mark.parametrize("mode", ["missing", "disabled", "offline", "no_url"])
def test_online_requires_run_and_url(tmp_path, runs, monkeypatch, mode):
    def init(**kw):
        if mode != "missing":
            return Mock(id=kw["run_id"], settings=SimpleNamespace(mode="online" if mode == "no_url" else mode),
                        url=None)

    monkeypatch.setattr(wb, "init_wandb_run", init)
    tracker = Tracker(tmp_path, {}, CPU)
    with pytest.raises(RuntimeError, match="W&B"):
        tracker.log(0, {"train/starting_update": 0})
    tracker.finish(False)
    assert not (tmp_path / "telemetry.json").exists()


def test_evidence_rejection_cannot_report_success(tmp_path, runs):
    tracker = Tracker(tmp_path, {}, CPU)
    tracker.log(0, {"train/starting_update": 0})
    runs[0].save.return_value = []
    with pytest.raises(RuntimeError, match="evidence"):
        tracker.finish(True)
    runs[0].finish.assert_called_once_with(exit_code=1)
    assert json.loads((tmp_path / "telemetry.json").read_text())["success"] is False
    assert not runs[0].summary.get("final/success")


def test_missing_xprof_submission_fails_online(tmp_path, runs, monkeypatch):
    def missing(capture, run, **kwargs):
        (capture.profile_dir / "trace.xplane.pb").touch()
        (capture.profile_dir / "xprof_summary.json").touch()
        return {}

    monkeypatch.setattr(wb.XProfCapture, "log_to_wandb", missing)
    tracker = Tracker(tmp_path, {}, CPU)
    with pytest.raises(RuntimeError, match="Missing W&B artifact"):
        tracker.profile("grpo6", lambda i: None)
    tracker.finish(False)
    runs[0].finish.assert_called_once_with(exit_code=1)
    assert not list(tmp_path.glob("profiles/*/receipt.json"))


def test_offline_milestone_needs_online_confirmation(tmp_path, runs, monkeypatch):
    path = tmp_path / "recovery" / "warmup.pt"
    path.parent.mkdir()
    path.touch()
    monkeypatch.setenv("WANDB_MODE", "offline")
    offline = Tracker(tmp_path, {}, CPU)
    offline.log(300285, {"checkpoint/milestone": True})
    offline.finish(True)
    runs[0].log_artifact.return_value.wait.assert_not_called()
    state = tmp_path / "telemetry.json"
    assert not json.loads(state.read_text())["confirmed_milestones"]
    monkeypatch.setenv("WANDB_MODE", "online")
    online = Tracker(tmp_path, {}, CPU)
    online.log(302000, {"train/starting_update": 302000})
    online.finish(True)
    assert json.loads(state.read_text())["confirmed_milestones"]["warmup"]["url"]


def test_milestone_metadata_uses_weight_sha_and_stored_sampling(tmp_path):
    import hashlib

    from lookwhere.imagenet_telemetry import _weights_metadata
    from tpu.rank_checkpoint import state_digest

    p = tmp_path / "warmup.pt"
    p.write_bytes(b"pinned weight example")
    meta = dict(temperature=1., logit_offset=3., sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    index = dict(completed=350000, sha256="rolling", milestones={"warmup": meta})
    index["index_sha256"] = state_digest(index)
    (tmp_path / "latest.json").write_text(json.dumps(index))
    assert _weights_metadata(p, 300285) == dict(meta, step=300285)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        _weights_metadata(p, 300285)
