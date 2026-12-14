"""Rank-zero ImageNet telemetry. Disposable profiles never enter training history."""

import json
import math
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import wandb_xprof as wb
from tools.imagenet_schedule import workload

_PLAN = workload()
_MILESTONES = {_PLAN["warm"]["updates"]: "warmup", _PLAN["total"]["updates"]: "final"}


# Never forward a CLI namespace, environment, dataset paths or samples to W&B.
_PHASE = re.compile(r"(?:warm(?:up)?|dense|grpo|rl|train|profile)(?:[-_]?(?:6|18|37))?")
_PRIVATE = re.compile(r"(?:path|root|dir|password|secret|token|key|credential|auth|url)", re.I)
_PRIVACY = {
    "WANDB_CONSOLE": "off", "WANDB_DISABLE_CODE": "true", "WANDB_SAVE_CODE": "false",
    "WANDB__SAVE_REQUIREMENTS": "false",
    "WANDB_DISABLE_GIT": "true", "WANDB__DISABLE_META": "true", "WANDB__DISABLE_MACHINE_INFO": "true",
}


def _number(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _config(config):
    public = {}
    for k, v in config.items():
        if not re.fullmatch(r"[a-zA-Z]\w*", k) or _PRIVATE.search(k):
            continue
        if _number(v):
            public[k] = v
        elif k in {"grid_stages", "grids"} and isinstance(v, (list, tuple)) and all(map(_number, v)):
            public[k] = v
        elif isinstance(v, str):
            digest = k.endswith(("_sha256", "_digest")) and re.fullmatch("[a-f0-9]{64}", v)
            label = v in {"AdamW", "adamw", "fp32", "bf16", "bfloat16", "float32", "tpu", "cpu"}
            if digest or label or (k == "phase" and _PHASE.fullmatch(v)):
                public[k] = v
    return public


def _write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _merge(history, row):
    # A restored checkpoint can predate the last log. Preserve the append-only
    # audit trail but drop superseded points from the charts and final metrics.
    step = row["step"]
    while history and next(reversed(history)) > step:
        history.popitem()
    history.setdefault(step, {}).update(row)


def _validate(row):
    if type(row.get("step")) is not int or row["step"] < 0:
        raise ValueError("Invalid journal update")
    for key, value in row.items():
        if _PRIVATE.search(key) or not re.fullmatch(r"[a-zA-Z][\w/.-]*", key):
            raise ValueError("Expected a public metric name")
        if key == "checkpoint/milestone" and value == _MILESTONES.get(row["step"]) and value:
            continue
        if key in {"phase", "train/phase"} and isinstance(value, str) and _PHASE.fullmatch(value):
            continue
        if not _number(value):
            raise ValueError("Log only finite aggregate metrics and public phase labels")


def _read_history(path):
    history = {}
    if path.is_symlink():
        raise ValueError("Expected a private training journal")
    if path.exists():
        with path.open("r+b") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))  # interrupted final append
                    break
                row = json.loads(line)
                _validate(row)
                _merge(history, row)
    return history


def _progress(history, path):
    panels = [
        ("Training CE (first mask in GRPO)", ("train/loss", "train/ce")),
        ("Validation accuracy (%)", ("val/top1_pct", "val/top5_pct")),
        ("Training rate (valid images/s)", ("train/images_per_second",)),
        ("Validation loss", ("val/ce", "val/loss")),
        ("GRPO reward", ("train/reward",)),
        ("Training K", ("train/keep", "train/capacity")),
        ("Validation K", ("val/mean_k", "val/mean_capacity")),
        ("Training epoch and validation time (s)", ("timing/epoch_seconds", "val/seconds")),
    ]
    series = {key: [] for _, keys in panels for key in keys}
    for step, row in history.items():
        for key in row.keys() & series.keys():
            series[key].append((step, row[key]))
    panels = [(title, keys) for title, keys in panels if any(series[k] for k in keys)]
    if not panels:
        return False
    import matplotlib.pyplot as plt

    rows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 3 * rows + .5), layout="constrained", squeeze=False)
    try:
        end = next(reversed(history))
        title = f"ImageNet-1K   /   LookThere     •     {end:,} completed global updates"
        if series["val/top1_pct"]:
            title += f"     •     Latest validation top-1 {series['val/top1_pct'][-1][1]:.2f}%"
        fig.suptitle(title, weight="bold")
        for ax, (title, keys) in zip(axes.flat, panels):
            for key, color in zip(keys, ("#155e91", "#b94717")):
                if xy := series[key]:
                    ax.plot(*zip(*xy), color=color, lw=1.25, label=key, marker="." if len(xy) < 100 else None)
            for stage in _PLAN["rl"]["stages"]:
                boundary = _PLAN["warm"]["updates"] + stage["start_update"]
                if boundary < end:
                    ax.axvline(boundary, ls=":", color="#697786", lw=.8)
            ax.set_xlim(-.01 * max(1, end), 1.01 * max(1, end))
            ax.set_title(title, loc="left", fontsize=11)
            ax.grid(alpha=.18)
            ax.legend(fontsize=8)
        if len(panels) % 2:
            axes.flat[-1].remove()
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)
    return True


class Tracker:
    """Use one tracker per job. All ranks call profile and finish, even with W&B disabled."""

    def __init__(self, output: Path, config: dict, ctx, *, enabled=True):
        self.output, self.ctx = Path(output), ctx
        self.config = _config(config)
        self.enabled = enabled and os.getenv("WANDB_MODE", "").strip().lower() != "disabled"
        self.history = None
        self.run = None
        self.training = self.profiled = self.closed = False
        self.last_step = -1
        self.logged_milestones = set()

    def _open(self, kind, run_id, resume=False):
        if not self.enabled:
            return None
        # SDK defaults may upload command-line arguments, stdout and git diffs.
        previous = {k: os.environ.get(k) for k in _PRIVACY}
        os.environ.update(_PRIVACY)
        argv, sys.argv = sys.argv, sys.argv[:1]
        try:
            run = wb.init_wandb_run(
                name=f"imagenet-{kind}", job_type="imagenet-" + ("train" if kind == "train" else "profile"),
                device=self.ctx.device, config={**self.config, "phase": kind.removeprefix("profile-")},
                tags=["lookthere", "imagenet-1k", kind],
                run_id=run_id, resume="allow" if resume and os.getenv("WANDB_MODE") != "offline" else None,
            )
        finally:
            sys.argv = argv
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        return run if wb.is_wandb_active(run) else None

    @staticmethod
    def _url(run):
        if run is not None and run.settings.mode == "online":
            print(f"[imagenet] W&B {run.url}", flush=True)
            return run.url
        return None

    def _start_training(self):
        self.output.mkdir(parents=True, exist_ok=True)
        history = _read_history(self.output / "history.ndjson")
        path = self.output / "telemetry.json"
        run_id = json.loads(path.read_text())["run_id"] if path.exists() else uuid4().hex[:12]
        if not re.fullmatch("[0-9a-f]{12}", run_id):
            raise ValueError("Invalid training receipt ID")
        self.run = self._open("train", run_id, resume=path.exists())
        self.receipt = dict(run_id=run_id, wandb_url=self._url(self.run), success=None)
        _write(path, self.receipt)
        self.history = history
        if self.run is not None:
            for prefix in ("val", "timing", "checkpoint"):
                self.run.define_metric(prefix + "/*", step_metric="train/step")

    def log(self, step: int, metrics: dict):
        """Append scalars. Log checkpoint/milestone = warmup or final after the matching save."""
        if self.closed or self.profiled:
            raise RuntimeError("Training telemetry requires a separate open tracker")
        self.training = True
        if not self.ctx.is_main:
            return
        if type(step) is not int or step < 0 or step < self.last_step:
            raise ValueError("Expected nondecreasing completed updates")
        values = dict(metrics)
        checkpoint = values.pop("checkpoint/path", None)
        milestone = values.get("checkpoint/milestone")
        if milestone or checkpoint is not None:
            name = _MILESTONES.get(step)
            expected = self.output / "recovery" / f"{name}.pt"
            if (not name or milestone not in (True, name) or (checkpoint is not None and Path(checkpoint) != expected)
                    or expected.parent.is_symlink() or expected.is_symlink() or not expected.is_file()):
                raise ValueError("Expected committed warmup or final ImageNet weights")
            checkpoint = expected
            values["checkpoint/milestone"] = name
        if "step" in values or "train/step" in values:
            raise ValueError("Pass the global update as step")
        row = {"step": step, **values}
        _validate(row)
        if self.history is None:
            self._start_training()
        self.last_step = step
        duplicate = (self.history and step == next(reversed(self.history))
                     and row.items() <= self.history[step].items())
        if not duplicate:
            with (self.output / "history.ndjson").open("ab") as f:
                f.write((json.dumps(row, allow_nan=False) + "\n").encode())
                f.flush()
                os.fsync(f.fileno())
            _merge(self.history, row)
        if self.run is not None:
            if not duplicate:
                self.run.log({"train/step": step, **values})
            # A previous process may have stopped between fsync and upload.
            if checkpoint is not None and step not in self.logged_milestones:
                wb.log_checkpoint_artifact(self.run, checkpoint, artifact_prefix="imagenet",
                                           metadata={"step": step}, aliases=("latest", f"step-{step}"))
                self.logged_milestones.add(step)

    def profile(self, phase: str, callback):
        """Call callback(i) for i=0..7 on every rank using disposable model and optimizer state."""
        if self.closed or self.training or not _PHASE.fullmatch(phase):
            raise ValueError("Expected a public phase and separate disposable profile job")
        self.profiled = True
        run_id = uuid4().hex[:12]
        directory = self.output / "profiles" / f"{phase}-{run_id}"
        ctx = self.ctx
        capture = wb.XProfCapture(ctx.device, "imagenet-" + phase, 8, start_step=3, active_steps=5,
                                  enabled=None if ctx.is_main else False, profile_dir=directory)
        perf = wb.StepPerfTracker(ctx.device, warmup_steps=3)
        batch = self.config.get("batch_per_rank", 16)

        def measure(i):
            perf.start_step()
            callback(i)
            perf.end_step(i, batch, force_sync=True)

        for i in range(3):
            measure(i)
        with capture:
            for i in range(3, 8):
                with capture.step_context(i, label="imagenet_" + phase):
                    measure(i)
        perf.stop()
        if not ctx.is_main:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        run = self._open("profile-" + phase, run_id)
        success = False
        try:
            metrics = capture.log_to_wandb(run, perf_tracker=perf, title=f"{phase} • disposable rank 0")
            pngs = sorted(p.name for p in directory.glob("*.png"))
            captured = (directory / "xprof_summary.json").is_file() and any(directory.rglob("*.xplane.pb"))
            receipt = dict(phase=phase, run_id=run_id, wandb_url=self._url(run), rank=0, batch_per_rank=batch,
                           timing_scope="disposable rank 0, synchronized local images/s",
                           warmup_steps=3, active_steps=5, disposable=True, xprof=captured, pngs=pngs,
                           metrics={k: v for k, v in metrics.items() if _number(v)})
            if captured and run is not None and wb._env_flag("WANDB_LOG_XPROF_ARTIFACT", True):
                receipt["artifact"] = f"xprof-{run.id}"
            _write(directory / "receipt.json", receipt)
            if run is not None:
                for name in ["receipt.json", *pngs] + (["xprof_summary.json"] if captured else []):
                    run.save(str(directory / name), base_path=str(directory), policy="now")
            required = {"xprof_dashboard.png", "xprof_roofline.png", "perf_step_latency.png"}
            if ctx.device.type == "tpu" and (not captured or not required.issubset(pngs)):
                raise RuntimeError("Incomplete rank-zero TPU XProf evidence")
            success = True
            return receipt
        finally:
            if run is not None:
                run.finish(exit_code=0 if success else 1)

    def _summarize(self, success):
        summary = {"final/step": self.last_step, "final/success": success}
        for row in self.history.values():
            summary.update({"final/" + k: v for k, v in row.items() if k != "step"})
            if "val/top1_pct" in row:
                summary["final/best_top1_pct"] = max(summary.get("final/best_top1_pct", 0), row["val/top1_pct"])
        path = self.output / "telemetry.json"
        chart = self.output / "progress.png"
        ready = _progress(self.history, chart)
        _write(path, {**self.receipt, "success": success, "summary": summary})
        if self.run is not None:
            self.run.summary.update(summary)
            if ready:
                self.run.log({"charts/progress": wb.wandb.Image(str(chart))})
            for file in [path, self.output / "history.ndjson"] + ([chart] if ready else []):
                self.run.save(str(file), base_path=str(self.output), policy="now")

    def finish(self, success: bool):
        """Flush and tear down the service before distributed workers leave the slice."""
        if self.closed:
            return
        self.closed = True
        done = False
        try:
            if self.history:
                self._summarize(success)
            done = success
        finally:
            try:
                if self.run is not None:
                    self.run.finish(exit_code=0 if done else 1)
            finally:
                if done and self.ctx.enabled:
                    wb.finish_distributed_run(self.ctx)
                elif self.ctx.is_main and self.enabled:
                    wb.wandb.teardown()
