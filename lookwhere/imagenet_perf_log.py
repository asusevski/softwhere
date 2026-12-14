"""Rank-local counters and deferred rank-zero logging for disposable ImageNet trials."""

from contextlib import ExitStack, contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import sys
import time
import tempfile

import torch

if __package__:
    from . import imagenet_telemetry as base
    from .device_utils import all_reduce_sum, synchronize
else:
    import imagenet_telemetry as base
    from device_utils import all_reduce_sum, synchronize

wb = base.wb
_PUBLIC = ("name", "mode", "phase", "batch", "variant", "features", "seed", "images",
           "warmup", "pair", "arm", "lr", "weight_decay")
_PRIVATE = re.compile(r"(^|[/_])(rows?|ids?|labels?|targets?|predictions?|data|inputs?|samples?)([/_]|$)", re.I)


def _numeric(metrics):
    """Only named scalar aggregates can enter history or W&B."""
    return {k: v for k, v in metrics.items() if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_/.-]*", k)
            and not base._PRIVATE.search(k) and not _PRIVATE.search(k) and base._number(v)}


def _config(spec):
    config = {k: spec[k] for k in _PUBLIC if k in spec}
    for key, value in config.items():
        values = value if key == "features" else [value]
        if not all(base._number(v) or (isinstance(v, str) and re.fullmatch(r"[\w.-]{1,128}", v)) for v in values):
            raise ValueError("Invalid public trial setting")
    return config


def _memory(device):
    """Process allocator high-water mark and total physical device capacity, in GiB."""
    if device.type != "tpu":
        return None, None

    def read(*counters):
        for counter in counters:
            try:
                value = int(counter())
                if value > 0:
                    return value / 2**30
            except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError, OSError):
                continue
        return None

    peak = read(lambda: torch.accelerator.memory.max_memory_allocated(),
                lambda: torch.tpu.max_memory_allocated())
    capacity = read(lambda: torch.accelerator.memory.get_memory_info()[1],
                    lambda: torch.tpu.mem_get_info()[1],
                    lambda: torch.tpu.get_device_properties().total_memory)
    return peak, capacity


def _probe_memory(directory):
    """Read one rank's HBM allocator only. Do not sum allocators or snapshots."""
    files = {p.resolve() for p in directory.rglob("*.xplane.pb")}
    paths = sorted(str(p) for p in files if p.is_relative_to(directory.resolve()) and p.is_file())
    profile = wb._run_xprof_tool(paths, "memory_profile") if paths else None
    allocators = (profile or {}).get("memoryProfilePerAllocator", {})
    if "0" in allocators:
        allocator = allocators["0"]
    elif len(allocators) == 1:
        allocator = next(iter(allocators.values()))
    else:
        return None, None, 0
    summary = allocator.get("profileSummary", {})
    try:
        peak = int(summary.get("peakStats", {}).get("peakBytesInUse") or 0)
        capacity = int(summary.get("memoryCapacity") or 0)
        lifetime = int(summary.get("peakBytesUsageLifetime") or 0)
    except (TypeError, ValueError):
        return None, None, 0
    high = max(peak, lifetime)
    if not 0 < high <= capacity or min(peak, lifetime) < 0:
        return None, None, 0
    # A shorter window cannot establish a process peak. A contradictory
    # lifetime below an observed allocation is also diagnostic only.
    return high / 2**30, capacity / 2**30, 3 if lifetime == high else 2


def _ranks(ctx, host_seconds, measured=None):
    # One slot per process. Only SUM is required on TorchTPU.
    peak, capacity, source = measured if measured else (*_memory(ctx.device), 1)
    slots = torch.zeros((ctx.world_size, 4), device="cpu", dtype=torch.float32)
    slots[ctx.rank] = torch.tensor([peak or 0, capacity or 0, host_seconds, source if peak else 0], device="cpu")
    peaks, caps, times, sources = all_reduce_sum(slots.to(ctx.device)).cpu().T.tolist()
    kinds = ["unavailable", "runtime_process", "xprof_probe", "xprof_lifetime"]
    return dict(peak_gib=[p or None for p in peaks], capacity_gib=[c or None for c in caps],
                peak_scope=[kinds[int(i)] for i in sources], rank_step_seconds=times)


def _open(config, ctx):
    """The native agent supplies the run ID. Do not override it with a fresh ID."""
    mode = os.getenv("WANDB_MODE", "").lower()
    if mode == "disabled":
        return None
    sweep = os.getenv("WANDB_SWEEP_ID")
    run_id = os.getenv("WANDB_RUN_ID")
    tune = config["mode"] == "tune"
    if tune != bool(sweep) or (tune and not run_id):
        raise RuntimeError("Expected W&B agent IDs for tuning only")
    old = {k: os.environ.get(k) for k in base._PRIVACY}
    os.environ.update(base._PRIVACY)
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        run = wb.init_wandb_run(name=config["name"], job_type="imagenet-perf", device=ctx.device,
                                config=config, tags=["imagenet-1k", config["mode"], config["phase"]])
    finally:
        sys.argv = argv
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    if not wb.is_wandb_active(run):
        raise RuntimeError("No active W&B run")
    actual = run.settings.mode
    if ((mode and actual != mode) or (actual == "online" and not run.url)
            or (run_id and run.id != run_id) or (getattr(run, "sweep_id", None) or None) != sweep):
        run.finish(exit_code=1)
        raise RuntimeError("Wrong W&B run, sweep or mode")
    return run


class _Recorded(wb.StepPerfTracker):
    def summary(self):
        # The worker already ran the three warmup steps before start().
        metrics = super().summary()
        metrics.pop("perf/compile_warmup_ms", None)
        return metrics


class Tracker41:
    """Call start after warmup, step around measured work, finish after the synchronized timer."""

    def __init__(self, spec, ctx):
        self.initialized = time.perf_counter()
        self.config = _config(spec)
        self.ctx, self.output = ctx, Path(spec["output"])
        self.history = []
        self.count = 0
        self.host_seconds = 0.
        self.capture = None
        self.stack = ExitStack()
        self.ranks = None

    def start(self):
        self.setup = time.perf_counter() - self.initialized
        if self.config["mode"] != "profile":
            return
        if self.config["warmup"] != 3:
            raise ValueError("XProf requires three completed warmup steps")
        if self.ctx.is_main:
            directory = self.output / "profile"
            directory.mkdir(parents=True, exist_ok=False)
            self.capture = wb.XProfCapture(self.ctx.device, self.config["name"], 5, start_step=0,
                                          active_steps=5, profile_dir=directory)
            self.stack.enter_context(self.capture)
            self.perf = _Recorded(self.ctx.device, warmup_steps=0)
        synchronize(self.ctx.device)

    @contextmanager
    def step(self, i):
        scope = self.capture.step_context(self.count, label=self.config["phase"]) if self.capture else nullcontext()
        try:
            with scope:
                if self.capture:
                    self.perf.start_step()
                start = time.perf_counter()
                yield
                if self.capture:
                    self.perf.end_step(self.count, self.config["batch"], force_sync=True)
                self.host_seconds += time.perf_counter() - start
                self.count += 1
        except BaseException:
            self.stack.close()
            raise
        if self.capture and self.count == 5:
            self.perf.stop()
            self.stack.close()

    def probe(self, callback):
        """After timing and scoring, replay one warm-shape step only if any counter is missing."""
        ctx = self.ctx
        synchronize(ctx.device)
        self.ranks = _ranks(ctx, self.host_seconds)
        if all(p and c and p <= c for p, c in zip(self.ranks["peak_gib"], self.ranks["capacity_gib"])):
            return
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"hbm-r{ctx.rank}-") as tmp:
            capture = wb.XProfCapture(ctx.device, f"hbm-r{ctx.rank}", 1, start_step=0, active_steps=1,
                                      enabled=True, profile_dir=tmp)
            if ctx.enabled:
                torch.distributed.barrier()
            with capture, capture.step_context(0, label="hbm_probe"):
                callback(0)
            synchronize(ctx.device)
            peak, cap, source = _probe_memory(Path(tmp))
        # A different rank may have needed the probe. Preserve any reliable
        # local process counter, including when only the capacity was missing.
        runtime = self.ranks["peak_gib"][ctx.rank]
        capacity = self.ranks["capacity_gib"][ctx.rank] or cap
        if runtime and capacity and (peak or 0) <= runtime <= capacity:
            peak, cap, source = runtime, capacity, 1
        self.ranks = _ranks(ctx, self.host_seconds, (peak, cap, source))
        self.ranks["probe_seconds"] = time.perf_counter() - start

    def log(self, step, metrics):
        if self.ctx.is_main:
            row = _numeric(metrics)
            if len(row) != len(metrics) or type(step) is not int:
                raise ValueError("Expected finite public aggregate metrics")
            self.history.append({**row, "train/step": step})

    def _profile(self, run):
        directory = self.capture.profile_dir
        upload = base._ArtifactRun(run) if run is not None else None
        stats = self.capture.log_to_wandb(upload, perf_tracker=self.perf,
                                         title=f"{self.config['phase']} · rank 0 · five recorded steps")
        paths = {p.resolve() for p in directory.rglob("*.xplane.pb") if p.is_file()}
        required = ["xprof_summary.json", "xprof_dashboard.png", "xprof_roofline.png", "perf_step_latency.png"]
        complete = bool(paths) and all((directory / name).is_file() for name in required)
        if self.ctx.device.type == "tpu" and not complete:
            raise RuntimeError("Incomplete XProf trace or charts")
        ack = upload.confirmation() if complete and upload else None
        return dict(profile_url=ack["url"] if ack else None, profile_id=ack["id"] if ack else None,
                    xprof=_numeric(stats), trace_count=len(paths), profile_complete=complete)

    def _publish(self, run, result, ranks):
        out = {**self.config, **_numeric(result), **ranks, "status": result["status"], "profile_url": None,
               "timings": _numeric(result.get("timings", {})), "run_url": base.Tracker._url(run)}
        out["peak_reliable"] = all(
            s in ("runtime_process", "xprof_lifetime") and p and c and 0 < p <= c
            for s, p, c in zip(out["peak_scope"], out["peak_gib"], out["capacity_gib"], strict=True)
        )
        if hasattr(self, "setup"):
            out["timings"]["setup_including_warmup"] = self.setup
        walls = [out["timings"].get(f"rank{i}_seconds") for i in range(self.ctx.world_size)]
        if all(base._number(v) and v > 0 for v in walls):
            out["rank_imbalance_pct"] = 100 * (max(walls) * len(walls) / sum(walls) - 1)
        else:
            out["rank_imbalance_pct"] = None
        if "digest" in result:
            if not re.fullmatch("[a-fA-F0-9]{64}", result["digest"]):
                raise ValueError("Invalid trial digest")
            out["digest"] = result["digest"]
        for key in ("phase", "variant", "batch", "pair", "arm", "mode", "images"):
            if key in result and result[key] != self.config[key]:
                raise ValueError("Trial result disagrees with spec")
        if not re.fullmatch(r"[\w.-]+", out["status"]):
            raise ValueError("Invalid status")
        if self.capture:
            out.update(self._profile(run))
        if self.history:
            history = self.output / "history.ndjson"
            history.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in self.history))
        if run is not None:
            out.update(run_id=run.id, sweep_id=getattr(run, "sweep_id", None))
            for row in self.history:
                run.log(row)
            metrics = {"trial/" + k: v for k, v in _numeric(out).items()}
            metrics.update({"timing/" + k: v for k, v in out["timings"].items()})
            for key in ("peak_gib", "capacity_gib", "rank_step_seconds"):
                metrics.update({f"rank{i}/{key}": v for i, v in enumerate(out[key]) if v is not None})
            if out["mode"] == "tune" and out["status"] == "ok":
                metrics["tuning/cross_entropy"] = out["ce"]
            run.log(metrics)
            run.summary.update(metrics)
        return out

    def finish(self, result):
        if self.config["mode"] == "profile" and self.count != 5:
            self.stack.close()
            raise ValueError("Expected exactly five recorded steps")
        ranks = self.ranks or _ranks(self.ctx, self.host_seconds)
        run = None
        ok = False
        path = self.output / "result.json"
        try:
            if not self.ctx.is_main:
                return
            self.output.mkdir(parents=True, exist_ok=True)
            run = _open(self.config, self.ctx)
            out = self._publish(run, result, ranks)
            base._write(path, out)
            if run is not None:
                base._save(run, path)
            ok = True
            return out
        finally:
            try:
                if run is not None:
                    run.finish(exit_code=0 if ok else 1)
            except BaseException:
                ok = False
                raise
            finally:
                if self.ctx.is_main and not ok and path.exists():
                    base._write(path, {"status": "telemetry_failed"})
                if self.ctx.enabled:
                    wb.finish_distributed_run(self.ctx)
                elif run is not None:
                    wb.wandb.teardown()
