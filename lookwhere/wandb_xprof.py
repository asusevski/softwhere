"""Unified Weights & Biases logging + TorchTPU / PyTorch XProf performance charts.

Designed for SoftWhere runs on Google Cloud TPU v6e (TorchTPU), CUDA GPUs, and
CPU hosts. Automatically:
- Initializes W&B with consistent project/entity/group/tags and hardware/git
  provenance, falling back gracefully to offline mode (never hanging on login)
  when credentials are not configured yet.
- Tracks step latency (separating XLA/TorchTPU compile warmup from steady-state
  steps) and image throughput.
- Captures native TPU `.xplane.pb` profiles via `torch.profiler.profile` +
  `torch.tpu.profiler.TpuProfilerConfig` (or PyTorch CPU/CUDA profiles on
  non-TPU devices) over a bounded post-warmup window.
- Parses `.xplane.pb` programmatically via `xprof.convert.raw_to_tool_data`
  into TPU Duty Cycle, Idle %, Roofline ceilings & efficiency, Top HLO Ops,
  HLO Category Breakdown, Framework Ops, and HBM Memory Timeline.
- Renders publication-grade matplotlib performance charts (4-panel XProf
  Dashboard, full-size TPU Roofline plot, and Step Latency curve), logs
  interactive `wandb.Table`s + scalar `xprof/*` & `perf/*` summary metrics for
  cross-run comparison, and archives raw `.xplane.pb` traces as W&B Artifacts.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import math
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from device_utils import DistributedContext, get_amp_dtype, synchronize

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BYTES_PER_GIB = 1024.0**3


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_info() -> dict[str, str | None]:
    info: dict[str, str | None] = {"git_sha": None, "git_branch": None}
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        info["git_sha"] = sha or None
        info["git_branch"] = branch or None
    except Exception:
        pass
    return info


def load_dotenv_files(extra_paths: list[str | Path] | None = None) -> list[Path]:
    """Load `.env` files into `os.environ` without overwriting existing vars.

    Normalizes lowercase `wandb_*` keys (such as `wandb_api_key`) to uppercase
    `WANDB_*` so the `wandb` SDK picks them up automatically. Never prints values.
    """
    candidates: list[Path] = []
    if extra_paths:
        candidates.extend(Path(p) for p in extra_paths)
    candidates.extend([
        _REPO_ROOT / ".env",
        Path("/mnt/data/softwhere/.env"),
        Path("/mnt/data/.env"),
    ])
    loaded: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            os.environ.setdefault(key, val)
            if key.lower().startswith("wandb_"):
                os.environ.setdefault(key.upper(), val)
        loaded.append(path)
    return loaded


def has_wandb_credentials() -> bool:
    """Return True when W&B API credentials are available without prompting."""
    load_dotenv_files()
    if os.environ.get("WANDB_API_KEY", "").strip():
        return True
    candidates = [
        Path.home() / ".netrc",
        Path("/mnt/data/.wandb_netrc"),
    ]
    netrc_env = os.environ.get("NETRC")
    if netrc_env:
        candidates.insert(0, Path(netrc_env))
    for path in candidates:
        try:
            if path.is_file() and "api.wandb.ai" in path.read_text(errors="ignore"):
                return True
        except OSError:
            continue
    return False


def resolve_wandb_mode(explicit_mode: str | None = None) -> str:
    """Choose W&B mode without ever hanging on interactive login prompts."""
    # Explicit mode (including YAML "online") still needs credentials from .env.
    load_dotenv_files()
    raw = explicit_mode or os.environ.get("WANDB_MODE")
    if raw and raw.strip():
        return raw.strip().lower()
    if has_wandb_credentials():
        return "online"
    print(
        "[wandb] No W&B credentials found (WANDB_API_KEY / ~/.netrc); "
        "logging in WANDB_MODE=offline. Run `wandb login` and `wandb sync <run_dir>` "
        "to upload runs and XProf charts to your team dashboard."
    )
    return "offline"


def _launch_metadata() -> dict[str, str]:
    """Describe the outer launcher and the worker without collecting raw argv or env."""
    script = Path(sys.argv[0]).name if sys.argv else ""
    # Workers can run from an output directory or be invoked with an absolute path.
    worker = next((f"{folder}/{script}" for folder in ("lookwhere", "tools", "tpu")
                   if script.endswith(".py") and (_REPO_ROOT / folder / script).is_file()), None)
    args = []
    # Only expose known numeric controls and enumerated modes. Paths, free text,
    # positional values and unknown options may contain credentials or private data.
    numeric = {"--seed", "--batch-size", "--steps", "--epochs", "--num-tokens",
               "--n-images", "--nms-dist", "--lambda-cls", "--lambda-map", "--lambda-pat"}
    for index, token in enumerate(sys.argv[1:], 1):
        if token == "--":
            break
        key, equals, value = token.partition("=")
        if not equals and index + 1 < len(sys.argv):
            value = sys.argv[index + 1]
        if ((key in numeric and re.fullmatch(r"-?\d+(?:\.\d+)?", value))
                or (key == "--mode" and value in {"smoke", "profile", "train"})
                or (key == "--recipe" and value in {"reference", "h5-b128"})):
            args.extend((key, value))

    meta = {}
    if worker:
        meta["script_command"] = shlex.join(["python", worker, *args])
    target = os.getenv("SOFTWHERE_MAKE_TARGET", "")
    launcher = os.getenv("SOFTWHERE_LAUNCHER", "")
    if re.fullmatch(
        r"exp[1-7]|cuda-micro|benchmark|sweep-imagenet|imagenet-h5-(?:smoke|profile|train)"
        r"|benchmark-imagenet(?:-smoke|-batch|-sync|-prefetch|-compile|-profile)?", target
    ):
        meta["launch_command"] = f"make {target}"
    elif (re.fullmatch(r"tpu/run_[a-z0-9_]+_study\.sh|run_exp[1-7]_[a-z0-9_]+\.sh", launcher)
          and (_REPO_ROOT / launcher).is_file()):
        command = ["./" + launcher]
        mode = os.getenv("SOFTWHERE_LAUNCH_MODE")
        if launcher == "tpu/run_imagenet_study.sh" and mode in {"smoke", "profile", "train"}:
            command.append(mode)
        meta["launch_command"] = shlex.join(command)
    elif worker and os.getenv("SOFTWHERE_DISTRIBUTED_LAUNCH") == "1":
        meta["launch_command"] = shlex.join(["./tpu/run_tpu_dist.sh", worker, *args])
    elif worker:
        meta["launch_command"] = meta["script_command"]
    return meta


def collect_runtime_metadata(
    device: torch.device | str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect hardware, package, and git provenance for W&B run config."""
    dev = torch.device(device)
    meta: dict[str, Any] = {
        "device": str(dev),
        "device_type": dev.type,
        "amp_dtype": str(get_amp_dtype(dev)),
        "torch_version": torch.__version__,
        "torch_tpu_version": _pkg_version("torch-tpu"),
        "libtpu_version": _pkg_version("libtpu"),
        "xprof_version": _pkg_version("xprof"),
        "hostname": socket.gethostname(),
        **_git_info(),
    }
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            meta["gpu_name"] = torch.cuda.get_device_name(dev)
        except Exception:
            pass
    if extra:
        meta.update(extra)
    meta.update(_launch_metadata())
    return meta


def _parse_tags(extra_tags: list[str] | tuple[str, ...] | None = None) -> list[str]:
    tags: list[str] = []
    for raw in os.environ.get("WANDB_TAGS", "").split(","):
        t = raw.strip()
        if t and t not in tags:
            tags.append(t)
    if extra_tags:
        for t in extra_tags:
            if t and t not in tags:
                tags.append(str(t))
    return tags


def finish_distributed_run(ctx: DistributedContext) -> None:
    """Finish the logging service before any TPU process leaves its slice."""
    if not ctx.enabled:
        return
    if ctx.is_main:
        # Closing a run alone leaves the W&B service teardown until atexit.
        wandb.teardown()
    torch.distributed.barrier()
    synchronize(ctx.device)


def is_wandb_active(run: Any) -> bool:
    """Return True if `run` is a live W&B run object (not None and not disabled)."""
    if run is None:
        return False
    settings = getattr(run, "settings", None)
    if settings is not None:
        mode = getattr(settings, "mode", None)
        if mode == "disabled":
            return False
    return True


def init_wandb_run(
    *,
    name: str,
    job_type: str,
    device: torch.device | str,
    config: dict[str, Any] | None = None,
    tags: list[str] | tuple[str, ...] | None = None,
    project: str | None = None,
    entity: str | None = None,
    group: str | None = None,
    mode: str | None = None,
    enabled: bool = True,
    run_id: str | None = None,
    resume: str | None = None,
):
    """Initialize a W&B run (or return a nullcontext when disabled / non-main rank)."""
    if not enabled:
        return contextlib.nullcontext(None)

    dev = torch.device(device)
    resolved_mode = resolve_wandb_mode(mode)
    wandb_dir = Path(os.environ.get("WANDB_DIR", str(_REPO_ROOT / "personal" / "wandb")))
    if resolved_mode != "disabled":
        wandb_dir.mkdir(parents=True, exist_ok=True)

    run_config = collect_runtime_metadata(dev, extra=config)
    all_tags = _parse_tags([dev.type, job_type, *(tags or [])])
    resolved_project = project or os.environ.get("WANDB_PROJECT") or "softwhere"
    resolved_entity = entity or os.environ.get("WANDB_ENTITY") or None
    resolved_group = group or os.environ.get("WANDB_GROUP") or None
    resolved_name = os.environ.get("WANDB_NAME") or name

    stats_interval = _safe_float(os.environ.get("WANDB_STATS_INTERVAL"), 2.0)
    wandb_settings = None
    if resolved_mode != "disabled" and stats_interval > 0:
        try:
            wandb_settings = wandb.Settings(x_stats_sampling_interval=stats_interval)
        except Exception:
            wandb_settings = None

    run = wandb.init(
        project=resolved_project,
        entity=resolved_entity,
        name=resolved_name,
        group=resolved_group,
        tags=all_tags or None,
        job_type=job_type,
        config=run_config,
        mode=resolved_mode,
        dir=str(wandb_dir) if resolved_mode != "disabled" else None,
        id=run_id,
        resume=resume,
        settings=wandb_settings,
    )
    if is_wandb_active(run):
        for key in ("launch_command", "script_command"):
            if key in run_config:
                run.summary[key] = run_config[key]
        run.define_metric("train/step")
        run.define_metric("train/*", step_metric="train/step")
        run.define_metric("perf/step_ms", step_metric="train/step")
        run.define_metric("perf/imgs_per_sec", step_metric="train/step")
        run.define_metric("eval/*")
        run.define_metric("xprof/*")
        run.define_metric("final/*")
    return run


# ---------------------------------------------------------------------------
# Step timing & throughput tracker
# ---------------------------------------------------------------------------


@dataclass
class StepPerfTracker:
    """Tracks per-step wall latency and image throughput across a loop."""

    device: torch.device | str
    warmup_steps: int = 3
    sync_every: int = 25
    step_indices: list[int] = field(default_factory=list)
    step_ms: list[float] = field(default_factory=list)
    imgs_per_sec: list[float] = field(default_factory=list)
    total_images: int = 0
    _loop_start: float = field(default_factory=time.perf_counter)
    _step_start: float | None = None

    _window_start: float | None = None
    _window_first_image: int = 0
    _window_end: float | None = None

    _loop_stop: float | None = None

    def stop(self) -> None:
        """Close the measured interval before separate profiling, saving or scoring."""
        if self._loop_stop is None:
            self._loop_stop = time.perf_counter()

    def start_step(self, *, measure_from: int | None = None) -> None:
        # Start after profiler teardown. Avoid per-step synchronization in the window.
        if measure_from is not None and len(self.step_indices) == measure_from:
            synchronize(self.device)
            self._window_first_image = self.total_images
            self._window_start = time.perf_counter()
        self._step_start = time.perf_counter()

    def end_step(self, step: int, batch_size: int, force_sync: bool = False) -> dict[str, float]:
        if force_sync or step == 0 or (self.sync_every > 0 and (step + 1) % self.sync_every == 0):
            synchronize(self.device)
        now = time.perf_counter()
        t0 = self._step_start if self._step_start is not None else now
        dt = max(now - t0, 1e-9)
        ms = dt * 1000.0
        ips = float(batch_size) / dt
        self.step_indices.append(int(step))
        self.step_ms.append(ms)
        self.imgs_per_sec.append(ips)
        self.total_images += int(batch_size)
        self._window_end = now if force_sync else None
        self._step_start = None
        return {"perf/step_ms": ms, "perf/imgs_per_sec": ips}

    def summary(self) -> dict[str, float]:
        if not self.step_ms:
            return {}
        total_wall = max((self._loop_stop or time.perf_counter()) - self._loop_start, 1e-9)
        arr = np.asarray(self.step_ms, dtype=np.float64)
        steady = arr[self.warmup_steps :] if len(arr) > self.warmup_steps else arr
        ips_arr = np.asarray(self.imgs_per_sec, dtype=np.float64)
        steady_ips = ips_arr[self.warmup_steps :] if len(ips_arr) > self.warmup_steps else ips_arr

        out: dict[str, float] = {
            "perf/total_steps": float(len(arr)),
            "perf/total_wall_s": float(total_wall),
            "perf/mean_step_ms": float(np.mean(steady)),
            "perf/p50_step_ms": float(np.percentile(steady, 50)),
            "perf/p95_step_ms": float(np.percentile(steady, 95)),
            "perf/min_step_ms": float(np.min(steady)),
            "perf/steady_imgs_per_sec": float(np.mean(steady_ips)),
            "perf/overall_imgs_per_sec": float(self.total_images / total_wall),
        }
        if self._window_start is not None and self._window_end is not None:
            elapsed = max(self._window_end - self._window_start, 1e-9)
            images = self.total_images - self._window_first_image
            out["perf/window_images"] = images
            out["perf/window_wall_s"] = elapsed
            out["perf/window_imgs_per_sec"] = images / elapsed
        if len(arr) >= 2:
            out["perf/compile_warmup_ms"] = float(arr[0])
        return out

    def render_chart(self, out_path: str | Path, title: str = "Step Latency & Throughput") -> Path | None:
        if len(self.step_ms) < 2:
            return None
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        steps = np.asarray(self.step_indices)
        ms = np.asarray(self.step_ms)
        ips = np.asarray(self.imgs_per_sec)
        summ = self.summary()

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True)
        ax1.plot(steps, ms, color="#2563eb", linewidth=1.3, label="step latency (ms)")
        p50 = summ["perf/p50_step_ms"]
        p95 = summ["perf/p95_step_ms"]
        ax1.axhline(p50, color="#16a34a", linestyle="--", linewidth=1.1, label=f"steady p50 = {p50:.1f} ms")
        ax1.axhline(p95, color="#ea580c", linestyle=":", linewidth=1.1, label=f"steady p95 = {p95:.1f} ms")
        if len(ms) > self.warmup_steps and ms[0] > p95 * 1.5:
            ax1.annotate(
                f"warmup/compile: {ms[0]:.0f} ms",
                xy=(steps[0], ms[0]),
                xytext=(steps[min(len(steps) - 1, max(1, len(steps) // 10))], ms[0] * 0.85),
                arrowprops={"arrowstyle": "->", "color": "#dc2626"},
                fontsize=8.5,
                color="#dc2626",
            )
        ax1.set_ylabel("Step Latency (ms)")
        ax1.set_title(title, fontsize=11, fontweight="bold")
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="upper right", fontsize=8.5)

        ax2.plot(steps, ips, color="#7c3aed", linewidth=1.3, label="images / sec")
        ax2.axhline(
            summ["perf/steady_imgs_per_sec"],
            color="#0d9488",
            linestyle="--",
            linewidth=1.1,
            label=f"steady mean = {summ['perf/steady_imgs_per_sec']:.1f} img/s",
        )
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Throughput (img/s)")
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="lower right", fontsize=8.5)

        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path


# ---------------------------------------------------------------------------
# XProf .xplane.pb parser (programmatic xprof.convert.raw_to_tool_data)
# ---------------------------------------------------------------------------


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else default
    s = str(value).strip().rstrip("%").replace(",", "")
    if not s:
        return default
    try:
        v = float(s)
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def _parse_gviz_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    cols = [c.get("id") or c.get("label") or f"col_{i}" for i, c in enumerate(table.get("cols", []))]
    out: list[dict[str, Any]] = []
    for row in table.get("rows", []):
        cells = row.get("c", [])
        rec: dict[str, Any] = {}
        for col_name, cell in zip(cols, cells):
            rec[col_name] = cell.get("v") if isinstance(cell, dict) else cell
        out.append(rec)
    return out


def _run_xprof_tool(xplane_paths: list[str], tool_name: str) -> Any | None:
    try:
        from xprof.convert import raw_to_tool_data as rtd
    except Exception:
        return None
    try:
        raw, _ = rtd.xspace_to_tool_data(xplane_paths, tool_name, {})
        if not raw:
            return None
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        return json.loads(text)
    except Exception:
        return None


def parse_xprof_payloads(
    *,
    overview: Any | None = None,
    roofline: Any | None = None,
    hlo_stats: Any | None = None,
    framework_ops: Any | None = None,
    memory_profile: Any | None = None,
    input_pipeline: Any | None = None,
) -> dict[str, Any]:
    """Extract normalized TPU XProf metrics and tables from raw xprof tool JSONs.

    Split from `_run_xprof_tool` so unit tests can exercise all parsing and
    chart rendering deterministically without needing live TPU hardware.
    """
    summary: dict[str, Any] = {}
    hlo_rows: list[dict[str, Any]] = []
    framework_rows: list[dict[str, Any]] = []
    roofline_ops: list[dict[str, Any]] = []
    roofline_meta: dict[str, float] = {}
    category_breakdown: list[dict[str, Any]] = []
    memory_timeline: list[dict[str, float]] = []

    # 1. Overview page (duty cycle, idle %, host/device op %, device hardware)
    if isinstance(overview, list) and overview:
        p0 = overview[0].get("p", {}) if isinstance(overview[0], dict) else {}
        if "device_duty_cycle_percent" in p0:
            summary["xprof/duty_cycle_pct"] = _safe_float(p0.get("device_duty_cycle_percent"))
        if "device_idle_time_percent" in p0:
            summary["xprof/idle_time_pct"] = _safe_float(p0.get("device_idle_time_percent"))
        if "device_tf_op_percent" in p0:
            summary["xprof/device_op_pct"] = _safe_float(p0.get("device_tf_op_percent"))
        if "host_tf_op_percent" in p0:
            summary["xprof/host_op_pct"] = _safe_float(p0.get("host_tf_op_percent"))
        if "host_idle_time_percent" in p0:
            summary["xprof/host_idle_pct"] = _safe_float(p0.get("host_idle_time_percent"))
        if "device_duty_cycle_high_confidence_percent" in p0:
            summary["xprof/duty_cycle_high_conf_pct"] = _safe_float(
                p0.get("device_duty_cycle_high_confidence_percent")
            )
        if "mxu_utilization_percent" in p0:
            summary["xprof/mxu_utilization_pct"] = _safe_float(p0.get("mxu_utilization_percent"))
        if "hbm_utilization_percent" in p0:
            summary["xprof/hbm_utilization_pct"] = _safe_float(p0.get("hbm_utilization_percent"))
        if "flop_rate_utilization_relative_to_roofline" in p0:
            summary["xprof/flop_util_vs_roofline_pct"] = _safe_float(
                p0.get("flop_rate_utilization_relative_to_roofline")
            )
        if "memory_bw_utilization_relative_to_hw_limit" in p0:
            summary["xprof/mem_bw_util_vs_hw_limit_pct"] = _safe_float(
                p0.get("memory_bw_utilization_relative_to_hw_limit")
            )
        for entry in overview:
            if not isinstance(entry, dict):
                continue
            pe = entry.get("p", {})
            if pe.get("device_type"):
                summary["xprof/device_type"] = str(pe["device_type"])
            if pe.get("device_core_count") not in (None, ""):
                summary["xprof/device_core_count"] = int(_safe_float(pe["device_core_count"], 1))
            if _safe_float(pe.get("steptime_ms_average")) > 0:
                summary["xprof/steptime_ms_avg"] = _safe_float(pe.get("steptime_ms_average"))
                summary["xprof/tc_compute_ms_avg"] = _safe_float(pe.get("tc_compute_ms_average"))
                summary["xprof/tc_idle_ms_avg"] = _safe_float(pe.get("tc_idle_ms_average"))
                summary["xprof/infeed_pct_avg"] = _safe_float(pe.get("infeed_percent_average"))
                summary["xprof/host_transfer_ms_avg"] = _safe_float(pe.get("host_transfer_ms_average"))

    # Optional input_pipeline_analyzer step breakdown (when step markers exist)
    if isinstance(input_pipeline, list):
        for entry in input_pipeline:
            if not isinstance(entry, dict):
                continue
            pe = entry.get("p", {})
            if _safe_float(pe.get("steptime_ms_average")) > 0 and "xprof/steptime_ms_avg" not in summary:
                summary["xprof/steptime_ms_avg"] = _safe_float(pe.get("steptime_ms_average"))
                summary["xprof/tc_compute_ms_avg"] = _safe_float(pe.get("tc_compute_ms_average"))
                summary["xprof/tc_idle_ms_avg"] = _safe_float(pe.get("tc_idle_ms_average"))
                summary["xprof/infeed_pct_avg"] = _safe_float(pe.get("infeed_percent_average"))
                summary["xprof/host_transfer_ms_avg"] = _safe_float(pe.get("host_transfer_ms_average"))

    # 2. Roofline model (TPU ceilings + Program operating point + per-op scatter)
    if roofline is not None:
        rf_table = roofline[0] if isinstance(roofline, list) and roofline else roofline
        if isinstance(rf_table, dict):
            pr = rf_table.get("p", {})
            roofline_meta = {
                "peak_flop_rate": _safe_float(pr.get("peak_flop_rate")),
                "peak_hbm_bw": _safe_float(pr.get("peak_hbm_bw")),
                "hbm_ridge_point": _safe_float(pr.get("hbm_ridge_point")),
                "peak_vmem_read_bw": _safe_float(pr.get("peak_vmem_read_bw")),
                "peak_vmem_write_bw": _safe_float(pr.get("peak_vmem_write_bw")),
            }
            if roofline_meta["peak_flop_rate"] > 0:
                summary["xprof/peak_gflops"] = roofline_meta["peak_flop_rate"]
            if roofline_meta["peak_hbm_bw"] > 0:
                summary["xprof/peak_hbm_bw_gibs"] = roofline_meta["peak_hbm_bw"]
            if roofline_meta["hbm_ridge_point"] > 0:
                summary["xprof/hbm_ridge_point"] = roofline_meta["hbm_ridge_point"]

            parsed_rf = _parse_gviz_rows(rf_table)
            for row in parsed_rf:
                op_name = str(row.get("operation") or "")
                cat = str(row.get("category") or "")
                item = {
                    "rank": int(_safe_float(row.get("rank"))),
                    "category": cat,
                    "operation": op_name,
                    "occurrences": int(_safe_float(row.get("occurrences"))),
                    "total_time_us": _safe_float(row.get("total_time")),
                    "total_self_time_us": _safe_float(row.get("total_self_time")),
                    "total_self_time_pct": _safe_float(row.get("total_self_time_percent")) * 100.0,
                    "measured_gflops": _safe_float(row.get("measured_flop_rate")),
                    "hbm_bw_gibs": _safe_float(row.get("hbm_bw")),
                    "operational_intensity": _safe_float(row.get("operational_intensity")),
                    "bound_by": str(row.get("bound_by") or "Unknown"),
                    "roofline_efficiency_pct": _safe_float(row.get("roofline_efficiency")) * 100.0,
                    "compute_efficiency_pct": _safe_float(row.get("compute_efficiency")) * 100.0,
                    "mem_bw_util_pct": _safe_float(row.get("max_mem_bw_utilization")) * 100.0,
                    "dma_stall_pct": _safe_float(row.get("dma_stall_percent")) * 100.0,
                }
                if op_name == "Program" and str(row.get("step", "")) in ("Total", ""):
                    summary["xprof/measured_gflops"] = item["measured_gflops"]
                    summary["xprof/hbm_bw_gibs"] = item["hbm_bw_gibs"]
                    summary["xprof/operational_intensity"] = item["operational_intensity"]
                    summary["xprof/roofline_efficiency_pct"] = item["roofline_efficiency_pct"]
                    summary["xprof/compute_efficiency_pct"] = item["compute_efficiency_pct"]
                    summary["xprof/mem_bw_util_pct"] = item["mem_bw_util_pct"]
                    summary["xprof/bound_by"] = item["bound_by"]
                    summary["xprof/program_total_time_us"] = item["total_time_us"]
                elif op_name != "Program":
                    roofline_ops.append(item)

    # 3. HLO stats (top HLO ops + category breakdown + DMA stalls)
    if isinstance(hlo_stats, dict):
        raw_hlo = _parse_gviz_rows(hlo_stats)
        cat_time: dict[str, float] = {}
        cat_pct: dict[str, float] = {}
        dma_weighted = 0.0
        total_active_us = 0.0
        for row in raw_hlo:
            self_us = _safe_float(row.get("total_self_time"))
            # In xprof hlo_stats, total_self_time_percent is already scaled 0..100
            self_pct = _safe_float(row.get("total_self_time_percent"))
            dma_pct = _safe_float(row.get("dma_stall_percent"))
            cat = str(row.get("category") or "other")
            cat_time[cat] = cat_time.get(cat, 0.0) + self_us
            cat_pct[cat] = cat_pct.get(cat, 0.0) + self_pct
            dma_weighted += dma_pct * self_us
            total_active_us += self_us
            hlo_rows.append(
                {
                    "rank": int(_safe_float(row.get("rank"))),
                    "category": cat,
                    "hlo_op_name": str(row.get("hlo_op_name") or ""),
                    "framework_op": str(row.get("tf_op_name") or ""),
                    "occurrences": int(_safe_float(row.get("occurrences"))),
                    "total_self_time_us": self_us,
                    "avg_self_time_us": _safe_float(row.get("avg_self_time")),
                    "total_self_time_pct": self_pct,
                    "dma_stall_pct": dma_pct,
                    "model_gflops": _safe_float(row.get("model_flop_rate")),
                    "hbm_bw_gibs": _safe_float(row.get("hbm_bw")),
                    "operational_intensity": _safe_float(row.get("operational_intensity")),
                    "bound_by": str(row.get("bound_by") or "Unknown"),
                }
            )
        summary["xprof/num_hlo_ops"] = len(hlo_rows)
        summary["xprof/active_hlo_time_us"] = total_active_us
        if total_active_us > 0:
            summary["xprof/dma_stall_mean_pct"] = dma_weighted / total_active_us
        for cat, us in sorted(cat_time.items(), key=lambda kv: kv[1], reverse=True):
            category_breakdown.append(
                {
                    "category": cat,
                    "total_self_time_us": us,
                    "device_time_pct": cat_pct.get(cat, 0.0),
                    "active_share_pct": (100.0 * us / total_active_us) if total_active_us > 0 else 0.0,
                }
            )

    # 4. Framework op stats (device ops, excluding IDLE in table[1] when available)
    if framework_ops is not None:
        fw_table = (
            framework_ops[1]
            if isinstance(framework_ops, list) and len(framework_ops) > 1
            else (framework_ops[0] if isinstance(framework_ops, list) and framework_ops else framework_ops)
        )
        if isinstance(fw_table, dict):
            for row in _parse_gviz_rows(fw_table):
                op_type = str(row.get("type") or "")
                if op_type == "IDLE":
                    continue
                framework_rows.append(
                    {
                        "rank": int(_safe_float(row.get("rank"))),
                        "host_or_device": str(row.get("host_or_device") or ""),
                        "type": op_type,
                        "operation": str(row.get("operation") or ""),
                        "occurrences": int(_safe_float(row.get("occurrences"))),
                        "total_self_time_us": _safe_float(row.get("total_self_time")),
                        "device_self_time_pct": _safe_float(row.get("device_total_self_time_percent")) * 100.0,
                        "measured_gflops": _safe_float(row.get("measured_flop_rate")),
                        "measured_bw_gbs": _safe_float(row.get("measured_memory_bw")),
                        "bound_by": str(row.get("bound_by") or "Unknown"),
                    }
                )

    # 5. Memory profile (TPU HBM allocator 0 capacity, peak, timeline)
    if isinstance(memory_profile, dict):
        per_alloc = memory_profile.get("memoryProfilePerAllocator") or {}
        alloc_key = "0" if "0" in per_alloc else (next(iter(per_alloc), None))
        if alloc_key is not None:
            alloc = per_alloc[alloc_key] or {}
            psumm = alloc.get("profileSummary") or {}
            peak_stats = psumm.get("peakStats") or {}
            peak_bytes = _safe_float(peak_stats.get("peakBytesInUse")) or _safe_float(
                psumm.get("peakBytesUsageLifetime")
            )
            cap_bytes = _safe_float(psumm.get("memoryCapacity"))
            frag = _safe_float(peak_stats.get("fragmentation")) * 100.0
            if peak_bytes > 0:
                summary["xprof/peak_hbm_gib"] = peak_bytes / _BYTES_PER_GIB
            if cap_bytes > 0:
                summary["xprof/hbm_capacity_gib"] = cap_bytes / _BYTES_PER_GIB
                if peak_bytes > 0:
                    summary["xprof/hbm_util_pct"] = 100.0 * peak_bytes / cap_bytes
            summary["xprof/hbm_fragmentation_pct"] = frag
            summary["xprof/num_allocations"] = int(_safe_float(psumm.get("numAllocations")))

            snaps = alloc.get("memoryProfileSnapshots") or []
            if snaps:
                sorted_snaps = sorted(snaps, key=lambda s: _safe_float(s.get("timeOffsetPs")))
                t0_ps = _safe_float(sorted_snaps[0].get("timeOffsetPs"))
                for snap in sorted_snaps:
                    agg = snap.get("aggregationStats") or {}
                    t_ms = (_safe_float(snap.get("timeOffsetPs")) - t0_ps) / 1e9
                    heap_gib = _safe_float(agg.get("heapAllocatedBytes")) / _BYTES_PER_GIB
                    stack_gib = _safe_float(agg.get("stackReservedBytes")) / _BYTES_PER_GIB
                    peak_gib = _safe_float(agg.get("peakBytesInUse")) / _BYTES_PER_GIB
                    memory_timeline.append(
                        {
                            "time_ms": t_ms,
                            "heap_gib": heap_gib,
                            "stack_gib": stack_gib,
                            "total_gib": heap_gib + stack_gib,
                            "peak_gib": peak_gib,
                        }
                    )

    return {
        "summary": summary,
        "roofline_meta": roofline_meta,
        "roofline_ops": roofline_ops,
        "hlo_ops": hlo_rows,
        "category_breakdown": category_breakdown,
        "framework_ops": framework_rows,
        "memory_timeline": memory_timeline,
    }


def extract_xprof_metrics(profile_dir: str | Path) -> dict[str, Any] | None:
    """Parse all `.xplane.pb` files inside `profile_dir` via xprof."""
    profile_dir = Path(profile_dir)
    xplanes = [str(p) for p in sorted(profile_dir.rglob("*.xplane.pb"))]
    if not xplanes:
        return None
    overview = _run_xprof_tool(xplanes, "overview_page")
    roofline = _run_xprof_tool(xplanes, "roofline_model")
    hlo_stats = _run_xprof_tool(xplanes, "hlo_stats")
    framework_ops = _run_xprof_tool(xplanes, "framework_op_stats")
    memory_profile = _run_xprof_tool(xplanes, "memory_profile")
    input_pipeline = _run_xprof_tool(xplanes, "input_pipeline_analyzer")
    if all(v is None for v in (overview, roofline, hlo_stats, framework_ops, memory_profile, input_pipeline)):
        return None
    parsed = parse_xprof_payloads(
        overview=overview,
        roofline=roofline,
        hlo_stats=hlo_stats,
        framework_ops=framework_ops,
        memory_profile=memory_profile,
        input_pipeline=input_pipeline,
    )
    parsed["xplane_files"] = xplanes
    return parsed


# ---------------------------------------------------------------------------
# Publication-grade XProf chart renderers
# ---------------------------------------------------------------------------

_BOUND_COLORS = {
    "HBM": "#2563eb",
    "Compute": "#16a34a",
    "VMEM": "#ea580c",
    "VMEM Read": "#ea580c",
    "VMEM Write": "#d97706",
    "CMEM": "#7c3aed",
}


def _bound_color(bound_by: str) -> str:
    for key, color in _BOUND_COLORS.items():
        if key.lower() in bound_by.lower():
            return color
    return "#64748b"


def _draw_roofline_axes(ax, xprof_data: dict[str, Any], title: str = "TPU Roofline Model") -> None:
    meta = xprof_data.get("roofline_meta") or {}
    summ = xprof_data.get("summary") or {}
    ops = xprof_data.get("roofline_ops") or []

    peak_flop = meta.get("peak_flop_rate", 0.0)
    peak_hbm = meta.get("peak_hbm_bw", 0.0)
    # XProf reports HBM in GiB/s. The FLOP/B axis and decimal GFLOP/s
    # ceiling require a bandwidth in 10**9 bytes/s when multiplied.
    hbm_gb_s = peak_hbm * (2**30 / 1e9)
    ridge = meta.get("hbm_ridge_point", 0.0)
    if ridge <= 0 and peak_flop > 0 and peak_hbm > 0:
        ridge = peak_flop / hbm_gb_s

    # Draw hardware roofline ceiling
    if peak_flop > 0 and peak_hbm > 0:
        oi_grid = np.logspace(-2, 4, 300)
        if oi_grid[0] < ridge < oi_grid[-1]:
            oi_grid = np.sort(np.append(oi_grid, ridge))
        ceiling = np.minimum(hbm_gb_s * oi_grid, peak_flop)
        ax.plot(oi_grid, ceiling, color="#0f172a", linewidth=2.0, label="TPU Hardware Ceiling")
        ax.axvline(ridge, color="#94a3b8", linestyle="--", linewidth=1.0, label=f"HBM Ridge ({ridge:.0f} FLOP/B)")
        ax.text(
            0.02,
            0.96,
            f"Peak: {peak_flop / 1000.0:.1f} TFLOP/s\nHBM: {peak_hbm:.1f} GiB/s\nRidge: {ridge:.0f} FLOP/B",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="#334155",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    # Scatter active HLO ops with positive OI and FLOP rate
    valid_ops = [
        op for op in ops if op.get("operational_intensity", 0) > 0 and op.get("measured_gflops", 0) > 0
    ]
    if valid_ops:
        max_time = max(op.get("total_self_time_us", 1.0) for op in valid_ops) or 1.0
        plotted_bounds: set[str] = set()
        for op in valid_ops[:120]:
            b = op.get("bound_by", "Unknown")
            c = _bound_color(b)
            size = 24.0 + 180.0 * (op.get("total_self_time_us", 0.0) / max_time)
            lbl = f"{b}-bound op" if b not in plotted_bounds else None
            plotted_bounds.add(b)
            ax.scatter(
                op["operational_intensity"],
                op["measured_gflops"],
                s=size,
                color=c,
                alpha=0.72,
                edgecolors="white",
                linewidths=0.5,
                label=lbl,
            )
        # Annotate top 3 hottest roofline ops
        top_by_time = sorted(valid_ops, key=lambda o: o.get("total_self_time_us", 0.0), reverse=True)[:3]
        for op in top_by_time:
            short = op["operation"][:18]
            ax.annotate(
                short,
                xy=(op["operational_intensity"], op["measured_gflops"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.2,
                color="#1e293b",
            )

    # Highlight overall Program operating point
    prog_oi = summ.get("xprof/operational_intensity", 0.0)
    prog_gf = summ.get("xprof/measured_gflops", 0.0)
    if prog_oi > 0 and prog_gf > 0:
        ax.scatter(
            [prog_oi],
            [prog_gf],
            marker="*",
            s=230,
            color="#dc2626",
            edgecolors="#450a0a",
            linewidths=0.9,
            zorder=10,
            label=f"Program ({prog_gf:.1f} GFLOP/s, OI={prog_oi:.1f})",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Operational Intensity (FLOP / Byte)")
    ax.set_ylabel("Achieved Throughput (GFLOP/s)")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)


def render_xprof_roofline_chart(
    xprof_data: dict[str, Any],
    out_path: str | Path,
    run_title: str = "SoftWhere TPU",
) -> Path | None:
    if not (xprof_data.get("roofline_meta") or xprof_data.get("roofline_ops")):
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_type = xprof_data.get("summary", {}).get("xprof/device_type", "TPU")
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    _draw_roofline_axes(ax, xprof_data, title=f"XProf Roofline — {run_title} ({dev_type})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_xprof_dashboard(
    xprof_data: dict[str, Any],
    out_path: str | Path,
    run_title: str = "SoftWhere",
) -> Path | None:
    """Render a 2x2 executive XProf performance dashboard for W&B teammates."""
    summ = xprof_data.get("summary") or {}
    hlo_ops = xprof_data.get("hlo_ops") or []
    cats = xprof_data.get("category_breakdown") or []
    mem_tl = xprof_data.get("memory_timeline") or []
    if not (summ or hlo_ops or cats):
        return None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6))
    ax_duty, ax_roof, ax_hlo, ax_mem = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    dev_type = summ.get("xprof/device_type", "TPU")
    duty = summ.get("xprof/duty_cycle_pct")
    idle = summ.get("xprof/idle_time_pct")
    bound_by = summ.get("xprof/bound_by", "N/A")

    # Panel 1: TPU Duty Cycle vs Idle + Top HLO Category Breakdown
    bar_labels: list[str] = []
    bar_vals: list[float] = []
    bar_colors: list[str] = []
    if idle is not None:
        bar_labels.append("Device IDLE (host/dispatch gap)")
        bar_vals.append(float(idle))
        bar_colors.append("#ef4444")
    for cat in cats[:7]:
        bar_labels.append(f"HLO: {cat['category'][:24]}")
        bar_vals.append(float(cat.get("device_time_pct", 0.0)))
        bar_colors.append("#2563eb")
    if bar_labels:
        y_pos = np.arange(len(bar_labels))
        ax_duty.barh(y_pos, bar_vals, color=bar_colors, alpha=0.88)
        ax_duty.set_yticks(y_pos)
        ax_duty.set_yticklabels(bar_labels, fontsize=8.5)
        ax_duty.invert_yaxis()
        ax_duty.set_xlabel("% of Device Trace Time")
        max_v = max(bar_vals) if bar_vals else 1.0
        for idx, val in enumerate(bar_vals):
            ax_duty.text(val + max_v * 0.015, idx, f"{val:.2f}%", va="center", fontsize=8)
        ax_duty.set_xlim(0, max(100.0, max_v * 1.18) if max_v > 50 else max_v * 1.25 + 1.0)
        kpi_text = (
            f"Duty Cycle: {duty:.1f}% | Idle: {idle:.1f}%\n"
            f"Bound by: {bound_by} | Roofline Eff: {summ.get('xprof/roofline_efficiency_pct', 0.0):.2f}%"
            if duty is not None and idle is not None
            else f"Bound by: {bound_by}"
        )
        ax_duty.text(
            0.98,
            0.06,
            kpi_text,
            transform=ax_duty.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
        )
    else:
        ax_duty.text(0.5, 0.5, "No device duty cycle data", ha="center", va="center")
    ax_duty.set_title("Device Time Breakdown (Idle vs Active HLO Categories)", fontsize=10.5, fontweight="bold")
    ax_duty.grid(True, axis="x", alpha=0.25)

    # Panel 2: Roofline Model
    _draw_roofline_axes(ax_roof, xprof_data, title="Hardware Roofline Model (Log-Log)")

    # Panel 3: Top 12 HLO Operations by Self-Time (us), sorted hottest-first
    top_hlo = sorted(hlo_ops, key=lambda o: float(o.get("total_self_time_us", 0.0)), reverse=True)[:12]
    if top_hlo:
        labels_h = [
            f"{op['hlo_op_name'][:18]} ({op['category'][:18]})"
            for op in top_hlo
        ]
        times_us = [float(op.get("total_self_time_us", 0.0)) for op in top_hlo]
        colors_h = [_bound_color(op.get("bound_by", "")) for op in top_hlo]
        y_h = np.arange(len(top_hlo))
        ax_hlo.barh(y_h, times_us, color=colors_h, alpha=0.88)
        ax_hlo.set_yticks(y_h)
        ax_hlo.set_yticklabels(labels_h, fontsize=8)
        ax_hlo.invert_yaxis()
        ax_hlo.set_xlabel("Total Self-Time (us)")
        max_t = max(times_us) if times_us else 1.0
        for idx, op in enumerate(top_hlo):
            t_us = times_us[idx]
            gf = op.get("model_gflops", 0.0)
            bw = op.get("hbm_bw_gibs", 0.0)
            tag = f"{t_us:.0f}us ({gf:.0f} GF/s)" if gf > 1.0 else f"{t_us:.0f}us ({bw:.1f} GiB/s)"
            ax_hlo.text(t_us + max_t * 0.015, idx, tag, va="center", fontsize=7.6)
        ax_hlo.set_xlim(0, max_t * 1.32 + 1.0)
    else:
        ax_hlo.text(0.5, 0.5, "No HLO op stats captured", ha="center", va="center")
    ax_hlo.set_title("Top 12 HLO Ops by Self-Time (Blue=HBM, Green=Compute)", fontsize=10.5, fontweight="bold")
    ax_hlo.grid(True, axis="x", alpha=0.25)

    # Panel 4: HBM Memory Timeline
    if mem_tl:
        sorted_mem_tl = sorted(mem_tl, key=lambda p: p["time_ms"])
        t_ms = [p["time_ms"] for p in sorted_mem_tl]
        heap = [p["heap_gib"] for p in sorted_mem_tl]
        total = [p["total_gib"] for p in sorted_mem_tl]
        peak_gib = summ.get("xprof/peak_hbm_gib", max(total) if total else 0.0)
        cap_gib = summ.get("xprof/hbm_capacity_gib", 0.0)
        ax_mem.fill_between(t_ms, 0, heap, color="#3b82f6", alpha=0.35, label="Heap Allocated (GiB)")
        ax_mem.plot(t_ms, total, color="#1d4ed8", linewidth=1.8, label="Heap + Stack (GiB)")
        ax_mem.axhline(peak_gib, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Peak = {peak_gib:.3f} GiB")
        if cap_gib > 0:
            ax_mem.text(
                0.02,
                0.95,
                f"Peak: {peak_gib:.3f} / {cap_gib:.1f} GiB ({100.0 * peak_gib / cap_gib:.2f}%)",
                transform=ax_mem.transAxes,
                ha="left",
                va="top",
                fontsize=8.3,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
            )
        ax_mem.set_xlabel("Trace Time Offset (ms)")
        ax_mem.set_ylabel("HBM Usage (GiB)")
        ax_mem.legend(loc="lower right", fontsize=8)
    else:
        ax_mem.text(0.5, 0.5, "No HBM memory snapshots captured", ha="center", va="center")
    ax_mem.set_title("TPU HBM Memory Allocation Timeline", fontsize=10.5, fontweight="bold")
    ax_mem.grid(True, alpha=0.25)

    fig.suptitle(
        f"SoftWhere XProf Performance Dashboard — {run_title} ({dev_type})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_torch_profiler_dashboard(
    op_rows: list[dict[str, Any]],
    out_path: str | Path,
    run_title: str = "SoftWhere",
    device_label: str = "cpu",
) -> Path | None:
    """Fallback performance bar chart for CUDA/CPU torch.profiler runs."""
    if not op_rows:
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top = op_rows[:12]
    labels = [r["op_name"][:34] for r in top]
    vals = [float(r["self_time_ms"]) for r in top]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    y = np.arange(len(top))
    ax.barh(y, vals, color="#0284c7", alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Self Time (ms)")
    max_v = max(vals) if vals else 1.0
    for idx, v in enumerate(vals):
        ax.text(v + max_v * 0.015, idx, f"{v:.2f} ms ({top[idx]['count']}x)", va="center", fontsize=8)
    ax.set_xlim(0, max_v * 1.28 + 0.1)
    ax.set_title(f"Top PyTorch Profiler Ops — {run_title} ({device_label})", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Live TorchTPU / PyTorch XProf capture manager
# ---------------------------------------------------------------------------


class XProfCapture:
    """Bounded-window profiler for TPU (XProf `.xplane.pb`), CUDA, and CPU loops.

    Usage:
        with XProfCapture(device, run_name="exp1", total_steps=600) as xprof:
            for step in range(600):
                xprof.begin_step(step)
                with xprof.record_scope("train_step"):
                    ...
                xprof.end_step(step)
        xprof.log_to_wandb(run, perf_tracker=tracker)
    """

    def __init__(
        self,
        device: torch.device | str,
        run_name: str,
        total_steps: int,
        enabled: bool | None = None,
        start_step: int | None = None,
        active_steps: int | None = None,
        profile_dir: str | Path | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.run_name = run_name
        self.total_steps = max(1, int(total_steps))

        default_enable = self.device.type in ("tpu", "cuda")
        self.enabled = _env_flag("SOFTWHERE_XPROF", default_enable) if enabled is None else bool(enabled)

        req_steps = active_steps if active_steps is not None else _env_int("SOFTWHERE_XPROF_STEPS", 10)
        req_steps = max(1, min(req_steps, self.total_steps))
        if start_step is not None:
            self.start_step = max(0, min(start_step, max(0, self.total_steps - 1)))
        else:
            env_start = os.environ.get("SOFTWHERE_XPROF_START_STEP")
            if env_start and env_start.strip():
                self.start_step = max(0, min(int(env_start.strip()), max(0, self.total_steps - 1)))
            else:
                # Start after initial compile warmup, clamping gracefully on short loops
                self.start_step = min(15, max(1, self.total_steps // 4)) if self.total_steps >= 4 else 0
        self.active_steps = max(1, min(req_steps, self.total_steps - self.start_step))
        self.end_step_exclusive = self.start_step + self.active_steps

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in run_name)
        base_dir = Path(os.environ.get("SOFTWHERE_XPROF_DIR", str(_REPO_ROOT / "personal" / "xprof")))
        self.profile_dir = Path(profile_dir) if profile_dir is not None else (base_dir / f"{safe_name}_{stamp}")

        self._prof: Any = None
        self._active = False
        self._finished = False
        self.torch_op_rows: list[dict[str, Any]] = []
        self.xprof_data: dict[str, Any] | None = None

    def __enter__(self) -> "XProfCapture":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop_profiler()

    def _start_profiler(self) -> None:
        if not self.enabled or self._active or self._finished:
            return
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            activities = [torch.profiler.ProfilerActivity.CPU]
            kwargs: dict[str, Any] = {}
            if self.device.type == "tpu":
                tpu_act = getattr(torch.profiler.ProfilerActivity, "TPU", None)
                if tpu_act is not None:
                    activities.append(tpu_act)
                tpu_prof_mod = getattr(getattr(torch, "tpu", None), "profiler", None)
                tpu_cfg_cls = getattr(tpu_prof_mod, "TpuProfilerConfig", None)
                if tpu_cfg_cls is not None:
                    tpu_cfg_kwargs: dict[str, Any] = {
                        "host_tracer_level": 2,
                        "device_tracer_level": 1,
                        "python_tracer_level": 0,
                        "run_dir": self.profile_dir,
                    }
                    worker_rank = os.environ.get("RANK")
                    if worker_rank is not None and worker_rank.strip():
                        tpu_cfg_kwargs["worker_rank"] = worker_rank.strip()
                    kwargs["experimental_config"] = tpu_cfg_cls(**tpu_cfg_kwargs)
                kwargs["on_trace_ready"] = torch.profiler.tensorboard_trace_handler(str(self.profile_dir))
            elif self.device.type == "cuda" and torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
                kwargs["record_shapes"] = True
                kwargs["profile_memory"] = True
                kwargs["on_trace_ready"] = torch.profiler.tensorboard_trace_handler(str(self.profile_dir))
            else:
                kwargs["record_shapes"] = True

            synchronize(self.device)
            self._prof = torch.profiler.profile(activities=activities, **kwargs)
            self._prof.__enter__()
            self._active = True
            print(
                f"[xprof] Capturing steps [{self.start_step}, {self.end_step_exclusive}) "
                f"on {self.device} -> {self.profile_dir}"
            )
        except Exception as exc:
            print(f"[xprof] Warning: failed to start profiler ({exc}); continuing without trace.")
            self._prof = None
            self._active = False
            self._finished = True

    def _stop_profiler(self) -> None:
        if not self._active or self._prof is None:
            return
        try:
            synchronize(self.device)
            self._prof.__exit__(None, None, None)
            self.torch_op_rows = _extract_torch_key_averages(self._prof, self.device)
        except Exception as exc:
            print(f"[xprof] Warning: profiler teardown error ({exc}).")
        finally:
            self._active = False
            self._finished = True
            self._prof = None

    def begin_step(self, step: int) -> None:
        if self.enabled and not self._active and not self._finished and step == self.start_step:
            self._start_profiler()

    def record_scope(self, name: str):
        if self._active:
            return torch.profiler.record_function(name)
        return contextlib.nullcontext()

    def end_step(self, step: int) -> None:
        if not self._active or self._prof is None:
            return
        synchronize(self.device)
        self._prof.step()
        if step + 1 >= self.end_step_exclusive:
            self._stop_profiler()

    @contextlib.contextmanager
    def step_context(self, step: int, label: str = "train_step"):
        """TorchTPU Ch10 step wrapper: sync inside record_function before prof.step()."""
        self.begin_step(step)
        if self._active and self._prof is not None:
            with torch.profiler.record_function(f"{label}#{step}"):
                yield
                synchronize(self.device)
            self._prof.step()
            if step + 1 >= self.end_step_exclusive:
                self._stop_profiler()
        else:
            yield

    def log_to_wandb(
        self,
        run: Any,
        perf_tracker: StepPerfTracker | None = None,
        title: str | None = None,
        extra_metrics: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Parse captured profile, render charts, save summary JSON, and log to W&B."""
        self._stop_profiler()
        chart_title = title or self.run_name
        metrics: dict[str, Any] = dict(extra_metrics or {})
        media: dict[str, Any] = {}

        if perf_tracker is not None:
            perf_summ = perf_tracker.summary()
            metrics.update(perf_summ)
            if self.profile_dir.exists() or perf_summ:
                self.profile_dir.mkdir(parents=True, exist_ok=True)
                lat_png = perf_tracker.render_chart(
                    self.profile_dir / "perf_step_latency.png",
                    title=f"Step Latency & Throughput — {chart_title}",
                )
                if lat_png is not None and is_wandb_active(run):
                    media["perf/step_latency"] = wandb.Image(
                        str(lat_png), caption=f"Step latency & throughput ({self.device})"
                    )

        if self.enabled and self.profile_dir.exists():
            self.xprof_data = extract_xprof_metrics(self.profile_dir)

        if self.xprof_data is not None:
            xsummary = self.xprof_data["summary"]
            metrics.update(xsummary)
            recs = generate_optimization_recommendations(self.xprof_data, perf_summary=metrics)
            if recs:
                metrics["xprof/top_bottleneck"] = recs[0]["bottleneck"]
                metrics["xprof/top_recommendation"] = recs[0]["action"]
                self.xprof_data["recommendations"] = recs

            # Save machine-readable JSON summary alongside .xplane.pb
            summary_json_path = self.profile_dir / "xprof_summary.json"
            summary_json_path.write_text(
                json.dumps(
                    {
                        "run_name": self.run_name,
                        "device": str(self.device),
                        "summary": xsummary,
                        "roofline_meta": self.xprof_data.get("roofline_meta"),
                        "category_breakdown": self.xprof_data.get("category_breakdown", [])[:20],
                        "top_hlo_ops": self.xprof_data.get("hlo_ops", [])[:30],
                        "top_framework_ops": self.xprof_data.get("framework_ops", [])[:30],
                        "recommendations": self.xprof_data.get("recommendations", []),
                    },
                    indent=2,
                )
            )

            dash_png = render_xprof_dashboard(
                self.xprof_data, self.profile_dir / "xprof_dashboard.png", run_title=chart_title
            )
            roof_png = render_xprof_roofline_chart(
                self.xprof_data, self.profile_dir / "xprof_roofline.png", run_title=chart_title
            )
            if is_wandb_active(run):
                if dash_png is not None:
                    media["xprof/dashboard"] = wandb.Image(
                        str(dash_png), caption=f"XProf 4-panel dashboard ({chart_title})"
                    )
                if roof_png is not None:
                    media["xprof/roofline"] = wandb.Image(
                        str(roof_png), caption=f"TPU Roofline Model ({chart_title})"
                    )

                # Interactive W&B Tables + native bar charts
                hlo_ops = self.xprof_data.get("hlo_ops") or []
                if hlo_ops:
                    cols = [
                        "rank", "category", "hlo_op_name", "framework_op", "occurrences",
                        "total_self_time_us", "avg_self_time_us", "total_self_time_pct",
                        "dma_stall_pct", "model_gflops", "hbm_bw_gibs",
                        "operational_intensity", "bound_by",
                    ]
                    tbl = wandb.Table(
                        columns=cols,
                        data=[[op.get(c) for c in cols] for op in hlo_ops[:40]],
                    )
                    media["xprof/top_hlo_ops_table"] = tbl
                    bar_tbl = wandb.Table(
                        columns=["op", "self_time_us"],
                        data=[[f"{op['hlo_op_name']} ({op['category']})", op["total_self_time_us"]] for op in hlo_ops[:15]],
                    )
                    media["xprof/top_hlo_ops_bar"] = wandb.plot.bar(
                        bar_tbl, "op", "self_time_us", title=f"Top HLO Ops (us) — {chart_title}"
                    )

                cats = self.xprof_data.get("category_breakdown") or []
                if cats:
                    cat_cols = ["category", "total_self_time_us", "device_time_pct", "active_share_pct"]
                    cat_tbl = wandb.Table(
                        columns=cat_cols,
                        data=[[c[k] for k in cat_cols] for c in cats[:20]],
                    )
                    media["xprof/category_breakdown_table"] = cat_tbl
                    media["xprof/category_breakdown_bar"] = wandb.plot.bar(
                        cat_tbl, "category", "active_share_pct", title=f"Active TPU Time by HLO Category (%) — {chart_title}"
                    )

                rf_ops = self.xprof_data.get("roofline_ops") or []
                if rf_ops:
                    rf_cols = [
                        "rank", "category", "operation", "occurrences", "total_self_time_us",
                        "measured_gflops", "hbm_bw_gibs", "operational_intensity",
                        "bound_by", "roofline_efficiency_pct", "compute_efficiency_pct",
                    ]
                    media["xprof/roofline_ops_table"] = wandb.Table(
                        columns=rf_cols,
                        data=[[op.get(c) for c in rf_cols] for op in rf_ops[:50]],
                    )

                fw_ops = self.xprof_data.get("framework_ops") or []
                if fw_ops:
                    fw_cols = [
                        "rank", "host_or_device", "type", "operation", "occurrences",
                        "total_self_time_us", "device_self_time_pct", "measured_gflops", "bound_by",
                    ]
                    media["xprof/top_framework_ops_table"] = wandb.Table(
                        columns=fw_cols,
                        data=[[op.get(c) for c in fw_cols] for op in fw_ops[:30]],
                    )

                recs = self.xprof_data.get("recommendations") or []
                if recs:
                    rec_cols = ["priority", "bottleneck", "evidence", "action"]
                    media["xprof/recommendations_table"] = wandb.Table(
                        columns=rec_cols,
                        data=[[r[c] for c in rec_cols] for r in recs],
                    )

            print(
                f"[xprof] {chart_title}: "
                f"duty={xsummary.get('xprof/duty_cycle_pct', float('nan')):.1f}% "
                f"idle={xsummary.get('xprof/idle_time_pct', float('nan')):.1f}% "
                f"gflops={xsummary.get('xprof/measured_gflops', float('nan')):.1f} "
                f"hbm_bw={xsummary.get('xprof/hbm_bw_gibs', float('nan')):.1f} GiB/s "
                f"peak_hbm={xsummary.get('xprof/peak_hbm_gib', float('nan')):.3f} GiB "
                f"bound_by={xsummary.get('xprof/bound_by', 'N/A')}"
            )
        elif self.torch_op_rows:
            # Non-TPU fallback (CUDA / CPU torch.profiler summary)
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            dash_png = render_torch_profiler_dashboard(
                self.torch_op_rows,
                self.profile_dir / "torch_profiler_ops.png",
                run_title=chart_title,
                device_label=str(self.device),
            )
            if is_wandb_active(run):
                if dash_png is not None:
                    media["xprof/dashboard"] = wandb.Image(
                        str(dash_png), caption=f"Top PyTorch ops ({self.device})"
                    )
                cols = ["op_name", "count", "self_time_ms", "total_time_ms"]
                media["xprof/top_ops_table"] = wandb.Table(
                    columns=cols,
                    data=[[r[c] for c in cols] for r in self.torch_op_rows[:25]],
                )

        if is_wandb_active(run):
            payload = {**metrics, **media}
            if payload:
                wandb.log(payload)
            if metrics:
                run.summary.update(metrics)
            if (
                self.xprof_data is not None
                and _env_flag("WANDB_LOG_XPROF_ARTIFACT", True)
                and self.profile_dir.exists()
            ):
                art = wandb.Artifact(
                    name=f"xprof-{run.id}",
                    type="xprof-profile",
                    metadata={
                        k.replace("xprof/", ""): v
                        for k, v in self.xprof_data["summary"].items()
                        if isinstance(v, (int, float, str, bool))
                    },
                )
                art.add_dir(str(self.profile_dir))
                run.log_artifact(art, aliases=["latest"])

        result_path = os.getenv("SOFTWHERE_BENCHMARK_RESULT")
        if result_path:
            payload = {"device": str(self.device), "run_id": getattr(run, "id", None),
                       **{k: v for k, v in metrics.items() if isinstance(v, (float, int))}}
            Path(result_path).write_text(json.dumps(payload))
        return metrics


def generate_optimization_recommendations(
    xprof_data: dict[str, Any],
    perf_summary: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Produce ranked, quantified next-run optimization suggestions from XProf data."""
    summ = xprof_data.get("summary") or {}
    cats = xprof_data.get("category_breakdown") or []
    fw_ops = xprof_data.get("framework_ops") or []
    recs: list[dict[str, str]] = []

    idle_pct = summ.get("xprof/idle_time_pct")
    duty_pct = summ.get("xprof/duty_cycle_pct")
    if idle_pct is not None and idle_pct >= 50.0:
        recs.append(
            {
                "priority": "P0",
                "bottleneck": "Host dispatch / TPU idle gap",
                "evidence": f"TPU idle={idle_pct:.1f}% (duty cycle={duty_pct or 0.0:.1f}%)",
                "action": (
                    "Enable --compile (torch.compile backend='tpu'), avoid per-step .item() host syncs, "
                    "increase batch size, and pre-stage or prefetch batches asynchronously."
                ),
            }
        )

    copy_share = sum(
        float(c.get("active_share_pct", 0.0))
        for c in cats
        if any(k in str(c.get("category", "")).lower() for k in ("data formatting", "copy", "transpose", "reshape"))
    )
    if copy_share >= 15.0:
        recs.append(
            {
                "priority": "P1",
                "bottleneck": "Layout / data-formatting overhead",
                "evidence": f"{copy_share:.1f}% of active TPU HLO time spent in copy/data-formatting ops",
                "action": (
                    "Fuse small eager ops with torch.compile(backend='tpu') and minimize tensor layout "
                    "reformatting / host-device copies inside the step loop."
                ),
            }
        )

    bound_by = str(summ.get("xprof/bound_by") or "")
    oi = _safe_float(summ.get("xprof/operational_intensity"))
    ridge = _safe_float(summ.get("xprof/hbm_ridge_point"))
    rf_eff = _safe_float(summ.get("xprof/roofline_efficiency_pct"))
    if "hbm" in bound_by.lower() and ridge > 0 and oi < ridge * 0.25:
        recs.append(
            {
                "priority": "P1",
                "bottleneck": "HBM memory-bandwidth bound",
                "evidence": f"Program OI={oi:.2f} FLOP/B vs ridge={ridge:.0f} FLOP/B (roofline eff={rf_eff:.2f}%)",
                "action": (
                    "Increase --batch-size or fuse elementwise ops so dense matmuls/convolutions raise "
                    "arithmetic intensity toward the TPU HBM ridge point."
                ),
            }
        )

    hbm_util = summ.get("xprof/hbm_util_pct")
    peak_gib = summ.get("xprof/peak_hbm_gib")
    cap_gib = summ.get("xprof/hbm_capacity_gib")
    if hbm_util is not None and hbm_util < 15.0 and peak_gib is not None and cap_gib:
        recs.append(
            {
                "priority": "P2",
                "bottleneck": "Underutilized TPU HBM headroom",
                "evidence": f"Peak HBM={peak_gib:.3f} / {cap_gib:.1f} GiB ({hbm_util:.2f}%)",
                "action": "Scale --batch-size upward (e.g. 2x-8x) to saturate MXU and amortize host dispatch.",
            }
        )

    dma_stall = summ.get("xprof/dma_stall_mean_pct")
    if dma_stall is not None and dma_stall >= 10.0:
        recs.append(
            {
                "priority": "P2",
                "bottleneck": "DMA stall overhead",
                "evidence": f"Weighted HLO DMA stall={dma_stall:.1f}%",
                "action": "Keep tensor dimensions multiples of 128/8 for TPU MXU tiling and enable operator fusion.",
            }
        )

    item_ops = [op for op in fw_ops if "item" in str(op.get("operation", "")).lower() or "to_copy" in str(op.get("operation", "")).lower()]
    if item_ops:
        top_sync = item_ops[0]
        recs.append(
            {
                "priority": "P1",
                "bottleneck": "Host-device transfer/sync ops in trace",
                "evidence": f"{top_sync.get('operation')} called {top_sync.get('occurrences')}x ({top_sync.get('total_self_time_us', 0):.0f} us)",
                "action": "Accumulate losses on device and log scalars only every N steps instead of syncing every step.",
            }
        )

    if not recs:
        recs.append(
            {
                "priority": "INFO",
                "bottleneck": "Balanced profile",
                "evidence": f"Duty cycle={duty_pct or 0.0:.1f}%, roofline eff={rf_eff:.2f}%",
                "action": "Compare against next run's xprof/duty_cycle_pct and xprof/measured_gflops in W&B.",
            }
        )
    return recs


def _extract_torch_key_averages(prof: Any, device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        avgs = prof.key_averages()
    except Exception:
        return rows
    for evt in avgs:
        self_us = float(
            getattr(evt, "self_device_time_total", 0.0)
            or getattr(evt, "self_cuda_time_total", 0.0)
            or getattr(evt, "self_cpu_time_total", 0.0)
            or 0.0
        )
        total_us = float(
            getattr(evt, "device_time_total", 0.0)
            or getattr(evt, "cuda_time_total", 0.0)
            or getattr(evt, "cpu_time_total", 0.0)
            or 0.0
        )
        rows.append(
            {
                "op_name": str(getattr(evt, "key", "")),
                "count": int(getattr(evt, "count", 0)),
                "self_time_ms": self_us / 1000.0,
                "total_time_ms": total_us / 1000.0,
            }
        )
    rows.sort(key=lambda r: r["self_time_ms"], reverse=True)
    return rows


# ---------------------------------------------------------------------------
# Experiment result charting & artifact helpers
# ---------------------------------------------------------------------------


def log_bar_comparison(
    run: Any,
    *,
    chart_key: str,
    table_key: str,
    title: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    baseline_value: float | None = None,
    baseline_label: str = "LookWhere baseline",
    out_path: str | Path | None = None,
) -> None:
    """Log both a crisp matplotlib bar chart and an interactive W&B Table/plot."""
    if not labels or not is_wandb_active(run):
        return
    table = wandb.Table(
        columns=["method", "score", "delta_vs_baseline"],
        data=[
            [lbl, float(val), (float(val) - float(baseline_value)) if baseline_value is not None else 0.0]
            for lbl, val in zip(labels, values)
        ],
    )
    payload: dict[str, Any] = {
        table_key: table,
        f"{chart_key}_interactive": wandb.plot.bar(table, "method", "score", title=title),
    }

    png_path = Path(out_path) if out_path else (_REPO_ROOT / "personal" / "wandb" / f"{chart_key.replace('/', '_')}.png")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(7.2, 1.15 * len(labels)), 4.4))
    colors = [
        "#16a34a" if (baseline_value is not None and v > baseline_value + 1e-6)
        else ("#64748b" if "random" in lbl.lower() else "#2563eb")
        for lbl, v in zip(labels, values)
    ]
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, alpha=0.9, width=0.62)
    if baseline_value is not None:
        ax.axhline(
            baseline_value,
            color="#dc2626",
            linestyle="--",
            linewidth=1.3,
            label=f"{baseline_label} ({baseline_value:.4f})",
        )
        ax.legend(loc="lower right", fontsize=8.5)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(values) * 0.015,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(1.0, max(values) * 1.16))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    payload[chart_key] = wandb.Image(str(png_path), caption=title)
    wandb.log(payload)


def log_nms_sweep_results(
    run: Any,
    rows: list[dict[str, Any]],
    out_csv: str | Path,
) -> None:
    """Log NMS robustness sweep table, coverage curves chart, summary margins, and CSV artifact."""
    if not rows or not is_wandb_active(run):
        return

    cols = list(rows[0].keys()) + ["margin_vs_lookwhere"]
    table_data = []
    best_margin = float("-inf")
    best_row: dict[str, Any] | None = None
    summary_updates: dict[str, Any] = {}

    for r in rows:
        margin = float(r["per_map_nms"]) - float(r["lookwhere_single"])
        table_data.append([r[k] for k in rows[0].keys()] + [margin])
        if margin > best_margin:
            best_margin = margin
            best_row = r
        head = r["head"]
        k = r["k"]
        d = r["nms_dist"]
        summary_updates[f"eval/{head}/k{k}_nms{d}/per_map_nms"] = float(r["per_map_nms"])
        summary_updates[f"eval/{head}/k{k}_nms{d}/lookwhere_single"] = float(r["lookwhere_single"])
        summary_updates[f"eval/{head}/k{k}_nms{d}/margin_vs_lookwhere"] = margin

    if best_row is not None:
        summary_updates["eval/best_margin_vs_lookwhere"] = best_margin
        summary_updates["eval/best_per_map_nms"] = float(best_row["per_map_nms"])
        summary_updates["eval/best_head"] = str(best_row["head"])
        summary_updates["eval/best_k"] = int(best_row["k"])
        summary_updates["eval/best_nms_dist"] = int(best_row["nms_dist"])

    # Render Coverage vs k curves + Margin vs LookWhere chart
    heads = sorted({str(r["head"]) for r in rows})
    nms_dists = sorted({int(r["nms_dist"]) for r in rows})
    k_vals = sorted({int(r["k"]) for r in rows})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    # Left panel: Recall vs k (at nms_dist=2 if present, else first nms_dist)
    focus_d = 2 if 2 in nms_dists else nms_dists[0]
    focus_rows = [r for r in rows if int(r["nms_dist"]) == focus_d]

    lw_by_k = {int(r["k"]): float(r["lookwhere_single"]) for r in focus_rows}
    rand_by_k = {int(r["k"]): float(r["random"]) for r in focus_rows}
    ax1.plot(k_vals, [lw_by_k[k] for k in k_vals], "k--o", linewidth=2.0, label="LookWhere (single map)")
    ax1.plot(k_vals, [rand_by_k[k] for k in k_vals], ":", color="#64748b", marker="x", label="Random")

    palette = ["#2563eb", "#16a34a", "#ea580c", "#7c3aed", "#db2777", "#0891b2"]
    for idx, head in enumerate(heads):
        h_rows = {int(r["k"]): float(r["per_map_nms"]) for r in focus_rows if str(r["head"]) == head}
        xs = [k for k in k_vals if k in h_rows]
        ys = [h_rows[k] for k in xs]
        ax1.plot(xs, ys, "-s", color=palette[idx % len(palette)], linewidth=2.0, label=f"SoftWhere {head} (nms={focus_d})")
    ax1.set_xlabel("Selected Patch Budget k")
    ax1.set_ylabel("ADE20K Small-Object Recall")
    ax1.set_title(f"Coverage vs Patch Budget k (nms_dist={focus_d})", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    # Right panel: Margin vs LookWhere across (head, nms_dist) averaged over k
    bar_labels: list[str] = []
    bar_margins: list[float] = []
    for head in heads:
        for d in nms_dists:
            sub = [float(r["per_map_nms"]) - float(r["lookwhere_single"]) for r in rows if str(r["head"]) == head and int(r["nms_dist"]) == d]
            if sub:
                bar_labels.append(f"{head}\nnms={d}")
                bar_margins.append(float(np.mean(sub)))
    xb = np.arange(len(bar_labels))
    b_colors = ["#16a34a" if m >= 0 else "#dc2626" for m in bar_margins]
    ax2.bar(xb, bar_margins, color=b_colors, alpha=0.88)
    ax2.axhline(0.0, color="#0f172a", linewidth=1.0)
    for xi, m in zip(xb, bar_margins):
        ax2.text(xi, m + (0.003 if m >= 0 else -0.008), f"{m:+.3f}", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bar_labels, fontsize=8)
    ax2.set_ylabel("Mean Recall Margin vs LookWhere")
    ax2.set_title("Mean Small-Object Recall Gain over LookWhere", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle(f"SoftWhere NMS Robustness Sweep — {Path(out_csv).stem}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    chart_path = _REPO_ROOT / "personal" / "wandb" / f"{Path(out_csv).stem}_curves.png"
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    wandb.log(
        {
            **summary_updates,
            "eval/nms_sweep_table": wandb.Table(columns=cols, data=table_data),
            "eval/coverage_curves": wandb.Image(str(chart_path), caption=Path(out_csv).name),
        }
    )
    run.summary.update(summary_updates)

    if _env_flag("WANDB_LOG_ARTIFACT", True) and Path(out_csv).is_file():
        art = wandb.Artifact(name=f"nms-sweep-{run.id}", type="dataset")
        art.add_file(str(out_csv), name=Path(out_csv).name)
        run.log_artifact(art, aliases=["latest"])


def log_checkpoint_artifact(
    run: Any,
    path: str | Path,
    *,
    artifact_prefix: str = "softwhere-head",
    metadata: dict[str, Any] | None = None,
    aliases: tuple[str, ...] = ("latest",),
) -> None:
    """Upload a saved `.pt` checkpoint to W&B as a versioned model artifact."""
    if not is_wandb_active(run) or not _env_flag("WANDB_LOG_ARTIFACT", True):
        return
    p = Path(path)
    if not p.is_file():
        return
    art = wandb.Artifact(
        name=f"{artifact_prefix}-{run.id}",
        type="model",
        metadata=metadata or {},
    )
    art.add_file(str(p), name=p.name)
    run.log_artifact(art, aliases=list(aliases))
