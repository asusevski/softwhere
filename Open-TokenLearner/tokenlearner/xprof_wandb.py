"""W&B + XProf bridge for Open-TokenLearner.

Uses SoftWhere's full `lookwhere/wandb_xprof.py` when run inside the `softwhere`
workspace, and degrades cleanly to a self-contained fallback when
`Open-TokenLearner` is imported standalone outside `softwhere`.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import wandb


def _try_import_softwhere_wandb_xprof():
    lw_dir = Path(__file__).resolve().parents[2] / "lookwhere"
    if (lw_dir / "wandb_xprof.py").is_file():
        if str(lw_dir) not in sys.path:
            sys.path.insert(0, str(lw_dir))
        try:
            import wandb_xprof  # type: ignore

            return wandb_xprof
        except Exception:
            return None
    return None


_SW = _try_import_softwhere_wandb_xprof()


def _load_local_dotenv() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for path in (repo_root / ".env", Path("/mnt/data/softwhere/.env"), Path("/mnt/data/.env")):
        if not path.is_file():
            continue
        try:
            for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k:
                    os.environ.setdefault(k, v)
                    if k.lower().startswith("wandb_"):
                        os.environ.setdefault(k.upper(), v)
        except OSError:
            continue


def resolve_wandb_mode(explicit_mode: str | None = None) -> str:
    if _SW is not None:
        return _SW.resolve_wandb_mode(explicit_mode)
    _load_local_dotenv()
    raw = explicit_mode or os.environ.get("WANDB_MODE")
    if raw and raw.strip():
        return raw.strip().lower()
    if os.environ.get("WANDB_API_KEY", "").strip():
        return "online"
    netrc = Path.home() / ".netrc"
    if netrc.is_file() and "api.wandb.ai" in netrc.read_text(errors="ignore"):
        return "online"
    print("[wandb] No W&B credentials detected; using WANDB_MODE=offline.")
    return "offline"


def finish_distributed_run(ctx: Any) -> None:
    if _SW is not None:
        return _SW.finish_distributed_run(ctx)
    if ctx.enabled:
        if ctx.is_main:
            wandb.teardown()
        torch.distributed.barrier()
        if ctx.device.type != "cpu":
            torch.accelerator.synchronize()


def is_wandb_active(run: Any) -> bool:
    if _SW is not None:
        return _SW.is_wandb_active(run)
    if run is None:
        return False
    settings = getattr(run, "settings", None)
    return not (settings is not None and getattr(settings, "mode", None) == "disabled")


def make_step_tracker(device: torch.device | str, warmup_steps: int = 3, sync_every: int = 25):
    if _SW is not None:
        return _SW.StepPerfTracker(device=device, warmup_steps=warmup_steps, sync_every=sync_every)

    class _FallbackTracker:
        def __init__(self) -> None:
            self._t0 = time.perf_counter()
            self._step_t0: float | None = None
            self.times_ms: list[float] = []
            self.total_images = 0

        def start_step(self, *, measure_from: int | None = None) -> None:
            self._step_t0 = time.perf_counter()

        def end_step(self, step: int, batch_size: int, force_sync: bool = False) -> dict[str, float]:
            now = time.perf_counter()
            dt = max(now - (self._step_t0 or now), 1e-9)
            self.times_ms.append(dt * 1000.0)
            self.total_images += int(batch_size)
            return {"perf/step_ms": dt * 1000.0, "perf/imgs_per_sec": batch_size / dt}

        def summary(self) -> dict[str, float]:
            if not self.times_ms:
                return {}
            wall = max(time.perf_counter() - self._t0, 1e-9)
            return {
                "perf/total_steps": float(len(self.times_ms)),
                "perf/total_wall_s": wall,
                "perf/overall_imgs_per_sec": self.total_images / wall,
            }

    return _FallbackTracker()


def make_xprof_capture(
    device: torch.device | str,
    run_name: str,
    total_steps: int,
    enabled: bool | None = None,
    start_step: int | None = None,
    active_steps: int | None = None,
    profile_dir: str | Path | None = None,
):
    if _SW is not None:
        return _SW.XProfCapture(
            device=device,
            run_name=run_name,
            total_steps=total_steps,
            enabled=enabled,
            start_step=start_step,
            active_steps=active_steps,
            profile_dir=profile_dir,
        )

    class _NoOpXProf:
        end_step_exclusive = total_steps

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        @contextlib.contextmanager
        def step_context(self, step: int, label: str = "train_step"):
            yield

        def log_to_wandb(self, run: Any, perf_tracker: Any = None, title: str | None = None) -> dict[str, Any]:
            if perf_tracker is not None and is_wandb_active(run):
                summ = perf_tracker.summary()
                if summ:
                    wandb.log(summ)
                    run.summary.update(summ)
                return summ
            return {}

    return _NoOpXProf()


def make_wandb_settings():
    try:
        interval = float(os.environ.get("WANDB_STATS_INTERVAL", "2.0"))
        if interval > 0:
            return wandb.Settings(x_stats_sampling_interval=interval)
    except Exception:
        pass
    return None
