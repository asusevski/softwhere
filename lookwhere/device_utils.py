"""Device-agnostic runtime helpers for SoftWhere (TorchTPU, CUDA, and CPU).

Reads the central ``ACCELERATOR_BACKEND`` switch from ``softwhere_config.py``
(overrideable via ``SOFTWHERE_BACKEND`` or ``SOFTWHERE_DEVICE``) and abstracts
device selection, AMP autocast, GradScaler, RNG seeding, CPU-portable
checkpoints, optional ``torch.compile``, and ``torchrun`` distributed execution
(``tpu_dist`` on TPU, ``nccl`` on CUDA, ``gloo`` on CPU).
"""

from __future__ import annotations

import contextlib
import inspect
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import softwhere_config  # noqa: E402

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


class _NoOpGradScaler:
    """Drop-in disabled GradScaler avoiding CUDA-only warnings on TPU/CPU."""

    def is_enabled(self) -> bool:
        return False

    def scale(self, outputs: Any) -> Any:
        return outputs

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        return None

    def step(self, optimizer: torch.optim.Optimizer, *args: Any, **kwargs: Any) -> Any:
        return optimizer.step(*args, **kwargs)

    def update(self, new_scale: float | None = None) -> None:
        return None

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        return None


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    backend: str | None
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def tpu_is_available() -> bool:
    """Return True when TorchTPU exposes an active TPU accelerator."""
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        try:
            if torch.accelerator.current_accelerator().type == "tpu":
                return True
        except Exception:
            pass
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is not None:
        is_avail = getattr(tpu_mod, "is_available", None)
        if callable(is_avail):
            try:
                return bool(is_avail())
            except Exception:
                return False
    return False


def resolve_device(requested: str | None = None) -> torch.device:
    """Resolve the active ``torch.device`` from arg -> env -> softwhere_config.

    Explicitly selecting ``"tpu"`` or ``"cuda"`` fails loudly if that hardware
    is unavailable so runs never silently fall back to slow CPU execution.
    """
    explicit_dev = requested or os.environ.get("SOFTWHERE_DEVICE")
    if explicit_dev and explicit_dev.strip().lower() not in ("auto", "tpu", "cuda", "cpu"):
        dev = torch.device(explicit_dev.strip())
        if dev.type == "tpu" and not tpu_is_available():
            raise RuntimeError(
                f"Requested device '{dev}', but no TorchTPU device is available. "
                "Run on a TPU VM with `uv sync --extra tpu`, or switch "
                "ACCELERATOR_BACKEND in softwhere_config.py (or set SOFTWHERE_BACKEND=cuda|cpu)."
            )
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device '{dev}', but CUDA is not available. "
                "Install CUDA wheels with `uv sync --extra cuda`, or switch "
                "ACCELERATOR_BACKEND in softwhere_config.py (or set SOFTWHERE_BACKEND=tpu|cpu)."
            )
        return dev

    backend = softwhere_config.get_configured_backend(explicit_dev)
    if backend == "auto":
        if tpu_is_available():
            return torch.device("tpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            return torch.accelerator.current_accelerator()
        return torch.device("cpu")

    if backend == "tpu":
        if not tpu_is_available():
            raise RuntimeError(
                "ACCELERATOR_BACKEND is set to 'tpu', but no TorchTPU device is available. "
                "On a TPU VM, run `uv sync --extra tpu`. On a GPU or CPU machine, flip "
                "ACCELERATOR_BACKEND in softwhere_config.py to 'cuda', 'cpu', or 'auto' "
                "(or pass SOFTWHERE_BACKEND=cuda|cpu)."
            )
        return torch.device("tpu")

    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "ACCELERATOR_BACKEND is set to 'cuda', but no CUDA GPU is available. "
                "Run `uv sync --extra cuda` on a GPU host, or flip ACCELERATOR_BACKEND in "
                "softwhere_config.py to 'tpu', 'cpu', or 'auto' (or pass SOFTWHERE_BACKEND=tpu|cpu)."
            )
        return torch.device("cuda")

    return torch.device("cpu")


def get_amp_dtype(device: torch.device | str) -> torch.dtype:
    """Return the configured AMP dtype for ``device``."""
    dev = torch.device(device)
    dtype_name = softwhere_config.get_amp_dtype_name(dev.type)
    if dtype_name not in _DTYPE_MAP:
        raise ValueError(f"Unsupported AMP dtype {dtype_name!r}; expected one of {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[dtype_name]


def amp_autocast(
    device: torch.device | str,
    dtype: torch.dtype | None = None,
    enabled: bool = True,
):
    """Return a device-appropriate ``torch.amp.autocast`` context (or no-op on CPU)."""
    dev = torch.device(device)
    amp_dtype = dtype or get_amp_dtype(dev)
    if not enabled or dev.type not in ("cuda", "tpu") or amp_dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.amp.autocast(dev.type, dtype=amp_dtype)


def make_grad_scaler(
    device: torch.device | str,
    enabled: bool = True,
    dtype: torch.dtype | None = None,
):
    """Enable GradScaler only for CUDA fp16; return a no-op scaler for TPU/bf16/CPU."""
    dev = torch.device(device)
    amp_dtype = dtype or get_amp_dtype(dev)
    use_scaler = bool(enabled and dev.type == "cuda" and amp_dtype == torch.float16)
    if not use_scaler:
        return _NoOpGradScaler()
    return torch.amp.GradScaler("cuda", enabled=True)


def seed_all(seed: int, device: torch.device | str | None = None) -> None:
    """Seed Python, NumPy, PyTorch CPU, and active accelerator RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev_type = torch.device(device).type if device is not None else None
    if (dev_type in (None, "cuda")) and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if dev_type in (None, "tpu"):
        tpu_mod = getattr(torch, "tpu", None)
        manual_seed_all = getattr(tpu_mod, "manual_seed_all", None) if tpu_mod is not None else None
        if callable(manual_seed_all) and tpu_is_available():
            manual_seed_all(seed)


def synchronize(device: torch.device | str | None = None) -> None:
    """Synchronize the active accelerator stream when needed."""
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type == "cpu":
        return
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        torch.accelerator.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def _to_cpu_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    return obj


def cpu_state_dict(obj: nn.Module | dict[str, Any]) -> dict[str, Any]:
    """Return a CPU-resident state_dict portable across TPU, CUDA, and CPU."""
    if isinstance(obj, nn.Module):
        mod = obj.module if hasattr(obj, "module") else obj
        sd = mod.state_dict()
    else:
        sd = obj
    return _to_cpu_tree(sd)


def save_checkpoint_cpu(obj: Any, path: str | os.PathLike[str]) -> None:
    """Save a checkpoint or state_dict with all tensors detached on CPU."""
    torch.save(_to_cpu_tree(obj), path)


def load_state_dict_cpu(path: str | os.PathLike[str], weights_only: bool = True) -> Any:
    """Load a checkpoint onto CPU first to avoid backend-specific storage errors."""
    return torch.load(path, map_location="cpu", weights_only=weights_only)


def init_distributed(requested_device: str | None = None) -> DistributedContext:
    """Initialize ``torch.distributed`` when launched via ``torchrun``.

    Uses ``tpu_dist`` on TPU (one process per chip, each bound to ``tpu``),
    ``nccl`` on CUDA (bound to ``cuda:{LOCAL_RANK}``), and ``gloo`` on CPU.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    base_device = resolve_device(requested_device)
    if world_size <= 1:
        return DistributedContext(
            enabled=False,
            rank=0,
            local_rank=0,
            world_size=1,
            backend=None,
            device=base_device,
        )

    if base_device.type == "tpu":
        backend = "tpu_dist"
        device = torch.device("tpu")
    elif base_device.type == "cuda":
        backend = "nccl"
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        backend = "gloo"
        device = torch.device("cpu")

    if not dist.is_initialized():
        dist.init_process_group(backend=backend)

    return DistributedContext(
        enabled=True,
        rank=dist.get_rank(),
        local_rank=local_rank,
        world_size=dist.get_world_size(),
        backend=backend,
        device=device,
    )


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """SPMD-safe all-reduce sum across distributed ranks (no-op if single process)."""
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def cleanup_distributed() -> None:
    """Cleanly destroy the process group when initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


_Callable = TypeVar("_Callable", bound=Callable)


def maybe_compile(
    module: _Callable,
    device: torch.device | str,
    enable: bool = False,
    *,
    fullgraph: bool = False,
    dynamic: bool | None = None,
) -> _Callable:
    """Optionally compile a module or function, selecting the TorchTPU backend on TPU."""
    if not enable:
        return module
    options = {}
    if torch.device(device).type == "tpu":
        options["backend"] = "tpu"
    if fullgraph:
        options["fullgraph"] = True
    if dynamic is not None:
        options["dynamic"] = dynamic
    # Static closures for different patch budgets share a Python code object.
    # Give each its own recompile limit on versions that support isolation.
    if fullgraph and dynamic is False and "isolate_recompiles" in inspect.signature(torch.compile).parameters:
        options["isolate_recompiles"] = True
    return torch.compile(module, **options)
