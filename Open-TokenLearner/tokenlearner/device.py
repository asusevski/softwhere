"""Device-agnostic runtime helpers for Open-TokenLearner (TorchTPU, CUDA, CPU).

Works both inside the ``softwhere`` workspace (honoring ``softwhere_config.py``)
and standalone when ``Open-TokenLearner`` is used on its own.
"""

from __future__ import annotations

import contextlib
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _load_softwhere_config():
    parent_root = Path(__file__).resolve().parents[2]
    if (parent_root / "softwhere_config.py").is_file():
        if str(parent_root) not in sys.path:
            sys.path.insert(0, str(parent_root))
        try:
            import softwhere_config
            return softwhere_config
        except Exception:
            return None
    return None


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


def _configured_backend(override: str | None = None) -> str:
    cfg = _load_softwhere_config()
    if cfg is not None:
        return cfg.get_configured_backend(override)
    raw = override or os.environ.get("SOFTWHERE_BACKEND") or os.environ.get("BACKEND") or "auto"
    backend = raw.strip().lower()
    if backend not in ("tpu", "cuda", "cpu", "auto"):
        raise ValueError(f"Unsupported accelerator backend {raw!r}")
    return backend


def resolve_device(requested: str | None = None) -> torch.device:
    """Resolve active device via explicit arg -> env -> softwhere_config -> auto."""
    explicit_dev = requested or os.environ.get("SOFTWHERE_DEVICE")
    if explicit_dev and explicit_dev.strip().lower() not in ("auto", "tpu", "cuda", "cpu"):
        dev = torch.device(explicit_dev.strip())
        if dev.type == "tpu" and not tpu_is_available():
            raise RuntimeError(f"Requested device '{dev}', but TorchTPU is unavailable.")
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{dev}', but CUDA is unavailable.")
        return dev

    backend = _configured_backend(explicit_dev)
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
                "ACCELERATOR_BACKEND is 'tpu', but no TorchTPU device is available. "
                "Update softwhere_config.py or set SOFTWHERE_BACKEND=cuda|cpu."
            )
        return torch.device("tpu")

    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "ACCELERATOR_BACKEND is 'cuda', but no CUDA GPU is available. "
                "Update softwhere_config.py or set SOFTWHERE_BACKEND=tpu|cpu."
            )
        return torch.device("cuda")

    return torch.device("cpu")


def get_amp_dtype(device: torch.device | str) -> torch.dtype:
    dev = torch.device(device)
    cfg = _load_softwhere_config()
    if cfg is not None:
        name = cfg.get_amp_dtype_name(dev.type)
    else:
        name = os.environ.get("SOFTWHERE_AMP_DTYPE") or (
            "bfloat16" if dev.type in ("tpu", "cuda") else "float32"
        )
    name = name.strip().lower()
    if name not in _DTYPE_MAP:
        raise ValueError(f"Unsupported AMP dtype {name!r}")
    return _DTYPE_MAP[name]


def amp_autocast(
    device: torch.device | str,
    dtype: torch.dtype | None = None,
    enabled: bool = True,
):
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
    dev = torch.device(device)
    amp_dtype = dtype or get_amp_dtype(dev)
    use_scaler = bool(enabled and dev.type == "cuda" and amp_dtype == torch.float16)
    if not use_scaler:
        return _NoOpGradScaler()
    return torch.amp.GradScaler("cuda", enabled=True)


def seed_all(seed: int, device: torch.device | str | None = None) -> None:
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


def save_checkpoint_cpu(obj: Any, path: str | os.PathLike[str]) -> None:
    """Replace the previous checkpoint only after a complete write."""
    target = Path(path)
    tmp = tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False)
    try:
        with tmp:
            torch.save(_to_cpu_tree(obj), tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, target)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def init_distributed(requested_device: str | None = None) -> DistributedContext:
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
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def maybe_compile(
    module: nn.Module,
    device: torch.device | str,
    enable: bool = False,
) -> nn.Module:
    if not enable:
        return module
    dev = torch.device(device)
    if dev.type == "tpu":
        return torch.compile(module, backend="tpu")
    return torch.compile(module)
