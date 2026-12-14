"""TorchTPU / accelerator smoke test for SoftWhere.

Run on a single chip:
    .venv/bin/python tpu/verify_tpu.py
Run across all chips on a ct6e-standard-4t VM:
    ./tpu/run_tpu_dist.sh tpu/verify_tpu.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "lookwhere", REPO_ROOT / "Open-TokenLearner"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import softwhere_config  # noqa: E402
from device_utils import (  # noqa: E402
    all_reduce_sum,
    amp_autocast,
    cleanup_distributed,
    cpu_state_dict,
    init_distributed,
    load_state_dict_cpu,
    save_checkpoint_cpu,
    seed_all,
    synchronize,
)
from modeling import TokenLearnerSelectorHead  # noqa: E402
from tokenlearner.checkpoint import capture_rng, restore_rng  # noqa: E402
from tokenlearner.modules import LayerNorm  # noqa: E402


def main() -> None:
    dist_ctx = init_distributed()
    device = dist_ctx.device
    try:
        seed_all(42 + dist_ctx.rank, device=device)

        if dist_ctx.is_main:
            acc_avail = hasattr(torch, "accelerator") and torch.accelerator.is_available()
            acc_count = torch.accelerator.device_count() if acc_avail else 0
            print(f"torch version:        {torch.__version__}")
            print(f"config backend:       {softwhere_config.ACCELERATOR_BACKEND}")
            print(f"resolved device:      {device}")
            print(f"accelerator devices:  {acc_count}")
            print(
                f"distributed:          enabled={dist_ctx.enabled} "
                f"backend={dist_ctx.backend} world_size={dist_ctx.world_size}"
            )

        # 1. bf16 matmul check under amp_autocast
        a = torch.randn((128, 128), device=device)
        b = torch.randn((128, 128), device=device)
        with amp_autocast(device):
            c = a @ b
        synchronize(device)
        assert torch.isfinite(c).all().item(), "matmul produced non-finite values"

        # 2. SoftWhere TokenLearner-SR head forward + backward
        head = TokenLearnerSelectorHead(
            dim=64, num_tokens=4, variant="v10", agg="max", sr_mode="conv", sr_ratio=4
        ).to(device)
        x = torch.randn((2, 121, 64), device=device)
        with amp_autocast(device):
            out = head(x)
            loss = out.pow(2).mean()
        loss.backward()
        synchronize(device)
        grads_ok = all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in head.parameters()
        )
        assert grads_ok, "TokenLearnerSelectorHead produced missing or non-finite gradients"

        # TokenLearnerViT feeds BF16 tokens to a LayerNorm with FP32 weights.
        # Check the actual lowering on TPU before starting a long training run.
        if device.type == "tpu":
            norm = LayerNorm(64).to(device)
            tokens = torch.randn((2, 8, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
            with amp_autocast(device):
                normalized = norm(tokens)
            normalized.float().square().mean().backward()
            assert torch.isfinite(tokens.grad).all().item(), "mixed precision LayerNorm backward failed"

        # Exercise the actual per-rank generator collectives before training.
        states = capture_rng(dist_ctx)
        sample = torch.rand(16, device=device)
        restore_rng(dist_ctx, states)
        torch.testing.assert_close(sample.cpu(), torch.rand(16, device=device).cpu(), rtol=0, atol=0)

        # 3. Portable CPU checkpoint round-trip (rank 0)
        if dist_ctx.is_main:
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "head.pt"
                save_checkpoint_cpu(cpu_state_dict(head), ckpt)
                loaded = load_state_dict_cpu(ckpt)
                assert all(t.device.type == "cpu" for t in loaded.values())

        # 4. Distributed collective check (SPMD-safe across all ranks)
        if dist_ctx.enabled:
            token = torch.tensor([1.0], device=device)
            all_reduce_sum(token)
            synchronize(device)
            expected = float(dist_ctx.world_size)
            got = float(token.cpu().item())
            assert abs(got - expected) < 1e-4, f"all_reduce expected {expected}, got {got}"

        if dist_ctx.is_main:
            print(
                f"PASS: SoftWhere smoke test succeeded on {device} "
                f"(loss={loss.detach().float().item():.6f})"
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
