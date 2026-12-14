"""Exercise both objectives on each chip, outside all training or transfer timings."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lookwhere")]

from device_utils import amp_autocast, cleanup_distributed, init_distributed, seed_all, synchronize
from feature_losses import pat_loss, teacher_topk
from stage2_model import Stage2Model
from utils import upsample_grid_nn


def check_interpolation(device, rng):
    # Real lattice geometry and a small channel dimension for a CPU oracle.
    ids = torch.rand(2, 1369, generator=rng).argsort(dim=-1)[:, :72].contiguous()
    other = ids.roll(1, dims=0)
    x = torch.randn(2, 72, 16, generator=rng, requires_grad=True)
    y = torch.randn(2, 72, 16, generator=rng)
    reference = torch.nn.functional.mse_loss(
        upsample_grid_nn(ids, x, 37, canonical_ties=True),
        upsample_grid_nn(other, y, 37, canonical_ties=True))
    reference.backward()
    student = x.detach().to(device).requires_grad_()
    actual = pat_loss(student, ids.to(device), y.to(device), other.to(device))
    actual.backward()
    torch.testing.assert_close(actual.cpu(), reference, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(student.grad.cpu(), x.grad, rtol=5e-4, atol=2e-6)


def milliseconds(device, fn):
    """Synchronize each timed call. This diagnostic includes Python dispatch."""
    times = []
    for _ in range(8):
        synchronize(device)
        start = time.perf_counter()
        out = fn()
        synchronize(device)
        times.append(1000 * (time.perf_counter() - start))
    if not torch.isfinite(out).all().item():
        raise ValueError("Nonfinite diagnostic value")
    return sum(times[3:]) / 5


def check_model(ctx):
    seed_all(42, ctx.device)
    rng = torch.Generator().manual_seed(42 + ctx.rank)
    check_interpolation(ctx.device, rng)
    model = Stage2Model(ROOT / "lookwhere/lookwhere_dinov2.pt",
                        ROOT / "lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt",
                        ctx.device, 10).train()
    teacher = deepcopy(model.extractor).eval().requires_grad_(False)
    images = torch.randn(16, 3, 518, 518, generator=rng).to(ctx.device)
    report = {"rank": ctx.rank}
    for kind in ("cls", "pat"):
        model.zero_grad(set_to_none=True)
        with amp_autocast(ctx.device):
            _, _, loss = model(images, 37, feature_teacher=teacher, distill_patches=kind == "pat")
        loss.backward()
        if not torch.isfinite(loss).item() or any(p.grad is not None for p in teacher.parameters()):
            raise ValueError("Invalid loss or teacher gradient")
        for name in ("head", "extractor"):
            params = getattr(model, name).parameters()
            norm = torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None]).item()
            if not 0 < norm < float("inf"):
                raise ValueError(f"Invalid {kind} gradient for {name}")
            report[f"{kind}_{name}_norm"] = norm
        report[kind] = loss.item()

    with torch.no_grad():
        selector = model.selector(images.float(), fp32_resize=True)
        scores = selector["selector_map"].cpu()
        ids = teacher_topk(scores, 72).to(ctx.device)
        with amp_autocast(ctx.device):
            def target():
                return teacher(images, selector["prefix_tokens"], teacher_topk(scores, 72).to(ctx.device),
                               return_sparse=True)

            report["teacher_sparse_ms"] = milliseconds(ctx.device, target)
            report["teacher_cls_ms"] = milliseconds(ctx.device, lambda: teacher(
                images, selector["prefix_tokens"], teacher_topk(scores, 72).to(ctx.device),
                return_only_cls=True))
            tokens = target()
            other = torch.rand(16, 1369, generator=rng).argsort(dim=1)[:, :72].contiguous().to(ctx.device)
            report["aligned_patch_mse_ms"] = milliseconds(
                ctx.device, lambda: pat_loss(tokens, other, tokens, ids))
    print("DISTILL_PASS " + json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    context = init_distributed()
    try:
        check_model(context)
    finally:
        cleanup_distributed()
