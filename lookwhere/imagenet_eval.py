"""Full ImageNet-1K validation for dense and native LookThere checkpoints."""

import time

import torch
import torch.nn.functional as F

if __package__:
    from .device_utils import all_reduce_sum, amp_autocast, synchronize
    from .lookthere_model import _cascade
else:
    from device_utils import all_reduce_sum, amp_autocast, synchronize
    from lookthere_model import _cascade


_IMAGES, _BATCH, _PATCHES = 50_000, 8, 37 * 37


def _gather(value, ctx):
    """One disjoint slot per rank using only the supported SUM collective."""
    slots = torch.zeros(ctx.world_size, device="cpu", dtype=torch.float32)
    slots[ctx.rank] = value
    return all_reduce_sum(slots.to(ctx.device)).cpu()


def _batch_size(batch):
    """Report invalid input or exhaustion collectively before any rank enters the forward."""
    if batch is None:
        return -1
    images, labels, rows, valid = batch
    if (any(t.device.type != "cpu" for t in batch) or len(images) != _BATCH or images.dtype != torch.float32
            or labels.shape != rows.shape or rows.shape != valid.shape or valid.shape != (_BATCH,)
            or valid.dtype != torch.bool or labels.dtype != torch.long or rows.dtype != torch.long
            or ((labels[valid] < 0) | (labels[valid] >= 1000)).any()
            or ((rows[valid] < 0) | (rows[valid] >= _IMAGES)).any()):
        return -2
    return int(valid.sum())


def _native(logits, rows, valid, model, seed, ctx):
    # select() has already added model.logit_offset. Match the released three-level
    # CPU sampler, using the validation split size for disjoint per-seed streams.
    scores = logits.float().cpu().reshape(_BATCH, 1, 37, 37)
    levels = [F.adaptive_avg_pool2d(scores, size) for size in (6, 18)] + [scores]
    sites = [[0] for _ in range(_BATCH)]
    fallback = torch.zeros(_BATCH, dtype=torch.bool, device="cpu")
    good = torch.isfinite(scores[valid]).all()
    if good:
        for i in valid.nonzero().flatten().tolist():
            rng = torch.Generator(device="cpu").manual_seed(seed * _IMAGES + int(rows[i]))
            choice, _ = _cascade([level[i:i + 1] for level in levels], model, rng)
            sites[i], fallback[i] = choice

    # Use a shared static width, including on ranks with no valid tail rows.
    peaks = _gather(max(map(len, sites)) if good else -1, ctx)
    if (peaks < 0).any():
        raise ValueError("Nonfinite validation selector logits")
    width = next(k for k in (128, 256, 512, _PATCHES) if k >= int(peaks.max()))
    ids = torch.zeros((_BATCH, width), dtype=torch.long, device="cpu")
    for i, selected in enumerate(sites):
        ids[i, :len(selected)] = torch.tensor(selected, device="cpu")
    mask = torch.arange(width, device="cpu") < torch.tensor(list(map(len, sites)), device="cpu")[:, None]
    return ids, mask, fallback


def _check_overlap(overlap, ctx):
    """Reject mismatched masks collectively, before timing the inference pass."""
    mode = 0 if overlap is None else 1
    if mode and not (isinstance(overlap, torch.Tensor) and overlap.device.type == "cpu"
                     and overlap.dtype == torch.bool and overlap.shape == (_IMAGES,)):
        mode = -1
    modes = _gather(mode, ctx)
    if mode < 0 or (modes != mode).any():
        raise ValueError("Expected the same CPU bool validation overlap vector on every rank")
    if mode:
        counts = all_reduce_sum(overlap.float().to(ctx.device)).cpu()
        if ((counts != 0) & (counts != ctx.world_size)).any():
            raise ValueError("Validation overlap masks differ across ranks")


def _metrics(records):
    n, top1, top5, loss, kept, capacity, forced = records.double().sum(0).tolist()
    if not n:
        raise ValueError("No disjoint validation images")
    return dict(images=int(n), correct=int(top1), correct5=int(top5),
                top1_pct=100 * top1 / n, top5_pct=100 * top5 / n, ce=loss / n,
                mean_k=kept / n, mean_capacity=capacity / n, sparsity_pct=100 * (1 - kept / (n * _PATCHES)),
                fallback=int(forced))


def _evaluate(model, loader, ctx, dense, seed, smoke, overlap):
    # One owner per row makes duplicates detectable even if a missing image
    # cancels the extra observation. Sum across images in FP64 on the host.
    records = torch.zeros((_IMAGES, 7), dtype=torch.float32, device="cpu")
    if dense:
        kept = torch.full((_BATCH,), _PATCHES, device="cpu")
        width = _PATCHES
        fallback = torch.zeros(_BATCH, dtype=torch.bool, device="cpu")
    synchronize(ctx.device)
    _check_overlap(overlap, ctx)
    start = time.perf_counter()
    batches = 0
    iterator = iter(loader)
    while not smoke or batches < 2:
        size = -2
        try:
            batch = next(iterator, None)
            size = _batch_size(batch)
        finally:
            # Other ranks must also exit if a local loader raises.
            sizes = _gather(size, ctx)
        if (sizes == -1).all():
            break
        total = int(sizes.sum())
        remaining = _IMAGES - batches * _BATCH * ctx.world_size
        if (sizes < 0).any() or not total or (not smoke and total != min(remaining, _BATCH * ctx.world_size)):
            raise ValueError("Invalid, incomplete or uneven validation batch")
        images, labels, rows, valid = batch
        images = images.to(ctx.device)
        with amp_autocast(ctx.device):
            prefix, logits = model.select(images)
            if dense:
                scores = model.extractor.head(model.dense_cls(images, prefix)).float()
        if not dense:
            ids, mask, fallback = _native(logits, rows, valid, model, seed, ctx)
            kept, width = mask.sum(1), mask.size(1)
            with amp_autocast(ctx.device):
                scores = model.classify(images, prefix, ids.to(ctx.device), mask.to(ctx.device)).float()
        if scores.shape != (_BATCH, 1000):
            raise ValueError("Expected 1,000 ImageNet classifier scores per image")
        # Filter on CPU so masked labels and any placeholder predictions never
        # enter CE or accuracy, without creating dynamic shapes on the accelerator.
        scores, target = scores.cpu()[valid], labels[valid]
        top = scores.argsort(dim=1, descending=True, stable=True)[:, :5]
        hits = top.eq(target[:, None])
        ce = F.cross_entropy(scores, target, reduction="none")
        values = torch.stack((torch.ones_like(ce), hits[:, 0], hits.any(1), ce, kept[valid],
                              torch.full_like(ce, width), fallback[valid]), dim=1)
        records.index_add_(0, rows[valid], values)
        batches += 1

    records = all_reduce_sum(records.to(ctx.device)).cpu()
    synchronize(ctx.device)
    durations = _gather(time.perf_counter() - start, ctx)
    seen = records[:, 0]
    if not (seen > 0).any() or (seen > 1).any() or (not smoke and (seen != 1).any()):
        raise ValueError("Missing or duplicate ImageNet validation rows")
    if not torch.isfinite(records).all() or not torch.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError("Invalid validation scores or timing")
    metrics = _metrics(records)
    seconds = float(durations.max())
    metrics.update(batches=batches, seconds=seconds, images_per_second=metrics["images"] / seconds)
    if overlap is not None:
        disjoint = _metrics(records[~overlap])
        for key in ("images", "top1_pct", "top5_pct", "ce", "sparsity_pct"):
            metrics["disjoint_" + key] = disjoint[key]
    return metrics


@torch.no_grad()
def evaluate(model, loader, ctx, *, dense: bool, seed: int = 42, smoke: bool = False,
             overlap: torch.Tensor | None = None) -> dict:
    """Return global metrics on every rank. Smoke mode accepts one or two batches.

    True entries in the optional CPU overlap mask mark validation row IDs seen
    in training. The disjoint subset is scored from the same forward passes.
    """
    modes = [(module, module.training) for module in model.modules()]
    try:
        with torch.random.fork_rng(devices=[]):
            model.eval()
            model.refresh_betas()
            return _evaluate(model, loader, ctx, dense, seed, smoke, overlap)
    finally:
        for module, training in modes:
            module.training = training
