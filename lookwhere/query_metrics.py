"""Paired diagnostics for two questions about the same image, using saved selections."""

import torch
from torch import Tensor


def _spatial_distribution(maps: Tensor) -> Tensor:
    if not maps.is_floating_point() or not torch.isfinite(maps).all() or (maps < 0).any():
        raise ValueError("maps must be finite nonnegative floating-point weights")

    # Scale before summing to avoid overflow, including for unnormalized weights.
    weights = maps.flatten(2)
    if weights.dtype != torch.float64:
        weights = weights.float()
    weights = weights.masked_fill(weights.amax(-1, keepdim=True) == 0, 1.0)
    weights = weights / weights.amax(-1, keepdim=True)
    prob = (weights / weights.sum(-1, keepdim=True)).clamp_min(1e-8)
    return prob / prob.sum(-1, keepdim=True)


@torch.no_grad()
def query_metrics(
    maps_a: Tensor, maps_b: Tensor,
    indices_a: Tensor, indices_b: Tensor,
    mask_a: Tensor, mask_b: Tensor,
) -> dict[str, Tensor]:
    """Return one value per image [B] for each metric. Average over images to report.

    Maps are nonnegative weights [B,S,H,W] with aligned fovea slots. Normalize
    each slot over H*W, floor probabilities at 1e-8 and renormalize (zero mass
    becomes uniform). kl_a_to_b is mean_s KL(A_s || B_s) in nats. symmetric_kl
    averages both directions. Permuting slots can change KL even at fixed coverage.

    Each binary mask [B,H,W] marks one target. Empty masks are invalid. Use the
    actual preselected int32/int64 indices [B,K] in row-major order (y*W+x).
    A hit means any selected patch touches the target. Duplicates count once,
    K=0 always misses, and overlapping targets can both be hit. Matched recall
    averages hits A-on-A and B-on-B, swapped averages B-on-A and A-on-B.
    Positive recall_gain means matching the question helps. No top-k is rerun.
    """
    if maps_a.ndim != 4 or maps_a.shape != maps_b.shape or 0 in maps_a.shape:
        raise ValueError("maps must share a nonempty [B,S,H,W] shape")
    b, _, h, w = maps_a.shape
    if mask_a.shape != (b, h, w) or mask_b.shape != mask_a.shape:
        raise ValueError("masks must match the maps' [B,H,W] grid")
    if indices_a.ndim != 2 or indices_a.shape[0] != b or indices_b.shape != indices_a.shape:
        raise ValueError("indices must share a [B,K] shape")
    if any(t.device != maps_a.device for t in (maps_b, indices_a, indices_b, mask_a, mask_b)):
        raise ValueError("all inputs must be on the same device")

    for mask in (mask_a, mask_b):
        if not ((mask == 0) | (mask == 1)).all() or not mask.bool().flatten(1).any(1).all():
            raise ValueError("each target mask must be binary and nonempty")
    for idx in (indices_a, indices_b):
        if idx.dtype not in (torch.int32, torch.int64) or ((idx < 0) | (idx >= h * w)).any():
            raise ValueError("indices must be int32 or int64 within [0,H*W)")

    p, q = _spatial_distribution(maps_a), _spatial_distribution(maps_b)
    log_ratio = p.log() - q.log()
    forward = (p * log_ratio).sum(-1).mean(-1).clamp_min(0)
    reverse = (-q * log_ratio).sum(-1).mean(-1).clamp_min(0)

    def hit(mask: Tensor, idx: Tensor) -> Tensor:
        return mask.flatten(1).gather(1, idx.long()).bool().any(1).float()

    matched = (hit(mask_a, indices_a) + hit(mask_b, indices_b)) / 2
    swapped = (hit(mask_a, indices_b) + hit(mask_b, indices_a)) / 2
    return {
        "kl_a_to_b": forward,
        "kl_b_to_a": reverse,
        "symmetric_kl": (forward + reverse) / 2,
        "matched_recall": matched,
        "swapped_recall": swapped,
        "recall_gain": matched - swapped,
    }
