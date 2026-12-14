"""Audit the patch IDs actually used by the extractor, in original image order."""

import torch
from torch.nn.functional import avg_pool2d

from swap_features import _GRID_IDS
from transfer_features import _GRID


def audit_selections(paths, order, train_count, output):
    """Verify the intervention before publishing results. Keep IDs locally for replay."""
    shards = [torch.load(p, weights_only=True, map_location="cpu") for p in paths]
    rows = torch.cat([indices for indices, _ in shards])
    if not torch.equal(rows, torch.tensor(order)):
        raise ValueError("Extracted image rows do not match the expected pair order")
    ids = torch.cat([patches for _, patches in shards])
    if ids.shape != (len(order), 3, 72) or ids.dtype != torch.long:
        raise ValueError("Expected unpadded [images, 3, 72] patch IDs")
    ids = ids[torch.argsort(rows)]
    own, swapped, grid = ids.unbind(1)
    if not torch.equal(grid, _GRID_IDS.expand_as(grid)):
        raise ValueError("Fixed lattice changed")
    if (own < 0).any() or (own >= _GRID**2).any() or (own.diff() <= 0).any():
        raise ValueError("Out-of-range, unsorted or repeated patch IDs")

    # No 2x2 window can contain two selected pixels under Chebyshev distance 2.
    for rows in own.split(512):
        mask = torch.zeros(len(rows), _GRID**2).scatter_(1, rows, 1.0)
        counts = avg_pool2d(mask.view(-1, 1, _GRID, _GRID), 2, stride=1, divisor_override=1)
        if (counts > 1).any():
            raise ValueError("Distance-2 suppression violated")

    overlap = {}
    for name, span in (("bank", slice(None, train_count)), ("queries", slice(train_count, None))):
        a, b = own[span].contiguous(), swapped[span].contiguous()
        if not torch.equal(a.roll(len(a) // 2, dims=0), b):
            raise ValueError(f"Invalid reciprocal swap in {name}")
        idx = torch.searchsorted(a, b).clamp_max(a.size(1) - 1)
        overlap[name] = 100 * (a.gather(1, idx) == b).sum().item() / b.numel()
    torch.save({k: v.short() for k, v in zip("OSG", (own, swapped, grid), strict=True)},
               output / "selections.pt")
    return overlap
