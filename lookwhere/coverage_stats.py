"""Paired ADE coverage comparisons and geometry on the 37 by 37 patch grid."""

from functools import cache

import numpy as np
import torch

if __package__:
    from . import ablation_stats
else:  # Entry point launched from lookwhere/.
    import ablation_stats


SEEDS = ablation_stats.SEEDS
CONTROL_ARMS = ("O", "G") + tuple(f"{a}{s}" for a in ("J", "R") for s in SEEDS)
HEAD_ARMS = ("O", "G", "B", "C")
BOOTSTRAP_DRAWS = ablation_stats.BOOTSTRAP_DRAWS
MARGIN_PP = ablation_stats.MARGIN_PP
INTERVAL_PCT = 98.75  # Bonferroni for each family of four contrasts.
_GRID = 37


def analyze(scores: dict, *, seed: int = 42) -> dict:
    """Pool valid counts on paired whole-image draws, conditional on banks and seeds."""
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer supported by torch.Generator")
    # Select the expected schema by size. The shared validator checks exact keys.
    arms = CONTROL_ARMS if isinstance(scores, dict) and len(scores) == len(CONTROL_ARMS) else HEAD_ARMS
    images = ablation_stats._image_counts(scores, arms=arms)
    totals = ablation_stats._pooled_counts(images, seed)
    queries = totals[:, 0]
    hits = dict(zip(arms, totals[:, 1:].unbind(1), strict=True))
    accuracy = {arm: (100 * h[0] / queries[0]).item() for arm, h in hits.items()}
    gains = {}
    if arms == CONTROL_ARMS:
        # Shared denominators let us subtract integer totals before division,
        # preserving exact half-point boundaries even for three-seed means.
        n = len(SEEDS)
        for arm in ("J", "R"):
            combined = sum(hits[f"{arm}{s}"] for s in SEEDS)
            accuracy[arm] = (100 * combined[0] / (n * queries[0])).item()
            gains[f"{arm}-G"] = 100 * (combined - n * hits["G"]) / (n * queries)
    else:
        for arm in ("B", "G"):
            gains[f"C-{arm}"] = 100 * (hits["C"] - hits[arm]) / queries

    return {"accuracy_pct": accuracy, "contrasts": intervals(gains)}


def intervals(gains: dict) -> dict:
    """Each vector starts with the observed effect, then the bootstrap draws."""
    tail = (100 - INTERVAL_PCT) / 200
    contrasts = {}
    for key, values in gains.items():
        levels = values.new_tensor([tail, 1 - tail])
        low, high = torch.quantile(values[1:], levels).tolist()
        contrasts[key] = dict(gain_pp=values[0].item(), low_pp=low, high_pp=high,
                              decision=ablation_stats._decision(low, high))
    return contrasts


@cache
def _squared_distances() -> np.ndarray:
    """Exact squared distances between flat grid IDs, at most 2 * 36**2."""
    axis = np.arange(_GRID, dtype=np.int16)
    d2 = (axis[:, None] - axis[None, :]) ** 2
    return (d2[:, None, :, None] + d2[None, :, None, :]).reshape(_GRID**2, _GRID**2)


def geometry(ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Per image: lattice mean distance, fraction within 2, sampled sum and count.

    The last two columns are totals over valid sampled positions only. Divide
    their pooled sums by the total valid query count, including no padding.
    """
    for name, t, width in (("ids", ids, 72), ("positions", positions, 10)):
        if (not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype != torch.long
                or t.ndim != 2 or t.shape[1] != width):
            raise ValueError(f"{name} must be a CPU long tensor of shape [batch, {width}]")
    if len(ids) != len(positions):
        raise ValueError("ids and positions must have the same batch size")
    picks, queries = ids.numpy(), positions.numpy()
    if np.any((picks < 0) | (picks >= _GRID**2)) or np.any(np.diff(picks, axis=1) <= 0):
        raise ValueError("ids must be sorted, unique and in grid bounds")
    if np.any((queries < -1) | (queries >= _GRID**2)):
        raise ValueError("positions must be in grid bounds or -1 for padding")

    table = _squared_distances()
    out = np.empty((len(ids), 4), dtype=np.float64)
    # Bound the [batch, 72, 1369] int16 lookup to about 6 MiB.
    for start in range(0, len(ids), 32):
        rows = slice(start, start + 32)
        p, q = picks[rows], queries[rows]
        # On the integer grid only a pick itself may be less than two units
        # away. All eight Chebyshev neighbors have squared distance 1 or 2.
        if np.count_nonzero(table[p[:, :, None], p[:, None, :]] < 4) != p.size:
            raise ValueError("ids violate minimum Chebyshev spacing of two")
        nearest = np.sqrt(table[p].min(axis=1), dtype=np.float64)
        valid = q >= 0
        sampled = np.take_along_axis(nearest, q.clip(min=0), axis=1)
        out[rows, 0] = nearest.mean(axis=1)
        out[rows, 1] = (nearest <= 2).mean(axis=1)
        out[rows, 2] = (sampled * valid).sum(axis=1)
        out[rows, 3] = ((sampled <= 2) & valid).sum(axis=1)
    return torch.from_numpy(out)
