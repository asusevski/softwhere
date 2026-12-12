"""Image-independent controls on the 37 x 37 patch lattice, in manifest order."""

from functools import cache

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import pdist
import torch


_SIDE, _K = 37, 72
_SEEDS = (11, 23, 47)
_POOL_SIZE = 256


def _centers(n):
    return (2 * np.arange(n) + 1) * _SIDE // (2 * n)


_GRID = (_centers(8)[:, None] * _SIDE + _centers(9)).ravel()


def _coverage(ids):
    mask = np.ones((_SIDE, _SIDE), dtype=bool)
    mask.flat[ids] = False
    distances = distance_transform_edt(mask)
    return distances.mean(), (distances <= 2).mean()


def _candidate(rng):
    """Random equal-area cells in horizontal or vertical bands of unequal widths."""
    n = rng.integers(8, 10)
    # Allocate at least seven sites per band. Give each band area proportional
    # to its population, then space its sites evenly with rare one-step shifts.
    sizes = 7 + rng.multinomial(_K - 7 * n, np.full(n, 1 / n))
    starts = sizes.cumsum() - sizes
    y = np.repeat((2 * starts + sizes) * _SIDE // (2 * _K), sizes)
    index = np.arange(_K) - np.repeat(starts, sizes)
    x = (2 * index + 1) * _SIDE // (2 * np.repeat(sizes, sizes))
    x += rng.choice([-1, 0, 1], size=_K, p=[.05, .90, .05])
    if rng.integers(2):
        y, x = x, y
    return np.column_stack((y, x))


@cache
def _pool():
    """Build once per process. Reject on the full lattice, including border sites."""
    rng = np.random.default_rng(42)
    mean, fraction = _coverage(_GRID)
    accepted = {}
    for _ in range(8192):
        sites = _candidate(rng)
        if sites.min() < 0 or sites.max() >= _SIDE or pdist(sites, "chebyshev").min() < 2:
            continue
        ids = np.sort(sites[:, 0] * _SIDE + sites[:, 1])
        distance, within = _coverage(ids)
        # Leave headroom inside the design limits of 0.025 and 0.01.
        if abs(distance - mean) <= .012 and abs(within - fraction) <= .004:
            accepted[ids.tobytes()] = ids
            if len(accepted) == _POOL_SIZE:
                return np.stack(list(accepted.values()))
    raise RuntimeError(f"Only {len(accepted)} distinct coverage-matched layouts found")


class CoverageLayouts:
    """Assign jitter and a uniform pool draw using only (seed, original image row).

    Center gaps are at least four and edge margins at least two, so independent
    {-1, 0, 1} offsets on both axes preserve spacing and stay inside the lattice.
    """

    def __init__(self):
        self._layouts = _pool()

    def __call__(self, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        if (not isinstance(rows, torch.Tensor) or rows.device.type != "cpu" or
                rows.ndim != 1 or rows.dtype != torch.long or (rows < 0).any()):
            raise ValueError("Expected a 1D CPU long tensor of nonnegative image row IDs")
        jitter, random = {}, {}
        row_ids = rows.tolist()
        for seed in _SEEDS:
            offsets = np.empty((len(rows), 2, _K), dtype=np.int64)
            choices = np.empty(len(rows), dtype=np.int64)
            for i, row in enumerate(row_ids):
                rng = np.random.default_rng([seed, row])
                offsets[i] = rng.integers(-1, 2, (2, _K))
                choices[i] = rng.integers(len(self._layouts))
            ids = _GRID + _SIDE * offsets[:, 0] + offsets[:, 1]
            jitter[f"J{seed}"] = torch.from_numpy(np.sort(ids, axis=1))
            random[f"R{seed}"] = torch.from_numpy(self._layouts[choices])
        return jitter | random
