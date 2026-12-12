"""Independently measure geometry on all 1,369 lattice sites."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist
import torch

import coverage_layouts as layouts


_GRID = np.array([37 * y + x for y in (2, 6, 11, 16, 20, 25, 30, 34)
                  for x in (2, 6, 10, 14, 18, 22, 26, 30, 34)])
_SITES = np.indices((37, 37)).reshape(2, -1).T
_ARMS = ("J11", "J23", "J47", "R11", "R23", "R47")


def test_row_replay_across_shards_batches_and_padding():
    state = torch.get_rng_state()
    rows = torch.tensor([0, 17, 20177, 18178, 17, 2**32])
    generate = layouts.CoverageLayouts()
    full = generate(rows)
    assert tuple(full) == _ARMS
    perm = torch.tensor([5, 4, 1, 0, 3, 2])
    shards = [layouts.CoverageLayouts()(rows[p]) for p in perm.split(3)]
    empty = generate(rows[:0])
    for name, ids in full.items():
        assert ids.shape == (len(rows), 72) and ids.dtype == torch.long
        assert ids.device.type == "cpu" and empty[name].shape == (0, 72)
        assert torch.equal(ids[perm], torch.cat([part[name] for part in shards]))
        assert torch.equal(ids[1], ids[4])
    assert not torch.equal(full["J11"][0], full["J11"][-1])
    assert torch.equal(state, torch.get_rng_state())


def test_jitter_is_one_independent_offset_per_center_and_axis():
    result = layouts.CoverageLayouts()(torch.arange(96))
    nearest = cdist(_SITES, _SITES[_GRID], "chebyshev").argmin(axis=1)
    for name in _ARMS[:3]:
        ids = result[name].numpy()
        assert ids.min() >= 0 and ids.max() < 1369 and (np.diff(ids) > 0).all()
        # Jitter can reorder centers within a row, so match by location.
        centers = nearest[ids]
        assert (np.sort(centers) == np.arange(72)).all()
        dy, dx = (_SITES[ids] - _SITES[_GRID[centers]]).T
        assert abs(dy).max() == abs(dx).max() == 1
        frequencies = np.bincount((3 * dy + dx + 4).ravel()) / ids.size
        assert len(frequencies) == 9 and (abs(frequencies - 1 / 9) < .02).all()
        assert all(pdist(_SITES[row], "chebyshev").min() >= 2 for row in ids)
    assert len({result[key].numpy().tobytes() for key in _ARMS[:3]}) == 3


def test_random_pool_has_diversity_spacing_and_per_layout_coverage():
    generator = layouts.CoverageLayouts()
    pool = generator._layouts
    assert len(np.unique(pool, axis=0)) == len(pool) >= 128
    assert pool.min() >= 0 and pool.max() < 1369 and (np.diff(pool) > 0).all()
    grid_dist = cdist(_SITES, _SITES[_GRID]).min(axis=1)
    for row in pool:
        assert pdist(_SITES[row], "chebyshev").min() >= 2
        dist = cdist(_SITES, _SITES[row]).min(axis=1)
        assert abs(dist.mean() - grid_dist.mean()) <= .025
        assert abs((dist <= 2).mean() - (grid_dist <= 2).mean()) <= .01

    result = generator(torch.arange(512))
    available = {row.tobytes() for row in pool}
    for name in _ARMS[3:]:
        drawn = {row.tobytes() for row in result[name].numpy()}
        assert len(drawn) >= 128 and drawn <= available
    assert len({result[key].numpy().tobytes() for key in _ARMS[3:]}) == 3


def test_pool_fails_closed_if_no_candidates_qualify(monkeypatch):
    monkeypatch.setattr(layouts, "_candidate", lambda rng: np.full((72, 2), -1))
    with pytest.raises(RuntimeError, match="Only 0"):
        layouts._pool.__wrapped__()


@pytest.mark.parametrize("rows", [
    [-1], torch.tensor([-1]), torch.tensor([1.]), torch.tensor(1),
    torch.tensor([[0]]), torch.empty(1, device="meta", dtype=torch.long),
])
def test_invalid_original_rows(rows):
    with pytest.raises(ValueError, match="row IDs"):
        layouts.CoverageLayouts()(rows)
