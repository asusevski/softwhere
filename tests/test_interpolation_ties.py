"""Regression cases for ties at the spatial interpolation cutoff."""

import math

import pytest
import torch

from lookwhere.utils import upsample_grid_nn


def test_reversed_selection_changes_legacy_fifth_neighbor_only():
    # At (18,18), four cardinal neighbors are 2 cells away. Four diagonals
    # tie for fifth place at sqrt(8). The lowest diagonal ID is 608.
    ids = torch.tensor([610, 758, 682, 686, 608, 612, 756, 760, 0, 2, 4, 6, 8, 10, 12, 14])
    ids = torch.stack([ids, ids.flip(0)])
    features = torch.zeros(37**2, 1)
    features[608] = 1
    features[[612, 756, 760]] = -1
    values = features[ids]
    queries = torch.tensor([[684], [684]])

    legacy = upsample_grid_nn(ids, values, 37, query_ids=queries)
    disabled = upsample_grid_nn(ids, values, 37, query_ids=queries, canonical_ties=False)
    assert torch.equal(legacy, disabled)
    assert legacy[0].item() > 0 > legacy[1].item()

    fixed = upsample_grid_nn(ids, values, 37, query_ids=queries, canonical_ties=True)
    assert torch.equal(fixed[0], fixed[1])
    assert fixed[0].item() == pytest.approx(1 / (1 + 4 * math.sqrt(2)))


@pytest.mark.parametrize("budget", [16, 72, 128])
@pytest.mark.parametrize("power", [1, 2])
def test_canonical_dense_and_sampled_are_permutation_invariant(budget, power):
    rng = torch.Generator().manual_seed(budget)
    # Use only even coordinates so every image has many equidistant candidates.
    axis = torch.arange(0, 37, 2)
    lattice = (axis[:, None] * 37 + axis).flatten()
    ids = torch.stack([lattice[torch.randperm(len(lattice), generator=rng)[:budget]]
                       for _ in range(3)])
    values = torch.randn(3, budget, 4, generator=rng)
    order = torch.rand(3, budget, generator=rng).argsort(dim=1)
    permuted_ids = ids.gather(1, order)
    permuted_values = values[torch.arange(3)[:, None], order]
    queries = torch.randint(37**2, (3, 10), generator=rng)
    queries[:, :2] = ids[:, :2]
    kwargs = dict(grid_size=37, distance_power=power, canonical_ties=True)
    dense = upsample_grid_nn(ids, values, **kwargs)
    shuffled = upsample_grid_nn(permuted_ids, permuted_values, **kwargs)
    assert torch.equal(dense, shuffled)
    sampled = upsample_grid_nn(permuted_ids, permuted_values, query_ids=queries, **kwargs)
    expected = dense.flatten(1, 2)[torch.arange(3)[:, None], queries]
    assert torch.equal(sampled, expected)


def test_tie_break_is_lowest_id_even_for_long_equal_distance_runs():
    # A stable distance sort must preserve ID order even beyond small-sort sizes.
    ids = torch.arange(48, -1, -1).reshape(1, -1)
    ids = ids[ids != 24].reshape(1, -1)
    values = ids.float().unsqueeze(-1)
    result = upsample_grid_nn(ids, values, 7, K=1, canonical_ties=True)
    # The four nearest IDs to position 24 are 17, 23, 25, 31.
    assert result[0, 3, 3, 0].item() == 17
