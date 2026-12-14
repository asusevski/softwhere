"""Compare the batched selector with the scalar diagnostic policy on CPU."""

import pytest
import torch

from patch_selection import select_per_map_nms_batched
from softwhere_experiment_utils import select_per_map_nms


@pytest.mark.parametrize("num_maps", [2, 4, 8])
@pytest.mark.parametrize("k", [16, 72, 128, 136, 219])
def test_distinct_scores_match_reference(num_maps, k):
    grid = 37
    n = grid * grid
    rng = torch.Generator().manual_seed(num_maps)
    # One permutation makes even the across-map maxima free of ties.
    maps = torch.randperm(2 * num_maps * n, generator=rng).view(2, num_maps, n).float()
    actual = select_per_map_nms_batched(maps, k, grid)
    assert actual.shape == (2, k)
    assert actual.dtype == torch.long and actual.device == maps.device
    for scores, picks in zip(maps, actual):
        expected = select_per_map_nms(scores, k, grid)
        assert len(expected) == k
        assert set(picks.tolist()) == expected


def test_suppression_and_fill_are_per_image():
    # The center blocks the entire first image. The second can still pick
    # four corners. Map 1 must skip the used corner and the blocked center.
    maps = torch.tensor([
        [[0, 18, 7, 6, 20, 5, 4, 3, 2], [1, 9, 10, 11, 19, 12, 13, 14, 15]],
        [[20, 19, 18, 17, 16, 15, 14, 13, 12], [11, 10, 29, 8, 28, 6, 5, 4, 21]],
    ]).float()
    assert select_per_map_nms_batched(maps, 4, 3).tolist() == [
        [4, 1, 8, 7],
        [0, 2, 8, 6],
    ]


@pytest.mark.parametrize("num_maps", [2, 4, 8])
def test_ties_and_full_budget(num_maps):
    maps = torch.zeros(2, num_maps, 9, dtype=torch.bfloat16)
    maps[1].fill_(-torch.inf)
    expected = [0, 2, 6, 8, 1, 3, 4, 5, 7]
    assert select_per_map_nms_batched(maps, 9, 3).tolist() == [expected, expected]


def test_budget_smaller_than_map_count():
    maps = torch.eye(4).unsqueeze(0)
    assert select_per_map_nms_batched(maps, 0, 2).shape == (1, 0)
    assert select_per_map_nms_batched(maps, 2, 2, min_dist=1).tolist() == [[0, 1]]


def test_full_graph_with_changing_scores():
    compiled = torch.compile(select_per_map_nms_batched, backend="eager", fullgraph=True)
    maps = torch.arange(36, dtype=torch.float32).view(2, 2, 9)
    for scores in (maps, maps.flip(-1)):
        torch.testing.assert_close(compiled(scores, 3, 3), select_per_map_nms_batched(scores, 3, 3))


@pytest.mark.parametrize("shape,k,grid,dist", [
    ((2, 9), 2, 3, 2),
    ((2, 0, 9), 2, 3, 2),
    ((2, 4, 9), 2, 4, 2),
    ((2, 4, 9), -1, 3, 2),
    ((2, 4, 9), 10, 3, 2),
    ((2, 4, 9), 2, 3, 0),
])
def test_invalid_arguments(shape, k, grid, dist):
    with pytest.raises(ValueError):
        select_per_map_nms_batched(torch.zeros(shape), k, grid, dist)
