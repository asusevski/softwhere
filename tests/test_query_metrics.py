"""Synthetic paired questions with known target patches."""

import math

import pytest
import torch

from query_metrics import query_metrics


def pair():
    maps = torch.tensor([[[[3.0, 1.0]], [[1.0, 1.0]]]])
    return [maps, torch.ones_like(maps), torch.tensor([[0]]), torch.tensor([[1]]),
            torch.tensor([[[1, 0]]]), torch.tensor([[[0, 1]]])]


def test_vision_only_no_shift():
    a, _, idx, _, left, right = pair()
    scores = query_metrics(a, 10 * a, idx, idx, left, right)
    assert scores["symmetric_kl"].item() == pytest.approx(0.0)
    assert scores["matched_recall"].item() == scores["swapped_recall"].item() == 0.5
    assert scores["recall_gain"].item() == 0


def test_known_shift_averages_aligned_slots_and_preserves_direction():
    scores = query_metrics(*pair())
    # The first slot is (3/4, 1/4) vs (1/2, 1/2). The second contributes zero.
    forward = (0.75 * math.log(1.5) + 0.25 * math.log(0.5)) / 2
    reverse = (0.5 * math.log(2 / 3) + 0.5 * math.log(2)) / 2
    assert scores["kl_a_to_b"].item() == pytest.approx(forward)
    assert scores["kl_b_to_a"].item() == pytest.approx(reverse)
    assert scores["symmetric_kl"].item() == pytest.approx((forward + reverse) / 2)
    assert scores["matched_recall"].item() == 1
    assert scores["swapped_recall"].item() == 0
    assert scores["recall_gain"].item() == 1


def test_recall_uses_saved_indices_even_when_maps_are_identical():
    a = torch.ones(2, 1, 2, 3)
    left = torch.tensor([[[1, 0, 0], [1, 0, 0]]], dtype=torch.bool).expand(2, -1, -1)
    right = left.flip(-1)
    idx = torch.tensor([[3, 3], [5, 5]], dtype=torch.int32)
    scores = query_metrics(a, a, idx, idx.flip(0), left, right)
    torch.testing.assert_close(scores["symmetric_kl"], torch.zeros(2))
    torch.testing.assert_close(scores["recall_gain"], torch.tensor([1.0, -1.0]))


def test_zero_mass_is_uniform_and_empty_selection_misses():
    a, uniform, idx, _, left, right = pair()
    empty = idx[:, :0]
    scores = query_metrics(torch.zeros_like(a), uniform, empty, empty, left, right)
    assert all(value.item() == 0 for value in scores.values())


def test_overlapping_masks_count_a_shared_hit_for_both_questions():
    maps = torch.ones(1, 1, 1, 3)
    left = torch.tensor([[[1, 1, 0]]])
    scores = query_metrics(maps, maps, torch.tensor([[0]]), torch.tensor([[1]]),
                           left, left.flip(-1))
    assert scores["matched_recall"].item() == 1
    assert scores["swapped_recall"].item() == 0.5
    assert scores["recall_gain"].item() == 0.5


def test_disjoint_low_precision_maps_stay_finite():
    a = torch.tensor([[[[65504, 0]]]], dtype=torch.float16)
    scores = query_metrics(a, a.flip(-1), *pair()[2:])
    assert scores["symmetric_kl"].item() == pytest.approx(math.log(1e8))


@pytest.mark.parametrize("position, invalid, message", [
    (0, torch.ones(1, 1, 2), "maps"),
    (1, torch.ones(1, 1, 1, 2), "maps"),
    (2, torch.tensor([0]), "indices"),
    (3, torch.tensor([[0, 1]]), "indices"),
    (4, torch.ones(1, 2, 1), "masks"),
    (5, torch.ones(2, 1, 2), "masks"),
    (0, torch.full((1, 2, 1, 2), -1.0), "nonnegative"),
    (1, torch.full((1, 2, 1, 2), float("nan")), "finite"),
    (2, torch.tensor([[-1]]), "indices"),
    (3, torch.tensor([[2]]), "indices"),
    (2, torch.tensor([[0.5]]), "indices"),
    (4, torch.zeros(1, 1, 2), "nonempty"),
    (5, torch.tensor([[[1, 2]]]), "binary"),
])
def test_invalid_pairs(position, invalid, message):
    args = pair()
    args[position] = invalid
    with pytest.raises(ValueError, match=message):
        query_metrics(*args)
