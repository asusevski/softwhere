"""Reciprocal patch donors must stay together within ranks, batches and splits."""

import math
from itertools import chain, product

import pytest

from lookwhere.swap_data import pair_order, pair_shard_indices


def test_interleaves_halves_with_separate_split_offsets():
    assert pair_order(6, 4) == [0, 3, 1, 4, 2, 5, 6, 8, 7, 9]
    assert pair_order(2, 2) == [0, 1, 2, 3]


def test_nondivisible_global_batch_and_padding_only_ranks():
    # The second batch includes the split boundary but no pair crosses it.
    shards = [pair_shard_indices(6, 4, 4, rank, 5) for rank in range(5)]
    assert shards == [[0, 3, 1, 4], [2, 5, 6, 8], [7, 9, 7, 9],
                      [7, 9, 7, 9], [7, 9, 7, 9]]


def test_paired_sampler_across_batch_and_world_sizes():
    for train, holdout, batch, world in product(
        (2, 4, 6, 10, 18), (2, 4, 8, 14), (2, 4, 6, 16), (1, 2, 3, 4, 8)
    ):
        n = train + holdout
        shards = [pair_shard_indices(train, holdout, batch, r, world) for r in range(world)]
        size = math.ceil(n / (batch * world)) * batch
        for shard in shards:
            assert len(shard) == size
            for offset in range(0, size, batch):
                rows = shard[offset:offset + batch]
                for i, row in enumerate(rows):
                    start, count = (0, train) if row < train else (train, holdout)
                    partner = start + (row - start + count // 2) % count
                    assert rows[i ^ 1] == partner != row

        joined = list(chain.from_iterable(shards))
        assert joined[:n] == pair_order(train, holdout)
        assert sorted(joined[:n]) == list(range(n))
        assert joined[n:] == [train + holdout // 2 - 1, n - 1] * ((size * world - n) // 2)


def test_full_ade_layout_and_restored_query_donors():
    train, holdout = 18178, 2000
    shards = [pair_shard_indices(train, holdout, 16, r, 4) for r in range(4)]
    assert [len(shard) for shard in shards] == [5056] * 4
    rows = list(chain.from_iterable(shards))
    assert rows[train - 2:train + 2] == [9088, 18177, 18178, 19178]
    assert rows[train + holdout:] == [19177, 20177] * 23

    donors = [None] * (train + holdout)
    for pos, row in enumerate(rows[:train + holdout]):
        donors[row] = rows[pos ^ 1]
    assert donors[train:] == list(range(19178, 20178)) + list(range(18178, 19178))
    assert all(donors[donor] == row for row, donor in enumerate(donors))


@pytest.mark.parametrize("field", ["train_count", "holdout", "batch_size"])
@pytest.mark.parametrize("bad", [0, -2, 3, 2.0, True, None])
def test_reject_invalid_even_sizes(field, bad):
    sizes = dict(train_count=6, holdout=4, batch_size=2)
    sizes[field] = bad
    with pytest.raises(ValueError, match=field):
        pair_shard_indices(**sizes, rank=0, world_size=1)
    if field != "batch_size":
        with pytest.raises(ValueError, match=field):
            pair_order(sizes["train_count"], sizes["holdout"])


@pytest.mark.parametrize("bad", [0, -1, 2.0, True, None])
def test_reject_invalid_world_size(bad):
    with pytest.raises(ValueError, match="world_size"):
        pair_shard_indices(6, 4, 2, 0, bad)


@pytest.mark.parametrize("bad", [-1, 2, 3, 1.0, False, None])
def test_reject_invalid_rank(bad):
    with pytest.raises(ValueError, match="rank"):
        pair_shard_indices(6, 4, 2, bad, 2)
