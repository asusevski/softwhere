"""Pair-preserving samplers for the bank-first ADE ablation dataset."""


class IndexedImages:
    """Keep the original row alongside the samples delivered by each worker."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.train_count = dataset.train_count

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return (*self.dataset[index], index)


def _positive_even(name: str, value: int) -> None:
    if type(value) is not int or value <= 0 or value % 2:
        raise ValueError(f"{name} must be a positive even integer")


def pair_order(train_count: int, holdout: int) -> list[int]:
    """Map extraction positions to original rows, pairing halves within each split."""
    _positive_even("train_count", train_count)
    _positive_even("holdout", holdout)
    order = []
    for start, size in ((0, train_count), (train_count, holdout)):
        half = size // 2
        for first in range(start, start + half):
            order.extend((first, first + half))
    return order


def pair_shard_indices(
    train_count: int, holdout: int, batch_size: int, rank: int, world_size: int
) -> list[int]:
    """Return a contiguous rank slice of paired dataset IDs in full even batches.

    Concatenate in rank order and trim to train_count + holdout before restoring
    manifest order. Only the global tail repeats the final reciprocal pair.
    """
    _positive_even("batch_size", batch_size)
    if type(world_size) is not int or world_size <= 0:
        raise ValueError("world_size must be a positive integer")
    if type(rank) is not int or not 0 <= rank < world_size:
        raise ValueError("rank must be an integer in [0, world_size)")

    order = pair_order(train_count, holdout)
    global_batch = batch_size * world_size
    batches = (len(order) + global_batch - 1) // global_batch
    size = batches * batch_size
    shard = order[rank * size : (rank + 1) * size]
    shard.extend(order[-2:] * ((size - len(shard)) // 2))
    return shard
