"""Score independent ADE selector policies on ranks sharing one host's disk."""

from collections.abc import Sequence
from pathlib import Path

import torch

if __package__:
    from .swap_stats import ARMS as SWAP_ARMS
    from .transfer_scores import score_transfer
else:  # Entry point launched from lookwhere/.
    from swap_stats import ARMS as SWAP_ARMS
    from transfer_scores import score_transfer


def _score(features, labels, train_count):
    counts = {}
    metrics = score_transfer("ade", features, labels, train_count, per_image=counts)
    return {
        "metrics": metrics,
        "correct": counts["correct"].tolist(),
        "queries": counts["queries"].tolist(),
    }


def _score_swaps(parts, order, images, train_count, rank, world_size):
    if not isinstance(order, list) or len(order) != images or any(type(i) is not int for i in order):
        raise ValueError("swap_order must have one integer per unpadded image")
    for start, end in ((0, train_count), (train_count, images)):
        rows = order[start:end]
        if sorted(rows) != list(range(start, end)):
            raise ValueError("swap_order must permute bank and query indices separately")
        pairs = zip(rows[::2], rows[1::2])
        if len(rows) % 2 or any(abs(a - b) != len(rows) // 2 for a, b in pairs):
            raise ValueError("swap_order must place reciprocal half-shift partners together")

    assigned = sorted(SWAP_ARMS)[rank::world_size]
    if not assigned:
        return {}
    first = parts[0][0]["O"]
    labels = torch.empty((images, 10), dtype=torch.long, device="cpu")
    indices = torch.tensor(order, dtype=torch.long, device="cpu")
    blocks = []
    offset = 0
    for shard, take in parts:
        for key in ("O", "S", "G"):
            x = shard[key]
            if (x.ndim != 3 or x.shape[:2] != shard["labels"].shape
                    or x.size(2) != first.size(2) or x.dtype != first.dtype):
                raise ValueError(f"{key} must have consistent [N,10,D] shape and dtype")
        ids = indices[offset:offset + take]
        labels.index_copy_(0, ids, shard["labels"][:take])
        # A shard can straddle the bank/query boundary. Keep only views of
        # each side and scatter directly into a single manifest-order buffer.
        cut = min(take, max(0, train_count - offset))
        if cut:
            blocks.append((0, shard, slice(0, cut), ids[:cut]))
        if cut < take:
            blocks.append((1, shard, slice(cut, take), ids[cut:]))
        offset += take

    features = first.new_empty((images, *first.shape[1:]))
    results = {}
    for arm in assigned:
        for side, shard, rows, ids in blocks:
            features.index_copy_(0, ids, shard[arm[side]][rows])
        results[arm] = _score(features, labels, train_count)
    return results


@torch.no_grad()
def score_shards(
    paths: Sequence[str | Path], *, rank: int, world_size: int, images: int, train_count: int,
    swap_order: list[int] | None = None,
) -> dict[str, dict]:
    """Score sorted feature names [rank::world_size] against the full image split.

    Supply one torch.save file per rank, in contiguous image order with any
    padding at the global tail. Every file has long labels [N,10] and feature
    tensors [N,10,D]. Only the assigned policies' feature data are read.
    Each result contains metrics and holdout-image lists of correct and valid
    query counts. The caller handles synchronization and merging across ranks.

    For swaps, swap_order maps unpadded extraction rows to manifest indices.
    Use O/S/G features to score sorted two-letter arms (bank first, query
    second), restoring labels and features before neighbor selection.
    """
    if not 0 <= rank < world_size or len(paths) != world_size:
        raise ValueError("Expected a valid rank and one shard per rank")
    if not 0 < train_count < images:
        raise ValueError("train_count must leave both training and holdout images")

    shards = [torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in paths]
    names = sorted(shards[0].keys() - {"labels"})
    if not names or "labels" not in shards[0] or any(s.keys() != shards[0].keys() for s in shards):
        raise ValueError("Each shard must have labels and the same nonempty set of features")

    # Trim before concatenation. Small runs can have entire ranks of padding.
    remaining = images
    parts = []
    for shard in shards:
        labels = shard["labels"]
        if labels.ndim != 2 or labels.size(1) != 10 or labels.dtype != torch.long:
            raise ValueError("Each shard needs long labels of shape [N,10]")
        take = min(remaining, len(labels))
        if take:
            parts.append((shard, take))
            remaining -= take
    if remaining:
        raise ValueError("Fewer shard rows than requested images")

    if swap_order is not None:
        if names != ["G", "O", "S"]:
            raise ValueError("Swap shards must contain only labels and O, S, G features")
        return _score_swaps(parts, swap_order, images, train_count, rank, world_size)

    assigned = names[rank::world_size]
    if not assigned:
        return {}
    rows = [shard["labels"][:take] for shard, take in parts]
    labels = rows[0] if len(rows) == 1 else torch.cat(rows)
    results = {}
    features = None
    for name in assigned:
        chunks = []
        for shard, take in parts:
            tensor = shard[name]
            if tensor.ndim != 3 or tensor.shape[:2] != shard["labels"].shape:
                raise ValueError(f"{name} must match the shard labels with shape [N,10,D]")
            if chunks and (tensor.size(2) != chunks[0].size(2) or tensor.dtype != chunks[0].dtype):
                raise ValueError(f"Inconsistent feature dimension or dtype across shards for {name}")
            chunks.append(tensor[:take])

        # Reuse one contiguous bank across policies. A single active shard
        # already supplies the entire split as an mmap view, so never write it.
        first = chunks[0]
        if len(chunks) == 1:
            features = first
        else:
            if features is not None and (
                features.size(2) != first.size(2) or features.dtype != first.dtype
            ):
                features = None
            features = torch.cat(chunks, out=features)

        results[name] = _score(features, labels, train_count)
    return results
