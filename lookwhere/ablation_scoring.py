"""Score independent ADE selector policies on ranks sharing one host's disk."""

from collections.abc import Sequence
from pathlib import Path

import torch

if __package__:
    from .transfer_scores import score_transfer
else:  # Entry point launched from lookwhere/.
    from transfer_scores import score_transfer


@torch.no_grad()
def score_shards(
    paths: Sequence[str | Path], *, rank: int, world_size: int, images: int, train_count: int,
) -> dict[str, dict]:
    """Score sorted feature names [rank::world_size] against the full image split.

    Supply one torch.save file per rank, in contiguous image order with any
    padding at the global tail. Every file has long labels [N,10] and feature
    tensors [N,10,D]. Only the assigned policies' feature data are read.
    Each result contains metrics and holdout-image lists of correct and valid
    query counts. The caller handles synchronization and merging across ranks.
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

        counts = {}
        metrics = score_transfer("ade", features, labels, train_count, per_image=counts)
        results[name] = {
            "metrics": metrics,
            "correct": counts["correct"].tolist(),
            "queries": counts["queries"].tolist(),
        }
    return results
