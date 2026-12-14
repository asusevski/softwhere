"""Exact cosine search and evaluation for frozen image, patch or pixel features.

Inputs live on the same device. Flatten feature grids to [rows, channels] for
search. Label IDs are zero based and any void ID must be supplied explicitly.
"""

import math

import torch
import torch.nn.functional as F


def _check_search(queries, bank, k, query_chunk_size, bank_chunk_size):
    if queries.ndim != 2 or bank.ndim != 2 or queries.shape[1] != bank.shape[1] or not bank.shape[1]:
        raise ValueError("queries and bank must be matrices with the same nonzero feature dimension")
    if not queries.is_floating_point() or not bank.is_floating_point():
        raise TypeError("features must be floating point")
    if queries.device != bank.device:
        raise ValueError("queries and bank must be on the same device")
    if not 1 <= k <= len(bank):
        raise ValueError("k must be between 1 and the number of bank rows")
    if query_chunk_size < 1 or bank_chunk_size < 1:
        raise ValueError("chunk sizes must be positive")
    return torch.float64 if torch.float64 in (queries.dtype, bank.dtype) else torch.float32


def _check_labels(*labels, device, num_classes):
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    if any(t.device != device for t in labels):
        raise ValueError("labels must be on the same device as the other inputs")
    integers = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if any(t.dtype not in integers for t in labels):
        raise TypeError("labels must be integers")


def _block_topk(query, blocks, k):
    """Search normalized blocks, keeping at most k winners between blocks."""
    best = best_indices = None
    for start, block, ignored in blocks:
        similarity = query @ block.T
        if ignored is not None:
            similarity.masked_fill_(ignored, -torch.inf)
        values, indices = similarity.topk(min(k, len(block)), dim=1)
        del similarity
        indices = indices + start
        if best is not None:
            values = torch.cat((best, values), dim=1)
            indices = torch.cat((best_indices, indices), dim=1)
            values, positions = values.topk(min(k, values.size(1)), dim=1)
            indices = indices.gather(1, positions)
        best, best_indices = values, indices
    return best, best_indices


def _topk(query, bank, k, bank_chunk_size, bank_labels=None, ignore_index=None):
    def blocks():
        for start in range(0, len(bank), bank_chunk_size):
            block = bank[start:start + bank_chunk_size].to(query.dtype)
            ignored = None if ignore_index is None else bank_labels[start:start + len(block)].long() == ignore_index
            yield start, F.normalize(block, dim=1), ignored

    query = F.normalize(query, dim=1)
    with torch.autocast(query.device.type, enabled=False):
        return _block_topk(query, blocks(), k)


@torch.no_grad()
def cosine_knn(
    queries: torch.Tensor, bank: torch.Tensor, *, k: int,
    query_chunk_size: int = 1024, bank_chunk_size: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return descending cosine similarities and global bank indices, both [Q, k].

    Zero vectors have zero similarity. Ties follow torch.topk (indices may vary
    with chunking). Reduced-precision inputs are promoted to float32 per block.
    """
    dtype = _check_search(queries, bank, k, query_chunk_size, bank_chunk_size)
    scores = torch.empty((len(queries), k), dtype=dtype, device=queries.device)
    indices = torch.empty_like(scores, dtype=torch.long)
    for start in range(0, len(queries), query_chunk_size):
        rows = slice(start, start + query_chunk_size)
        scores[rows], indices[rows] = _topk(queries[rows].to(dtype), bank, k, bank_chunk_size)
    return scores, indices


@torch.no_grad()
def weighted_knn(
    queries: torch.Tensor, bank: torch.Tensor, bank_labels: torch.Tensor, *,
    k: int, num_classes: int, temperature: float | None = None, ignore_index: int | None = None,
    query_chunk_size: int = 1024, bank_chunk_size: int = 8192, return_scores: bool = False,
) -> torch.Tensor:
    """Predict [Q] labels or return [Q, num_classes] normalized class votes.

    Each eligible neighbor contributes one vote (ties favor the smallest label).
    Supplying a temperature instead weights by exp(cosine / temperature). Ignored bank
    labels are excluded before top-k. If fewer than k remain, use all of them.
    An entirely ignored bank yields ignore_index predictions and zero votes.
    """
    dtype = _check_search(queries, bank, k, query_chunk_size, bank_chunk_size)
    _check_labels(bank_labels, device=bank.device, num_classes=num_classes)
    if bank_labels.shape != (len(bank),):
        raise ValueError("bank_labels must contain one label per bank row")
    if temperature is not None and (not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature must be finite and positive")
    shape = (len(queries), num_classes) if return_scores else (len(queries),)
    output = torch.empty(shape, device=queries.device, dtype=dtype if return_scores else torch.long)
    for start in range(0, len(queries), query_chunk_size):
        rows = slice(start, start + query_chunk_size)
        similarities, indices = _topk(
            queries[rows].to(dtype), bank, k, bank_chunk_size, bank_labels, ignore_index
        )
        labels = bank_labels[indices].long()
        # Subtract before division for small temperatures. Masked slots have
        # zero weight and need a legal scatter index even when all are masked.
        missing = similarities.isneginf()
        peak = similarities[:, :1].masked_fill(missing[:, :1], 0)
        weights = (~missing).to(dtype) if temperature is None else ((similarities - peak) / temperature).exp()
        votes = weights.new_zeros((len(weights), num_classes))
        votes.scatter_add_(1, labels.masked_fill(missing, 0), weights)
        if return_scores:
            output[rows] = votes / weights.sum(dim=1, keepdim=True).clamp_min(1)
        else:
            predictions = votes.argmax(dim=1)
            if ignore_index is not None:
                predictions.masked_fill_(missing[:, 0], ignore_index)
            output[rows] = predictions
    return output


def confusion_matrix(
    predictions: torch.Tensor, targets: torch.Tensor, *, num_classes: int,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """Count equal-shaped grids in an additive int64 [target, prediction] matrix.

    Only target positions equal to ignore_index are skipped. Predictions at
    evaluated positions and all non-ignored targets must be in [0, num_classes).
    """
    _check_labels(predictions, targets, device=targets.device, num_classes=num_classes)
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same shape")
    target = targets.reshape(-1).long()
    pred = predictions.reshape(-1).long()
    valid = torch.ones_like(target, dtype=torch.bool) if ignore_index is None else target != ignore_index
    # Fixed-size scatter avoids data-dependent filtering or histogram sizing.
    # Reject bad class IDs rather than letting them alias a neighboring row.
    in_range = (target >= 0) & (target < num_classes) & (pred >= 0) & (pred < num_classes)
    bins = (target * num_classes + pred).masked_fill(~in_range, num_classes**2)
    counts = target.new_zeros(num_classes**2)
    counts.scatter_add_(0, bins.masked_fill(~valid, 0), valid.long())
    return counts.view(num_classes, num_classes)


def mean_iou(confusion: torch.Tensor) -> torch.Tensor:
    """Scalar mIoU over nonempty unions after summing integer confusion matrices.

    Classes present only in predictions count as zero IoU. No evaluated
    positions yields NaN.
    """
    if confusion.ndim != 2 or confusion.size(0) != confusion.size(1):
        raise ValueError("confusion must be a square matrix")
    _check_labels(confusion, device=confusion.device, num_classes=len(confusion))
    counts = confusion.long()
    intersection = counts.diagonal()
    union = counts.sum(0) + counts.sum(1) - intersection
    return (intersection / union.clamp_min(1)).sum() / (union > 0).sum()
