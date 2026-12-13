"""Reference and device-native scoring of CPU transfer features."""

from collections.abc import Callable
from contextlib import AbstractContextManager

import torch
from torch import Tensor

if __package__:
    from .knn import confusion_matrix, cosine_knn, mean_iou, weighted_knn
    from .native_knn import native_predictions
else:  # Scripts run directly from lookwhere/.
    from knn import confusion_matrix, cosine_knn, mean_iou, weighted_knn
    from native_knn import native_predictions


def _check_finite(rows: Tensor, labels: Tensor | None = None) -> None:
    # Avoid a full-bank temporary for the [202100, 768] feature matrix.
    for start in range(0, len(rows), 8192):
        block = slice(start, start + 8192)
        finite = torch.isfinite(rows[block]).all(dim=1)
        if labels is not None:
            finite |= labels[block] == -1
        if not finite.all():
            raise ValueError("non-padding features must be finite")


def _accuracy(
    correct: Tensor, queries: Tensor, *, per_image: dict[str, Tensor] | None = None,
) -> dict[str, float | int]:
    if per_image is not None:
        per_image.update(correct=correct, queries=queries)
    hits = correct.sum().item()
    total = queries.sum().item()
    return {"top1_pct": 100.0 * hits / total, "correct": hits, "queries": total}


def _check_hr(features: Tensor, labels: Tensor, train_count: int) -> None:
    if train_count != 0:
        raise ValueError("hr requires train_count=0")
    if features.ndim != 2 or labels.shape != (len(features), 1000) or labels.dtype != torch.bool:
        raise ValueError("hr requires [N,D] features and boolean [N,1000] labels")
    if len(features) < 4:
        raise ValueError("hr requires at least 4 images")
    _check_finite(features)


def _hr_reference(features: Tensor, labels: Tensor, **chunks) -> Tensor:
    _, candidates = cosine_knn(features, features, k=4, **chunks)
    # Skip self wherever it occurs, preserving rank. When tied embeddings
    # push self out of the top four, take the first three unchanged.
    is_self = candidates[:, :3] == torch.arange(len(features))[:, None]
    ranks = torch.arange(3) + is_self.cumsum(dim=1)
    neighbors = candidates.gather(1, ranks)
    predicted = labels.new_empty(len(labels), dtype=torch.long)
    size = chunks.get("query_chunk_size", 1024)
    for start in range(0, len(labels), size):
        block = slice(start, start + size)
        votes = labels[neighbors[block]].sum(dim=1, dtype=torch.int32)
        predicted[block] = votes.argmax(dim=1)
    return predicted


def _prepare_ade(features: Tensor, labels: Tensor, train_count: int):
    if features.ndim != 3 or features.size(1) != 10 or labels.shape != features.shape[:2]:
        raise ValueError("ade requires [N,10,D] features and [N,10] labels")
    if labels.dtype != torch.long or ((labels < -1) | (labels >= 150)).any():
        raise ValueError("ade requires long labels in 0..149 or -1 for void/padding")
    if not 0 < train_count < len(features):
        raise ValueError("ade train_count must leave both training and validation images")

    bank = features[:train_count].flatten(0, 1)
    bank_labels = labels[:train_count].flatten()
    keys = (bank_labels != -1).sum().item()
    if keys < 20:
        raise ValueError(f"ade requires at least 20 eligible training keys, got {keys}")
    valid = labels[train_count:] != -1
    targets = labels[train_count:][valid]
    if not len(targets):
        raise ValueError("ade requires at least one non-void validation query")
    queries = features[train_count:][valid]
    _check_finite(bank, bank_labels)
    _check_finite(queries)

    return queries, bank, bank_labels, valid, targets, keys


@torch.no_grad()
def score_transfer(
    task: str, features: Tensor, labels: Tensor, train_count: int, *,
    per_image: dict[str, Tensor] | None = None, device: torch.device | str | None = None,
    predictions: dict[str, Tensor] | None = None,
    deterministic: bool = False, diagnostics: dict[str, Tensor] | None = None,
    step_context: Callable[[int], AbstractContextManager] | None = None,
    query_chunk_size: int | None = None, bank_chunk_size: int | None = None,
) -> dict[str, float | int]:
    """Return top1_pct, correct and queries for CPU feature tensors.

    hr uses leave-one-out 3-NN on [N,D] and boolean [N,1000] multi-hot labels.
    Each neighbor votes once per marked class. Any true class counts as correct.
    ade uses 20-NN on [N,10,D] with long [N,10] labels, ignoring -1. The first
    train_count images supply the keys. Also report keys and sample_miou_pct
    over classes with nonempty unions across all sampled validation positions.
    Both tasks break class vote ties in favor of the lowest class ID.

    If provided, per_image receives CPU long vectors "correct" and "queries"
    in evaluation image order, including zeros for all-void validation images.
    predictions["labels"] receives the actual 1D CPU long predictions in valid
    query order (ADE image-major, skipping void positions).

    By default device=None keeps the CPU reference (1024 queries by 8192
    bank rows). An explicit device uses FP32 native search (512 by 16384).
    step_context(i) wraps native search and voting once per zero-based query
    block. Legacy neighbor ties follow torch.topk.

    deterministic=True uses native FP32 search (CPU if device is omitted)
    with ties broken by ascending original bank row. Different computed
    cosines can still change ranks. For a separate untimed deterministic
    pass, diagnostics receives CPU "ids" (long) and "scores" (float32) in
    prediction order. Columns are the 3 HR or 20 ADE voters in rank order,
    plus the next eligible neighbor when available. HR excludes self. ADE
    IDs index the original flattened training bank including gaps for voids.
    """
    if per_image is not None and not isinstance(per_image, dict):
        raise TypeError("per_image must be a dict or None")
    if predictions is not None and not isinstance(predictions, dict):
        raise TypeError("predictions must be a dict or None")
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a bool")
    if diagnostics is not None and not isinstance(diagnostics, dict):
        raise TypeError("diagnostics must be a dict or None")
    if diagnostics is not None and not deterministic:
        raise ValueError("diagnostics requires deterministic=True")
    if step_context is not None and not callable(step_context):
        raise TypeError("step_context must be callable or None")
    chunks = {}
    for key, size in (("query_chunk_size", query_chunk_size), ("bank_chunk_size", bank_chunk_size)):
        if size is not None:
            if type(size) is not int or size < 1:
                raise ValueError(f"{key} must be a positive integer")
            chunks[key] = size
    if task not in ("hr", "ade"):
        raise ValueError("task must be 'hr' or 'ade'")
    if features.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("score_transfer expects CPU features and labels")
    if not features.is_floating_point() or features.ndim == 0 or not features.size(-1):
        raise ValueError("features must be floating point with a nonempty feature dimension")
    if not isinstance(train_count, int) or isinstance(train_count, bool):
        raise ValueError("train_count must be an integer image count")
    if task == "hr":
        _check_hr(features, labels, train_count)
        queries = bank = features
        bank_labels = labels
    else:
        queries, bank, bank_labels, valid, targets, keys = _prepare_ade(features, labels, train_count)

    if deterministic and device is None:
        device = "cpu"
    if device is not None:
        predicted = native_predictions(queries, bank, bank_labels, device=device,
                                       step_context=step_context, deterministic=deterministic,
                                       diagnostics=diagnostics, **chunks)
    elif task == "hr":
        predicted = _hr_reference(features, labels, **chunks)
    else:
        # Keep the original bank order. Compacting void keys would duplicate
        # up to ~600 MiB of CPU float32 features and could change tie order.
        predicted = weighted_knn(queries, bank, bank_labels, k=20, temperature=None,
                                 num_classes=150, ignore_index=-1, **chunks)
    if predictions is not None:
        predictions["labels"] = predicted
    if task == "hr":
        correct = labels.gather(1, predicted[:, None]).squeeze(1).long()
        return _accuracy(correct, torch.ones_like(correct), per_image=per_image)
    counts = confusion_matrix(predicted, targets, num_classes=150)
    hits = torch.zeros_like(valid)
    hits[valid] = predicted == targets
    result = _accuracy(hits.sum(1), valid.sum(1), per_image=per_image)
    result.update(sample_miou_pct=100.0 * mean_iou(counts).item(), keys=keys)
    return result
