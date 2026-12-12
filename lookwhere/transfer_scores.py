"""CPU scoring of extracted transfer features, with image-level train/val splits."""

import torch
from torch import Tensor

if __package__:
    from .knn import confusion_matrix, cosine_knn, mean_iou, weighted_knn
else:  # Scripts run directly from lookwhere/.
    from knn import confusion_matrix, cosine_knn, mean_iou, weighted_knn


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


def _hr(
    features: Tensor, labels: Tensor, train_count: int, *, per_image: dict[str, Tensor] | None = None,
) -> dict[str, float | int]:
    if train_count != 0:
        raise ValueError("hr requires train_count=0")
    if features.ndim != 2 or labels.shape != (len(features), 1000) or labels.dtype != torch.bool:
        raise ValueError("hr requires [N,D] features and boolean [N,1000] labels")
    if len(features) < 4:
        raise ValueError("hr requires at least 4 images")
    _check_finite(features)
    _, candidates = cosine_knn(features, features, k=4)
    # Skip self wherever it occurs, preserving rank. When tied embeddings
    # push self out of the top four, take the first three unchanged.
    is_self = candidates[:, :3] == torch.arange(len(features))[:, None]
    ranks = torch.arange(3) + is_self.cumsum(dim=1)
    neighbors = candidates.gather(1, ranks)
    correct = labels.new_empty(len(labels), dtype=torch.long)
    for start in range(0, len(labels), 1024):
        block = slice(start, start + 1024)
        votes = labels[neighbors[block]].sum(dim=1, dtype=torch.int32)
        predicted = votes.argmax(dim=1, keepdim=True)
        correct[block] = labels[block].gather(1, predicted).squeeze(1)
    return _accuracy(correct, torch.ones_like(correct), per_image=per_image)


def _ade(
    features: Tensor, labels: Tensor, train_count: int, *, per_image: dict[str, Tensor] | None = None,
) -> dict[str, float | int]:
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

    # Ignore void keys before top-k inside each bank chunk. Compacting the
    # full bank would duplicate up to ~600 MiB of CPU float32 features.
    predicted = weighted_knn(queries, bank, bank_labels, k=20, temperature=None,
                             num_classes=150, ignore_index=-1)
    counts = confusion_matrix(predicted, targets, num_classes=150)
    hits = torch.zeros_like(valid)
    hits[valid] = predicted == targets
    result = _accuracy(hits.sum(1), valid.sum(1), per_image=per_image)
    result.update(sample_miou_pct=100.0 * mean_iou(counts).item(), keys=keys)
    return result


@torch.no_grad()
def score_transfer(
    task: str, features: Tensor, labels: Tensor, train_count: int, *,
    per_image: dict[str, Tensor] | None = None,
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
    """
    if per_image is not None and not isinstance(per_image, dict):
        raise TypeError("per_image must be a dict or None")
    if task not in ("hr", "ade"):
        raise ValueError("task must be 'hr' or 'ade'")
    if features.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("score_transfer expects CPU features and labels")
    if not features.is_floating_point() or features.ndim == 0 or not features.size(-1):
        raise ValueError("features must be floating point with a nonempty feature dimension")
    if not isinstance(train_count, int) or isinstance(train_count, bool):
        raise ValueError("train_count must be an integer image count")
    if task == "hr":
        return _hr(features, labels, train_count, per_image=per_image)
    return _ade(features, labels, train_count, per_image=per_image)
