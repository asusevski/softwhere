"""Image-cluster bootstrap for paired frozen-feature transfer scores."""

import torch
from torch import Tensor


BOOTSTRAP_DRAWS = 2_000
_INDEX_BUDGET = 262_144  # 2 MiB of int64 indices per chunk, or one large image draw.


def _counts(scores: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    correct, queries = scores["correct"], scores["queries"]
    for vector in (correct, queries):
        if (not isinstance(vector, Tensor) or vector.device.type != "cpu"
                or vector.dtype != torch.long or vector.ndim != 1):
            raise ValueError("correct and queries must be 1D torch.long CPU tensors")
    if correct.shape != queries.shape:
        raise ValueError("correct and queries must have the same length")
    if ((correct < 0) | (correct > queries)).any():
        raise ValueError("expected 0 <= correct <= queries for each image")
    return correct, queries


def paired_gain(
    reference: dict[str, Tensor], candidate: dict[str, Tensor], seed: int = 42, *, draws: int | None = None,
) -> dict[str, float]:
    """Estimate candidate minus reference accuracy in percentage points.

    Supply counts in identical image order for the same queries. Each bootstrap
    draw resamples whole images, retaining zero-query images and redrawing any
    all-empty sample. Accuracies pool counts over the sampled queries.

    The 95% percentile interval conditions on the fixed feature bank and
    predictions. Leave-one-out images can share neighbors and serve as one
    another's keys, so the independent-image approximation may miss dependence.
    """
    ref, queries = _counts(reference)
    cand, other_queries = _counts(candidate)
    if not torch.equal(queries, other_queries):
        raise ValueError("paired images must have identical per-image query counts")
    if not queries.any():
        raise ValueError("at least one valid query is required")

    # The denominator is shared, so one per-image difference preserves pairing.
    delta = (cand - ref).double()
    weights = queries.double()
    gain = 100.0 * delta.sum() / weights.sum()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    samples = BOOTSTRAP_DRAWS if draws is None else draws
    if type(samples) is not int or samples < 1:
        raise ValueError("draws must be a positive integer")
    draws = torch.empty(samples, dtype=torch.float64, device="cpu")
    n = len(queries)
    chunk = max(1, _INDEX_BUDGET // n)
    filled = 0
    while filled < samples:
        size = min(chunk, samples - filled)
        indices = torch.randint(n, (size, n), generator=rng, device="cpu")
        denominator = weights[indices].sum(dim=1)
        numerator = delta[indices].sum(dim=1)
        valid = denominator > 0
        gains = 100.0 * numerator[valid] / denominator[valid]
        draws[filled:filled + len(gains)] = gains
        filled += len(gains)

    low, high = draws.quantile(draws.new_tensor([0.025, 0.975])).tolist()
    return {"gain_pp": gain.item(), "ci_low_pp": low, "ci_high_pp": high}


def paired_miou(reference: Tensor, candidate: Tensor, targets: Tensor, *, seed=42, draws=20_000):
    """Resample images, then compute pooled mIoU with each draw's nonempty unions.

    Targets retain the image and patch axes and use -1 for void. Predictions
    are flat, in valid query order. Only intersections and unions are needed,
    so memory scales with images times classes, not classes squared.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")
    if any(x.device.type != "cpu" or x.dtype != torch.long for x in (reference, candidate, targets)):
        raise ValueError("Expected CPU long labels")
    valid = targets != -1
    if targets.ndim != 2 or not valid.any() or targets.min() < -1 or targets.max() >= 150:
        raise ValueError("Expected sampled ADE labels with valid queries")
    truth = targets[valid]
    n = len(targets)
    offsets = torch.where(valid)[0] * 150

    def counts(labels):
        return torch.bincount(offsets + labels, minlength=n * 150).view(n, 150)

    target_counts = counts(truth)
    def components(prediction):
        if (prediction.shape != truth.shape or prediction.min() < 0 or prediction.max() >= 150):
            raise ValueError("Expected one class in 0..149 per valid query")
        correct = prediction == truth
        overlap = torch.bincount((offsets + truth)[correct], minlength=n * 150).view(n, 150)
        return overlap, target_counts + counts(prediction) - overlap

    table = torch.cat((*components(reference), *components(candidate)), dim=1).double()

    def difference(totals):
        a, b, c, d = totals.chunk(4, dim=1)
        def score(intersection, union):
            return (intersection / union.clamp_min(1)).sum(1) / (union > 0).sum(1)
        return 100 * (score(c, d) - score(a, b))

    point = difference(table.sum(0, keepdim=True)).item()
    if torch.equal(reference, candidate):
        return dict(gain_pp=point, ci_low_pp=0., ci_high_pp=0.)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    samples = torch.empty(draws, dtype=torch.float64)
    filled = 0
    while filled < draws:
        size = min(max(1, _INDEX_BUDGET // n), draws - filled)
        indices = torch.randint(n, (size, n), generator=rng)
        weights = table.new_zeros(size, n)
        weights.scatter_add_(1, indices, torch.ones_like(weights))
        delta = difference(weights @ table)
        # A draw containing only all-void images has no defined pooled IoU.
        values = delta[torch.isfinite(delta)]
        samples[filled:filled + len(values)] = values
        filled += len(values)
    low, high = samples.quantile(samples.new_tensor([.025, .975])).tolist()
    return dict(gain_pp=point, ci_low_pp=low, ci_high_pp=high)
