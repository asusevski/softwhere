"""Paired image bootstrap for the eight prespecified selector ablations."""

import torch


SEEDS = (11, 23, 47)
ARMS = ("L1", "L2", "A1", "A2", "F1", "F2") + tuple(
    f"U{distance}_{seed}" for seed in SEEDS for distance in (1, 2)
)
BOOTSTRAP_DRAWS = 20_000
MARGIN_PP = 0.5
_MAX_INDICES = 262_144  # Bound each batch of draws to ~2 MiB of indices or one large draw.


def _image_counts(counts: dict, arms=ARMS) -> torch.Tensor:
    """One row per image, with its common query count followed by all arm hits."""
    if not isinstance(counts, dict) or set(counts) != set(arms):
        raise ValueError(f"expected exactly these arms: {', '.join(arms)}")
    queries = None
    hits = []
    for arm in arms:
        row = counts[arm]
        if not isinstance(row, dict):
            raise ValueError(f"{arm} must supply correct and queries lists")
        correct, valid = row.get("correct"), row.get("queries")
        for key, values in (("correct", correct), ("queries", valid)):
            if not isinstance(values, list) or any(type(x) is not int for x in values):
                raise ValueError(f"{arm}.{key} must be a list of integers")
        if len(correct) != len(valid):
            raise ValueError(f"{arm} correct and queries must have equal length")
        if any(not 0 <= c <= q for c, q in zip(correct, valid)):
            raise ValueError(f"{arm} requires 0 <= correct <= queries on every image")
        if queries is None:
            queries = valid
        elif valid != queries:
            raise ValueError(f"{arm} queries must match the same images in the same order")
        hits.append(correct)
    if not any(queries):
        raise ValueError("at least one valid query is required")
    return torch.tensor([queries, *hits], device="cpu", dtype=torch.float64).T.contiguous()


def _pooled_counts(images: torch.Tensor, seed: int) -> torch.Tensor:
    """First row is the full sample. Subsequent rows are paired bootstrap totals."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n, columns = images.shape
    chunk = max(1, _MAX_INDICES // n)
    totals = images.new_empty((1 + BOOTSTRAP_DRAWS, columns))
    totals[0] = images.sum(dim=0)
    filled = 1
    while filled < len(totals):
        size = min(chunk, len(totals) - filled)
        ids = torch.randint(n, (size, n), generator=rng, device="cpu")
        # Count image multiplicities once per draw instead of gathering a
        # [draws, images, arms] tensor. All arms receive the same weights.
        weights = images.new_zeros(ids.shape)
        weights.scatter_add_(1, ids, images.new_ones(()).expand_as(ids))
        batch = weights @ images
        batch = batch[batch[:, 0] > 0]  # Redraw samples containing only void images.
        totals[filled:filled + len(batch)] = batch
        filled += len(batch)
    return totals


def _decision(low: float, high: float) -> str:
    if low > MARGIN_PP:
        return "gain"
    if high < -MARGIN_PP:
        return "loss"
    if low > -MARGIN_PP and high < MARGIN_PP:
        return "equivalent"
    return "inconclusive"


def analyze(counts: dict, *, seed: int = 42) -> dict:
    """Report pooled accuracy (%) and paired differences (percentage points).

    Pass aligned per-image integer lists under 'correct' and 'queries' for
    every raw arm. The caller is responsible for matching image identities.
    Intervals condition on the banks and three fixed untrained heads. The
    Bonferroni family covers the eight contrasts in this call only.
    """
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer supported by torch.Generator")
    totals = _pooled_counts(_image_counts(counts), seed)
    queries = totals[:, 0]
    hits = dict(zip(ARMS, totals[:, 1:].unbind(dim=1), strict=True))
    accuracy = {name: (100 * v[0] / queries[0]).item() for name, v in hits.items()}
    # All seeds share a denominator on each draw. Pooling their numerators
    # before dividing also preserves exact half-point decision boundaries.
    untrained = {arm: sum(hits[f"{arm}_{s}"] for s in SEEDS) for arm in ("U1", "U2")}
    for arm, values in untrained.items():
        accuracy[arm] = (100 * values[0] / (len(SEEDS) * queries[0])).item()

    spaced = hits["F2"] - hits["L2"]
    unspaced = hits["F1"] - hits["L1"]
    gains = {
        "F2-L1": 100 * (hits["F2"] - hits["L1"]) / queries,
        "L2-L1": 100 * (hits["L2"] - hits["L1"]) / queries,
        "F2-L2": 100 * spaced / queries,
        "F2-U2": 100 * (len(SEEDS) * hits["F2"] - untrained["U2"]) / (len(SEEDS) * queries),
        "A2-L2": 100 * (hits["A2"] - hits["L2"]) / queries,
        "F2-A2": 100 * (hits["F2"] - hits["A2"]) / queries,
        "F1-L1": 100 * unspaced / queries,
        "interaction": 100 * (spaced - unspaced) / queries,
    }
    tail = 0.05 / (2 * len(gains))  # 99.375% two-sided percentile intervals.
    levels = totals.new_tensor([tail, 1 - tail])
    contrasts = {}
    for name, values in gains.items():
        low, high = torch.quantile(values[1:], levels).tolist()
        contrasts[name] = dict(gain_pp=values[0].item(), low_pp=low, high_pp=high,
                               decision=_decision(low, high))
    return {"accuracy_pct": accuracy, "contrasts": contrasts}
