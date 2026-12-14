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
    reference: dict[str, Tensor], candidate: dict[str, Tensor], seed: int = 42,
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
    draws = torch.empty(BOOTSTRAP_DRAWS, dtype=torch.float64, device="cpu")
    n = len(queries)
    chunk = max(1, _INDEX_BUDGET // n)
    filled = 0
    while filled < BOOTSTRAP_DRAWS:
        size = min(chunk, BOOTSTRAP_DRAWS - filled)
        indices = torch.randint(n, (size, n), generator=rng, device="cpu")
        denominator = weights[indices].sum(dim=1)
        numerator = delta[indices].sum(dim=1)
        valid = denominator > 0
        gains = 100.0 * numerator[valid] / denominator[valid]
        draws[filled:filled + len(gains)] = gains
        filled += len(gains)

    low, high = draws.quantile(draws.new_tensor([0.025, 0.975])).tolist()
    return {"gain_pp": gain.item(), "ci_low_pp": low, "ci_high_pp": high}
