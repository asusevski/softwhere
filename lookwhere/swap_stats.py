"""Paired bootstrap for reciprocal patch swaps in original query-manifest order."""

import torch

if __package__:
    from . import ablation_stats
else:  # Entry point launched from lookwhere/.
    import ablation_stats


ARMS = ("OO", "OS", "SO", "SS", "GG")
BOOTSTRAP_DRAWS = ablation_stats.BOOTSTRAP_DRAWS
MARGIN_PP = ablation_stats.MARGIN_PP


def _pair_counts(scores: dict) -> torch.Tensor:
    """One row per reciprocal pair with valid counts followed by hits for each arm."""
    images = ablation_stats._image_counts(scores, arms=ARMS)
    if len(images) % 2:
        raise ValueError("reciprocal swaps require an even number of query images")
    # The scorer has undone the extraction interleave. Preserve even void
    # images until after matching i with its partner i + n/2.
    half = len(images) // 2
    return images[:half] + images[half:]


def analyze(scores: dict, *, seed: int = 42) -> dict:
    """Pooled accuracy (%) and paired differences (pp) with 95% percentile intervals.

    Supply aligned per-image lists in original manifest order, bank arm first.
    Draws condition on fixed banks and swap partners. Only OO-SS is primary.
    """
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer supported by torch.Generator")
    totals = ablation_stats._pooled_counts(_pair_counts(scores), seed)
    queries, oo, os, so, ss, gg = totals.unbind(dim=1)
    accuracy = dict(zip(ARMS, (100 * totals[0, 1:] / queries[0]).tolist(), strict=True))
    # Subtract hits before division to preserve exact half-point boundaries.
    differences = {
        "OO-SS": oo - ss,
        "OO-GG": oo - gg,
        "OO-OS": oo - os,
        "OO-SO": oo - so,
        "interaction": oo - os - so + ss,
    }
    levels = totals.new_tensor([0.025, 0.975])
    contrasts = {}
    for name, delta in differences.items():
        gains = 100 * delta / queries
        low, high = torch.quantile(gains[1:], levels).tolist()
        decision = ablation_stats._decision(low, high) if name == "OO-SS" else "descriptive"
        contrasts[name] = dict(gain_pp=gains[0].item(), low_pp=low, high_pp=high, decision=decision)
    return {"accuracy_pct": accuracy, "contrasts": contrasts}
