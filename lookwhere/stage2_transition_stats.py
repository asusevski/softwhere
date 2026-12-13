"""Paired 37 minus 18 validation contrasts for one frozen epoch-two checkpoint."""

import torch

if __package__:
    from . import ablation_stats
else:
    import ablation_stats


_SITES = 37**2
_CROWDED = 6
_TAIL = 0.05 / (2 * 2)  # Two-sided Bonferroni intervals within this checkpoint.
_IMAGENETTE = ("right18", "right37", "kl18", "kl37", "overlap")
_ADE = ("totals", "hits18", "hits37", "nms_hits", "gained", "lost", "overlap")


def _validate_columns(data, fields, k):
    if not isinstance(data, dict) or any(not isinstance(data.get(f), list) for f in fields):
        raise ValueError(f"expected lists for {', '.join(fields)}")
    n = len(data["overlap"])
    if not n or any(len(data[f]) != n for f in fields):
        raise ValueError("all columns must have the same nonzero image count")
    for field in fields:
        if field in ("kl18", "kl37"):
            limit = torch.finfo(torch.float32).max
            if any(type(v) not in (int, float) or not 0 <= v <= limit for v in data[field]):
                raise ValueError(f"{field} must contain finite nonnegative FP32 values")
        elif any(type(v) is not int for v in data[field]):
            raise ValueError(f"{field} must contain integers")
    if any(not max(0, 2 * k - _SITES) <= n_shared <= k for n_shared in data["overlap"]):
        raise ValueError("invalid patch overlap for this budget")


def _validate_components(ade, k):
    for total, h18, h37, nms, gained, lost, overlap in zip(*(ade[f] for f in _ADE), strict=True):
        if not 0 <= total <= _SITES or any(not 0 <= h <= min(k, total) for h in (h18, h37, nms)):
            raise ValueError("invalid ADE component or hit count")
        # Regions are disjoint. Each exclusive hit needs an unshared patch.
        if not (0 <= gained <= k - overlap and 0 <= lost <= k - overlap):
            raise ValueError("gained or lost count incompatible with patch overlap")
        if h18 - lost != h37 - gained or h18 < lost or h18 + gained > total:
            raise ValueError("inconsistent counts for shared and exclusive hits")
    if not any(ade["totals"]):
        raise ValueError("need at least one eligible ADE component")


def _contrast(at18, at37, denominators, seed, scale):
    # The helper batches whole-image multiplicities and redraws only all-empty
    # samples. Pair before summing to preserve small changes in spatial KL.
    rows = torch.tensor([denominators, at18, at37], device="cpu", dtype=torch.float64)
    paired = torch.stack((rows[0], rows[2] - rows[1]), dim=1)
    total, change = ablation_stats._pooled_counts(paired, seed).unbind(1)
    delta = scale * change / total
    low, high = torch.quantile(delta[1:], delta.new_tensor([_TAIL, 1 - _TAIL])).tolist()
    return dict(at18=float(scale * rows[1].sum() / total[0]), at37=float(scale * rows[2].sum() / total[0]),
                delta=float(delta[0]), low=low, high=high)


def summarize(imagenette: dict, ade: dict, *, seed: int, k: int) -> dict:
    """Report mean KL (nats/image), pooled ADE recall and top-1 (percent).

    Supply aligned, unpadded image rows within each split. Differences in
    percentages use percentage points. Only KL and recall receive intervals,
    conditional on this checkpoint. Overlap averages the fraction of retained
    patches over all images, including ADE images with no eligible components.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(k) is not int or not 1 <= k <= _SITES:
        raise ValueError("k must be a positive budget within the 37 by 37 grid")
    _validate_columns(imagenette, _IMAGENETTE, k)
    _validate_columns(ade, _ADE, k)
    if any(v not in (0, 1) for f in ("right18", "right37") for v in imagenette[f]):
        raise ValueError("classification hits must be binary")
    _validate_components(ade, k)

    n = len(imagenette["right18"])
    a, b = sum(imagenette["right18"]), sum(imagenette["right37"])
    components = sum(ade["totals"])
    crowded = [i for i, count in enumerate(ade["totals"]) if count >= _CROWDED]
    return {
        "kl": _contrast(imagenette["kl18"], imagenette["kl37"], [1] * n, seed, 1),
        "recall": _contrast(ade["hits18"], ade["hits37"], ade["totals"], seed, 100),
        "top1": dict(at18=100 * a / n, at37=100 * b / n, delta=100 * (b - a) / n),
        "nms_pct": 100 * sum(ade["nms_hits"]) / components,
        "imagenette_overlap_pct": 100 * sum(imagenette["overlap"]) / (k * n),
        "ade_overlap_pct": 100 * sum(ade["overlap"]) / (k * len(ade["overlap"])),
        "gained": sum(ade["gained"]), "lost": sum(ade["lost"]),
        "eligible_images": sum(t > 0 for t in ade["totals"]), "components": components,
        "crowded_min_components": _CROWDED, "crowded_images": len(crowded),
        "crowded_components": sum(ade["totals"][i] for i in crowded),
        "crowded_gained": sum(ade["gained"][i] for i in crowded),
        "crowded_lost": sum(ade["lost"][i] for i in crowded),
        "bootstrap_draws": ablation_stats.BOOTSTRAP_DRAWS, "interval_pct": 100 * (1 - 2 * _TAIL),
    }
