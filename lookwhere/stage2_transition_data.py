"""Per-image CPU measurements for the paired Stage 2 resolution replay."""

import torch

if __package__:
    from .softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE
else:
    from softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE


_PATCHES = (DEFAULT_HIGH_RES // PATCH_SIZE) ** 2


def _tensor(value, name, dtype, shape):
    if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
            or value.dtype != dtype or value.shape != shape):
        raise ValueError(f"Expected {name} to be a CPU {dtype} tensor of shape {shape}")
    return value


def _selections(batch):
    """Both resolutions select on the same 37x37 lattice, in arbitrary order."""
    first = batch.get("ids18")
    if not isinstance(first, torch.Tensor) or first.ndim != 2:
        raise ValueError("Expected ids18 of shape [B, k]")
    size, k = first.shape
    if not size or not 1 <= k <= _PATCHES:
        raise ValueError("Expected a nonempty batch and valid patch budget")
    for name in ("kl18", "kl37"):
        kl = _tensor(batch.get(name), name, torch.float32, (size,))
        if not torch.isfinite(kl).all():
            raise ValueError(f"Expected finite {name}")

    selections = []
    for name in ("ids18", "ids37", "nms"):
        ids = _tensor(batch.get(name), name, torch.long, (size, k))
        rows = [set(row) for row in ids.tolist()]
        if any(len(row) != k or min(row) < 0 or max(row) >= _PATCHES for row in rows):
            raise ValueError(f"Expected unique in-bounds {name} patch IDs per image")
        selections.append(rows)
    return list(zip(*selections, strict=True))


def classification_rows(batch, labels):
    """Return aligned Imagenette rows. The caller removes distributed padding."""
    rows = _selections(batch)

    def classes(values, name):
        x = _tensor(values, name, torch.long, (len(rows),))
        if ((x < 0) | (x >= 10)).any():
            raise ValueError(f"Expected Imagenette {name} in 0..9")
        return x

    target = classes(labels, "labels")
    return {
        "right18": classes(batch.get("pred18"), "pred18").eq(target).long().tolist(),
        "right37": classes(batch.get("pred37"), "pred37").eq(target).long().tolist(),
        "kl18": batch["kl18"].tolist(),
        "kl37": batch["kl37"].tolist(),
        "overlap": [len(a & b) for a, b, _ in rows],
    }


def component_rows(batch, components):
    """Count each supplied ADE region once, even if several patches hit it.

    _Validation has already filtered regions. Empty lists retain patch overlap
    for ineligible images and padding alike. Only the driver knows padding IDs.
    """
    rows = _selections(batch)
    if len(components) != len(rows):
        raise ValueError("Expected one component list per image")
    result = {key: [] for key in ("totals", "hits18", "hits37", "nms_hits", "gained", "lost", "overlap")}
    for (a, b, nms), regions in zip(rows, components, strict=True):
        seen = set()
        for region in regions:
            if (not isinstance(region, (set, frozenset)) or not region or not seen.isdisjoint(region)
                    or any(type(i) is not int or not 0 <= i < _PATCHES for i in region)):
                raise ValueError("Expected disjoint nonempty components of valid patch IDs")
            seen.update(region)

        def covered(selection):
            return {i for i, region in enumerate(regions) if not region.isdisjoint(selection)}

        at18, at37 = covered(a), covered(b)
        result["totals"].append(len(regions))
        result["hits18"].append(len(at18))
        result["hits37"].append(len(at37))
        result["nms_hits"].append(len(covered(nms)))
        result["gained"].append(len(at37 - at18))
        result["lost"].append(len(at18 - at37))
        result["overlap"].append(len(a & b))
    return result
