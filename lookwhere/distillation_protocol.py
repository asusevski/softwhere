"""Frozen transfer groups and independent loss settings registered for PR #31."""

from math import isfinite

_ARMS = {
    "c01": (0.1, 0.0),
    "c05": (0.5, 0.0),
    "c10": (1.0, 0.0),
    "c20": (2.0, 0.0),
    "p01": (0.0, 0.1),
    "p05": (0.0, 0.5),
    "p10": (0.0, 1.0),
}
SEEDS = (42, 43)


def roles(seed: int) -> tuple[str, ...]:
    """A fresh control, the seven interventions, then an independent repeat."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Distillation requires training seed 42 or 43")
    order = _ARMS if seed == 42 else reversed(_ARMS)
    return tuple(f"{arm}{seed}" for arm in ("f", *order, "r"))


GROUPS = tuple(roles(s) for s in SEEDS)
TRAIN_ROLES = tuple(label for group in GROUPS for label in group)
TRANSFER_ROLES = tuple(f"{task}{s}" for s in SEEDS for task in ("hr", "ade"))


def weights(role: str) -> tuple[float, float]:
    if role not in TRAIN_ROLES:
        raise ValueError(f"Unknown feature-distillation role {role}")
    return _ARMS.get(role[:-2], (0.0, 0.0))


def feature_weights(config):
    """Legacy controls omit both keys. Reject partial or ambiguous provenance."""
    keys = ("lambda_cls", "lambda_pat")
    if not any(k in config for k in keys):
        return 0.0, 0.0
    cls, pat = (config.get(k) for k in keys)
    if (any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in (cls, pat))
            or (cls > 0) == (pat > 0)):
        raise ValueError("Expected exactly one positive feature loss and one zero weight")
    return cls, pat


def validate_distillation_sources(sources):
    """The sampling seed is always 42, independently of the training seed."""
    if tuple(sources) not in GROUPS:
        raise ValueError("Expected the ordered nine same-seed distillation sources")
    for name, info in sources.items():
        if (info["arm"] != "fixed" or info["seed"] != int(name[-2:])
                or info["foveas"] != 4 or info["nms_distance"] != 2 or info["map_weight"] != 1
                or info.get("transport") != "fp32" or feature_weights(info) != weights(name)
                or {"coverage_weight", "coverage_assignment", "coverage_temperature",
                    "stop_task_gradient"}.intersection(info)):
            raise ValueError(f"Unexpected feature-distillation provenance for {name}")
