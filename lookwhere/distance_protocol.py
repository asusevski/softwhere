"""Preregistered Stage 2 training and inference distances for PR #32."""

SEEDS = (42, 43)
DISTANCES = (1, 2, 3)


def roles(seed: int) -> tuple[str, ...]:
    """Always score the heads in ascending training distance."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Distance study requires training seed 42 or 43")
    return tuple(f"t{d}{seed}" for d in DISTANCES)


# Reverse only the training order, never the assignment of policies to ranks.
GROUPS = (roles(42), roles(43)[::-1])
TRAIN_ROLES = tuple(role for group in GROUPS for role in group)
TRANSFER_ROLES = tuple(f"{task}{s}" for s in SEEDS for task in ("hr", "ade"))
SOURCE_GROUPS = tuple(roles(s) for s in SEEDS)


def distance(role: str) -> int:
    if role not in TRAIN_ROLES:
        raise ValueError(f"Unknown training distance role {role}")
    return int(role[1])


def validate_distance_sources(sources):
    """Check the actual training provenance independently of the caller's labels."""
    if tuple(sources) not in SOURCE_GROUPS:
        raise ValueError("Expected T1, T2 and T3 from a single seed in that order")
    for label, info in sources.items():
        if (info.get("arm") != "fixed" or info.get("seed") != int(label[-2:])
                or info.get("foveas") != 4 or info.get("map_weight") != 1
                or type(info.get("nms_distance")) is not int or info["nms_distance"] != distance(label)
                or info.get("transport") != "fp32"
                or {"coverage_weight", "coverage_temperature", "coverage_assignment",
                    "lambda_cls", "lambda_pat", "stop_task_gradient"}.intersection(info)):
            raise ValueError(f"Unexpected training distance provenance for {label}")
