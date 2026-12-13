"""PR32 training-distance sweep, using the PR31 single-host queue and receipts."""

import math
from pathlib import Path
import re
import sys

# The launcher uses isolated Python. Only the two checked-out module trees are needed.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distillation_study import Study, main, require
import distance_protocol as protocol


# The original LookWhere and warm mini-E2E files from PR31 inputs.sha256.
INPUT_HASHES = (
    "14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1",
    "ab23ec74a78c66f747f8ba2a23c1e31b290a633832d25a0068026f328bed7898",
)
# Seed-42 label fingerprints shared with PR29 and the PR31 results.
LABELS = {
    "hr": "67d84b2be5f10b0de2ff904ca57a45945ba75d0f6e4059456b2e3db0c6349b92",
    "ade": "500cf95ccda0d7ccdf61878c106656205d4d0a2ce5f758b0969ba20aeabfcf4b",
}
# One padded ADE transfer at a time, ten FP32 768-vectors per policy per
# image across all four ranks, plus transfer_eval's 2 GiB reserve.
PADDED_ADE = math.ceil(22_210 / (4 * 16)) * 4 * 16
SCRATCH_KIB = PADDED_ADE * 13 * 10 * 768 * 4 // 1024 + 2 * 1024**2


def fit_options(name):
    return {"nms_distance": protocol.distance(name)}


def check_fit(name, report, fits):
    cfg = report["config"]
    require(all(report["checkpoint_sha256"] != other["checkpoint_sha256"] for other in fits.values()),
            f"Duplicate trained checkpoint at {name}")
    require(cfg["train_sha256"] == "7c590d1ed384ddb6c7a76c46513bc4e44fa32964db70d46076966f01edeadf98"
            and cfg["val_sha256"] == "1b9c227052e0ef4811e2361d47cfb4d26b920b2cd03adf28788747ebfb5b405f"
            and len(report["val_hits"]) == 3925, f"Wrong Imagenette split for {name}")
    # The trained distance changes the student, never the D2 teacher.
    ade = report["ade"]
    reference = fits.get(protocol.TRAIN_ROLES[0], report)["ade"]
    require(ade["sha256"] == "84f597dd7a395059428dc65fe0a5f89cef1858b26f7d71118aa8ba9743a1630b"
            and len(ade["totals"]) == len(ade["hits"]) == len(ade["nms_hits"]) == 2000
            and sum(ade["totals"]) == 11227 and ade["totals"] == reference["totals"]
            and ade["nms_hits"] == reference["nms_hits"], f"Changed ADE split or teacher for {name}")


def check_transfer(name, report, counts):
    cfg = report["config"]
    protocol.validate_distance_sources(cfg["stage2"])
    require(cfg["spacing_control"] is True and cfg["resolution"] == 518
            and cfg["architecture"] == "DINOv2 ViT-B/14" and cfg["neighbor_ties"] == "lowest global bank ID"
            and cfg["map_resize_dtype"] == "float32" and cfg["spatial_tie_break"] == "lowest flat patch ID"
            and cfg["bootstrap_unit"] == "image" and cfg["vote"] == "uniform cosine, lowest class on ties",
            f"Unexpected frozen evaluation settings for {name}")
    for key, row in counts.items():
        require(row["labels_sha256"] == LABELS[cfg["task"]] and re.fullmatch("[0-9a-f]{64}", row["bank_sha256"]),
                f"Wrong labels or invalid bank digest for {name}/{key}")
    if cfg["task"] == "hr":
        require(cfg["dataset_revision"] == "43eb61e9e5a0433c3d0661171ebe95adccbf0dc5",
                f"Unexpected ImageNet-HR revision for {name}")
        return
    for key, row in counts.items():
        # D3 can exhaust unsuppressed sites. Keep its measured fallback counts.
        violations = row["spatial_spacing_violations"]
        pct = report["results"][key]["spatial_spacing_violation_pct"]
        require(len(violations) == 2000 and all(type(n) is int and 0 <= n <= 72 for n in violations)
                and math.isclose(pct, 100 * sum(violations) / (72 * 2000)),
                f"Inconsistent ADE spacing evidence for {name}/{key}")
        if key.endswith(("_d1_k72", "_d2_k72")) or key == "lookwhere_nms_k72":
            require(not any(violations), f"Unexpected spacing violation for {name}/{key}")


if __name__ == "__main__":
    plan = Study("distance", protocol, protocol.DISTANCES, fit_options, input_hashes=INPUT_HASHES,
                 scratch_kib=SCRATCH_KIB, check_fit=check_fit, check_transfer=check_transfer)
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4] == "1", plan)
