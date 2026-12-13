"""Paired top-1 differences for Stage 2 heads on frozen HR and ADE features.

Each checkpoint has its own family across both tasks. Intervals condition on
the predictions and banks. HR leave-one-out neighbors can be shared. ADE
sampled mIoU is descriptive and cannot be reconstructed from hit counts.
"""

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re

import torch

if __package__:
    from .ablation_stats import BOOTSTRAP_DRAWS, _image_counts, _pooled_counts
    from .transfer_comparison import _PROTOCOL, _TASKS
else:
    from ablation_stats import BOOTSTRAP_DRAWS, _image_counts, _pooled_counts
    from transfer_comparison import _PROTOCOL, _TASKS


_CONTROLS = {1: "lookwhere", 2: "lookwhere_nms", 3: "lookwhere_d3"}
_COMMON = {k: v for k, v in _PROTOCOL.items() if k not in ("budgets", "foveas", "nms_distance")}


def _sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate_config(c, task):
    if not isinstance(c, dict):
        raise ValueError(f"{task}: missing config")
    full = c.get("distances") == [1, 2, 3]
    expected = dict(_COMMON, task=task, **_TASKS[task], selector_dtype="float32",
                    extractor="shared frozen LookWhere", distances=[1, 2, 3] if full else [2],
                    budgets=[16, 72, 128] if full else [72])
    for key, value in expected.items():
        # JSON distinguishes true from 1 even inside nested lists.
        if key not in c or json.dumps(c[key]) != json.dumps(value):
            raise ValueError(f"{task}: expected {key}={value!r}")
    sources = c.get("stage2")
    if not isinstance(sources, dict) or not sources or (full and set(sources) != {"f42", "f43"}):
        raise ValueError(f"{task}: unexpected Stage 2 sources")
    if not _sha256(c.get("checkpoint_sha256")):
        raise ValueError(f"{task}: invalid checkpoint_sha256")
    seen = {c["checkpoint_sha256"]}
    for label, info in sources.items():
        if not re.fullmatch("[a-z][a-z0-9]*", label) or label == "lookwhere" or not isinstance(info, dict):
            raise ValueError(f"{task}: invalid Stage 2 label or source")
        digest, weight = info.get("weights_sha256"), info.get("map_weight")
        if not _sha256(digest) or digest in seen:
            raise ValueError(f"{task}/{label}: invalid or duplicate weights_sha256")
        seen.add(digest)
        if (info.get("arm") not in ("fixed", "progressive")
                or type(info.get("seed")) is not int or not 0 <= info["seed"] < 2**32
                or type(info.get("foveas")) is not int or info["foveas"] not in (2, 4, 8)
                or type(info.get("nms_distance")) is not int or info["nms_distance"] not in _CONTROLS
                or type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0):
            raise ValueError(f"{task}/{label}: invalid training provenance")
        if full and (info["arm"], info["seed"], info["foveas"], info["nms_distance"], weight) != (
            "fixed", int(label[1:]), 4, 2, 1,
        ):
            raise ValueError(f"{task}/{label}: expected the matching final fixed checkpoint")
    # JSON object order is not a record of extraction order. The methods
    # array preserves that order and must agree between HR and ADE.
    expected_methods = {"lookwhere", "lookwhere_nms", "grid"}
    expected_methods.update(_CONTROLS[d] for d in c["distances"])
    expected_methods.update(f"{label}_d{d}" for label, d in product(sources, c["distances"]))
    methods = c.get("methods")
    if (not isinstance(methods, list) or len(methods) != len(expected_methods)
            or not all(isinstance(x, str) for x in methods) or set(methods) != expected_methods):
        raise ValueError(f"{task}: methods disagree with sources or distances")


def _matches(value, expected):
    return type(value) in (float, int) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-10)


def _pairs(c):
    for label, d, k in product(c["stage2"], c["distances"], c["budgets"]):
        candidate = f"{label}_d{d}_k{k}"
        yield candidate, f"{_CONTROLS[d]}_k{k}", "vs_nms_gain_pp"
        yield candidate, f"grid_k{k}", "vs_grid_gain_pp"


def _read(path, task):
    report = json.loads((path / "metrics.json").read_bytes())
    raw = (path / "per_image.json").read_bytes()
    if not isinstance(report, dict) or report.get("per_image_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError(f"{task}: per_image_sha256 does not match per_image.json")
    c = report.get("config")
    _validate_config(c, task)
    keys = [f"{name}_k{k}" for k in c["budgets"] for name in c["methods"]]
    results = report.get("results")
    if not isinstance(results, dict) or set(results) != set(keys):
        raise ValueError(f"{task}: expected results for every method and budget")
    images = _image_counts(json.loads(raw), arms=keys)
    if len(images) != c["images"] - c["train_count"]:
        raise ValueError(f"{task}: wrong number of query images")
    valid = images[:, 0]
    if (task == "hr" and (valid != 1).any()) or (task == "ade" and (valid > 10).any()):
        raise ValueError(f"{task}: invalid per-image query count")
    queries, *hits = images.sum(0).tolist()
    bank = None
    for key, correct in zip(keys, hits, strict=True):
        row = results[key]
        if not isinstance(row, dict) or any(
            type(row.get(field)) is not int or row[field] != total
            for field, total in (("correct", correct), ("queries", queries))
        ):
            raise ValueError(f"{task}/{key}: metrics counts disagree with per_image.json")
        if not _matches(row.get("top1_pct"), 100 * correct / queries):
            raise ValueError(f"{task}/{key}: inconsistent top1_pct")
        if task == "ade":
            miou, size = row.get("sample_miou_pct"), row.get("keys")
            if type(miou) not in (int, float) or not 0 <= miou <= 100:
                raise ValueError(f"ade/{key}: invalid sample_miou_pct")
            if (type(size) is not int or not c["neighbors"] <= size <= 10 * c["train_count"]
                    or bank is not None and bank != size):
                raise ValueError(f"ade/{key}: invalid or inconsistent training keys")
            bank = size
    for candidate, ref, field in _pairs(c):
        row = results[candidate]
        gain = 100 * (row["correct"] - results[ref]["correct"]) / queries
        if field in row and not _matches(row[field], gain):
            raise ValueError(f"{task}/{candidate}: inconsistent {field}")
    return report, keys, images


def compare(root: Path) -> dict:
    """Resample each task once for all methods, budgets and training seeds."""
    runs = {task: _read(root / task, task) for task in _TASKS}
    c = runs["hr"][0]["config"]
    ade = runs["ade"][0]
    for key in ("checkpoint_sha256", "stage2", "distances", "budgets", "methods"):
        if c[key] != ade["config"][key]:
            raise ValueError(f"HR and ADE differ in {key}")

    family = 2 * len(runs) * len(c["distances"]) * len(c["budgets"])
    tail = 0.025 / family
    top1, queries, contrasts = {}, {}, {}
    for task, (_, keys, images) in runs.items():
        # The first row is observed. All methods share each subsequent draw,
        # including the multiplicities of all-void query images.
        totals = _pooled_counts(images, c["seed"])
        hits = dict(zip(keys, totals[:, 1:].unbind(1), strict=True))
        queries[task] = int(totals[0, 0])
        top1[task] = {key: 100 * float(v[0]) / queries[task] for key, v in hits.items()}
        levels = totals.new_tensor([tail, 1 - tail])
        for candidate, ref, _ in _pairs(c):
            gains = 100 * (hits[candidate] - hits[ref]) / totals[:, 0]
            low, high = torch.quantile(gains[1:], levels).tolist()
            contrasts[f"{task}/{candidate}-{ref}"] = dict(gain_pp=float(gains[0]), low_pp=low, high_pp=high)

    return {
        "seed": c["seed"], "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_unit": "image",
        "family_size": family, "family_confidence_pct": 95, "interval_pct": 100 * (1 - 2 * tail),
        "adjustment": "Bonferroni per checkpoint", "checkpoint_sha256": c["checkpoint_sha256"],
        "stage2": c["stage2"], "distances": c["distances"], "budgets": c["budgets"], "methods": c["methods"],
        "per_image_sha256": {task: run[0]["per_image_sha256"] for task, run in runs.items()},
        "queries": queries, "ade_keys": next(iter(ade["results"].values()))["keys"],
        "top1_pct": top1, "contrasts": contrasts,
        "sample_miou_pct": {"ade": {k: row["sample_miou_pct"] for k, row in ade["results"].items()}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of the full hr/ and ade/ evaluations")
    args = parser.parse_args()
    try:
        result = compare(args.root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
