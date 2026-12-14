"""Compare the full five-method ImageNet-HR and ADE20K transfer evaluations.

Resample whole query images within each task, conditional on the fitted heads,
banks and predictions. HR leave-one-out predictions can share neighbors. ADE
sampled mIoU is a reported point estimate, not recoverable from hit counts.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import torch

if __package__:
    from .ablation_stats import BOOTSTRAP_DRAWS, _image_counts, _pooled_counts
    from .transfer_data import IMAGENET_REVISION
else:
    from ablation_stats import BOOTSTRAP_DRAWS, _image_counts, _pooled_counts
    from transfer_data import IMAGENET_REVISION


_BUDGETS = (16, 72, 128)
_REFERENCES = ("lookwhere", "lookwhere_nms")
_METHODS = (*_REFERENCES, "softwhere", "baseline", "regularized")
_KEYS = tuple(f"{method}_k{k}" for k in _BUDGETS for method in _METHODS)
_WEIGHTS = ("checkpoint_sha256", "head_sha256", "baseline_sha256", "regularized_sha256")
_TASKS = {
    "hr": dict(images=5000, train_count=0, neighbors=3, dataset_revision=IMAGENET_REVISION),
    "ade": dict(images=22210, train_count=20210, neighbors=20),
}
_PROTOCOL = dict(
    seed=42, limit=None, budgets=list(_BUDGETS), world_size=4, batch_per_chip=16,
    architecture="DINOv2 ViT-B/14", resolution=518, nms_distance=2, spacing_control=True,
    foveas=4, map_resize_dtype="float32", spatial_tie_break="lowest flat patch ID",
    vote="uniform cosine, lowest class on ties", bootstrap_unit="image", bootstrap_draws=2000,
)
_FAMILY_SIZE = len(_TASKS) * len(_BUDGETS) * len(_REFERENCES)
_TAIL = 0.05 / (2 * _FAMILY_SIZE)


def _read(path: Path, task: str) -> tuple[dict, torch.Tensor]:
    report = json.loads((path / "metrics.json").read_text())
    data = (path / "per_image.json").read_bytes()
    if not isinstance(report, dict) or report.get("per_image_sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError(f"{task}: per_image_sha256 does not match per_image.json")
    config = report.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{task}: missing config")
    # The evaluator retains PR6's pointwise intervals. Only the raw counts
    # feed the new family, which has its own draw count and confidence level.
    for key, expected in dict(_PROTOCOL, task=task, **_TASKS[task]).items():
        if key not in config or type(config[key]) is not type(expected) or config[key] != expected:
            raise ValueError(f"{task}: expected {key}={expected!r}")
    for key in _WEIGHTS:
        if not isinstance(config.get(key), str) or not re.fullmatch("[0-9a-f]{64}", config[key]):
            raise ValueError(f"{task}: invalid {key}")
    if len({config[key] for key in _WEIGHTS}) != len(_WEIGHTS):
        raise ValueError(f"{task}: expected distinct checkpoint and head hashes")

    results = report.get("results")
    if not isinstance(results, dict) or set(results) != set(_KEYS):
        raise ValueError(f"{task}: expected five methods at each of {_BUDGETS}")
    images = _image_counts(json.loads(data), arms=_KEYS)
    if len(images) != config["images"] - config["train_count"]:
        raise ValueError(f"{task}: wrong number of query images")
    valid = images[:, 0]
    if (task == "hr" and (valid != 1).any()) or (task == "ade" and (valid > 10).any()):
        raise ValueError(f"{task}: invalid per-image query count")

    queries, *hits = images.sum(0).tolist()
    bank_size = None
    for key, correct in zip(_KEYS, hits, strict=True):
        row = results[key]
        if not isinstance(row, dict) or any(
            type(row.get(field)) is not int or row[field] != total
            for field, total in (("correct", correct), ("queries", queries))
        ):
            raise ValueError(f"{task}/{key}: metrics counts disagree with per_image.json")
        top1 = row.get("top1_pct")
        if type(top1) not in (int, float) or not math.isclose(
            top1, 100 * correct / queries, rel_tol=0, abs_tol=1e-10
        ):
            raise ValueError(f"{task}/{key}: inconsistent top1_pct")
        if task == "ade":
            miou = row.get("sample_miou_pct")
            if type(miou) not in (int, float) or not 0 <= miou <= 100:
                raise ValueError(f"ade/{key}: invalid sample_miou_pct")
            size = row.get("keys")
            if (type(size) is not int or not 20 <= size <= 10 * config["train_count"]
                    or bank_size is not None and size != bank_size):
                raise ValueError(f"ade/{key}: invalid or inconsistent non-void training keys")
            bank_size = size
    return report, images


def compare(root: Path) -> dict:
    """Read ROOT/{hr,ade}/{metrics,per_image}.json and form one top-1 family."""
    runs = {task: _read(root / task, task) for task in _TASKS}
    hr, ade = runs["hr"][0], runs["ade"][0]
    for key in _WEIGHTS:
        if hr["config"][key] != ade["config"][key]:
            raise ValueError(f"HR and ADE differ in {key}")

    seed = hr["config"]["seed"]
    accuracy, contrasts, descriptive, queries = {}, {}, {}, {}
    for task, (_, images) in runs.items():
        # One set of paired image multiplicities for every budget and method.
        totals = _pooled_counts(images, seed)
        hits = dict(zip(_KEYS, totals[:, 1:].unbind(1), strict=True))
        queries[task] = int(totals[0, 0])
        accuracy[task] = {key: float(100 * v[0] / totals[0, 0]) for key, v in hits.items()}
        levels = totals.new_tensor([_TAIL, 1 - _TAIL])
        for k in _BUDGETS:
            for reference in _REFERENCES:
                ref = f"{reference}_k{k}"
                candidate = f"regularized_k{k}"
                gains = 100 * (hits[candidate] - hits[ref]) / totals[:, 0]
                low, high = torch.quantile(gains[1:], levels).tolist()
                contrasts[f"{task}/{candidate}-{ref}"] = dict(gain_pp=float(gains[0]), low_pp=low, high_pp=high)
                for method in ("softwhere", "baseline"):
                    other = f"{method}_k{k}"
                    delta = hits[other][0] - hits[ref][0]
                    descriptive[f"{task}/{other}-{ref}"] = float(100 * delta / totals[0, 0])

    return {
        "seed": seed, "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_unit": "image",
        "family_size": _FAMILY_SIZE, "family_confidence_pct": 95, "interval_pct": 100 * (1 - 2 * _TAIL),
        "adjustment": "Bonferroni", "hashes": {key: hr["config"][key] for key in _WEIGHTS},
        "per_image_sha256": {task: report["per_image_sha256"] for task, (report, _) in runs.items()},
        "queries": queries, "ade_keys": ade["results"][_KEYS[0]]["keys"],
        "top1_pct": accuracy, "contrasts": contrasts, "descriptive_gain_pp": descriptive,
        "sample_miou_pct": {"ade": {key: ade["results"][key]["sample_miou_pct"] for key in _KEYS}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing full hr/ and ade/ evaluations")
    args = parser.parse_args()
    try:
        result = compare(args.root)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
