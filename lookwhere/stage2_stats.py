"""Experiment 3 pilot proxies: Imagenette validation top-1 and ADE small-component recall.

Compare progressive minus fixed at final evaluation. Intervals condition on the
two fitted models and quantify image sampling uncertainty, not training variance.
"""

import argparse
import json
import math
from pathlib import Path
import re

import torch

if __package__:
    from . import ablation_stats
else:
    import ablation_stats


_ARMS = ("fixed", "progressive")
_COUNTS = ("epochs", "batch_size", "world_size", "k", "train_count", "val_count")
_HASHES = ("train_sha256", "val_sha256", "checkpoint_sha256", "head_sha256")
_TAIL = 0.05 / (2 * 2)  # Two-sided Bonferroni intervals for two endpoints.


def _validate(run: dict, arm: str) -> None:
    if not isinstance(run, dict) or not all(isinstance(run.get(k), dict) for k in ("config", "ade")):
        raise ValueError(f"{arm} requires config and ade objects")
    config = run["config"]
    if config.get("arm") != arm:
        raise ValueError(f"expected arm={arm}")
    for key in _COUNTS:
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{arm}: expected positive integer {key}")
    if config["epochs"] % 3:
        raise ValueError(f"{arm}: epochs must split into three equal stages")
    if config["k"] > 37**2:
        raise ValueError(f"{arm}: k exceeds the final grid size")
    if type(config.get("seed")) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError(f"{arm}: invalid seed")
    lr = config.get("lr")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"{arm}: invalid lr")
    for key in (*_HASHES, "ade_sha256"):
        digest = run["ade"].get("sha256") if key == "ade_sha256" else config.get(key)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{arm}: invalid {key}")
    if not isinstance(run.get("val_hits"), list) or len(run["val_hits"]) != config["val_count"]:
        raise ValueError(f"{arm}: val_hits must contain one entry per validation image")
    if "history" in run:
        history = run["history"]
        if not isinstance(history, list) or len(history) != config["epochs"]:
            raise ValueError(f"{arm}: incomplete history")
        stages = (37, 37, 37) if arm == "fixed" else (6, 18, 37)
        for i, row in enumerate(history):
            if not isinstance(row, dict) or row.get("resolution") != stages[i // (len(history) // 3)]:
                raise ValueError(f"{arm}: wrong training resolution at epoch {i + 1}")


def _match(fixed: dict, progressive: dict) -> None:
    a, b = fixed["config"], progressive["config"]
    # The trainer records the resolution sequence in history, outside config.
    for key in sorted((a.keys() | b.keys()) - {"arm"}):
        if key not in a or key not in b or type(a[key]) is not type(b[key]) or a[key] != b[key]:
            raise ValueError(f"mismatched config.{key}")
    if fixed["ade"]["sha256"] != progressive["ade"]["sha256"]:
        raise ValueError("mismatched ADE sha256")


def _ade_images(runs: dict) -> torch.Tensor:
    def counts(field):
        rows = {f"{arm}.{field}": dict(correct=run["ade"].get(field), queries=run["ade"].get("totals"))
                for arm, run in runs.items()}
        return ablation_stats._image_counts(rows, arms=tuple(rows))

    if any("nms_hits" in run["ade"] for run in runs.values()):
        _, fixed, progressive = counts("nms_hits").unbind(1)
        if not torch.equal(fixed, progressive):
            raise ValueError("mismatched ADE nms_hits")
    return counts("hits")


def _endpoint(images: torch.Tensor, seed: int) -> dict:
    # Column zero is the shared denominator. Draw all images, including those
    # with no eligible components, and pool counts before taking the ratio.
    totals, fixed, progressive = ablation_stats._pooled_counts(images, seed).unbind(1)
    gains = 100 * (progressive - fixed) / totals
    low, high = torch.quantile(gains[1:], gains.new_tensor([_TAIL, 1 - _TAIL])).tolist()
    return {
        "images": len(images), "total": int(totals[0]),
        "fixed_hits": int(fixed[0]), "progressive_hits": int(progressive[0]),
        "fixed_pct": float(100 * fixed[0] / totals[0]),
        "progressive_pct": float(100 * progressive[0] / totals[0]),
        "gain_pp": float(gains[0]), "low_pp": low, "high_pp": high,
    }


def compare(fixed: dict, progressive: dict) -> dict:
    """Compare two metrics.json records whose hashes identify ordered image sets."""
    runs = {"fixed": fixed, "progressive": progressive}
    for arm, run in runs.items():
        _validate(run, arm)
    _match(fixed, progressive)
    config = fixed["config"]

    ones = [1] * config["val_count"]
    val = ablation_stats._image_counts({
        arm: dict(correct=run["val_hits"], queries=ones) for arm, run in runs.items()
    }, arms=_ARMS)
    ade = _ade_images(runs)
    seed = config["seed"]
    return {
        "study": "Experiment 3 pilot proxies", "direction": "progressive - fixed",
        "seed": seed, "bootstrap_unit": "image", "bootstrap_draws": ablation_stats.BOOTSTRAP_DRAWS,
        "family_size": 2, "family_confidence_pct": 95, "adjustment": "Bonferroni",
        "interval_pct": 100 * (1 - 2 * _TAIL),
        "ade_nms_verified": "nms_hits" in fixed["ade"],
        "val_top1": _endpoint(val, seed),
        "ade_small_component_recall": _endpoint(ade, seed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in _ARMS:
        parser.add_argument(arm, type=Path, help=f"{arm} metrics.json")
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.fixed.read_text()), json.loads(args.progressive.read_text()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
