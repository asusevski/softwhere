"""Compare matched training pools or training durations on the same ADE queries."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ablation_stats import _image_counts, _pooled_counts
from coverage_stats import BOOTSTRAP_DRAWS, HEAD_ARMS, INTERVAL_PCT, MARGIN_PP, intervals


def _compare(runs: dict[str, Path], *, check_heads=False) -> dict:
    """Pair all observations but test only the first and last checkpoints."""
    def read(path):
        config = json.loads((path / "metrics.json").read_text())["config"]
        scores = json.loads((path / "per_image.json").read_text())
        if config["study"] != "heads" or set(scores) != set(HEAD_ARMS):
            raise ValueError("Expected a coverage heads evaluation")
        _image_counts(scores, arms=HEAD_ARMS)
        picks = torch.load(path / "selections.pt", map_location="cpu", weights_only=True)
        return config, scores, picks

    start, end = next(iter(runs)), next(reversed(runs))
    a, first, ids = read(runs[start])
    paired = {"G": first["G"]}
    for label, path in runs.items():
        b, scores, other = (a, first, ids) if label == start else read(path)
        for key in ("manifest_sha256", "checkpoint_sha256", "head_sha256", "seed", "train_count",
                    "images", "budget", "extractor_batch_per_chip", "extractor_autocast"):
            if a[key] != b[key]:
                raise ValueError(f"Evaluation settings differ for {key}")
        for key in ("O", "G", "positions"):
            if not torch.equal(ids[key], other[key]):
                raise ValueError(f"Unmatched {key} across evaluations")
        if any(first[k] != scores[k] for k in ("O", "G")):
            raise ValueError("Original head or fixed grid scores changed")
        for arm, name in (("B", "baseline"), ("C", "regularized")):
            if check_heads:
                suffix = "" if label == end else f"-step-{label}"
                checkpoint = path.parent / f"{name}{suffix}.pt"
                with checkpoint.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != b[name + "_sha256"]:
                        raise ValueError(f"Evaluation does not match {checkpoint.name}")
            paired[f"{arm}_{label}"] = scores[arm]
    counts = _image_counts(paired, arms=tuple(paired))
    totals = _pooled_counts(counts, a["seed"])
    hits = dict(zip(paired, totals[:, 1:].unbind(1), strict=True))
    pairs = [(f"B_{end}", f"B_{start}"), (f"C_{end}", f"C_{start}"),
             (f"C_{end}", f"B_{end}"), (f"C_{end}", "G")]
    gains = {f"{x}-{y}": 100 * (hits[x] - hits[y]) / totals[:, 0] for x, y in pairs}
    return {
        "seed": a["seed"], "bootstrap_draws": BOOTSTRAP_DRAWS, "interval_pct": INTERVAL_PCT,
        "margin_pp": MARGIN_PP, "queries": int(totals[0, 0]),
        "accuracy_pct": {k: float(100 * h[0] / totals[0, 0]) for k, h in hits.items()},
        "contrasts": intervals(gains),
    }


def compare(small: Path, full: Path) -> dict:
    return _compare({"small": small, "full": full})


def compare_duration(root: Path) -> dict:
    return _compare({str(n): root / f"heads-{n}" for n in (250, 1000, 2000, 4624)}, check_heads=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=Path, help="Root with four evaluations and their head weights")
    parser.add_argument("pools", type=Path, nargs="*", help="Smaller then full training pool evaluations")
    args = parser.parse_args()
    if len(args.pools) != (0 if args.duration else 2):
        parser.error("pass two evaluation directories or --duration ROOT")
    result = compare_duration(args.duration) if args.duration else compare(*args.pools)
    print(json.dumps(result, indent=2, allow_nan=False))
