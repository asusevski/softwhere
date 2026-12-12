"""Compare two matched coverage head evaluations on the same ADE queries."""

import argparse
import json
from pathlib import Path

import torch

from ablation_stats import _image_counts, _pooled_counts
from coverage_stats import BOOTSTRAP_DRAWS, HEAD_ARMS, INTERVAL_PCT, MARGIN_PP, intervals


def compare(small: Path, full: Path) -> dict:
    """Check the split and reference predictions before pairing the two runs."""
    def read(path):
        config = json.loads((path / "metrics.json").read_text())["config"]
        scores = json.loads((path / "per_image.json").read_text())
        if config["study"] != "heads" or set(scores) != set(HEAD_ARMS):
            raise ValueError("Expected a coverage heads evaluation")
        picks = torch.load(path / "selections.pt", map_location="cpu", weights_only=True)
        return config, scores, picks

    a, first, ids = read(small)
    b, second, other = read(full)
    for key in ("manifest_sha256", "checkpoint_sha256", "head_sha256", "seed", "train_count",
                "images", "budget", "extractor_batch_per_chip", "extractor_autocast"):
        if a[key] != b[key]:
            raise ValueError(f"Evaluation settings differ for {key}")
    for key in ("O", "G", "positions"):
        if not torch.equal(ids[key], other[key]):
            raise ValueError(f"Unmatched {key} across evaluations")
    if any(first[k] != second[k] for k in ("O", "G")):
        raise ValueError("Original head or fixed grid scores changed")

    paired = {"G": first["G"], "B_small": first["B"], "C_small": first["C"],
              "B_full": second["B"], "C_full": second["C"]}
    counts = _image_counts(paired, arms=tuple(paired))
    totals = _pooled_counts(counts, a["seed"])
    hits = dict(zip(paired, totals[:, 1:].unbind(1), strict=True))
    pairs = [("B_full", "B_small"), ("C_full", "C_small"), ("C_full", "B_full"), ("C_full", "G")]
    gains = {f"{x}-{y}": 100 * (hits[x] - hits[y]) / totals[:, 0] for x, y in pairs}
    return {
        "seed": a["seed"], "bootstrap_draws": BOOTSTRAP_DRAWS, "interval_pct": INTERVAL_PCT,
        "margin_pp": MARGIN_PP, "queries": int(totals[0, 0]),
        "accuracy_pct": {k: float(100 * h[0] / totals[0, 0]) for k, h in hits.items()},
        "contrasts": intervals(gains),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path, help="Evaluation directory for the smaller training pool")
    parser.add_argument("full", type=Path, help="Evaluation directory for the full training pool")
    args = parser.parse_args()
    print(json.dumps(compare(args.small, args.full), indent=2, allow_nan=False))
