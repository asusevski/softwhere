"""Matched spacing in frozen Stage 2 checkpoints. Bootstrap ADE masks within each checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch

if __package__:
    from . import ablation_stats
else:
    import ablation_stats


RUNS = ("f42", "p42", "p43", "f43")
ARMS = tuple(f"{policy}_d{d}" for policy in ("student", "teacher") for d in (1, 2, 3))
PAIRS = (("student_d1", "student_d2"), ("student_d3", "student_d2")) + tuple(
    (f"student_d{d}", f"teacher_d{d}") for d in (1, 2, 3)
)
_SIZES = {"imagenette": 3925, "ade": 2000}
_UNIQUE = ("weights_sha256", "source_config_sha256", "source_metrics_sha256")
_K = 72


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _config(name, run):
    c = run["config"]
    if run.get("d2_parity") is not True or run.get("config_sha256") != _digest(c):
        raise ValueError(f"{name}: distance-2 parity or config digest failed")
    expected = dict(arm="fixed" if name[0] == "f" else "progressive", seed=int(name[1:]), epoch=3,
                    epochs=3, k=_K, grid=37, foveas=4, nms_distance=2, distances=[1, 2, 3],
                    teacher_top1_conditional=True,
                    train_count=9469, val_count=_SIZES["imagenette"], ade_count=_SIZES["ade"],
                    batch_size=16, world_size=4, workers=4, warmup_steps=3, device="tpu")
    for key, value in expected.items():
        if _digest(c.get(key)) != _digest(value):
            raise ValueError(f"{name}: invalid {key}")
    for field in (*_UNIQUE, "train_sha256", "val_sha256", "ade_sha256", "checkpoint_sha256", "head_sha256"):
        if not isinstance(c.get(field), str) or not re.fullmatch("[0-9a-f]{64}", c[field]):
            raise ValueError(f"{name}: invalid {field}")
    classes = c["classes"]
    if (not isinstance(classes, list) or len(classes) != 10
            or any(not isinstance(x, str) or not x for x in classes) or len(set(classes)) != 10):
        raise ValueError("expected ten classes")
    return _digest({k: v for k, v in c.items() if k not in (*_UNIQUE, "seed", "arm")})


def _validate(run):
    for split, n in _SIZES.items():
        rows = run[split]
        outcome = "right" if split == "imagenette" else "hits"
        keys = {f"{arm}_{field}" for arm in ARMS for field in (outcome, "overlap", "fallback")}
        if split == "ade":
            keys.add("totals")
        if set(rows) != keys:
            raise ValueError(f"unexpected {split} columns")
        for key, values in rows.items():
            if not isinstance(values, list) or len(values) != n or any(type(x) is not int for x in values):
                raise ValueError(f"invalid rows for {split}.{key}")
        for arm in ARMS:
            overlap, fallback = rows[arm + "_overlap"], rows[arm + "_fallback"]
            if min(overlap) < 0 or max(overlap) > _K or (arm.endswith("2") and min(overlap) != _K):
                raise ValueError(f"invalid {arm} overlap")
            # A radius-2 block covers at most one of the 8x8 sites spaced
            # five apart. At least 64 picks precede any distance-3 fill.
            if min(fallback) < 0 or max(fallback) > (8 if arm.endswith("3") else 0):
                raise ValueError(f"invalid {arm} fallback")
            if outcome == "right" and any(x not in (0, 1) for x in rows[arm + "_right"]):
                raise ValueError("invalid classification hits")
    ade = run["ade"]
    totals = ade["totals"]
    if any(t != 0 and not 3 <= t <= 37**2 // 3 for t in totals) or max(totals) < 6:
        raise ValueError("invalid or missing eligible and crowded components")
    for arm in ARMS:
        hits = ade[arm + "_hits"]
        if any(not 0 <= h <= min(t, _K) for h, t in zip(hits, totals)):
            raise ValueError(f"invalid {arm} component hits")
        base = ade[arm[:-1] + "2_hits"]
        if any(abs(x - y) > _K - o for x, y, o in zip(hits, base, ade[arm + "_overlap"])):
            raise ValueError(f"{arm} hit change exceeds unshared sites")
    # Use the driver's definitions for all descriptive quantities, but verify
    # that every reported field is reproducible from the ordered raw rows.
    from stage2_spacing import summarize
    summary = summarize(run["imagenette"], ade)
    if _digest(summary) != _digest(run["summary"]):
        raise ValueError("summary disagrees with rows")
    return summary


def _analyze(run, summary):
    ade, c = run["ade"], run["config"]
    counts = {arm: dict(queries=ade["totals"], correct=ade[arm + "_hits"]) for arm in ARMS}
    images = ablation_stats._image_counts(counts, arms=ARMS)
    pooled = ablation_stats._pooled_counts(images, c["seed"])
    hits = dict(zip(ARMS, pooled[:, 1:].unbind(1), strict=True))
    tail = 0.05 / (2 * len(PAIRS))
    levels = pooled.new_tensor([tail, 1 - tail])
    contrasts = {}
    for a, b in PAIRS:
        diff = 100 * (hits[a] - hits[b]) / pooled[:, 0]
        low, high = torch.quantile(diff[1:], levels).tolist()
        contrasts[f"{a}-{b}"] = dict(
            gain_pp=float(diff[0]), low_pp=low, high_pp=high,
            top1_pp=summary["top1_pct"][a] - summary["top1_pct"][b],
            crowded_recall_pp=summary["crowded_recall_pct"][a] - summary["crowded_recall_pct"][b],
        )
    return dict(arm=c["arm"], seed=c["seed"], summary=summary, contrasts=contrasts)


def compare(runs: dict) -> dict:
    """99% intervals cover only pooled recall differences, conditional on each checkpoint."""
    if not isinstance(runs, dict) or set(runs) != set(RUNS):
        raise ValueError("expected f42, p42, p43 and f43")
    try:
        if len({_config(name, runs[name]) for name in RUNS}) != 1:
            raise ValueError("mismatched intervention metadata or manifests")
        for key in _UNIQUE:
            if len({r["config"][key] for r in runs.values()}) != len(RUNS):
                raise ValueError(f"duplicate {key}")
        summaries = {name: _validate(runs[name]) for name in RUNS}
        # The teacher selector is frozen. Its classifier uses each checkpoint's
        # extractor, so teacher correctness need not agree across checkpoints.
        for split in _SIZES:
            for key, values in runs[RUNS[0]][split].items():
                if key == "totals" or (key.startswith("teacher_") and not key.endswith("_right")):
                    if any(r[split][key] != values for r in runs.values()):
                        raise ValueError(f"unmatched {split}.{key}")
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("malformed spacing evidence") from exc
    return dict(bootstrap_draws=ablation_stats.BOOTSTRAP_DRAWS, bootstrap_unit="image",
                family_size=len(PAIRS), family_confidence_pct=95, interval_pct=99,
                adjustment="Bonferroni per checkpoint",
                checkpoints={name: _analyze(runs[name], summaries[name]) for name in RUNS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        runs = {key: json.loads((args.root / key / "metrics.json").read_text()) for key in RUNS}
        report = compare(runs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
