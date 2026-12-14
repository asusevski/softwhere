"""Paired Stage 2 sweeps. Intervals quantify image uncertainty within each seed.

The final Imagenette top-1 and pooled ADE component recall contrasts are primary.
Crowded recall, map diagnostics and epoch trajectories are descriptive.
In the KL sweep, history.kl is the unweighted loss even with a zero multiplier.
"""

import argparse
import json
import math
from pathlib import Path
import re

import torch

import ablation_stats
from modeling import TokenLearnerSelectorHead
from stage2_model import _head_digest
from stage2_recall import DIAGNOSTIC_FIELDS
from stage2_stats import _validate


_SEEDS = (42, 43)
_MAPS = {"s2": 2, "s4": 4, "s8": 8}
_KL = {"k0": 0.0, "k01": 0.1, "k05": 0.5, "k1": 1.0, "k2": 2.0}
_SWEEPS = {"maps": (_MAPS, "s4"), "kl": (_KL, "k1")}
_ADE_IMAGES = 2000
_DIVERSITY = ("mean_pairwise_jaccard", "peak_collision_fraction", "mean_normalized_entropy")
_PROTOCOL = dict(arm="fixed", train_count=9469, val_count=3925,
                 batch_size=16, world_size=4, epochs=3, steps_per_epoch=148, draws_per_epoch=9472,
                 device="tpu", workers=4, lr=3e-5, weight_decay=0.01,
                 grid=37, nms_distance=2, k=72)


def _fresh_digest(width, seed):
    # Replay just the CPU v10 head. The ViT-B selector is 768-wide and its
    # 11x11 tokens require a 4x super-resolution convolution for grid 37.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return _head_digest(TokenLearnerSelectorHead(768, num_tokens=width, variant="v10",
                                                     sr_mode="conv", sr_ratio=4))


def _check(obj, expected):
    for key, value in expected.items():
        actual = obj.get(key)
        if type(value) is float:
            if type(actual) in (float, int) and math.isclose(actual, value, rel_tol=0, abs_tol=1e-9):
                continue
        elif type(actual) is type(value) and actual == value:
            continue
        raise ValueError(f"missing or inconsistent {key}")


def _validate_jobs(runs, mode):
    arms, ref = _SWEEPS[mode]
    expected = {f"{arm}r{seed}": (v, seed) for seed in _SEEDS for arm, v in arms.items()}
    if not isinstance(runs, dict) or set(runs) != set(expected):
        raise ValueError(f"expected jobs {', '.join(expected)}")
    common, initial, trained = set(), set(), set()
    reference = runs[f"{ref}r42"]
    varying = ("seed", "map_weight") if mode == "kl" else ("seed", "foveas", "initial_head_sha256", "head_sha256")
    for name, (value, seed) in expected.items():
        run = runs[name]
        _validate(run, "fixed")
        c, ade = run["config"], run["ade"]
        _check(c, dict(_PROTOCOL, seed=seed))
        _check(run, {"first_epoch": 0})
        classes = c["classes"]
        if (not isinstance(classes, list) or len(classes) != 10
                or not all(isinstance(x, str) and x for x in classes) or len(set(classes)) != 10):
            raise ValueError("expected ten classes")
        if mode == "maps":
            digest = _fresh_digest(value, seed)
            _check(c, dict(foveas=value, head_init="fresh_v10_conv", map_weight=1.0,
                           initial_head_sha256=digest, head_sha256=digest))
        else:
            _check(c, dict(foveas=4))
            if "head_init" in c or "initial_head_sha256" in c or c.get("fresh_head"):
                raise ValueError(f"{name}: KL sweep requires the warm-started head")
            if type(c.get("map_weight")) not in (int, float) or c["map_weight"] != value:
                raise ValueError(f"{name}: expected map_weight={value}")
        initial.add(c["head_sha256"])
        final = run.get("checkpoint_sha256")
        if not isinstance(final, str) or not re.fullmatch("[a-f0-9]{64}", final):
            raise ValueError(f"{name}: invalid final checkpoint_sha256")
        trained.add(final)
        shared = {k: v for k, v in c.items() if k not in varying}
        common.add(json.dumps(shared, sort_keys=True, allow_nan=False))
        for key in ("sha256", "totals", "nms_hits"):
            if ade[key] != reference["ade"][key]:
                raise ValueError(f"{name}: mismatched ADE {key}")
    if len(common) != 1:
        raise ValueError("mismatched training settings, data hashes or initialization")
    base = reference["config"]["checkpoint_sha256"]
    head_count = len(runs) if mode == "maps" else 1
    if len(initial | trained | {base}) != head_count + len(runs) + 1:
        raise ValueError("expected distinct initial and final checkpoints")


def _summary(run, mode):
    c, ade, history = run["config"], run["ade"], run["history"]
    val, hits, nms, totals = run["val_hits"], ade["hits"], ade["nms_hits"], ade["totals"]
    for values in (hits, nms, totals):
        if not isinstance(values, list) or len(values) != _ADE_IMAGES or any(type(x) is not int for x in values):
            raise ValueError("invalid ADE image counts")
    if any(type(x) is not int or x not in (0, 1) for x in val):
        raise ValueError("invalid val_hits")
    for h, n, t in zip(hits, nms, totals):
        if (t != 0 and not 3 <= t <= 37**2 // 3) or min(h, n) < 0 or max(h, n) > min(t, c["k"]):
            raise ValueError("impossible ADE totals or hits")
    crowded = [i for i, t in enumerate(totals) if t >= 6]
    if not crowded:
        raise ValueError("no crowded ADE images")
    eligible = sum(t > 0 for t in totals)
    dense = sum(totals[i] for i in crowded)
    covered = sum(hits[i] for i in crowded)
    sizes = dict(diagnostic_images=len(totals), crowded_images=len(crowded), crowded_components=dense)
    crowded_stats = dict(crowded_images=len(crowded), crowded_components=dense,
                         crowded_hits=covered, crowded_recall_pct=100 * covered / dense)
    _check(ade, dict(eligible_images=eligible))
    diagnostics = mode == "maps" or any(k in ade for k in DIAGNOSTIC_FIELDS)
    if diagnostics:
        _check(ade, dict(crowded_stats, diagnostic_images=len(totals)))
    for key, values in (("macro_recall_pct", hits), ("nms_macro_recall_pct", nms)):
        _check(ade, {key: sum(100*h/t for h, t in zip(values, totals) if t) / eligible})

    scores = dict(val_top1_pct=100*sum(val)/len(val), ade_small_recall_pct=100*sum(hits)/sum(totals),
                  nms_small_recall_pct=100*sum(nms)/sum(totals))
    if diagnostics:
        scores.update({f"ade_{k}": ade[k] for k in DIAGNOSTIC_FIELDS})
    for epoch, row in enumerate(history, 1):
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in row.values()):
            raise ValueError("invalid epoch metrics")
        if (min(row["train_seconds"], row["eval_seconds"]) <= 0 or min(row["ce"], row["grad_norm"]) < 0
                or row["kl"] < -1e-6 or not 0 <= row["val_top1_pct"] <= 100
                or not 0 <= row["ade_small_recall_pct"] <= 100):
            raise ValueError("out-of-range epoch metrics")
        _check(row, dict(epoch=epoch, resolution=37, nms_small_recall_pct=scores["nms_small_recall_pct"],
                         draws_per_second=c["draws_per_epoch"]/row["train_seconds"]))
        # Earlier epochs retain only rates. Check their implied counts.
        total_hits = round(row["ade_small_recall_pct"] * sum(totals) / 100)
        _check(row, dict(ade_small_recall_pct=100 * total_hits / sum(totals),
                         val_top1_pct=100 * round(row["val_top1_pct"] * len(val) / 100) / len(val)))
        if not diagnostics:
            continue
        _check(row, {f"ade_{k}": v for k, v in sizes.items()})
        count = row["ade_crowded_hits"]
        if type(count) is not int or not 0 <= count <= dense:
            raise ValueError("invalid epoch crowded_hits")
        if any(not 0 <= row[f"ade_{key}"] <= 1 for key in _DIVERSITY):
            raise ValueError("invalid map diversity")
        if not 0 <= total_hits - count <= sum(totals) - dense:
            raise ValueError("inconsistent crowded and pooled hits")
        _check(row, dict(ade_crowded_recall_pct=100 * count / dense,
                         ade_peak_collision_fraction=round(row["ade_peak_collision_fraction"] * len(totals)) / len(totals)))
    _check(history[-1], scores)
    seconds = sum(row["train_seconds"] for row in history)
    scores.update(train_seconds=seconds, draws_per_second=c["draws_per_epoch"]*len(history)/seconds)
    _check(run["final"], {f"final/{key}": value for key, value in scores.items()})
    if mode == "kl":
        # Warm starts can omit map diagnostics. Final raw ADE rows still
        # identify the six-or-more-component subset exactly.
        scores.update({f"ade_{k}": v for k, v in crowded_stats.items()})
        scores.update(map_weight=c["map_weight"], unweighted_kl=history[-1]["kl"],
                      grad_norm=history[-1]["grad_norm"])
    return dict(seed=c["seed"], foveas=c["foveas"], initial_head_sha256=c["head_sha256"],
                checkpoint_sha256=run["checkpoint_sha256"], history=history, val_hits=sum(val),
                ade_hits=sum(hits), **scores)


def _contrasts(group, pairs, seed, tail):
    output = {}
    for endpoint in ("val_top1", "ade_small_recall"):
        counts = {}
        for arm, run in group.items():
            if endpoint == "val_top1":
                counts[arm] = dict(correct=run["val_hits"], queries=[1]*len(run["val_hits"]))
            else:
                counts[arm] = dict(correct=run["ade"]["hits"], queries=run["ade"]["totals"])
        # One multiplicity matrix per batch of draws, shared by all policies.
        images = ablation_stats._image_counts(counts, arms=tuple(group))
        pooled = ablation_stats._pooled_counts(images, seed)
        hits = dict(zip(group, pooled[:, 1:].unbind(1), strict=True))
        for arm, ref in pairs:
            gains = 100 * (hits[arm] - hits[ref]) / pooled[:, 0]
            low, high = torch.quantile(gains[1:], gains.new_tensor([tail, 1-tail])).tolist()
            output[f"{endpoint}/{arm}-{ref}"] = dict(gain_pp=float(gains[0]), low_pp=low, high_pp=high)
    return output


def compare(runs: dict, mode="maps") -> dict:
    """Validate all jobs before bootstrapping. Never pool training seeds."""
    if mode not in _SWEEPS:
        raise ValueError("expected maps or kl")
    arms, baseline = _SWEEPS[mode]
    pairs = [(arm, baseline) for arm in arms if arm != baseline]
    try:
        _validate_jobs(runs, mode)
        jobs = {name: _summary(run, mode) for name, run in runs.items()}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"incomplete or malformed sweep evidence: {exc}") from exc
    family = len(pairs) * 2
    tail = 0.025 / family
    seeds = {}
    for seed in _SEEDS:
        group = {arm: runs[f"{arm}r{seed}"] for arm in arms}
        seeds[str(seed)] = dict(contrasts=_contrasts(group, pairs, seed, tail))
    ref_name = f"{baseline}r42"
    ref = runs[ref_name]
    c, ade = ref["config"], ref["ade"]
    data = {k: c[k] for k in ("train_count", "val_count", "train_sha256", "val_sha256", "checkpoint_sha256")}
    if mode == "kl":
        data["head_sha256"] = c["head_sha256"]
    nms_dense = sum(n for n, t in zip(ade["nms_hits"], ade["totals"]) if t >= 6)
    data.update(ade_sha256=ade["sha256"], ade_images=len(ade["totals"]), components=sum(ade["totals"]),
                eligible_images=ade["eligible_images"], crowded_min_components=6, nms_hits=sum(ade["nms_hits"]),
                crowded_images=jobs[ref_name]["ade_crowded_images"],
                crowded_components=jobs[ref_name]["ade_crowded_components"],
                nms_small_recall_pct=100 * sum(ade["nms_hits"]) / sum(ade["totals"]),
                nms_crowded_recall_pct=100 * nms_dense / jobs[ref_name]["ade_crowded_components"])
    return dict(mode=mode, bootstrap_draws=ablation_stats.BOOTSTRAP_DRAWS, bootstrap_unit="image",
                family_size=family, family_confidence_pct=95, adjustment="Bonferroni per seed",
                interval_pct=100*(1-2*tail), data=data, jobs=jobs, seeds=seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=_SWEEPS)
    args = parser.parse_args()
    try:
        pattern = "s*r*/metrics.json" if args.mode == "maps" else "k*r*/metrics.json"
        runs = {p.parent.name: json.loads(p.read_bytes()) for p in sorted(args.root.glob(pattern))}
        result = compare(runs, args.mode)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
