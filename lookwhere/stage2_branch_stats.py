"""Compare the last progressive training epoch at grid 37 versus 18.

Both branches validate at 37. Only within-seed branch contrasts for top-1 and
pooled recall have intervals. Historical runs and crowded recall are descriptive.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from ablation_stats import BOOTSTRAP_DRAWS
from stage2_stats import _match, _validate
from stage2_sweep_stats import _ADE_IMAGES, _PROTOCOL, _check, _contrasts


_SEEDS = (42, 43)
_BRANCHES = {f"g{g}r{s}": (g, s) for s in _SEEDS for g in (18, 37)}
_REFERENCES = {f"{a}{s}": (a, s) for s in _SEEDS for a in ("f", "p")}
_TAIL = 0.05 / (2 * 2)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid checkpoint SHA-256")
    return value


def _provenance(runs, references):
    if set(runs) != set(_BRANCHES) or set(references) != set(_REFERENCES):
        raise ValueError("expected four branches and four original reference jobs")
    for name, (role, seed) in _REFERENCES.items():
        run = references[name]
        arm = "fixed" if role == "f" else "progressive"
        _validate(run, arm)
        c = run["config"]
        _check(c, dict(_PROTOCOL, arm=arm, seed=seed, foveas=4, map_weight=1.0))
        _check(run, dict(first_epoch=0))
        if {"final_grid", "resume_sha256", "head_init", "initial_head_sha256"} & c.keys() or c.get("fresh_head"):
            raise ValueError(f"{name}: expected original warm-start reference")
        classes = c["classes"]
        if (not isinstance(classes, list) or len(classes) != 10
                or not all(isinstance(x, str) and x for x in classes) or len(set(classes)) != 10):
            raise ValueError("expected ten classes")
    resumes = {}
    for seed in _SEEDS:
        original = references[f"p{seed}"]
        _match(references[f"f{seed}"], original)
        if _canonical(original["config"]) != _canonical(dict(references["p42"]["config"], seed=seed)):
            raise ValueError("reference protocols differ across seeds")
        resume = _digest(runs[f"g18r{seed}"]["config"]["resume_sha256"])
        resumes[seed] = resume
        for grid in (18, 37):
            name = f"g{grid}r{seed}"
            branch = runs[name]
            _check(branch, dict(first_epoch=2))
            expected = dict(original["config"], final_grid=grid, resume_sha256=resume)
            if _canonical(branch["config"]) != _canonical(expected):
                raise ValueError(f"{name}: branch config or resume_sha256 mismatch")
            if _canonical(branch["history"][:2]) != _canonical(original["history"][:2]):
                raise ValueError(f"{name}: mismatched pre-intervention history")

    c = references["p42"]["config"]
    sources = {c["head_sha256"], c["checkpoint_sha256"], *resumes.values()}
    if len(sources) != 4:
        raise ValueError("expected distinct backbone, head and per-seed resume hashes")
    # An exactly reproduced 37 branch can share its final hash with the
    # corresponding progressive reference. No other jobs share final weights.
    seen = {}
    for name, run in {**references, **runs}.items():
        final = _digest(run["checkpoint_sha256"])
        replay = name.startswith("g37r") and seen.get(final) == f"p{name[-2:]}"
        if final in sources or (final in seen and not replay):
            raise ValueError(f"{name}: unexpected duplicate checkpoint")
        seen[final] = name
        for key in ("sha256", "totals", "nms_hits"):
            if run["ade"][key] != references["p42"]["ade"][key]:
                raise ValueError(f"{name}: mismatched ADE {key}")
    return resumes


def _summary(run):
    c, ade, history = run["config"], run["ade"], run["history"]
    val, hits, totals, nms = run["val_hits"], ade["hits"], ade["totals"], ade["nms_hits"]
    if (not isinstance(val, list) or len(val) != c["val_count"]
            or any(type(v) is not int or v not in (0, 1) for v in val)):
        raise ValueError("invalid Imagenette validation hits")
    for column in (hits, totals, nms):
        if not isinstance(column, list) or len(column) != _ADE_IMAGES or any(type(x) is not int for x in column):
            raise ValueError("invalid ADE image counts")
    for h, t, n in zip(hits, totals, nms):
        if (t and not 3 <= t <= 37**2 // 3) or min(h, n) < 0 or max(h, n) > min(t, c["k"]):
            raise ValueError("impossible component counts")
    crowded = [i for i, t in enumerate(totals) if t >= 6]
    if not crowded:
        raise ValueError("no crowded images")
    dense = sum(totals[i] for i in crowded)
    covered = sum(hits[i] for i in crowded)
    eligible = sum(t > 0 for t in totals)
    _check(ade, dict(eligible_images=eligible))
    for field, values in (("macro_recall_pct", hits), ("nms_macro_recall_pct", nms)):
        _check(ade, {field: sum(100*h/t for h, t in zip(values, totals) if t) / eligible})

    schedule = [37]*3 if c["arm"] == "fixed" else [6, 18, c.get("final_grid", 37)]
    if not isinstance(history, list) or len(history) != 3:
        raise ValueError("expected three training epochs")
    control = 100 * sum(nms) / sum(totals)
    for epoch, (row, grid) in enumerate(zip(history, schedule), 1):
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in row.values())
                or min(row["train_seconds"], row["eval_seconds"]) <= 0
                or min(row["ce"], row["grad_norm"]) < 0 or row["kl"] < -1e-6):
            raise ValueError("invalid epoch metrics")
        _check(row, dict(epoch=epoch, resolution=grid, nms_small_recall_pct=control,
                         draws_per_second=c["draws_per_epoch"]/row["train_seconds"]))
        for key, count in (("val_top1_pct", len(val)), ("ade_small_recall_pct", sum(totals))):
            if not 0 <= row[key] <= 100:
                raise ValueError(f"invalid {key}")
            _check(row, {key: 100 * round(row[key]*count/100) / count})
    scores = dict(val_top1_pct=100 * sum(val)/len(val), ade_small_recall_pct=100 * sum(hits)/sum(totals),
                  nms_small_recall_pct=control)
    _check(history[-1], scores)
    _check(run["final"], {f"final/{k}": v for k, v in scores.items()})
    # Aggregate trainer timings can include inherited history. Only use epoch 3.
    last = {k: history[-1][k] for k in ("train_seconds", "draws_per_second", "eval_seconds", "ce", "kl", "grad_norm")}
    return dict(seed=c["seed"], schedule=schedule, checkpoint_sha256=run["checkpoint_sha256"],
                val_hits=sum(val), ade_hits=sum(hits), ade_crowded_hits=covered,
                ade_crowded_recall_pct=100 * covered/dense, **last, **scores)


def _replay(new, old):
    # Equal totals can hide offsetting changes. ADE stores counts per image,
    # so agreement cannot identify which individual regions were hit.
    val = [a-b for a, b in zip(new["val_hits"], old["val_hits"], strict=True)]
    ade = [a-b for a, b in zip(new["ade"]["hits"], old["ade"]["hits"], strict=True)]
    return dict(ordered_rows_match=not any(val) and not any(ade),
                checkpoint_match=new["checkpoint_sha256"] == old["checkpoint_sha256"],
                val_mismatched_images=sum(map(abs, val)), val_gained=val.count(1), val_lost=val.count(-1),
                ade_mismatched_images=sum(d != 0 for d in ade), ade_absolute_hit_difference=sum(map(abs, ade)))


def compare(runs: dict, references: dict) -> dict:
    """Require a common source per seed, but measure any grid-37 replay drift."""
    try:
        resumes = _provenance(runs, references)
        jobs = {name: _summary(run) for name, run in runs.items()}
        refs = {name: _summary(run) for name, run in references.items()}
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed branch evidence: {exc}") from exc

    seeds = {}
    for seed in _SEEDS:
        pair = {g: runs[f"{g}r{seed}"] for g in ("g18", "g37")}
        original = references[f"p{seed}"]
        scores = {g: jobs[f"{g}r{seed}"] for g in pair}
        scores.update({a: refs[f"{a}{seed}"] for a in ("f", "p")})
        descriptive = {}
        for a, b in (("g37", "g18"), ("g18", "f"), ("g37", "f"), ("g18", "p"), ("g37", "p"), ("p", "f")):
            descriptive[f"{a}-{b}"] = {
                k + "_pp": scores[a][k+"_pct"] - scores[b][k+"_pct"]
                for k in ("val_top1", "ade_small_recall", "ade_crowded_recall")
            }
        prefix = _canonical(original["history"][:2]).encode()
        seeds[str(seed)] = dict(resume_sha256=resumes[seed], initial_history_sha256=hashlib.sha256(prefix).hexdigest(),
                                contrasts=_contrasts(pair, [("g37", "g18")], seed, _TAIL),
                                descriptive=descriptive, replay=_replay(pair["g37"], original))
    c, ade = references["p42"]["config"], references["p42"]["ade"]
    data = {k: c[k] for k in ("train_count", "val_count", "train_sha256", "val_sha256", "checkpoint_sha256", "head_sha256")}
    dense = [i for i, n in enumerate(ade["totals"]) if n >= 6]
    components = sum(ade["totals"][i] for i in dense)
    data.update(ade_sha256=ade["sha256"], ade_images=len(ade["totals"]), eligible_images=ade["eligible_images"],
                components=sum(ade["totals"]), crowded_min_components=6, crowded_images=len(dense),
                crowded_components=components, nms_small_recall_pct=refs["p42"]["nms_small_recall_pct"],
                nms_crowded_recall_pct=100 * sum(ade["nms_hits"][i] for i in dense) / components)
    return dict(direction="g37 - g18", validation_grid=37, timing_epoch=3, bootstrap_unit="image",
                bootstrap_draws=BOOTSTRAP_DRAWS, family_size=2, family_confidence_pct=95,
                interval_pct=97.5, adjustment="Bonferroni per seed", data=data, jobs=jobs, reference=refs, seeds=seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    try:
        runs = {key: json.loads((root/key/"metrics.json").read_bytes()) for key in _BRANCHES}
        refs = {key: json.loads((root/"reference"/key/"metrics.json").read_bytes()) for key in _REFERENCES}
        result = compare(runs, refs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
