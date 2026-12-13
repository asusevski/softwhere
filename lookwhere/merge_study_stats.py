"""Compare score-prioritized and sequential D2 replay on the same frozen heads.

Print JSON to stdout. Resample whole evaluation images, conditional on the
heads, banks and predictions. HR leave-one-out queries can share neighbors.
Crowded recall uses all 2,000 masks, zeroing counts below six components.
Only the two fixed heads enter the simultaneous eight-contrast decision.
"""

import argparse
import json
import math
from pathlib import Path

import torch

if __package__:
    from . import ablation_stats, coverage_study_stats as coverage, quota_study_stats as quota
    from .coverage_study_stats import _canonical, _close, _digest, _match, _require
else:
    import ablation_stats
    import coverage_study_stats as coverage
    import quota_study_stats as quota
    from coverage_study_stats import _canonical, _close, _digest, _match, _require


_MODES = ("seq", "merge")
_ORDER = tuple(f"{mode}_{task}72" for mode in _MODES for task in ("hr", "ade"))
_METHODS = coverage._CONTROLS + quota._HEADS
_FIXED = ("f42_d2", "f43_d2")
_DOWNSTREAM = ("hr_top1", "ade_top1", "ade_miou")
_FAMILY = len(_FIXED) * (1 + len(_DOWNSTREAM))
_FLOOR = -0.50
_MAPS = {
    "spatial_pairwise_jaccard": "spatial_mean_pairwise_jaccard",
    "spatial_peak_collision": "spatial_peak_collision_fraction",
    "spatial_normalized_entropy": "spatial_mean_normalized_entropy",
}
_PICKS = tuple(f"map{i}_picks" for i in range(4))
_REPLAY = {**quota._FIELDS, **{k: "spatial_" + k for k in ("quota_dropped", "replacements", *_PICKS)}}
_PRE = (*_MAPS, "spatial_pre_teacher_hits", "spatial_quota_teacher_hits", "spatial_quota_unique")
_COMMON_SITES = dict(teacher_overlap="spatial_teacher_overlap", grid_overlap="spatial_grid_overlap",
                     spacing_violation="spatial_spacing_violations")
_SITES = _COMMON_SITES | _REPLAY


def _nms(counters, merged):
    """Check the compiled student specialization independently of the CLI flag."""
    signatures = {}
    for entry in counters["signatures"]:
        sig = entry.copy()
        key = sig["num_maps"], sig["min_dist"]
        _require(all(type(x) is int for x in key) and key not in signatures
                 and type(sig["calls"]) is int and sig["calls"] > 0,
                 "invalid NMS calls or duplicate specialization")
        _match(sig, dict(batch=16, grid=37, k=72, dtype="torch.float32"), "NMS")
        if merged and key == (4, 2):
            _require(sig.pop("score_merge", None) is True, "missing student score_merge signature")
        _require("score_merge" not in sig, "unexpected score_merge signature")
        signatures[key] = sig
    _require(set(signatures) == {(1, 1), (1, 2), (4, 2)}, "incorrect NMS specializations")
    calls = signatures[1, 1]["calls"]
    _require(signatures[1, 2]["calls"] == calls and signatures[4, 2]["calls"] == 8 * calls,
             "inconsistent NMS replay counts")
    _match(counters, dict(calls=10 * calls, specializations=3, cache_hits=10 * calls - 3), "NMS")
    return [signatures[key] for key in sorted(signatures)]


def _load(root):
    reports, rows, counts, signatures, evidence = {}, {}, {}, {}, {}
    for role in _ORDER:
        mode, suffix = role.split("_")
        task = suffix[:-2]
        report, digest = coverage._read(root / role / "metrics.json")
        _digest(report["per_image_sha256"], role)
        raw, image_digest = coverage._read(root / role / "per_image.json", report["per_image_sha256"])
        cfg = report["config"]
        _match(cfg, dict(merge_replay=True), role)
        if mode == "merge":
            _match(cfg, dict(score_merge=True), role)
        else:
            _require("score_merge" not in cfg, f"{role}: unexpected score_merge")
        signatures[role] = _nms(report["nms_counters"], mode == "merge")

        # Replay has no training roles. Anchor the existing transfer validator
        # to the first role's frozen extractor and eight distinct checkpoints.
        if role == _ORDER[0]:
            weights = {r: cfg["stage2"][r]["weights_sha256"] for r in quota._FITS}
            _digest(cfg["checkpoint_sha256"], "extractor")
            for name, value in weights.items():
                _digest(value, name)
            _require(len(set(weights.values())) == len(weights), "duplicate head weights")
            sources = {r: dict(config=cfg, checkpoint_sha256=v) for r, v in weights.items()}
        rows[role], counts[role] = coverage._transfer(task, report, raw, sources, quota._FITS, "quota_study")
        reports[role] = report
        evidence[role] = dict(metrics_sha256=digest, per_image_sha256=image_digest,
                              bank_sha256={m: row["bank_sha256"] for m, row in rows[role].items()},
                              labels_sha256=rows[role]["grid"]["labels_sha256"])
        for method, row in rows[role].items():
            result = report["results"][method + "_k72"]
            expected = set(_REPLAY) if task == "ade" and method in quota._HEADS else set()
            _require({k for k, field in _REPLAY.items() if field in row} == expected
                     and {k for k in _REPLAY if f"spatial_{k}_pct" in result} == expected,
                     f"{role}/{method}: wrong replay fields")

    task_fields = {"task", *coverage._TASKS["hr"], *coverage._TASKS["ade"]}
    shared = [{k: v for k, v in reports[r]["config"].items() if k not in task_fields} for r in _ORDER[:2]]
    _require(_canonical(shared[0]) == _canonical(shared[1]), "HR and ADE settings differ")
    for seq, merge in zip(_ORDER[:2], _ORDER[2:], strict=True):
        expected = dict(reports[seq]["config"], score_merge=True)
        _require(_canonical(reports[merge]["config"]) == _canonical(expected), f"{merge}: unpaired config")
        _require(_canonical(signatures[seq]) == _canonical(signatures[merge]), f"{merge}: NMS mismatch")
        for m in coverage._CONTROLS:
            _require(_canonical(rows[seq][m]) == _canonical(rows[merge][m]), f"{merge}/{m}: control mismatch")
            control = [{k: v for k, v in reports[role]["results"][m + "_k72"].items() if k != "knn_seconds"}
                       for role in (seq, merge)]
            _require(_canonical(control[0]) == _canonical(control[1]), f"{merge}/{m}: control scores differ")
        if seq == "seq_ade72":
            for m in quota._HEADS:
                _match(rows[merge][m], {k: rows[seq][m][k] for k in _PRE}, f"{m} pre-NMS")
    return reports, rows, counts, evidence, weights


def _check_quota(name, fields):
    """The pre-NMS union and final set intersect in unique minus dropped sites."""
    quota_hits, unique, retained = (fields[k] for k in ("quota_teacher", "quota_unique", "retained_teacher"))
    drops, added, final = (fields[k] for k in ("quota_dropped", "replacements", "teacher_overlap"))
    _require(all((fields[k] == 18).all() for k in _PICKS), f"{name}: expected 18 picks per map")
    _require(((unique >= 18) & (drops < unique) & (added == drops + 72 - unique)).all(),
             f"{name}: invalid drop/replacement budget")
    _require(((retained <= unique - drops) & (retained <= quota_hits) & (quota_hits - retained <= drops)
              & (retained <= final) & (final - retained <= added) & (quota_hits + final - retained <= 72)).all(),
             f"{name}: impossible retained teacher counts")


def _spatial(rows, results, scores, rates):
    totals = rows["grid"]["spatial_totals"]
    _require(len(totals) == 2000 and all(type(t) is int and (t == 0 or 3 <= t <= 37**2 // 3)
                                         for t in totals), "invalid ADE components")
    data = {m: dict(queries=r["spatial_totals"], correct=r["spatial_hits"]) for m, r in rows.items()}
    hits = ablation_stats._image_counts(data, arms=tuple(rows))
    # Keep the mask sampling frame fixed. Each resample has its own number of
    # crowded images and its own pooled component denominator.
    dense = hits[:, 0] >= 6
    _require(dense.any() and hits[:, 1:].max() <= 72, "invalid crowded sample or hit budget")
    crowded = hits * dense[:, None]
    for key, table in (("recall", hits), ("crowded", crowded)):
        for m, rate in coverage._rates(table, rows).items():
            rates[m][key] = rate

    slots = [72] * len(totals)
    data = {}
    for j, (m, row) in enumerate(rows.items(), 1):
        result = results[m + "_k72"]
        counts = dict(images=len(hits), eligible_images=sum(t > 0 for t in totals),
                      components=sum(totals), hits=int(hits[:, j].sum()), crowded_images=int(dense.sum()),
                      crowded_components=int(crowded[:, 0].sum()), crowded_hits=int(crowded[:, j].sum()))
        _match(result, {"spatial_" + k: v for k, v in counts.items()}, m)
        scores[m].update(counts)
        for key, scalar in (("recall", "recall"), ("crowded", "crowded_recall")):
            _close(result[f"spatial_{scalar}_pct"], 100 * float(rates[m][key][0]), m + " " + key)
        if m.endswith("_d2"):
            for field, scalar in _MAPS.items():
                values = row[field]
                _require(len(values) == len(slots) and all(type(x) in (int, float) and 0 <= x <= 1
                                                           for x in values), f"{m}: invalid {field}")
                _close(result[scalar], math.fsum(values) / len(values), m + " " + scalar)
                scores[m][scalar.removeprefix("spatial_")] = result[scalar]
        for key, field in (_SITES if m.endswith("_d2") else _COMMON_SITES).items():
            data[m, key] = dict(queries=slots, correct=row[field])
    table = ablation_stats._image_counts(data, arms=tuple(data))
    columns = dict(zip(data, table[:, 1:].T, strict=True))
    _require((columns["grid", "grid_overlap"] == 72).all()
             and (columns["lookwhere_nms", "teacher_overlap"] == 72).all()
             and torch.equal(columns["grid", "teacher_overlap"], columns["lookwhere_nms", "grid_overlap"]),
             "inconsistent teacher/grid intersections")
    for m in rows:
        if m == "lookwhere_nms" or m.endswith("_d2"):
            _require(not columns[m, "spacing_violation"].any(), f"{m}: D2 spacing violation")
        if m.endswith("_d2"):
            _check_quota(m, {k: columns[m, k] for k in _SITES})

    # One draw matrix for every head and both selectors. Conditional teacher
    # survival divides pooled retained hits by pooled quota hits, not by slots.
    pooled = ablation_stats._pooled_counts(table, coverage._SEED)
    sums = dict(zip(data, pooled[:, 1:].T, strict=True))
    for (m, key), values in sums.items():
        rates[m][key] = values / pooled[:, 0]
        _close(results[m + "_k72"][f"spatial_{key}_pct"], 100 * float(rates[m][key][0]), m + " " + key)
        scores[m][_SITES[key].removeprefix("spatial_")] = int(values[0])
    for m in rows:
        if m.endswith("_d2"):
            retained = sums[m, "retained_teacher"]
            for key, source in (("dropped_teacher", "quota_teacher"), ("replacement_teacher", "teacher_overlap")):
                values = sums[m, source] - retained
                rates[m][key] = values / pooled[:, 0]
                scores[m][key + "_hits"] = int(values[0])
            rates[m]["retention"] = retained / sums[m, "quota_teacher"]


def _contrast(reference, candidate, adjusted):
    delta = 100 * (candidate - reference)
    tail = .05 / (2 * _FAMILY)
    probs = [.025, .975] + ([tail, 1 - tail] if adjusted else [])
    low, high, *bounds = torch.quantile(delta[1:], delta.new_tensor(probs)).tolist()
    result = dict(reference_pct=100 * float(reference[0]), candidate_pct=100 * float(candidate[0]),
                  gain_pp=float(delta[0]), low_pp=low, high_pp=high)
    if adjusted:
        result.update(adjusted_low_pp=bounds[0], adjusted_high_pp=bounds[1])
    return result


def _decision(comparisons):
    primary = all(comparisons[m]["crowded"]["adjusted_low_pp"] > 0 for m in _FIXED)
    bounds = [comparisons[m][k]["adjusted_low_pp"] for m in _FIXED for k in _DOWNSTREAM]
    # A difference of two fractions can round a mathematical -0.50 just below the floor.
    safe = all(x >= _FLOOR or math.isclose(x, _FLOOR, rel_tol=0, abs_tol=1e-12) for x in bounds)
    return {"primary_pass": primary, "noninferiority_pass": safe, "pass": primary and safe}


def compare(root: Path) -> dict:
    """Reconstruct every paired interval from raw evidence under the four role directories."""
    reports, rows, counts, evidence, weights = _load(root)
    # Controls are byte-equivalent after canonicalization. Include them once
    # in the joint tables while keeping both sets of student predictions.
    merged = {"merge_" + m: m for m in quota._HEADS}
    names = (*_METHODS, *merged)
    rates, scores = {m: {} for m in names}, {m: {} for m in names}
    for task in ("hr", "ade"):
        seq, merge = counts[f"seq_{task}72"], counts[f"merge_{task}72"]
        table = torch.cat((seq, merge[:, 1 + len(coverage._CONTROLS):]), 1)
        for j, (m, rate) in enumerate(coverage._rates(table, names).items(), 1):
            rates[m][task + "_top1"] = rate
            scores[m][task + "_correct"] = int(table[:, j].sum())
            scores[m][task + "_queries"] = int(table[:, 0].sum())
    ade = rows["seq_ade72"] | {k: rows["merge_ade72"][m] for k, m in merged.items()}
    results = reports["seq_ade72"]["results"] | {
        k + "_k72": reports["merge_ade72"]["results"][m + "_k72"] for k, m in merged.items()}
    _spatial(ade, results, scores, rates)
    for m, rate in coverage._miou(ade, results).items():
        rates[m]["ade_miou"] = rate
    for m in names:
        for key, rate in rates[m].items():
            scores[m][key + "_pct"] = 100 * float(rate[0]) if torch.isfinite(rate[0]) else None
    comparisons = {}
    for candidate, m in merged.items():
        comparisons[m] = {}
        for key, ref in rates[m].items():
            alt = rates[candidate][key]
            if key == "retention" and not (torch.isfinite(ref).all() and torch.isfinite(alt).all()):
                comparisons[m][key] = None
                continue
            adjusted = m in _FIXED and key in ("crowded", *_DOWNSTREAM)
            comparisons[m][key] = _contrast(ref, alt, adjusted)
    return dict(order=list(_ORDER), evidence=evidence, weights_sha256=weights,
                checkpoint_sha256=reports[_ORDER[0]]["config"]["checkpoint_sha256"],
                bootstrap_draws=ablation_stats.BOOTSTRAP_DRAWS, bootstrap_seed=coverage._SEED,
                bootstrap_unit="image", interval_pct=95, adjustment="Bonferroni", family_size=_FAMILY,
                family_confidence_pct=95, adjusted_interval_pct=100 - 5 / _FAMILY,
                fixed_heads=list(_FIXED), primary="crowded", downstream=list(_DOWNSTREAM),
                noninferiority_floor_pp=_FLOOR, decision=_decision(comparisons), comparisons=comparisons,
                scores=dict(seq={m: scores[m] for m in _METHODS},
                            merge={**{m: scores[m] for m in coverage._CONTROLS},
                                   **{m: scores[k] for k, m in merged.items()}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.root), allow_nan=False, indent=2))
    except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
