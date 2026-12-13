"""Paired stopped minus standard task gradient at K=72, separately for each seed.

ROOT contains f42, t42, t43, f43, hr72 and ade72. Use --pr26 DIR to check
historical controls and --stdout to leave ROOT unchanged. Intervals condition
on these fitted heads and frozen banks. HR leave-one-out queries share keys.
"""

import argparse
import math
from pathlib import Path

import torch

if __package__:
    from . import ablation_stats, coverage_study_stats as coverage, knn, stage2_stats
    from .coverage_study_stats import _canonical, _close, _digest, _match, _require
else:
    import ablation_stats
    import coverage_study_stats as coverage
    import knn
    import stage2_stats
    from coverage_study_stats import _canonical, _close, _digest, _match, _require


_FITS = ("f42", "t42", "t43", "f43")
_ORDER = (*_FITS, "hr72", "ade72")
_HEADS = tuple(f"{r}_d2" for r in _FITS)
_METHODS = coverage._CONTROLS + _HEADS
_SEEDS = ("42", "43")
_DOWNSTREAM = ("hr_top1", "ade_top1", "ade_miou")
_FAMILY = len(_SEEDS) * (1 + len(_DOWNSTREAM))
_FLOOR = -0.50
_MAP_FIELDS = {
    "pairwise_jaccard": "mean_pairwise_jaccard",
    "peak_collision": "peak_collision_fraction",
    "normalized_entropy": "mean_normalized_entropy",
}


def _training(runs):
    """Both roles have the fixed CE + KL loss. Only the gate's backward path changes."""
    base = runs["f42"]["config"]
    _match(base, coverage._TRAIN, "f42")
    _require(not base.keys() & {
        "stop_task_gradient", "coverage_weight", "coverage_temperature", "coverage_assignment",
        "head_init", "initial_head_sha256", "resume_sha256", "final_grid", "compile", "native_nms",
    }, "expected a fresh fixed baseline with host NMS")
    jobs, sources = {}, {}
    for role in _FITS:
        run = runs[role]
        stage2_stats._validate(run, "fixed")
        seed = role[1:]
        expected = dict(base, seed=int(seed))
        if role.startswith("t"):
            expected["stop_task_gradient"] = True
        _require(_canonical(run["config"]) == _canonical(expected), f"{role}: unmatched training config")
        _match(run, dict(first_epoch=0, profile_after_training=True,
                         pairing=runs["f" + seed]["pairing"]), role)
        _digest(run["checkpoint_sha256"], role)
        pairing = run["pairing"]
        _digest(pairing["initial_trainable_sha256"], role + " initialization")
        orders = pairing["epoch_order_sha256"]
        _require(isinstance(orders, list) and len(orders) == 3, f"{role}: expected three epoch hashes")
        for order in orders:
            _digest(order, role + " sample order")
        ade = run["ade"]
        _match(ade, {k: runs["f42"]["ade"][k] for k in ("sha256", "totals", "nms_hits")}, role)
        total = sum(ade["totals"])
        _require(len(ade["totals"]) == 2000 and total > 0, f"{role}: incomplete ADE")
        for field, hits, n in (("val_top1", run["val_hits"], base["val_count"]),
                               ("ade_small_recall", ade["hits"], total),
                               ("nms_small_recall", ade["nms_hits"], total)):
            pct = 100 * sum(hits) / n
            _close(run["history"][-1][field + "_pct"], pct, role + " " + field)
            _close(run["final"]["final/" + field + "_pct"], pct, role + " final " + field)

        # PR26's timing helper uses an f-prefixed label for histories without coverage KL.
        jobs[role] = coverage._timing(f"fixed {role}", run)
        jobs[role].update(updates=base["steps_per_epoch"] * base["epochs"],
                          stop_task_gradient=role.startswith("t"))
        fields = ("seed", "foveas", "arm", "map_weight", "nms_distance", "transport",
                  "batch_bytes", "stop_task_gradient")
        sources[role] = {k: expected[k] for k in fields if k in expected}
        sources[role]["weights_sha256"] = run["checkpoint_sha256"]
    _require(len({job["checkpoint_sha256"] for job in jobs.values()}) == len(_FITS),
             "duplicate final checkpoints")
    return jobs, sources


def _prior(pr26, runs, rows):
    """Only the fixed fits and shared policies have historical comparators."""
    if pr26 is None:
        return {}
    checked = {}
    for role in ("f42", "f43"):
        old, checked[role] = coverage._read(pr26 / role / "metrics.json")
        _match(runs[role], {k: old[k] for k in ("config", "checkpoint_sha256", "pairing", "val_hits", "ade")},
               "PR26 " + role)
        for now, then in zip(runs[role]["history"], old["history"], strict=True):
            _match(now, {k: v for k, v in then.items() if not k.endswith(("_seconds", "_per_second"))},
                   "PR26 " + role + " epoch")
    for task, policies in rows.items():
        role = task + "72"
        report, checked[role] = coverage._read(pr26 / role / "metrics.json")
        _match(report["config"], dict(coverage_study=True, sparsity_study=True,
                                      methods=list(coverage._METHODS)), "PR26 " + role)
        old, _ = coverage._read(pr26 / role / "per_image.json", report["per_image_sha256"])
        for method in (*coverage._CONTROLS, "f42_d2", "f43_d2"):
            _require(_canonical(policies[method]) == _canonical(old[method + "_k72"]),
                     f"PR26 {task}/{method}: per-image data differ")
    return checked


def _transfer(task, report, raw, sources, checkpoint):
    cfg = report["config"]
    expected = dict(coverage._COMMON, **coverage._TASKS[task], task=task, budgets=[72], distances=[2],
                    methods=list(_METHODS), stage2=sources, checkpoint_sha256=checkpoint,
                    task_gradient_study=True, sparsity_study=True, profile_after_scoring=True,
                    native_nms=True, compile=True, native_knn=True, deterministic_knn=True, device="tpu",
                    neighbor_ties="lowest global bank ID", query_chunk_size=1024, bank_chunk_size=8192,
                    selector_dtype="float32", extractor="shared frozen LookWhere", workers=4,
                    score_threads=8, bootstrap_draws=20_000, bootstrap_analysis="offline")
    _match(cfg, expected, task)
    _require(not cfg.keys() & {"coverage_study", "quota_study", "merge_replay", "score_merge"},
             f"{task}: conflicting transfer mode")
    results = report["results"]
    _require(set(results) == set(raw) == {m + "_k72" for m in _METHODS}, f"{task}: wrong policies")
    rows = {m: raw[m + "_k72"] for m in _METHODS}
    counts = ablation_stats._image_counts(rows, arms=_METHODS)
    _require(len(counts) == cfg["images"] - cfg["train_count"], f"{task}: incomplete split")
    _require((counts[:, 0] == 1).all() if task == "hr" else (counts[:, 0] <= 10).all(),
             f"{task}: invalid query counts")
    total = int(counts[:, 0].sum())
    for j, (method, row) in enumerate(rows.items(), 1):
        result = results[method + "_k72"]
        _digest(row["bank_sha256"], method + " features")
        _digest(row["labels_sha256"], method + " labels")
        _match(row, dict(labels_sha256=rows["grid"]["labels_sha256"]), method)
        hits = int(counts[:, j].sum())
        _match(result, dict(queries=total, correct=hits), method)
        _close(result["top1_pct"], 100 * hits / total, method + " top1")
        if task == "ade":
            _match(row, dict(targets=rows["grid"]["targets"]), method)
            _match(result, dict(keys=results["grid_k72"]["keys"]), method)
            _require(type(result["keys"]) is int and 20 <= result["keys"] <= 202100, "invalid ADE keys")
        else:
            _require(len(row["labels"]) == total and all(type(x) is int and 0 <= x < 1000
                                                        for x in row["labels"]), method + " HR predictions")
    return rows, counts


def _spatial(rows, results, runs):
    # Reuse PR26's exact per-image replay against the four fits and the teacher.
    tables = coverage._spatial(rows, results, runs)
    hits = tables["recall"]
    crowded = hits[:, 0] >= 6
    _require(int(crowded.sum()) == 852 and int(hits[crowded, 0].sum()) == 9188,
             "expected 852 crowded images and 9,188 components")
    # PR26 resampled the crowded subset. Here every draw spans all 2,000 masks.
    tables["crowded"] = hits * crowded[:, None]
    diagnostics = {}
    for j, method in enumerate(_METHODS, 1):
        _match(results[method + "_k72"], dict(spatial_eligible_images=int((hits[:, 0] > 0).sum())), method)
        if method == "lookwhere_nms" or method in _HEADS:
            _require(not tables["spacing_violation"][:, j].any(), method + " D2 spacing violation")
        if method in _HEADS:
            diagnostic = diagnostics[method] = {}
            for field, scalar in _MAP_FIELDS.items():
                values = rows[method]["spatial_" + field]
                _require(len(values) == len(hits) and all(type(v) in (int, float) and 0 <= v <= 1
                                                        for v in values), f"{method}: invalid {field}")
                if field == "peak_collision":
                    _require(all(v in (0, 1) for v in values), method + " invalid collision indicator")
                value = math.fsum(values) / len(hits)
                _close(results[method + "_k72"]["spatial_" + scalar], value, method + " " + scalar)
                diagnostic[scalar] = value
    return tables, diagnostics


def _cpu_check(task, row, result, method):
    """Validate the untimed matched-bank sensitivity pass, outside the decision family."""
    labels, correct = row["cpu_labels"], row["cpu_correct"]
    classes = 1000 if task == "hr" else 150
    _require(len(labels) == result["queries"] and all(type(y) is int and 0 <= y < classes for y in labels),
             method + " invalid CPU predictions")
    _require(len(correct) == len(row["queries"]) and all(type(h) is int and 0 <= h <= n
             for h, n in zip(correct, row["queries"], strict=True)), method + " invalid CPU counts")
    changed = sum(a != b for a, b in zip(labels, row["labels"], strict=True))
    _match(result, dict(cpu_changed=changed, cpu_correct=sum(correct)), method)
    _close(result["cpu_top1_pct"], 100 * sum(correct) / len(labels), method + " CPU accuracy")
    if task == "hr":
        _require(all(a != b or h == k for a, b, h, k in
                     zip(labels, row["labels"], correct, row["correct"], strict=True)),
                 method + " inconsistent HR correctness")
    else:
        truth = torch.tensor(row["targets"])
        valid = truth != -1
        pred = torch.tensor(labels)
        hits = torch.zeros_like(valid)
        hits[valid] = pred == truth[valid]
        _require(hits.sum(1).tolist() == correct, method + " inconsistent CPU ADE labels")
        confusion = knn.confusion_matrix(pred, truth[valid], num_classes=150)
        _close(result["cpu_sample_miou_pct"], 100 * float(knn.mean_iou(confusion)), method + " CPU mIoU", 2e-5)
    return {k: v for k, v in result.items() if k.startswith("cpu_")}


def _decision(pairs):
    """Apply all eight simultaneous bounds. An exactly -0.50 pp lower bound qualifies."""
    by_seed = {}
    for seed in _SEEDS:
        pair = pairs[f"t{seed}_d2-vs-f{seed}_d2"]
        lows = {k: pair[k]["adjusted_low_pp"] for k in ("crowded", *_DOWNSTREAM)}
        safe = all(lows[k] >= _FLOOR or math.isclose(lows[k], _FLOOR, abs_tol=1e-12, rel_tol=0)
                   for k in _DOWNSTREAM)
        by_seed[seed] = dict(adjusted_low_pp=lows, primary_pass=lows["crowded"] > 0, noninferiority_pass=safe)
    primary = all(d["primary_pass"] for d in by_seed.values())
    safe = all(d["noninferiority_pass"] for d in by_seed.values())
    return {"primary_pass": primary, "noninferiority_pass": safe, "pass": primary and safe,
            "noninferiority_floor_pp": _FLOOR, "by_seed": by_seed}


def _comparisons(rates, jobs, val):
    training, transfer = {}, {}
    tail = .05 / (2 * _FAMILY)
    for seed in _SEEDS:
        ref, alt = "f" + seed, "t" + seed
        training[seed] = dict(
            reference=ref, candidate=alt, top1=coverage._contrast(val, alt, ref),
            speedup_pct=100 * (jobs[ref]["train_seconds"] / jobs[alt]["train_seconds"] - 1),
            warm_speedup_pct=100 * (jobs[ref]["warm_seconds"] / jobs[alt]["warm_seconds"] - 1),
        )
        f, t = ref + "_d2", alt + "_d2"
        pair = transfer[f"{t}-vs-{f}"] = {}
        for metric, draws in rates.items():
            interval = pair[metric] = coverage._contrast(draws, t, f)
            if metric in ("crowded", *_DOWNSTREAM):
                # Row zero is the full sample and never contributes to an interval.
                gains = 100 * (draws[t][1:] - draws[f][1:])
                low, high = torch.quantile(gains, gains.new_tensor([tail, 1 - tail])).tolist()
                interval.update(adjusted_low_pp=low, adjusted_high_pp=high)
    return training, transfer


def compare(root: Path, *, pr26: Path | None = None) -> dict:
    """Recompute all endpoints from the six reports and two per-image files."""
    runs, hashes, rows, counts = {}, {}, {}, {}
    for role in _ORDER:
        runs[role], hashes[role] = coverage._read(root / role / "metrics.json")
    evidence = coverage._evidence(root, runs, hashes, trained=_FITS)
    _require(evidence["status_verified"], "missing trial statuses")
    _require(set(evidence["matched_manifests"]) == {"inputs.sha256", "outputs.sha256"},
             "missing training manifest")
    jobs, sources = _training(runs)
    base = runs["f42"]["config"]
    evidence.update(checkpoint_sha256=base["checkpoint_sha256"], head_sha256=base["head_sha256"],
                    train_sha256=base["train_sha256"], val_sha256=base["val_sha256"],
                    ade_sha256=runs["f42"]["ade"]["sha256"],
                    pairing={s: runs["f" + s]["pairing"] for s in _SEEDS})
    for task in ("hr", "ade"):
        role = task + "72"
        report = runs[role]
        _digest(report["per_image_sha256"], role)
        raw, _ = coverage._read(root / role / "per_image.json", report["per_image_sha256"])
        rows[task], counts[task] = _transfer(task, report, raw, sources, base["checkpoint_sha256"])
        evidence[role] = dict(labels_sha256=rows[task]["grid"]["labels_sha256"],
                              bank_sha256={m: r["bank_sha256"] for m, r in rows[task].items()})
    prior = _prior(pr26, runs, rows)
    results = runs["ade72"]["results"]
    tables, maps = _spatial(rows["ade"], results, runs)
    val = ablation_stats._image_counts({
        role: dict(correct=runs[role]["val_hits"], queries=[1] * base["val_count"]) for role in _FITS
    }, arms=_FITS)
    val_rates = coverage._rates(val, _FITS)
    rates = {k: coverage._rates(table, _METHODS) for k, table in tables.items()}
    rates.update(hr_top1=coverage._rates(counts["hr"], _METHODS),
                 ade_top1=coverage._rates(counts["ade"], _METHODS),
                 ade_miou=coverage._miou(rows["ade"], results))
    scores, cpu = {}, {}
    for j, method in enumerate(_METHODS, 1):
        score = scores[method] = {k + "_pct": 100 * float(v[method][0]) for k, v in rates.items()}
        score.update(hits=int(tables["recall"][:, j].sum()), crowded_hits=int(tables["crowded"][:, j].sum()),
                     hr_correct=int(counts["hr"][:, j].sum()), ade_correct=int(counts["ade"][:, j].sum()),
                     **maps.get(method, {}))
        cpu[method] = {task: _cpu_check(task, rows[task][method], runs[task + "72"]["results"][method + "_k72"],
                                       method) for task in ("hr", "ade")}
    training, pairs = _comparisons(rates, jobs, val_rates)
    return dict(
        order=list(_ORDER), metrics_sha256=hashes, evidence=evidence, prior_metrics_sha256=prior,
        per_image_sha256={r: runs[r]["per_image_sha256"] for r in ("hr72", "ade72")},
        bootstrap=dict(unit="image", draws=ablation_stats.BOOTSTRAP_DRAWS, seed=coverage._SEED,
                       method="paired percentile", direction="stopped minus standard", interval_pct=95,
                       primary="crowded", crowded_min_components=6, downstream=list(_DOWNSTREAM),
                       adjustment="Bonferroni", family_size=_FAMILY, family_confidence_pct=95,
                       adjusted_interval_pct=100 - 5 / _FAMILY),
        training=dict(jobs=jobs, comparisons=training),
        transfer=dict(comparisons=pairs, scores=scores, cpu_sensitivity=cpu,
                      hr_queries=int(counts["hr"][:, 0].sum()), ade_queries=int(counts["ade"][:, 0].sum()),
                      ade_keys=results["grid_k72"]["keys"], images=len(tables["recall"]),
                      eligible_images=results["grid_k72"]["spatial_eligible_images"],
                      components=int(tables["recall"][:, 0].sum()),
                      crowded_images=int((tables["crowded"][:, 0] > 0).sum()),
                      crowded_components=int(tables["crowded"][:, 0].sum())),
        decision=_decision(pairs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr26", type=Path, help="verify exact fixed training and frozen control replay")
    coverage._run_cli(parser, compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
