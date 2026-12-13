"""Offline fixed-grid coverage study. ROOT contains four fits and hr72/ade72.

Compare coverage minus baseline within each training seed. The primary endpoint
is pooled recall on images with at least six eligible components. Pointwise
intervals condition on the fitted heads and frozen banks. HR neighbors can be
shared. Sampled ADE mIoU measures only the evaluated positions.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import torch
from scipy.sparse import csr_matrix

if __package__:
    from . import ablation_stats, stage2_stats
    from .stage2_transfer_stats import _COMMON, _TASKS
    from .transport_stats import _canonical, _digest, _positive
else:
    import ablation_stats
    import stage2_stats
    from stage2_transfer_stats import _COMMON, _TASKS
    from transport_stats import _canonical, _digest, _positive


_FITS = ("f42", "c42", "c43", "f43")
_CONTROLS = ("lookwhere", "lookwhere_nms", "grid")
_HEADS = tuple(f"{role}_d2" for role in _FITS)
_METHODS = _CONTROLS + _HEADS
_COVERAGE = dict(coverage_weight=0.1, coverage_temperature=0.25)
_ASSIGNMENTS = {"q": "rank", "s": "spatial"}
_TRAIN = dict(arm="fixed", epochs=3, train_count=9469, val_count=3925, steps_per_epoch=148,
              draws_per_epoch=9472, batch_size=16, world_size=4, device="tpu", workers=4, lr=3e-5,
              weight_decay=0.01, map_weight=1.0, foveas=4, grid=37, nms_distance=2, k=72,
              transport="fp32", batch_bytes=16 * 3 * 518**2 * 4)
_SEED = 42


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _match(actual, expected, where):
    for key, value in expected.items():
        _require(key in actual and _canonical(actual[key]) == _canonical(value), f"{where}: mismatched {key}")


def _close(actual, expected, where, tol=1e-8):
    _require(type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=tol),
             f"inconsistent {where}")


def _read(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _require(expected is None or expected == digest, f"{path.name}: SHA-256 mismatch")
    return json.loads(raw), digest


def _arm(config, role):
    _match(config, dict(seed=int(role[1:]), transport="fp32", batch_bytes=_TRAIN["batch_bytes"]), role)
    if role[0] in _ASSIGNMENTS:
        _match(config, dict(coverage_assignment=_ASSIGNMENTS[role[0]]), role)
    else:
        _require("coverage_assignment" not in config, f"{role}: unexpected coverage_assignment")
    if not role.startswith("f"):
        _match(config, _COVERAGE, role)
    else:
        _require(not config.keys() & _COVERAGE.keys(), f"{role}: coverage fields on baseline")


def _timing(role, run):
    history = run["history"]
    draws = _TRAIN["draws_per_epoch"]
    warm_draws = draws - 3 * _TRAIN["batch_size"] * _TRAIN["world_size"]
    enabled = not role.startswith("f")
    diagnostics = ("grad_norm", "ce", "kl") + (("coverage_kl",) if enabled else ())
    seconds = warm = 0.0
    for i, row in enumerate(history, 1):
        _match(row, dict(epoch=i, resolution=37), role)
        full, start, steady, _ = [_positive(row[k], f"{role} {k}") for k in
                                  ("train_seconds", "first_batch_seconds", "warm_seconds", "eval_seconds")]
        _require(max(start, steady) <= full, f"{role}: invalid timing windows")
        _close(row["draws_per_second"], draws / full, f"{role} epoch rate")
        _close(row["warm_draws_per_second"], warm_draws / steady, f"{role} warm rate")
        _require(("coverage_kl" in row) == enabled, f"{role}: unexpected coverage_kl history")
        for key in diagnostics:
            _require(type(row[key]) in (float, int) and math.isfinite(row[key]) and row[key] >= -1e-6,
                     f"{role}: invalid {key}")
        seconds += full
        warm += steady
    # Each epoch uses its slowest rank. The warm window skips three global batches per epoch.
    draws *= len(history)
    warm_draws *= len(history)
    _close(run["final"]["final/train_seconds"], seconds, role + " training time")
    _close(run["final"]["final/draws_per_second"], draws / seconds, role + " training rate")
    return dict(draws=draws, warm_draws=warm_draws, train_seconds=seconds, warm_seconds=warm,
                draws_per_second=draws / seconds, warm_draws_per_second=warm_draws / warm,
                checkpoint_sha256=run["checkpoint_sha256"], history=history)


def _training(runs, fits=_FITS):
    jobs = {}
    reference = {k: v for k, v in runs["f42"]["config"].items() if k != "seed"}
    for role in fits:
        run = runs[role]
        stage2_stats._validate(run, "fixed")
        cfg, ade, pair = run["config"], run["ade"], run["pairing"]
        _arm(cfg, role)
        _match(cfg, _TRAIN, role)
        _match(run, dict(first_epoch=0, profile_after_training=True), role)
        _require(not cfg.get("native_nms") and not cfg.get("compile")
                 and not {"resume_sha256", "final_grid", "head_init", "initial_head_sha256"} & cfg.keys(),
                 f"{role}: expected fresh host NMS training with the shared head")
        _digest(run["checkpoint_sha256"], role)
        _digest(pair["initial_trainable_sha256"], role + " initialization")
        orders = pair["epoch_order_sha256"]
        _require(isinstance(orders, list) and len(orders) == 3, f"{role}: expected three epoch hashes")
        for digest in orders:
            _digest(digest, role + " epoch order")
        _match(run, dict(pairing=runs["f" + role[1:]]["pairing"]), role)
        common = {k: v for k, v in cfg.items() if k not in (*_COVERAGE, "coverage_assignment", "seed")}
        _require(_canonical(common) == _canonical(reference), f"{role}: training configs differ")
        _match(ade, {k: runs["f42"]["ade"][k] for k in ("sha256", "totals", "nms_hits")}, role)
        _require(len(ade["totals"]) == 2000 and sum(ade["totals"]) > 0, f"{role}: incomplete ADE")
        for name, hits, total in (("val_top1", run["val_hits"], cfg["val_count"]),
                                  ("ade_small_recall", ade["hits"], sum(ade["totals"])),
                                  ("nms_small_recall", ade["nms_hits"], sum(ade["totals"]))):
            pct = 100 * sum(hits) / total
            _close(run["history"][-1][name + "_pct"], pct, role + " " + name)
            _close(run["final"]["final/" + name + "_pct"], pct, role + " final " + name)
        jobs[role] = _timing(role, run)
    _require(len({job["checkpoint_sha256"] for job in jobs.values()}) == len(fits), "duplicate final checkpoints")
    return jobs


def _transfer(task, report, raw, runs, fits=_FITS, study="coverage_study"):
    cfg = report["config"]
    methods = _CONTROLS + tuple(f"{r}_d2" for r in fits)
    expected = dict(_COMMON, **_TASKS[task], task=task, budgets=[72], distances=[2], methods=list(methods),
                    native_nms=True, compile=True, native_knn=True, deterministic_knn=True, device="tpu",
                    neighbor_ties="lowest global bank ID", query_chunk_size=1024, bank_chunk_size=8192,
                    selector_dtype="float32", extractor="shared frozen LookWhere", workers=4, score_threads=8,
                    sparsity_study=True, profile_after_scoring=True,
                    bootstrap_draws=20_000, bootstrap_analysis="offline",
                    checkpoint_sha256=runs["f42"]["config"]["checkpoint_sha256"])
    expected[study] = True
    _match(cfg, expected, task)
    _require(cfg.keys() & {"coverage_study", "quota_study"} == {study}, f"{task}: conflicting study flags")
    _require(set(cfg["stage2"]) == set(fits), f"{task}: wrong head set")
    for role in fits:
        source = cfg["stage2"][role]
        _arm(source, role)
        _match(source, dict(arm="fixed", foveas=4, map_weight=1.0, nms_distance=2,
                            weights_sha256=runs[role]["checkpoint_sha256"]), task + "/" + role)
    keys = {m + "_k72" for m in methods}
    _require(set(raw) == set(report["results"]) == keys, f"{task}: wrong policy set")
    rows = {m: raw[m + "_k72"] for m in methods}
    counts = ablation_stats._image_counts(rows, arms=methods)
    _require(len(counts) == cfg["images"] - cfg["train_count"], f"{task}: incomplete split")
    _require((counts[:, 0] == 1).all() if task == "hr" else (counts[:, 0] <= 10).all(),
             f"{task}: invalid queries")
    total = int(counts[:, 0].sum())
    for j, (method, row) in enumerate(rows.items(), 1):
        _digest(row["bank_sha256"], method)
        _digest(row["labels_sha256"], method)
        _match(row, dict(labels_sha256=rows["grid"]["labels_sha256"]), method)
        result = report["results"][method + "_k72"]
        hits = int(counts[:, j].sum())
        _match(result, dict(correct=hits, queries=total), method)
        _close(result["top1_pct"], 100 * hits / total, method + " top1")
        if task == "ade":
            _match(row, dict(targets=rows["grid"]["targets"]), method)
            _match(result, dict(keys=report["results"]["grid_k72"]["keys"]), method)
            _require(type(result["keys"]) is int and 20 <= result["keys"] <= 202100, "invalid ADE bank size")
        else:
            labels = row["labels"]
            _require(isinstance(labels, list) and len(labels) == total and all(
                type(x) is int and 0 <= x < 1000 for x in labels), method + " invalid HR predictions")
    return rows, counts


def _spatial(rows, results, runs):
    """Verify that the separate spatial pass reproduces the final training evaluations."""
    totals = runs["f42"]["ade"]["totals"]
    _require(all(type(t) is int and (t == 0 or 3 <= t <= 37**2 // 3) for t in totals), "invalid components")
    expected = {name: runs[name.removesuffix("_d2")]["ade"]["hits"] for name in rows if name.endswith("_d2")}
    expected["lookwhere_nms"] = runs["f42"]["ade"]["nms_hits"]
    for method, row in rows.items():
        _match(row, dict(spatial_totals=totals), method)
        if method in expected:
            _match(row, dict(spatial_hits=expected[method]), method + " training replay")

    def counts(field, den):
        data = {m: dict(queries=den, correct=r["spatial_" + field]) for m, r in rows.items()}
        return ablation_stats._image_counts(data, arms=tuple(rows))

    hits = counts("hits", totals)
    crowded = hits[hits[:, 0] >= 6]
    _require(len(crowded) and hits[:, 1:].max() <= 72, "invalid crowded sample or hit budget")
    tables = dict(recall=hits, crowded=crowded, teacher_overlap=counts("teacher_overlap", [72] * len(hits)),
                  grid_overlap=counts("grid_overlap", [72] * len(hits)),
                  spacing_violation=counts("spacing_violations", [72] * len(hits)))
    _require((tables["teacher_overlap"][:, 2] == 72).all() and (tables["grid_overlap"][:, 3] == 72).all()
             and torch.equal(tables["grid_overlap"][:, 2], tables["teacher_overlap"][:, 3]),
             "inconsistent teacher/grid intersections")
    for j, name in enumerate(rows, 1):
        result = results[name + "_k72"]
        _match(result, dict(spatial_images=len(hits), spatial_components=sum(totals),
                            spatial_hits=int(hits[:, j].sum()), spatial_crowded_images=len(crowded),
                            spatial_crowded_components=int(crowded[:, 0].sum()),
                            spatial_crowded_hits=int(crowded[:, j].sum())), name)
        for key, table in tables.items():
            metric = "crowded_recall" if key == "crowded" else key
            _close(result[f"spatial_{metric}_pct"], float(100 * table[:, j].sum() / table[:, 0].sum()), name + key)
    return tables


def _miou(rows, results):
    """Compute per-image intersections/unions once, pooling before division in every draw."""
    targets = torch.tensor(rows["grid"]["targets"], device="cpu")
    _require(targets.dtype == torch.long and targets.shape == (2000, 10)
             and targets.min() >= -1 and targets.max() < 150, "invalid sampled ADE targets")
    valid = targets != -1
    image, truth = torch.where(valid)[0], targets[valid]
    _require(valid.any() and valid.sum(1).tolist() == rows["grid"]["queries"], "ADE query mask differs from targets")
    n = len(targets)

    def counts(ids):
        return torch.bincount(ids, minlength=150 * n).view(n, 150)

    true = counts(150 * image + truth)
    columns = []
    for method, row in rows.items():
        pred = torch.tensor(row["labels"], device="cpu")
        _require(pred.dtype == torch.long and pred.shape == truth.shape and pred.min() >= 0 and pred.max() < 150,
                 method + " invalid ADE predictions")
        right = pred == truth
        overlap = counts((150 * image + truth)[right])
        _require(overlap.sum(1).tolist() == row["correct"], method + " inconsistent ADE labels")
        columns.extend((overlap, true + counts(150 * image + pred) - overlap))

    # At most ten sampled sites per mask. Sparse multiplication avoids retaining
    # a draws x methods x classes tensor or repeating the bootstrap per pair.
    matrix = csr_matrix(torch.cat(columns, 1).double().numpy().T)
    rng = torch.Generator(device="cpu").manual_seed(_SEED)
    scores = torch.empty(ablation_stats.BOOTSTRAP_DRAWS + 1, len(rows), dtype=torch.double)
    filled = 0
    while filled < len(scores):
        if filled:
            indices = torch.randint(n, (min(128, len(scores) - filled), n), generator=rng)
            weights = torch.zeros(len(indices), n, dtype=torch.double)
            weights.scatter_add_(1, indices, torch.ones_like(weights))
        else:
            weights = torch.ones(1, n, dtype=torch.double)
        sums = torch.from_numpy(matrix @ weights.numpy().T).T.reshape(len(weights), len(rows), 2, 150)
        intersection, union = sums.unbind(2)
        values = (intersection / union.clamp_min(1)).sum(2) / (union > 0).sum(2)
        values = values[torch.isfinite(values).all(1)]  # Redraw all-void samples.
        scores[filled:filled + len(values)] = values
        filled += len(values)
    for method, point in zip(rows, scores[0], strict=True):
        _close(results[method + "_k72"]["sample_miou_pct"], 100 * float(point), method + " mIoU", 2e-5)
    return dict(zip(rows, scores.T, strict=True))


def _rates(table, methods):
    sums = ablation_stats._pooled_counts(table, _SEED)
    return dict(zip(methods, (sums[:, 1:] / sums[:, :1]).T, strict=True))


def _contrast(rates, candidate, reference):
    a, b = rates[reference], rates[candidate]
    delta = 100 * (b - a)
    low, high = torch.quantile(delta[1:], delta.new_tensor([.025, .975])).tolist()
    return dict(reference_pct=100 * float(a[0]), candidate_pct=100 * float(b[0]),
                gain_pp=float(delta[0]), low_pp=low, high_pp=high)


def _priors(pr24, pr25, runs, rows):
    checked = {}
    if pr24:
        for role in ("f42", "f43"):
            old, digest = _read(pr24 / role / "metrics.json")
            _match(runs[role], {k: old[k] for k in ("config", "checkpoint_sha256", "pairing", "val_hits", "ade")},
                   "PR24 " + role)
            for now, prior in zip(runs[role]["history"], old["history"], strict=True):
                _match(now, {k: v for k, v in prior.items() if not k.endswith(("_seconds", "_per_second"))},
                       "PR24 " + role + " epoch")
            checked[role] = digest
    if pr25:
        for task, policies in rows.items():
            folder = pr25 / (task + "72")
            report, digest = _read(folder / "metrics.json")
            old, _ = _read(folder / "per_image.json", report["per_image_sha256"])
            for method in (*_CONTROLS, "f42_d2", "f43_d2"):
                _match(policies[method], old[method + "_k72"], f"PR25 {task}/{method}")
            checked[folder.name] = digest
    return checked


def _evidence(root, runs, hashes, trained=_FITS, reused=()):
    """Validate launcher evidence when present. A metrics-only copy cannot verify process exit."""
    status = [root / (role + ".status") for role in (*trained, "hr72", "ade72")]
    if any(p.exists() for p in status):
        _require(all(p.is_file() and p.read_text().strip() == "0" for p in status), "incomplete or failed trial")
    cleanup = []
    for role in ("hr72", "ade72"):
        path = root / (role + ".log")
        if path.is_file():
            pattern = rb"Completed (?:sparsity|coverage|quota) cleanup rank=(\d+)"
            with path.open("rb") as stream:
                ranks = {int(rank) for line in stream for rank in re.findall(pattern, line)}
            _require(ranks == set(range(4)), role + " missing rank cleanup")
            cleanup.append(role)
    cfg = runs["f42"]["config"]
    inputs = {"lookwhere/lookwhere_dinov2.pt": cfg["checkpoint_sha256"],
              "lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt": cfg["head_sha256"]}

    def manifest(roles):
        files = {f"{r}/metrics.json": hashes[r] for r in roles}
        files.update({f"{r}/weights.pt": runs[r]["checkpoint_sha256"] for r in roles})
        return files

    manifests = {"inputs.sha256": inputs}
    if reused:
        manifests["prior.sha256"] = manifest(reused)
    manifests["outputs.sha256"] = manifest(trained)
    matched = []
    for name, expected in manifests.items():
        path = root / name
        if not path.is_file():
            continue
        lines = path.read_text().splitlines()
        _require(len(lines) == len(expected) and {p: h for h, p in map(str.split, lines)} == expected,
                 f"mismatched {name} training manifest")
        matched.append(name)
    return dict(status_verified=all(p.is_file() for p in status), cleanup_verified=cleanup,
                matched_manifests=matched)


@dataclass
class _Study:
    order: list
    runs: dict
    hashes: dict
    evidence: dict
    jobs: dict
    rows: dict
    counts: dict
    tables: dict


def _load(root, *, trained=_FITS, reused=(), study="coverage_study"):
    """Reused fits supply metrics and checkpoint hashes but have no local launch records."""
    order = [*trained, "hr72", "ade72"]
    fits = (*reused, *trained)
    runs, hashes, rows, counts = {}, {}, {}, {}
    for role in (*reused, *order):
        runs[role], hashes[role] = _read(root / role / "metrics.json")
    evidence = _evidence(root, runs, hashes, trained, reused)
    jobs = _training(runs, fits)
    for task in ("hr", "ade"):
        report = runs[task + "72"]
        _digest(report["per_image_sha256"], task + " per-image data")
        data, _ = _read(root / (task + "72") / "per_image.json", report["per_image_sha256"])
        rows[task], counts[task] = _transfer(task, report, data, runs, fits, study)
    _match(runs["hr72"]["config"], dict(stage2=runs["ade72"]["config"]["stage2"]), "HR/ADE")
    tables = _spatial(rows["ade"], runs["ade72"]["results"], runs)
    return _Study(order, runs, hashes, evidence, jobs, rows, counts, tables)


def _report(group, contrasts, prior):
    runs, jobs, rows = group.runs, group.jobs, group.rows
    fits, methods = tuple(jobs), tuple(rows["ade"])
    tables, counts = group.tables, group.counts
    val = ablation_stats._image_counts({
        r: dict(queries=[1] * _TRAIN["val_count"], correct=runs[r]["val_hits"]) for r in fits
    }, arms=fits)
    top1 = _rates(val, fits)
    metrics = {m: _rates(table, methods) for m, table in tables.items()}
    metrics.update(hr_top1=_rates(counts["hr"], methods), ade_top1=_rates(counts["ade"], methods),
                   ade_miou=_miou(rows["ade"], runs["ade72"]["results"]))
    comparisons = [(f"{c}_d2", f"{f}_d2") for c, f in contrasts.values()]
    comparisons.extend((f"{role}_d2", control) for role in fits for control in _CONTROLS)
    pairs = {f"{c}-vs-{f}": {m: _contrast(scores, c, f) for m, scores in metrics.items()} for c, f in comparisons}
    training = {}
    for key, (c, f) in contrasts.items():
        spatial = pairs[f"{c}_d2-vs-{f}_d2"]
        training[key] = dict(reference=f, candidate=c, top1=_contrast(top1, c, f),
                             recall=spatial["recall"], crowded=spatial["crowded"],
                             speedup_pct=100 * (jobs[f]["train_seconds"] / jobs[c]["train_seconds"] - 1),
                             warm_speedup_pct=100 * (jobs[f]["warm_seconds"] / jobs[c]["warm_seconds"] - 1))
    return dict(order=group.order, metrics_sha256=group.hashes, evidence=group.evidence, prior_metrics_sha256=prior,
                per_image_sha256={r: runs[r]["per_image_sha256"] for r in ("hr72", "ade72")},
                bootstrap=dict(unit="image", draws=ablation_stats.BOOTSTRAP_DRAWS, seed=_SEED, interval_pct=95,
                               method="pointwise paired percentile", direction="candidate minus reference",
                               primary="crowded", crowded_min_components=6),
                training=dict(jobs=jobs, comparisons=training),
                transfer=dict(comparisons=pairs, images=len(tables["recall"]), crowded_images=len(tables["crowded"]),
                              components=int(tables["recall"][:, 0].sum()),
                              crowded_components=int(tables["crowded"][:, 0].sum())))


def compare(root: Path, *, pr24=None, pr25=None) -> dict:
    """Read a single six-job group. Historical controls require explicit paths."""
    group = _load(root)
    prior = _priors(pr24, pr25, group.runs, group.rows)
    return _report(group, {s: ("c" + s, "f" + s) for s in ("42", "43")}, prior)


def _run_cli(parser, analyze):
    parser.add_argument("root", type=Path)
    parser.add_argument("--stdout", action="store_true", help="Print JSON without writing any files")
    args = parser.parse_args()
    try:
        report = analyze(**{k: v for k, v in vars(args).items() if k != "stdout"})
        raw = json.dumps(report, allow_nan=False, indent=2) + "\n"
        if args.stdout:
            print(raw, end="")
            return
        with tempfile.NamedTemporaryFile(mode="w", dir=args.root, delete_on_close=False) as tmp:
            tmp.write(raw)
            tmp.close()
            Path(tmp.name).replace(args.root / "comparison.json")
    except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr24", type=Path, help="Verify exact fixed training controls")
    parser.add_argument("--pr25", type=Path, help="Verify matching frozen controls and fixed heads")
    _run_cli(parser, compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
