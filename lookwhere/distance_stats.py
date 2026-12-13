"""Paired training-distance and inference-distance study at K=72.

Analyze a complete ten-job group. Only four contrasts per seed enter the
family. Intervals condition on these fitted heads, predictions and banks.
Use --pr31 DIR to check the fresh D2 fits and frozen control rows separately.
"""

import argparse
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, vstack
import torch

if __package__:
    from . import ablation_stats, coverage_study_stats as coverage, distance_protocol as protocol
    from . import distillation_stats as prior, stage2_stats, task_gradient_stats as gradient
    from .coverage_study_stats import _canonical, _close, _digest, _match, _positive, _read, _require
else:
    import ablation_stats
    import coverage_study_stats as coverage
    import distance_protocol as protocol
    import distillation_stats as prior
    import stage2_stats
    import task_gradient_stats as gradient
    from coverage_study_stats import _canonical, _close, _digest, _match, _positive, _read, _require


_FITS = protocol.TRAIN_ROLES
_TRANSFERS = protocol.TRANSFER_ROLES
_ORDER = _FITS + _TRANSFERS
_CONTROLS = (*coverage._CONTROLS, "lookwhere_d3")
_DISTANCES = protocol.DISTANCES
_CELLS = {f"{role}_d{d}": (role, d) for seed in protocol.SEEDS
          for role in protocol.roles(seed) for d in _DISTANCES}
_METHODS = (*_CONTROLS, *_CELLS)
_PRIMARY = ((1, 2), (3, 2), (1, 1), (3, 3))
_ENDPOINTS = prior._ENDPOINTS
_FAMILY = len(_PRIMARY) * len(protocol.SEEDS) * len(_ENDPOINTS)


def _load(root):
    runs, hashes, outputs = {}, {}, []
    for role in _ORDER:
        status = root / (role + ".status")
        _require(status.is_file() and status.read_text().strip() == "0", role + ": missing or failed trial")
        runs[role], hashes[role] = _read(root / role / "metrics.json")
        # The portable resampling bundle can omit the launcher's individual job receipts.
        receipt = root / (role + ".sha256")
        if receipt.is_file():
            lines = receipt.read_text().splitlines()
            sealed = {name: digest for digest, name in map(str.split, lines)}
            expected = {status.name: sha256(status.read_bytes()).hexdigest(), f"{role}/metrics.json": hashes[role]}
            if role in _FITS:
                expected[f"{role}/weights.pt"] = runs[role]["checkpoint_sha256"]
            else:
                expected[f"{role}/per_image.json"] = runs[role]["per_image_sha256"]
            _require(len(sealed) == len(lines) and expected.items() <= sealed.items(), role + ": wrong receipt")
        if role in _FITS:
            outputs.extend([(runs[role]["checkpoint_sha256"], f"{role}/weights.pt"),
                            (hashes[role], f"{role}/metrics.json")])
    base = runs["t242"]["config"]
    inputs = [(base["checkpoint_sha256"], "lookwhere/lookwhere_dinov2.pt"),
              (base["head_sha256"], "lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt")]
    manifests = {"inputs.sha256": inputs, "outputs.sha256": outputs}
    for name, expected in manifests.items():
        lines = (root / name).read_text().splitlines()
        _require([tuple(line.split()) for line in lines] == expected, f"mismatched ordered {name}")
    evidence = dict(status_verified=True, matched_manifests=list(manifests),
                    pairing={str(s): runs[f"t2{s}"]["pairing"] for s in protocol.SEEDS},
                    ade_sha256=runs["t242"]["ade"]["sha256"], **{k: base[k] for k in stage2_stats._HASHES})
    return runs, hashes, evidence


def _training(runs):
    """Hold everything except seed and training distance fixed. Teacher evaluation always uses D2."""
    base = runs["t242"]["config"]
    _match(base, coverage._TRAIN, "t242")
    _require(base.keys() <= coverage._TRAIN.keys() | set(stage2_stats._HASHES) | {"seed", "classes"},
             "expected a fresh fixed FP32 baseline with host NMS")
    common = runs["t242"]["ade"]
    _require(common["sha256"] == "84f597dd7a395059428dc65fe0a5f89cef1858b26f7d71118aa8ba9743a1630b",
             "unexpected sorted ADE validation split")
    totals = common["totals"]
    _require(len(totals) == 2000 and all(type(n) is int and (n == 0 or 3 <= n <= 37**2 // 3)
                                       for n in totals) and sum(totals) == 11227, "invalid ADE components")
    jobs, sources = {}, {}
    for role in _FITS:
        run = runs[role]
        stage2_stats._validate(run, "fixed")
        seed, distance = int(role[-2:]), protocol.distance(role)
        expected = dict(base, seed=seed, nms_distance=distance)
        _require(_canonical(run["config"]) == _canonical(expected), role + ": unmatched training config")
        _match(run, dict(first_epoch=0, profile_after_training=True, pairing=runs[f"t2{seed}"]["pairing"]), role)
        _digest(run["checkpoint_sha256"], role)
        _digest(run["pairing"]["initial_trainable_sha256"], role + " initialization")
        orders = run["pairing"]["epoch_order_sha256"]
        _require(isinstance(orders, list) and len(orders) == 3, role + " expected three epoch hashes")
        for order in orders:
            _digest(order, role + " epoch order")
        ade = run["ade"]
        _match(ade, {k: common[k] for k in ("sha256", "totals", "nms_hits")}, role)
        for key, hits, n in (("val_top1_pct", run["val_hits"], base["val_count"]),
                             ("ade_small_recall_pct", ade["hits"], sum(totals)),
                             ("nms_small_recall_pct", ade["nms_hits"], sum(totals))):
            pct = 100 * sum(hits) / n
            _close(run["history"][-1][key], pct, role + " " + key)
            _close(run["final"]["final/" + key], pct, role + " final " + key)
        # The shared timing validator identifies fixed objectives by their f prefix.
        job = jobs[role] = coverage._timing("fixed " + role, run)
        job.update(nms_distance=distance, updates=base["epochs"] * base["steps_per_epoch"],
                   top1_pct=100 * sum(run["val_hits"]) / base["val_count"])
        for row in job["history"]:
            _close(row["nms_small_recall_pct"], 100 * sum(ade["nms_hits"]) / sum(totals), role + " D2 teacher")
            norm = row["head_grad_norm"]
            _require(type(norm) in (int, float) and 0 <= norm <= row["grad_norm"] + 1e-5
                     and not row.keys() & {"cls_loss", "pat_loss", "weighted_cls_loss", "weighted_pat_loss"},
                     role + ": invalid head gradient or unexpected feature loss")
        fields = ("seed", "foveas", "arm", "map_weight", "nms_distance", "transport", "batch_bytes")
        sources[role] = dict(weights_sha256=run["checkpoint_sha256"], **{k: expected[k] for k in fields})
    _require(len({j["checkpoint_sha256"] for j in jobs.values()}) == len(_FITS), "duplicate trained checkpoints")
    return jobs, sources


def _transfer_job(role, report, sources, checkpoint):
    task, seed = role[:-2], int(role[-2:])
    group = protocol.roles(seed)
    methods = (*_CONTROLS, *(f"{r}_d{d}" for r in group for d in _DISTANCES))
    cfg = report["config"]
    expected = dict(coverage._COMMON, **coverage._TASKS[task], task=task, budgets=[72], distances=list(_DISTANCES),
                    methods=list(methods), stage2={r: sources[r] for r in group}, checkpoint_sha256=checkpoint,
                    distance_study=True, sparsity_study=True, profile_after_scoring=True,
                    native_nms=True, compile=True, native_knn=True, deterministic_knn=True, device="tpu",
                    neighbor_ties="lowest global bank ID", query_chunk_size=1024, bank_chunk_size=8192,
                    selector_dtype="float32", extractor="shared frozen LookWhere", workers=4,
                    score_threads=8, bootstrap_draws=20_000, bootstrap_analysis="offline")
    _match(cfg, expected, role)
    protocol.validate_distance_sources(cfg["stage2"])
    _require(not cfg.keys() - expected.keys() - {"checkpoint"}, role + ": unexpected transfer mode")

    # Each full batch calls each teacher distance once and each learned distance three times.
    counters = report["nms_counters"]
    signatures = {(s["num_maps"], s["min_dist"]): s for s in counters["signatures"]}
    _require(len(counters["signatures"]) == 6 and set(signatures) == {
        (width, d) for width in (1, 4) for d in _DISTANCES}, role + ": wrong NMS specializations")
    # Three warmups, full padded extraction, eight profiling steps and the separate ADE mask pass.
    batch = cfg["world_size"] * cfg["batch_per_chip"]
    calls = 3 + math.ceil(cfg["images"] / batch) + 8 + (math.ceil(2000 / batch) if task == "ade" else 0)
    for (width, d), sig in signatures.items():
        _match(sig, dict(batch=16, grid=37, k=72, dtype="torch.float32", num_maps=width, min_dist=d,
                         calls=calls * (len(group) if width == 4 else 1)), role + " NMS")
        _require("score_merge" not in sig, role + ": unexpected score merge")
    _match(counters, dict(calls=12 * calls, specializations=6, cache_hits=12 * calls - 6), role + " NMS")
    fields = ["extraction_seconds", "scoring_seconds", "warmup_seconds", "first_batch_seconds"]
    if task == "ade":
        fields.append("spatial_seconds")
    timing = {k: _positive(report[k], role + " " + k) for k in fields}
    _close(report["images_per_second"], cfg["images"] / timing["extraction_seconds"], role + " rate")
    timing["images_per_second"] = report["images_per_second"]
    return methods, timing


def _transfer(root, runs, sources, evidence):
    """Collapse the shared controls only after verifying both independent extractions."""
    rows, results, counts, timings = {}, {}, {}, {}
    cpu = {m: {} for m in _METHODS}
    for role in _TRANSFERS:
        task, report = role[:-2], runs[role]
        methods, timings[role] = _transfer_job(role, report, sources, evidence["checkpoint_sha256"])
        _digest(report["per_image_sha256"], role)
        raw, _ = _read(root / role / "per_image.json", report["per_image_sha256"])
        _require(set(report["results"]) == set(raw) == {m + "_k72" for m in methods},
                 role + ": wrong policies")
        evidence[role] = dict(labels_sha256=prior._LABELS[task], bank_sha256={})
        policies, scores = rows.setdefault(task, {}), results.setdefault(task, {})
        for name in methods:
            key = name + "_k72"
            row, result = raw[key], report["results"][key]
            _digest(row["bank_sha256"], key + " features")
            _match(row, dict(labels_sha256=prior._LABELS[task]), role + "/" + key)
            evidence[role]["bank_sha256"][name] = row["bank_sha256"]
            _positive(result["knn_seconds"], role + "/" + key + " kNN")
            if name in policies:
                _require(_canonical(row) == _canonical(policies[name]), role + "/" + key + " replay differs")
                _match(result, {k: v for k, v in scores[name].items() if k != "knn_seconds"}, role + "/" + key)
            else:
                policies[name], scores[name] = row, result

    for task, policies in rows.items():
        table = counts[task] = ablation_stats._image_counts(policies, arms=_METHODS)
        n, slots, classes = (5000, 1, 1000) if task == "hr" else (2000, 10, 150)
        _require(len(table) == n and (table[:, 0] == slots).all(), task + " incomplete PR29 query domain")
        if task == "ade":
            targets = policies["grid"]["targets"]
            _require(len(targets) == n and all(len(t) == slots and all(type(y) is int and 0 <= y < 150
                                                                       for y in t) for t in targets),
                     "invalid ADE targets")
        for j, name in enumerate(_METHODS, 1):
            row, result = policies[name], results[task][name]
            hits = int(table[:, j].sum())
            _match(result, dict(correct=hits, queries=n * slots), name)
            _close(result["top1_pct"], 100 * hits / (n * slots), name + " top1")
            _require(len(row["labels"]) == n * slots and all(type(y) is int and 0 <= y < classes
                                                            for y in row["labels"]), name + " predictions")
            if task == "ade":
                _match(result, dict(keys=201930), name)
                _match(row, dict(targets=targets), name)
                right = np.asarray(row["labels"]).reshape(n, slots) == np.asarray(targets)
                _require(right.sum(1).tolist() == row["correct"], name + " inconsistent ADE labels")
            cpu[name][task] = gradient._cpu_check(task, row, result, name)
    return rows, results["ade"], counts, timings, cpu


def _prior(path, runs, rows):
    """Check D2 and the three legacy controls without using prior results in any estimate."""
    checked = {}
    if path is not None:
        for seed in protocol.SEEDS:
            old, new = f"f{seed}", f"t2{seed}"
            baseline, checked[old] = _read(path / old / "metrics.json")
            _match(runs[new], {k: baseline[k] for k in ("config", "checkpoint_sha256", "pairing", "ade",
                                                        "val_hits")}, "PR31 " + old)
            for task in rows:
                role = f"{task}{seed}"
                report, checked[role] = _read(path / role / "metrics.json")
                _match(report["config"], dict(task=task, seed=42, distillation_study=True), "PR31 " + role)
                _match(report["config"]["stage2"][old], dict(weights_sha256=baseline["checkpoint_sha256"]),
                       "PR31 " + role)
                _digest(report["per_image_sha256"], "PR31 " + role)
                raw, _ = _read(path / role / "per_image.json", report["per_image_sha256"])
                for name in (*coverage._CONTROLS, new + "_d2"):
                    previous = name.replace(new, old) + "_k72"
                    _require(_canonical(rows[task][name]) == _canonical(raw[previous]),
                             f"PR31 {role}/{name}: per-image replay differs")
    return checked


def _spatial(rows, results, runs):
    """Only a diagonal cell replays its fit. Teacher intersections always use LookWhere D2."""
    ade = runs["t242"]["ade"]
    totals = ade["totals"]
    _match(rows["lookwhere_nms"], dict(spatial_hits=ade["nms_hits"]), "D2 teacher replay")

    def counts(field, denominator):
        data = {m: dict(queries=denominator, correct=r["spatial_" + field]) for m, r in rows.items()}
        return ablation_stats._image_counts(data, arms=_METHODS)

    hits = counts("hits", totals)
    dense = hits[:, 0] >= 6
    _require(int((hits[:, 0] > 0).sum()) == 1376 and int(dense.sum()) == 852
             and int(hits[dense, 0].sum()) == 9188 and hits[:, 1:].max() <= 72,
             "invalid ADE component domain or hit budget")
    sites = [72] * len(totals)
    teacher, grid = counts("teacher_overlap", sites), counts("grid_overlap", sites)
    _require((teacher[:, 2] == 72).all() and (grid[:, 3] == 72).all()
             and torch.equal(teacher[:, 3], grid[:, 2]), "invalid D2 teacher/grid intersections")
    violations = counts("spacing_violations", sites)
    tables = dict(recall=hits, crowded=hits * dense[:, None], teacher_overlap=teacher,
                  grid_overlap=grid, spacing_violation=violations)
    maps = {}
    for j, name in enumerate(_METHODS, 1):
        row, result = rows[name], results[name]
        _match(row, dict(spatial_totals=totals), name)
        _match(result, dict(spatial_images=2000, spatial_eligible_images=1376, spatial_components=11227,
                            spatial_crowded_images=852, spatial_crowded_components=9188,
                            spatial_hits=int(hits[:, j].sum()), spatial_crowded_hits=int(hits[dense, j].sum())), name)
        for key, table in tables.items():
            field = "crowded_recall" if key == "crowded" else key
            _close(result[f"spatial_{field}_pct"], float(100 * table[:, j].sum() / table[:, 0].sum()), name + key)
        if name == "lookwhere_nms" or (name in _CELLS and _CELLS[name][1] < 3):
            _require(not violations[:, j].any(), name + " unexpected D1/D2 fallback")
        if name.endswith("_d3"):
            # A 5x5 suppression square covers at most one of the 8x8 sites spaced five apart.
            _require(violations[:, j].max() <= 72 - 8**2, name + " impossible D3 fallback count")
        if name not in _CELLS:
            continue
        role, distance = _CELLS[name]
        if distance == protocol.distance(role):
            _match(row, dict(spatial_hits=runs[role]["ade"]["hits"]), name + " training replay")
        maps[name] = {}
        for field, scalar in gradient._MAP_FIELDS.items():
            key = "spatial_" + field
            values = row[key]
            _match(row, {key: rows[role + "_d2"][key]}, name + " pre-NMS")
            _require(len(values) == 2000 and all(type(v) in (int, float) and 0 <= v <= 1 for v in values),
                     name + " invalid " + field)
            if field == "peak_collision":
                _require(all(v in (0, 1) for v in values), name + " invalid collision")
            data = maps[name][scalar] = torch.tensor(values, dtype=torch.double)
            _close(result["spatial_" + scalar], float(data.mean()), name + " " + scalar)
    return tables, maps


def _confusions(rows):
    """Sparse image histograms. Share the true class counts across the 22 policies."""
    truth = np.asarray(rows["grid"]["targets"]).ravel()
    images = np.repeat(np.arange(2000), 10)

    def histogram(labels, ids):
        return coo_matrix((np.ones(len(ids)), (labels, ids)), shape=(150, 2000))

    histograms = [histogram(truth, images)]
    for name in _METHODS:
        pred = np.asarray(rows[name]["labels"])
        right = pred == truth
        histograms.extend((histogram(pred, images), histogram(pred[right], images[right])))
    return vstack(histograms, format="csr")


def _ade_rates(tables, confusions, keep):
    """Use the same image multiplicities for all endpoints and policies, including zero-hit masks."""
    matrix = confusions[:, keep.numpy()]
    data = torch.stack(tuple(tables.values()), 1)[keep]
    n, metrics, columns = data.shape
    data = data.flatten(1)
    rng = torch.Generator(device="cpu").manual_seed(coverage._SEED)
    scores = data.new_empty((ablation_stats.BOOTSTRAP_DRAWS + 1, metrics + 1, columns - 1))
    start = 0
    while start < len(scores):
        if start:
            indices = torch.randint(n, (min(128, len(scores) - start), n), generator=rng)
            weights = data.new_zeros(indices.shape)
            weights.scatter_add_(1, indices, data.new_ones(()).expand_as(indices))
        else:
            weights = data.new_ones((1, n))  # Point estimate, excluded from quantiles.
        sums = (weights @ data).view(len(weights), metrics, columns)
        nonempty = (sums[:, :, 0] > 0).all(1)
        if not nonempty.any():
            continue
        sums, weights = sums[nonempty], weights[nonempty]
        batch = scores[start:start + len(weights)]
        batch[:, :-1] = sums[:, :, 1:] / sums[:, :, :1]
        pooled = torch.from_numpy(matrix @ weights.numpy().T).T.reshape(len(weights), -1, 150)
        predicted, hits = pooled[:, 1::2], pooled[:, 2::2]
        union = pooled[:, :1] + predicted - hits
        batch[:, -1] = (hits / union.clamp_min(1)).sum(2) / (union > 0).sum(2)
        start += len(weights)
    return {k: dict(zip(_METHODS, values.T, strict=True))
            for k, values in zip((*tables, "ade_miou"), scores.unbind(1), strict=True)}


def _trained(jobs, runs):
    val = ablation_stats._image_counts({
        r: dict(correct=runs[r]["val_hits"], queries=[1] * coverage._TRAIN["val_count"]) for r in _FITS
    }, arms=_FITS)
    rates = coverage._rates(val, _FITS)
    pairs = {}
    for role in _FITS:
        ref = "t2" + role[-2:]
        if role != ref:
            pair = pairs[role] = dict(top1=coverage._contrast(rates, role, ref))
            for prefix in ("", "warm_"):
                key = prefix + "draws_per_second"
                pair[prefix + "speedup_pct"] = 100 * (jobs[role][key] / jobs[ref][key] - 1)
    return dict(jobs=jobs, comparisons=pairs)


def _comparisons(rates, *, full):
    pairs, inference = {}, {}
    tail = .025 / _FAMILY
    for method, (role, distance) in _CELLS.items():
        reference = f"t2{role[-2:]}_d2"
        if method == reference:
            continue
        primary = full and (protocol.distance(role), distance) in _PRIMARY
        pair = pairs[method] = {}
        for key, draws in rates.items():
            interval = pair[key] = coverage._contrast(draws, method, reference)
            if primary and key in _ENDPOINTS:
                gains = 100 * (draws[method][1:] - draws[reference][1:])
                low, high = torch.quantile(gains, gains.new_tensor([tail, 1 - tail])).tolist()
                interval.update(adjusted_low_pp=low, adjusted_high_pp=high)
        if distance != 2:
            inference[method] = {k: coverage._contrast(v, method, role + "_d2") for k, v in rates.items()}
    return dict(comparisons=pairs, vs_inference_d2=inference)


def _decision(pairs):
    by_role, by_variant = {}, {}
    for train, inference in _PRIMARY:
        names = [f"t{train}{seed}_d{inference}" for seed in protocol.SEEDS]
        for name in names:
            lows = {k: pairs[name][k]["adjusted_low_pp"] for k in _ENDPOINTS}
            positive = lows["crowded"] > 0
            safe = all(lows[k] >= prior._FLOOR or math.isclose(lows[k], prior._FLOOR, rel_tol=0, abs_tol=1e-12)
                       for k in _ENDPOINTS[1:])
            by_role[name] = {"adjusted_low_pp": lows, "primary_pass": positive,
                             "noninferiority_pass": safe, "pass": positive and safe}
        by_variant[f"t{train}_d{inference}"] = {
            k: all(by_role[name][k] for name in names) for k in ("primary_pass", "noninferiority_pass", "pass")
        }
    return dict(by_role=by_role, by_variant=by_variant, noninferiority_floor_pp=prior._FLOOR,
                passing_variants=[k for k, v in by_variant.items() if v["pass"]])


def _summary(tables, maps, confusions, keep, *, hr=None):
    rates = _ade_rates(tables, confusions, keep)
    if hr is not None:
        rates["hr_top1"] = coverage._rates(hr, _METHODS)
    recall, crowded, ade = (tables[k][keep] for k in ("recall", "crowded", "ade_top1"))
    scores = {}
    for j, name in enumerate(_METHODS, 1):
        score = scores[name] = {k + "_pct": 100 * float(v[name][0]) for k, v in rates.items()}
        score.update(hits=int(recall[:, j].sum()), crowded_hits=int(crowded[:, j].sum()),
                     ade_correct=int(ade[:, j].sum()))
        score.update({k: float(data[keep].mean()) for k, data in maps.get(name, {}).items()})
        if hr is not None:
            score["hr_correct"] = int(hr[:, j].sum())
    return dict(**_comparisons(rates, full=hr is not None), scores=scores,
                images=len(recall), eligible_images=int((recall[:, 0] > 0).sum()),
                components=int(recall[:, 0].sum()), crowded_images=int((crowded[:, 0] > 0).sum()),
                crowded_components=int(crowded[:, 0].sum()), ade_queries=int(ade[:, 0].sum()), ade_keys=201930)


def compare(root: Path, *, pr31: Path | None = None) -> dict:
    runs, hashes, evidence = _load(root)
    jobs, sources = _training(runs)
    rows, results, counts, timing, cpu = _transfer(root, runs, sources, evidence)
    checked = _prior(pr31, runs, rows)
    tables, maps = _spatial(rows["ade"], results, runs)
    tables["ade_top1"] = counts["ade"]
    confusions = _confusions(rows["ade"])
    full = torch.ones(2000, dtype=torch.bool)
    keep = full.clone()
    keep[prior._EXCLUDE] = False
    dense = tables["crowded"][keep, 0]
    eligible = tables["recall"][keep, 0]
    _require(int((dense > 0).sum()) == 848 and int(dense.sum()) == 9153
             and int((eligible > 0).sum()) == 1370 and int(eligible.sum()) == 11183, "unexpected leave-nine-out domain")
    training = _trained(jobs, runs)
    transfer = _summary(tables, maps, confusions, full, hr=counts["hr"])
    for name, score in transfer["scores"].items():
        _close(results[name]["sample_miou_pct"], score["ade_miou_pct"], name + " mIoU", 2e-5)
    transfer.update(hr_queries=len(counts["hr"]), jobs=timing, cpu_sensitivity=cpu)
    sensitivity = _summary(tables, maps, confusions, keep)
    sensitivity.update(excluded_indices=prior._EXCLUDE, banks_fixed=True)
    return dict(
        order=list(_ORDER), metrics_sha256=hashes, evidence=evidence, prior_metrics_sha256=checked,
        per_image_sha256={r: runs[r]["per_image_sha256"] for r in _TRANSFERS},
        bootstrap=dict(unit="image", draws=ablation_stats.BOOTSTRAP_DRAWS, seed=coverage._SEED,
                       method="paired percentile", direction="candidate minus same-seed T2/D2",
                       interval_pct=95, primary="crowded", crowded_min_components=6,
                       downstream=list(_ENDPOINTS[1:]), adjustment="Bonferroni", family_size=_FAMILY,
                       family_confidence_pct=95, adjusted_interval_pct=100 - 5 / _FAMILY),
        training=training, transfer=transfer, leave_nine_out=sensitivity,
        decision=_decision(transfer["comparisons"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr31", type=Path, help="verify the fresh D2 controls and matching transfer rows")
    coverage._run_cli(parser, compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
