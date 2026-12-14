"""PR31 feature distillation, conditional on the fitted heads and frozen banks.

Analyze a complete 22-job group. Each intervention is compared within seed to
the mean of two independently evaluated controls. HR queries share neighbors.
The nine-image sensitivity analysis never enters the decision.
"""

import argparse
import math
from pathlib import Path

from scipy.sparse import csr_matrix
import torch

if __package__:
    from . import ablation_stats, coverage_study_stats as coverage, distillation_protocol as protocol
    from . import stage2_stats, task_gradient_stats as gradient
    from .coverage_study_stats import _canonical, _close, _digest, _match, _positive, _require
else:
    import ablation_stats
    import coverage_study_stats as coverage
    import distillation_protocol as protocol
    import stage2_stats
    import task_gradient_stats as gradient
    from coverage_study_stats import _canonical, _close, _digest, _match, _positive, _require


_FITS = protocol.TRAIN_ROLES
_TRANSFERS = protocol.TRANSFER_ROLES
_ORDER = _FITS + _TRANSFERS
_METHODS = coverage._CONTROLS + tuple(f"{r}_d2" for r in _FITS)
_ENDPOINTS = ("crowded", "hr_top1", "ade_top1", "ade_miou")
_FAMILY = sum(len(group) - 2 for group in protocol.GROUPS) * len(_ENDPOINTS)
_FLOOR = -0.50
# PR29 pins for sampler seed 42, and zero-based sorted validation JPEG indices.
_LABELS = {
    "hr": "67d84b2be5f10b0de2ff904ca57a45945ba75d0f6e4059456b2e3db0c6349b92",
    "ade": "500cf95ccda0d7ccdf61878c106656205d4d0a2ce5f758b0969ba20aeabfcf4b",
}
_EXCLUDE = [44, 47, 48, 158, 161, 1163, 1165, 1277, 1558]


def _evidence(root, runs, hashes):
    base = runs["f42"]["config"]
    for role in _ORDER:
        status = root / (role + ".status")
        _require(status.is_file() and status.read_text().strip() == "0", f"{role}: missing or failed trial")
    inputs = [(base["checkpoint_sha256"], "lookwhere/lookwhere_dinov2.pt"),
              (base["head_sha256"], "lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt")]
    outputs = []
    for role in _FITS:
        outputs.extend([(runs[role]["checkpoint_sha256"], f"{role}/weights.pt"),
                        (hashes[role], f"{role}/metrics.json")])
    manifests = {"inputs.sha256": inputs, "outputs.sha256": outputs}
    for name, expected in manifests.items():
        lines = (root / name).read_text().splitlines()
        _require([tuple(line.split()) for line in lines] == expected, f"mismatched ordered {name}")
    return dict(status_verified=True, matched_manifests=list(manifests),
                checkpoint_sha256=base["checkpoint_sha256"], head_sha256=base["head_sha256"],
                train_sha256=base["train_sha256"], val_sha256=base["val_sha256"],
                ade_sha256=runs["f42"]["ade"]["sha256"],
                pairing={str(s): runs[f"f{s}"]["pairing"] for s in protocol.SEEDS})


def _losses(row, role):
    cls, pat = protocol.weights(role)
    head = row["head_grad_norm"]
    _require(type(head) in (float, int) and 0 <= head <= row["grad_norm"] + 1e-5,
             role + " invalid selector gradient norm")
    for key, weight in (("cls_loss", cls), ("pat_loss", pat)):
        weighted = "weighted_" + key
        if not (cls or pat):
            _require(key not in row and weighted not in row, role + " unexpected feature history")
            continue
        raw = row[key]
        _require(type(raw) in (float, int) and math.isfinite(raw) and raw >= -1e-6
                 and (weight or raw == 0), f"{role}: invalid {key}")
        # The raw and weighted losses were reduced separately in FP32.
        _close(row[weighted], raw * weight, role + " " + weighted, tol=1e-5 * abs(raw * weight) + 1e-8)


def _training(runs):
    base = runs["f42"]["config"]
    _match(base, coverage._TRAIN, "f42")
    _require(base.keys() <= coverage._TRAIN.keys() | set(stage2_stats._HASHES) | {"seed", "classes"},
             "expected a fresh fixed baseline with host NMS and no feature fields")
    common = runs["f42"]["ade"]
    _require(common["sha256"] == "84f597dd7a395059428dc65fe0a5f89cef1858b26f7d71118aa8ba9743a1630b",
             "unexpected sorted ADE validation split")
    jobs, sources = {}, {}
    for role in _FITS:
        run = runs[role]
        stage2_stats._validate(run, "fixed")
        seed = role[-2:]
        cls, pat = protocol.weights(role)
        expected = dict(base, seed=int(seed))
        if cls or pat:
            expected.update(lambda_cls=cls, lambda_pat=pat)
        _require(_canonical(run["config"]) == _canonical(expected), f"{role}: unmatched training config")
        _match(run, dict(first_epoch=0, profile_after_training=True, pairing=runs["f" + seed]["pairing"]), role)
        _digest(run["checkpoint_sha256"], role)
        pairing = run["pairing"]
        _digest(pairing["initial_trainable_sha256"], role + " initialization")
        orders = pairing["epoch_order_sha256"]
        _require(isinstance(orders, list) and len(orders) == 3, role + " expected three epoch hashes")
        for order in orders:
            _digest(order, role + " epoch order")
        ade = run["ade"]
        _match(ade, {k: common[k] for k in ("sha256", "totals", "nms_hits")}, role)
        _require(len(ade["totals"]) == 2000 and sum(ade["totals"]) == 11227, role + " incomplete ADE")
        for field, hits, n in (("val_top1", run["val_hits"], base["val_count"]),
                               ("ade_small_recall", ade["hits"], sum(ade["totals"])),
                               ("nms_small_recall", ade["nms_hits"], sum(ade["totals"]))):
            pct = 100 * sum(hits) / n
            _close(run["history"][-1][field + "_pct"], pct, role + " " + field)
            _close(run["final"]["final/" + field + "_pct"], pct, role + " final " + field)
        # The shared timing validator uses an f prefix for fits without coverage KL.
        jobs[role] = coverage._timing("fixed " + role, run)
        for row in run["history"]:
            _losses(row, role)
        jobs[role].update(updates=base["epochs"] * base["steps_per_epoch"], lambda_cls=cls,
                          lambda_pat=pat, top1_pct=100 * sum(run["val_hits"]) / base["val_count"])
        fields = ("seed", "foveas", "arm", "map_weight", "nms_distance", "transport",
                  "batch_bytes", "lambda_cls", "lambda_pat")
        sources[role] = {k: expected[k] for k in fields if k in expected}
        sources[role]["weights_sha256"] = run["checkpoint_sha256"]
    return jobs, sources


def _transfer_job(role, report, sources, checkpoint):
    task, seed = role[:-2], int(role[-2:])
    group = protocol.roles(seed)
    methods = coverage._CONTROLS + tuple(r + "_d2" for r in group)
    cfg = report["config"]
    expected = dict(coverage._COMMON, **coverage._TASKS[task], task=task, budgets=[72], distances=[2],
                    methods=list(methods), stage2={r: sources[r] for r in group}, checkpoint_sha256=checkpoint,
                    distillation_study=True, sparsity_study=True, profile_after_scoring=True,
                    native_nms=True, compile=True, native_knn=True, deterministic_knn=True, device="tpu",
                    neighbor_ties="lowest global bank ID", query_chunk_size=1024, bank_chunk_size=8192,
                    selector_dtype="float32", extractor="shared frozen LookWhere", workers=4,
                    score_threads=8, bootstrap_draws=20_000, bootstrap_analysis="offline")
    _match(cfg, expected, role)
    _require(tuple(cfg["stage2"]) == group and not cfg.keys() - expected.keys() - {"checkpoint"},
             role + " unexpected source order or transfer mode")
    # The allocation itself is checked on device outputs in the untimed ADE replay.
    counters = report["nms_counters"]
    signatures = {(s["num_maps"], s["min_dist"]): s for s in counters["signatures"]}
    _require(len(counters["signatures"]) == 3 and set(signatures) == {(1, 1), (1, 2), (4, 2)},
             role + " unexpected NMS specializations")
    calls = signatures[1, 1]["calls"]
    _require(type(calls) is int and calls > 0, role + " missing NMS calls")
    for (maps, distance), sig in signatures.items():
        _match(sig, dict(batch=16, grid=37, k=72, dtype="torch.float32", num_maps=maps, min_dist=distance,
                         calls=calls * (len(group) if maps == 4 else 1)), role + " NMS")
        _require("score_merge" not in sig, role + " unexpected score merge")
    total = (2 + len(group)) * calls
    _match(counters, dict(calls=total, specializations=3, cache_hits=total - 3), role + " NMS")
    fields = ["extraction_seconds", "scoring_seconds", "warmup_seconds", "first_batch_seconds"]
    if task == "ade":
        fields.append("spatial_seconds")
    timing = {k: _positive(report[k], role + " " + k) for k in fields}
    _close(report["images_per_second"], cfg["images"] / timing["extraction_seconds"], role + " rate")
    timing["images_per_second"] = report["images_per_second"]
    return methods, timing


def _transfer(root, runs, sources, evidence):
    """Join the two same-task jobs only after an exact replay of the three shared policies."""
    rows, results, counts, jobs = {}, {}, {}, {}
    cpu = {m: {} for m in _METHODS}
    for role in _TRANSFERS:
        task, report = role[:-2], runs[role]
        methods, jobs[role] = _transfer_job(role, report, sources, evidence["checkpoint_sha256"])
        _digest(report["per_image_sha256"], role)
        raw, _ = coverage._read(root / role / "per_image.json", report["per_image_sha256"])
        _require(set(report["results"]) == set(raw) == {m + "_k72" for m in methods},
                 role + " wrong policies")
        evidence[role] = dict(labels_sha256=_LABELS[task], bank_sha256={})
        policies, scores = rows.setdefault(task, {}), results.setdefault(task, {})
        for method in methods:
            key = method + "_k72"
            row, result = raw[key], report["results"][key]
            _digest(row["bank_sha256"], key + " features")
            _match(row, dict(labels_sha256=_LABELS[task]), role + "/" + key)
            evidence[role]["bank_sha256"][method] = row["bank_sha256"]
            _positive(result["knn_seconds"], role + "/" + key + " kNN")
            if method in policies:
                _require(_canonical(row) == _canonical(policies[method]), role + "/" + key + " replay differs")
                _match(result, {k: v for k, v in scores[key].items() if k != "knn_seconds"}, role + "/" + key)
            else:
                policies[method], scores[key] = row, result

    for task, policies in rows.items():
        table = counts[task] = ablation_stats._image_counts(policies, arms=_METHODS)
        n, slots, classes = (5000, 1, 1000) if task == "hr" else (2000, 10, 150)
        _require(len(table) == n and (table[:, 0] == slots).all(), task + " incomplete PR29 query domain")
        for j, method in enumerate(_METHODS, 1):
            row, result = policies[method], results[task][method + "_k72"]
            hits = int(table[:, j].sum())
            _match(result, dict(correct=hits, queries=n * slots), method)
            _close(result["top1_pct"], 100 * hits / (n * slots), method + " top1")
            _require(len(row["labels"]) == n * slots and all(type(y) is int and 0 <= y < classes
                                                            for y in row["labels"]), method + " predictions")
            if task == "ade":
                _match(result, dict(keys=201930), method)
                _match(row, dict(targets=policies["grid"]["targets"]), method)
            cpu[method][task] = gradient._cpu_check(task, row, result, method)
    return rows["ade"], results["ade"], counts, jobs, cpu


def _spatial(rows, results, runs):
    tables = coverage._spatial(rows, results, runs)
    hits = tables["recall"]
    crowded = hits[:, 0] >= 6
    _require(len(hits) == 2000 and int((hits[:, 0] > 0).sum()) == 1376 and int(crowded.sum()) == 852
             and int(hits[crowded, 0].sum()) == 9188, "unexpected ADE component domain")
    tables["crowded"] = hits * crowded[:, None]  # Retain noncrowded masks in every draw.
    maps = {}
    for j, method in enumerate(_METHODS, 1):
        result = results[method + "_k72"]
        _match(result, dict(spatial_eligible_images=1376), method)
        if method == "lookwhere_nms" or method.endswith("_d2"):
            _require(not tables["spacing_violation"][:, j].any(), method + " D2 spacing violation")
        if method.endswith("_d2"):
            maps[method] = {}
            for field, scalar in gradient._MAP_FIELDS.items():
                values = rows[method]["spatial_" + field]
                _require(len(values) == len(hits) and all(type(v) in (int, float) and 0 <= v <= 1
                                                         for v in values), method + " invalid " + field)
                if field == "peak_collision":
                    _require(all(v in (0, 1) for v in values), method + " invalid collision")
                data = maps[method][scalar] = torch.tensor(values, dtype=torch.double)
                _close(result["spatial_" + scalar], float(data.mean()), method + " " + scalar)
    return tables, maps


def _confusions(rows):
    """Sparse class intersections and unions, once per mask for both analyses."""
    targets = rows["grid"]["targets"]
    _require(len(targets) == 2000 and all(len(t) == 10 and all(type(y) is int and -1 <= y < 150 for y in t)
                                        for t in targets), "invalid ADE targets")
    truth = torch.tensor(targets)
    valid = truth != -1
    _require(valid.sum(1).tolist() == rows["grid"]["queries"], "ADE query mask differs from targets")
    image, truth = torch.where(valid)[0], truth[valid]

    def counts(labels):
        return torch.bincount(150 * image + labels, minlength=150 * len(targets)).view(-1, 150)

    actual = counts(truth)
    columns = []
    for method in _METHODS:
        row = rows[method]
        pred = torch.tensor(row["labels"])
        right = pred == truth
        tp = torch.bincount((150 * image + truth)[right], minlength=actual.numel()).view_as(actual)
        _require(tp.sum(1).tolist() == row["correct"], method + " inconsistent ADE labels")
        columns.extend((tp, actual + counts(pred) - tp))
    return csr_matrix(torch.cat(columns, dim=1).double().numpy().T)


def _ade_rates(tables, confusions, keep):
    """Share each batch of image multiplicities across all methods, counts and sampled mIoU."""
    matrix = confusions[:, keep.numpy()]
    data = torch.stack(tuple(tables.values()), 1)[keep]
    n, metrics, columns = data.shape
    data = data.flatten(1)
    rng = torch.Generator(device="cpu").manual_seed(coverage._SEED)
    scores = data.new_empty((ablation_stats.BOOTSTRAP_DRAWS + 1, metrics + 1, columns - 1))
    start = 0
    while start < len(scores):
        if start == 0:
            weights = data.new_ones((1, n))  # Point estimates are excluded from quantiles.
        else:
            indices = torch.randint(n, (min(128, len(scores) - start), n), generator=rng)
            weights = data.new_zeros(indices.shape)
            weights.scatter_add_(1, indices, data.new_ones(()).expand_as(indices))
        sums = (weights @ data).view(len(weights), metrics, columns)
        nonempty = (sums[:, :, 0] > 0).all(dim=1)
        sums, weights = sums[nonempty], weights[nonempty]
        batch = scores[start:start + len(weights)]
        batch[:, :-1] = sums[:, :, 1:] / sums[:, :, :1]
        pooled = torch.from_numpy(matrix @ weights.numpy().T).T.reshape(len(weights), columns - 1, 2, 150)
        overlap, union = pooled.unbind(2)
        batch[:, -1] = (overlap / union.clamp_min(1)).sum(2) / (union > 0).sum(2)
        start += len(weights)
    return {k: dict(zip(_METHODS, values.T, strict=True))
            for k, values in zip((*tables, "ade_miou"), scores.unbind(1), strict=True)}


def _interval(candidate, reference, adjust):
    gain = 100 * (candidate - reference)
    levels = [.025, .975]
    if adjust:
        tail = .05 / (2 * _FAMILY)
        levels.extend([tail, 1 - tail])
    low, high, *bounds = torch.quantile(gain[1:], gain.new_tensor(levels)).tolist()
    result = dict(reference_pct=100 * float(reference[0]), candidate_pct=100 * float(candidate[0]),
                  gain_pp=float(gain[0]), low_pp=low, high_pp=high)
    if adjust:
        result.update(adjusted_low_pp=bounds[0], adjusted_high_pp=bounds[1])
    return result


def _comparisons(rates, *, jobs=None, primary=False):
    """Average the two *metrics* on each draw, including the two nonlinear mIoUs."""
    comparisons, individual, drift = {}, {}, {}
    for fresh, *interventions, repeat in protocol.GROUPS:
        controls = (fresh, repeat)

        def compare_to(role, refs, adjust=False):
            def method(r):
                return r if jobs is not None else r + "_d2"

            pair = {}
            for key, draws in rates.items():
                reference = sum(draws[method(r)] for r in refs) / len(refs)
                pair[key] = _interval(draws[method(role)], reference, adjust and key in _ENDPOINTS)
            if jobs is not None:
                for prefix in ("", "warm_"):
                    key = prefix + "draws_per_second"
                    reference = sum(jobs[r][key] for r in refs) / len(refs)
                    pair[prefix + "speedup_pct"] = 100 * (jobs[role][key] / reference - 1)
            return pair

        drift[fresh[-2:]] = compare_to(repeat, (fresh,))
        for role in interventions:
            comparisons[role] = compare_to(role, controls, primary)
            individual[role] = {r: compare_to(role, (r,)) for r in controls}
    return dict(comparisons=comparisons, individual=individual, drift=drift)


def _decision(pairs):
    by_role, by_variant = {}, {}
    for group in protocol.GROUPS:
        for role in group[1:-1]:
            lows = {k: pairs[role][k]["adjusted_low_pp"] for k in _ENDPOINTS}
            primary = lows["crowded"] > 0
            safe = all(x >= _FLOOR or math.isclose(x, _FLOOR, abs_tol=1e-12, rel_tol=0)
                       for x in (lows[k] for k in _ENDPOINTS[1:]))
            by_role[role] = {"adjusted_low_pp": lows, "primary_pass": primary,
                             "noninferiority_pass": safe, "pass": primary and safe}
    for role in protocol.GROUPS[0][1:-1]:
        variant = role[:-2]
        by_variant[variant] = {key: all(by_role[f"{variant}{s}"][key] for s in protocol.SEEDS)
                               for key in ("primary_pass", "noninferiority_pass", "pass")}
    return dict(by_role=by_role, by_variant=by_variant, noninferiority_floor_pp=_FLOOR,
                passing_variants=[v for v, d in by_variant.items() if d["pass"]])


def _summary(tables, rates, maps, keep, *, hr=None):
    recall, crowded, ade = (tables[k][keep] for k in ("recall", "crowded", "ade_top1"))
    scores = {}
    for j, method in enumerate(_METHODS, 1):
        score = scores[method] = {k + "_pct": 100 * float(v[method][0]) for k, v in rates.items()}
        score.update(hits=int(recall[:, j].sum()), crowded_hits=int(crowded[:, j].sum()),
                     ade_correct=int(ade[:, j].sum()))
        score.update({k: float(data[keep].mean()) for k, data in maps.get(method, {}).items()})
        if hr is not None:
            score["hr_correct"] = int(hr[:, j].sum())
    return dict(**_comparisons(rates, primary=hr is not None), scores=scores,
                images=len(recall), eligible_images=int((recall[:, 0] > 0).sum()),
                components=int(recall[:, 0].sum()), crowded_images=int((crowded[:, 0] > 0).sum()),
                crowded_components=int(crowded[:, 0].sum()), ade_queries=int(ade[:, 0].sum()), ade_keys=201930)


def compare(root: Path) -> dict:
    """Recompute all endpoints from 18 fits and four transfer reports, without loading weights."""
    runs, hashes = {}, {}
    for role in _ORDER:
        runs[role], hashes[role] = coverage._read(root / role / "metrics.json")
    evidence = _evidence(root, runs, hashes)
    jobs, sources = _training(runs)
    rows, results, counts, timing, cpu = _transfer(root, runs, sources, evidence)
    tables, maps = _spatial(rows, results, runs)
    tables["ade_top1"] = counts["ade"]
    confusions = _confusions(rows)
    val = ablation_stats._image_counts({
        r: dict(correct=runs[r]["val_hits"], queries=[1] * coverage._TRAIN["val_count"]) for r in _FITS
    }, arms=_FITS)
    training = _comparisons(dict(top1=coverage._rates(val, _FITS)), jobs=jobs)
    training["jobs"] = jobs

    full = torch.ones(2000, dtype=torch.bool)
    keep = full.clone()
    keep[_EXCLUDE] = False
    dense = tables["crowded"][keep, 0]
    _require(int((dense > 0).sum()) == 848 and int(dense.sum()) == 9153
             and int(tables["recall"][keep, 0].sum()) == 11183, "unexpected leave-nine-out domain")
    rates = _ade_rates(tables, confusions, full)
    for method, values in rates["ade_miou"].items():
        _close(results[method + "_k72"]["sample_miou_pct"], 100 * float(values[0]), method + " mIoU", 2e-5)
    rates["hr_top1"] = coverage._rates(counts["hr"], _METHODS)
    transfer = _summary(tables, rates, maps, full, hr=counts["hr"])
    transfer.update(hr_queries=len(counts["hr"]), jobs=timing, cpu_sensitivity=cpu)
    sensitivity = _summary(tables, _ade_rates(tables, confusions, keep), maps, keep)
    sensitivity.update(excluded_indices=_EXCLUDE, banks_fixed=True)
    return dict(
        order=list(_ORDER), metrics_sha256=hashes, evidence=evidence,
        per_image_sha256={r: runs[r]["per_image_sha256"] for r in _TRANSFERS},
        bootstrap=dict(unit="image", draws=ablation_stats.BOOTSTRAP_DRAWS, seed=coverage._SEED,
                       method="paired percentile", direction="intervention minus mean of same-seed f and r",
                       interval_pct=95, primary="crowded", crowded_min_components=6,
                       downstream=list(_ENDPOINTS[1:]), adjustment="Bonferroni", family_size=_FAMILY,
                       family_confidence_pct=95, adjusted_interval_pct=100 - 5 / _FAMILY),
        training=training, transfer=transfer, leave_nine_out=sensitivity,
        decision=_decision(transfer["comparisons"]),
    )


def main():
    coverage._run_cli(argparse.ArgumentParser(description=__doc__), compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
