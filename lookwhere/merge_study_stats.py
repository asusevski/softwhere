"""Compare score-prioritized and sequential D2 replay on the same frozen heads.

Print JSON to stdout. Resample whole evaluation images, conditional on the
heads, banks and predictions. HR leave-one-out queries can share neighbors.
Crowded recall uses all 2,000 masks, zeroing counts below six components.
Only the two fixed heads enter the simultaneous eight-contrast decision.
"""

import argparse
from hashlib import sha256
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


_ORDER = ("seq_hr72", "merge_hr72", "merge_ade72", "seq_ade72")
_PR27 = "1aae8d8be2176647bd4311cb7adf1a8443e9c946"
# Byte digests of PR26/27 inputs.sha256 and their respective outputs.sha256.
# Pinning the complete manifests also checks the original head and fit
# report hashes that are absent from the transfer configs.
_MANIFESTS = {
    "inputs": "e2208dd8efb2bf9096d1ae07d2e9d56709dbc866d1f16366917547abf4155100",
    "coverage": "8ce429944152f21a6dadf5393baaafc262b8a98f814dcefda3d5ee95c5e9b445",
    "quota": "19fb6aaae3bc0b6abcb4cc2465ae1e9c076c55c919b8568b6e62f3f587c51c30",
}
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
_RECORD = {"image", "method", "maps_sha256", "dropped", "replacements", "selected", "owners"}
_OWNERS = [i // 18 for i in range(72)]
_GRID = {((2 * y + 1) * 37 // 16) * 37 + (2 * x + 1) * 37 // 18 for y in range(8) for x in range(9)}
_NEAR = [{r * 37 + c for r in range(max(0, y - 1), min(37, y + 2))
          for c in range(max(0, x - 1), min(37, x + 2))} for y in range(37) for x in range(37)]


def _sources(root):
    """Require completed trials and bind the replay to the ordered launcher manifests."""
    for role in _ORDER:
        status = root / f"{role}.status"
        _require(status.is_file() and status.read_text().strip() == "0", f"{role}: missing or failed status")
    for name, commit in (("coverage", quota._PR26), ("quota", _PR27)):
        _require((root / f"{name}.commit").read_text().strip() == commit, f"wrong {name}.commit")
    hashes = {}
    for name, expected in _MANIFESTS.items():
        raw = (root / f"{name}.sha256").read_bytes()
        _require(sha256(raw).hexdigest() == expected, f"mismatched ordered {name}.sha256 manifest")
        for line in raw.decode("ascii").splitlines():
            digest, filename = line.split()
            hashes[filename] = digest
    return hashes["lookwhere/lookwhere_dinov2.pt"], {r: hashes[f"{r}/weights.pt"] for r in quota._FITS}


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
    base, weights = _sources(root)
    sources = {r: dict(config=dict(checkpoint_sha256=base), checkpoint_sha256=v) for r, v in weights.items()}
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
    shared = [{k: v for k, v in reports[r]["config"].items() if k not in task_fields}
              for r in ("seq_hr72", "seq_ade72")]
    _require(_canonical(shared[0]) == _canonical(shared[1]), "HR and ADE settings differ")
    for task in ("hr", "ade"):
        seq, merge = f"seq_{task}72", f"merge_{task}72"
        expected = dict(reports[seq]["config"], score_merge=True)
        _require(_canonical(reports[merge]["config"]) == _canonical(expected), f"{merge}: unpaired config")
        _require(_canonical(signatures[seq]) == _canonical(signatures[merge]), f"{merge}: NMS mismatch")
        for m in coverage._CONTROLS:
            _require(_canonical(rows[seq][m]) == _canonical(rows[merge][m]), f"{merge}/{m}: control mismatch")
            control = [{k: v for k, v in reports[role]["results"][m + "_k72"].items() if k != "knn_seconds"}
                       for role in (seq, merge)]
            _require(_canonical(control[0]) == _canonical(control[1]), f"{merge}/{m}: control scores differ")
        if task == "ade":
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


def _selection(line, role, method, image, row):
    """Verify ordered patch geometry and reconstruct the unique pre-D2 quota sites."""
    where = f"{role}/{method} image {image}"
    # Checking both field count and keys prevents duplicate fields from silently overwriting evidence.
    record = json.loads(line, object_pairs_hook=lambda pairs: dict(pairs) if len(pairs) == len(_RECORD) else None)
    _require(isinstance(record, dict) and record.keys() == _RECORD and record["method"] == method
             and type(record["image"]) is int and record["image"] == image, where + ": selection schema or order")
    _digest(record["maps_sha256"], where + " maps_sha256")

    def ids(key, n, limit=37**2):
        sites = record[key]
        _require(isinstance(sites, list) and len(sites) == n
                 and all(type(i) is int and 0 <= i < limit for i in sites), where + ": invalid " + key)
        return sites

    owners = ids("owners", 72, 4)
    _require((owners if role == "seq_ade72" else sorted(owners)) == _OWNERS,
             where + ": expected 18 picks per map in the specified order")
    selected = ids("selected", 72)
    picks, blocked = set(selected), set()
    for site in selected:
        _require(site not in blocked, where + ": duplicate or D2 collision")
        blocked.update(_NEAR[site])
    _require(len(picks & _GRID) == row["spatial_grid_overlap"][image], where + ": grid overlap")
    dropped = ids("dropped", row["spatial_quota_dropped"][image])
    added = ids("replacements", row["spatial_replacements"][image])
    _require(dropped == sorted(set(dropped)) and set(dropped) <= blocked - picks
             and added == sorted(set(added)) and set(added) <= picks, where + ": invalid drops or replacements")
    initial = (picks - set(added)) | set(dropped)
    _require(len(initial) == row["spatial_quota_unique"][image], where + ": invalid quota union")
    return record["maps_sha256"], initial, picks


def _audit(root, rows):
    """Stream the two ADE passes in the writer's batch, head, rank-strided image order."""
    roles = ("seq_ade72", "merge_ade72")
    files = [f"selections-{rank}.jsonl" for rank in range(4)]
    for role in roles:
        _require({p.name for p in (root / role).glob("selections-*.jsonl")} == set(files),
                 f"{role}: expected selection JSONLs for ranks 0..3")
    for rank, filename in enumerate(files):
        order = ((m, i) for start in range(rank, 2000, 64) for m in quota._HEADS
                 for i in range(start, min(start + 64, 2000), 4))
        with (root / roles[0] / filename).open("rb") as seq, (root / roles[1] / filename).open("rb") as merge:
            for method, image in order:
                where = f"{filename}/{method} image {image}"
                a, b = seq.readline(), merge.readline()
                _require(a and b, where + ": missing selection")
                left, right = (rows[role][method] for role in roles)
                seq_hash, seq_quota, seq_ids = _selection(a, roles[0], method, image, left)
                alt_hash, alt_quota, alt_ids = _selection(b, roles[1], method, image, right)
                _require(seq_hash == alt_hash, where + ": FP32 map hash mismatch")
                _require(seq_quota == alt_quota, where + ": quota union mismatch")
                changed = len(seq_ids - alt_ids)
                for key in ("spatial_hits", "spatial_teacher_overlap", "spatial_retained_teacher_hits"):
                    _require(abs(left[key][image] - right[key][image]) <= changed,
                             where + ": impossible change in " + key)
            _require(not seq.readline() and not merge.readline(), filename + ": extra selection rows")


def _spatial(rows, results, scores, rates):
    totals = rows["grid"]["spatial_totals"]
    _require(len(totals) == 2000 and all(type(t) is int and (t == 0 or 3 <= t <= 37**2 // 3)
                                         for t in totals), "invalid ADE components")
    data = {m: dict(queries=r["spatial_totals"], correct=r["spatial_hits"]) for m, r in rows.items()}
    hits = ablation_stats._image_counts(data, arms=tuple(rows))
    # Keep the mask sampling frame fixed. Each resample has its own number of
    # crowded images and its own pooled component denominator.
    dense = hits[:, 0] >= 6
    _require(int(dense.sum()) == 852 and int(hits[dense, 0].sum()) == 9188,
             "expected 852 crowded masks and 9188 crowded components")
    _require(hits[:, 1:].max() <= 72, "invalid hit budget")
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
    _audit(root, rows)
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
