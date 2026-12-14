"""Paired frozen LookThere inference on ImageNet-HR, conditional on three sampling seeds."""

import argparse
from hashlib import sha256
import math
from pathlib import Path
import statistics

import numpy as np
import torch

if __package__:
    from . import ablation_stats
    from .coverage_study_stats import _close, _digest, _match, _positive, _read, _require, _run_cli
else:
    import ablation_stats
    from coverage_study_stats import _close, _digest, _match, _positive, _read, _require, _run_cli


_IMAGES, _WORLD, _BATCH, _PATCHES = 5000, 4, 8, 37**2
_SEEDS = (0, 1, 2)
_NATIVE = tuple(f"native{s}" for s in _SEEDS)
_COMPARE = ("threshold", "k16", "k72", "k128", "k136", "k219")
_METHODS = {"native": (*_NATIVE, "threshold"), "fixed": _COMPARE}
_CHECKPOINT = "588fd2cdc4d21450ab7f9e08ba17b350e8e8286e5d4ebcfcade0e36b5610a75b"
_MANIFEST = "498073c22538a6e529adbd143dcfa7b51f0ba37970f1b178b06dc6c5c11a2aaa"
_REFERENCE = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
# Public aggregate audit from PR34, independent of the private row inventory.
_AUDIT = "32f20ea42b7c82de7f747103b686ee7b8ad85141862d409babbc45abaa792d13"
_LABELS = "67d84b2be5f10b0de2ff904ca57a45945ba75d0f6e4059456b2e3db0c6349b92"


def _hits(predictions, labels):
    _require(isinstance(predictions, list) and len(predictions) == len(labels)
             and all(type(y) is int and 0 <= y < 1000 for y in predictions), "invalid HR predictions")
    return [int(y in valid) for y, valid in zip(predictions, labels, strict=True)]


def summary(row: dict, labels: list[list[int]]) -> dict:
    """One hit per image if any annotated class matches the predicted class."""
    n = len(labels)
    k, capacity, fallback = row["k"], row["capacity"], row["fallback"]
    _require(n and all(isinstance(col, list) and len(col) == n for col in (k, capacity, fallback)),
             "incomplete policy columns")
    _require(all(type(a) is int and type(b) is int and 1 <= a <= b <= _PATCHES
                 and type(f) is bool and (not f or a == 1) for a, b, f in zip(k, capacity, fallback)),
             "invalid K, capacity or fallback")
    correct = sum(_hits(row["predictions"], labels))
    return dict(top1_pct=100 * correct / n, correct=correct, mean_k=sum(k) / n,
                mean_capacity=sum(capacity) / n, fallback=sum(fallback),
                sparsity_pct=100 * (1 - sum(k) / (n * _PATCHES)))


def _check_labels(rows):
    _match(rows, dict(row_ids=list(range(_IMAGES))), "HR alignment")
    labels = rows["labels"]
    _require(isinstance(labels, list) and len(labels) == _IMAGES, "incomplete HR labels")
    # PR34 hashes the contiguous 5000 x 1000 boolean matrix, not the JSON lists.
    dense = np.zeros((_IMAGES, 1000), dtype=np.bool_)
    for i, ids in enumerate(labels):
        _require(isinstance(ids, list) and ids and all(type(y) is int and 0 <= y < 1000 for y in ids)
                 and ids == sorted(set(ids)), f"invalid HR labels at row {i}")
        dense[i, ids] = True
    _require(sha256(dense).hexdigest() == _LABELS, "HR labels or order differ from PR34")


def _check_policy(name, row, labels, result):
    fields = {"predictions", "k", "capacity", "fallback", "selection_sha256"}
    _require(row.keys() == fields and all(isinstance(v, list) and len(v) == _IMAGES for v in row.values()),
             f"{name}: incomplete policy rows")
    for digest in row["selection_sha256"]:
        _digest(digest, name + " selection")
    expected = summary(row, labels)
    if name.startswith("k"):
        budget = int(name[1:])
        _require(row["k"] == row["capacity"] == [budget] * _IMAGES and not expected["fallback"],
                 f"{name}: incorrect fixed budget or padding")
    else:
        _check_padding(name, row)
    _require(result.keys() == expected.keys(), f"{name}: unexpected summary fields")
    for key, value in expected.items():
        if type(value) is int:
            _match(result, {key: value}, name)
        else:
            _close(result[key], value, name + " " + key)


def _shards():
    """Recreate contiguous rank shards, including the repeated final image."""
    steps = math.ceil(_IMAGES / (_WORLD * _BATCH))
    ids = np.arange(steps * _WORLD * _BATCH).clip(max=_IMAGES - 1)
    return ids.reshape(_WORLD, steps, _BATCH)


def _check_padding(name, row):
    peak = np.asarray(row["k"])[_shards()].max(axis=(0, 2))
    buckets = np.array([128, 256, 512, _PATCHES])
    capacity = buckets[np.searchsorted(buckets, peak)]
    # Padding duplicates do not have their own entry in per_image.json.
    expected = np.tile(capacity.repeat(_BATCH), _WORLD)[:_IMAGES]
    _require(np.array_equal(row["capacity"], expected), f"{name}: inconsistent global padding")


def _check_parity(probe):
    ranks = probe.get("ranks")
    _require(isinstance(ranks, list) and len(ranks) == _WORLD, "missing four-rank parity evidence")
    for rank, row in enumerate(ranks):
        _match(row, dict(rank=rank, rows=_shards()[rank, 0].tolist()), "parity")
        for key in ("bf16_same_sites_top1_changed", "bf16_threshold_sites_changed"):
            _require(type(row[key]) is int and 0 <= row[key] <= _BATCH, f"invalid parity count {key}")
        for key in ("padding_max_abs", "bf16_selector_max_abs"):
            _require(type(row[key]) in (int, float) and 0 <= row[key] < math.inf, f"invalid parity error {key}")


def _checksums(path):
    pairs = [line.split(maxsplit=1) for line in path.read_text().splitlines()]
    for digest, name in pairs:
        _digest(digest, name)
    return [(name, digest) for digest, name in pairs]


def _inputs(root):
    model, audit, reference = _checksums(root / "inputs.sha256")
    _require(model == ("personal/lookthere90.pt", _CHECKPOINT)
             and audit == ("personal/vits-a3fa659/audit.json", _AUDIT)
             and reference == ("personal/resnet18.pth", _REFERENCE),
             "unexpected inputs.sha256")
    return dict(checkpoint_sha256=_CHECKPOINT, reference_sha256=reference[1],
                manifest_sha256=_MANIFEST, labels_sha256=_LABELS)


def _job(root, role, pins):
    status = (root / f"{role}.status").read_bytes()
    _require(status.strip() == b"0", f"{role}: failed job")
    seals = _checksums(root / f"{role}.sha256")
    paths = [f"{role}.{k}" for k in ("command", "log", "status", "wall")]
    paths += [f"{role}/metrics.json", f"{role}/per_image.json"]
    _require([p for p, _ in seals] == paths and seals[2][1] == sha256(status).hexdigest(),
             f"{role}: invalid status or hash manifest")
    report, metrics_hash = _read(root / paths[-2], seals[-2][1])
    rows, image_hash = _read(root / paths[-1], seals[-1][1])
    _require(report["per_image_sha256"] == image_hash, f"{role}: per-image SHA-256 mismatch")
    _require(rows.keys() == {"row_ids", "labels", "reference", "policies"}, f"{role}: unexpected row fields")
    _check_parity(report["parity"])
    methods = _METHODS[role]
    config = dict(role=role, methods=list(methods), seeds=list(_SEEDS), device="tpu", world_size=_WORLD,
                  images=_IMAGES, architecture="LookThere DINOv2-B/14 reg4", resolution=518,
                  batch_per_chip=_BATCH, workers=4, profile_after_scoring=True, **pins)
    _match(report["config"], config, role)
    _require(report["config"].keys() == config.keys(), f"{role}: unexpected configuration")
    _require(rows["policies"].keys() == report["results"].keys() == set(methods), f"{role}: wrong policies")
    _check_labels(rows)
    for name in methods:
        _check_policy(name, rows["policies"][name], rows["labels"], report["results"][name])

    correct = sum(_hits(rows["reference"], rows["labels"]))
    timing = report["timing"]
    times = ("wall_seconds", "images_per_second", "warmup_seconds", "first_batch_seconds")
    _require(timing.keys() == {*times, "reference_top1_pct"}, f"{role}: unexpected timing fields")
    for field in times:
        _positive(timing[field], role + " " + field)
    _close(timing["images_per_second"], _IMAGES / timing["wall_seconds"], role + " throughput")
    _close(timing["reference_top1_pct"], 100 * correct / _IMAGES, role + " reference accuracy")
    _require(100 * correct / _IMAGES > 20, f"{role}: failed ResNet18 semantic check")
    return rows, report, metrics_hash, image_hash


def _describe(row, labels):
    median, p95 = np.percentile(row["k"], [50, 95]).tolist()
    capacity = sum(row["capacity"])
    padding = capacity - sum(row["k"])
    return dict(**summary(row, labels), observations=len(labels), median_k=median, p95_k=p95,
                mean_padding=padding / len(labels), padding_pct=100 * padding / capacity)


def _variation(policies, scores):
    def disagreement(key):
        values = zip(*(policies[m][key] for m in _NATIVE), strict=True)
        return 100 * sum(len(set(row)) > 1 for row in values) / _IMAGES

    top1 = [scores[m]["top1_pct"] for m in _NATIVE]
    k = [scores[m]["mean_k"] for m in _NATIVE]
    return dict(seed_top1_pct=top1, seed_mean_k=k, top1_range_pp=max(top1) - min(top1),
                top1_sd_pp=statistics.stdev(top1), mean_k_range=max(k) - min(k),
                prediction_disagreement_pct=disagreement("predictions"),
                selection_disagreement_pct=disagreement("selection_sha256"))


def _bootstrap(policies, labels):
    """Use one common image multiplicity matrix for all policies and seeds."""
    methods = _NATIVE + _COMPARE
    hits = [_hits(policies[m]["predictions"], labels) for m in methods]
    counts = torch.tensor([[1] * len(labels), *hits], dtype=torch.float64, device="cpu").T.contiguous()
    totals = ablation_stats._pooled_counts(counts, seed=42)
    # Row zero is the observed split. Only bootstrap replicates enter the quantiles.
    hits_by_method = dict(zip(methods, totals[:, 1:].T, strict=True))
    native_hits = sum(hits_by_method[m] for m in _NATIVE)
    observations = len(_NATIVE) * totals[:, 0]
    rates = {m: 100 * column / totals[:, 0] for m, column in hits_by_method.items()}
    reference = rates["native_avg"] = 100 * native_hits / observations
    family = len(_COMPARE)
    levels = totals.new_tensor([.025, .975, .025 / family, 1 - .025 / family])
    intervals, comparisons = {}, {}
    for name, values in rates.items():
        low, high = values[1:].quantile(levels[:2]).tolist()
        intervals[name] = dict(low_pct=low, high_pct=high)
        if name in _COMPARE:
            # Subtract integer hit totals first so exact ties stay zero at the decision boundary.
            gain = 100 * (len(_NATIVE) * hits_by_method[name] - native_hits) / observations
            low, high, lower, upper = gain[1:].quantile(levels).tolist()
            comparisons[name] = dict(candidate_pct=values[0].item(), reference_pct=reference[0].item(),
                                     gain_pp=gain[0].item(), low_pp=low, high_pp=high,
                                     adjusted_low_pp=lower, adjusted_high_pp=upper)
    design = dict(unit="image", draws=ablation_stats.BOOTSTRAP_DRAWS, seed=42, method="paired percentile",
                  direction="deterministic minus native_avg", interval_pct=95, family_size=family,
                  adjustment="Bonferroni", family_confidence_pct=95, adjusted_interval_pct=100 - 5 / family)
    return design, intervals, comparisons


def compare(root: Path) -> dict:
    pins = _inputs(root)
    data, reports, metrics, images = {}, {}, {}, {}
    for role in _METHODS:
        data[role], reports[role], metrics[role], images[role] = _job(root, role, pins)
    native, fixed = data["native"], data["fixed"]
    labels = native["labels"]
    _require(labels == fixed["labels"] and native["reference"] == fixed["reference"],
             "labels or reference predictions changed between roles")
    _require(native["policies"]["threshold"] == fixed["policies"]["threshold"]
             and reports["native"]["results"]["threshold"] == reports["fixed"]["results"]["threshold"],
             "threshold replay mismatch")
    policies = native["policies"] | fixed["policies"]
    scores = {m: _describe(row, labels) for m, row in policies.items()}
    pooled = {key: [v for m in _NATIVE for v in policies[m][key]]
              for key in ("predictions", "k", "capacity", "fallback")}
    scores["native_avg"] = _describe(pooled, labels * len(_NATIVE))
    design, intervals, comparisons = _bootstrap(policies, labels)
    correct = sum(_hits(native["reference"], labels))
    return dict(scope="Frozen LookThere HR transfer conditional on one checkpoint and three sampling seeds",
                order=list(_METHODS), images=_IMAGES, jobs={r: m["timing"] for r, m in reports.items()},
                reference=dict(correct=correct, top1_pct=100 * correct / _IMAGES),
                parity={r: m["parity"] for r, m in reports.items()},
                metrics_sha256=metrics, per_image_sha256=images,
                evidence=dict(**pins, audit_sha256=_AUDIT, threshold_exact=True, reference_exact=True),
                scores=scores, variation=_variation(policies, scores), bootstrap=design,
                intervals=intervals, comparisons=comparisons,
                improvements=[m for m, c in comparisons.items() if c["adjusted_low_pp"] > 0])


def main():
    _run_cli(argparse.ArgumentParser(description=__doc__), compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
