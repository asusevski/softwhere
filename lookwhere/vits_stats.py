"""Offline ViT-S/14 scoring for the two full transfer jobs in PR #34.

Controls compare grid minus random within one public extractor at the same K.
Matched results stand alone and are conditional on the supplied checkpoint and
source parity. All intervals condition on the fitted model and fixed banks.
"""

import argparse
from hashlib import sha256
from pathlib import Path

from scipy.sparse import csr_matrix
import torch

if __package__:
    from . import ablation_stats, coverage_study_stats as coverage, distillation_stats as prior
    from . import task_gradient_stats as gradient
    from .coverage_study_stats import _canonical, _close, _digest, _match, _positive, _read, _require
else:
    import ablation_stats
    import coverage_study_stats as coverage
    import distillation_stats as prior
    import task_gradient_stats as gradient
    from coverage_study_stats import _canonical, _close, _digest, _match, _positive, _read, _require


_TASKS = ("hr", "ade")
_BUDGETS = (16, 72, 128)
_METHODS = {"controls": ("grid", "random"), "matched": ("lookwhere",)}
_FAMILY = len(_TASKS) * len(_BUDGETS)
_SEED = 42
_CONTROL = "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d"
# PR29's aggregate manifest covers image bytes, ordered positions and labels.
_MANIFEST = "498073c22538a6e529adbd143dcfa7b51f0ba37970f1b178b06dc6c5c11a2aaa"
# Independent SHA-256 of canonical JSON for the 2,000 x 10 validation labels,
# identical in the frozen PR25, PR27, PR30, PR31 and PR32 per-image receipts.
_TARGETS = "176d0aee53a1570506e28a4f29bacb1015d7346914c054b7d42cd14d3d92a94e"


def _hash(value):
    return sha256(_canonical(value).encode()).hexdigest()


def _audit(root):
    audit, digest = _read(root / "audit.json")
    mode, checkpoint = audit["mode"], audit["checkpoint_sha256"]
    _require(mode in _METHODS, "unknown ViT-S evaluation mode")
    _digest(checkpoint, "checkpoint")
    _match(audit, dict(manifest_sha256=_MANIFEST, ade_cross_split_duplicates=9), "audit")
    manifest = audit["manifest"]
    _require(_hash(manifest) == _MANIFEST, "changed PR29 data manifest")
    _match(manifest, dict(ade_seed=_SEED, labels_sha256=prior._LABELS,
                          hr_revision=coverage._TASKS["hr"]["dataset_revision"]), "manifest")
    _require("rows" not in audit, "expected an aggregate audit")
    evidence = dict(audit_sha256=digest, manifest_sha256=_MANIFEST, checkpoint_sha256=checkpoint,
                    origin=audit["origin"])
    reviewed = dict(ade_overlap="review shared JPEGs between the key and query splits")
    if mode == "controls":
        reviewed["checkpoint"] = "supply a local joint ViT-S checkpoint"
        _require(checkpoint == _CONTROL and audit["origin"] == "timm", "expected pinned timm control checkpoint")
        _require(not audit.keys() & {"provenance_sha256", "parity_sha256", "checkpoint"},
                 "unexpected matched evidence on controls")
    else:
        _require(checkpoint != _CONTROL and audit["origin"] in ("author", "reconstruction"),
                 "control checkpoint cannot establish a matched pair")
        _match(audit["checkpoint"], dict(sha256=checkpoint, declared_origin=audit["origin"],
                                        provenance_sha256=audit["provenance_sha256"]), "matched checkpoint")
        for field in ("provenance_sha256", "parity_sha256"):
            _digest(audit[field], "matched " + field)
            evidence[field] = audit[field]
    _match(audit, dict(verified_data_pins=["hr_labels", "ade_labels", "manifest"], evaluator="ViT-S/14",
                       benchmark_ready=False, input_errors=reviewed), "audit")
    lines = (root / "inputs.sha256").read_text().splitlines()
    _require(len(lines) == 1 and len(lines[0].split(maxsplit=1)) == 2
             and lines[0].split()[0] == checkpoint, "wrong inputs.sha256")
    for task in _TASKS:
        status = root / (task + ".status")
        _require(status.is_file() and status.read_text().strip() == "0", task + ": incomplete or failed job")
    evidence["status_verified"] = True
    return mode, evidence


def _job(report, task, mode, evidence):
    cfg = report["config"]
    expected = dict(task=task, mode=mode, device="tpu", vits_study=True, architecture="DINOv2 ViT-S/14 reg4",
                    width=384, grid=37, resolution=518, seed=_SEED, world_size=4, batch_size=16,
                    batch_per_chip=16, workers=4, score_threads=8, native_knn=True, deterministic_knn=True,
                    query_chunk_size=1024, bank_chunk_size=8192, profile_after_scoring=True,
                    budgets=list(_BUDGETS), methods=list(_METHODS[mode]), labels_sha256=prior._LABELS[task],
                    checkpoint_sha256=evidence["checkpoint_sha256"], manifest_sha256=_MANIFEST,
                    audit_sha256=evidence["audit_sha256"], origin=evidence["origin"],
                    bootstrap_unit="image", bootstrap_draws=20_000, neighbor_ties="lowest global bank ID",
                    vote="uniform cosine, lowest class on ties",
                    dataset_revision=coverage._TASKS[task].get("dataset_revision", "ADEChallengeData2016"))
    for key in ("images", "train_count", "neighbors"):
        expected[key] = coverage._TASKS[task][key]
    _match(cfg, expected, task)
    _require(cfg.get("limit") is None and not any(k.endswith("_study") and k != "vits_study"
                                                for k in cfg), task + ": incompatible evaluation")
    if mode == "matched":
        _match(cfg, {k: evidence[k] for k in ("provenance_sha256", "parity_sha256")}, task)
    else:
        _require(not cfg.keys() & {"provenance_sha256", "parity_sha256"}, task + " mixed model identities")
    times = ("extraction_seconds", "scoring_seconds", "warmup_seconds", "first_batch_seconds", "images_per_second")
    job = {k: _positive(report[k], task + " " + k) for k in times}
    _close(job["images_per_second"], cfg["images"] / job["extraction_seconds"], task + " throughput")
    return job


def _hr_consistency(rows):
    """HR is multilabel. A given (image, predicted class) must have one correctness bit."""
    seen = {}
    for row in rows.values():
        for prefix in ("", "cpu_"):
            for i, (pred, hit) in enumerate(zip(row[prefix + "labels"], row[prefix + "correct"], strict=True)):
                _require(seen.setdefault((i, pred), hit) == hit, "inconsistent HR correctness across predictions")


def _validate(task, rows, results, policies):
    _require(set(results) == set(rows) == set(policies), task + ": unexpected policy/budget set")
    counts = ablation_stats._image_counts(rows, arms=policies)
    n, slots, classes = (5000, 1, 1000) if task == "hr" else (2000, 10, 150)
    _require(len(counts) == n and (counts[:, 0] == slots).all(), task + ": incomplete query split")
    banks, cpu = {}, {}
    for j, policy in enumerate(policies, 1):
        row, result = rows[policy], results[policy]
        _digest(row["bank_sha256"], policy + " bank")
        banks[policy] = row["bank_sha256"]
        _match(row, dict(labels_sha256=prior._LABELS[task]), policy)
        hits = int(counts[:, j].sum())
        _match(result, dict(correct=hits, queries=n * slots), policy)
        _close(result["top1_pct"], 100 * hits / (n * slots), policy + " top1")
        _positive(result["knn_seconds"], policy + " kNN")
        _require(not any(k.startswith("spatial_") for k in (*row, *result)), policy + ": unexpected spatial pass")
        _require(isinstance(row["labels"], list) and len(row["labels"]) == n * slots
                 and all(type(y) is int and 0 <= y < classes for y in row["labels"]), policy + " predictions")
        if task == "ade":
            _match(result, dict(keys=201930), policy)
            _require(_hash(row["targets"]) == _TARGETS, policy + " changed ADE validation targets")
            correct = torch.tensor(row["labels"]).view(n, slots) == torch.tensor(row["targets"])
            _require(correct.sum(1).tolist() == row["correct"], policy + " inconsistent ADE labels")
        cpu[policy] = gradient._cpu_check(task, row, result, policy)
    _require(len(set(banks.values())) == len(policies), task + ": duplicate feature bank")
    if task == "hr":
        _hr_consistency(rows)
    return counts, cpu, dict(bank_sha256=banks, labels_sha256=prior._LABELS[task])


def _miou(rows, policies, keep):
    """Pool intersections and unions before taking the mean over present classes in each draw."""
    n = int(keep.sum())
    truth = torch.tensor(rows[policies[0]]["targets"])[keep].flatten()
    offsets = 150 * torch.arange(n).repeat_interleave(10)

    def counts(ids):
        return torch.bincount(ids, minlength=n * 150).view(n, 150)

    actual = counts(offsets + truth)
    columns = []
    for policy in policies:
        pred = torch.tensor(rows[policy]["labels"]).view(-1, 10)[keep].flatten()
        tp = counts((offsets + truth)[pred == truth])
        columns.extend((tp, actual + counts(offsets + pred) - tp))
    # Share one sparse matrix and the same image draws across all policies and budgets.
    matrix = csr_matrix(torch.cat(columns, 1).double().numpy().T)
    rng = torch.Generator(device="cpu").manual_seed(_SEED)
    output = torch.empty(ablation_stats.BOOTSTRAP_DRAWS + 1, len(policies), dtype=torch.double)
    start = 0
    while start < len(output):
        if start == 0:
            weights = output.new_ones(1, n)
        else:
            indices = torch.randint(n, (min(128, len(output) - start), n), generator=rng)
            weights = output.new_zeros(indices.shape)
            weights.scatter_add_(1, indices, torch.ones_like(weights))
        totals = torch.from_numpy(matrix @ weights.numpy().T).T.reshape(len(weights), len(policies), 2, 150)
        hits, union = totals.unbind(2)
        output[start:start + len(weights)] = (hits / union.clamp_min(1)).sum(2) / (union > 0).sum(2)
        start += len(weights)
    return dict(zip(policies, output.T, strict=True))


def _summary(mode, policies, ade, rows, keep, *, hr=None):
    subset = ade[keep]
    rates = dict(ade_top1=coverage._rates(subset, policies), ade_miou=_miou(rows, policies, keep))
    if hr is not None:
        rates["hr_top1"] = coverage._rates(hr, policies)
    scores, comparisons, intervals = {}, {}, {}
    for j, key in enumerate(policies, 1):
        scores[key] = {metric + "_pct": 100 * float(values[key][0]) for metric, values in rates.items()}
        scores[key]["ade_correct"] = int(subset[:, j].sum())
        if hr is not None:
            scores[key]["hr_correct"] = int(hr[:, j].sum())
        if mode == "matched":
            intervals[key] = {}
            for metric, values in rates.items():
                draws = 100 * values[key][1:]
                low, high = torch.quantile(draws, draws.new_tensor([.025, .975])).tolist()
                intervals[key][metric] = dict(low_pct=low, high_pct=high)
    if mode == "controls":
        tail = .025 / _FAMILY
        for k in _BUDGETS:
            grid, random = f"grid_k{k}", f"random_k{k}"
            pair = comparisons[grid] = {}
            for metric, values in rates.items():
                interval = pair[metric] = coverage._contrast(values, grid, random)
                if hr is not None and metric in ("hr_top1", "ade_top1"):
                    gains = 100 * (values[grid][1:] - values[random][1:])
                    low, high = torch.quantile(gains, gains.new_tensor([tail, 1 - tail])).tolist()
                    interval.update(adjusted_low_pp=low, adjusted_high_pp=high)
    return dict(images=len(subset), ade_queries=int(subset[:, 0].sum()), ade_keys=201930, scores=scores,
                comparisons=comparisons, intervals=intervals)


def compare(root: Path) -> dict:
    """Read only aggregate provenance, job reports and per-image scores. No checkpoint loading."""
    mode, evidence = _audit(root)
    policies = tuple(f"{m}_k{k}" for k in _BUDGETS for m in _METHODS[mode])
    hashes, per_image, jobs, counts, rows, cpu, results = {}, {}, {}, {}, {}, {}, {}
    for task in _TASKS:
        folder = root / task
        report, hashes[task] = _read(folder / "metrics.json")
        jobs[task] = _job(report, task, mode, evidence)
        _digest(report["per_image_sha256"], task)
        rows[task], per_image[task] = _read(folder / "per_image.json", report["per_image_sha256"])
        results[task] = report["results"]
        counts[task], cpu[task], evidence[task] = _validate(task, rows[task], results[task], policies)
        seal = root / (task + ".sha256")
        if seal.is_file():
            lines = seal.read_text().splitlines()
            sealed = {path: h for h, path in map(str.split, lines)}
            _require(len(lines) == len(sealed), task + ": duplicate receipt entry")
            _match(sealed, {f"{task}/metrics.json": hashes[task], f"{task}/per_image.json": per_image[task],
                            f"{task}.status": sha256((root / (task + ".status")).read_bytes()).hexdigest()}, task)
    full = torch.ones(2000, dtype=torch.bool)
    transfer = _summary(mode, policies, counts["ade"], rows["ade"], full, hr=counts["hr"])
    for key, score in transfer["scores"].items():
        _close(results["ade"][key]["sample_miou_pct"], score["ade_miou_pct"], key + " sampled mIoU", 2e-5)
    transfer.update(jobs=jobs, hr_queries=len(counts["hr"]),
                    cpu_sensitivity={p: {t: cpu[t][p] for t in _TASKS} for p in policies})
    keep = full.clone()
    keep[prior._EXCLUDE] = False
    reduced = _summary(mode, policies, counts["ade"], rows["ade"], keep)
    reduced.update(excluded_indices=prior._EXCLUDE, banks_fixed=True)
    bootstrap = dict(unit="image", draws=ablation_stats.BOOTSTRAP_DRAWS, seed=_SEED, interval_pct=95,
                     method="paired percentile" if mode == "controls" else "percentile")
    if mode == "controls":
        scope = "Diagnostic grid and random controls with the public timm extractor and native CLS/register tokens"
        bootstrap.update(direction="grid minus random", primary=["hr_top1", "ade_top1"], adjustment="Bonferroni",
                         family_size=_FAMILY, family_confidence_pct=95, adjusted_interval_pct=100 - 5 / _FAMILY)
    else:
        scope = "Standalone LookWhere scores conditional on the supplied matched pair, parity fixture and local protocol"
    return dict(mode=mode, scope=scope, order=list(_TASKS), metrics_sha256=hashes, per_image_sha256=per_image,
                evidence=evidence, bootstrap=bootstrap, transfer=transfer, leave_nine_out=reduced)


def main():
    coverage._run_cli(argparse.ArgumentParser(description=__doc__), compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
