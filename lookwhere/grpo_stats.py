"""Paired GRPO continuation study. Bootstrap images jointly across four fits and three draws."""

import argparse
from hashlib import file_digest, sha256
import math
from pathlib import Path
import re

import numpy as np
import torch

if __package__:
    from . import ablation_stats, lookthere_stats as frozen
    from .coverage_study_stats import _close, _digest, _match, _positive, _read, _require, _run_cli
else:
    import ablation_stats
    import lookthere_stats as frozen
    from coverage_study_stats import _close, _digest, _match, _positive, _read, _require, _run_cli


_WEIGHTS = {"e02": 0.2, "e05": 0.5, "e20": 2.0, "e50": 5.0}
_ORDER = tuple(role for e in _WEIGHTS for role in ("t" + e[1:], e))
_NATIVE, _FIXED = ("native0", "native1", "native2"), ("k128", "k136")
_SPLITS = {"hr": 5000, "val": 3925}
_SEED, _TRAIN, _BATCH = 42, 9469, 64
_CONFIG = dict(device="tpu", world_size=4, checkpoint_sha256=frozen._CHECKPOINT, seed=_SEED,
               sampling_seeds=[0, 1, 2], train_images=_TRAIN, val_images=3925, hr_images=5000,
               resolution=518, group_size=8, target_keep=0.1, temperature=0.300007, entropy_coeff=0.2,
               advantage_clip=5.0, min_group_std=0.01, selector_lr=2e-5, extractor_lr=5e-5,
               weight_decay=0.02, optimizer="AdamW", updates=148, global_batch=_BATCH,
               eval_batch_per_rank=8, grid_stages=[6, 18, 37], logit_offset=3.0)
# Sorted Imagenette WNIDs in the reviewed 320 px validation inventory and their ImageNet-1K IDs.
_VAL_COUNTS = {0: 387, 217: 395, 482: 357, 491: 386, 497: 409, 566: 394, 569: 389,
               571: 419, 574: 399, 701: 390}
_PAIRS = ([(e, k, e, "native_avg") for e in _WEIGHTS for k in _FIXED]
          + [(e, m, "e02", m) for e in _WEIGHTS if e != "e02" for m in ("native_avg", *_FIXED)])


def _policies(data):
    """Pool native draws for descriptive statistics only. Resampling keeps each image intact."""
    labels, policies = data["labels"], data["policies"]
    _require(policies.keys() == set(_NATIVE + _FIXED), "unexpected GRPO policies")
    for name in _NATIVE + _FIXED:
        yield name, policies[name], labels
    pooled = {key: [x for name in _NATIVE for x in policies[name][key]]
              for key in ("predictions", "k", "capacity", "fallback")}
    yield "native_avg", pooled, labels * len(_NATIVE)


def summarize(data: dict) -> dict:
    """Return the six PR36 metrics per policy. Native-average counts cover three draws."""
    return {name: frozen.summary(row, labels) for name, row, labels in _policies(data)}


def _check_rows(split, data, results):
    n = _SPLITS[split]
    _require(data.keys() == {"row_ids", "labels", "policies"}, split + " unexpected columns")
    if split == "hr":
        frozen._check_labels(data)
    else:
        _match(data, dict(row_ids=list(range(n)), labels=[[y] for y, count in _VAL_COUNTS.items()
                                                          for _ in range(count)]), "Imagenette validation")
    _match(results, summarize(data), split + " results")
    _require(results.keys() == {*_NATIVE, *_FIXED, "native_avg"}, split + " result methods")
    # Recreate four contiguous rank shards and the maximum valid width on each shared step.
    batch = frozen._BATCH
    ids = np.arange(math.ceil(n / (4 * batch)) * 4 * batch).clip(max=n - 1).reshape(4, -1, batch)
    buckets = np.array([128, 256, 512, 1369])
    sizes = {}
    for name, row in data["policies"].items():
        _require(row.keys() == {"predictions", "k", "capacity", "fallback", "selection_sha256"}
                 and isinstance(row["selection_sha256"], list) and len(row["selection_sha256"]) == n,
                 f"{split} {name} selection evidence")
        for digest, k in zip(row["selection_sha256"], row["k"], strict=True):
            _digest(digest, name + " selection")
            _require(sizes.setdefault(digest, k) == k, "same selection hash with different K")
        if name in _FIXED:
            _require(row["k"] == row["capacity"] == [int(name[1:])] * n and not any(row["fallback"]),
                     name + " incorrect fixed budget")
        else:
            peak = np.asarray(row["k"])[ids].max(axis=(0, 2))
            widths = buckets[np.searchsorted(buckets, peak)]
            _require(np.array_equal(row["capacity"], np.tile(widths.repeat(batch), 4)[:n]),
                     name + " inconsistent global padding")


def _bootstrap(rows, primary):
    """All policies share CPU image indices. Keep integer numerators until after differencing."""
    keys = [(e, m) for e in _WEIGHTS for m in _NATIVE + _FIXED]
    hits = [frozen._hits(rows[e]["policies"][m]["predictions"], rows[e]["labels"]) for e, m in keys]
    counts = torch.tensor([[1] * len(hits[0]), *hits], dtype=torch.float64, device="cpu").T.contiguous()
    totals = ablation_stats._pooled_counts(counts, _SEED)
    # Express each policy on the same three-draw scale. Row zero is the observed split.
    scale = len(_NATIVE)
    denom = scale * totals[:, 0]
    nums = {key: scale * totals[:, i] for i, key in enumerate(keys, 1)}
    for e in _WEIGHTS:
        nums[e, "native_avg"] = sum(nums[e, m] for m in _NATIVE) / scale
    tail = .025 / len(_PAIRS)
    levels = totals.new_tensor([.025, .975, tail, 1 - tail])
    intervals, comparisons = {e: {} for e in _WEIGHTS}, {}
    for (e, m), numerator in nums.items():
        low, high = (100 * numerator[1:] / denom[1:]).quantile(levels[:2]).tolist()
        intervals[e][m] = dict(low_pct=low, high_pct=high)
    for cand, method, ref, base in _PAIRS:
        a, b = nums[cand, method], nums[ref, base]
        delta = 100 * (a - b) / denom
        low, high, *bounds = delta[1:].quantile(levels if primary else levels[:2]).tolist()
        pair = dict(candidate_pct=(100 * a[0] / denom[0]).item(), reference_pct=(100 * b[0] / denom[0]).item(),
                    gain_pp=delta[0].item(), low_pp=low, high_pp=high)
        if primary:
            pair.update(adjusted_low_pp=bounds[0], adjusted_high_pp=bounds[1])
        comparisons[f"{cand}_{method}-vs-{ref}_{base}"] = pair
    return intervals, comparisons


def _split(split, rows):
    scores = {e: {} for e in _WEIGHTS}
    for e, data in rows.items():
        for name, row, labels in _policies(data):
            score = frozen._describe(row, labels)
            scores[e][name] = dict(**score, fallback_pct=100 * score["fallback"] / len(labels))
    intervals, comparisons = _bootstrap(rows, split == "hr")
    section = dict(images=_SPLITS[split], scores=scores, intervals=intervals, comparisons=comparisons)
    if split == "hr":
        section["improvements"] = [key for key, pair in comparisons.items() if pair["adjusted_low_pp"] > 0]
        eligible = {f"{e}_{m}" for e in _WEIGHTS for m in ("native_avg", *_FIXED)
                    if scores[e][m]["sparsity_pct"] >= 90}
        section["qualifying"] = [key for key in section["improvements"] if key.split("-vs-")[0] in eligible]
    return section


_STEP_FIELDS = {"loss", "reward", "gate", "keep", "entropy", "ties", "floored", "adv_abs",
                "selector_norm", "extractor_norm", "fallback", "capacity"}
_TIMED = ("native0", *_FIXED)


def _training(data, results, weight):
    steps = data["steps"]
    _require(data.keys() == {"steps"} and isinstance(steps, list) and len(steps) == math.ceil(_TRAIN / _BATCH)
             and results.keys() == _STEP_FIELDS, "incomplete training evidence")
    for i, step in enumerate(steps):
        _match(step, dict(step=i + 1, valid=min(_BATCH, _TRAIN - i * _BATCH)), "training")
        _require(step.keys() == _STEP_FIELDS | {"step", "valid"}
                 and all(type(step[k]) in (int, float) and math.isfinite(step[k]) for k in _STEP_FIELDS),
                 f"invalid training metrics at step {i + 1}")
        _require(0 <= step["ties"] <= step["floored"] <= 1 and 0 <= step["fallback"] <= 1
                 and 0 <= step["gate"] <= 1 and 1 <= step["keep"] <= step["capacity"] <= 1369
                 and 0 <= step["adv_abs"] <= 5 and step["reward"] <= weight + 1e-6
                 and min(step[k] for k in ("loss", "entropy", "selector_norm", "extractor_norm")) >= 0,
                 f"out-of-range training metrics at step {i + 1}")
    for key in _STEP_FIELDS:
        mean = math.fsum(s[key] * s["valid"] for s in steps) / _TRAIN
        _close(results[key], mean, "valid-weighted " + key)


def _timing(role, timing):
    for key, value in timing.items():
        _positive(value, role + " " + key)
    fields = {"first_batch_seconds", "images_per_second"}
    if role.startswith("t"):
        fields.update(("wall_seconds", "warm_seconds", "warm_images_per_second", "checkpoint_seconds"))
        _close(timing["images_per_second"], _TRAIN / timing["wall_seconds"], role + " train rate")
        _close(timing["warm_images_per_second"], (_TRAIN - 3 * _BATCH) / timing["warm_seconds"],
               role + " warm rate")
        _require(timing["warm_seconds"] <= timing["wall_seconds"], role + " warm window")
    else:
        fields.update(("hr_seconds", "val_seconds", "warmup_seconds"))
        _close(timing["images_per_second"], _SPLITS["hr"] / timing["hr_seconds"], role + " joint rate")
        for method in _TIMED:
            seconds, rate = method + "_seconds", method + "_images_per_second"
            fields.update((seconds, rate))
            _close(timing[rate], _SPLITS["hr"] / timing[seconds], role + " " + method + " rate")
    _require(timing.keys() == fields, role + " unexpected timing fields")


def _group(root):
    expected = [("personal/lookthere90.pt", frozen._CHECKPOINT), ("personal/vits-a3fa659/audit.json", frozen._AUDIT)]
    _require(frozen._checksums(root / "inputs.sha256") == expected, "unexpected GRPO inputs")
    commit = (root / "commit").read_text().strip()
    group = Path((root / "t02.command").read_text().split()[-1]).parent.name
    _require(re.fullmatch("[0-9a-f]{40}", commit) and re.fullmatch(f"grpo-{commit[:7]}(-r1)?", group),
             "wrong GRPO group or commit")
    return group


def _job(root, role, group):
    metrics, evidence = f"{role}/metrics.json", f"{role}/evidence.json"
    names = [role + "." + ext for ext in ("command", "log", "status", "wall")] + [metrics, evidence]
    if role.startswith("t"):
        names.append(role + "/model.pt")
    pairs = frozen._checksums(root / f"{role}.sha256")
    _require([name for name, _ in pairs] == names, role + " invalid manifest")
    seals = dict(pairs)
    command = f"./tpu/run_tpu_dist.sh lookwhere/grpo_study.py --role {role} --output personal/{group}/{role} "
    for key, expected in (("command", command), ("status", "0\n")):
        path = role + "." + key
        raw = (root / path).read_bytes()
        _require(raw == expected.encode() and sha256(raw).hexdigest() == seals[path], role + " invalid " + key)
    wall = (root / f"{role}.wall").read_bytes()
    _require(int(wall) > 0 and sha256(wall).hexdigest() == seals[role + ".wall"], role + " invalid wall")
    cleanup = root / role / "cleanup.txt"
    if cleanup.exists():
        _require(sorted(cleanup.read_text().splitlines()) == [f"Completed GRPO cleanup rank={r}" for r in range(4)],
                 role + " invalid cleanup")

    report, digest = _read(root / metrics, seals[metrics])
    data, evidence_hash = _read(root / evidence, seals[evidence])
    _require(report.keys() == {"config", "model_sha256", "evidence_sha256", "wandb_url", "timing", "results"}
             and report["evidence_sha256"] == evidence_hash, role + " invalid metrics or evidence SHA-256")
    cfg, model = report["config"], report["model_sha256"]
    _digest(model, role + " model")
    _match(cfg, dict(_CONFIG, role=role, weight=_WEIGHTS["e" + role[1:]]), role)
    for key in ("training_digest", "val_digest"):
        _digest(cfg[key], key)
    _timing(role, report["timing"])
    if role.startswith("t"):
        _require(seals.get(role + "/model.pt") == model, role + " model hash")
        path = root / role / "model.pt"
        if path.exists():
            with path.open("rb") as stream:
                _require(file_digest(stream, "sha256").hexdigest() == model, role + " model bytes")
        _training(data, report["results"], cfg["weight"])
    else:
        _require(data.keys() == report["results"].keys() == _SPLITS.keys(), role + " splits")
        for split in _SPLITS:
            _check_rows(split, data[split], report["results"][split])
    return report, data, digest


def compare(root: Path) -> dict:
    group = _group(root)
    jobs, metrics, hashes, configs, rows = {}, {}, {}, {}, {}
    for role in _ORDER:
        report, data, metrics[role] = _job(root, role, group)
        cfg = report["config"]
        configs[role] = cfg
        hashes[role] = report["evidence_sha256"]
        jobs[role] = dict(weight=cfg["weight"], model_sha256=report["model_sha256"],
                          timing=report["timing"], results=report["results"])
        if role in _WEIGHTS:
            _require(jobs["t" + role[1:]]["model_sha256"] == report["model_sha256"], role + " model mismatch")
            rows[role] = data
    models = {jobs[e]["model_sha256"] for e in _WEIGHTS}
    _require(len(models) == 4 and frozen._CHECKPOINT not in models, "reused model across fits")
    pins = {k: configs["t02"][k] for k in ("checkpoint_sha256", "training_digest", "val_digest")}
    _require(pins["training_digest"] != pins["val_digest"], "identical train and validation digests")
    common = {k: v for k, v in configs["t02"].items() if k not in ("role", "weight")}
    for role, config in configs.items():
        _match(config, common, role)
        _require(config.keys() == configs["t02"].keys(), role + " mixed settings")
    bootstrap = dict(unit="image", draws=ablation_stats.BOOTSTRAP_DRAWS, seed=_SEED,
                     method="paired percentile", interval_pct=95, primary="hr", secondary="val",
                     family_size=len(_PAIRS), adjustment="Bonferroni", family_confidence_pct=95,
                     adjusted_interval_pct=100 - 5 / len(_PAIRS))
    sections = {s: _split(s, {e: data[s] for e, data in rows.items()}) for s in _SPLITS}
    return dict(scope="GRPO continuation conditional on four fits, one training seed and three inference draws",
                order=list(_ORDER), weights=_WEIGHTS, jobs=jobs, metrics_sha256=metrics, evidence_sha256=hashes,
                evidence=dict(**pins, labels_sha256=frozen._LABELS, group=group, audit_sha256=frozen._AUDIT),
                bootstrap=bootstrap, **sections)


def main():
    _run_cli(argparse.ArgumentParser(description=__doc__), compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
