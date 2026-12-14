"""Paired LookThere component controls. Both training seeds are reported separately."""

import argparse
from hashlib import file_digest, sha256
from pathlib import Path
import re

import torch

if __package__:
    from . import grpo_stats as prior
    from .coverage_study_stats import _digest, _match, _read, _require, _run_cli
else:
    import grpo_stats as prior
    from coverage_study_stats import _digest, _match, _read, _require, _run_cli


_ORDER = ("ea42", "tb42", "eb42", "tc42", "ec42", "td42", "ed42", "te42", "ee42",
          "te43", "ee43", "td43", "ed43", "tc43", "ec43", "tb43", "eb43", "ea43")
_TRAIN_ROLES = tuple(r for r in _ORDER if r.startswith("t"))
_EVAL_ROLES = tuple(r for r in _ORDER if r.startswith("e"))
_COMPONENTS = {"selector", "trunk", "head"}
_UPDATED = {"b": {"selector"}, "c": {"selector", "trunk"}, "d": {"trunk", "head"}, "e": _COMPONENTS}
_PAIRS = tuple((f"e{a}{seed}", f"e{b}{seed}") for seed in (42, 43) for a, b in ("ba", "cb", "ce", "da", "ed"))
_FAMILY = 2 * len(_PAIRS)
_TEN = frozenset(prior._VAL_COUNTS)
_OUTSIDE_N = 4950
_CHECKPOINT = prior.frozen._CHECKPOINT


def _training(role, data, results):
    _require(data.keys() == {"steps", "components_before", "components_after", "order_sha256"},
             role + " training evidence fields")
    prior._training({"steps": data["steps"]}, results, 0.2)
    rng = torch.Generator(device="cpu").manual_seed(int(role[2:]))
    order = torch.randperm(prior._TRAIN, generator=rng, dtype=torch.int64, device="cpu")
    _require(data["order_sha256"] == sha256(order.numpy().tobytes()).hexdigest(), role + " training order")
    before, after = data["components_before"], data["components_after"]
    for state in (before, after):
        _require(state.keys() == _COMPONENTS, role + " component names")
        for name, value in state.items():
            _digest(value, role + " " + name)
    changed = {key for key in _COMPONENTS if before[key] != after[key]}
    _require(changed == _UPDATED[role[1]], role + " unexpected component changes")


def _job(root, role, group):
    """Validate a single sealed trial before the next launch. No later receipts are needed."""
    root = Path(root)
    _require(role in _ORDER and re.fullmatch(r"controls-[0-9a-f]{7}(-r1)?", group), "unknown role or group")
    train = role in _TRAIN_ROLES
    metrics, evidence = f"{role}/metrics.json", f"{role}/evidence.json"
    names = [role + "." + suffix for suffix in ("command", "log", "status", "wall")] + [metrics, evidence]
    if train:
        names.append(role + "/model.pt")
    pairs = prior.frozen._checksums(root / f"{role}.sha256")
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
        _require(sorted(cleanup.read_text().splitlines()) == [f"Completed GRPO cleanup rank={i}" for i in range(4)],
                 role + " incomplete cleanup")
    report, digest = _read(root / metrics, seals[metrics])
    data, evidence_hash = _read(root / evidence, seals[evidence])
    _require(report.keys() == {"config", "model_sha256", "evidence_sha256", "wandb_url", "timing", "results"}
             and report["evidence_sha256"] == evidence_hash, role + " invalid metrics or evidence SHA-256")
    cfg, model = report["config"], report["model_sha256"]
    arm = role[1]
    expected = dict(prior._CONFIG, role=role, arm=arm, seed=int(role[2:]), weight=0.2,
                    updates=0 if arm == "a" else 148)
    _match(cfg, expected, role)
    _require(cfg.keys() == expected.keys() | {"training_digest", "val_digest"}, role + " configuration fields")
    for key in ("training_digest", "val_digest"):
        _digest(cfg[key], key)
    _require(cfg["training_digest"] != cfg["val_digest"], role + " identical split digests")
    _digest(model, role + " model")
    _require((model == _CHECKPOINT) == (arm == "a"), role + " wrong checkpoint")
    prior._timing(role, report["timing"])
    if train:
        _require(seals[role + "/model.pt"] == model, role + " model hash")
        path = root / role / "model.pt"
        if path.exists():
            with path.open("rb") as stream:
                _require(file_digest(stream, "sha256").hexdigest() == model, role + " model bytes")
        _training(role, data, report["results"])
    else:
        _require(data.keys() == report["results"].keys() == prior._SPLITS.keys(), role + " splits")
        for split in prior._SPLITS:
            prior._check_rows(split, data[split], report["results"][split])
    return report, data, digest


def _outside(row, labels, outside):
    """Each native observation keeps the outside membership of its whole image."""
    predictions = row["predictions"]
    observed = outside * (len(labels) // len(outside))
    correct = prior.frozen._hits(predictions, labels)
    ten = [y in _TEN for y in predictions]
    n = sum(observed)
    hits = sum(ok and out for ok, out in zip(correct, observed, strict=True))
    sent = sum(t and out for t, out in zip(ten, observed, strict=True))
    errors = len(labels) - sum(correct)
    false = sum(t and not ok for t, ok in zip(ten, correct, strict=True))
    return dict(outside_n=sum(outside), outside_observations=n, outside_correct=hits,
                outside_top1_pct=100 * hits / n, outside_to_ten=sent, outside_to_ten_pct=100 * sent / n,
                errors=errors, errors_to_ten=false, errors_to_ten_pct=100 * false / errors if errors else None,
                pred_ten=sum(ten), pred_ten_pct=100 * sum(ten) / len(labels))


def _frozen_repeat(rows):
    """Compare corresponding draws, even when the two frozen runs disagree."""
    a, b = (rows[role]["policies"] for role in ("ea42", "ea43"))
    repeat = {}
    for policy in (*prior._NATIVE, *prior._FIXED, "native_avg"):
        methods = prior._NATIVE if policy == "native_avg" else (policy,)
        n = len(rows["ea42"]["labels"]) * len(methods)
        entry = repeat[policy] = dict(observations=n)
        for field, label in (("predictions", "prediction"), ("selection_sha256", "selection")):
            count = sum(x != y for m in methods for x, y in zip(a[m][field], b[m][field], strict=True))
            entry[label + "_disagreements"] = count
            entry[label + "_disagreement_pct"] = 100 * count / n
    return repeat


def _bootstrap(rows, outside):
    """Resample every image jointly across arms. Row zero holds the observed totals."""
    keys = [(e, m) for e in _EVAL_ROLES for m in prior._NATIVE + prior._FIXED]
    hits = [prior.frozen._hits(rows[e]["policies"][m]["predictions"], rows[e]["labels"]) for e, m in keys]
    columns = [[1] * len(hits[0]), *hits]
    if outside is not None:
        columns.append(outside)
        for e in _EVAL_ROLES:
            predictions = [rows[e]["policies"][m]["predictions"] for m in prior._NATIVE]
            columns.append([sum(y in _TEN for y in draw) if out else 0
                            for out, draw in zip(outside, zip(*predictions, strict=True), strict=True)])
    counts = torch.tensor(columns, dtype=torch.float64, device="cpu").T.contiguous()
    totals = prior.ablation_stats._pooled_counts(counts, prior._SEED)
    n, scale = totals[:, 0], len(prior._NATIVE)
    nums = {key: totals[:, i] for i, key in enumerate(keys, 1)}
    native = {e: sum(nums[e, m] for m in prior._NATIVE) for e in _EVAL_ROLES}
    endpoints = {"top1": (native, scale * n)}
    tail = .025 / _FAMILY
    levels = totals.new_tensor([.025, .975, tail, 1 - tail])
    if outside is not None:
        index = 1 + len(keys)
        denominator = scale * totals[:, index]
        _require((denominator > 0).all().item(), "empty outside resample")
        into_ten = {e: totals[:, index + i] for i, e in enumerate(_EVAL_ROLES, 1)}
        endpoints["outside"] = (into_ten, denominator)
    intervals, comparisons = {e: {} for e in _EVAL_ROLES}, {}
    for e in _EVAL_ROLES:
        nums[e, "native_avg"] = native[e] / scale
    for (e, method), values in nums.items():
        low, high = (100 * values[1:] / n[1:]).quantile(levels[:2]).tolist()
        intervals[e][method] = dict(low_pct=low, high_pct=high)
    for cand, ref in _PAIRS:
        for endpoint, (values, denom) in endpoints.items():
            a, b = values[cand], values[ref]
            delta = 100 * (a - b) / denom
            low, high, *bounds = delta[1:].quantile(levels if outside is not None else levels[:2]).tolist()
            pair = dict(candidate_pct=(100 * a[0] / denom[0]).item(), reference_pct=(100 * b[0] / denom[0]).item(),
                        gain_pp=delta[0].item(), low_pp=low, high_pp=high)
            if bounds:
                pair.update(adjusted_low_pp=bounds[0], adjusted_high_pp=bounds[1])
            comparisons[f"{cand}-vs-{ref}_{endpoint}"] = pair
    return intervals, comparisons


def _split(split, rows):
    labels = rows["ea42"]["labels"]
    outside = [_TEN.isdisjoint(ids) for ids in labels] if split == "hr" else None
    if outside is not None:
        _require(sum(outside) == _OUTSIDE_N, "wrong outside HR population")
    scores, assignment = {}, {}
    for role, data in rows.items():
        _require(data["labels"] == labels, role + " unpaired labels")
        scores[role], assignment[role] = {}, {}
        for name, row, targets in prior._policies(data):
            score = prior.frozen._describe(row, targets)
            scores[role][name] = dict(**score, fallback_pct=100 * score["fallback"] / len(targets))
            if outside is not None:
                assignment[role][name] = _outside(row, targets, outside)
    intervals, comparisons = _bootstrap(rows, outside)
    section = dict(images=len(labels), scores=scores, intervals=intervals, comparisons=comparisons,
                   frozen_repeat=_frozen_repeat(rows))
    if outside is not None:
        # PR37-style per-contrast summaries. A lower outside rate is favorable.
        gains = [key for key, pair in comparisons.items()
                 if (pair["adjusted_high_pp"] < 0 if key.endswith("_outside") else pair["adjusted_low_pp"] > 0)]
        section.update(outside=assignment, improvements=gains, qualifying=[
            key for key in gains if scores[key.split("-vs-")[0]]["native_avg"]["sparsity_pct"] >= 90])
    return section


def _group(root):
    inputs = [("personal/lookthere90.pt", _CHECKPOINT), ("personal/vits-a3fa659/audit.json", prior.frozen._AUDIT)]
    _require(prior.frozen._checksums(root / "inputs.sha256") == inputs, "unexpected control inputs")
    commit = (root / "commit").read_text().strip()
    group = Path((root / "ea42.command").read_text().split()[-1]).parent.name
    _require(re.fullmatch("[0-9a-f]{40}", commit) and re.fullmatch(f"controls-{commit[:7]}(-r1)?", group),
             "wrong controls group or commit")
    return group


def compare(root: Path) -> dict:
    root = Path(root)
    group = _group(root)
    jobs, metrics, hashes, rows = {}, {}, {}, {}
    starts, ends, orders = {}, {}, {}
    for role in _ORDER:
        report, data, metrics[role] = _job(root, role, group)
        cfg = report["config"]
        if role == _ORDER[0]:
            pins = {k: cfg[k] for k in ("checkpoint_sha256", "training_digest", "val_digest")}
        _match(cfg, pins, role)
        hashes[role] = report["evidence_sha256"]
        jobs[role] = {k: report[k] for k in ("model_sha256", "timing", "results")}
        jobs[role].update(weight=cfg["weight"], arm=cfg["arm"], seed=cfg["seed"])
        if role in _TRAIN_ROLES:
            starts[role], ends[role] = data["components_before"], data["components_after"]
            orders[role] = data["order_sha256"]
            _require(starts[role] == starts[_TRAIN_ROLES[0]], role + " different starting components")
        else:
            if cfg["arm"] != "a":
                _require(jobs["t" + role[1:]]["model_sha256"] == report["model_sha256"], role + " model mismatch")
            rows[role] = data
    models = {jobs[role]["model_sha256"] for role in _TRAIN_ROLES}
    _require(len(models) == len(_TRAIN_ROLES), "reused model across fits")
    bootstrap = dict(unit="image", draws=prior.ablation_stats.BOOTSTRAP_DRAWS, seed=prior._SEED,
                     method="paired percentile", interval_pct=95, primary="hr", secondary="val",
                     family_size=_FAMILY, adjustment="Bonferroni", family_confidence_pct=95,
                     adjusted_interval_pct=100 - 5 / _FAMILY)
    sections = {s: _split(s, {e: data[s] for e, data in rows.items()}) for s in prior._SPLITS}
    evidence = dict(**pins, labels_sha256=prior.frozen._LABELS, group=group, audit_sha256=prior.frozen._AUDIT,
                    components_before=starts, components_after=ends, order_sha256=orders)
    return dict(scope="Component controls conditional on each training seed and three inference draws",
                order=list(_ORDER), weights=dict.fromkeys(_EVAL_ROLES, 0.2), jobs=jobs, metrics_sha256=metrics,
                evidence_sha256=hashes, evidence=evidence, bootstrap=bootstrap, **sections)


def main():
    _run_cli(argparse.ArgumentParser(description=__doc__), compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
