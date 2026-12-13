"""Offline transport replay analysis. Pair each trial with FP32 in the same block."""

from collections.abc import Mapping
from datetime import datetime
import hashlib
import math

import torch

if __package__:
    from . import ablation_stats, transport_stats
    from .stage2_transition_stats import summarize
else:
    import ablation_stats
    import transport_stats
    from stage2_transition_stats import summarize


ORDER = ("a1", "b1", "c1", "d1", "d2", "c2", "b2", "a2")
_MODES = {"a": ("fp32", 4), "b": ("uint8", 1), "c": ("bf16", 2), "d": ("fp32", 4)}
_IDS = ("ids18", "ids37", "nms")
_PREDS = ("pred18", "pred37")
_KL = ("kl18", "kl37")
_SWEEP = ("transport", "repeat", "batch_bytes", "native_nms", "warmup_steps")
_canonical = transport_stats._canonical


def _order(runs):
    """Mapping order is supplied by the caller. Verify independent timestamps when available."""
    if not isinstance(runs, Mapping) or tuple(runs) != ORDER:
        raise ValueError(f"Expected replay mapping in order {ORDER}")
    urls = [run["wandb_url"] for run in runs.values() if run.get("wandb_url")]
    if len(set(urls)) != len(urls):
        raise ValueError("Repeated run identity")
    if not any("created_at" in r for r in runs.values()):
        return False
    times = [datetime.fromisoformat(r["created_at"]) for r in runs.values()]
    if any(t.utcoffset() is None for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Expected increasing timezone-aware created_at timestamps in launch order")
    return True


def _validate_evidence(run):
    sizes = transport_stats._SIZES
    if set(run["digests"]) != set(sizes) or set(run["evidence"]) != set(sizes):
        raise ValueError("Expected both splits in digests and evidence")
    for split, n in sizes.items():
        transport_stats._digest(run["digests"][split], split)
        rows = run["evidence"][split]
        other = _PREDS if split == "imagenette" else _KL
        if set(rows) != {*other, *(key + "_sha256" for key in _IDS)}:
            raise ValueError(f"Unexpected {split} evidence fields")
        for key, values in rows.items():
            if not isinstance(values, list) or len(values) != n:
                raise ValueError(f"Invalid {split} {key} rows")
            if key in _PREDS:
                if any(type(x) is not int or not 0 <= x < 10 for x in values):
                    raise ValueError("Invalid predicted class")
            elif key in _KL:
                if any(type(x) not in (float, int) or not 0 <= x <= torch.finfo(torch.float32).max for x in values):
                    raise ValueError("Invalid ADE KL")
            else:
                for value in values:
                    transport_stats._digest(value, key)


def _validate(runs):
    a = runs["a1"]
    base = {k: v for k, v in a["config"].items() if k not in _SWEEP}
    transport_stats._reference(dict(a, config=base))
    if type(base["seed"]) is not int or base["seed"] != 42:
        raise ValueError("Expected the progressive seed-42 reference")
    history = _canonical(a["history"])
    times, cold, summaries, verified = {}, {}, {}, {}
    for role, run in runs.items():
        mode, width = _MODES[role[0]]
        cfg = dict(base, transport=mode, repeat=int(role[1]), warmup_steps=3,
                   batch_bytes=base["batch_size"] * 3 * 518**2 * width)
        if role.startswith("d") or "native_nms" in run["config"]:
            cfg["native_nms"] = role.startswith("d")
        if _canonical(run["config"]) != _canonical(cfg) or _canonical(run["history"]) != history:
            raise ValueError(f"{role}: mismatched config, source or history")
        if run["ade"]["totals"] != a["ade"]["totals"]:
            raise ValueError(f"{role}: ADE component totals are not aligned")
        _validate_evidence(run)
        times[role], cold[role] = transport_stats._times(run, base["world_size"])
        # Avoid bootstrapping identical saved summaries repeatedly. Recompute
        # from raw rows so stale summaries cannot conceal a parity failure.
        for split, n in transport_stats._SIZES.items():
            if any(not isinstance(v, list) or len(v) != n for v in run[split].values()):
                raise ValueError(f"{role}: incomplete {split} rows")
        key = _canonical([run["imagenette"], run["ade"]])
        if key not in summaries:
            if role == "a1":
                transport_stats._check_summary(run)
                summaries[key] = _canonical(run["summary"])
            else:
                scores = summarize(run["imagenette"], run["ade"], seed=base["seed"], k=base["k"])
                summaries[key] = _canonical(scores)
        verified[role] = _canonical(run["summary"]) == summaries[key]
    source = hashlib.sha256(_canonical([base, a["history"]]).encode()).hexdigest()
    return times, cold, verified, source


def _outcomes(runs):
    """Share whole-image draws across roles and grids within each split."""
    paired = {role: {"top1": {}, "recall": {}} for role in ORDER if role[0] != "a"}
    for split, endpoint, columns in [
        ("imagenette", "top1", {"18": "right18", "37": "right37"}),
        ("ade", "recall", {"18": "hits18", "37": "hits37", "nms": "nms_hits"}),
    ]:
        queries = ([1] * transport_stats._SIZES[split] if split == "imagenette"
                   else runs["a1"]["ade"]["totals"])
        keys = [(role, col) for role in runs for col in columns.values()]
        matrix = torch.tensor([queries, *(runs[r][split][c] for r, c in keys)], dtype=torch.float64,
                              device="cpu").T.contiguous()
        pooled = ablation_stats._pooled_counts(matrix, seed=runs["a1"]["config"]["seed"])
        hits = dict(zip(keys, pooled[:, 1:].unbind(1), strict=True))
        levels = pooled.new_tensor([.025, .975])
        for role, results in paired.items():
            for grid, column in columns.items():
                a, b = hits["a" + role[1], column], hits[role, column]
                changes = 100 * (b - a) / pooled[:, 0]
                low, high = torch.quantile(changes[1:], levels).tolist()
                results[endpoint][grid] = dict(reference_pct=float(100 * a[0] / pooled[0, 0]),
                                               candidate_pct=float(100 * b[0] / pooled[0, 0]),
                                               gain_pp=changes[0].item(), low_pp=low, high_pp=high)
    return paired


def _changes(a, b, fields, suffix=""):
    changed = {key: 0 for key in fields}
    any_changed = 0
    for i in range(len(a[fields[0] + suffix])):
        different = False
        for key in fields:
            if a[key + suffix][i] != b[key + suffix][i]:
                changed[key] += 1
                different = True
        any_changed += different
    return dict(**changed, any=any_changed)


def _kl(a, b):
    deltas = [y - x for x, y in zip(a, b, strict=True)]
    return dict(reference_mean=math.fsum(a) / len(a), candidate_mean=math.fsum(b) / len(b),
                changed=sum(d != 0 for d in deltas), mean_delta=math.fsum(deltas) / len(a),
                mean_abs=math.fsum(map(abs, deltas)) / len(a), max_abs=max(map(abs, deltas)))


def _compare(a, b):
    digests, selections, rows, kl = {}, {}, {}, {}
    for split in transport_stats._SIZES:
        digests[split] = a["digests"][split] == b["digests"][split]
        ea, eb = a["evidence"][split], b["evidence"][split]
        selections[split] = _changes(ea, eb, _IDS, "_sha256")
        rows[split] = _changes(a[split], b[split], tuple(a[split]))
        ka, kb = (a[split], b[split]) if split == "imagenette" else (ea, eb)
        kl[split] = {key: _kl(ka[key], kb[key]) for key in _KL}
    predictions = _changes(a["evidence"]["imagenette"], b["evidence"]["imagenette"], _PREDS)
    unequal = [key for key in ("imagenette", "ade", "summary", "digests", "evidence")
               if _canonical(a[key]) != _canonical(b[key])]
    return dict(parity=not unequal, unequal_fields=unequal, digest_match=digests,
                changed_predictions=predictions, changed_selections=selections, changed_rows=rows, kl=kl)


def summarize_replays(mapping):
    """Validate ABCD/DCBA and compute candidate minus same-repeat FP32 estimates.

    Pass records in launch order. Optional UTC-offset ISO created_at fields
    must cover every run. Without them, chronology_verified is false.
    Intervals condition on the fitted model and are pointwise, by image.
    BF16 drift is measured separately from the exact FP32/byte/native gate.
    """
    try:
        chronology = _order(mapping)
        times, cold, verified, source = _validate(mapping)
        sizes = transport_stats._SIZES
        counts = dict(sizes, combined=sum(sizes.values()))
        rates = {r: {s: n / t[s] for s, n in counts.items()} for r, t in times.items()}
        comparisons = _outcomes(mapping)
        for role, row in comparisons.items():
            ref = "a" + role[1]
            speedup = {s: 100 * (times[ref][s] / times[role][s] - 1) for s in counts}
            row.update(_compare(mapping[ref], mapping[role]), reference=ref, speedup_pct=speedup)
        repeats = {m: _compare(mapping[m + "1"], mapping[m + "2"]) for m in _MODES}
        failed = [r for r, row in comparisons.items() if r[0] in "bd" and not row["parity"]]
        if not repeats["a"]["parity"]:
            failed.append("a2")
        result = dict(planned_order=list(ORDER), chronology_verified=chronology, source_sha256=source,
                      rates=rates, elapsed_seconds=times, first_batch_seconds=cold, images=counts,
                      batch_bytes={r: run["config"]["batch_bytes"] for r, run in mapping.items()},
                      comparisons=comparisons, repeat_checks=repeats,
                      parity=not failed, parity_failures=failed, summary_verified=verified,
                      bootstrap_unit="image", bootstrap_seed=42, bootstrap_draws=ablation_stats.BOOTSTRAP_DRAWS,
                      interval_pct=95, interval_method="pointwise paired percentile", kl_unit="nats per image")
        _canonical(result)
        return result
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f"Malformed replay evidence: {exc}") from exc
