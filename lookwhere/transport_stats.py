"""Offline AB/BA check of FP32 versus uint8 input transport on one four-chip host."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re

if __package__:
    from .stage2_transition_stats import summarize
else:
    from stage2_transition_stats import summarize


_ORDER = ("a1", "b1", "b2", "a2")
_ORDERS = {"abba": _ORDER, "baab": ("b1", "a1", "a2", "b2")}
_SIZES = {"imagenette": 3925, "ade": 2000}
_TRANSPORT = {"a": ("fp32", 4), "b": ("uint8", 1)}
_PARITY = ("history", "imagenette", "ade", "summary")


def _canonical(value):
    # Preserve list order, numeric types and signed zero. Reject nonfinite JSON.
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _positive(value, field):
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise ValueError(f"expected positive finite {field}")
    return value


def _digest(value, field):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"invalid SHA256 for {field}")


def _reference(reference):
    c = reference["config"]
    if any(field in c for field in ("transport", "repeat", "batch_bytes", "warmup_steps")):
        raise ValueError("expected the original transition reference, not a transport run")
    protocol = dict(arm="progressive", epoch=2, grids=[18, 37], foveas=4, nms_distance=2, k=72,
                    train_count=9469, val_count=_SIZES["imagenette"], ade_count=_SIZES["ade"],
                    world_size=4, workers=4, batch_size=16, device="tpu")
    for key, value in protocol.items():
        if _canonical(c.get(key)) != _canonical(value):
            raise ValueError(f"unexpected reference {key}")
    for field in ("train", "val", "ade", "checkpoint", "head", "resume"):
        _digest(c.get(field + "_sha256"), field)
    classes = c["classes"]
    if (not isinstance(classes, list) or not all(isinstance(v, str) and v for v in classes)
            or len(classes) != 10 or len(set(classes)) != 10):
        raise ValueError("expected ten distinct reference classes")
    for split, n in _SIZES.items():
        if not reference[split] or any(not isinstance(v, list) or len(v) != n for v in reference[split].values()):
            raise ValueError(f"expected full {split} reference rows")
    history = reference["history"]
    if [(h["epoch"], h["resolution"]) for h in history] != [(1, 6), (2, 18)]:
        raise ValueError("invalid reference history")
    return {field: _canonical(reference[field]) for field in _PARITY}


def _check_summary(reference):
    config = reference["config"]
    scores = summarize(reference["imagenette"], reference["ade"], seed=config["seed"], k=config["k"])
    if _canonical(scores) != _canonical(reference["summary"]):
        raise ValueError("reference summary disagrees with rows")
    for key, value in (("val_top1_pct", scores["top1"]["at37"]),
                       ("ade_small_recall_pct", scores["recall"]["at37"]),
                       ("nms_small_recall_pct", scores["nms_pct"])):
        if value != reference["history"][1][key]:
            raise ValueError(f"reference replay mismatch for {key}")


def _times(run, world_size):
    timing, ranks = run["timing"], run["rank_seconds"]
    if set(ranks) != set(_SIZES):
        raise ValueError("expected both rank_seconds splits")
    elapsed, cold = {}, {}

    def verify(field, expected):
        if not math.isclose(_positive(timing[field], field), expected, rel_tol=1e-10, abs_tol=0):
            raise ValueError(f"{field} disagrees with slowest rank timing")

    for split, images in _SIZES.items():
        values = ranks[split]
        if not isinstance(values, list) or len(values) != world_size:
            raise ValueError(f"missing rank times for {split}")
        elapsed[split] = max(_positive(v, "rank_seconds") for v in values)
        verify(split + "_seconds", elapsed[split])
        verify(split + "_images_per_second", images / elapsed[split])
        key = split + "_first_batch_seconds"
        cold[split] = _positive(timing[key], key)
    # The slowest rank can differ by split. Never average rank or split rates.
    elapsed["combined"] = sum(elapsed.values())
    verify("combined_images_per_second", sum(_SIZES.values()) / elapsed["combined"])
    return elapsed, cold


def _contrast(images, a, b):
    """Same unique workload. Candidate throughput divided by reference equals A time / B time."""
    return {
        "images_per_transport": images, "fp32_seconds": a, "uint8_seconds": b,
        "fp32_images_per_second": images / a, "uint8_images_per_second": images / b,
        "delta_images_per_second": images / b - images / a,
        "speedup_pct": 100 * ((a - b) / b), "time_saved_pct": 100 * ((a - b) / a),
    }


def _compare(runs, reference, order):
    if order not in _ORDERS:
        raise ValueError("order must be abba or baab")
    planned = _ORDERS[order]
    if not isinstance(runs, dict) or set(runs) != set(_ORDER):
        raise ValueError("expected exactly a1, b1, b2, a2")
    expected = _reference(reference)
    times, cold, failures = {}, {}, []
    for name in planned:
        run = runs[name]
        transport, width = _TRANSPORT[name[0]]
        config = dict(reference["config"], transport=transport, repeat=int(name[1]), warmup_steps=3,
                      batch_bytes=reference["config"]["batch_size"] * 3 * 518**2 * width)
        if _canonical(run["config"]) != _canonical(config):
            raise ValueError(f"{name} config does not match protocol and reference")
        for field in _PARITY:
            if _canonical(run[field]) != expected[field]:
                failures.append(f"{name}.{field}")
        if set(run["digests"]) != set(_SIZES):
            raise ValueError(f"{name} requires both split digests")
        for split, digest in run["digests"].items():
            _digest(digest, split)
            if digest != runs["a1"]["digests"][split]:
                failures.append(f"{name}.digests.{split}")
        times[name], cold[name] = _times(run, config["world_size"])
    _check_summary(reference)

    sizes = dict(combined=sum(_SIZES.values()), **_SIZES)
    pairs, totals, spread = {}, {}, {}
    # Order labels follow the queue, but uint8 is always the candidate.
    for repeat, label in enumerate((order[:2], order[2:]), 1):
        a, b = f"a{repeat}", f"b{repeat}"
        pairs[label] = {s: _contrast(n, times[a][s], times[b][s]) for s, n in sizes.items()}
    for split, n in sizes.items():
        # Equal-work repeats: aggregate by total seconds. Also show the
        # sensitivity to equal weighting of paired throughput ratios.
        a, b = (times[t + "1"][split] + times[t + "2"][split] for t in ("a", "b"))
        totals[split] = _contrast(2 * n, a, b)
        x, y = (pair[split]["speedup_pct"] for pair in pairs.values())
        spread[split] = dict(min_speedup_pct=min(x, y), max_speedup_pct=max(x, y),
                             range_pp=abs(x - y), mean_paired_speedup_pct=(x + y) / 2)
    failed = [f"{order}.{s}" for order, p in pairs.items() for s in sizes if p[s]["speedup_pct"] <= 0]
    status = "parity_failed" if failures else "inconsistent_speedup" if failed else "pass"
    return {
        "status": status, "parity": not failures, "parity_failures": failures, "nonpositive": failed,
        "primary": "combined", "pairs": pairs, "totals": totals, "spread": spread,
        "first_batch_seconds": cold, "planned_order": list(planned),
    }


def compare(runs: dict, reference: dict, *, order: str = "abba") -> dict:
    """Compare uint8 against FP32. Only positive gains in both orders on both
    splits and the combined workload with exact output parity pass this pilot.

    Malformed evidence raises ValueError. Parity failures block the decision
    even if measured throughput increased. Totals use the ratio of summed
    times. Spread describes just two paired speedups on the measured host.
    """
    try:
        report = _compare(runs, reference, order)
        _canonical(report)
        return report
    except KeyError as exc:
        raise ValueError(f"missing transport field {exc.args[0]}") from exc
    except (TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("invalid transport record") from exc


def _check_queue(path: Path, order: str) -> None:
    """Check four role lines bracketed by five C-locale date -u timestamps."""
    if not path.is_file():
        raise ValueError("expected a queue log file")
    lines = path.read_text().splitlines()
    if len(lines) != 9 or tuple(lines[1::2]) != _ORDERS[order]:
        raise ValueError("queue log must contain nine lines in the requested order")
    previous = None
    for line in lines[::2]:
        try:
            stamp = datetime.strptime(line, "%a %b %d %H:%M:%S UTC %Y")
        except ValueError:
            raise ValueError("invalid UTC queue date") from None
        # strptime alone ignores a weekday that disagrees with the date.
        if stamp.strftime("%a %b %e %H:%M:%S UTC %Y") != line:
            raise ValueError("invalid UTC queue date")
        if previous is not None and stamp <= previous:
            raise ValueError("queue timestamps must strictly increase")
        previous = stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing a1, b1, b2 and a2")
    parser.add_argument("--reference", type=Path, required=True, help="Original transition metrics.json")
    parser.add_argument("--order", choices=_ORDERS, default="abba", help="Launch order (default: abba)")
    parser.add_argument("--queue-log", type=Path, help="UTC date and role log (required for baab)")
    args = parser.parse_args()
    if args.order == "baab" and args.queue_log is None:
        parser.error("--order baab requires --queue-log")
    try:
        if args.queue_log is not None:
            _check_queue(args.queue_log, args.order)
        runs = {name: json.loads((args.root / name / "metrics.json").read_text()) for name in _ORDERS[args.order]}
        report = compare(runs, json.loads(args.reference.read_text()), order=args.order)
    except OSError:
        parser.error("could not read the reference or all four run files")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
