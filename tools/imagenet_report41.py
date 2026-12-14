"""Offline PR41 analysis. Read trial receipts and publish only aggregate evidence."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from tools.imagenet_schedule import workload
from tools.imagenet_trace41 import parser_warnings
from tools import imagenet_sweep41 as sweep


PLAN = workload()
PHASES = ("dense", "grpo6", "grpo18", "grpo37")
LABELS = ("Dense", "GRPO 6", "GRPO 18", "GRPO 37")
LEVELS = list(sweep._GRID.values())
DRAWS, SEED = 20_000, 42
PLOTS = ("perf_step_latency.png", "xprof_dashboard.png", "xprof_roofline.png")
VARIANTS = ("reference", "scheduled", "prefetch", "compile", "compile-step", "bf16", "defer", "pack", "combined")


def _read(path):
    return json.loads(path.read_bytes())


def _finite(value):
    return (type(value) in (int, float) or isinstance(value, np.floating)) and math.isfinite(value)


def _numbers(d):
    return {k: v for k, v in d.items() if _finite(v) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_./-]*", k)
            and not re.search(r"(?:secret|password|credential|token|key|label|target|sample|path|auth)", k, re.I)}


def _url(value):
    return value if isinstance(value, str) and re.fullmatch(r"https://[\w.-]+/[\w./%=-]+", value) else None


def _headroom(row):
    peaks, caps = row["peak_gib"], row["capacity_gib"]
    if all(_finite(p) and _finite(c) and 0 < p <= c for p, c in zip(peaks, caps)):
        return 100 * (1 - max(p/c for p, c in zip(peaks, caps)))
    return None


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _valid_window(spec, result):
    """Offline check of the synchronized denominator and every rank, including masked tails."""
    identity = ("phase", "variant", "batch", "images", "mode", "pair", "arm", "seed", "features",
                "lr", "weight_decay", "warmup", "name")
    if (result.get("status") != "ok" or any(result.get(k) != spec.get(k) for k in identity)
            or not re.fullmatch("[a-f0-9]{64}", result.get("digest", ""))
            or not all(_finite(result.get(k)) for k in ("loss", "seconds", "ips"))
            or result["seconds"] <= 0 or result["ips"] <= 0 or not isinstance(result.get("timings"), dict)):
        return False
    if spec["mode"] in ("smoke", "restore") and result.get("replay_verified") != 1:
        return False
    n, batch = spec["images"], spec["batch"]
    full, tail = divmod(n, 4 * batch)
    times = result["timings"]
    durations = [times.get(f"rank{i}_seconds") for i in range(4)]
    counts = [times.get(f"rank{i}_images") for i in range(4)]
    expected = [full * batch + min(batch, max(0, tail - i * batch)) for i in range(4)]
    return (all(map(_finite, counts)) and counts == expected
            and result.get("updates") == full + bool(tail)
            and all(_finite(t) and t > 0 for t in durations)
            and math.isclose(max(durations), result["seconds"], rel_tol=1e-5)
            and math.isclose(result["ips"] * result["seconds"], n, rel_tol=1e-5))


def _trials(root):
    """Never put the private spec, predictions, free-form exceptions or absolute paths in the report."""
    trials = []
    for path in sorted(root.rglob("spec.json")):
        if "wandb" in path.relative_to(root).parts or path.is_symlink():
            continue
        spec = _read(path)
        if spec.get("phase") not in PHASES or spec.get("variant") not in VARIANTS:
            continue
        directory = path.parent
        result_path = directory / "result.json"
        result = _read(result_path) if result_path.is_file() and not result_path.is_symlink() else {}
        keys = ("mode", "phase", "variant", "arm", "pair", "batch", "images")
        if spec.get("mode") not in {"smoke", "screen", "confirm", "profile", "tune", "verify", "restore"}:
            continue
        if (spec["arm"] not in {"A", "B", "trial"} or spec["batch"] not in (16, 24, 32, 40, 48)
                or not all(type(spec[k]) is int for k in ("pair", "batch", "images", "offset", "seed", "warmup"))
                or not all(_finite(spec[k]) for k in ("lr", "weight_decay"))):
            raise ValueError("Invalid public trial settings")
        row = {k: spec[k] for k in keys}
        row.update({k: spec.get(k) for k in ("offset", "seed", "warmup", "lr", "weight_decay")})
        row["features"] = sorted(f for f in spec.get("features", []) if f in VARIANTS)
        row["name"] = spec["name"] if re.fullmatch(r"[\w.-]+", spec["name"]) else f"trial-{len(trials)}"
        row["status"] = "ok" if _valid_window(spec, result) else "invalid" if result else "missing"
        if re.fullmatch("[a-f0-9]{64}", result.get("digest", "")):
            row["digest"] = result["digest"]
        for k in ("seconds", "ips", "loss", "top1_pct", "top5_pct", "ce", "probe_seconds", "updates", "start_update",
                  "rank_imbalance_pct", "trace_count", "keep", "capacity"):
            row[k] = result.get(k) if _finite(result.get(k)) else None
        for key in ("peak_gib", "capacity_gib", "rank_step_seconds"):
            a = result.get(key)
            row[key] = [x if _finite(x) else None for x in a] if isinstance(a, list) and len(a) == 4 else [None]*4
        scopes = result.get("peak_scope")
        allowed = ("runtime_process", "xprof_probe", "xprof_lifetime", "unavailable")
        row["peak_scope"] = (scopes if isinstance(scopes, list) and len(scopes) == 4
                             and all(s in allowed for s in scopes) else [])
        receipt_path = directory / "receipt.json"
        receipt = _read(receipt_path) if receipt_path.is_file() and not receipt_path.is_symlink() else {}
        sealed = True
        for filename, key in (("spec.json", "spec_sha256"), ("result.json", "result_sha256")):
            file = directory / filename
            if key not in receipt or not file.is_file() or file.is_symlink():
                sealed = False
            elif receipt[key] != _sha(file):
                raise ValueError(f"Altered {filename}")
        if receipt and receipt.get("status") != "ok":
            status = receipt.get("status")
            row["status"] = status if status in {"aborted", "timeout", "worker_failed", "missing_cleanup",
                "invalid_result", "headroom", "missing_peak", "partial_profile", "oom", "skipped_prefetch"} else "failed"
        elif not sealed or type(receipt.get("exit_code")) is not int or receipt["exit_code"] != 0:
            row["status"] = "unverified"
        row["wall_seconds"] = receipt.get("wall_seconds") if _finite(receipt.get("wall_seconds")) else None
        row["headroom_pct"] = _headroom(row)
        scopes = row["peak_scope"]
        row["peak_reliable"] = (len(scopes) == 4 and set(scopes) <= {"runtime_process", "xprof_lifetime"}
                                and row["headroom_pct"] is not None
                                and ("xprof_lifetime" not in scopes or (row["probe_seconds"] or 0) > 0))
        smoke = (receipt.get("scope") == "smoke" and row["mode"] in ("smoke", "restore")
                 and "xprof_probe" in scopes and "unavailable" not in scopes
                 and row["headroom_pct"] is not None and (row["probe_seconds"] or 0) > 0)
        if row["status"] == "ok" and not (row["peak_reliable"] or smoke):
            row["status"] = "missing_peak"
        row["safe"] = row["status"] == "ok" and row["peak_reliable"] and row["headroom_pct"] >= 10 - 1e-10
        row["timings"] = _numbers(result.get("timings", {}))
        row["xprof"] = _numbers(result.get("xprof", {}))
        row["run_url"] = _url(result.get("run_url"))
        row["profile_url"] = _url(result.get("profile_url"))
        row["profile_complete"] = result.get("profile_complete") is True
        if row["mode"] == "profile" and row["status"] == "ok" and not (
                row["profile_complete"] and row["images"] == 20 * row["batch"] and row["warmup"] == 3):
            row["status"], row["safe"] = "partial_profile", False
        if row["mode"] == "profile":
            row["trace_limit_warnings"] = parser_warnings(root, directory)
        row["_dir"] = directory
        trials.append(row)
    if not trials:
        raise ValueError("No ImageNet trial specs found")
    return trials


def _setting(row):
    return row["batch"], row["variant"], tuple(sorted(row.get("features", [])))


def _paired(rows):
    """Resample whole matched windows. The decision uses every observed pair, never the mean alone."""
    pairs = {}
    for row in rows:
        if row["status"] != "ok":
            continue
        key = row["pair"], row["arm"]
        if key in pairs:
            return {"decision": "duplicate pair"}
        pairs[key] = row
    if set(pairs) != {(i, arm) for i in range(1, 7) for arm in "AB"}:
        return {"decision": "incomplete"}
    arms = [[pairs[i, a] for i in range(1, 7)] for a in "AB"]
    a, b = arms
    if (any(x["images"] != 7680 or x["seed"] != SEED for x in a+b)
            or any(x["offset"] != y["offset"] for x, y in zip(a, b))
            or any(len({_setting(x) for x in arm}) != 1 for arm in arms)
            or _setting(a[0]) != (16, "reference", ())
            or min(np.diff(sorted(x["offset"] for x in a))) < 7680):
        return {"decision": "unmatched"}
    if a[0].get("name", "").startswith("sync-") and any(not x.get("digest") or x["digest"] != y.get("digest")
                                                         for x, y in zip(a, b)):
        return {"decision": "state mismatch"}
    ta, tb = np.array([[t["seconds"] for t in arm] for arm in arms])
    ratios = np.array([y["ips"]/x["ips"] for x, y in zip(a, b)])
    draws = np.random.default_rng(SEED).integers(0, 6, size=(DRAWS, 6))
    low, high = np.quantile(ta[draws].sum(1) / tb[draws].sum(1), [.025, .975])
    safe = all(t["safe"] for t in a+b)
    decision = "unsafe" if not safe else "B" if (ratios > 1.05).all() else "A"
    return dict(decision=decision, ratios=ratios.tolist(), ratio=ta.sum()/tb.sum(), low=low, high=high,
                median_interval=[min(ratios), max(ratios)],
                a_ips=7680/ta.mean(), b_ips=7680/tb.mean(), batch=b[0]["batch"], variant=b[0]["variant"],
                features=b[0].get("features", []), a_safe=all(t["safe"] for t in a))


def _history(path):
    """Read the PR40 journal without repairing or modifying it. Roll back superseded steps."""
    rows = {}
    if path.is_dir():
        path = path / "history.ndjson"
    with path.open("rb") as f:
        for line in f:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith(b"\n"):
                    raise
                break
            step = event["step"]
            while rows and next(reversed(rows)) > step:
                rows.popitem()
            rows.setdefault(step, {}).update(event)
    checkpoints = [i for i, r in rows.items() if "checkpoint/seconds" in r]
    committed = max(checkpoints, default=0)
    pointer = path.parent / "recovery" / "latest.json"
    if pointer.exists():
        committed = _read(pointer)["completed"]
    if type(committed) is not int or not 0 <= committed <= PLAN["total"]["updates"]:
        raise ValueError("Invalid PR40 recovery update")
    windows = [dict(step=i, loss=r["train/loss"], images=r["train/window_images"], ips=r["train/images_per_second"])
               for i, r in rows.items() if "train/images_per_second" in r]
    if not windows or any(not all(map(_finite, w.values())) or w["ips"] <= 0 or w["images"] <= 0 for w in windows):
        raise ValueError("Invalid PR40 training windows")
    elapsed = sum(w["images"]/w["ips"] for w in windows)
    vals = [r["val/seconds"] for r in rows.values() if "val/seconds" in r]
    warm = [w for w in windows if w["step"] > 100]
    warm_ips = sum(w["images"] for w in warm) / sum(w["images"]/w["ips"] for w in warm) if warm else None
    return dict(windows=windows, committed=committed, last=windows[-1]["step"], seconds=elapsed, warm_ips=warm_ips,
                ips=sum(w["images"] for w in windows)/elapsed, validations=len(vals),
                val_seconds=sum(vals), checkpoints=len(checkpoints),
                checkpoint_seconds=sum(rows[i]["checkpoint/seconds"] for i in checkpoints))


def _forecast(compares, history):
    """Keep the original exposure ledger fixed even when batch changes optimizer step counts."""
    warm = PLAN["warm"]["updates"]
    stage = [0, warm] + [warm+s["stop_update"] for s in PLAN["rl"]["stages"]]
    def exposure(i):
        return i * PLAN["global_batch"] - (i // PLAN["per_epoch"]["updates"]) * PLAN["per_epoch"]["padding"]

    output = {}
    for label, start in (("fresh", 0), ("continue", history["committed"] if history else None)):
        if start is None:
            continue
        counts = {p: exposure(end)-exposure(min(end, max(begin, start)))
                  for p, begin, end in zip(PHASES, stage, stage[1:])}
        item = {"examples": counts}
        for policy in ("reference", "selected"):
            hours = {}
            for p, n in counts.items():
                c = compares[p]
                arm = "a" if policy == "reference" else c["decision"].lower()
                ips = c.get(arm+"_ips") if arm in ("a", "b") else None
                hours[p] = n / ips / 3600 if ips else None if n else 0.
            item[policy] = hours
            item[policy+"_hours"] = sum(hours.values()) if None not in hours.values() else None
        total, per_epoch = PLAN["total"]["updates"], PLAN["per_epoch"]["updates"]
        saves = {100, *stage[1:], *range(2000, total+1, 2000), *range(per_epoch, total+1, per_epoch)}
        count = sum(s > start for s in saves)
        val_count = 35 - start//per_epoch + int(start == 0)
        item["pr40_cadence"] = dict(writes=count, validations=val_count,
            checkpoint_hours=count*history["checkpoint_seconds"]/history["checkpoints"]/3600
            if history and history["checkpoints"] else None,
            validation_hours=val_count*history["val_seconds"]/history["validations"]/3600
            if history and history["validations"] else None)
        output[label] = item
    return output


def _paired_images(control, candidate):
    """Use only private local holdout correctness and CE. Release aggregate intervals."""
    def load(row):
        with np.load(row["_dir"] / "predictions.npz", allow_pickle=False) as z:
            ids, hits, ce = (z[k] for k in ("rows", "correct", "ce"))
        if (ids.shape != (5000,) or hits.shape != ids.shape or ce.shape != ids.shape
                or not np.issubdtype(ids.dtype, np.integer) or len(np.unique(ids)) != len(ids)
                or not np.isin(hits, (0, 1)).all() or not np.isfinite(ce).all() or (ce < 0).any()
                or not math.isclose(100*hits.mean(), row["top1_pct"], abs_tol=1e-5)
                or not math.isclose(float(ce.mean(dtype=np.float64)), row["ce"], abs_tol=1e-5)):
            raise ValueError("Invalid confirmation aggregates or row coverage")
        order = ids.argsort()
        return ids[order], np.column_stack((hits[order], ce[order])).astype(float)
    left, a = load(control)
    right, b = load(candidate)
    if not np.array_equal(left, right):
        raise ValueError("Confirmation sets differ")
    return sweep._bootstrap(b, a)


def _optimizer(root, rows):
    summary = _read(root/"sweep.json") if (root/"sweep.json").exists() else {}
    elapsed = summary.get("elapsed_seconds")
    result = {"decision": "inconclusive", "elapsed_seconds": elapsed if _finite(elapsed) else None}
    tune, verify = {}, {}
    for r in rows:
        if r["mode"] not in ("tune", "verify"):
            continue
        if r["status"] != "ok":
            return result
        level = r["lr"], r["weight_decay"]
        if level not in LEVELS or not all(_finite(r[k]) for k in ("top1_pct", "ce")):
            return result
        group = tune if r["mode"] == "tune" else verify
        label = f"H{LEVELS.index(level)+1}"
        if label in group or r["seed"] != SEED or r["phase"] != "dense":
            return result
        group[label] = dict(r, eligible=r["safe"])
    if len(tune) != 6 or any(r["images"] != 61440 for r in tune.values()):
        return result
    if len({_setting(t) for t in [*tune.values(), *verify.values()]}) != 1:
        return result
    result["decay_ce_deltas"] = [tune[f"H{i+1}"]["ce"]-tune[f"H{i}"]["ce"] for i in (1, 3, 5)]
    if not tune["H3"]["safe"] or not any(r["safe"] for k, r in tune.items() if k != "H3"):
        return result
    challenger = result["challenger"] = sweep._challenger(tune)
    if set(verify) != {"H3", challenger} or any(r["images"] != 245760 for r in verify.values()):
        return result
    a, b = verify["H3"], verify[challenger]
    published = summary.get("bootstrap")
    ci = published
    if all((r["_dir"] / "predictions.npz").is_file() for r in (a, b)):
        ci = _paired_images(a, b)
        if published and ci != published:
            raise ValueError("Paired bootstrap differs from the sweep receipt")
    if not ci or (ci["images"], ci["draws"], ci["seed"], ci["confidence_pct"]) != (5000, DRAWS, SEED, 95):
        return result
    for key, metric in (("top1_pp", "top1_pct"), ("ce", "ce")):
        if not math.isclose(ci[key]["delta"], b[metric]-a[metric], abs_tol=2e-5):
            raise ValueError("Unmatched sweep point estimates")
        result[key] = {k: float(ci[key][k]) for k in ("delta", "low", "high")}
    result["rate_ratio"] = b["ips"]/a["ips"]
    choice = sweep._decision(tune, verify, challenger, ci)
    if summary.get("status") == "complete":
        if result["elapsed_seconds"] is None or not 0 < result["elapsed_seconds"] <= 14400:
            return result
        if summary["challenger"] != challenger or summary["recommendation"] != choice["recommendation"]:
            raise ValueError("Sweep decision disagrees with evidence")
        result.update(decision=choice["recommendation"], gates=choice["gates"])
    return result


def analyze(root, history40=None):
    rows = _trials(root)
    history = _history(history40) if history40 else None
    winners = _read(root/"winner.json") if (root/"winner.json").exists() else {}
    compares = {}
    for key in (*PHASES, "sync"):
        matches = [t for t in rows if t["mode"] == "confirm" and t["phase"] == ("dense" if key == "sync" else key)
                   and t["name"].startswith("sync-") == (key == "sync")]
        c = compares[key] = _paired(matches)
        if key in winners and c["decision"] in ("A", "B"):
            win = winners[key]
            setting = _setting(c) if c["decision"] == "B" else (16, "reference", ())
            if _setting(win) != setting or not math.isclose(win["ips"], c[c["decision"].lower()+"_ips"], rel_tol=1e-5):
                raise ValueError("Winner does not match paired trials")
    for t in rows:
        candidate = compares[t["phase"]]
        if t["mode"] != "profile":
            continue
        reference = (16, "reference", ())
        if t["arm"] == "A":
            if _setting(t) != reference:
                raise ValueError("Invalid reference profile")
            setting = "Reference"
        elif _setting(t) == reference:
            setting = "Repeat of A"
        elif "batch" in candidate and _setting(t) == _setting(candidate):
            setting = "Selected" if candidate["decision"] == "B" else "Challenger"
        elif "batch" in candidate:
            raise ValueError("Profile does not match paired setting")
        else:
            setting = "Unverified"
        t["profile_setting"] = setting
    counts = Counter(t["name"] for t in rows)
    dense = compares["dense"]
    setting = _setting(dense) if dense["decision"] == "B" else (16, "reference", ())
    fixed = dense["decision"] in ("A", "B") and all(
        _setting(r) == setting for r in rows if r["mode"] in ("tune", "verify")
    )
    optimizer = _optimizer(root, rows) if fixed else {"decision": "inconclusive"}
    return dict(trials=rows, status=dict(Counter(t["status"] for t in rows)),
                retries=sum(n-1 for n in counts.values()), comparisons=compares, history40=history,
                forecast=_forecast(compares, history), optimizer=optimizer,
                bootstrap=dict(draws=DRAWS, seed=SEED, confidence_pct=95,
                               rate_unit="matched window", confirmation_unit="image"))


# Fixed point coordinates keep PDF and PNG labels aligned, independent of host DPI.
W, H = 1152, 792
INK, MUTED, LINE, LIGHT = "#112E45", "#496377", "#D3E0E7", "#F0F5F8"
BLUE, TEAL, RUST = "#2557A0", "#00786B", "#A43E18"


def fmt(x, precision=2):
    return f"{x:,.{precision}f}" if _finite(x) else "—"


class Page:
    def __init__(self, title, subtitle):
        self.fig = Figure(figsize=(W/72, H/72), dpi=144, facecolor="white")
        self.title = title
        self.text(36, 27, "SOFTWHERE    /    PR 41    /    IMAGENET-1K", 11, TEAL, True)
        self.text(1116, 27, "LookThere   ·   DINOv2-B/14 reg4   ·   518 px   ·   4 × TPU v6e   ·   Seed 42",
                  11, MUTED, right=True)
        self.text(36, 62, title, 24, INK, True)
        self.text(36, 94, subtitle, 12, MUTED)
        self.rect(36, 112, 1080, 1, LINE)

    def rect(self, x, y, width, height, color):
        self.fig.add_artist(Rectangle((x/W, 1-(y+height)/H), width/W, height/H,
                                      transform=self.fig.transFigure, color=color, lw=0))

    def text(self, x, y, value, size=12, color=INK, bold=False, right=False):
        self.fig.text(x/W, 1-y/H, str(value), va="center", ha="right" if right else "left",
                      color=color, fontsize=size, weight="bold" if bold else "normal")

    def section(self, y, title, note=""):
        self.text(36, y, title, 15, INK, True)
        self.text(1116, y, note, 11, MUTED, right=True)

    def table(self, y, edges, headings, rows, spacing=30):
        for i, values in enumerate([headings, *rows]):
            pos = y + i*spacing
            if i % 2:
                self.rect(36, pos-spacing/2, 1080, spacing, LIGHT)
            for j, (x, value) in enumerate(zip(edges, values, strict=True)):
                self.text(x, pos, value, 10.5 if not i else 11.5, MUTED if not i else INK,
                          not i or j == 0, right=j > 0)

    def axes(self, left, top, width, height):
        ax = self.fig.add_axes([left/W, 1-(top+height)/H, width/W, height/H])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10.5)
        ax.grid(axis="y", color=LINE, lw=.75)
        ax.set_axisbelow(True)
        return ax

    def footer(self, i, n):
        self.rect(36, 746, 1080, 1, LINE)
        self.text(36, 768, "Disposable performance and optimizer pilots    ·    The 35-epoch fit remains incomplete",
                  10.5, MUTED)
        self.text(1116, 768, f"{i}   /   {n}", 11, INK, True, True)


def _paired_page(data):
    p = Page("Matched throughput by training phase",
             "Six disjoint 7,680-image windows per comparison. A runs the reference at 16 images per rank. B runs the screened challenger.")
    p.section(139, "Paired speed ratios", "B / A    ·    Each window alternates which arm runs first")
    keys = (*PHASES, "sync")
    names = (*LABELS, "Dense sync")
    rows = []
    for name, key in zip(names, keys):
        c = data["comparisons"][key]
        setting = f"{c['variant']} × {c['batch']}" if "batch" in c else "—"
        rows.append([name, setting, *(fmt(v, 3) for v in c.get("ratios", [None]*6)), c["decision"]])
    p.table(171, [45, 341, 428, 516, 604, 692, 780, 868, 1105],
            ["Phase", "Challenger × batch/rank", *[f"Pair {i}" for i in range(1, 7)], "Selected arm"], rows, 31)
    p.text(36, 363, "Select B only if all six ratios exceed 1.05 and all chips retain at least 10% headroom. Dense sync isolates valid-count scheduling.", 11, MUTED)
    p.section(408, "Rate from total images divided by total elapsed time", "Global valid images/s    ·    Slowest synchronized rank")
    ax = p.axes(157, 448, 436, 194)
    ax.grid(False)
    ax.axvline(1, color=MUTED, lw=1)
    ax.axvline(1.05, color=RUST, ls="--", lw=1.5)
    ax.set_yticks(range(5), names)
    ax.set_ylim(4.5, -.5)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel("Aggregate speed ratio    ·    Dashed line at 1.05", color=MUTED, labelpad=9)
    rates = []
    for i, key in enumerate(keys):
        c = data["comparisons"][key]
        if "ratio" in c:
            col = TEAL if c["decision"] == "B" else BLUE
            ax.hlines(i, c["low"], c["high"], color=col, lw=3)
            ax.scatter(c["ratio"], i, color=col, s=50, zorder=3)
        rates.append([names[i], fmt(c.get("a_ips")), fmt(c.get("b_ips")), fmt(c.get("ratio"), 3),
                      f"{fmt(c.get('low'), 3)} – {fmt(c.get('high'), 3)}"])
    for i, row in enumerate([["Phase", "A", "B", "B / A", "95% interval"], *rates]):
        for j, (x, value) in enumerate(zip([644, 802, 884, 955, 1110], row)):
            p.text(x, 429+i*38.8, value, 11, MUTED if not i else INK, not i, j != 0)
    p.text(36, 717, "Intervals use 20,000 paired window resamples with seed 42. Batch changes alter update counts. These timings do not establish quality parity.", 11, MUTED)
    return p


def _screen_page(data):
    p = Page("Batch scaling and isolated changes",
             "Screening uses matched input counts. Markers show the measured rate for each safe trial. Missing or excluded runs are never drawn as zero.")
    rows = [r for r in data["trials"] if r["mode"] == "screen"]
    p.section(141, "Reference batch ladder", "Global valid images/s    ·    Horizontal axis gives images per rank")
    for j, (phase, name) in enumerate(zip(PHASES, LABELS)):
        left = 36+274*j
        p.text(left, 173, name, 12, INK, True)
        ax = p.axes(left+42, 195, 207, 129)
        points = sorted((t["batch"], t["ips"]) for t in rows if t["phase"] == phase and t["variant"] == "reference"
                        and t["status"] == "ok" and t["safe"])
        if points:
            ax.plot(*zip(*points), "o-", color=TEAL, lw=1.8, ms=5)
        ax.set_xticks([16, 24, 32, 40, 48])
        ax.set_xlim(14, 50)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(4))
    p.section(388, "Throughput by implementation", "Each cell gives images/s and per-rank batch in parentheses")
    table = []
    for variant in VARIANTS:
        cells = []
        for phase in PHASES:
            options = [r for r in rows if r["variant"] == variant and r["phase"] == phase]
            safe = [r for r in options if r["status"] == "ok" and r["safe"]]
            if safe:
                t = max(safe, key=lambda x: x["ips"])
                cells.append(f"{fmt(t['ips'])}  ({t['batch']})")
            else:
                cells.append("excluded" if options else "—")
        table.append([variant, *cells])
    p.table(422, [45, 410, 634, 861, 1105], ["Variant", *LABELS], table, 28)
    p.text(36, 708, "Reference cells show the fastest safe batch. Combined trials use compatible changes. A prefetch flag alone cannot demonstrate overlap.", 11, MUTED)
    return p


def _profile_page(data):
    p = Page("Allocator peaks and independent XProf traces",
             "A is the reference. B records the setting shown in the table. Three warmup and five recorded steps run separately from throughput timing.")
    profiles = {(t["phase"], t["arm"]): t for t in data["trials"] if t["mode"] == "profile"}
    top, bottom = [], []
    for k, label in zip(PHASES, LABELS):
        for arm in "AB":
            row = profiles.get((k, arm), {})
            name = f"{label}  {arm}"
            caps = row.get("capacity_gib", [None]*4)
            cap = fmt(caps[0]) if len(set(caps)) == 1 else " / ".join(fmt(c, 1) for c in caps)
            scope = set(row.get("peak_scope", []))
            source = {"runtime_process": "Runtime", "xprof_probe": "Probe", "xprof_lifetime": "Lifetime"}
            src = source.get(next(iter(scope)), "—") if len(scope) == 1 else "Mixed" if scope else "—"
            top.append([name, row.get("profile_setting", "—"), row.get("batch", "—"), *(fmt(x) for x in row.get("peak_gib", [None]*4)),
                        cap, fmt(row.get("headroom_pct")), src])
            x = row.get("xprof", {})
            metrics = [fmt(x.get(key)) for key in ("perf/mean_step_ms", "xprof/peak_hbm_gib",
                       "xprof/duty_cycle_pct", "xprof/hbm_bw_gibs", "xprof/roofline_efficiency_pct")]
            trace = "Partial" if row else "—"
            if row.get("profile_complete") and row.get("status") == "ok":
                warnings = row.get("trace_limit_warnings")
                trace = "Unknown" if warnings is None else "Partial" if warnings else "Complete"
            bottom.append([name, *metrics, fmt(row.get("rank_imbalance_pct")), trace])
    p.section(138, "All-rank allocation peaks", "GiB per chip    ·    Headroom is the minimum across the four chips")
    p.table(169, [45, 239, 310, 390, 470, 550, 630, 860, 973, 1105],
            ["Phase", "Setting", "Batch", "Rank 0", "Rank 1", "Rank 2", "Rank 3", "Capacity (GiB)", "Free (%)", "Source"], top, 25)
    p.text(36, 396, "Only runtime process peaks and XProf lifetime peaks qualify for selection. A probe window alone can miss earlier allocations.", 10.5, MUTED)
    p.section(432, "Rank-zero XProf", "Step timing and allocator peak refer to the dedicated trace")
    p.table(461, [45, 273, 423, 542, 688, 830, 966, 1105],
            ["Phase", "Step (ms)", "Peak (GiB)", "Duty (%)", "HBM (GiB/s)", "Roofline (%)", "Skew (%)", "Trace"], bottom, 25)
    p.text(36, 692, "Partial traces hit the one-million-event limit or lack steps. Rank-zero teardown increases skew. Rate estimates use separate jobs.", 11, MUTED)
    p.text(36, 716, "HBM bandwidth and roofline efficiency describe data movement and compute. Neither measures occupied capacity.", 11, MUTED)
    return p


def _timing_page(data):
    p = Page("Measured time and four-rank headroom",
             "Confirmation only. Rows average six successful windows per arm. Durations are host wait or dispatch on the slowest rank and can overlap device work.")
    p.section(143, "Per-window timing in seconds", "Setup and the separate memory probe are outside the rate denominator")
    times, memory = [], []
    for phase, label in zip(PHASES, LABELS):
        for arm in "AB":
            subset = [r for r in data["trials"] if r["mode"] == "confirm" and r["phase"] == phase
                      and r["arm"] == arm and r["status"] == "ok" and not r["name"].startswith("sync-")]
            def stat(key, field=None, fn=np.mean):
                vals = [(r[field] if field else r).get(key) for r in subset]
                return float(fn(vals)) if vals and all(_finite(v) for v in vals) else None

            name = f"{label}  {arm}"
            parts = [stat(k, "timings") for k in ("loader", "transfer", "update", "metrics", "sync")]
            times.append([name, len(subset), *(fmt(v, 3) for v in [*parts, stat("seconds"), stat("probe_seconds")]),
                          fmt(stat("wall_seconds"))])
            peaks = [[t["peak_gib"][i] for t in subset] for i in range(4)]
            memory.append([name, *(fmt(max(a)) if a and all(a) else "—" for a in peaks),
                           fmt(stat("headroom_pct", fn=min)), fmt(stat("rank_imbalance_pct", fn=max)),
                           fmt(stat("keep")), fmt(stat("capacity"))])
    p.table(175, [45, 195, 284, 399, 507, 625, 728, 858, 973, 1106],
            ["Phase", "n", "Loader", "Transfer", "Update", "Stats", "Sync", "Measured", "Probe", "Job wall"], times, 25)
    p.section(421, "Allocation high-water marks", "Maximum GiB per chip    ·    Minimum free capacity    ·    Maximum rank skew")
    p.table(458, [45, 270, 378, 486, 594, 722, 843, 966, 1105],
            ["Phase", "Rank 0", "Rank 1", "Rank 2", "Rank 3", "Free (%)", "Skew (%)", "Mean K", "Padded K"], memory, 25)
    p.text(36, 697, "Skew is the slowest rank’s elapsed time above the four-rank mean. Job wall includes process startup, warmup, evidence collection and shutdown.", 11, MUTED)
    p.text(36, 720, "A dash indicates missing evidence. Selection requires process or allocator lifetime peaks on all four ranks.", 11, MUTED)
    return p


def _forecast_page(data):
    p = Page("Time budget for the proposed schedule",
             "Projected accelerator job hours use paired, unprofiled valid-image rates. The exposure budget follows 15 dense epochs and 20 GRPO epochs.")
    wall = [r["wall_seconds"] for r in data["trials"] if r["wall_seconds"] is not None]
    p.section(143, "Measured pilot costs", f"Recorded job wall   {fmt(sum(wall)/3600 if wall else None)} h    ·    Includes failures with receipts")
    costs = []
    for mode in ("screen", "confirm", "profile", "tune", "verify", "smoke", "restore"):
        rows = [t for t in data["trials"] if t["mode"] == mode]
        if not rows:
            continue
        def total(key, timings=False):
            x = [(r["timings"] if timings else r).get(key) for r in rows]
            return fmt(sum(v for v in x if _finite(v)), 1) if any(map(_finite, x)) else "—"
        costs.append([mode, len(rows), sum(t["status"] != "ok" for t in rows),
                      total("setup_including_warmup", True), total("warmup", True), total("validation", True),
                      total("seconds"), total("probe_seconds"), total("wall_seconds")])
    p.table(175, [45, 191, 295, 424, 550, 692, 829, 947, 1106],
            ["Job", "Runs", "Excluded", "Setup (s)", "Warmup (s)", "Validation (s)", "Window (s)", "Probe (s)", "Wall (s)"],
            costs, 24)
    h = data["history40"]
    p.section(393, "Training windows only", "Continuation uses the last recorded PR40 checkpoint" if h else "No PR40 journal supplied")
    fresh, cont = data["forecast"]["fresh"], data["forecast"].get("continue", {})
    forecasts = []
    for key, name in [*zip(PHASES, LABELS), ("total", "Total")]:
        row = [name]
        for plan in (fresh, cont):
            n = plan.get("examples", {})
            row.append(fmt(sum(n.values()) if n and key == "total" else n.get(key), 0))
            for choice in ("reference", "selected"):
                value = plan.get(choice+"_hours") if key == "total" else plan.get(choice, {}).get(key)
                row.append(fmt(value))
        forecasts.append(row)
    p.table(427, [45, 313, 434, 559, 820, 960, 1106],
            ["Phase", "Fresh images", "Ref (h)", "Selected (h)", "Remaining images", "Ref (h)", "What-if (h)"],
            forecasts, 28)
    p.text(36, 605, "Only the reference supports resume. The what-if column applies selected speeds to remaining images. GRPO rates use initial weights.", 11, MUTED)
    p.section(645, "Costs outside the projection", f"{data['retries']} repeated trial names   ·   {sum(data['status'].values())} trials in the inventory")
    if h:
        notes = []
        for name, label in (("fresh", "Fresh"), ("continue", "Continuation")):
            rates = data["forecast"][name]["pr40_cadence"]
            notes.append(f"{label}    {rates['writes']} saves ≈ {fmt(rates['checkpoint_hours'])} h    ·    {rates['validations']} validations ≈ {fmt(rates['validation_hours'])} h")
        p.text(36, 671, "      /      ".join(notes), 11.5, INK, True)
    p.text(36, 697, "Overhead scenarios use PR40 cadence and mean costs. Setup includes warmup and cold compilation. Dashes indicate unreported durations.", 11, MUTED)
    p.text(36, 719, "Retries and interruptions need a separate allowance. Remaining host lifetime requires a verified expiry.", 11, MUTED)
    return p


def _sweep_page(data):
    o = data["optimizer"]
    p = Page("Dense optimizer pilot",
             "Six fresh seed-42 fits use 61,440 training images each. Both holdouts come from the training split. Official validation is excluded from selection.")
    p.section(142, "Tuning and verification", f"Separate 5,000-image holdouts   ·   H3 is the reference   ·   Sweep elapsed   {fmt(o.get('elapsed_seconds'), 1)} s")
    rows = []
    for mode in ("tune", "verify"):
        for i, (lr, wd) in enumerate(LEVELS, 1):
            opts = [r for r in data["trials"] if (r["mode"], r["lr"], r["weight_decay"]) == (mode, lr, wd)]
            if mode == "verify" and not opts:
                continue
            r = opts[0] if len(opts) == 1 and opts[0]["status"] == "ok" else {}
            rows.append([("Tune" if mode == "tune" else "Verify")+f"   H{i}", f"{lr:.2g}", f"{wd:.2f}",
                         fmt(r.get("ce"), 4), fmt(r.get("top1_pct")), fmt(r.get("top5_pct")),
                         fmt(r.get("ips")), fmt(r.get("headroom_pct"))])
    p.table(175, [45, 292, 391, 536, 661, 791, 933, 1106],
            ["Fit", "Peak LR", "Decay", "Holdout CE", "Top-1 (%)", "Top-5 (%)", "Images/s", "Min. free (%)"], rows, 26)
    p.section(423, "Descriptive decay effects", "Change in tuning CE from 0.01 to 0.02 decay at a fixed learning rate")
    for i, lr in enumerate((2.5e-5, 5e-5, 1e-4)):
        x = 36+i*366
        p.rect(x, 451, 346, 47, LIGHT)
        p.text(x+14, 475, f"Peak LR {lr:.2g}", 12, MUTED)
        delta = o.get("decay_ce_deltas", [None]*3)[i]
        p.text(x+328, 475, f"{delta:+.4f}" if delta is not None else "—", 15, TEAL, True, True)
    p.section(539, "Independent confirmation", "245,760 training examples each    ·    5,000 held-out images    ·    20,000 paired draws")
    if "top1_pp" in o:
        for i, (key, title) in enumerate((("top1_pp", "Top-1 (pp)"), ("ce", "Cross-entropy"))):
            v = o[key]
            p.text(36, 580+i*34, title, 12, INK, True)
            p.text(208, 580+i*34, f"{v['delta']:+.4f}     [ {v['low']:+.4f}, {v['high']:+.4f} ]", 13, BLUE, True)
        p.text(610, 580, f"{o['challenger']} minus H3    ·    Paired 95% intervals", 12, MUTED)
        p.text(610, 614, f"Speed ratio   {o['rate_ratio']:.3f}×     ·     Recommendation   {o['decision']}", 13, TEAL, True)
    else:
        p.text(36, 594, "Incomplete or unmatched evidence. No optimizer recommendation.", 13, RUST, True)
    p.text(36, 667, "Require lower tuning CE, a top-1 lower bound of at least −0.5 pp, at least 95% of H3 throughput, safe memory and a preferred confirmation score.", 11, MUTED)
    p.text(36, 700, "Intervals resample images with seed 42. One fit per setting cannot quantify seed variability or establish full-run accuracy.", 11, MUTED)
    return p


def _history_page(h):
    p = Page("PR40 at interruption",
             "Historical training windows reconstructed from the local journal. Replayed updates supersede entries beyond the restored checkpoint.")
    for i, (title, value) in enumerate([("Last logged update", fmt(h["last"], 0)), ("Checkpoint", fmt(h["committed"], 0)),
                                       ("Planned updates", "700,665"), ("Window images/s", fmt(h["ips"]))]):
        x = 36 + 272*i
        p.rect(x, 139, 259, 78, LIGHT)
        p.text(x+14, 160, title, 11, MUTED, True)
        p.text(x+14, 192, value, 19, TEAL, True)
    steps = [r["step"] for r in h["windows"]]
    for i, (key, label) in enumerate((("loss", "Training cross-entropy"), ("ips", "Global valid images/s"))):
        x = 36 + 555*i
        y = [r[key] for r in h["windows"]]
        p.text(x, 267, label, 14, INK, True)
        p.text(x+514, 267, "Latest   "+fmt(y[-1], 4 if not i else 2), 12, BLUE, True, True)
        ax = p.axes(x+66, 294, 427, 219)
        ax.plot(steps, y, lw=1.4, color=TEAL if i else BLUE, marker="." if len(steps)<60 else None)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.set_xlabel("Completed updates", size=11, color=MUTED, labelpad=8)
    p.section(594, "Recorded wall time", f"After update 100   ·   {fmt(h['warm_ips'])} valid images/s   ·   Checkpoints and validation excluded")
    p.table(628, [45, 356, 505, 665, 821, 1105], ["Source", "Windows", "Train (h)", "Validations", "Val (s)", "Checkpoint writes (s)"],
            [["PR40", len(steps), fmt(h["seconds"]/3600), h["validations"], fmt(h["val_seconds"]), fmt(h["checkpoint_seconds"])]])
    p.text(36, 710, "The training rate divides total logged valid images by the sum of their window durations. This partial trajectory cannot establish endpoint accuracy.", 11, MUTED)
    return p


def write_report(data, output):
    output.mkdir(parents=True, exist_ok=True)
    panels, media = [], []
    pages = [_paired_page(data), _screen_page(data), _timing_page(data), _profile_page(data),
             _forecast_page(data), _sweep_page(data)]
    if data["history40"]:
        pages.append(_history_page(data["history40"]))
    pdf = output / "report41.pdf"
    with PdfPages(pdf, metadata={"Title": "ImageNet-1K throughput and optimizer pilot", "CreationDate": None}) as doc:
        for n, page in enumerate(pages, 1):
            page.footer(n, len(pages))
            path = output / f"review-{n}.png"
            page.fig.savefig(path, dpi=144)
            doc.savefig(page.fig)
            panels.append(dict(path=path.name, alt=page.title, sha256=_sha(path)))
    for i, t in enumerate(data["trials"]):
        if t["mode"] != "profile":
            continue
        for name in PLOTS:
            src = t["_dir"]/"profile"/name
            if src.is_file() and not src.is_symlink():
                dst = output / f"{t['phase']}-{t['arm']}-{i}-{name}"
                shutil.copyfile(src, dst)
                media.append(dict(path=dst.name, alt=f"{t['phase']} arm {t['arm']} {t['profile_setting']} {name[:-4].replace('_', ' ')}",
                                  sha256=_sha(dst)))
    public = dict(data, trials=[{k: v for k, v in t.items() if not k.startswith("_")} for t in data["trials"]])
    figures = dict(panels=panels, media=media, pdf=dict(path=pdf.name, sha256=_sha(pdf)))
    for name, obj in [("report41.json", public), ("figures.json", figures)]:
        (output/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history40", type=Path)
    args = parser.parse_args()
    with mpl.rc_context({"pdf.fonttype": 42, "text.parse_math": False}):
        write_report(analyze(args.root, args.history40), args.output)


if __name__ == "__main__":
    main()
