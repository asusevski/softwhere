"""Join terminal telemetry to synchronized measurements and plot dense pilot outcomes."""

import argparse
import hashlib
from dataclasses import dataclass
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np


PHASES = ["dense", "grpo6", "grpo18", "grpo37"]
LABELS = ["Dense", "GRPO 6", "GRPO 18", "GRPO 37"]
COUNTERS = ["hbm_pct", "tensorcore_pct", "duty_pct"]
INK, GRAY, BLUE, TEAL, RUST = "#112e45", "#486376", "#2356a6", "#047866", "#b74b19"
PALETTE = [BLUE, "#cb7736", TEAL, "#904985", "#555d72", "#bd4250"]


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


@dataclass
class Samples:
    times: np.ndarray
    counters: np.ndarray

    @classmethod
    def read(cls, root):
        readings = {}
        for path in root.glob("*.monitor.ndjson"):
            for r in records(path):
                values = np.asarray([r[k] for k in COUNTERS], dtype=float)
                if values.shape != (3, 4) or not np.logical_and(values >= 0, values <= 100).all():
                    raise ValueError("Invalid four-chip TPU reading")
                readings[r["unix"]] = values
        times = np.asarray(sorted(readings))
        return cls(times, np.asarray([readings[t] for t in times]))

    def window(self, r):
        start = r["started_unix"]
        stop = start + r["timings"]["rank0_seconds"]
        # Remove one terminal refresh at both boundaries. Never use startup or shutdown.
        first, end = np.searchsorted(self.times, [start + .55, stop - .55])
        return self.times[first:end] - start, self.counters[first:end]


def summary(samples, trials):
    aggregates = {}
    for phase in PHASES:
        for arm in ("A", "B"):
            all_windows = []
            for r in trials:
                if (r["phase"], r["arm"]) != (phase, arm):
                    continue
                _, data = samples.window(r)
                if data.size:
                    all_windows.append(data)
            if not all_windows:
                continue
            array = np.concatenate(all_windows)
            med = np.median(array, axis=0)
            aggregates[phase+"-"+arm] = dict(
                samples=len(array), windows=len(all_windows),
                medians=dict(zip(COUNTERS, med.tolist(), strict=True)),
                median_spread_pp=float(np.median(np.ptp(array[:, 2], axis=1))),
                medians_pooled=dict(zip(COUNTERS, np.median(array, axis=(0, 2)).tolist(), strict=True)))
    return aggregates


def panel(title, subtitle, footnote):
    fig = Figure(figsize=(15, 9), facecolor="white")
    fig.text(.055, .946, "SOFTWHERE    /    IMAGENET-1K    /    FOUR-CHIP PILOT", color=TEAL,
             fontsize=11, fontweight="bold")
    fig.text(.055, .886, title, fontsize=24, color=INK, fontweight="bold")
    fig.text(.055, .841, subtitle, color=GRAY, fontsize=13)
    fig.text(.055, .038, footnote, color=GRAY, fontsize=11)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(top=.75, bottom=.135, left=.08, right=.942, hspace=.67, wspace=.24)
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c9d8e3")
        ax.grid(axis="y", c="#e0e9ef", linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GRAY, length=0, pad=6)
    return fig, axes.flat


def monitor_plot(root, output, trials):
    samples = Samples.read(root)
    agg = summary(samples, trials)
    if not agg:
        return
    (output / "monitor.json").write_text(json.dumps(agg, indent=2, allow_nan=False))
    fig, axes = panel("What kept the four chips busy?",
                      "Grey is the reference. Teal is the challenger. Each point represents the median for one chip in one training phase.",
                      "Terminal snapshots, approximately every 0.5 s within timed pairs. The allocator supplies the separate peak memory gate.")
    for ax, name, metric in zip(axes, ["HBM occupancy (%)", "TensorCore utilization (%)",
                                      "Duty cycle (%)", "Per-sample duty spread (pp)"], [*COUNTERS, None], strict=True):
        ax.set_title(name, loc="left", color=INK, weight="bold", pad=11)
        ax.set_xticks(range(4), LABELS)
        if metric:
            ax.set_ylim(0, 105)
        for i, phase in enumerate(PHASES):
            for sign, arm, color in ((-1, "A", "#8295a4"), (1, "B", TEAL)):
                a = agg.get(phase+"-"+arm)
                if not a:
                    continue
                values = a["medians"][metric] if metric else [a["median_spread_pp"]]
                center = i + .155 * sign
                ax.bar(center, np.median(values), width=.26, color=color, alpha=.25)
                ax.scatter(center + np.linspace(-.075, .075, len(values)) if metric else center,
                           values, s=32, color=color)
        if metric is None:
            ax.axhline(5, color=RUST, ls="--", lw=1)
    fig.savefig(output/"utilization.png", dpi=140)
    fig, axes = panel("Memory occupancy during the first matched window",
                      "Four chips per arm. Dotted lines trace the reference. Solid lines trace its challenger.",
                      "Charts begin and end inside each rank-zero timer. Gaps over two seconds are left open. These samples can miss short peaks.")
    for ax, phase, name in zip(axes, PHASES, LABELS, strict=True):
        ax.set_title(name+"   ·   HBM in use (%)", loc="left", color=INK, weight="bold", pad=11)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Elapsed time (s)", color=GRAY)
        for row in trials:
            if row["phase"] != phase or row["pair"] != 1:
                continue
            t, arr = samples.window(row)
            if not len(t):
                continue
            gaps = np.where(np.diff(t) > 2)[0]+1
            for rank in range(4):
                ax.plot(np.insert(t, gaps, np.nan), np.insert(arr[:, 0, rank], gaps, np.nan),
                        lw=1.3, ls=":" if row["arm"] == "A" else "-", color=PALETTE[rank],
                        label=f"Chip {rank}" if row["arm"] == "B" else None)
    if axes[0].get_legend_handles_labels()[1]:
        axes[0].legend(loc="upper right", frameon=False, ncol=4, fontsize=9)
    fig.savefig(output/"hbm-timeline.png", dpi=140)
    return True


def effects(matrix):
    """Descriptive share of total cell variation in a balanced factorial grid."""
    values = np.asarray(matrix, dtype=float)
    if values.shape != (3, 2) or not np.isfinite(values).all():
        raise ValueError("Expected a complete six-cell grid")
    total = values.var()
    if total == 0:
        return None
    a, b = (values.mean(axis=ax).var()/total for ax in (1, 0))
    return [float(a), float(b), max(0., float(1-a-b))]


def optimizer_plot(root, output):
    if not (root/"sweep.json").exists():
        return
    sweep = json.loads((root/"sweep.json").read_bytes())
    if sweep["status"] != "complete":
        return
    tune, verify = sweep["trials"], sweep["confirmations"]
    fig, axes = panel("Which optimizer settings helped at matched exposure?",
                      "Six W&B grid fits on the same 61,440 examples. Every holdout uses five images per class from the training population.",
                      "Factor shares describe these six fits only. The two longer confirmation runs use a separate holdout and fresh initialization.")
    mat = np.array([tune[f"H{i}"]["ce"] for i in range(1, 7)]).reshape(3, 2)
    ax = axes[0]
    ax.set_title("Tuning cross-entropy   ·   lower is better", loc="left", color=INK, weight="bold", pad=11)
    ax.grid(False)
    ax.imshow(mat, cmap="Blues_r", aspect="auto", vmin=mat.min()-.2*np.ptp(mat))
    ax.set_xticks([0, 1], ["Decay 0.01", "Decay 0.02"])
    ax.set_yticks(range(3), ["2.5e−5", "5e−5", "1e−4"])
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"H{2*i+j+1}   {v:.4f}", ha="center", va="center", fontsize=13,
                color=INK if v > mat.min()+.36*np.ptp(mat) else "white")
    ax = axes[1]
    ax.set_title("Share of tuning loss variation (%)", loc="left", color=INK, weight="bold", pad=11)
    shares = effects(mat)
    if shares:
        bars = ax.bar(["Peak learning rate", "Decay", "Interaction"], np.array(shares)*100, color=[TEAL, BLUE, RUST])
        ax.bar_label(bars, fmt="%.2f", color=INK, padding=3)
        ax.set_ylim(0, 114)
    else:
        ax.text(.5, .5, "Identical losses", ha="center")
    ax = axes[2]
    ax.set_title("Training loss   ·   20 equal-exposure bins", loc="left", color=INK, weight="bold", pad=11)
    for tag in sorted(tune):
        path = root / "sweep" / ("tune-"+tag) / "history.ndjson"
        rows = list(records(path))
        curve = np.array([r["train/loss"] for r in rows])
        ax.plot([chunk.mean() for chunk in np.array_split(curve, 20)], label=tag,
                color=PALETTE[int(tag[1])-1], linewidth=1.8)
    ax.set_xticks([0, 4, 9, 14, 19], ["5%", "25%", "50%", "75%", "100%"])
    ax.legend(ncol=3, frameon=False, fontsize=9)
    ax = axes[3]
    ax.set_title("Tuning top-1 (%) and training rate", loc="left", color=INK, weight="bold", pad=11)
    for tag, x in sorted(tune.items()):
        point = (x["ips"], x["top1_pct"])
        ax.scatter(*point, color=PALETTE[int(tag[1])-1], s=70)
        ax.annotate(tag, point, xytext=(6, 3), textcoords="offset points", color=INK)
    ax.set_xlabel("Valid images per second", color=GRAY)
    ax.margins(.17)
    if set(verify) != {"H3", sweep["challenger"]}:
        raise ValueError("Confirmation pair does not match the selected challenger")
    fig.savefig(output/"optimizer.png", dpi=140)
    return True


def decision_plot(root, output, report):
    forecast = report.get("forecast", {})
    if not all(forecast.get(k, {}).get("reference_hours") for k in ("fresh", "continue")):
        return
    if not forecast["fresh"]["selected_hours"]:
        return
    fig, axes = panel("Compute trade-offs and independent validation",
                      "Batch 40 missed the memory gate. Batch 48 was skipped. GRPO curves overlap. Time estimates use paired phase rates.",
                      "Training time excludes validation, startup and saves. Tuning and confirmation use disjoint holdouts. The official validation set remains reserved.")
    ax = axes[0]
    ax.set_title("Busiest chip   ·   peak HBM (%)", loc="left", color=INK, weight="bold", pad=11)
    for phase, label, color in zip(PHASES, LABELS, PALETTE):
        screen = sorted((r["batch"], 100 - r["headroom_pct"]) for r in report["trials"]
                        if r["name"].startswith("batch-"+phase+"-") and r["peak_reliable"]
                        and r["status"] in {"ok", "headroom"})
        if screen:
            x, y = zip(*screen)
            ax.plot(x, y, marker="o", label=label, color=color, lw=1.7, alpha=.85)
    ax.axhspan(90, 100, color="#fae6dc", alpha=.7)
    ax.axhline(90, ls="--", lw=1, color=RUST)
    ax.set_xticks([16, 24, 32, 40, 48])
    ax.set_xlabel("Images per chip", color=GRAY)
    ax.set_ylim(30, 103)
    ax.legend(ncol=2, frameon=False, fontsize=9, loc="lower right")
    ax = axes[1]
    ax.set_title("Compute hours   ·   15 dense and 20 GRPO epochs", loc="left", color=INK, weight="bold", pad=11)
    records = [forecast["fresh"]["reference"], forecast["continue"]["reference"], forecast["fresh"]["selected"]]
    x = np.arange(3)
    bottom = np.zeros(3)
    for p, label, color in zip(PHASES, LABELS, PALETTE):
        y = np.array([r[p] for r in records])
        ax.bar(x, y, bottom=bottom, color=color, width=.65)
        for i in x:
            ax.text(i, bottom[i]+y[i]/2, f"{y[i]:.1f}", color="white", va="center", ha="center", fontsize=10)
        bottom += y
    for i in x:
        ax.text(i, bottom[i]+3, f"{bottom[i]:.1f} h", color=INK, ha="center", weight="bold")
    ax.set_xticks(x, ["Fresh reference", "Resume reference", "Fresh selected"])
    ax.set_ylim(0, max(bottom)*1.18)
    ax = axes[2]
    ax.set_title("Speed gain   ·   paired 95% intervals (%)", loc="left", color=INK, weight="bold", pad=11)
    for i, phase in enumerate(PHASES):
        c = report["comparisons"][phase]
        lo, y, hi = [100*(c[k]-1) for k in ("low", "ratio", "high")]
        ax.plot([lo, hi], [i, i], color=PALETTE[i], lw=3)
        ax.scatter(y, i, s=60, color=PALETTE[i])
        ax.text(hi+1, i, f"+{y:.1f}%", color=INK, va="center")
    ax.axvline(5, color=RUST, ls="--")
    ax.set_xlim(0, max(c["high"]-1 for c in report["comparisons"].values())*100+10)
    ax.set_yticks(range(4), LABELS)
    ax.set_ylim(3.55, -.55)
    ax = axes[3]
    ax.set_title("Independent confirmation   ·   top-1 difference (pp)", loc="left", color=INK, weight="bold", pad=11)
    opt = report["optimizer"]
    if "top1_pp" in opt:
        c = opt["top1_pp"]
        lo, y, hi = [c[k] for k in ("low", "delta", "high")]
        ax.set_yticks([])
        ax.set_ylim(0, 1)
        ax.set_xlim(min(-.6, lo)-.4, max(.1, hi)+.4)
        ax.axvline(0, ymin=.2, ymax=.7, color=GRAY, lw=1)
        ax.axvline(-.5, ymin=.2, ymax=.7, color=RUST, ls="--")
        ax.plot([lo, hi], [.45, .45], color=TEAL, lw=3)
        ax.scatter(y, .45, color=TEAL, s=85)
        ax.text(.5, .82, f"{opt['challenger']} minus H3    {y:+.2f} pp    [{lo:+.2f}, {hi:+.2f}]",
                transform=ax.transAxes, ha="center", color=INK, fontsize=12, weight="bold")
        ax.text(-.5, .1, "−0.50 pp gate", color=RUST, ha="center")
    else:
        ax.axis("off")
        ax.text(.5, .5, "Independent confirmation pending", ha="center", color=GRAY)
    fig.savefig(output/"decision.png", dpi=140)
    return True


def register_diagnostics(output, captions):
    """Only register figures actually rendered during this invocation."""
    manifest = output / "figures.json"
    data = json.loads(manifest.read_bytes())
    data["diagnostics"] = [
        dict(path=name, alt=caption, sha256=hashlib.sha256((output/name).read_bytes()).hexdigest())
        for name, caption in captions.items()
    ]
    manifest.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    output = args.root / "report"
    report = json.loads((output / "report41.json").read_bytes())
    rows = []
    for t in report["trials"]:
        if t["mode"] != "confirm" or not t["name"].startswith("primary-") or not t["safe"]:
            continue
        source = list((args.root/"trials").glob(t["name"]+"-*/result.json"))
        matches = [r for p in source if (r := json.loads(p.read_bytes())).get("digest") == t["digest"]]
        if len(matches) != 1:
            raise ValueError("Cannot uniquely identify a completed measurement")
        rows.append(matches[0])
    captions = {}
    if monitor_plot(args.root, output, rows):
        captions["utilization.png"] = "Per-chip HBM, TensorCore activity, duty and imbalance"
        captions["hbm-timeline.png"] = "Sampled HBM timelines for matched windows"
    if optimizer_plot(args.root, output):
        captions["optimizer.png"] = "Learning rate, decay, cross-entropy and accuracy by screening run"
    if decision_plot(args.root, output, report):
        captions["decision.png"] = "Peak HBM, projected time and paired intervals"
    register_diagnostics(output, captions)


if __name__ == "__main__":
    main()
