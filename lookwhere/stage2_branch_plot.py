"""Plot final-grid branches and historical references from eight local metrics reports."""

import argparse
import json
from pathlib import Path
import tempfile

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from stage2_branch_stats import compare


SEEDS = (42, 43)
SCHEDULES = (
    ("f", "Original fixed", "37 → 37 → 37"),
    ("p", "Original progressive", "6 → 18 → 37"),
    ("g18", "Branch 18", "6 → 18 → 18"),
    ("g37", "Branch 37", "6 → 18 → 37"),
)
INK, MUTED, RULE = "#152F42", "#476174", "#CDDCE5"
COLORS = {42: "#125BA4", 43: "#B64310"}
MARKERS = {42: "o", 43: "D"}


def load_results(root):
    """Use the branch comparison's validation, paired intervals and epoch-three timings."""
    runs = {f"g{grid}r{s}": json.loads((root / f"g{grid}r{s}" / "metrics.json").read_bytes())
            for s in SEEDS for grid in (18, 37)}
    refs = {f"{a}{s}": json.loads((root / "reference" / f"{a}{s}" / "metrics.json").read_bytes())
            for s in SEEDS for a in ("f", "p")}
    report = compare(runs, refs)
    info = report["data"]
    rows, differences, replay = {}, {}, {}
    for seed in SEEDS:
        result = report["seeds"][str(seed)]
        for key, _, _ in SCHEDULES:
            row = (report["jobs"][f"{key}r{seed}"] if key.startswith("g")
                   else report["reference"][f"{key}{seed}"])
            rows[seed, key] = (row["val_top1_pct"], row["ade_small_recall_pct"], row["ade_crowded_recall_pct"],
                               row["train_seconds"], row["eval_seconds"])
        for i, endpoint in enumerate(("val_top1", "ade_small_recall")):
            ci = result["contrasts"][f"{endpoint}/g37-g18"]
            differences[seed, i] = (ci["gain_pp"], ci["low_pp"], ci["high_pp"])
        differences[seed, 2] = (result["descriptive"]["g37-g18"]["ade_crowded_recall_pp"], None, None)

        # Recompute the subset disagreement from ordered hit counts, including offsetting changes.
        audit = result["replay"]
        new, old = runs[f"g37r{seed}"]["ade"], refs[f"p{seed}"]["ade"]
        changed = sum(a != b for a, b, t in zip(new["hits"], old["hits"], new["totals"], strict=True)
                      if t >= info["crowded_min_components"])
        replay[seed] = ((audit["val_mismatched_images"], info["val_count"]),
                        (audit["ade_mismatched_images"], info["ade_images"]),
                        (changed, info["crowded_images"]))

    notes = (
        f"{report['bootstrap_draws']:,} paired whole-image draws. Bonferroni adjustment for two measures per seed. "
        "Intervals quantify image sampling uncertainty with the trained models held fixed.",
        f"ADE20K recall pools {info['components']:,} semantic regions of 3–25 patches across images with at least "
        f"three regions. Crowded images have at least six and contribute {info['crowded_components']:,} regions.",
        f"LookWhere with distance-2 NMS reached {info['nms_small_recall_pct']:.3f}% pooled recall and "
        f"{info['nms_crowded_recall_pct']:.3f}% crowded recall. Historical references and crowded results are descriptive.",
        "A changed row means different top-1 correctness or a different count of regions hit in one image. "
        "Equal counts can hide differences in which regions were hit.",
    )
    return dict(rows=rows, differences=differences, replay=replay, interval_pct=report["interval_pct"], notes=notes)


def _signed(value):
    return ("0.000" if abs(value) < .0005 else f"{value:+.3f}").replace("-", "−")


def make_figure(data):
    """Show paired changes first, then absolute scores and retraining agreement."""
    rows, differences, replay = data["rows"], data["differences"], data["replay"]
    w, h = 1104, 836
    fig = Figure(figsize=(w / 72, h / 72), facecolor="white")

    def label(x, y, text, size=11, color=INK, bold=False, align="left"):
        fig.text(x / w, 1 - y / h, text, fontsize=size, color=color, ha=align,
                 va="center", weight="bold" if bold else "normal")

    def center(x, y, text, color=MUTED, bold=False, size=10.5):
        label(x, y, text, size, color, bold, "center")

    def rule(y):
        fig.add_artist(Line2D([26 / w, 1 - 26 / w], [1 - y / h] * 2, color=RULE, lw=.8,
                              transform=fig.transFigure))

    def band(y, height, left=24):
        fig.add_artist(Rectangle((left / w, 1 - (y + height) / h), (w - 24 - left) / w, height / h,
                                 facecolor="#EFF4F7", transform=fig.transFigure, zorder=-1))

    label(26, 28, "Final training grid   ·   18 × 18 vs 37 × 37", 22, bold=True)
    label(w - 26, 28, "Stage 2 pilot   ·   4 maps   ·   72 patches   ·   NMS distance 2", 11, MUTED, align="right")
    label(26, 56, "Within each seed, both branches resume the same progressive checkpoint after epoch 2 and train for "
          "one more epoch. Both are evaluated at 37 × 37.", 11, MUTED)
    rule(76)
    label(26, 97, "Branch gains in percentage points", 15, bold=True)
    label(w - 26, 97, "Positive values favor training at 37 in the final epoch", 11, MUTED, align="right")
    label(32, 124, "Validation measure", 10.5, MUTED, True)
    center(242, 124, "Seed", bold=True)
    center(333, 124, "37 − 18", bold=True)
    center(623, 124, "←  Favors 18                           Favors 37  →", bold=True)
    center(969, 124, f"{data['interval_pct']:g}% paired interval", bold=True)

    for start in (0, 4):
        band(138 + start * 27, 54)
    ax = fig.add_axes([408 / w, 1 - 300 / h, 425 / w, 162 / h], facecolor="none")
    bounds = [abs(x) for row in differences.values() for x in row if x is not None]
    radius = max(.05, 1.1 * max(bounds))
    ax.set_xlim(-radius, radius)
    ax.set_ylim(5.5, -.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, pad=6, length=0)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=.8)
    ax.axvline(0, lw=1.3, color=MUTED)
    for j, name in enumerate(("Imagenette top-1", "ADE20K pooled recall", "ADE20K crowded recall")):
        label(32, 165 + 54 * j, name, 11, bold=True)
        for i, seed in enumerate(SEEDS):
            pos = 2 * j + i
            y = 151.5 + pos * 27
            color = COLORS[seed]
            point, low, high = differences[seed, j]
            center(242, y, str(seed), color, True, 11)
            center(333, y, _signed(point), color, True, 11.5)
            if low is not None:
                ax.hlines(pos, low, high, color=color, lw=2)
                ax.vlines([low, high], pos - .15, pos + .15, color=color, lw=1.5)
                center(969, y, f"[{_signed(low)},  {_signed(high)}]", INK, size=11)
            else:
                center(969, y, "Descriptive only")
            ax.plot(point, pos, marker=MARKERS[seed], ms=8, color=color, markeredgecolor="white")

    rule(332)
    label(26, 355, "Final validation by training schedule", 15, bold=True)
    label(w - 26, 355, "Scores in percent   ·   time in seconds for epoch 3 only", 11, MUTED, align="right")
    label(34, 381, "Seed", 10.5, MUTED, True)
    label(109, 381, "Run", 10.5, MUTED, True)
    center(365, 381, "Training grids", bold=True)
    columns = (516, 638, 766, 908, 1028)
    for x, title in zip(columns, ("Imagenette top-1", "ADE pooled", "ADE crowded", "Train (s)", "Eval (s)")):
        center(x, 381, title, bold=True)
    rule(492)
    for i, seed in enumerate(SEEDS):
        top = 395 + 98 * i
        band(top + 48, 48, left=97)
        center(51, top + 48, str(seed), COLORS[seed], True, 12)
        for j, (key, name, schedule) in enumerate(SCHEDULES):
            y = top + 12 + 24 * j
            label(109, y, name, 10.8, INK if j < 2 else COLORS[seed], j >= 2)
            center(365, y, schedule)
            for c, (x, value) in enumerate(zip(columns, rows[seed, key], strict=True)):
                center(x, y, f"{value:.3f}" if c < 3 else f"{value:.2f}", INK, size=11)

    rule(600)
    label(26, 622, "Retraining check", 15, bold=True)
    label(192, 622, "New 37 branch minus the original progressive run. Row counts compare the same images in order.",
          11, MUTED)
    columns = (51, 193, 351, 505, 647, 826, 1006)
    names = ("Seed", "Top-1 rows changed", "Top-1 Δ (pp)", "ADE rows changed",
             "Pooled Δ (pp)", "Crowded rows changed", "Crowded Δ (pp)")
    for x, name in zip(columns, names):
        center(x, 651, name, bold=True)
    band(664, 26)
    for i, seed in enumerate(SEEDS):
        y = 677 + 26 * i
        center(51, y, str(seed), COLORS[seed], True, 11)
        for j, (changed, total) in enumerate(replay[seed]):
            center(columns[1 + 2 * j], y, f"{changed:,} / {total:,}", INK, size=11)
            center(columns[2 + 2 * j], y, _signed(rows[seed, "g37"][j] - rows[seed, "p"][j]), INK, size=11)

    rule(722)
    for i, line in enumerate(data["notes"]):
        label(26, 744 + i * 23, line, 10.2, MUTED)
    return fig


def render(root):
    data = load_results(root)
    with tempfile.TemporaryDirectory(dir=root) as tmp, rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = make_figure(data)
        paths = [Path(tmp) / f"sweep.{ext}" for ext in ("png", "pdf")]
        for path in paths:
            fig.savefig(path, dpi=180)
        for path in paths:
            path.replace(root / path.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        render(args.root)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
