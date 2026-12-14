"""Plot the frozen Stage 2 spacing sweep from ROOT/{f42,p42,p43,f43}/metrics.json."""

import argparse
import json
from pathlib import Path
import tempfile

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from spacing_stats import RUNS, compare


DISTANCES = (1, 2, 3)
SEEDS = (42, 43)
ARMS = ("fixed", "progressive")
METRICS = ("recall_pct", "crowded_recall_pct", "top1_pct")
INK, MUTED, RULE = "#162F44", "#486074", "#D0DDE5"
COLORS = {"fixed": "#145AA3", "progressive": "#B44410"}


def _series(checkpoint, metric):
    """Keep teacher top-1 conditional on this checkpoint's extractor and classifier."""
    scores = checkpoint["summary"][metric]
    student = [scores[f"student_d{d}"] for d in DISTANCES]
    teacher = [scores[f"teacher_d{d}"] for d in DISTANCES]
    gap = [a - b for a, b in zip(student, teacher)]
    intervals = []
    if metric == "recall_pct":
        for d in DISTANCES:
            contrast = checkpoint["contrasts"][f"student_d{d}-teacher_d{d}"]
            intervals.append((contrast["low_pp"], contrast["high_pp"]))
    return student, teacher, gap, intervals


def _limits(data, accuracy):
    """Share limits across seeds and both recall panels, including zero and all intervals."""
    values = [0.0]
    for (_, _, metric), (_, _, gap, intervals) in data.items():
        if (metric == "top1_pct") == accuracy:
            values.extend(gap)
            for interval in intervals:
                values.extend(interval)
    pad = max(.1, (max(values) - min(values)) * .12)
    return min(values) - pad, max(values) + pad


def make_figure(report, val_count):
    checkpoints = report["checkpoints"]
    data = {(seed, arm, metric): _series(checkpoints[f"{arm[0]}{seed}"], metric)
            for seed in SEEDS for arm in ARMS for metric in METRICS}
    limits = {accuracy: _limits(data, accuracy) for accuracy in (False, True)}
    w, h = 1080, 738
    fig = Figure(figsize=(w / 72, h / 72), facecolor="white")

    def label(x, y, value, size=11, color=INK, bold=False, align="left"):
        fig.text(x / w, 1 - y / h, value, fontsize=size, color=color, va="center", ha=align,
                 weight="bold" if bold else "normal")

    def rule(y):
        fig.add_artist(Line2D([26 / w, 1 - 26 / w], [1 - y / h] * 2, transform=fig.transFigure, color=RULE, lw=.8))

    label(26, 28, "Patch spacing and small-region recall", 22, bold=True)
    label(1054, 28, "Frozen Stage 2 pilot   ·   37 × 37 grid   ·   72 patches", 11, MUTED, align="right")
    label(26, 57, "Lines show student minus LookWhere teacher at the same distance in percentage points. "
          "Positive values favor the student. Tables show absolute scores (%).", 11, MUTED)
    for x, arm, marker in zip((31, 192), ARMS, ("o", "D")):
        fig.add_artist(Line2D([x / w], [1 - 82 / h], marker=marker, ms=6, color=COLORS[arm], transform=fig.transFigure))
        label(x + 12, 82, f"{arm.title()} training", 11, COLORS[arm], True)
    label(423, 82, "Shading marks the training distance (2)", 10.5, MUTED)
    label(1054, 82, f"Whiskers show {report['interval_pct']}% paired intervals for overall recall", 10.5, MUTED,
          align="right")
    rule(98)
    ref = checkpoints["f42"]["summary"]
    titles = ("ADE20K  ·  overall recall", "ADE20K  ·  crowded recall", "Imagenette  ·  top-1 accuracy")
    subtitles = (f"{ref['eligible_images']:,} eligible images   ·   {ref['components']:,} regions",
                 f"{ref['crowded_images']:,} crowded images   ·   {ref['crowded_components']:,} regions",
                 f"{val_count:,} images   ·   classifier fixed per checkpoint")

    for j, metric in enumerate(METRICS):
        x, width = 150 + j * 316, 270
        label(x + width / 2, 119, titles[j], 13, INK, True, "center")
        label(x + width / 2, 140, subtitles[j], 10.5, MUTED, align="center")
        for i, seed in enumerate(SEEDS):
            y, height = 158 + i * 238, 122
            if j == 0:
                label(26, y + 28, f"Seed {seed}", 13, bold=True)
                label(26, y + 135, "Distance", 10.5, MUTED, True)
            ax = fig.add_axes([x / w, 1 - (y + height) / h, width / w, height / h])
            ax.set_xlim(.5, 3.5)
            ax.set_ylim(*limits[metric == "top1_pct"])
            ax.set_xticks(DISTANCES)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=6)
            ax.spines[:].set_visible(False)
            ax.axvspan(1.72, 2.28, facecolor="#EEF3F7", zorder=0)
            ax.grid(axis="y", color=RULE, lw=.65)
            ax.axhline(0, color=MUTED, lw=1, ls="--")
            for a, (arm, marker) in enumerate(zip(ARMS, ("o", "D"))):
                student, teacher, gap, intervals = data[seed, arm, metric]
                color = COLORS[arm]
                # Slightly separate the two markers at each discrete distance to show ties.
                xs = [d + (a - .5) * .14 for d in DISTANCES]
                ax.plot(xs, gap, marker=marker, color=color, lw=1.8, ms=6.5, markeredgecolor="white")
                for pos, (low, high) in zip(xs, intervals):
                    ax.vlines(pos, low, high, color=color, lw=1.4)
                    ax.hlines((low, high), pos - .04, pos + .04, color=color, lw=1.4)
                for b, (policy, scores) in enumerate((("student", student), ("teacher", teacher))):
                    row = y + 157 + 37 * a + 17 * b
                    tint = MUTED if b else color
                    if j == 0:
                        label(26, row, f"{arm.title()} · {policy}", 10, tint, not b)
                    for d, value in zip(DISTANCES, scores):
                        label(x + width * (d - .5) / 3, row, f"{value:.3f}", 10.5, tint, align="center")

    rule(385)
    rule(623)
    label(26, 644, "Distance is in Chebyshev patch steps. At 1, only duplicate sites are excluded. "
          "At 3, spacing may relax to fill the budget. All four distance-2 replays matched.", 10, MUTED)
    label(26, 666, "Recall pools hits on nonvoid, four-connected regions of 3–25 patches. "
          "Eligible images have at least three such regions, crowded images at least six.", 10, MUTED)
    label(26, 688, "Teacher patch choices stay fixed across checkpoints at each distance. "
          "Teacher top-1 uses the extractor and classifier trained in the corresponding arm.", 10, MUTED)
    label(26, 710, f"Exploratory validation replay   ·   {report['bootstrap_draws']:,} paired image draws   ·   "
          f"Bonferroni adjustment over {report['family_size']} contrasts per checkpoint   ·   "
          "Crowded recall and top-1 are descriptive.", 10, MUTED)
    return fig


def render(root):
    runs = {name: json.loads((root / name / "metrics.json").read_bytes()) for name in RUNS}
    report = compare(runs)  # Validate the replay and compute the same intervals as the statistics CLI.
    with tempfile.TemporaryDirectory(dir=root) as tmp, rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = make_figure(report, runs["f42"]["config"]["val_count"])
        paths = [Path(tmp) / f"spacing.{ext}" for ext in ("png", "pdf")]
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
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
