"""Plot the two fixed Stage 2 selector seeds from ROOT/{hr,ade}/metrics.json."""

import argparse
import json
from pathlib import Path
import tempfile
from typing import NamedTuple

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


BUDGETS = (16, 72, 128)
TEACHERS = {1: "lookwhere", 2: "lookwhere_nms", 3: "lookwhere_d3"}
SEEDS = (42, 43)
METHODS = ["lookwhere", "lookwhere_nms", "grid", "lookwhere_d3",
           *(f"f{s}_d{d}" for s in SEEDS for d in TEACHERS)]
PANELS = (
    ("hr", "top1_pct", "ImageNet-HR  ·  image top-1"),
    ("ade", "top1_pct", "ADE20K  ·  sampled patch top-1"),
    ("ade", "sample_miou_pct", "ADE20K  ·  sampled mIoU"),
)
INK, MUTED, RULE = "#152F42", "#476174", "#CDDAE2"
COLORS = ("#125BA4", "#B64310")
MARKERS = ("o", "D")


class Row(NamedTuple):
    budget: int
    distance: int
    grid: float
    teacher: float
    students: tuple[float, float]


def _rows(results, field):
    def score(method, k):
        key = f"{method}_k{k}"
        value = results[key][field]
        if type(value) not in (int, float) or not 0 <= value <= 100:
            raise ValueError(f"Invalid {field} for {key}")
        return value

    return [
        Row(k, d, score("grid", k), score(teacher, k),
            (score(f"f42_d{d}", k), score(f"f43_d{d}", k)))
        for k in BUDGETS for d, teacher in TEACHERS.items()
    ]


def load_panels(root):
    reports = {task: json.loads((root / task / "metrics.json").read_bytes()) for task in ("hr", "ade")}
    for task, report in reports.items():
        cfg = report["config"]
        if (cfg.get("task", task) != task or cfg["methods"] != METHODS
                or cfg["budgets"] != list(BUDGETS) or cfg.get("distances", [1, 2, 3]) != [1, 2, 3]):
            raise ValueError(f"Unexpected {task} task, methods, budgets or distances")
        if "stage2" in cfg:
            for seed in SEEDS:
                source = cfg["stage2"][f"f{seed}"]
                if source["seed"] != seed or source["arm"] != "fixed":
                    raise ValueError(f"Unexpected {task} source for f{seed}")
    for key in ("checkpoint_sha256", "stage2"):
        if reports["hr"]["config"].get(key) != reports["ade"]["config"].get(key):
            raise ValueError(f"HR and ADE differ in {key}")
    return [(title, _rows(reports[task]["results"], field)) for task, field, title in PANELS]


def make_figure(panels):
    """One row per budget and spacing, with a common difference scale within each metric."""
    w, h = 1120, 884
    fig = Figure(figsize=(w / 72, h / 72), facecolor="white")

    def label(x, y, value, size=11, color=INK, bold=False, align="center"):
        fig.text(x / w, 1 - y / h, value, fontsize=size, color=color, ha=align,
                 va="center", weight="bold" if bold else "normal")

    def rule(y, left=26, width=.8):
        fig.add_artist(Line2D([left / w, 1 - 26 / w], [1 - y / h] * 2, transform=fig.transFigure,
                              lw=width, color=RULE, zorder=-.5))

    label(26, 28, "Frozen feature transfer by patch budget and spacing", 21, bold=True, align="left")
    label(w - 26, 28, "Stage 2   ·   fixed 37 × 37 training grid   ·   shared LookWhere extractor", 11, MUTED, align="right")
    label(26, 59, "Tables show scores (%). Dots show student minus control in percentage points. "
          "Positive values favor the student.", 11, MUTED, align="left")
    for i, seed in enumerate(SEEDS):
        x = 826 + 138 * i
        fig.add_artist(Line2D([x / w], [1 - 59 / h], color=COLORS[i], marker=MARKERS[i], ms=6,
                              transform=fig.transFigure))
        label(x + 12, 59, f"Seed {seed}", 11, COLORS[i], True, "left")

    cols = (58, 124, 194, 268, 342, 414)
    for p, (title, rows) in enumerate(panels):
        top = 81 + 240 * p
        rule(top)
        label(26, top + 22, title, 14, bold=True, align="left")
        for j, name in enumerate(("Patches", "Grid", "Spacing", "Teacher", "Seed 42", "Seed 43")):
            label(cols[j], top + 48, name, 10.5, MUTED if j < 4 else COLORS[j - 4], True)
        y, step = top + 60, 19
        height = len(rows) * step
        for r, row in enumerate(rows):
            if row.distance == 1 and row.budget != 72:
                fig.add_artist(Rectangle((24 / w, 1 - (y + (r + 3) * step) / h), 1072 / w, 3 * step / h,
                                         facecolor="#EFF4F7", transform=fig.transFigure, zorder=-1))
            if row.distance > 1:
                rule(y + r * step, left=161, width=.45)
            center = y + (r + .5) * step
            if row.distance == 2:  # Grid and patch budget span the three distance rows.
                label(cols[0], center, str(row.budget), 11, bold=True)
                label(cols[1], center, f"{row.grid:.3f}", 10.5)
            label(cols[2], center, str(row.distance), 10.5, MUTED)
            label(cols[3], center, f"{row.teacher:.3f}", 10.5)
            for i, value in enumerate(row.students):
                label(cols[4 + i], center, f"{value:.3f}", 10.5, COLORS[i])

        gaps = [v - ref for row in rows for v in row.students for ref in (row.teacher, row.grid)]
        lo, hi = min(0, *gaps), max(0, *gaps)
        pad = max(.05, .09 * (hi - lo))
        for x, control, heading in ((480, "teacher", "vs. distance-matched teacher"), (800, "grid", "vs. fixed grid")):
            width = 282
            label(x + width / 2, top + 22, heading + "  (pp)", 12, bold=True)
            ax = fig.add_axes([x / w, 1 - (y + height) / h, width / w, height / h], facecolor="none")
            ax.set_ylim(len(rows) - .5, -.5)
            ax.set_xlim(lo - pad, hi + pad)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.xaxis.tick_top()
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.tick_params(axis="x", length=0, pad=5, colors=MUTED, labelsize=10)
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", color=RULE, lw=.7)
            ax.axvline(0, color=MUTED, lw=1.1)
            for i, seed in enumerate(SEEDS):
                changes = [row.students[i] - getattr(row, control) for row in rows]
                ax.plot(changes, [r + (i - .5) * .37 for r in range(len(rows))], ls="none",
                        marker=MARKERS[i], ms=6.4, color=COLORS[i], markeredgecolor="white",
                        markeredgewidth=.7, label=f"Seed {seed}")

    rule(801)
    label(26, 821, "Teacher = LookWhere with the same requested spacing. Distance 1 selects unique sites. "
          "Distances 2 and 3 use Chebyshev suppression. The fixed grid is shared across distances.",
          10, MUTED, align="left")
    label(26, 843, "ImageNet-HR uses leave-one-out 3-NN. ADE20K uses 20-NN on up to ten valid patches per image. "
          "Sampled mIoU measures class overlap at those positions only.", 10, MUTED, align="left")
    label(26, 865, "These are descriptive point estimates. Each metric has its own scale. "
          "Training seeds are shown separately and share the same evaluation data.", 10, MUTED, align="left")
    return fig


def render(root):
    panels = load_panels(root)
    with tempfile.TemporaryDirectory(dir=root) as tmp, rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = make_figure(panels)
        paths = [Path(tmp) / f"transfer.{ext}" for ext in ("png", "pdf")]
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
