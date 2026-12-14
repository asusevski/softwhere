"""Descriptive Stage 2 sweep figures. Run python lookwhere/stage2_sweep_plot.py ROOT maps."""

import argparse
import json
import math
from pathlib import Path
import tempfile
from typing import NamedTuple

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


SEEDS = (42, 43)
WIDTHS = (2, 4, 8)
CONTROLS = ("lookwhere", "lookwhere_nms", "grid")
INK, MUTED, RULE = "#152F42", "#476174", "#CDDCE5"
COLORS = ("#125BA4", "#B64310")
MARKERS = ("o", "D")
REFERENCES = (("LookWhere + NMS", "#526378", "--"), ("Grid", "#007067", ":"))


class Panel(NamedTuple):
    title: str
    detail: str
    scores: dict[int, list[float]]  # Seed -> percentages in sweep order
    nms: float | None = None
    grid: float | None = None


def _read(root, name):
    return json.loads((root / name / "metrics.json").read_bytes())


def _pct(value, key):
    if type(value) not in (int, float) or not 0 <= value <= 100:
        raise ValueError(f"Invalid {key}")
    return float(value)


def _training(run):
    """Check the displayed percentages against final, unpadded image counts."""
    ade, val, final = run["ade"], run["val_hits"], run["final"]
    totals, hits, nms = ade["totals"], ade["hits"], ade["nms_hits"]
    if (not val or len(val) != run["config"]["val_count"] or any(x not in (0, 1) for x in val)
            or len(totals) != ade["diagnostic_images"]):
        raise ValueError("Invalid validation rows")
    for t, h, n in zip(totals, hits, nms, strict=True):
        if (t != 0 and t < 3) or not 0 <= h <= t or not 0 <= n <= t:
            raise ValueError("Invalid component counts")
    dense = [i for i, t in enumerate(totals) if t >= 6]
    count = sum(totals[i] for i in dense)
    if (not count or count != ade["crowded_components"] or len(dense) != ade["crowded_images"]
            or sum(hits[i] for i in dense) != ade["crowded_hits"]
            or not math.isclose(100 * ade["crowded_hits"] / count, ade["crowded_recall_pct"])):
        raise ValueError("Missing or inconsistent crowded subset")

    def crowded(values):
        return 100 * sum(values[i] for i in dense) / count

    scores = dict(val_top1_pct=100 * sum(val) / len(val), ade_small_recall_pct=100 * sum(hits) / sum(totals),
                  nms_small_recall_pct=100 * sum(nms) / sum(totals), ade_crowded_recall_pct=crowded(hits))
    for key in ("mean_pairwise_jaccard", "peak_collision_fraction", "mean_normalized_entropy"):
        scores[f"ade_{key}"] = ade[key]
    for key, value in scores.items():
        if not math.isclose(_pct(final[f"final/{key}"], key), value, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"Final {key} disagrees with validation data")
        if not key.endswith("_pct"):
            scores[key] = _pct(100 * value, key)
    scores["crowded_nms"] = crowded(nms)
    return scores


def _transfer(root, runs, labels):
    """Use the exact trained heads on the common frozen extractor, with three controls."""
    panels = []
    for task in ("hr", "ade"):
        report = _read(root, task)
        cfg, results = report["config"], report["results"]
        methods = {*CONTROLS, *(f"{name}_d2" for name in runs)}
        if (cfg["task"] != task or cfg["budgets"] != [72] or cfg["distances"] != [2]
                or set(cfg["methods"]) != methods or len(cfg["methods"]) != len(methods)):
            raise ValueError(f"Unexpected {task} transfer methods or budget")
        for name, run in runs.items():
            if (cfg["stage2"][name]["weights_sha256"] != run["checkpoint_sha256"]
                    or cfg["checkpoint_sha256"] != run["config"]["checkpoint_sha256"]):
                raise ValueError(f"Mismatched {task} weights for {name}")

        metrics = [("top1_pct", "ImageNet-HR top-1")] if task == "hr" else [
            ("top1_pct", "ADE20K sampled patch top-1"), ("sample_miou_pct", "ADE20K sampled mIoU")]
        for field, title in metrics:
            values = {m: _pct(results[f"{m}_k72"][field], f"{m} {field}") for m in methods}
            plain, nms, grid = (values[m] for m in CONTROLS)
            detail = f"LookWhere {plain:.3f}   ·   NMS {nms:.3f}   ·   Grid {grid:.3f}"
            scores = {seed: [values[f"{name}_d2"] for name in names] for seed, names in labels.items()}
            panels.append(Panel(title, detail, scores, nms, grid))
    return panels


def load_maps(root):
    labels = {seed: [f"s{s}r{seed}" for s in WIDTHS] for seed in SEEDS}
    runs, scores = {}, {}
    shared = None
    for seed, names in labels.items():
        for width, name in zip(WIDTHS, names):
            run = runs[name] = _read(root, name)
            cfg, ade = run["config"], run["ade"]
            expected = dict(seed=seed, foveas=width, arm="fixed", grid=37, nms_distance=2, k=72,
                            head_init="fresh_v10_conv", map_weight=1)
            if any(cfg[k] != v for k, v in expected.items()):
                raise ValueError(f"Unexpected training settings for {name}")
            control = (cfg["val_sha256"], cfg["epochs"], ade["sha256"], ade["totals"], ade["nms_hits"])
            if shared is not None and shared != control:
                raise ValueError("Validation splits, epochs or teacher controls differ")
            shared = control
            scores[name] = _training(run)

    def panel(key, title, detail, control=None):
        values = {seed: [scores[name][key] for name in names] for seed, names in labels.items()}
        return Panel(title, detail, values, control)

    ref = labels[42][0]
    cfg, ade = runs[ref]["config"], runs[ref]["ade"]
    nms, crowded = scores[ref]["nms_small_recall_pct"], scores[ref]["crowded_nms"]
    return [
        ("Final validation", f"Epoch {cfg['epochs']}", [
            panel("val_top1_pct", "Imagenette top-1", f"{cfg['val_count']:,} validation images"),
            panel("ade_small_recall_pct", "ADE20K pooled recall",
                  f"{sum(ade['totals']):,} regions   ·   NMS {nms:.3f}", nms),
            panel("ade_crowded_recall_pct", "ADE20K crowded recall",
                  f"{ade['crowded_components']:,} regions   ·   NMS {crowded:.3f}", crowded),
        ]),
        ("Map diagnostics", f"All {ade['diagnostic_images']:,} ADE images", [
            panel("ade_mean_pairwise_jaccard", "Pairwise Jaccard", "Mean overlap of the top 72 / S sites per map"),
            panel("ade_peak_collision_fraction", "Shared peaks", "Images with any coincident map maxima"),
            panel("ade_mean_normalized_entropy", "Normalized entropy", "Mean spatial entropy relative to uniform"),
        ]),
        ("Frozen transfer", "Shared extractor", _transfer(root, runs, labels)),
    ]


def _plot(ax, panel, ticks):
    points = [value for values in panel.scores.values() for value in values]
    for ref, (name, color, style) in zip((panel.nms, panel.grid), REFERENCES):
        if ref is not None:
            points.append(ref)
            ax.axhline(ref, color=color, ls=style, lw=1.4, label=name)
    lo, hi = min(points), max(points)
    pad = max(.05, .15 * (hi - lo))
    ax.set_ylim(max(0, lo - pad), min(100, hi + pad))
    ax.set_xlim(-.5, len(ticks) - .5)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=RULE, lw=.7)
    for i, seed in enumerate(SEEDS):
        # Nested markers show ties without shifting either curve away from its tick.
        ax.plot(range(len(ticks)), panel.scores[seed], color=COLORS[i], marker=MARKERS[i], lw=1.8,
                ms=(9, 5.4)[i], markeredgecolor="white", markeredgewidth=.7, clip_on=False,
                label=f"Seed {seed}")


def make_figure(sections, *, ticks, variable, title, subtitle, notes):
    w, h = 1152, 830
    fig = Figure(figsize=(w / 72, h / 72), facecolor="white")

    def label(x, y, text, size=11, color=INK, bold=False, align="left"):
        fig.text(x / w, 1 - y / h, text, fontsize=size, color=color, ha=align, va="center",
                 weight="bold" if bold else "normal")

    def rule(y):
        fig.add_artist(Line2D([26 / w, 1 - 26 / w], [1 - y / h] * 2, lw=.8, color=RULE,
                              transform=fig.transFigure))

    label(26, 28, title, 22, bold=True)
    label(w - 26, 28, subtitle, 11, MUTED, align="right")
    for i, seed in enumerate(SEEDS):
        x = 34 + i * 121
        fig.add_artist(Line2D([x / w], [1 - 59 / h], transform=fig.transFigure,
                              marker=MARKERS[i], ms=6, color=COLORS[i]))
        label(x + 12, 59, f"Seed {seed}", 11, COLORS[i], True)
    for i, (name, color, style) in enumerate(REFERENCES):
        x = 270 + i * 192
        fig.add_artist(Line2D([x / w, (x + 24) / w], [1 - 59 / h] * 2, ls=style, lw=1.6,
                              color=color, transform=fig.transFigure))
        label(x + 32, 59, name, 11, color, True)
    label(w - 26, 59, "Descriptive estimates   ·   all values in percent   ·   separate scales", 11,
          MUTED, align="right")

    for i, (name, description, panels) in enumerate(sections):
        top = 80 + i * 216
        rule(top)
        label(26, top + 20, name, 13, bold=True)
        label(26, top + 40, description, 10.5, MUTED)
        label(26, top + 158, variable, 10.5, MUTED, True)
        for s, seed in enumerate(SEEDS):
            label(26, top + 178 + s * 18, f"Seed {seed}", 11, COLORS[s], True)
        for j, panel in enumerate(panels):
            x, width = 204 + j * 321, 276
            label(x + width / 2, top + 20, panel.title, 13, INK, True, "center")
            label(x + width / 2, top + 40, panel.detail, 10.3, MUTED, align="center")
            ax = fig.add_axes([x / w, 1 - (top + 145) / h, width / w, 88 / h])
            _plot(ax, panel, ticks)
            for s, seed in enumerate(SEEDS):
                for k, value in enumerate(panel.scores[seed]):
                    label(x + width * (k + .5) / len(ticks), top + 178 + s * 18, f"{value:.3f}",
                          10.5, COLORS[s], align="center")
    rule(728)
    for i, note in enumerate(notes):
        label(26, 748 + i * 21, note, 10, MUTED)
    return fig


def render(root):
    sections = load_maps(root)
    notes = (
        "ADE20K recall pools hits on semantic regions of 3–25 patches. Eligible images have at least three "
        "such regions. The crowded subset has at least six per image.",
        "Map diagnostics precede NMS. More maps reduce the number of sites per map and increase the number "
        "of pairs that could share a peak. Entropy uses the spatial softmax.",
        "Only the selector transfers to the frozen LookWhere extractor. ImageNet-HR uses leave-one-out 3-NN. "
        "ADE20K uses 20-NN on up to ten nonvoid patches per image.",
        "Sampled mIoU measures class overlap at sampled positions only. LookWhere selects the highest scores. "
        "The NMS control adds the same distance-2 rule as the students.",
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp, rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = make_figure(sections, ticks=WIDTHS, variable="Maps (S)", title="Stage 2 performance by map count",
                          subtitle="Fresh heads   ·   fixed 37 × 37 grid   ·   72 patches   ·   NMS distance 2",
                          notes=notes)
        paths = [Path(tmp) / f"sweep.{ext}" for ext in ("png", "pdf")]
        for path in paths:
            fig.savefig(path, dpi=180)
        for path in paths:
            path.replace(root / path.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("maps",))
    args = parser.parse_args(argv)
    try:
        render(args.root)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
