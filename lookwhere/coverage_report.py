"""Single-study ADE20K coverage report for layout controls or continued training."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
import wandb

from coverage_stats import BOOTSTRAP_DRAWS, INTERVAL_PCT, MARGIN_PP, SEEDS
from wandb_xprof import is_wandb_active


_STUDIES = {
    "controls": ("Layout controls", "OGJR", ("J-G", "R-G")),
    "heads": ("Coverage training", "OGBC", ("C-B", "C-G")),
}
_LABELS = {"O": "Original F2", "G": "Fixed 8 × 9 grid", "J": "Jittered grid (±1)",
           "R": "Matched random", "B": "No penalty", "C": "Coverage penalty"}
_COMPARISONS = {"J-G": "Jitter vs. fixed grid", "R-G": "Matched random vs. fixed grid",
                "C-B": "Penalty vs. no penalty", "C-G": "Penalty vs. fixed grid"}
_DISTANCE = ("mean_distance", "within_2_pct", "sample_mean_distance", "sample_within_2_pct")
_EFFECT = ("gain_pp", "low_pp", "high_pp")
_CI = f"{INTERVAL_PCT:g}% CI"
_INK, _MUTED, _BLUE, _TEAL = "#142C40", "#496173", "#075D9C", "#08756E"


def _panel(fig, bounds, rows):
    """Keep numeric columns aligned with points regardless of the plotted range."""
    ax = fig.add_axes(bounds)
    ax.set_ylim(rows - .5, -.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", colors=_MUTED, length=0, pad=6, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="x", color="#DFE8EC", lw=.7)
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    for i in range(rows + 1):
        ax.plot([.035, .965], [i - .5] * 2, transform=tr, clip_on=False,
                color="#DCE4E9", lw=.8, zorder=1)
    return ax, tr


def _plot(config, results, path):
    title, arms, contrasts = _STUDIES[config["study"]]
    accuracy = results["accuracy_pct"]
    queries = results["metrics"].get("O", {}).get("queries")
    margin = config.get("margin_pp", MARGIN_PP)
    draws = config.get("bootstrap_draws", BOOTSTRAP_DRAWS)
    fig = Figure(figsize=(15, 8.5), dpi=160, facecolor="white")
    fig.text(.035, .936, f"ADE20K  ·  {title}", fontsize=21, weight="bold", color=_INK)
    fig.text(.965, .94, f"{config['budget']} patches per image", ha="right", fontsize=13, color=_MUTED)
    subtitle = ("J and R average seeds 11, 23 and 47. Orange ticks mark individual seed scores."
                if config["study"] == "controls" else
                "B and C continue training the original head. Only C adds a coverage penalty.")
    fig.text(.035, .89, subtitle, fontsize=11, color=_MUTED)

    ax, tr = _panel(fig, [.265, .61, .37, .19], len(contrasts))
    ax.axvspan(-margin, margin, color="#D9ECEA", zorder=0)
    ax.axvline(0, color="#657D8C", lw=1.3)
    ax.margins(x=.07)
    for x, name, align in [(.035, "Paired contrast", "left"), (.45, "Top-1 difference (pp)", "center"),
                           (.708, "Gain", "right"), (.79, _CI, "center"), (.886, "Decision", "left")]:
        fig.text(x, .819, name, ha=align, weight="bold", fontsize=11, color=_INK)
    for i, key in enumerate(contrasts):
        row = results["contrasts"][key]
        gain, low, high = (row[field] for field in _EFFECT)
        ax.text(.035, i - .16, key.replace("-", " − "), transform=tr, va="center",
                fontsize=12, weight="bold", color=_INK)
        ax.text(.035, i + .17, _COMPARISONS[key], transform=tr, va="center", color=_MUTED)
        ax.plot([low, high], [i, i], color=_TEAL, lw=2.2, marker="|", ms=11, mew=1.6)
        ax.plot(gain, i, "D", ms=8, color=_TEAL, mec="white", zorder=3)
        ax.text(.708, i, f"{gain:+.3f}", transform=tr, ha="right", va="center",
                color=_TEAL, weight="bold", fontsize=11)
        ax.text(.79, i, f"[{low:+.3f}, {high:+.3f}]", transform=tr, ha="center", va="center", color=_INK)
        ax.text(.886, i, row["decision"].capitalize(), transform=tr, va="center", color=_INK)

    ax, tr = _panel(fig, [.228, .165, .218, .278], len(arms))
    lo, hi = min(accuracy.values()), max(accuracy.values())
    pad = max(.5, (hi - lo) * .1)
    ax.set_xlim(lo - pad, hi + pad)
    fig.text(.035, .505, "Sampled patch accuracy", fontsize=13, weight="bold", color=_INK)
    sample = f"{queries:,} valid query patches" if queries else "Valid query patches"
    for x, name in [(.643, "Full lattice · bank + queries"), (.866, sample)]:
        fig.text(x, .505, name, ha="center", fontsize=11, weight="bold", color=_INK)
        fig.text(x - .052, .462, "Mean distance", ha="center", fontsize=10, color=_MUTED)
        fig.text(x + .052, .462, "Within 2", ha="center", fontsize=10, color=_MUTED)
    fig.text(.035, .462, "Arm", fontsize=10, color=_MUTED)
    fig.text(.337, .462, "Top-1 (%)", ha="center", fontsize=10, color=_MUTED)
    for i, arm in enumerate(arms):
        ax.text(.035, i, arm, transform=tr, va="center", weight="bold", color=_INK)
        ax.text(.069, i, _LABELS[arm], transform=tr, va="center", color=_INK)
        if arm in ("J", "R"):
            for seed in SEEDS:
                ax.plot(accuracy[f"{arm}{seed}"], i + .2, "|", color="#BC5010", ms=7, mew=1.6)
        value = accuracy[arm]
        ax.plot(value, i, "o", ms=9, color=_BLUE, mec="white")
        ax.text(.52, i, f"{value:.3f}%", transform=tr, va="center", ha="right", weight="bold", color=_BLUE)
        for x, field in zip((.591, .695, .814, .918), _DISTANCE):
            v = results["coverage"][arm][field]
            label = f"{v:.2f}%" if field.endswith("_pct") else f"{v:.3f}"
            ax.text(x, i, label, transform=tr, ha="center", va="center", color=_INK)

    fig.text(.035, .077, "Distance is measured to the nearest selected patch in lattice units. "
             f"The shaded band marks the ±{margin:g} percentage point margin.", color=_INK)
    fig.text(.035, .038, f"{draws:,} paired bootstrap draws of whole query images with fixed banks · "
             "Bonferroni adjustment targets 95% joint confidence across all four contrasts.", color=_MUTED)
    fig.savefig(path)


def log_coverage(run, report: dict, output: Path) -> None:
    """Always write intervals.png. The caller supplies metrics.json for active runs."""
    config, results = report["config"], report["results"]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "intervals.png"
    _plot(config, results, path)
    if not is_wandb_active(run):
        return

    title, arms, keys = _STUDIES[config["study"]]
    scores, coverage, contrasts, metrics = [], [], [], {}
    seeded = [f"{arm}{seed}" for arm in arms if arm in ("J", "R") for seed in SEEDS]
    for arm in [*arms, *seeded]:
        seed = "Mean of 3" if arm in ("J", "R") else arm[1:] or "—"
        score = results["accuracy_pct"][arm]
        scores.append([arm, _LABELS[arm[0]], seed, score])
        metrics[f"eval/{arm}/accuracy_pct"] = score
        for field, v in results["metrics"].get(arm, {}).items():
            if isinstance(v, (float, int)) and field != "top1_pct":
                metrics[f"eval/{arm}/{field}"] = v
        row = results["coverage"][arm]
        coverage.append([arm, seed, *(row[field] for field in _DISTANCE)])
        for field in _DISTANCE:
            metrics[f"eval/{arm}/{field}"] = row[field]
    for key in keys:
        row = results["contrasts"][key]
        contrasts.append([key, _COMPARISONS[key], *(row[field] for field in _EFFECT), row["decision"]])
        for field in _EFFECT:
            metrics[f"eval/{key}/{field}"] = row[field]

    run.log({
        **metrics,
        "coverage/intervals": wandb.Image(str(path), caption=f"ADE20K · {title} · paired {_CI}s"),
        "coverage/accuracy": wandb.Table(columns=["Arm", "Method", "Seed", "Top-1 (%)"], data=scores),
        "coverage/contrasts": wandb.Table(
            columns=["ID", "Comparison", "Gain (pp)", f"{_CI} low (pp)", f"{_CI} high (pp)",
                     "Decision"], data=contrasts),
        "coverage/geometry": wandb.Table(
            columns=["Arm", "Seed", "Lattice mean distance", "Lattice within 2 (%)",
                     "Query mean distance", "Query within 2 (%)"], data=coverage),
    })
    run.save(str(output / "metrics.json"), base_path=str(output), policy="now")
