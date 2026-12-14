"""Single-budget ADE20K selector comparisons, with optional BF16 replay."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
import wandb

from wandb_xprof import is_wandb_active


# Keep the planned comparison order even when the report was serialized with sorted keys.
_CONTRASTS = {
    "F2-L1": "Full policy vs. baseline",
    "L2-L1": "Spacing on LookWhere",
    "F2-L2": "Selector at fixed spacing",
    "F2-U2": "Trained vs. fresh heads",
    "A2-L2": "Aggregate vs. LookWhere",
    "F2-A2": "Separate vs. pooled maps",
    "F1-L1": "Selector without NMS",
    "interaction": "Selector × spacing",
}
_STYLES = {"fp32": ("#115F9E", "o", "FP32 primary"), "bf16": ("#BB4B0A", "D", "BF16 replay")}
_INK, _MUTED, _BAND = "#142C40", "#496173", "#E6EFF1"
_FIELDS = ("gain_pp", "low_pp", "high_pp")


def _interval_plot(budget, results, precisions, changed, path):
    replay = "bf16" in precisions
    fig = Figure(figsize=(14, 9 if replay else 8), dpi=160, facecolor="white")
    fig.text(.035, .936, f"Selector effects on ADE20K  ·  {budget} patches",
             fontsize=20, weight="bold", color=_INK)
    fig.text(.035, .89, "Sampled patch top-1 accuracy   /   Paired differences in percentage points",
             fontsize=11, color=_MUTED)
    legend = [Line2D([], [], color=color, marker=marker, lw=2, label=label)
              for color, marker, label in (_STYLES[p] for p in precisions)]
    legend.append(Patch(facecolor=_BAND, edgecolor="#A0B7BB", label="±0.5 pp"))
    fig.legend(handles=legend, loc="center right", bbox_to_anchor=(.975, .937),
               ncols=len(legend), frameon=False, labelcolor=_INK, columnspacing=1.5)

    ax = fig.add_axes([.28, .155, .37, .645])
    ax.set_ylim(len(_CONTRASTS) - .5, -.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis="x", colors=_MUTED, length=0, pad=6)
    ax.grid(axis="x", color="#DCE4E9", lw=.7)
    ax.axvspan(-.5, .5, color=_BAND, zorder=0)
    ax.axvline(0, color="#657D8C", lw=1.3)
    ax.margins(x=.07)

    # Anchor text columns in figure space and line them up with the plotted estimates.
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    for x, title, align in [(.035, "Comparison", "left"), (.465, "Top-1 difference (pp)", "center"),
                            (.717, "Gain", "right"), (.795, "99.375% CI", "center"),
                            (.888, "Decision", "left")]:
        fig.text(x, .82, title, ha=align, color=_MUTED, fontsize=10, weight="bold")
    for i in range(len(_CONTRASTS) + 1):
        ax.plot([.035, .965], [i - .5] * 2, transform=tr, clip_on=False,
                color="#DCE4E9", lw=.8, zorder=1)

    for i, (key, label) in enumerate(_CONTRASTS.items()):
        formula = "(F2 − L2) − (F1 − L1)" if key == "interaction" else key.replace("-", " − ")
        ax.text(.035, i - .15, label, transform=tr, va="center", color=_INK, weight="bold", fontsize=11)
        ax.text(.035, i + .18, formula, transform=tr, va="center", color=_MUTED, fontsize=10)
        for p in precisions:
            row = results[p]["contrasts"][key]
            gain, low, high = row["gain_pp"], row["low_pp"], row["high_pp"]
            color, marker, _ = _STYLES[p]
            y = i + ({"fp32": -.19, "bf16": .19}[p] if replay else 0)
            # Percentile bounds need not straddle the point estimate.
            ax.plot([low, high], [y, y], color=color, lw=2, marker="|", ms=9, mew=1.6)
            ax.plot(gain, y, marker=marker, ms=8, color=color, mec="white", mew=1, zorder=3)
            ax.text(.717, y, f"{gain:+.3f}", ha="right", va="center", transform=tr,
                    color=color, weight="bold", fontsize=10)
            ax.text(.795, y, f"[{low:+.3f}, {high:+.3f}]", ha="center", va="center",
                    transform=tr, color=_INK, fontsize=10)
            flag = "*" if p == "bf16" and key in changed else ""
            ax.text(.888, y, row["decision"].capitalize() + flag, va="center", transform=tr,
                    color=color, fontsize=10)
    fig.text(.035, .069, "L  LookWhere     A  Maximum over maps     F  Four trained maps     "
             "U  Fresh head (three-seed mean)          1  Unique only     2  NMS", fontsize=10, color=_INK)
    fig.text(.035, .034, "Two-sided intervals use paired image resampling and Bonferroni adjustment "
             "for eight contrasts. The shaded band marks ±0.5 pp.", fontsize=10, color=_MUTED)
    if changed:
        fig.text(.965, .034, "* Decision differs from FP32", ha="right", fontsize=10, color=_INK)
    fig.savefig(path)


def log_ablation(run, report: dict, output: Path) -> None:
    """Always render intervals.png. The caller writes metrics.json before active logging."""
    budget, results = report["config"]["budget"], report["results"]
    replay = "bf16" in results
    precisions = ("fp32", "bf16") if replay else ("fp32",)
    changed = {k for k in _CONTRASTS if replay and results["bf16"]["contrasts"][k]["decision"]
               != results["fp32"]["contrasts"][k]["decision"]}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "intervals.png"
    _interval_plot(budget, results, precisions, changed, path)
    if not is_wandb_active(run):
        return

    metrics, contrasts, scores = {}, [], []
    for p in precisions:
        for field in ("tie_fraction", "overlap_fraction"):
            for arm, value in results[p].get(field, {}).items():
                metrics[f"eval/{p}/{arm}/{field}"] = value
        for arm, accuracy in sorted(results[p]["accuracy_pct"].items()):
            metrics[f"eval/{p}/{arm}/accuracy_pct"] = accuracy
            scores.append([budget, p.upper(), arm, accuracy])
        for key, label in _CONTRASTS.items():
            row = results[p]["contrasts"][key]
            values = [row[field] for field in _FIELDS]
            for field in _FIELDS:
                metrics[f"eval/{p}/{key}/{field}"] = row[field]
            if p == "bf16":
                metrics[f"eval/{p}/{key}/decision_changed"] = int(key in changed)
            contrasts.append([budget, p.upper(), key, label, *values, row["decision"]])

    run.log({
        **metrics,
        "ablation/intervals": wandb.Image(str(path), caption=f"ADE20K · {budget} patches · 99.375% CIs"),
        "ablation/contrasts": wandb.Table(
            columns=["Budget", "Selector", "ID", "Comparison", "Gain (pp)",
                     "99.375% CI low (pp)", "99.375% CI high (pp)", "Decision"], data=contrasts),
        "ablation/accuracy": wandb.Table(
            columns=["Budget", "Selector", "Arm", "Top-1 (%)"], data=scores),
    })
    run.save(str(output / "metrics.json"), base_path=str(output), policy="now")
