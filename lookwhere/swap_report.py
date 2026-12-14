"""Report paired patch-ID swaps on the ADE20K sampled patch probe."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
import wandb

from swap_stats import ARMS, BOOTSTRAP_DRAWS, MARGIN_PP
from wandb_xprof import is_wandb_active


_POLICIES = {"O": "Own", "S": "Swapped", "G": "Grid"}
_CONTRASTS = {
    "OO-SS": "Swap both sets of IDs",
    "OO-GG": "Fixed grid",
    "OO-OS": "Swap query IDs",
    "OO-SO": "Swap bank IDs",
    "interaction": "Bank × query",
}
_FIELDS = ("gain_pp", "low_pp", "high_pp")
_INK, _MUTED, _BLUE, _TEAL = "#142C40", "#496173", "#075D9C", "#08756E"


def _plot(config, results, path):
    accuracy, overlap = results["accuracy_pct"], results["overlap_pct"]
    margin = config.get("margin_pp", MARGIN_PP)
    fig = Figure(figsize=(15, 7), dpi=160, facecolor="white")
    fig.text(.035, .913, f"ADE20K patch swaps  ·  {config.get('budget', 72)} patches",
             fontsize=21, weight="bold", color=_INK)
    fig.text(.035, .854, "Only patch IDs move between paired images. The fixed grid uses 8 × 9 cell centers.",
             fontsize=11, color=_MUTED)
    fig.text(.965, .919, "Own vs. swapped ID overlap", ha="right", fontsize=10, color=_MUTED)
    fig.text(.965, .854, f"Bank {overlap['bank']:.2f}%     Queries {overlap['queries']:.2f}%",
             ha="right", fontsize=12, weight="bold", color=_INK)

    # Share row positions while keeping the accuracy and difference scales independent.
    scores = fig.add_axes([.218, .206, .125, .443])
    effects = fig.add_axes([.605, .206, .17, .443])
    for ax, left, right, title in (
        (scores, .035, .415, "Sampled patch top-1"),
        (effects, .453, .965, "Paired differences"),
    ):
        fig.text(left, .748, title, fontsize=15, weight="bold", color=_INK)
        ax.set_ylim(len(ARMS) - .5, -.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", colors=_MUTED, length=0, pad=7, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", color="#E0E9EC", lw=.7)
        tr = blended_transform_factory(fig.transFigure, ax.transData)
        for i in range(len(ARMS) + 1):
            ax.plot([left, right], [i - .5] * 2, transform=tr, clip_on=False,
                    color="#DCE4E9", lw=.8, zorder=1)
    for x, name, align in [
        (.035, "Arm", "left"), (.077, "Bank", "left"), (.144, "Query", "left"),
        (.28, "Accuracy (%)", "center"), (.415, "Top-1", "right"),
        (.453, "Contrast", "left"), (.69, "Difference (pp)", "center"),
        (.84, "Gain", "right"), (.912, "95% CI", "center"),
    ]:
        fig.text(x, .671, name, ha=align, fontsize=10, weight="bold", color=_MUTED)

    tr = blended_transform_factory(fig.transFigure, scores.transData)
    lo, hi = min(accuracy.values()), max(accuracy.values())
    pad = max(.5, (hi - lo) * .12)
    scores.set_xlim(lo - pad, hi + pad)
    for i, arm in enumerate(ARMS):
        value = accuracy[arm]
        scores.plot(value, i, "o", color=_BLUE, ms=9, mec="white")
        scores.text(.035, i, arm, transform=tr, va="center", weight="bold", color=_INK)
        for x, policy in zip((.077, .144), arm):
            scores.text(x, i, _POLICIES[policy], transform=tr, va="center", color=_INK)
        scores.text(.415, i, f"{value:.3f}%", transform=tr, va="center", ha="right",
                    weight="bold", color=_BLUE)

    tr = blended_transform_factory(fig.transFigure, effects.transData)
    effects.axvspan(-margin, margin, ymin=1 - 1 / len(_CONTRASTS), color="#D9ECEA", zorder=0)
    effects.axvline(0, color="#657D8C", lw=1.3)
    effects.margins(x=.1)
    for i, key in enumerate(_CONTRASTS):
        row = results["contrasts"][key]
        gain, low, high = (row[field] for field in _FIELDS)
        color = _TEAL if key == "OO-SS" else _MUTED
        formula = "OO − OS − SO + SS" if key == "interaction" else key.replace("-", " − ")
        label = f"Primary · {row['decision']}" if key == "OO-SS" else _CONTRASTS[key]
        effects.text(.453, i - .16, formula, transform=tr, va="center", weight="bold", color=_INK)
        effects.text(.453, i + .18, label, transform=tr, va="center", fontsize=9, color=color)
        effects.plot([low, high], [i, i], color=color, lw=2, marker="|", ms=10, mew=1.5)
        effects.plot(gain, i, "D" if i == 0 else "o", ms=8, color=color, mec="white", zorder=3)
        effects.text(.84, i, f"{gain:+.3f}", transform=tr, va="center", ha="right",
                     weight="bold", color=color)
        effects.text(.912, i, f"[{low:+.3f}, {high:+.3f}]", transform=tr, va="center",
                     ha="center", fontsize=9.5, color=_INK)

    fig.text(.035, .093, f"Only OO − SS uses the shaded ±{margin:g} percentage point margin. "
             "The other four contrasts are descriptive.", fontsize=10, color=_INK)
    fig.text(.035, .048, f"95% percentile intervals use {config.get('bootstrap_draws', BOOTSTRAP_DRAWS):,} "
             "bootstrap resamples of whole reciprocal query pairs with fixed banks.",
             fontsize=10, color=_MUTED)
    fig.savefig(path)


def log_swap(run, report: dict, output: Path) -> None:
    """Render locally on every call. The caller writes metrics.json before active logging."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "intervals.png"
    results = report["results"]
    _plot(report["config"], results, path)
    if not is_wandb_active(run):
        return

    payload = {f"eval/{split}/overlap_pct": v for split, v in results["overlap_pct"].items()}
    scores, contrasts = [], []
    for arm in ARMS:
        accuracy = results["accuracy_pct"][arm]
        scores.append([arm, _POLICIES[arm[0]], _POLICIES[arm[1]], accuracy])
        payload[f"eval/{arm}/accuracy_pct"] = accuracy
        for field, value in results["metrics"][arm].items():
            if isinstance(value, (float, int)) and field != "top1_pct":
                payload[f"eval/{arm}/{field}"] = value
    for key, label in _CONTRASTS.items():
        row = results["contrasts"][key]
        decision = row["decision"] if key == "OO-SS" else "descriptive"
        contrasts.append([key, label, *(row[field] for field in _FIELDS), decision])
        for field in _FIELDS:
            payload[f"eval/{key}/{field}"] = row[field]

    run.log({
        **payload,
        "swap/intervals": wandb.Image(str(path), caption="ADE20K patch swaps · paired 95% CIs"),
        "swap/accuracy": wandb.Table(columns=["Arm", "Bank", "Query", "Top-1 (%)"], data=scores),
        "swap/contrasts": wandb.Table(
            columns=["ID", "Comparison", "Gain (pp)", "95% CI low (pp)", "95% CI high (pp)", "Decision"],
            data=contrasts),
    })
    run.save(str(output / "metrics.json"), base_path=str(output), policy="now")
