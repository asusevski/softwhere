"""Synthetic single-budget reports. No model, credentials or W&B service required."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from matplotlib.figure import Figure
from PIL import Image
import pytest

import swap_report


def example():
    # Reverse the input order to exercise the planned display order.
    scores = {"GG": 68.2, "SS": 66.5, "SO": 66.9, "OS": 67.2, "OO": 68.0}
    intervals = {
        "interaction": (.4, -.8, 1.6),
        "OO-SO": (1.1, .6, 1.7),
        "OO-OS": (.8, -.1, 1.7),
        "OO-GG": (-.2, -.4, .1),
        "OO-SS": (1.5, .7, 2.3),
    }
    contrasts = {key: dict(gain_pp=g, low_pp=lo, high_pp=hi) for key, (g, lo, hi) in intervals.items()}
    contrasts["OO-SS"]["decision"] = "gain"
    metrics = {a: dict(top1_pct=v, correct=round(v * 10), queries=1000) for a, v in scores.items()}
    return {"config": {"budget": 72}, "results": {
        "accuracy_pct": scores, "metrics": metrics, "contrasts": contrasts,
        "overlap_pct": {"bank": 10.75, "queries": 9.25},
    }}


@pytest.mark.parametrize("disabled", [False, True])
def test_local_plot_is_always_saved(tmp_path, monkeypatch, disabled):
    run = Mock(settings=SimpleNamespace(mode="disabled")) if disabled else None
    monkeypatch.setattr(swap_report, "wandb", None)
    output = tmp_path / "local"
    report = example()
    if disabled:
        report["results"]["accuracy_pct"] = dict.fromkeys(report["results"]["accuracy_pct"], 60.)
        for row in report["results"]["contrasts"].values():
            row.update(gain_pp=0., low_pp=0., high_pp=0.)
        report["results"]["contrasts"]["OO-SS"]["decision"] = "equivalent"
    swap_report.log_swap(run, report, output)
    assert list(output.iterdir()) == [output / "intervals.png"]
    with Image.open(output / "intervals.png") as image:
        assert image.format == "PNG" and image.width > image.height > 800
        assert image.convert("L").getextrema()[0] < 100
    if run is not None:
        run.log.assert_not_called()
        run.save.assert_not_called()


def test_active_run_reports_all_arms_and_only_primary_decision(tmp_path, monkeypatch):
    run = Mock(settings=SimpleNamespace(mode="online"))
    fake = SimpleNamespace(Image=Mock(), Table=SimpleNamespace)
    monkeypatch.setattr(swap_report, "wandb", fake)
    report = example()
    results = report["results"]
    labels = []
    savefig = Figure.savefig

    def capture_labels(fig, path):
        labels.extend(text.get_text() for ax in fig.axes for text in ax.texts)
        savefig(fig, path)

    monkeypatch.setattr(Figure, "savefig", capture_labels)
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(report))
    swap_report.log_swap(run, report, tmp_path)

    assert report == json.loads(metrics.read_text())
    assert "Primary · gain" in labels and "OO − OS − SO + SS" in labels
    assert all(f"{pct:.3f}%" in labels for pct in results["accuracy_pct"].values())
    run.save.assert_called_once_with(str(metrics), base_path=str(tmp_path), policy="now")
    run.log.assert_called_once()
    data = run.log.call_args.args[0]
    assert data["swap/intervals"] is fake.Image.return_value
    assert fake.Image.call_args.args[0] == str(tmp_path / "intervals.png")
    assert data["eval/bank/overlap_pct"] == 10.75
    assert data["eval/queries/overlap_pct"] == 9.25
    assert data["swap/accuracy"].data == [
        ["OO", "Own", "Own", 68.0], ["OS", "Own", "Swapped", 67.2],
        ["SO", "Swapped", "Own", 66.9], ["SS", "Swapped", "Swapped", 66.5],
        ["GG", "Grid", "Grid", 68.2],
    ]
    for arm, accuracy in results["accuracy_pct"].items():
        assert data[f"eval/{arm}/accuracy_pct"] == accuracy
        assert data[f"eval/{arm}/correct"] == results["metrics"][arm]["correct"]

    rows = data["swap/contrasts"].data
    assert [row[0] for row in rows] == ["OO-SS", "OO-GG", "OO-OS", "OO-SO", "interaction"]
    assert [row[-1] for row in rows] == ["gain"] + ["descriptive"] * 4
    for key, _, gain, low, high, _ in rows:
        row = results["contrasts"][key]
        assert f"[{low:+.3f}, {high:+.3f}]" in labels
        assert (gain, low, high) == (row["gain_pp"], row["low_pp"], row["high_pp"])
        for field in ("gain_pp", "low_pp", "high_pp"):
            assert data[f"eval/{key}/{field}"] == row[field]
