"""Synthetic coverage reports without credentials, service calls or model loading."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from matplotlib.figure import Figure
from PIL import Image
import pytest

import coverage_report


STUDIES = {
    "controls": (["O", "G", "J", "R", "J11", "J23", "J47", "R11", "R23", "R47"], ["J-G", "R-G"]),
    "heads": (["O", "G", "B", "C"], ["C-B", "C-G"]),
}
FIELDS = ("mean_distance", "within_2_pct", "sample_mean_distance", "sample_within_2_pct")


def example(study):
    # Scramble the order deliberately. Only raw arms have per-arm vote metrics.
    accuracy = {"G": 70., "O": 68.4}
    if study == "controls":
        accuracy.update(R=69.9, J=69., R47=69.9, R23=69.7, R11=70.1, J47=69.1, J23=69.2, J11=68.7)
        comparisons = {"R-G": (-.1, -.4, .2, "equivalent"), "J-G": (-1., -1.3, -.7, "loss")}
    else:
        accuracy.update(C=70.2, B=69.)
        comparisons = {"C-G": (.2, -.3, .7, "inconclusive"), "C-B": (1.2, .8, 1.6, "gain")}
    contrasts = {k: dict(gain_pp=g, low_pp=lo, high_pp=hi, decision=d)
                 for k, (g, lo, hi, d) in comparisons.items()}
    metrics = {k: dict(queries=1000, correct=round(v * 10), top1_pct=v)
               for k, v in accuracy.items() if k not in ("J", "R")}
    coverage = {k: dict(zip(FIELDS, (1.2 + i / 100, 84 - i, 1.8 + i / 100, 79 - i)))
                for i, k in enumerate(accuracy)}
    return {"config": {"study": study, "budget": 72}, "results": {
        "accuracy_pct": accuracy, "metrics": metrics, "contrasts": contrasts, "coverage": coverage,
    }}


@pytest.mark.parametrize("study", STUDIES)
def test_local_plot_without_wandb(tmp_path, monkeypatch, study):
    run = None if study == "controls" else Mock(settings=SimpleNamespace(mode="disabled"))
    monkeypatch.setattr(coverage_report, "wandb", None)
    output = tmp_path / study
    coverage_report.log_coverage(run, example(study), output)
    assert list(output.iterdir()) == [output / "intervals.png"]
    with Image.open(output / "intervals.png") as image:
        assert image.format == "PNG" and image.width > image.height > 800
        assert image.convert("L").getextrema()[0] < 100
    if run is not None:
        run.log.assert_not_called()
        run.save.assert_not_called()


@pytest.mark.parametrize("study", STUDIES)
def test_active_report_preserves_both_coverage_populations(tmp_path, monkeypatch, study):
    fake = SimpleNamespace(Image=Mock(), Table=SimpleNamespace)
    monkeypatch.setattr(coverage_report, "wandb", fake)
    run = Mock(settings=SimpleNamespace(mode="online"))
    labels = []
    savefig = Figure.savefig

    def capture(fig, path):
        labels.extend(t.get_text() for t in fig.texts)
        labels.extend(t.get_text() for ax in fig.axes for t in ax.texts)
        savefig(fig, path)

    monkeypatch.setattr(Figure, "savefig", capture)
    report = example(study)
    results = report["results"]
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(report))
    coverage_report.log_coverage(run, report, tmp_path)
    assert json.loads(metrics.read_text()) == report
    run.save.assert_called_once_with(str(metrics), base_path=str(tmp_path), policy="now")
    run.log.assert_called_once()
    data = run.log.call_args.args[0]
    assert data["coverage/intervals"] is fake.Image.return_value
    assert fake.Image.call_args.args[0] == str(tmp_path / "intervals.png")
    assert {"98.75% CI", "1,000 valid query patches", "Full lattice · bank + queries"} <= set(labels)

    arms, keys = STUDIES[study]
    scores = data["coverage/accuracy"].data
    geometry = data["coverage/geometry"].data
    assert [r[0] for r in scores] == [r[0] for r in geometry] == arms
    for (arm, _, seed, score), (_, coverage_seed, *values) in zip(scores, geometry, strict=True):
        assert seed == coverage_seed == ("Mean of 3" if arm in ("J", "R") else arm[1:] or "—")
        assert data[f"eval/{arm}/accuracy_pct"] == score == results["accuracy_pct"][arm]
        if arm in results["metrics"]:
            assert data[f"eval/{arm}/correct"] == results["metrics"][arm]["correct"]
        else:
            assert f"eval/{arm}/correct" not in data
        for field, v in zip(FIELDS, values, strict=True):
            assert data[f"eval/{arm}/{field}"] == v == results["coverage"][arm][field]
        if arm in arms[:4]:
            assert f"{score:.3f}%" in labels
            assert {f"{values[0]:.3f}", f"{values[1]:.2f}%", f"{values[2]:.3f}", f"{values[3]:.2f}%"} <= set(labels)

    contrasts = data["coverage/contrasts"].data
    assert [row[0] for row in contrasts] == keys
    for key, _, gain, low, high, decision in contrasts:
        row = results["contrasts"][key]
        assert decision == row["decision"] and decision.capitalize() in labels
        assert f"[{low:+.3f}, {high:+.3f}]" in labels
        for f, v in zip(("gain_pp", "low_pp", "high_pp"), (gain, low, high), strict=True):
            assert data[f"eval/{key}/{f}"] == v == row[f]
