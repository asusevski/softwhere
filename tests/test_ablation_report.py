"""Offline reporting tests. No W&B initialization or model downloads."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

import ablation_report


IDS = ("F2-L1", "L2-L1", "F2-L2", "F2-U2", "A2-L2", "F2-A2", "F1-L1", "interaction")
ARMS = ("L1", "L2", "A1", "A2", "F1", "F2", "U1", "U2",
        "U1_11", "U2_11", "U1_23", "U2_23", "U1_47", "U2_47")


def report_for(budget, replay):
    results = {}
    for precision in (["bf16", "fp32"] if replay else ["fp32"]):
        scores = dict(L1=60, L2=62.9, A1=60.2, A2=62.2, F1=60.76, F2=63.3, U1=59, U2=61.3)
        for seed, offset in [(11, .1), (23, -.1), (47, 0)]:
            for arm in ("U1", "U2"):
                scores[f"{arm}_{seed}"] = scores[arm] + offset
        contrasts = {}
        for key, gain, width, decision in [
            ("interaction", -.36, .72, "inconclusive"), ("F1-L1", .76, .19, "gain"),
            ("F2-A2", 1.1, .41, "gain"), ("A2-L2", -.70, .18, "loss"),
            ("F2-U2", 2, 1.35, "gain"), ("F2-L2", .4, .49, "inconclusive"),
            ("L2-L1", 2.9, .64, "gain"), ("F2-L1", 3.3, .59, "gain"),
        ]:
            if precision == "bf16" and key == "F2-L2":
                width, decision = .08, "equivalent"
            contrasts[key] = dict(gain_pp=gain, low_pp=gain - width,
                                  high_pp=gain + width, decision=decision)
        results[precision] = dict(accuracy_pct=scores, contrasts=contrasts)
    return {"config": {"budget": budget}, "results": results}


@pytest.mark.parametrize("run", [None, Mock(settings=SimpleNamespace(mode="disabled"))])
def test_local_png_without_wandb(tmp_path, monkeypatch, run):
    monkeypatch.setattr(ablation_report, "wandb", None)
    report = report_for(16, replay=False)
    for row in report["results"]["fp32"]["contrasts"].values():
        row.update(gain_pp=0, low_pp=0, high_pp=0, decision="equivalent")
    output = tmp_path / "budget16"
    ablation_report.log_ablation(run, report, output)
    with Image.open(output / "intervals.png") as png:
        assert png.format == "PNG" and png.width > png.height > 800
        assert png.convert("L").getextrema()[0] < 100
    if run is not None:
        run.log.assert_not_called()
        run.save.assert_not_called()


@pytest.mark.parametrize("budget,replay", [(128, False), (72, True)])
def test_active_run_preserves_scores_intervals_and_decisions(tmp_path, monkeypatch, budget, replay):
    run = Mock(settings=SimpleNamespace(mode="online"))
    fake = SimpleNamespace(Image=Mock(), Table=SimpleNamespace)
    monkeypatch.setattr(ablation_report, "wandb", fake)
    report = report_for(budget, replay)
    report["results"]["fp32"]["tie_fraction"] = {"F2": .02}
    if replay:
        report["results"]["bf16"]["overlap_fraction"] = {"L1": .98}
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(report))
    ablation_report.log_ablation(run, report, tmp_path)
    assert report == json.loads(metrics.read_text())
    run.save.assert_called_once_with(str(metrics), base_path=str(tmp_path), policy="now")
    run.log.assert_called_once()
    payload = run.log.call_args.args[0]
    assert payload["eval/fp32/F2/tie_fraction"] == .02
    if replay:
        assert payload["eval/bf16/L1/overlap_fraction"] == .98
    assert payload["ablation/intervals"] is fake.Image.return_value
    assert fake.Image.call_args.args[0] == str(tmp_path / "intervals.png")
    assert str(budget) in fake.Image.call_args.kwargs["caption"]
    assert (tmp_path / "intervals.png").is_file()

    contrasts = payload["ablation/contrasts"].data
    scores = payload["ablation/accuracy"].data
    precisions = ["fp32", "bf16"] if replay else ["fp32"]
    assert [r[:3] for r in contrasts] == [[budget, p.upper(), k] for p in precisions for k in IDS]
    assert len(scores) == len(ARMS) * len(precisions)
    for p in precisions:
        result = report["results"][p]
        for arm in ARMS:
            expected = result["accuracy_pct"][arm]
            assert [budget, p.upper(), arm, expected] in scores
            assert payload[f"eval/{p}/{arm}/accuracy_pct"] == expected
        for key in IDS:
            row = result["contrasts"][key]
            values = []
            for field in ("gain_pp", "low_pp", "high_pp"):
                assert payload[f"eval/{p}/{key}/{field}"] == row[field]
                values.append(row[field])
            entry = next(r for r in contrasts if r[1:3] == [p.upper(), key])
            assert entry[4:] == [*values, row["decision"]]
            if p == "bf16":
                assert payload[f"eval/bf16/{key}/decision_changed"] == int(key == "F2-L2")
    if not replay:
        assert not any("bf16" in key for key in payload)
