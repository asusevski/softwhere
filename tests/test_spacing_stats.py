import hashlib
import json
import sys

import numpy as np
import pytest
import torch

import spacing_stats as stats
from stage2_spacing import config_digest, summarize


@pytest.fixture
def runs(monkeypatch):
    totals = [0, 3, 8, 4, 0, 6, 9, 7, 3]
    monkeypatch.setattr(stats, "_SIZES", {"imagenette": 6, "ade": len(totals)})
    result = {}
    for r, name in enumerate(("f42", "p42", "p43", "f43")):
        cfg = dict(arm="fixed" if name[0] == "f" else "progressive", seed=int(name[1:]),
                   epoch=3, epochs=3, k=72, grid=37, foveas=4, nms_distance=2, distances=[1, 2, 3],
                   train_count=9469, val_count=6, ade_count=len(totals), classes=list("abcdefghij"),
                   batch_size=16, world_size=4, workers=4, warmup_steps=3, device="tpu",
                   teacher_top1_conditional=True)
        for field in ("val", "ade", "train", "checkpoint", "head", "weights", "source_config", "source_metrics"):
            tag = field + (name if field in ("weights", "source_config", "source_metrics") else "")
            cfg[field + "_sha256"] = hashlib.sha256(tag.encode()).hexdigest()
        im, ade = {}, {"totals": totals.copy()}
        for i, a in enumerate(stats.ARMS):
            for rows, n in ((im, 6), (ade, len(totals))):
                rows[a + "_overlap"] = [72 if a.endswith("2") else 25] * n
                rows[a + "_fallback"] = [int(a.endswith("3") and j == 1) for j in range(n)]
            im[a + "_right"] = [int(j <= (i+r) % 6) for j in range(6)]
            offset = r if a.startswith("student") else 0
            ade[a + "_hits"] = [min(t, (i + 2*j + offset) % 6) for j, t in enumerate(totals)]
        result[name] = dict(config=cfg, config_sha256=config_digest(cfg), d2_parity=True,
                            imagenette=im, ade=ade, summary=summarize(im, ade))
    return result


def test_cli_matches_direct_image_resampling(runs, tmp_path, capsys, monkeypatch):
    for name, run in runs.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(json.dumps(run))
    monkeypatch.setattr(sys, "argv", ["spacing_stats.py", str(tmp_path)])
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert report["bootstrap_draws"] == 20_000 and report["interval_pct"] == 99
    assert set(report["checkpoints"]) == set(runs)
    pairs = ["student_d1-student_d2", "student_d3-student_d2",
             "student_d1-teacher_d1", "student_d2-teacher_d2", "student_d3-teacher_d3"]
    for name, run in runs.items():
        row = report["checkpoints"][name]
        assert row["seed"] == int(name[1:])
        assert set(row["contrasts"]) == set(pairs)
        assert row["summary"]["ade_fallback_picks"]["student_d3"] == 1
        assert row["summary"]["imagenette_overlap_pct"]["teacher_d2"] == 100
        ade, im = run["ade"], run["imagenette"]
        n = np.asarray(ade["totals"])
        rng = torch.Generator().manual_seed(int(name[1:]))
        ix = torch.randint(len(n), (21000, len(n)), generator=rng).numpy()
        ix = ix[n[ix].sum(1) > 0][:20000]
        for pair in pairs:
            a, b = pair.split("-")
            d = np.subtract(ade[a + "_hits"], ade[b + "_hits"])
            draws = 100 * d[ix].sum(1) / n[ix].sum(1)
            low, high = np.percentile(draws, [0.5, 99.5])
            assert row["contrasts"][pair] == pytest.approx(dict(
                gain_pp=100 * d.sum() / n.sum(), low_pp=low, high_pp=high,
                crowded_recall_pp=100 * d[n >= 6].sum() / n[n >= 6].sum(),
                top1_pp=100 * np.subtract(im[a + "_right"], im[b + "_right"]).mean(),
            ))


@pytest.mark.parametrize("key,value", [
    ("arm", "progressive"), ("seed", 43), ("val_sha256", "d"*64), ("distances", [1, 3, 2]),
    ("distances", [True, 2, 3]), ("classes", list("aaaaaaaaaa")),
    ("weights_sha256", None), ("teacher_top1_conditional", False), ("k", 71),
])
def test_bad_provenance(runs, key, value):
    r = runs["f42"]
    r["config"][key] = runs["p42"]["config"][key] if value is None else value
    r["config_sha256"] = config_digest(r["config"])
    with pytest.raises(ValueError):
        stats.compare(runs)


@pytest.mark.parametrize("field,value", [
    ("student_d2_overlap", 71), ("teacher_d1_fallback", 1), ("student_d3_fallback", 9),
    ("student_d2_hits", 4), ("student_d3_hits", True), ("totals", 2), ("teacher_d2_right", -1),
    ("teacher_d1_hits", 1), ("teacher_d3_overlap", 29), ("totals", 5),
])
def test_bad_rows_even_when_summary_updated(runs, field, value):
    r = runs["p43"]
    r["imagenette" if field.endswith("right") else "ade"][field][1] = value
    r["summary"] = summarize(r["imagenette"], r["ade"])
    with pytest.raises(ValueError):
        stats.compare(runs)


def test_missing_run_or_inconsistent_evidence(runs):
    for patch in (dict(d2_parity=False), dict(config_sha256="a"*64), dict(summary={}), dict(ade={})):
        with pytest.raises(ValueError):
            stats.compare({**runs, "p42": {**runs["p42"], **patch}})
    del runs["f43"]
    with pytest.raises(ValueError):
        stats.compare(runs)


def test_impossible_hit_change_with_same_selection(runs):
    run = runs["f42"]
    run["ade"]["student_d1_overlap"][1] = 72
    run["summary"] = summarize(run["imagenette"], run["ade"])
    with pytest.raises(ValueError, match="unshared"):
        stats.compare(runs)
