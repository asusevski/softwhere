"""CPU references for the paired curriculum pilot endpoints."""

import json
import sys

import numpy as np
import pytest
import torch

import stage2_stats as stats


def _run(arm):
    fixed = arm == "fixed"
    return {
        "config": dict(
            arm=arm, seed=42, epochs=3, batch_size=16, world_size=4, k=72, lr=3e-5,
            train_count=9469, val_count=11, weight_decay=0.01, map_weight=1.0, nms_distance=2,
            train_sha256="a" * 64, val_sha256="b" * 64, checkpoint_sha256="c" * 64,
            head_sha256="d" * 64,
        ),
        "val_hits": [1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0] if fixed else [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1],
        "ade": {
            "sha256": "e" * 64, "totals": [0, 9, 3, 4, 0, 21, 7, 5, 3],
            "hits": [0, 6, 2, 1, 0, 8, 2, 3, 3] if fixed else [0, 5, 0, 4, 0, 14, 3, 2, 2],
            "nms_hits": [0, 3, 2, 3, 0, 9, 2, 1, 1],
        },
    }


def _reference(fixed, progressive, totals):
    # Gather whole images directly and compute both rates independently.
    rng = torch.Generator(device="cpu").manual_seed(42)
    ids = torch.randint(len(totals), (20_100, len(totals)), generator=rng).numpy()
    ids = ids[np.array(totals)[ids].sum(1) > 0][:20_000]
    ids = np.vstack((np.arange(len(totals)), ids))
    denom = np.array(totals)[ids].sum(1)
    a, b = (100 * np.array(values)[ids].sum(1) / denom for values in (fixed, progressive))
    low, high = np.percentile((b - a)[1:], [1.25, 98.75])
    return dict(images=len(totals), total=sum(totals), fixed_hits=sum(fixed), progressive_hits=sum(progressive),
                fixed_pct=a[0], progressive_pct=b[0], gain_pp=b[0] - a[0], low_pp=low, high_pp=high)


def test_paired_whole_images_against_direct_resampling(monkeypatch):
    a, b = _run("fixed"), _run("progressive")
    a["history"] = [dict(resolution=37)] * 3
    b["history"] = [dict(resolution=r) for r in (6, 18, 37)]
    before = torch.random.get_rng_state()
    report = stats.compare(a, b)
    assert torch.equal(before, torch.random.get_rng_state())
    assert report["bootstrap_draws"] == 20_000 and report["seed"] == 42
    assert report["family_size"] == 2 and report["family_confidence_pct"] == 95
    assert report["interval_pct"] == 97.5 and report["adjustment"] == "Bonferroni"
    assert report["ade_nms_verified"] is True
    assert report["val_top1"] == pytest.approx(_reference(a["val_hits"], b["val_hits"], [1] * 11))
    assert report["ade_small_component_recall"] == pytest.approx(
        _reference(a["ade"]["hits"], b["ade"]["hits"], a["ade"]["totals"])
    )
    monkeypatch.setattr(stats.ablation_stats, "_MAX_INDICES", 2048)
    assert stats.compare(a, b) == report


def test_cli_redraws_empty_samples_without_optional_control(tmp_path, monkeypatch, capsys):
    paths = []
    for arm, hits in (("fixed", 1), ("progressive", 3)):
        run = _run(arm)
        run["ade"] = dict(sha256="e" * 64, hits=[0, 0, 0, hits], totals=[0, 0, 0, 4])
        path = tmp_path / arm / "metrics.json"
        path.parent.mkdir()
        path.write_text(json.dumps(run))
        paths.append(str(path))
    monkeypatch.setattr(sys, "argv", ["stage2_stats.py", *paths])
    stats.main()
    result = json.loads(capsys.readouterr().out)
    assert result["ade_nms_verified"] is False
    ade = result["ade_small_component_recall"]
    assert ade["images"] == 4 and ade["total"] == 4
    assert ade["gain_pp"] == ade["low_pp"] == ade["high_pp"] == 50


@pytest.mark.parametrize("key,value", [
    ("arm", "fixed"), ("seed", True), ("seed", 43), ("batch_size", 0), ("epochs", 4),
    ("world_size", 1), ("k", 16), ("lr", float("nan")), ("lr", -1), ("lr", 1e-4),
    ("train_count", 10), ("val_count", 12), ("head_sha256", "x" * 64),
    ("val_sha256", "9" * 64), ("checkpoint_sha256", "0" * 64), ("train_sha256", None),
    ("map_weight", 0.5), ("weight_decay", 0), ("nms_distance", 1), ("optimizer", "other"),
])
def test_rejects_unmatched_or_invalid_config(key, value):
    a, b = _run("fixed"), _run("progressive")
    b["config"][key] = value
    with pytest.raises(ValueError):
        stats.compare(a, b)


def test_rejects_mislabeled_curriculum_when_history_available():
    a, b = _run("fixed"), _run("progressive")
    b["history"] = [dict(resolution=37)] * 3
    with pytest.raises(ValueError, match="resolution"):
        stats.compare(a, b)


@pytest.mark.parametrize("arm", ["fixed", "progressive"])
def test_requires_both_nms_controls_when_one_present(arm):
    a, b = _run("fixed"), _run("progressive")
    del (a if arm == "fixed" else b)["ade"]["nms_hits"]
    with pytest.raises(ValueError, match="nms_hits"):
        stats.compare(a, b)


@pytest.mark.parametrize("problem", [
    "hash", "val_bool", "val_range", "different_totals", "no_targets", "ade_negative",
    "ade_length", "ade_excess", "different_nms", "non_integer_nms", "impossible_nms",
])
def test_rejects_unpaired_or_invalid_counts(problem):
    a, b = _run("fixed"), _run("progressive")
    ade = b["ade"]
    if problem == "hash":
        ade["sha256"] = "a" * 64
    elif problem.startswith("val"):
        b["val_hits"][0] = True if problem == "val_bool" else 2
    elif problem == "different_totals":
        ade["totals"][1:3] = [8, 4]
    elif problem == "no_targets":
        for run in (a, b):
            run["ade"] = dict(sha256="e" * 64, hits=[0], totals=[0])
    elif problem == "ade_negative":
        ade["hits"][1] = -1
    elif problem == "ade_length":
        ade["hits"].pop()
    elif problem == "ade_excess":
        ade["hits"][0] = 1
    elif problem == "different_nms":
        ade["nms_hits"][1:3] = [2, 3]  # same total, different images
    elif problem == "non_integer_nms":
        ade["nms_hits"][1] = 3.0
    else:
        for run in (a, b):
            run["ade"]["nms_hits"][0] = 1
    with pytest.raises(ValueError):
        stats.compare(a, b)
