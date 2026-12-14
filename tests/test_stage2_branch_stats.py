"""Synthetic branches with a shared epoch-two source and measured replay drift."""

from copy import deepcopy
import hashlib
import json
import sys

import pytest
import torch

import stage2_branch_stats as stats
from test_stage2_sweep_stats import _direct


def _digest(name):
    return hashlib.sha256(name.encode()).hexdigest()


def _record(seed, role):
    fixed = role == "f"
    c = dict(arm="fixed" if fixed else "progressive", seed=seed, foveas=4, epochs=3, k=72, grid=37,
             batch_size=16, world_size=4, workers=4, device="tpu", lr=3e-5, weight_decay=0.01,
             steps_per_epoch=148, draws_per_epoch=9472, nms_distance=2, map_weight=1.0,
             train_count=9469, val_count=9, classes=list("abcdefghij"), head_sha256="a"*64,
             checkpoint_sha256="b"*64, train_sha256="c"*64, val_sha256="d"*64)
    branch = role.startswith("g")
    if branch:
        c.update(final_grid=int(role[1:]), resume_sha256=_digest(f"resume{seed}"))
    schedule = [37]*3 if fixed else [6, 18, c.get("final_grid", 37)]
    val = [1, 0, 1, 0, 1, 1, 0, 1, 0]
    totals = [0, 3, 5, 6, 8, 0, 7, 0, 0, 0]
    hits = [0, 1, 2, 3, 4, 0, 1, 0, 0, 0]
    nms = [0, 2, 2, 5, 5, 0, 3, 0, 0, 0]
    if role == "g18":
        val[:4] = [0, 1, 0, 0]
        hits[1:5] = [3, 3, 2, 1]
    elif fixed:
        val[1] = 1
        hits[3] += 1
    elif role == "g37" and seed == 42:
        val[:2] = [0, 1]
        hits[1:3] = [2, 1]

    def macro(row):
        return sum(100*h/t for h, t in zip(row, totals) if t) / 5

    ade = dict(sha256="e"*64, totals=totals, hits=hits, nms_hits=nms, eligible_images=5,
               macro_recall_pct=macro(hits), nms_macro_recall_pct=macro(nms))
    history = []
    for i, (grid, seconds) in enumerate(zip(schedule, [60., 40., 10.]), 1):
        history.append(dict(epoch=i, resolution=grid, ce=seed/i, kl=0.5/i, grad_norm=2.0, eval_seconds=4.,
                            train_seconds=seconds, draws_per_second=9472/seconds,
                            nms_small_recall_pct=100*sum(nms)/sum(totals),
                            val_top1_pct=100*(sum(val) if i == 3 else i)/len(val),
                            ade_small_recall_pct=100*(sum(hits) if i == 3 else 2*i)/sum(totals)))
    final = {"final/" + k: history[-1][k] for k in ("val_top1_pct", "ade_small_recall_pct", "nms_small_recall_pct")}
    final.update({"final/train_seconds": 110., "final/draws_per_second": 3*9472/110})
    source = "p" if role == "g37" and seed == 43 else role
    return dict(config=c, first_epoch=2 if branch else 0, val_hits=val, ade=ade, history=history,
                final=final, checkpoint_sha256=_digest(f"{source}{seed}"))


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.setitem(stats._PROTOCOL, "val_count", 9)
    monkeypatch.setattr(stats, "_ADE_IMAGES", 10)
    runs = {f"{g}r{s}": _record(s, g) for s in (42, 43) for g in ("g18", "g37")}
    refs = {f"{a}{s}": _record(s, a) for s in (42, 43) for a in ("p", "f")}
    return runs, refs


def test_cli_ordered_replay_and_independent_paired_draws(evidence, tmp_path, monkeypatch, capsys):
    runs, refs = evidence
    for root, records in ((tmp_path, runs), (tmp_path/"reference", refs)):
        for name, record in records.items():
            (root/name).mkdir(parents=True)
            (root/name/"metrics.json").write_text(json.dumps(record))
    monkeypatch.setattr(sys, "argv", ["stage2_branch_stats.py", str(tmp_path)])
    rng = torch.random.get_rng_state()
    stats.main()
    assert torch.equal(rng, torch.random.get_rng_state())
    out = json.loads(capsys.readouterr().out)
    assert out["interval_pct"] == 97.5 and out["family_size"] == 2 and out["bootstrap_draws"] == 20000
    assert out["validation_grid"] == 37 and out["timing_epoch"] == 3
    assert out["data"]["crowded_components"] == 21 and out["data"]["crowded_images"] == 3
    assert out["reference"]["f42"]["schedule"] == [37, 37, 37]
    for seed in (42, 43):
        row = out["seeds"][str(seed)]
        a, b = runs[f"g37r{seed}"], runs[f"g18r{seed}"]
        job = out["jobs"][f"g18r{seed}"]
        assert job["schedule"] == [6, 18, 18]
        assert job["train_seconds"] == 10 and job["draws_per_second"] == 947.2
        assert row["resume_sha256"] == a["config"]["resume_sha256"]
        assert len(row["contrasts"]) == 2
        assert row["contrasts"]["val_top1/g37-g18"] == pytest.approx(
            _direct(seed, a["val_hits"], b["val_hits"], [1]*9, family=2))
        assert row["contrasts"]["ade_small_recall/g37-g18"] == pytest.approx(
            _direct(seed, a["ade"]["hits"], b["ade"]["hits"], a["ade"]["totals"], family=2))
        assert row["descriptive"]["g37-g18"]["ade_crowded_recall_pp"] == pytest.approx(100 * 4/21)
        assert row["descriptive"]["p-f"]["val_top1_pp"] == pytest.approx(-100/9)
        assert row["descriptive"]["g37-p"]["ade_small_recall_pp"] == 0
    drift = out["seeds"]["42"]["replay"]
    assert not drift["ordered_rows_match"] and not drift["checkpoint_match"]
    assert drift["val_mismatched_images"] == drift["ade_mismatched_images"] == 2
    assert drift["val_gained"] == drift["val_lost"] == 1
    exact = out["seeds"]["43"]["replay"]
    assert exact["ordered_rows_match"] and exact["checkpoint_match"]


@pytest.mark.parametrize("field,value", [
    ("final_grid", 37), ("final_grid", 18.0), ("seed", 43), ("arm", "fixed"), ("map_weight", 0.1),
    ("resume_sha256", "f"*64), ("head_sha256", "e"*64), ("unknown_setting", 1),
])
def test_branch_config_must_match_progressive_reference(evidence, field, value):
    runs, refs = evidence
    runs["g18r42"]["config"][field] = value
    with pytest.raises(ValueError):
        stats.compare(runs, refs)


@pytest.mark.parametrize("problem", [
    "missing", "missing_reference", "wrong_epoch", "resolution", "prefix", "both_prefixes", "resume_reused",
    "stale_reference", "duplicate", "base", "nms", "split", "hits", "timing", "teacher", "reference_grid",
])
def test_reject_invalid_provenance_or_counts(evidence, problem):
    runs, refs = evidence
    g = runs["g37r42"]
    if problem == "missing":
        del runs["g18r43"]
    elif problem == "missing_reference":
        del refs["p43"]
    elif problem == "wrong_epoch":
        g["first_epoch"] = 0
    elif problem == "resolution":
        g["history"][2]["resolution"] = 18
    elif problem == "prefix":
        g["history"][0]["kl"] += 1e-12
    elif problem == "both_prefixes":
        for key in ("g37r42", "g18r42"):
            runs[key]["history"][:2] = deepcopy(refs["p43"]["history"][:2])
    elif problem == "resume_reused":
        for key in ("g37r43", "g18r43"):
            runs[key]["config"]["resume_sha256"] = g["config"]["resume_sha256"]
    elif problem == "stale_reference":
        refs["f43"]["final"]["final/val_top1_pct"] = 0
    elif problem == "duplicate":
        g["checkpoint_sha256"] = refs["f42"]["checkpoint_sha256"]
    elif problem == "base":
        refs["p42"]["config"]["head_sha256"] = "9"*64
    elif problem == "nms":
        refs["f43"]["ade"]["nms_hits"][1:3] = [1, 3]
    elif problem == "split":
        g["ade"]["sha256"] = "9"*64
    elif problem == "hits":
        g["ade"]["hits"][0] = True
    elif problem == "timing":
        g["history"][-1]["train_seconds"] *= 2
    elif problem == "teacher":
        g["history"][-1]["nms_small_recall_pct"] = 0.
    elif problem == "reference_grid":
        refs["p42"]["history"][-1]["resolution"] = 18
    with pytest.raises(ValueError):
        stats.compare(runs, refs)
