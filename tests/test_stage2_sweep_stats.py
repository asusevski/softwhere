"""Offline Stage 2 sweeps, using independently gathered bootstrap draws."""

import hashlib
import json
import sys

import numpy as np
import pytest
import torch

from modeling import TokenLearnerSelectorHead
from stage2_model import _head_digest
import stage2_sweep_stats as stats


def _run(s, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        digest = _head_digest(TokenLearnerSelectorHead(768, num_tokens=s, sr_mode="conv", sr_ratio=4))
    val = [int((i + s + seed) % 5 < s//2) for i in range(11)]
    cfg = dict(arm="fixed", foveas=s, seed=seed, head_init="fresh_v10_conv", epochs=3, k=72, grid=37,
               batch_size=16, world_size=4, workers=4, device="tpu", lr=3e-5, weight_decay=0.01,
               steps_per_epoch=148, draws_per_epoch=9472, nms_distance=2, map_weight=1.0,
               train_count=9469, val_count=len(val), classes=list("abcdefghij"), initial_head_sha256=digest,
               head_sha256=digest, checkpoint_sha256="b"*64, train_sha256="a"*64, val_sha256="c"*64)
    totals = [0, 3, 4, 5, 6, 8, 0, 0, 0, 0]
    hits = [min(t, (i + s + seed) % 7) for i, t in enumerate(totals)]
    nms = [0, 2, 2, 4, 5, 6, 0, 0, 0, 0]

    def macro(row):
        return 100 * np.mean([h/t for h, t in zip(row, totals) if t])

    diag = dict(diagnostic_images=10, mean_pairwise_jaccard=0.25, peak_collision_fraction=0.2,
                mean_normalized_entropy=0.8, crowded_images=2, crowded_components=14,
                crowded_hits=sum(hits[4:6]), crowded_recall_pct=100*sum(hits[4:6])/14)
    ade = dict(sha256="d"*64, totals=totals, hits=hits, nms_hits=nms, eligible_images=5,
               macro_recall_pct=float(macro(hits)), nms_macro_recall_pct=float(macro(nms)), **diag)
    scores = dict(val_top1_pct=100*sum(val)/len(val), ade_small_recall_pct=100*sum(hits)/sum(totals),
                  nms_small_recall_pct=100*sum(nms)/sum(totals), draws_per_second=947.2,
                  **{"ade_" + k: v for k, v in diag.items()})
    history = [dict(epoch=i, resolution=37, ce=1/i, kl=0.1, grad_norm=2.0, train_seconds=10.0,
                    eval_seconds=1.0, **scores) for i in range(1, 4)]
    final = {"final/" + k: v for k, v in dict(scores, train_seconds=30.0).items()}
    return dict(config=cfg, val_hits=val, ade=ade, history=history, final=final, first_epoch=0,
                checkpoint_sha256=hashlib.sha256(f"{s}-{seed}".encode()).hexdigest())


@pytest.fixture
def runs(monkeypatch):
    monkeypatch.setitem(stats._PROTOCOL, "val_count", 11)
    monkeypatch.setattr(stats, "_ADE_IMAGES", 10)
    return {f"s{s}r{seed}": _run(s, seed) for seed in (42, 43) for s in (2, 4, 8)}


def _direct(seed, a, b, counts, *, family=4):
    counts = np.asarray(counts)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    ix = torch.randint(len(counts), (21000, len(counts)), generator=rng).numpy()
    ix = ix[counts[ix].sum(1) > 0][:20000]
    diff = np.subtract(a, b)
    draws = 100 * diff[ix].sum(1) / counts[ix].sum(1)
    lo, hi = np.percentile(draws, [2.5/family, 100 - 2.5/family])
    return dict(gain_pp=100*diff.sum()/counts.sum(), low_pp=lo, high_pp=hi)


def test_cli_per_seed_paired_resampling(runs, tmp_path, monkeypatch, capsys):
    for job, run in runs.items():
        (tmp_path/job).mkdir()
        (tmp_path/job/"metrics.json").write_text(json.dumps(run))
    monkeypatch.setattr(sys, "argv", ["stage2_sweep_stats.py", str(tmp_path), "maps"])
    before = torch.random.get_rng_state()
    stats.main()
    assert torch.equal(before, torch.random.get_rng_state())
    out = json.loads(capsys.readouterr().out)
    assert out["family_size"] == 4 and out["interval_pct"] == 98.75
    assert out["bootstrap_draws"] == 20_000 and set(out["seeds"]) == {"42", "43"}
    assert out["data"]["components"] == 26 and out["data"]["nms_hits"] == 19
    assert out["data"]["nms_crowded_recall_pct"] == pytest.approx(100 * 11 / 14)
    assert len({job["initial_head_sha256"] for job in out["jobs"].values()}) == 6
    for seed in (42, 43):
        contrasts = out["seeds"][str(seed)]["contrasts"]
        baseline = runs[f"s4r{seed}"]
        assert len(contrasts) == 4
        for s in (2, 8):
            label = f"s{s}r{seed}"
            row, job = runs[label], out["jobs"][label]
            assert job["history"] == row["history"]
            assert job["ade_mean_pairwise_jaccard"] == 0.25
            assert job["ade_crowded_recall_pct"] == 100*sum(row["ade"]["hits"][4:6])/14
            assert contrasts[f"val_top1/s{s}-s4"] == pytest.approx(
                _direct(seed, row["val_hits"], baseline["val_hits"], [1]*11))
            assert contrasts[f"ade_small_recall/s{s}-s4"] == pytest.approx(
                _direct(seed, row["ade"]["hits"], baseline["ade"]["hits"], row["ade"]["totals"]))


@pytest.mark.parametrize("key,value", [
    ("seed", 43), ("foveas", 8), ("lr", 1e-4), ("head_init", "warm"), ("train_sha256", "d"*64),
    ("val_sha256", "a"*64), ("checkpoint_sha256", "c"*64), ("draws_per_epoch", 9471),
    ("map_weight", True), ("extra_optimizer", "other"),
])
def test_config_mismatch(runs, key, value):
    runs["s2r42"]["config"][key] = value
    with pytest.raises(ValueError):
        stats.compare(runs)


@pytest.mark.parametrize("key", ["totals", "nms_hits"])
def test_row_parity_even_with_identical_sums(runs, key):
    row = runs["s8r43"]["ade"][key]
    row[1], row[4] = row[4], row[1]
    with pytest.raises(ValueError, match=key):
        stats.compare(runs)


@pytest.mark.parametrize("problem", ["missing", "extra", "resumed", "initial", "duplicate", "hits",
                                     "boolean", "ade_hash", "crowded", "macro", "stale", "history",
                                     "nms", "epoch", "entropy", "nan", "short", "collision", "implied_hits"])
def test_invalid_job_or_metrics(runs, problem):
    run = runs["s4r43"]
    if problem == "missing":
        del runs["s8r42"]
    elif problem == "extra":
        runs["s4r44"] = run
    elif problem == "resumed":
        run["first_epoch"] = 1
    elif problem == "initial":
        run["config"].update(head_sha256="9"*64, initial_head_sha256="9"*64)
    elif problem == "duplicate":
        run["checkpoint_sha256"] = runs["s8r42"]["checkpoint_sha256"]
    elif problem == "hits":
        run["ade"]["hits"][0] = 1
    elif problem == "boolean":
        run["val_hits"][0] = False
    elif problem == "ade_hash":
        run["ade"]["sha256"] = "e"*64
    elif problem == "crowded":
        run["ade"]["crowded_hits"] += 1
    elif problem == "macro":
        run["ade"]["macro_recall_pct"] += 1
    elif problem == "stale":
        run["final"]["final/val_top1_pct"] += 0.1
    elif problem == "history":
        run["history"].pop()
    elif problem == "nms":
        run["history"][0]["nms_small_recall_pct"] += 1
    elif problem == "epoch":
        run["history"][1]["epoch"] = 3
    elif problem == "entropy":
        run["history"][0]["ade_mean_normalized_entropy"] = 1.2
    elif problem == "nan":
        run["history"][1]["ade_mean_pairwise_jaccard"] = float("nan")
    elif problem == "short":
        run["ade"]["hits"].pop()
    elif problem == "collision":
        run["history"][0]["ade_peak_collision_fraction"] = 0.15
    elif problem == "implied_hits":
        run["history"][0]["ade_small_recall_pct"] = 0.0
    with pytest.raises(ValueError):
        stats.compare(runs)


_WEIGHTS = {"k0": 0.0, "k01": 0.1, "k05": 0.5, "k1": 1.0, "k2": 2.0}


@pytest.fixture
def kl_runs(monkeypatch):
    monkeypatch.setitem(stats._PROTOCOL, "val_count", 11)
    monkeypatch.setattr(stats, "_ADE_IMAGES", 10)
    result = {}
    for seed in (42, 43):
        for i, (arm, weight) in enumerate(_WEIGHTS.items(), 1):
            # Vary the synthetic predictions while keeping the warm-start
            # metadata identical. Warm starts store only final ADE rows.
            job = result[f"{arm}r{seed}"] = _run(2*i, seed)
            c = job["config"]
            del c["initial_head_sha256"], c["head_init"]
            c.update(foveas=4, map_weight=weight, head_sha256="e"*64)
            for key in stats.DIAGNOSTIC_FIELDS:
                del job["ade"][key], job["final"][f"final/ade_{key}"]
                for row in job["history"]:
                    del row[f"ade_{key}"]
            for row in job["history"]:
                row.update(kl=0.8/row["epoch"], grad_norm=i + row["epoch"]/10)
    return result


def test_kl_cli_all_contrasts_and_descriptive_trajectories(kl_runs, tmp_path, monkeypatch, capsys):
    for job, run in kl_runs.items():
        (tmp_path/job).mkdir()
        (tmp_path/job/"metrics.json").write_text(json.dumps(run))
    for task in ("hr", "ade"):
        (tmp_path/task).mkdir()
        (tmp_path/task/"metrics.json").write_text("unrelated transfer evaluation")
    monkeypatch.setattr(sys, "argv", ["stage2_sweep_stats.py", str(tmp_path), "kl"])
    stats.main()
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "kl" and set(out["jobs"]) == set(kl_runs)
    assert out["bootstrap_draws"] == 20000 and out["family_size"] == 8 and out["interval_pct"] == 99.375
    assert out["data"]["head_sha256"] == "e"*64
    assert out["data"]["nms_crowded_recall_pct"] == pytest.approx(100*11/14)
    for seed in (42, 43):
        contrasts = out["seeds"][str(seed)]["contrasts"]
        baseline = kl_runs[f"k1r{seed}"]
        assert len(contrasts) == 8
        for arm, weight in _WEIGHTS.items():
            name = f"{arm}r{seed}"
            run, job = kl_runs[name], out["jobs"][name]
            assert job["history"] == run["history"] and job["map_weight"] == weight
            assert job["grad_norm"] == run["history"][-1]["grad_norm"]
            assert job["unweighted_kl"] == 0.8/3
            ade = run["ade"]
            assert job["ade_crowded_recall_pct"] == pytest.approx(100*sum(ade["hits"][4:6])/14)
            if arm == "k1":
                continue
            assert contrasts[f"val_top1/{arm}-k1"] == pytest.approx(
                _direct(seed, run["val_hits"], baseline["val_hits"], [1]*11, family=8))
            assert contrasts[f"ade_small_recall/{arm}-k1"] == pytest.approx(
                _direct(seed, ade["hits"], baseline["ade"]["hits"], ade["totals"], family=8))


@pytest.mark.parametrize("field,value", [
    ("seed", 42), ("foveas", 8), ("map_weight", 0.1), ("map_weight", False), ("map_weight", 1e-12),
    ("head_init", "fresh_v10_conv"), ("initial_head_sha256", "e"*64), ("head_sha256", "f"*64),
    ("train_sha256", "9"*64), ("checkpoint_sha256", "f"*64), ("nms_distance", 1),
    ("weight_decay", 0.001), ("additional_setting", 9),
])
def test_kl_mismatched_config(kl_runs, field, value):
    kl_runs["k0r43"]["config"][field] = value
    with pytest.raises(ValueError):
        stats.compare(kl_runs, "kl")


@pytest.mark.parametrize("problem", ["missing", "duplicate", "nms", "norm", "kl", "same_hash", "fresh"])
def test_kl_inconsistent_evidence(kl_runs, problem):
    run = kl_runs["k05r42"]
    if problem == "missing":
        del kl_runs["k1r43"]
    elif problem == "duplicate":
        run["checkpoint_sha256"] = kl_runs["k1r42"]["checkpoint_sha256"]
    elif problem == "nms":
        run["ade"]["nms_hits"][1:3] = [1, 3]
    elif problem == "norm":
        run["history"][1]["grad_norm"] = -1
    elif problem == "kl":
        run["history"][0]["kl"] = float("nan")
    elif problem == "same_hash":
        for r in kl_runs.values():
            r["config"]["head_sha256"] = r["config"]["checkpoint_sha256"]
    elif problem == "fresh":
        for r in kl_runs.values():
            r["config"]["head_init"] = "fresh_v10_conv"
    with pytest.raises(ValueError):
        stats.compare(kl_runs, "kl")
