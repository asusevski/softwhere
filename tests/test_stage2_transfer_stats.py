"""Check per-checkpoint families, paired image resampling and evidence gates."""

import hashlib
import json
import sys

import numpy as np
import pytest
import torch

from stage2_transfer import methods
import stage2_transfer_stats as stats
from transfer_data import IMAGENET_REVISION


def _make(task, *, full=True):
    hr = task == "hr"
    distances, budgets = ([1, 2, 3], [16, 72, 128]) if full else ([2], [72])
    sources = {}
    labels = ("f42", "f43") if full else ("s8", "s2", "w0", "w05")
    for label in labels:
        sources[label] = dict(
            arm="fixed", seed=43 if label == "f43" else 42, nms_distance=2,
            foveas=int(label[1:]) if label.startswith("s") else 4,
            map_weight={"w0": 0, "w05": 0.5}.get(label, 1.0),
            weights_sha256=hashlib.sha256(label.encode()).hexdigest(),
        )
    cfg = dict(
        task=task, images=5000 if hr else 22210, train_count=0 if hr else 20210, neighbors=3 if hr else 20,
        seed=42, limit=None, world_size=4, batch_per_chip=16, budgets=budgets, distances=distances,
        resolution=518, architecture="DINOv2 ViT-B/14", spacing_control=True, checkpoint_sha256="a"*64,
        map_resize_dtype="float32", spatial_tie_break="lowest flat patch ID", selector_dtype="float32",
        extractor="shared frozen LookWhere", methods=methods(sources, distances), stage2=sources,
        bootstrap_unit="image", bootstrap_draws=2000, vote="uniform cosine, lowest class on ties",
    )
    if hr:
        cfg["dataset_revision"] = IMAGENET_REVISION
    queries = [1]*5000 if hr else [0, 1, 10, 5]*500
    rows, results = {}, {}
    for k in budgets:
        for j, method in enumerate(cfg["methods"]):
            key = f"{method}_k{k}"
            correct = [q if (i+k) % 11 < j else 0 for i, q in enumerate(queries)]
            rows[key] = dict(queries=queries.copy(), correct=correct)
            results[key] = dict(correct=sum(correct), queries=sum(queries), top1_pct=100*sum(correct)/sum(queries))
            if not hr:
                results[key].update(keys=201900, sample_miou_pct=10.5+j)
            if method.split("_")[0] in sources:
                ref = {"1": "lookwhere", "2": "lookwhere_nms", "3": "lookwhere_d3"}[method[-1]]
                for field, baseline in (("vs_nms_gain_pp", ref), ("vs_grid_gain_pp", "grid")):
                    results[key][field] = results[key]["top1_pct"] - results[f"{baseline}_k{k}"]["top1_pct"]
    return dict(config=cfg, results=results), rows


def _save(path, report, rows):
    path.mkdir()
    raw = (json.dumps(rows, sort_keys=True) + "\n").encode()
    (path/"per_image.json").write_bytes(raw)
    report["per_image_sha256"] = hashlib.sha256(raw).hexdigest()
    (path/"metrics.json").write_text(json.dumps(report))


def test_full_cli_and_whole_image_intervals(tmp_path, monkeypatch, capsys):
    for task in ("hr", "ade"):
        report, rows = _make(task)
        _save(tmp_path/task, report, rows)
    monkeypatch.setattr(sys, "argv", ["stage2_transfer_stats.py", str(tmp_path)])
    rng_state = torch.random.get_rng_state()
    stats.main()
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    out = json.loads(capsys.readouterr().out)
    assert out["seed"] == 42 and out["stage2"]["f43"]["seed"] == 43
    assert out["bootstrap_draws"] == 20_000 and out["family_size"] == 36
    assert out["interval_pct"] == pytest.approx(100 - 5/36)
    assert out["queries"] == {"hr": 5000, "ade": 8000} and out["ade_keys"] == 201900
    assert out["sample_miou_pct"]["ade"]["grid_k16"] == 12.5
    assert out["per_image_sha256"]["ade"] == report["per_image_sha256"]
    assert len(out["contrasts"]) == 72
    for task, scores in out["top1_pct"].items():
        assert len(scores) == 30
        for label in ("f42", "f43"):
            for k in (16, 72, 128):
                for d, control in enumerate(("lookwhere", "lookwhere_nms", "lookwhere_d3"), 1):
                    candidate = f"{label}_d{d}_k{k}"
                    for ref in (f"{control}_k{k}", f"grid_k{k}"):
                        diff = out["contrasts"][f"{task}/{candidate}-{ref}"]
                        assert diff["gain_pp"] == pytest.approx(scores[candidate] - scores[ref])

    # Independently gather whole images from the seed-43 head using sampling
    # seed 42. Retain void rows and re-pool patch counts in every replicate.
    a, b = "f43_d3_k128", "lookwhere_d3_k128"
    n = np.array(rows[a]["queries"])
    delta = np.subtract(rows[a]["correct"], rows[b]["correct"])
    gen = torch.Generator().manual_seed(42)
    draws = []
    for _ in range(200):
        ix = torch.randint(len(n), (100, len(n)), generator=gen).numpy()
        draws.extend(100 * delta[ix].sum(1) / n[ix].sum(1))
    low, high = np.percentile(draws, [2.5/36, 100-2.5/36])
    assert out["contrasts"][f"ade/{a}-{b}"] == pytest.approx(
        dict(gain_pp=100*delta.sum()/n.sum(), low_pp=low, high_pp=high)
    )


def test_single_budget_and_distance_keep_separate_families(tmp_path):
    for task in ("hr", "ade"):
        report, rows = _make(task, full=False)
        if task == "ade":
            cfg = report["config"]
            cfg["stage2"] = dict(sorted(cfg["stage2"].items()))
        _save(tmp_path/task, report, rows)
    out = stats.compare(tmp_path)
    assert out["family_size"] == 4 and out["interval_pct"] == 98.75
    assert set(out["contrasts"]) == {
        f"{task}/{label}_d2_k72-{ref}_k72" for task in ("hr", "ade")
        for label in ("s8", "s2", "w0", "w05") for ref in ("lookwhere_nms", "grid")
    }


@pytest.mark.parametrize("field,value", [
    ("seed", 43), ("limit", 5000), ("distances", [True, 2, 3]), ("budgets", [72]),
    ("selector_dtype", "bfloat16"), ("methods", ["grid"]), ("checkpoint_sha256", "invalid"),
    ("f43.seed", 42), ("f42.arm", "progressive"), ("f42.foveas", 2), ("f43.map_weight", 0.5),
    ("f42.weights_sha256", hashlib.sha256(b"f43").hexdigest()),
])
def test_reject_wrong_full_protocol(field, value):
    cfg = _make("hr")[0]["config"]
    if "." in field:
        label, key = field.split(".")
        cfg["stage2"][label][key] = value
    else:
        cfg[field] = value
    with pytest.raises(ValueError):
        stats._validate_config(cfg, "hr")


@pytest.mark.parametrize("key", ["checkpoint_sha256", "stage2"])
def test_reject_unmatched_provenance(tmp_path, key):
    _save(tmp_path/"hr", *_make("hr", full=False))
    report, rows = _make("ade", full=False)
    if key == "stage2":
        report["config"][key]["s8"]["weights_sha256"] = "c"*64
    else:
        report["config"][key] = "b"*64
    _save(tmp_path/"ade", report, rows)
    with pytest.raises(ValueError, match=key):
        stats.compare(tmp_path)


@pytest.mark.parametrize("problem", [
    "hash", "unpaired", "missing", "void", "oversized", "keys", "correct", "queries", "top1_pct", "sample_miou_pct",
    "vs_nms_gain_pp", "vs_grid_gain_pp",
])
def test_reject_bad_ade_evidence(tmp_path, problem):
    report, rows = _make("ade", full=False)
    key = "s2_d2_k72"
    if problem == "unpaired":
        rows[key]["queries"][1:3] = [2, 9]
    elif problem == "missing":
        del report["results"][key]
    elif problem == "void":
        for r in rows.values():
            r["correct"].pop(0)
            r["queries"].pop(0)
    elif problem == "oversized":
        for r in rows.values():
            r["queries"][2] = 11
    elif problem != "hash":
        report["results"][key][problem] += 101
    path = tmp_path/"ade"
    _save(path, report, rows)
    if problem == "hash":
        with (path/"per_image.json").open("ab") as f:
            f.write(b" ")
    with pytest.raises(ValueError):
        stats._read(path, "ade")
