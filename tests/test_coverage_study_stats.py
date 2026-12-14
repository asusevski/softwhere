"""CPU-only six-role coverage fixtures. No checkpoints or remote datasets required."""

from hashlib import sha256
import json
import sys

import pytest
import torch

import coverage_study_stats as stats
from transfer_stats import paired_gain, paired_miou


def _hash(value):
    return sha256(value.encode()).hexdigest()


def _save(folder, report, rows=None):
    folder.mkdir(exist_ok=True)
    if rows is not None:
        data = json.dumps(rows)
        (folder / "per_image.json").write_text(data)
        report["per_image_sha256"] = _hash(data)
    (folder / "metrics.json").write_text(json.dumps(report))


@pytest.fixture
def group(tmp_path, monkeypatch):
    monkeypatch.setattr(stats.ablation_stats, "BOOTSTRAP_DRAWS", 64)
    totals = [0, 3, 6, 10] * 500
    control = [0, 2, 4, 5] * 500
    sources, runs = {}, {}
    for role in stats._FITS:
        enabled = role.startswith("c")
        seed = int(role[1:])
        extra = dict(coverage_weight=.1, coverage_temperature=.25) if enabled else {}
        cfg = dict(stats._TRAIN, seed=seed, checkpoint_sha256=_hash("base"), head_sha256=_hash("head"),
                   train_sha256=_hash("train"), val_sha256=_hash("val"), **extra)
        sources[role] = dict(seed=seed, weights_sha256=_hash(role), foveas=4, arm="fixed", map_weight=1.,
                             nms_distance=2, transport="fp32", batch_bytes=51518208, **extra)
        val = [1] * (3000 + int(enabled)) + [0] * (925 - int(enabled))
        change = (1 if seed == 42 else -1) if enabled else 0
        hits = [0, 1, 3 + change, 5] * 500
        scores = dict(val_top1_pct=100 * sum(val) / len(val), ade_small_recall_pct=100 * sum(hits) / sum(totals),
                      nms_small_recall_pct=100 * sum(control) / sum(totals))
        history = []
        for epoch, duration in enumerate((12, 16, 20) if enabled else (10, 12, 14), 1):
            history.append(dict(epoch=epoch, resolution=37, train_seconds=duration, draws_per_second=9472 / duration,
                                first_batch_seconds=2, warm_seconds=duration-3, warm_draws_per_second=9280/(duration-3),
                                eval_seconds=4, grad_norm=2., kl=.1, ce=.3, **scores))
            if enabled:
                history[-1]["coverage_kl"] = .2
        seconds = sum(row["train_seconds"] for row in history)
        final = dict(scores, train_seconds=seconds, draws_per_second=28416/seconds)
        pairing = dict(initial_trainable_sha256=_hash(str(seed)),
                       epoch_order_sha256=[_hash(str(seed + i)) for i in range(3)])
        runs[role] = dict(config=cfg, history=history, val_hits=val, first_epoch=0, profile_after_training=True,
                          ade=dict(sha256=_hash("ade"), hits=hits, totals=totals, nms_hits=control),
                          checkpoint_sha256=_hash(role), pairing=pairing,
                          final={"final/" + k: v for k, v in final.items()})
        _save(tmp_path / role, runs[role])

    for task in ("hr", "ade"):
        cfg = dict(stats._COMMON, **stats._TASKS[task], task=task, budgets=[72], distances=[2],
                   methods=list(stats._METHODS), stage2=sources, native_nms=True, compile=True,
                   deterministic_knn=True, native_knn=True, neighbor_ties="lowest global bank ID",
                   query_chunk_size=1024, bank_chunk_size=8192, device="tpu", workers=4, score_threads=8,
                   coverage_study=True, sparsity_study=True, profile_after_scoring=True,
                   bootstrap_analysis="offline", selector_dtype="float32", extractor="shared frozen LookWhere",
                   checkpoint_sha256=_hash("base"), bootstrap_draws=20000)
        rows, results = {}, {}
        for name in stats._METHODS:
            key = name + "_k72"
            changed = name == "c42_d2"
            q = [1] * 5000 if task == "hr" else [0, 2] * 1000
            correct = [int(changed)] * 5000 if task == "hr" else [0, 2 if changed else 1] * 1000
            row = rows[key] = dict(correct=correct, queries=q, labels_sha256=_hash(task), bank_sha256=_hash(key))
            result = results[key] = dict(correct=sum(correct), queries=sum(q), top1_pct=100*sum(correct)/sum(q))
            if task == "hr":
                row["labels"] = [int(changed)] * 5000
                continue
            hits = runs[name[:3]]["ade"]["hits"] if name in stats._HEADS else control
            teacher = 72 if name == "lookwhere_nms" else 12
            grid = 72 if name == "grid" else 12
            row.update(labels=([0, 1] if changed else [0, 0])*1000, targets=[[-1]*10, [0, 1]+[-1]*8]*1000,
                       spatial_totals=totals, spatial_hits=hits, spatial_teacher_overlap=[teacher]*2000,
                       spatial_grid_overlap=[grid]*2000, spatial_spacing_violations=[0]*2000)
            dense = sum(v for t, v in zip(totals, hits) if t >= 6)
            result.update(sample_miou_pct=100. if changed else 25., keys=200000, spatial_images=2000,
                          spatial_hits=sum(hits), spatial_components=sum(totals), spatial_crowded_images=1000,
                          spatial_crowded_hits=dense, spatial_crowded_components=8000,
                          spatial_recall_pct=100*sum(hits)/sum(totals), spatial_crowded_recall_pct=100*dense/8000,
                          spatial_teacher_overlap_pct=100*teacher/72, spatial_grid_overlap_pct=100*grid/72,
                          spatial_spacing_violation_pct=0.)
        _save(tmp_path / (task+"72"), dict(config=cfg, results=results), rows)
    return tmp_path


def test_cli_pairing_and_primary_endpoint(group, monkeypatch, capsys):
    args = ["coverage_study_stats", str(group), "--pr24", str(group), "--pr25", str(group)]
    monkeypatch.setattr(sys, "argv", [*args, "--stdout"])
    before = torch.random.get_rng_state()
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert torch.equal(before, torch.random.get_rng_state())
    path = group / "comparison.json"
    assert not path.exists()
    monkeypatch.setattr(sys, "argv", args)
    stats.main()
    assert json.loads(path.read_text()) == report
    pairs = report["training"]["comparisons"]
    assert pairs["42"]["speedup_pct"] == pytest.approx(-25)
    assert pairs["42"]["warm_speedup_pct"] == pytest.approx(100*(27/39-1))
    assert pairs["42"]["top1"]["gain_pp"] == pytest.approx(100/3925)
    assert pairs["42"]["crowded"]["gain_pp"] == pytest.approx(6.25)
    assert pairs["43"]["crowded"]["gain_pp"] == pytest.approx(-6.25)
    assert pairs["42"]["recall"]["gain_pp"] == pytest.approx(100/19)
    frozen = report["transfer"]["comparisons"]
    assert len(frozen) == 14
    assert frozen["c42_d2-vs-f42_d2"]["ade_miou"]["gain_pp"] == pytest.approx(75)
    assert frozen["c42_d2-vs-f42_d2"]["hr_top1"]["gain_pp"] == 100
    assert frozen["c42_d2-vs-lookwhere_nms"]["teacher_overlap"]["gain_pp"] == pytest.approx(-100*60/72)
    assert frozen["c42_d2-vs-grid"]["ade_top1"]["gain_pp"] == 50
    expected = paired_gain(dict(correct=torch.tensor([3,5]*500), queries=torch.tensor([6,10]*500)),
                           dict(correct=torch.tensor([4,5]*500), queries=torch.tensor([6,10]*500)), draws=64)
    assert pairs["42"]["crowded"]["low_pp"] == pytest.approx(expected["ci_low_pp"])


@pytest.mark.parametrize("role,field,value", [
    ("c42", "coverage_temperature", .5), ("f43", "coverage_weight", 0.0),
    ("c43", "transport", "bf16"), ("f42", "val_sha256", _hash("wrong")),
    ("hr72", "coverage_study", False), ("ade72", "query_chunk_size", 512),
])
def test_reject_protocol_changes(group, role, field, value):
    path = group / role
    report = json.loads((path / "metrics.json").read_bytes())
    report["config"][field] = value
    _save(path, report)
    with pytest.raises(ValueError, match="mismatch|baseline|differ"):
        stats.compare(group)


def test_reject_missing_rank_or_failed_job(group):
    (group / "hr72.log").write_text("Completed coverage cleanup rank=0")
    with pytest.raises(ValueError, match="cleanup"):
        stats.compare(group)
    (group / "ade72.status").write_text("1")
    with pytest.raises(ValueError, match="failed"):
        stats.compare(group)


@pytest.mark.parametrize("filename", ["inputs.sha256", "outputs.sha256"])
def test_reject_stale_manifest(group, filename):
    (group / filename).write_text(_hash("wrong") + "  f42/weights.pt\n")
    with pytest.raises(ValueError, match="manifest"):
        stats.compare(group)


def test_reject_mismatched_raw_evidence(group):
    folder = group / "ade72"
    path = folder / "per_image.json"
    rows = json.loads(path.read_bytes())
    rows["c42_d2_k72"]["targets"][1][0] = 17
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="SHA-256"):
        stats.compare(group)
    _save(folder, json.loads((folder / "metrics.json").read_bytes()), rows)
    with pytest.raises(ValueError, match="targets"):
        stats.compare(group)


@pytest.mark.parametrize("error", ["initial", "order", "kl", "warm", "weights", "replay"])
def test_reject_mismatched_pairing_or_replay(group, error):
    folder = group / ("ade72" if error == "weights" else "c42")
    run = json.loads((folder / "metrics.json").read_bytes())
    if error == "initial":
        run["pairing"]["initial_trainable_sha256"] = _hash("wrong")
    elif error == "order":
        run["pairing"]["epoch_order_sha256"].reverse()
    elif error == "kl":
        run["history"][1].pop("coverage_kl")
    elif error == "warm":
        run["history"][0]["warm_draws_per_second"] += 1
    elif error == "weights":
        run["config"]["stage2"]["c42"]["weights_sha256"] = _hash("stale")
    else:
        run["ade"]["hits"][2:4] = [5, 4]  # Equal pooled hits but different paired images.
    _save(folder, run)
    with pytest.raises(ValueError, match="pairing|coverage_kl|warm rate|weights_sha256|replay"):
        stats.compare(group)


def test_sampled_iou_resamples_rare_and_prediction_only_classes(group):
    folder = group / "ade72"
    rows = json.loads((folder / "per_image.json").read_bytes())
    rows = {k.removesuffix("_k72"): v for k, v in rows.items()}
    results = json.loads((folder / "metrics.json").read_bytes())["results"]
    # One image contributes a prediction-only class and occasionally disappears.
    rows["c42_d2"]["labels"][1] = 149
    rows["c42_d2"]["correct"][1] = 1
    results["c42_d2_k72"]["sample_miou_pct"] = 100 * (1 + .999) / 3
    scores = stats._miou(rows, results)
    result = stats._contrast(scores, "c42_d2", "f42_d2")
    ref, cand = rows["f42_d2"], rows["c42_d2"]
    expected = paired_miou(torch.tensor(ref["labels"]), torch.tensor(cand["labels"]),
                           torch.tensor(ref["targets"]), seed=42, draws=64)
    assert result["gain_pp"] == pytest.approx(expected["gain_pp"])
    assert result["low_pp"] == pytest.approx(expected["ci_low_pp"])
    assert result["high_pp"] == pytest.approx(expected["ci_high_pp"])
