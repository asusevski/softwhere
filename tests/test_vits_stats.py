"""Synthetic PR34 receipts and independent whole-image checks. No weights or image data."""

from hashlib import sha256
import json
import sys

import pytest
import torch

import vits_stats as stats


_DRAWS = stats.ablation_stats.BOOTSTRAP_DRAWS
_SKIP = [44, 47, 48, 158, 161, 1163, 1165, 1277, 1558]


def _save(path, obj):
    data = json.dumps(obj).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def _load(path):
    return json.loads(path.read_bytes())


def _policy(task, name, targets):
    # The first m images have perfect predictions. Other ADE images predict only class 0.
    m = 500 if name.startswith("random") else 1000
    if task == "hr":
        q = [1] * 5000
        labels = hits = [1] * m + [0] * (5000 - m)
    else:
        q = [10] * 2000
        labels = [0, 1] * (5 * m) + [0] * (10 * (2000 - m))
        hits = [10] * m + [5] * (2000 - m)
    row = dict(labels=labels, correct=hits, cpu_labels=labels.copy(), cpu_correct=hits.copy(), queries=q,
               labels_sha256=stats.prior._LABELS[task], bank_sha256=stats._hash(task + name))
    pct = 100 * sum(hits) / sum(q)
    result = dict(queries=sum(q), correct=sum(hits), top1_pct=pct, knn_seconds=.2,
                  cpu_top1_pct=pct, cpu_correct=sum(hits), cpu_changed=0)
    if task == "ade":
        row["targets"] = targets
        miou = 50 * (1 / (2 - m / 2000) + m / 2000)
        result.update(keys=201930, sample_miou_pct=miou, cpu_sample_miou_pct=miou)
    elif name == "grid_k16":
        row["cpu_labels"][0] = row["cpu_correct"][0] = 0
        result.update(cpu_correct=m-1, cpu_changed=1, cpu_top1_pct=(m-1)/50)
    return row, result


@pytest.fixture
def root(tmp_path, monkeypatch, request):
    mode = getattr(request, "param", "controls")
    manifest = dict(ade_seed=42, labels_sha256=stats.prior._LABELS,
                    hr_revision="43eb61e9e5a0433c3d0661171ebe95adccbf0dc5")
    targets = [[0, 1] * 5] * 2000
    monkeypatch.setattr(stats, "_MANIFEST", stats._hash(manifest))
    monkeypatch.setattr(stats, "_TARGETS", stats._hash(targets))
    monkeypatch.setattr(stats.ablation_stats, "BOOTSTRAP_DRAWS", 64)
    errors = dict(ade_overlap="review shared JPEGs between the key and query splits")
    audit = dict(manifest=manifest, manifest_sha256=stats._MANIFEST, input_errors=errors,
                 verified_data_pins=["hr_labels", "ade_labels", "manifest"], inputs_ready=False,
                 ade_cross_split_duplicates=9, evaluator="ViT-S/14", benchmark_ready=False)
    if mode == "controls":
        errors["checkpoint"] = "supply a local joint ViT-S checkpoint"
        identity = dict(origin="timm", checkpoint_sha256=stats._CONTROL)
    else:
        identity = dict(origin="author", checkpoint_sha256="a"*64, provenance_sha256="b"*64, parity_sha256="c"*64)
        audit["checkpoint"] = dict(sha256="a"*64, declared_origin="author", provenance_sha256="b"*64)
    digest = _save(tmp_path / "audit.json", dict(audit, mode=mode, **identity))
    (tmp_path / "inputs.sha256").write_text(identity["checkpoint_sha256"] + "  model.safetensors\n")
    for task in ("hr", "ade"):
        folder = tmp_path / task
        folder.mkdir()
        (tmp_path / (task + ".status")).write_text("0\n")
        images, train, neighbors = (5000, 0, 3) if task == "hr" else (22210, 20210, 20)
        cfg = dict(task=task, mode=mode, device="tpu", vits_study=True, architecture="DINOv2 ViT-S/14 reg4",
                   width=384, grid=37, resolution=518, seed=42, world_size=4, batch_size=16, batch_per_chip=16,
                   workers=4, score_threads=8, native_knn=True, deterministic_knn=True, query_chunk_size=1024,
                   bank_chunk_size=8192, profile_after_scoring=True, budgets=[16, 72, 128],
                   methods=list(stats._METHODS[mode]), labels_sha256=stats.prior._LABELS[task],
                   manifest_sha256=stats._MANIFEST, audit_sha256=digest, **identity,
                   bootstrap_unit="image", bootstrap_draws=20000, neighbor_ties="lowest global bank ID",
                   vote="uniform cosine, lowest class on ties", images=images, train_count=train, neighbors=neighbors,
                   dataset_revision=manifest["hr_revision"] if task == "hr" else "ADEChallengeData2016")
        rows, results = {}, {}
        for k in cfg["budgets"]:
            for method in cfg["methods"]:
                key = f"{method}_k{k}"
                rows[key], results[key] = _policy(task, key, targets)
        data = _save(folder / "per_image.json", rows)
        _save(folder / "metrics.json", dict(config=cfg, results=results, per_image_sha256=data, first_batch_seconds=1,
                                           extraction_seconds=10, images_per_second=images/10, scoring_seconds=3,
                                           warmup_seconds=2))
    return tmp_path


def _check_intervals(section, exclude):
    masks = torch.tensor([i for i in range(2000) if i not in exclude])
    sampled = masks[torch.randint(len(masks), (64, len(masks)), generator=torch.Generator().manual_seed(42))]
    # Direct image gathers and two-class analytic IoUs exercise the nonempty union rule.
    def values(m):
        p = (sampled < m).double().mean(1)
        return 50 * (1 + p), 50 * (1 / (2 - p) + p)

    for key, grid, random in zip(("ade_top1", "ade_miou"), values(1000), values(500), strict=True):
        pair = section["comparisons"]["grid_k16"][key]
        gain = grid - random
        assert pair["low_pp"] == pytest.approx(float(gain.quantile(.025)))
        assert pair["high_pp"] == pytest.approx(float(gain.quantile(.975)))
        if not exclude and key == "ade_top1":
            assert pair["adjusted_low_pp"] == pytest.approx(float(gain.quantile(.025 / 6)))
            assert pair["adjusted_high_pp"] == pytest.approx(float(gain.quantile(1 - .025 / 6)))
        else:
            assert "adjusted_low_pp" not in pair


def test_controls_cli_and_family(root, monkeypatch, capsys):
    args = ["vits_stats", str(root)]
    monkeypatch.setattr(sys, "argv", [*args, "--stdout"])
    before = torch.random.get_rng_state()
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert torch.equal(before, torch.random.get_rng_state()) and not (root / "comparison.json").exists()
    assert _DRAWS == 20000 and report["bootstrap"]["family_size"] == 6
    assert report["bootstrap"]["adjusted_interval_pct"] == pytest.approx(100 - 5/6)
    full, reduced = report["transfer"], report["leave_nine_out"]
    assert full["cpu_sensitivity"]["grid_k16"]["hr"]["cpu_changed"] == 1
    assert set(full["comparisons"]) == {"grid_k16", "grid_k72", "grid_k128"}
    for pair in full["comparisons"].values():
        assert pair["hr_top1"]["gain_pp"] == pytest.approx(10)
        assert pair["ade_top1"]["gain_pp"] == pytest.approx(12.5)
        assert "adjusted_low_pp" in pair["hr_top1"]
    assert reduced["excluded_indices"] == _SKIP
    assert (reduced["images"], reduced["ade_queries"], reduced["ade_keys"]) == (1991, 19910, 201930)
    _check_intervals(full, [])
    _check_intervals(reduced, _SKIP)
    monkeypatch.setattr(sys, "argv", args)
    stats.main()
    assert report == _load(root / "comparison.json")


@pytest.mark.parametrize("root", ["matched"], indirect=True)
def test_matched_standalone_and_parity(root):
    report = stats.compare(root)
    assert "conditional" in report["scope"] and "family_size" not in report["bootstrap"]
    for name in ("transfer", "leave_nine_out"):
        assert not report[name]["comparisons"]
        assert set(report[name]["scores"]) == {f"lookwhere_k{k}" for k in (16, 72, 128)}
        assert report[name]["intervals"]["lookwhere_k72"]["ade_top1"]["low_pct"] > 0
    metrics = root / "ade/metrics.json"
    data = _load(metrics)
    data["config"]["parity_sha256"] = "d"*64
    _save(metrics, data)
    with pytest.raises(ValueError, match="parity_sha256"):
        stats.compare(root)


def test_data_and_source_guards(root):
    path = root / "hr/metrics.json"
    original = path.read_bytes()
    for key, bad in (("mode", "matched"), ("checkpoint_sha256", "c"*64), ("audit_sha256", "e"*64),
                     ("deterministic_knn", False), ("neighbors", 20), ("width", 768), ("seed", 43)):
        metrics = json.loads(original)
        metrics["config"][key] = bad
        _save(path, metrics)
        with pytest.raises(ValueError, match=key):
            stats.compare(root)
    path.write_bytes(original)
    (root / "hr/per_image.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        stats.compare(root)
    audit = _load(root / "audit.json")
    audit["manifest"]["ade_seed"] = 43
    _save(root / "audit.json", audit)
    with pytest.raises(ValueError, match="manifest"):
        stats.compare(root)


def test_predictions_and_pooled_counts(root):
    metrics = _load(root / "ade/metrics.json")
    rows = _load(root / "ade/per_image.json")
    first = rows["grid_k16"]
    for field, index, bad, message in (("targets", 0, [1, 0] * 5, "targets"), ("queries", 0, 11, "queries"),
                                       ("labels", 1, 0, "ADE labels"), ("cpu_labels", 1, 0, "cpu_changed")):
        old = first[field][index]
        first[field][index] = bad
        with pytest.raises(ValueError, match=message):
            stats._validate("ade", rows, metrics["results"], tuple(rows))
        first[field][index] = old
    first["bank_sha256"] = rows["grid_k72"]["bank_sha256"]
    with pytest.raises(ValueError, match="duplicate feature"):
        stats._validate("ade", rows, metrics["results"], tuple(rows))
    rows = _load(root / "hr/per_image.json")
    rows["random_k16"]["labels"][600] = 1
    with pytest.raises(ValueError, match="across predictions"):
        stats._hr_consistency(rows)
