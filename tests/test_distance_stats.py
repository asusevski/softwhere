"""PR32 offline replay with nonidentical diagonal, crossed and fixed-inference results."""

import json
import sys

import pytest
import torch

import distance_stats as stats
from test_coverage_study_stats import _hash, _save, group  # noqa: F401
from test_distillation_stats import _policy, study  # noqa: F401
from test_task_gradient_stats import _read


_DRAWS = stats.ablation_stats.BOOTSTRAP_DRAWS
_TRAIN = ("t142", "t242", "t342", "t343", "t243", "t143")
_TRANSFER = ("hr42", "ade42", "hr43", "ade43")
_PRIMARY = {f"t{t}{s}_d{d}" for s in (42, 43) for t, d in ((1, 2), (3, 2), (1, 1), (3, 3))}
_NINE = [44, 47, 48, 158, 161, 1163, 1165, 1277, 1558]


@pytest.fixture
def crossed(study):
    """Reuse PR31's synthetic baselines, including an independent prior for --pr31."""
    root = study / "distance"
    root.mkdir()
    sources, outputs, fits = {}, [], {}
    for role in _TRAIN:
        seed, d = role[-2:], int(role[1])
        run = fits[role] = _read(study / ("f" + seed))
        run["config"]["nms_distance"] = d
        if d != 2:
            run["checkpoint_sha256"] = _hash(role)
            ade = run["ade"]
            ade["hits"] = [h + int(n == (10 if d == 1 else 11))
                           for h, n in zip(ade["nms_hits"], ade["totals"], strict=True)]
            pct = 100 * sum(ade["hits"]) / sum(ade["totals"])
            run["history"][-1]["ade_small_recall_pct"] = run["final"]["final/ade_small_recall_pct"] = pct
        _save(root / role, run)
        output = run["checkpoint_sha256"]
        outputs.extend([f"{output}  {role}/weights.pt",
                        f"{_hash((root / role / 'metrics.json').read_text())}  {role}/metrics.json"])
        sources[role] = dict(seed=int(seed), arm="fixed", foveas=4, nms_distance=d, map_weight=1.,
                             transport="fp32", batch_bytes=51518208, weights_sha256=output)
    (root / "inputs.sha256").write_bytes((study / "inputs.sha256").read_bytes())
    (root / "outputs.sha256").write_text("\n".join(outputs) + "\n")
    for role in (*_TRAIN, *_TRANSFER):
        (root / (role + ".status")).write_text("0\n")

    teacher, totals = fits["t242"]["ade"]["nms_hits"], fits["t242"]["ade"]["totals"]
    for job in _TRANSFER:
        task, seed = job[:-2], job[-2:]
        report = _read(study / job)
        cfg = report["config"]
        del cfg["distillation_study"]
        names = [f"t{t}{seed}" for t in (1, 2, 3)]
        methods = ["lookwhere", "lookwhere_nms", "grid", "lookwhere_d3",
                   *(f"{role}_d{d}" for role in names for d in (1, 2, 3))]
        cfg.update(distance_study=True, distances=[1, 2, 3], methods=methods,
                   stage2={r: sources[r] for r in names})
        rows, results = {}, {}
        for name in methods:
            if name in methods[:4]:
                row, result = _policy(task, name, {}, teacher, totals)
            else:
                role, d = name.split("_d")
                t = role[1]
                # The synthetic PR31 helper predicts both classes correctly in
                # 0, 500 or 1,000 masks for f, r and other fits respectively.
                alias = ("f" if t == d == "2" else "r" if d == "2" else "x") + seed
                hits = (fits[role]["ade"]["hits"] if d == t else
                        [h + int(n >= 6 and i % 3 == 0) for i, (h, n) in enumerate(zip(teacher, totals))])
                row, result = _policy(task, alias + "_d2", {alias: hits}, teacher, totals)
                if t != "2" or d != "2":
                    row["bank_sha256"] = _hash(task + name)
            if task == "ade" and name.endswith("_d3"):
                row["spatial_spacing_violations"][47] = 1
                result["spatial_spacing_violation_pct"] = 100 / (72 * 2000)
            rows[name + "_k72"], results[name + "_k72"] = row, result
        calls = 90 if task == "hr" else 391
        signals = [dict(num_maps=w, min_dist=d, calls=calls * k, batch=16, grid=37, k=72, dtype="torch.float32")
                   for w, k in ((1, 1), (4, 3)) for d in (1, 2, 3)]
        report.update(results=results, nms_counters=dict(signatures=signals, specializations=6,
                                                        calls=12 * calls, cache_hits=12 * calls - 6))
        _save(root / job, report, rows)
    return root


def _check_draws(root, section, exclude):
    rows = _read(root / "ade42", "per_image.json")
    masks = torch.tensor([i for i in range(2000) if i not in exclude])
    indices = torch.randint(len(masks), (64, len(masks)), generator=torch.Generator().manual_seed(42))
    selected = masks[indices]
    n = torch.tensor(rows["grid_k72"]["spatial_totals"])[selected]
    dense = n >= 6

    def recall(method):
        hits = torch.tensor(rows[method + "_k72"]["spatial_hits"])[selected]
        return 100 * (dense * hits).double().sum(1) / (dense * n).sum(1)

    # Two-class masks, equal prevalence. Predict class 1 correctly in the first 500 masks only.
    share = (selected < 500).double().mean(1)
    for metric, gain in (("crowded", recall("t142_d2") - recall("t242_d2")),
                         ("ade_miou", 50 * (1 / (2 - share) + share) - 25)):
        pair = section["comparisons"]["t142_d2"][metric]
        for field, q in (("low_pp", .025), ("high_pp", .975)):
            assert pair[field] == pytest.approx(torch.quantile(gain, q).item())
        if exclude:
            assert "adjusted_low_pp" not in pair
        else:
            for field, q in (("adjusted_low_pp", .025 / 32), ("adjusted_high_pp", 1 - .025 / 32)):
                assert pair[field] == pytest.approx(torch.quantile(gain, q).item())
    delta = recall("t142_d1") - recall("t142_d2")
    diagnostic = section["vs_inference_d2"]["t142_d1"]["crowded"]
    assert diagnostic["low_pp"] == pytest.approx(torch.quantile(delta, .025).item())
    assert "adjusted_low_pp" not in diagnostic


def test_replay_cli_and_registered_family(crossed, monkeypatch, capsys):
    args = ["distance_stats", str(crossed), "--pr31", str(crossed.parent)]
    monkeypatch.setattr(sys, "argv", [*args, "--stdout"])
    before = torch.random.get_rng_state()
    stats.main()
    assert torch.equal(before, torch.random.get_rng_state())
    assert not (crossed / "comparison.json").exists()
    report = json.loads(capsys.readouterr().out)
    assert report["order"] == [*_TRAIN, *_TRANSFER]
    assert len(report["prior_metrics_sha256"]) == 6
    assert _DRAWS == 20_000 and report["bootstrap"]["family_size"] == 32
    assert report["bootstrap"]["adjusted_interval_pct"] == 99.84375
    assert report["training"]["jobs"]["t143"]["nms_distance"] == 1
    assert report["training"]["comparisons"]["t343"]["speedup_pct"] == 0
    full, subset = report["transfer"], report["leave_nine_out"]
    assert len(full["scores"]) == 22 and len(full["comparisons"]) == 16 and len(full["vs_inference_d2"]) == 12
    assert set(report["decision"]["by_role"]) == _PRIMARY
    assert report["decision"]["passing_variants"] == ["t1_d2", "t3_d2", "t1_d1", "t3_d3"]
    for method, pair in full["comparisons"].items():
        for metric, interval in pair.items():
            adjusted = method in _PRIMARY and metric in ("crowded", "hr_top1", "ade_top1", "ade_miou")
            assert ("adjusted_low_pp" in interval) == adjusted
            assert interval["reference_pct"] == full["scores"][f"t2{method[2:4]}_d2"][metric + "_pct"]
    assert full["comparisons"]["t143_d2"]["hr_top1"]["gain_pp"] == pytest.approx(10)
    assert full["scores"]["lookwhere_d3"]["spacing_violation_pct"] == pytest.approx(100 / 144000)
    assert full["scores"]["t343_d3"]["spacing_violation_pct"] > 0
    assert subset["scores"]["t343_d3"]["spacing_violation_pct"] == 0
    assert (subset["images"], subset["crowded_images"], subset["crowded_components"]) == (1991, 848, 9153)
    assert subset["excluded_indices"] == _NINE and "hr_top1" not in subset["comparisons"]["t143_d3"]
    _check_draws(crossed, full, [])
    _check_draws(crossed, subset, _NINE)
    monkeypatch.setattr(sys, "argv", args)
    stats.main()
    assert _read(crossed, "comparison.json") == report


def test_paired_provenance_and_control_guards(crossed):
    runs, _, evidence = stats._load(crossed)
    _, sources = stats._training(runs)
    runs["t143"]["pairing"]["epoch_order_sha256"].reverse()
    with pytest.raises(ValueError, match="pairing"):
        stats._training(runs)
    runs["t143"] = _read(crossed / "t143")
    runs["t142"]["config"]["nms_distance"] = 2
    with pytest.raises(ValueError, match="unmatched training"):
        stats._training(runs)
    for key, value in (("nms_distance", 2), ("weights_sha256", _hash("other"))):
        job = _read(crossed / "ade43")
        job["config"]["stage2"]["t343"][key] = value
        with pytest.raises(ValueError, match="stage2"):
            stats._transfer_job("ade43", job, sources, evidence["checkpoint_sha256"])
    for key, value in (("seed", 43), ("sparsity_study", False), ("distance_study", False)):
        job = _read(crossed / "hr43")
        job["config"][key] = value
        with pytest.raises(ValueError, match=key):
            stats._transfer_job("hr43", job, sources, evidence["checkpoint_sha256"])
    job = _read(crossed / "hr43")
    job["nms_counters"]["signatures"].pop()
    with pytest.raises(ValueError, match="NMS"):
        stats._transfer_job("hr43", job, sources, evidence["checkpoint_sha256"])
    receipt = crossed / "hr43.sha256"
    metrics_hash = _hash((crossed / "hr43/metrics.json").read_text())
    image_hash = runs["hr43"]["per_image_sha256"]
    status_hash = _hash((crossed / "hr43.status").read_text())
    receipt.write_text(f"{status_hash}  hr43.status\n{metrics_hash}  hr43/metrics.json\n"
                       f"{image_hash}  hr43/per_image.json\n")
    stats._load(crossed)
    receipt.write_text(receipt.read_text().replace(image_hash, _hash("stale")))
    with pytest.raises(ValueError, match="wrong receipt"):
        stats._load(crossed)
    receipt.unlink()
    path = crossed / "hr43"
    rows = _read(path, "per_image.json")
    rows["lookwhere_d3_k72"]["bank_sha256"] = _hash("other")
    _save(path, _read(path), rows)
    with pytest.raises(ValueError, match="replay differs"):
        stats.compare(crossed)
    (path / "per_image.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stats.compare(crossed)
    (crossed / "ade43.status").write_text("1\n")
    with pytest.raises(ValueError, match="failed trial"):
        stats.compare(crossed)


def test_only_matching_distance_replays_and_maps_are_shared(crossed):
    runs, _, evidence = stats._load(crossed)
    _, sources = stats._training(runs)
    rows, results, *_ = stats._transfer(crossed, runs, sources, evidence)
    ade = rows["ade"]
    assert ade["t142_d1"]["spatial_hits"] != ade["t142_d2"]["spatial_hits"]
    assert ade["t342_d3"]["spatial_hits"] != ade["t342_d2"]["spatial_hits"]

    def swapped(method):
        # Both are crowded images. Totals, percentages and eligibility stay unchanged.
        values = ade[method]["spatial_hits"].copy()
        assert values[1200] != values[1500]
        values[1200], values[1500] = values[1500], values[1200]
        return values

    for method, field, value, message in (
        ("t142_d1", "spatial_hits", swapped("t142_d1"), "training replay"),
        ("t342_d3", "spatial_hits", swapped("t342_d3"), "training replay"),
        ("t142_d3", "spatial_peak_collision", [1, 0] * 1000, "pre-NMS"),
        ("lookwhere_nms", "spatial_hits", ade["t142_d1"]["spatial_hits"], "D2 teacher replay"),
    ):
        original = ade[method][field]
        ade[method][field] = value
        with pytest.raises(ValueError, match=message):
            stats._spatial(ade, results, runs)
        ade[method][field] = original
    for name, count in (("t142_d1", 1), ("t342_d2", 1), ("t243_d3", 9)):
        ade[name]["spatial_spacing_violations"][47] = count
        results[name]["spatial_spacing_violation_pct"] = 100 * count / 144000
        with pytest.raises(ValueError, match="fallback"):
            stats._spatial(ade, results, runs)
        ade[name]["spatial_spacing_violations"][47] = 0
        results[name]["spatial_spacing_violation_pct"] = 0
    ade["t242_d2"]["bank_sha256"] = _hash("changed")
    with pytest.raises(ValueError, match="PR31"):
        stats._prior(crossed.parent, runs, rows)


def test_thresholds_require_both_seeds_and_all_endpoints():
    pairs = {m: {k: dict(adjusted_low_pp=.01 if k == "crowded" else -.5) for k in stats._ENDPOINTS}
             for m in _PRIMARY}
    pairs["t143_d2"]["crowded"]["adjusted_low_pp"] = 0.
    pairs["t342_d2"]["hr_top1"]["adjusted_low_pp"] = -.50001
    pairs["t143_d1"]["ade_top1"]["adjusted_low_pp"] = -.501
    pairs["t342_d3"]["ade_miou"]["adjusted_low_pp"] = -.5000000000000004
    decision = stats._decision(pairs)
    assert decision["passing_variants"] == ["t3_d3"]
    assert decision["by_role"]["t142_d2"]["pass"]
    assert not decision["by_variant"]["t1_d2"]["primary_pass"]
    pairs["t343_d3"]["ade_miou"]["adjusted_low_pp"] = -.51
    assert not stats._decision(pairs)["passing_variants"]
