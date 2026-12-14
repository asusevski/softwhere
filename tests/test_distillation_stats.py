"""CPU-only PR31 checks with two different controls and a closed-form sampled mIoU."""

import json
import sys

import pytest
import torch

import distillation_stats as stats
from test_coverage_study_stats import _hash, _save, group  # noqa: F401
from test_task_gradient_stats import _read


_DRAWS = stats.ablation_stats.BOOTSTRAP_DRAWS
_NINE = [44, 47, 48, 158, 161, 1163, 1165, 1277, 1558]


def _fits(group, root):
    totals = [0] * 624 + [3] * 57 + [4] * 467 + [10] * 184 + [11] * 668
    totals[44], totals[48], totals[700:703] = 5, 4, [0, 0, 3]
    totals[1163], totals[1165], totals[1277], totals[1558] = 7, 8, 8, 12
    totals[1199] += 6
    teacher = [n // 2 for n in totals]
    manifest, sources, hits = [], {}, {}
    for role in stats.protocol.TRAIN_ROLES:
        fresh = "f" + role[-2:]
        run = _read(group / fresh)
        cls, pat = stats.protocol.weights(role)
        extra = dict(lambda_cls=cls, lambda_pat=pat) if cls or pat else {}
        run["config"].update(extra)
        run["checkpoint_sha256"] = _hash(role)
        run["ade"].update(sha256="84f597dd7a395059428dc65fe0a5f89cef1858b26f7d71118aa8ba9743a1630b",
                          totals=totals, nms_hits=teacher)
        change = [n >= 6 and i % 5 != 0 if extra else role.startswith("r") and n == 11
                  for i, n in enumerate(totals)]
        hits[role] = run["ade"]["hits"] = [a + b for a, b in zip(teacher, change, strict=True)]
        run["val_hits"][3000] = int(bool(extra))
        final = dict(ade_small_recall_pct=100 * sum(hits[role]) / sum(totals),
                     nms_small_recall_pct=100 * sum(teacher) / sum(totals),
                     val_top1_pct=100 * sum(run["val_hits"]) / 3925)
        for row in run["history"]:
            row.update(final, head_grad_norm=.1)
            if extra:
                row.update(cls_loss=.4 if cls else 0., weighted_cls_loss=cls * .4,
                           pat_loss=.2 if pat else 0., weighted_pat_loss=pat * .2)
        run["final"].update({"final/" + k: v for k, v in final.items()})
        _save(root / role, run)
        manifest.extend([f"{_hash(role)}  {role}/weights.pt",
                         f"{_hash((root / role / 'metrics.json').read_text())}  {role}/metrics.json"])
        sources[role] = dict(seed=int(role[-2:]), arm="fixed", foveas=4, nms_distance=2, map_weight=1.,
                             transport="fp32", batch_bytes=51518208, weights_sha256=_hash(role), **extra)
    (root / "inputs.sha256").write_text(
        f"{_hash('base')}  lookwhere/lookwhere_dinov2.pt\n"
        f"{_hash('head')}  lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt\n")
    (root / "outputs.sha256").write_text("\n".join(manifest) + "\n")
    return sources, hits, teacher, totals


def _policy(task, method, hits, teacher, totals):
    fit = method.removesuffix("_d2")
    m = (500 if fit.startswith("r") else 1000) if fit in hits and not fit.startswith("f") else 0
    if task == "hr":
        q = [1] * 5000
        correct = labels = [1] * m + [0] * (5000 - m)
    else:
        q = [10] * 2000
        correct = [10] * m + [5] * (2000 - m)
        labels = [0, 1] * (5 * m) + [0] * (10 * (2000 - m))
    row = dict(correct=correct, queries=q, labels=labels, cpu_labels=labels, cpu_correct=correct,
               bank_sha256=_hash(task + method), labels_sha256=stats._LABELS[task])
    pct = 100 * sum(correct) / sum(q)
    result = dict(queries=sum(q), correct=sum(correct), top1_pct=pct, knn_seconds=.5,
                  cpu_changed=0, cpu_correct=sum(correct), cpu_top1_pct=pct)
    if task == "ade":
        values = hits.get(fit, teacher)
        dense = sum(v for v, n in zip(values, totals, strict=True) if n >= 6)
        overlap = 72 if method == "lookwhere_nms" else 12
        grid = 72 if method == "grid" else 12
        row.update(targets=[[0, 1] * 5] * 2000, spatial_totals=totals, spatial_hits=values,
                   spatial_teacher_overlap=[overlap] * 2000, spatial_grid_overlap=[grid] * 2000,
                   spatial_spacing_violations=[0] * 2000)
        miou = 50 * (1 / (2 - m / 2000) + m / 2000)
        result.update(keys=201930, sample_miou_pct=miou, cpu_sample_miou_pct=miou,
                      spatial_images=2000, spatial_components=11227, spatial_eligible_images=1376,
                      spatial_hits=sum(values), spatial_recall_pct=100 * sum(values) / 11227,
                      spatial_crowded_images=852, spatial_crowded_components=9188,
                      spatial_crowded_hits=dense, spatial_crowded_recall_pct=100 * dense / 9188,
                      spatial_teacher_overlap_pct=100 * overlap / 72, spatial_grid_overlap_pct=100 * grid / 72,
                      spatial_spacing_violation_pct=0.)
        if fit in hits:
            row.update(spatial_pairwise_jaccard=[.02] * 2000, spatial_peak_collision=[0, 1] * 1000,
                       spatial_normalized_entropy=[.95] * 2000)
            result.update(spatial_mean_pairwise_jaccard=.02, spatial_peak_collision_fraction=.5,
                          spatial_mean_normalized_entropy=.95)
    return row, result


@pytest.fixture
def study(group):
    root = group / "distillation"
    root.mkdir()
    sources, hits, teacher, totals = _fits(group, root)
    for role in stats.protocol.TRANSFER_ROLES:
        task = role[:-2]
        cfg = _read(group / (task + "72"))["config"]
        del cfg["coverage_study"]
        names = stats.protocol.roles(int(role[-2:]))
        methods = ["lookwhere", "lookwhere_nms", "grid", *(r + "_d2" for r in names)]
        cfg.update(distillation_study=True, methods=methods, stage2={r: sources[r] for r in names})
        rows, results = {}, {}
        for method in methods:
            key = method + "_k72"
            rows[key], results[key] = _policy(task, method, hits, teacher, totals)
        calls = 90 if task == "hr" else 391
        signatures = [dict(num_maps=m, min_dist=d, calls=calls * k, batch=16, grid=37, k=72, dtype="torch.float32")
                      for m, d, k in ((1, 1, 1), (1, 2, 1), (4, 2, 9))]
        counters = dict(signatures=signatures, calls=11 * calls, specializations=3, cache_hits=11 * calls - 3)
        _save(root / role, dict(config=cfg, results=results, nms_counters=counters, extraction_seconds=10,
                                scoring_seconds=3, images_per_second=cfg["images"] / 10,
                                warmup_seconds=1, first_batch_seconds=.5, spatial_seconds=2), rows)
    for role in stats._ORDER:
        (root / (role + ".status")).write_text("0\n")
    return root


def _direct(root, section, excluded):
    """Gather sampled images directly, with no multiplicity matrix or sparse classes."""
    rows = _read(root / "ade42", "per_image.json")
    masks = torch.tensor([i for i in range(2000) if i not in excluded])
    sampled = masks[torch.randint(len(masks), (64, len(masks)), generator=torch.Generator().manual_seed(42))]
    indices = torch.cat((masks[None, :], sampled))
    n = torch.tensor(rows["grid_k72"]["spatial_totals"])[indices]
    dense = n >= 6

    def recall(role):
        h = torch.tensor(rows[role + "_d2_k72"]["spatial_hits"])[indices]
        return 100 * (h * dense).double().sum(1) / (n * dense).sum(1)

    def miou(m):
        # All masks contain five of each class. Only the first m masks predict class 1.
        p = (indices < m).double().mean(1)
        return 50 * (1 / (2 - p) + p)

    for metric, (alt, fresh, repeat) in {
        "crowded": (recall("c0142"), recall("f42"), recall("r42")),
        "ade_miou": (miou(1000), miou(0), miou(500)),
    }.items():
        pair = section["comparisons"]["c0142"][metric]
        reference = (fresh + repeat) / 2
        gain = alt - reference
        assert pair["reference_pct"] == pytest.approx(float(reference[0]))
        assert pair["gain_pp"] == pytest.approx(float(gain[0]))
        for prefix, tail in (("", .025), ("adjusted_", .025 / 56)):
            if prefix and excluded:
                assert "adjusted_low_pp" not in pair
                continue
            assert pair[prefix + "low_pp"] == pytest.approx(torch.quantile(gain[1:], tail).item())
            assert pair[prefix + "high_pp"] == pytest.approx(torch.quantile(gain[1:], 1 - tail).item())
        for role, ref in (("f42", fresh), ("r42", repeat)):
            item = section["individual"]["c0142"][role][metric]
            assert item["gain_pp"] == pytest.approx(float(alt[0] - ref[0]))
            assert "adjusted_low_pp" not in item
        assert section["drift"]["42"][metric]["gain_pp"] == pytest.approx(float(repeat[0] - fresh[0]))


def test_group_replay_and_cli(study, monkeypatch, capsys):
    args = ["lookwhere.distillation_stats", str(study)]
    monkeypatch.setattr(sys, "argv", [*args, "--stdout"])
    before = torch.random.get_rng_state()
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert torch.equal(before, torch.random.get_rng_state())
    assert not (study / "comparison.json").exists()
    monkeypatch.setattr(sys, "argv", args)
    stats.main()
    assert report == _read(study, "comparison.json")
    assert _DRAWS == 20_000 and report["bootstrap"]["family_size"] == 56
    assert report["bootstrap"]["adjusted_interval_pct"] == pytest.approx(100 - 5 / 56)
    assert report["order"] == list(stats.protocol.TRAIN_ROLES) + ["hr42", "ade42", "hr43", "ade43"]
    assert len(report["metrics_sha256"]) == 22 and len(report["per_image_sha256"]) == 4
    transfer, trained, sensitivity = report["transfer"], report["training"], report["leave_nine_out"]
    assert len(transfer["scores"]) == 21 and len(transfer["comparisons"]) == 14
    assert transfer["hr_queries"] == 5000 and transfer["ade_queries"] == 20000
    assert transfer["scores"]["c2043_d2"]["peak_collision_fraction"] == .5
    assert transfer["comparisons"]["p0143"]["hr_top1"]["gain_pp"] == pytest.approx(15)
    assert trained["jobs"]["c2042"]["lambda_cls"] == 2
    assert trained["jobs"]["p0543"]["lambda_pat"] == .5
    assert trained["comparisons"]["p0543"]["top1"]["gain_pp"] == pytest.approx(100 / 3925)
    assert trained["comparisons"]["p0543"]["speedup_pct"] == 0
    assert sensitivity["excluded_indices"] == _NINE and sensitivity["ade_queries"] == 19910
    assert sensitivity["images"] == 1991 and sensitivity["crowded_components"] == 9153
    assert "hr_top1" not in sensitivity["comparisons"]["p0143"]
    _direct(study, transfer, [])
    _direct(study, sensitivity, _NINE)
    assert report["decision"]["passing_variants"] == ["c01", "c05", "c10", "c20", "p01", "p05", "p10"]


def test_paired_provenance_and_diagnostics(study):
    runs = {r: _read(study / r) for r in stats._ORDER}
    jobs, sources = stats._training(runs)
    assert len(jobs) == 18
    runs["r43"]["config"].update(lambda_cls=0., lambda_pat=0.)
    with pytest.raises(ValueError, match="r43: unmatched"):
        stats._training(runs)
    runs["r43"] = _read(study / "r43")
    runs["p1043"]["pairing"]["epoch_order_sha256"].reverse()
    with pytest.raises(ValueError, match="mismatched pairing"):
        stats._training(runs)
    runs["p1043"] = _read(study / "p1043")
    runs["c0542"]["history"][1]["weighted_cls_loss"] = 0.
    with pytest.raises(ValueError, match="weighted_cls_loss"):
        stats._training(runs)
    checkpoint = _hash("base")
    for field, value in (("lambda_cls", 0.), ("weights_sha256", _hash("f43"))):
        report = _read(study / "ade43")
        report["config"]["stage2"]["c1043"][field] = value
        with pytest.raises(ValueError, match="stage2"):
            stats._transfer_job("ade43", report, sources, checkpoint)
    report = _read(study / "hr43")
    report["config"]["seed"] = 43
    with pytest.raises(ValueError, match="mismatched seed"):
        stats._transfer_job("hr43", report, sources, checkpoint)
    report["config"]["seed"] = 42
    report["nms_counters"]["signatures"][-1]["k"] = 71
    with pytest.raises(ValueError, match="NMS"):
        stats._transfer_job("hr43", report, sources, checkpoint)


def test_fails_closed_on_trial_domain_or_control_changes(study):
    status = study / "ade43.status"
    status.write_text("1\n")
    with pytest.raises(ValueError, match="ade43: missing or failed"):
        stats.compare(study)
    status.write_text("0\n")
    manifest = study / "outputs.sha256"
    initial = manifest.read_text()
    manifest.write_text("".join(reversed(initial.splitlines(keepends=True))))
    with pytest.raises(ValueError, match="outputs.sha256"):
        stats.compare(study)
    manifest.write_text(initial)
    path = study / "hr43"
    report = _read(path)
    data = _read(path, "per_image.json")
    (path / "per_image.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stats.compare(study)
    data["grid_k72"]["labels_sha256"] = _hash("other")
    _save(path, report, data)
    with pytest.raises(ValueError, match="labels_sha256"):
        stats.compare(study)
    data["grid_k72"].update(labels_sha256=stats._LABELS["hr"], bank_sha256=_hash("other"))
    _save(path, report, data)
    with pytest.raises(ValueError, match="replay differs"):
        stats.compare(study)


def test_gate_uses_simultaneous_bounds_per_variant_on_both_seeds():
    pairs = {r: {k: dict(adjusted_low_pp=.01 if k == "crowded" else -.5, low_pp=.99)
                 for k in stats._ENDPOINTS} for group in stats.protocol.GROUPS for r in group[1:-1]}
    pairs["c0143"]["crowded"]["adjusted_low_pp"] = 0.
    pairs["c0542"]["hr_top1"]["adjusted_low_pp"] = -.50001
    pairs["c1043"]["ade_top1"]["adjusted_low_pp"] = -.51
    pairs["p0142"]["ade_miou"]["adjusted_low_pp"] = -.51
    decision = stats._decision(pairs)
    assert decision["passing_variants"] == ["c20", "p05", "p10"]
    assert not decision["by_variant"]["c01"]["primary_pass"]
    assert decision["by_role"]["c0142"]["pass"]
    assert not decision["by_role"]["c0542"]["noninferiority_pass"]
