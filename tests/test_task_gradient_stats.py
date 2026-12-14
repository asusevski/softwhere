"""Offline paired PR30 replay using the six-job Stage 2 fixture."""

import json
import sys

import pytest
import torch

import task_gradient_stats as stats
from test_coverage_study_stats import _hash, _save, group  # noqa: F401


_PRODUCTION_DRAWS = stats.ablation_stats.BOOTSTRAP_DRAWS


def _read(folder, name="metrics.json"):
    return json.loads((folder / name).read_bytes())


def _outputs(root):
    lines = []
    for role in stats._FITS:
        folder = root / role
        lines.append(f"{_read(folder)['checkpoint_sha256']}  {role}/weights.pt\n")
        lines.append(f"{_hash((folder / 'metrics.json').read_text())}  {role}/metrics.json\n")
    (root / "outputs.sha256").write_text("".join(lines))


@pytest.fixture
def study(group, request):
    """Retain the PR26 fixed rows as independent prior evidence for --pr26."""
    root = group / "task-gradient"
    root.mkdir()
    # The noncrowded rows must remain in the bootstrap even though they have zero weight.
    ten = getattr(request, "param", 184)
    totals = [0] * 624 + [3] * 57 + [4] * 467 + [10] * ten + [11] * (852 - ten)
    teacher = [n // 2 for n in totals]
    hits, sources = {}, {}
    for role in stats._FITS:
        run = _read(group / role.replace("t", "c"))
        cfg = run["config"]
        stopped = role.startswith("t")
        if stopped:
            del cfg["coverage_weight"], cfg["coverage_temperature"]
            cfg["stop_task_gradient"] = True
        change = 10 if role == "t42" else 11
        hits[role] = [h + int(stopped and n == change) for h, n in zip(teacher, totals, strict=True)]
        run["ade"].update(totals=totals, hits=hits[role], nms_hits=teacher)
        run["checkpoint_sha256"] = _hash(role)
        for row in run["history"]:
            row.pop("coverage_kl", None)
            row.update(ade_small_recall_pct=100 * sum(hits[role]) / sum(totals),
                       nms_small_recall_pct=100 * sum(teacher) / sum(totals))
        for name in ("ade_small_recall_pct", "nms_small_recall_pct"):
            run["final"]["final/" + name] = row[name]
        _save(root / role, run)
        if not stopped:
            _save(group / role, run)
        source = sources[role] = dict(seed=int(role[1:]), foveas=4, arm="fixed", map_weight=1.,
                                      nms_distance=2, transport="fp32", batch_bytes=51518208,
                                      weights_sha256=_hash(role))
        if stopped:
            source["stop_task_gradient"] = True

    for task in ("hr", "ade"):
        role = task + "72"
        report, old = _read(group / role), _read(group / role, "per_image.json")
        rows, results = {}, {}
        for name in stats._METHODS:
            key = name + "_k72"
            original = key.replace("t4", "c4")
            row, score = old[original], report["results"][original]
            rows[key], results[key] = row, score
            if task == "ade":
                # Improve just one sampled image to exercise pooling the per-class unions.
                if name == "t43_d2":
                    row["labels"][1] = 1
                    row["correct"][1] = 2
                    score.update(correct=1001, top1_pct=50.05, sample_miou_pct=50 * (1000 / 1999 + 1 / 1000))
                values = hits.get(name[:3], teacher)
                dense = sum(values[-852:])
                row.update(spatial_totals=totals, spatial_hits=values)
                score.update(spatial_components=sum(totals), spatial_hits=sum(values),
                             spatial_eligible_images=1376, spatial_recall_pct=100 * sum(values) / sum(totals),
                             spatial_crowded_hits=dense, spatial_crowded_images=852,
                             spatial_crowded_components=sum(totals[-852:]),
                             spatial_crowded_recall_pct=100 * dense / sum(totals[-852:]))
                if name.endswith("_d2"):
                    row.update(spatial_peak_collision=[0, 1] * 1000, spatial_normalized_entropy=[.9] * 2000,
                               spatial_pairwise_jaccard=[.01] * 2000)
                    score.update(spatial_peak_collision_fraction=.5, spatial_mean_normalized_entropy=.9,
                                 spatial_mean_pairwise_jaccard=.01)
                score["cpu_sample_miou_pct"] = score["sample_miou_pct"]
            row.update(cpu_correct=row["correct"].copy(), cpu_labels=row["labels"].copy())
            score.update(cpu_changed=0, cpu_correct=score["correct"], cpu_top1_pct=score["top1_pct"])
            if task == "hr" and name == "t42_d2":
                row["cpu_labels"][0] = row["cpu_correct"][0] = 0
                score.update(cpu_changed=1, cpu_correct=4999, cpu_top1_pct=99.98)
        _save(group / role, report, old)
        cfg = report["config"]
        del cfg["coverage_study"]
        cfg.update(task_gradient_study=True, stage2=sources, methods=list(stats._METHODS))
        _save(root / role, dict(config=cfg, results=results), rows)

    for role in stats._ORDER:
        (root / (role + ".status")).write_text("0\n")
    (root / "inputs.sha256").write_text(
        f"{_hash('base')}  lookwhere/lookwhere_dinov2.pt\n"
        f"{_hash('head')}  lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt\n")
    _outputs(root)
    return root


def test_six_role_cli_and_decision(study, monkeypatch, capsys):
    args = ["task_gradient_stats", str(study), "--pr26", str(study.parent)]
    monkeypatch.setattr(sys, "argv", [*args, "--stdout"])
    state = torch.random.get_rng_state()
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert torch.equal(state, torch.random.get_rng_state())
    assert not (study / "comparison.json").exists()
    monkeypatch.setattr(sys, "argv", args)
    stats.main()
    assert report == _read(study, "comparison.json")
    assert report["order"] == ["f42", "t42", "t43", "f43", "hr72", "ade72"]
    assert set(report["prior_metrics_sha256"]) == {"f42", "f43", "hr72", "ade72"}
    assert set(report["metrics_sha256"]) == set(stats._ORDER)
    assert report["evidence"]["status_verified"]
    assert report["evidence"]["matched_manifests"] == ["inputs.sha256", "outputs.sha256"]
    assert report["bootstrap"]["family_size"] == 8 and report["bootstrap"]["adjusted_interval_pct"] == 99.375
    jobs = report["training"]["jobs"]
    assert all(j["updates"] == 444 and len(j["history"]) == 3 for j in jobs.values())
    assert jobs["t42"]["stop_task_gradient"] and not jobs["f42"]["stop_task_gradient"]
    pair = report["training"]["comparisons"]["42"]
    assert pair["top1"]["gain_pp"] == pytest.approx(100 / 3925)
    assert pair["speedup_pct"] == pytest.approx(-25)
    assert "adjusted_low_pp" not in pair["top1"]
    transfer = report["transfer"]
    assert transfer["images"] == 2000 and transfer["components"] == 11227
    assert transfer["crowded_images"] == 852 and transfer["crowded_components"] == 9188
    assert set(transfer["scores"]) == set(stats._METHODS)
    assert transfer["scores"]["t42_d2"]["peak_collision_fraction"] == .5
    assert transfer["cpu_sensitivity"]["t42_d2"]["hr"]["cpu_changed"] == 1
    pairs = transfer["comparisons"]
    assert set(pairs) == {"t42_d2-vs-f42_d2", "t43_d2-vs-f43_d2"}
    assert sum("adjusted_low_pp" in x for m in pairs.values() for x in m.values()) == 8
    assert pairs["t42_d2-vs-f42_d2"]["crowded"]["gain_pp"] == pytest.approx(100 * 184 / 9188)
    assert pairs["t43_d2-vs-f43_d2"]["recall"]["gain_pp"] == pytest.approx(100 * 668 / 11227)
    assert pairs["t42_d2-vs-f42_d2"]["hr_top1"]["gain_pp"] == 100
    assert report["decision"]["pass"] and len(report["decision"]["by_seed"]) == 2


def test_direct_whole_image_draws_and_miou(study):
    pairs = stats.compare(study)["transfer"]["comparisons"]
    # Independent explicit gathers over all masks, including 1,148 noncrowded rows.
    ids = torch.randint(2000, (64, 2000), generator=torch.Generator().manual_seed(42))
    tens = ((ids >= 1148) & (ids < 1332)).sum(1).double()
    elevens = (ids >= 1332).sum(1)
    gains = 100 * tens / (10 * tens + 11 * elevens)
    valid = (ids % 2 == 1).sum(1).double()
    changed = (ids == 1).sum(1)
    miou = 50 * (valid / (2 * valid - changed) + changed / valid) - 25
    for key, p in (("low_pp", .025), ("high_pp", .975),
                   ("adjusted_low_pp", .003125), ("adjusted_high_pp", .996875)):
        assert pairs["t42_d2-vs-f42_d2"]["crowded"][key] == pytest.approx(float(gains.quantile(p)))
        assert pairs["t43_d2-vs-f43_d2"]["ade_miou"][key] == pytest.approx(float(miou.quantile(p)))


def test_full_study_draw_count(study, monkeypatch):
    # The shared fixture shortens other tests to 64 draws. Exercise the real draw count once.
    monkeypatch.setattr(stats.ablation_stats, "BOOTSTRAP_DRAWS", _PRODUCTION_DRAWS)
    report = stats.compare(study)
    assert report["bootstrap"]["draws"] == 20_000 and report["bootstrap"]["seed"] == 42
    assert report["decision"]["pass"]
    assert not report["prior_metrics_sha256"]


def test_decision_uses_both_seeds_and_only_adjusted_bounds():
    pairs = {f"t{s}_d2-vs-f{s}_d2": {key: dict(low_pp=1., adjusted_low_pp=.01 if key == "crowded" else -.5)
             for key in ("crowded", "ade_top1", "ade_miou", "hr_top1")} for s in (42, 43)}
    assert stats._decision(pairs)["pass"]
    for row in pairs.values():
        row["crowded"]["adjusted_low_pp"] = 0
        assert not stats._decision(pairs)["primary_pass"]
        row["crowded"]["adjusted_low_pp"] = .01
        for key in ("ade_top1", "ade_miou", "hr_top1"):
            row[key]["adjusted_low_pp"] = -.50001
            decision = stats._decision(pairs)
            assert decision["primary_pass"] and not decision["noninferiority_pass"] and not decision["pass"]
            row[key]["adjusted_low_pp"] = -.5000000000000004
            assert stats._decision(pairs)["pass"]


@pytest.mark.parametrize("study", [185], indirect=True)
def test_reject_changed_population_even_if_replay_consistent(study):
    with pytest.raises(ValueError, match="9,188"):
        stats.compare(study)


@pytest.mark.parametrize("error,pattern", [
    ("stop", "training config"), ("baseline", "baseline"), ("kl", "coverage_kl"),
    ("order", "pairing"), ("initial", "pairing"), ("study", "task_gradient_study"),
    ("coverage", "conflicting"), ("sha", "SHA-256"), ("source", "stage2"),
    ("weights", "stage2"), ("order_of_heads", "methods"), ("replay", "training replay"),
    ("cpu", "CPU"), ("spacing", "spacing"), ("entropy", "normalized_entropy"),
    ("manifest", "manifest"), ("missing_manifest", "manifest"), ("status", "failed"),
    ("prior", "PR26"), ("self", "PR26"),
])
def test_reject_invalid_evidence(study, error, pattern):
    run = _read(study / "t42")
    folder = study / "ade72"
    report = _read(folder)
    rows = _read(folder, "per_image.json")
    head = rows["t42_d2_k72"]
    if error == "stop":
        run["config"]["stop_task_gradient"] = 1
    elif error == "baseline":
        base = _read(study / "f42")
        base["config"]["stop_task_gradient"] = False
        _save(study / "f42", base)
    elif error == "kl":
        run["history"][0]["coverage_kl"] = .1
    elif error == "order":
        run["pairing"]["epoch_order_sha256"].reverse()
    elif error == "initial":
        run["pairing"]["initial_trainable_sha256"] = _hash("wrong")
    elif error == "study":
        del report["config"]["task_gradient_study"]
    elif error == "coverage":
        report["config"]["coverage_study"] = False
    elif error == "source":
        del report["config"]["stage2"]["t43"]["stop_task_gradient"]
    elif error == "weights":
        report["config"]["stage2"]["f42"]["weights_sha256"] = _hash("stale")
    elif error == "order_of_heads":
        report["config"]["methods"].reverse()
    elif error == "replay":
        head["spatial_hits"][1148:1150] = [7, 5]  # Same pooled hits, wrong individual images.
    elif error == "cpu":
        head["cpu_correct"][1] -= 1
        report["results"]["t42_d2_k72"].update(cpu_correct=1999, cpu_top1_pct=99.95)
    elif error == "spacing":
        head["spatial_spacing_violations"][0] = 1
        report["results"]["t42_d2_k72"]["spatial_spacing_violation_pct"] = 100 / 144000
    elif error == "entropy":
        head["spatial_normalized_entropy"][0] = .2
    elif error == "status":
        (study / "hr72.status").write_text("1\n")
    elif error == "prior":
        old = study.parent / "hr72"
        prior = _read(old, "per_image.json")
        prior["f42_d2_k72"]["bank_sha256"] = _hash("other")
        _save(old, _read(old), prior)
    _save(study / "t42", run)
    _save(folder, report, rows)
    _outputs(study)
    if error == "manifest":
        (study / "outputs.sha256").write_text("")
    elif error == "missing_manifest":
        (study / "inputs.sha256").unlink()
    elif error == "sha":
        (folder / "per_image.json").write_text("{}")
    with pytest.raises(ValueError, match=pattern):
        stats.compare(study, pr26={"prior": study.parent, "self": study}.get(error))
