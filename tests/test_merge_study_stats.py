"""Frozen PR28 replay fixtures and independent whole-image bootstrap checks."""

import json
import sys

import pytest
import torch

import merge_study_stats as stats
from test_quota_study_stats import _hash, _read, _save, group, quota  # noqa: F401


def _counters(merged):
    signatures = [dict(device="tpu:0", dtype="torch.float32", batch=16, grid=37, k=72,
                       num_maps=n, min_dist=d, calls=c)
                  for n, d, c in [(1, 1, 10), (1, 2, 10), (4, 2, 80)]]
    if merged:
        signatures[-1]["score_merge"] = True
    return dict(calls=100, cache_hits=97, specializations=3, signatures=signatures)


@pytest.fixture
def replay(quota):
    root = quota / "replay"
    root.mkdir()
    for role in ("seq_hr72", "seq_ade72", "merge_hr72", "merge_ade72"):
        mode, task = role.split("_")
        report = _read(quota / task)
        rows = _read(quota / task, "per_image.json")
        report["config"]["merge_replay"] = True
        report["nms_counters"] = _counters(mode == "merge")
        if mode == "merge":
            report["config"]["score_merge"] = True
        for key, row in rows.items():
            if task != "ade72":
                continue
            result = report["results"][key]
            result["spatial_eligible_images"] = 1500
            if not key.endswith("_d2_k72"):
                continue
            row.update(spatial_peak_collision=[0] * 2000, spatial_pairwise_jaccard=[.01] * 2000,
                       spatial_normalized_entropy=[.8] * 2000)
            result.update(spatial_peak_collision_fraction=0., spatial_mean_pairwise_jaccard=.01,
                          spatial_mean_normalized_entropy=.8)
            changed = mode == "merge" and key.startswith("f")
            drops = 20 if changed else 24
            replay = dict(quota_dropped=drops, replacements=drops + 2, **{f"map{i}_picks": 18 for i in range(4)})
            for field, value in replay.items():
                row["spatial_" + field] = [value] * 2000
                result["spatial_" + field + "_pct"] = 100 * value / 72
            if changed:
                row.update(spatial_hits=[0, 1, 4, 5] * 500, spatial_retained_teacher_hits=[2, 0, 6, 2] * 500,
                           bank_sha256=_hash("merged" + key))
                result.update(spatial_hits=5000, spatial_crowded_hits=4500, spatial_recall_pct=100 * 5000 / 9500,
                              spatial_crowded_recall_pct=56.25, spatial_retained_teacher_pct=100 * 5000 / 144000)
            if mode == "merge" and key == "q43_d2_k72":
                row.update(correct=[0, 2, 0, 1] * 500, labels=[0, 1, 0, 0] * 500, bank_sha256=_hash("changed"))
                result.update(correct=1500, top1_pct=75., sample_miou_pct=100 * (2 / 3 + 1 / 2) / 2)
        _save(root / role, report, rows)
    return root


def test_stdout_decisions_and_teacher_accounting(replay, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["merge_study_stats", str(replay)])
    rng = torch.random.get_rng_state()
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not (replay / "comparison.json").exists()
    assert report["decision"] == {"primary_pass": True, "noninferiority_pass": True, "pass": True}
    assert report["family_size"] == 8 and report["adjusted_interval_pct"] == 99.375
    assert len(report["comparisons"]) == 8
    assert sum("adjusted_low_pp" in interval for pair in report["comparisons"].values()
               for interval in pair.values()) == 8
    assert report["comparisons"]["f43_d2"]["crowded"]["gain_pp"] == pytest.approx(6.25)
    assert report["comparisons"]["c42_d2"]["crowded"]["low_pp"] == 0
    assert report["comparisons"]["q43_d2"]["ade_top1"]["gain_pp"] == pytest.approx(25)
    assert report["comparisons"]["q43_d2"]["ade_miou"]["gain_pp"] == pytest.approx(100 / 3)
    seq, merge = report["scores"]["seq"], report["scores"]["merge"]
    assert len(seq) == len(merge) == 11 and seq["grid"] == merge["grid"]
    head = merge["f42_d2"]
    assert head["quota_dropped"] == 40000 and head["replacements"] == 44000
    assert head["map3_picks"] == 36000 and head["retained_teacher_hits"] == 5000
    assert head["dropped_teacher_hits"] == 3000 and head["replacement_teacher_hits"] == 19000
    assert head["retention_pct"] == pytest.approx(62.5)
    assert report["comparisons"]["f42_d2"]["retention"]["gain_pp"] == pytest.approx(12.5)


def test_joint_resampling_matches_direct_gather(replay):
    pairs = stats.compare(replay)["comparisons"]
    # Compare explicit image gathers with the pooled weighted implementation.
    def draws(n):
        return torch.randint(n, (64, n), generator=torch.Generator().manual_seed(42))

    idx = draws(2000) % 4
    # Draw all masks, including the rows with zero and three components.
    six, ten = (idx == 2).sum(1).double(), (idx == 3).sum(1)
    gain = 100 * six / (6 * six + 10 * ten)
    crowded = pairs["f42_d2"]["crowded"]
    for key, p in [("low_pp", .025), ("high_pp", .975),
                   ("adjusted_low_pp", .003125), ("adjusted_high_pp", .996875)]:
        assert crowded[key] == pytest.approx(float(gain.quantile(p)))
    retained_gain = ((idx == 0) | (idx == 2)).sum(1)
    quota_hits = torch.tensor([4, 0, 10, 2])[idx].sum(1)
    survival = 100 * retained_gain.double() / quota_hits
    assert pairs["f42_d2"]["retention"]["low_pp"] == pytest.approx(float(survival.quantile(.025)))
    # All-void images occupy rows 0 and 2. Pool the two class unions before averaging.
    right = (idx == 1).sum(1).double()
    wrong = (idx == 3).sum(1)
    valid = right + wrong
    miou = 50 * (valid / (valid + wrong) + right / valid) - 25
    assert pairs["q43_d2"]["ade_miou"]["high_pp"] == pytest.approx(float(miou.quantile(.975)))


def test_strict_primary_and_inclusive_floor_on_adjusted_bounds():
    pairs = {m: {key: dict(low_pp=1., adjusted_low_pp=.1 if key == "crowded" else -.5000000000000004)
                 for key in ["crowded", "hr_top1", "ade_top1", "ade_miou"]} for m in ("f42_d2", "f43_d2")}
    assert stats._decision(pairs)["pass"]
    pairs["f43_d2"]["crowded"]["adjusted_low_pp"] = 0
    assert stats._decision(pairs) == {"primary_pass": False, "noninferiority_pass": True, "pass": False}
    pairs["f43_d2"]["crowded"]["adjusted_low_pp"] = .01
    for endpoint in ("hr_top1", "ade_top1", "ade_miou"):
        pairs["f42_d2"][endpoint]["adjusted_low_pp"] = -.50001
        assert stats._decision(pairs) == {"primary_pass": True, "noninferiority_pass": False, "pass": False}
        pairs["f42_d2"][endpoint]["adjusted_low_pp"] = -.50


@pytest.mark.parametrize("error,pattern", [
    ("sha", "SHA-256"), ("weights", "weights_sha256"), ("flag", "score_merge"),
    ("signature", "signature"), ("control", "control mismatch"), ("settings", "unpaired config"),
    ("control_scores", "control scores differ"),
    ("pre", "pre-NMS"), ("budget", "replacement budget"), ("map", "18 picks"),
    ("teacher", "retained teacher"), ("summary", "quota_dropped"), ("spacing", "spacing violation"),
])
def test_reject_unpaired_or_impossible_evidence(replay, error, pattern):
    path = replay / ("merge_hr72" if error in ("sha", "weights", "control", "signature") else "merge_ade72")
    report = _read(path)
    rows = _read(path, "per_image.json")
    head = rows["f42_d2_k72"]
    if error == "sha":
        (path / "per_image.json").write_text("{}")
    elif error == "weights":
        report["config"]["stage2"]["c43"]["weights_sha256"] = _hash("other")
    elif error == "flag":
        report["config"]["score_merge"] = 1
    elif error == "signature":
        del report["nms_counters"]["signatures"][-1]["score_merge"]
    elif error == "control":
        rows["lookwhere_nms_k72"]["bank_sha256"] = _hash("other")
    elif error == "control_scores":
        report["results"]["grid_k72"]["sample_miou_pct"] = 97.
    elif error == "settings":
        report["config"]["unexpected_change"] = 1
    elif error == "pre":
        head["spatial_pre_teacher_hits"][:2] = [11, 9]
    elif error == "budget":
        head["spatial_replacements"][:2] = [23, 21]
    elif error == "map":
        head["spatial_map0_picks"][:2] = [19, 17]
        head["spatial_map1_picks"][:2] = [17, 19]
    elif error == "teacher":
        head["spatial_retained_teacher_hits"][1] = 1
    elif error == "summary":
        report["results"]["f42_d2_k72"]["spatial_quota_dropped_pct"] = 0.
    else:
        head["spatial_spacing_violations"][0] = 1
    if error != "sha":
        _save(path, report, rows)
    with pytest.raises(ValueError, match=pattern):
        stats.compare(replay)
