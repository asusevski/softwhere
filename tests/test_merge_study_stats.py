"""Frozen PR28 replay fixtures and independent whole-image bootstrap checks."""

import json
import sys

import pytest
import torch

import merge_study_stats as stats
from test_quota_study_stats import _hash, _read, _save, group, quota  # noqa: F401

_ORDER = ("seq_hr72", "merge_hr72", "merge_ade72", "seq_ade72")
_TOTALS = [0] * 624 + [3] * 57 + [4] * 467 + [10] * 184 + [11] * 668


def _evidence(root, monkeypatch):
    for role in _ORDER:
        (root / f"{role}.status").write_text("0\n")
    inputs = (f"{_hash('base')}  lookwhere/lookwhere_dinov2.pt\n"
              f"{_hash('head')}  lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt\n")
    manifests = {"inputs": inputs}
    for name, commit, fits in [("coverage", stats.quota._PR26, stats.coverage._FITS),
                               ("quota", stats._PR27, stats.quota._TRAINED)]:
        (root / f"{name}.commit").write_text(commit + "\n")
        manifests[name] = "".join(f"{_hash(r)}  {r}/weights.pt\n{_hash(r + 'fit')}  {r}/metrics.json\n"
                                  for r in fits)
    for name, text in manifests.items():
        (root / f"{name}.sha256").write_text(text)
        monkeypatch.setitem(stats._MANIFESTS, name, _hash(text))


def _record(merged=False):
    # Four rightmost sites shift one column. Their old and new locations
    # differ in membership of the same 70-site pre-NMS union.
    common = [37 * y + x for y in (1, 3, 5, 7) for x in range(0, 34, 2)]
    edge = [37 * y + 35 for y in (1, 3, 5, 7)]
    selected = common + (edge if merged else [p - 1 for p in edge])
    initial = set(common[:46] + [p - 37 for p in common[:20]] + edge)
    owners = list(range(4)) * 18 if merged else [i // 18 for i in range(72)]
    return dict(method="f42_d2", image=0, maps_sha256=_hash("maps"), selected=selected,
                owners=owners, dropped=sorted(initial - set(selected)),
                replacements=sorted(set(selected) - initial))


def _write_selections(root):
    for mode in ("seq", "merge"):
        records = {m: dict(_record(mode == "merge" and m.startswith("f")), method=m) for m in stats.quota._HEADS}
        for rank in range(4):
            with (root / (mode + "_ade72") / f"selections-{rank}.jsonl").open("w") as stream:
                indices = list(range(rank, 2000, 4))
                for offset in range(0, len(indices), 16):
                    for record in records.values():
                        for image in indices[offset:offset + 16]:
                            stream.write(json.dumps(dict(record, image=image)) + "\n")


def _counters(merged):
    signatures = [dict(device="tpu:0", dtype="torch.float32", batch=16, grid=37, k=72,
                       num_maps=n, min_dist=d, calls=c)
                  for n, d, c in [(1, 1, 10), (1, 2, 10), (4, 2, 80)]]
    if merged:
        signatures[-1]["score_merge"] = True
    return dict(calls=100, cache_hits=97, specializations=3, signatures=signatures)


@pytest.fixture
def replay(quota, monkeypatch):
    root = quota / "replay"
    root.mkdir()
    _evidence(root, monkeypatch)
    for role in _ORDER:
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
            changed = mode == "merge" and key.startswith("f")
            hits = [0] * 624 + [1] * 524 + [5 + int(changed)] * 184 + [5] * 668
            row.update(spatial_totals=_TOTALS, spatial_hits=hits)
            dense = sum(hits[-852:])
            result.update(spatial_eligible_images=1376, spatial_components=11227, spatial_hits=sum(hits),
                          spatial_crowded_images=852, spatial_crowded_components=9188, spatial_crowded_hits=dense,
                          spatial_recall_pct=100 * sum(hits) / 11227, spatial_crowded_recall_pct=100 * dense / 9188)
            if not key.endswith("_d2_k72"):
                continue
            row.update(spatial_grid_overlap=[0] * 2000, spatial_peak_collision=[0] * 2000,
                       spatial_pairwise_jaccard=[.01] * 2000,
                       spatial_normalized_entropy=[.8] * 2000)
            result.update(spatial_grid_overlap_pct=0., spatial_peak_collision_fraction=0.,
                          spatial_mean_pairwise_jaccard=.01, spatial_mean_normalized_entropy=.8)
            drops = 20 if changed else 24
            replay = dict(quota_dropped=drops, replacements=drops + 2, **{f"map{i}_picks": 18 for i in range(4)})
            for field, value in replay.items():
                row["spatial_" + field] = [value] * 2000
                result["spatial_" + field + "_pct"] = 100 * value / 72
            if changed:
                row.update(spatial_retained_teacher_hits=[2, 0, 6, 2] * 500,
                           bank_sha256=_hash("merged" + key))
                result["spatial_retained_teacher_pct"] = 100 * 5000 / 144000
            if mode == "merge" and key == "q43_d2_k72":
                row.update(correct=[0, 2, 0, 1] * 500, labels=[0, 1, 0, 0] * 500, bank_sha256=_hash("changed"))
                result.update(correct=1500, top1_pct=75., sample_miou_pct=100 * (2 / 3 + 1 / 2) / 2)
        _save(root / role, report, rows)
    return root


def test_stdout_decisions_and_teacher_accounting(replay, monkeypatch, capsys):
    _write_selections(replay)
    monkeypatch.setattr(sys, "argv", ["merge_study_stats", str(replay)])
    rng = torch.random.get_rng_state()
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not (replay / "comparison.json").exists()
    assert report["order"] == list(_ORDER) == list(report["evidence"])
    assert report["decision"] == {"primary_pass": True, "noninferiority_pass": True, "pass": True}
    assert report["family_size"] == 8 and report["adjusted_interval_pct"] == 99.375
    assert len(report["comparisons"]) == 8
    assert sum("adjusted_low_pp" in interval for pair in report["comparisons"].values()
               for interval in pair.values()) == 8
    assert report["comparisons"]["f43_d2"]["crowded"]["gain_pp"] == pytest.approx(100 * 184 / 9188)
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
    _check_direct_gather(report["comparisons"])


def _check_direct_gather(pairs):
    # Compare explicit image gathers with the pooled weighted implementation.
    draws = torch.randint(2000, (64, 2000), generator=torch.Generator().manual_seed(42))
    totals = torch.tensor(_TOTALS)[draws]
    gain = 100 * (totals == 10).sum(1).double() / (totals * (totals >= 6)).sum(1)
    crowded = pairs["f42_d2"]["crowded"]
    for key, p in [("low_pp", .025), ("high_pp", .975),
                   ("adjusted_low_pp", .003125), ("adjusted_high_pp", .996875)]:
        assert crowded[key] == pytest.approx(float(gain.quantile(p)))
    idx = draws % 4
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


@pytest.mark.parametrize("name", [
    "seq_hr72.status", "merge_hr72.status", "merge_ade72.status", "seq_ade72.status",
    "coverage.commit", "quota.commit", "inputs.sha256", "coverage.sha256", "quota.sha256",
])
def test_cli_withholds_decision_on_bad_evidence(tmp_path, monkeypatch, capsys, name):
    _evidence(tmp_path, monkeypatch)
    path = tmp_path / name
    if name == "seq_ade72.status":
        path.unlink()
    elif name.endswith(".sha256"):
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(reversed(lines)))
    else:
        path.write_text("1\n" if name.endswith(".status") else "b" * 40 + "\n")
    monkeypatch.setattr(sys, "argv", ["merge_study_stats", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        stats.main()
    out, err = capsys.readouterr()
    assert exc.value.code == 2 and not out and name.split(".")[0] in err


@pytest.mark.parametrize("change", ["masks", "components"])
def test_reject_wrong_crowded_mask_or_component_count(change):
    totals = _TOTALS.copy()
    if change == "masks":
        totals[0], totals[-2], totals[-1] = 6, 8, 8  # Same pooled denominator, one extra crowded mask.
    else:
        totals[-1] += 1
    row = dict(spatial_totals=totals, spatial_hits=[0] * 2000)
    with pytest.raises(ValueError, match="852 crowded masks and 9188"):
        stats._spatial({"grid": row}, {}, {}, {})


@pytest.mark.parametrize("fault,pattern", [
    ("rank", "JSONLs"), ("truncated", "selections-0.jsonl/f42_d2 image 4: missing selection"),
    ("order", "selection schema or order"),
    ("hash", "map hash"), ("quota", "18 picks"), ("sequential", "specified order"),
    ("outside", "invalid selected"), ("duplicate", "D2 collision"), ("diagonal", "D2 collision"),
    ("union", "quota union mismatch"), ("replacement", "invalid drops or replacements"),
])
def test_reject_unverified_selections(tmp_path, fault, pattern):
    left, right = _record(), _record()
    if fault == "order":
        right["image"] = 4
    elif fault == "hash":
        right["maps_sha256"] = _hash("different")
    elif fault == "quota":
        right["owners"][0] = 1
    elif fault == "sequential":
        left["owners"][0], left["owners"][18] = 1, 0
    elif fault in ("outside", "duplicate", "diagonal"):
        right["selected"][1] = {"outside": 1369, "duplicate": 37, "diagonal": 75}[fault]
    elif fault == "union":
        right["dropped"][0] = 1  # Still blocked, but changes the reconstructed top-18 union.
    elif fault == "replacement":
        right["replacements"][0] = 0
    rows = {}
    for role, record in (("seq_ade72", left), ("merge_ade72", right)):
        folder = tmp_path / role
        folder.mkdir()
        for rank in range(4):
            (folder / f"selections-{rank}.jsonl").write_text(json.dumps(record) + "\n")
        rows[role] = {"f42_d2": dict(spatial_grid_overlap=[0], spatial_quota_dropped=[24],
                                   spatial_replacements=[26], spatial_quota_unique=[70], spatial_hits=[0],
                                   spatial_teacher_overlap=[12], spatial_retained_teacher_hits=[1])}
    if fault == "rank":
        (tmp_path / "seq_ade72/selections-3.jsonl").unlink()
    with pytest.raises(ValueError, match=pattern):
        stats._audit(tmp_path, rows)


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
