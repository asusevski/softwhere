"""CPU regression tests for the mixed historical and fresh quota study."""

from hashlib import sha256
import json
import sys

import pytest
import torch

import quota_study_stats as stats
from test_coverage_study_stats import _hash, _save, group  # noqa: F401


REUSED = ("f42", "c42", "c43", "f43")
FRESH = ("q42", "s42", "s43", "q43")


def _read(folder, name="metrics.json"):
    return json.loads((folder / name).read_bytes())


@pytest.fixture
def quota(group):
    """Extend the seven-policy PR26 fixture while keeping its original rows intact."""
    root = group / "quota"
    root.mkdir()
    runs = {}
    for role in REUSED:
        runs[role] = _read(group / role)
        _save(root / role, runs[role])
    for role in FRESH:
        run = runs[role] = _read(group / ("c" + role[1:]))
        run["config"]["coverage_assignment"] = "rank" if role.startswith("q") else "spatial"
        run["checkpoint_sha256"] = _hash(role)
        # Rank improves both seeds. Spatial ties fixed at seed 43.
        ade = run["ade"]
        ade["hits"] = [0, 1, 3 if role == "s43" else 4, 5] * 500
        pct = 100 * sum(ade["hits"]) / sum(ade["totals"])
        run["history"][-1]["ade_small_recall_pct"] = run["final"]["final/ade_small_recall_pct"] = pct
        _save(root / role, run)
    for name, roles in [("prior", REUSED), ("outputs", FRESH)]:
        lines = []
        for role in roles:
            digest = sha256((root / role / "metrics.json").read_bytes()).hexdigest()
            lines.extend([f"{_hash(role)}  {role}/weights.pt", f"{digest}  {role}/metrics.json"])
        (root / f"{name}.sha256").write_text("\n".join(lines) + "\n")
    for role in (*FRESH, "hr72", "ade72"):
        (root / f"{role}.status").write_text("0\n")
    for task in ("hr72", "ade72"):
        report = _read(group / task)
        rows = _read(group / task, "per_image.json")
        cfg, results = report["config"], report["results"]
        cfg["quota_study"] = cfg.pop("coverage_study")
        for role in FRESH:
            key, template = role + "_d2_k72", "c" + role[1:] + "_d2_k72"
            cfg["methods"].append(role + "_d2")
            cfg["stage2"][role] = dict(cfg["stage2"]["c" + role[1:]], weights_sha256=_hash(role),
                                       coverage_assignment=runs[role]["config"]["coverage_assignment"])
            row = rows[key] = dict(rows[template], bank_sha256=_hash(key))
            result = results[key] = dict(results[template])
            if task == "ade72":
                hits = row["spatial_hits"] = runs[role]["ade"]["hits"]
                dense = sum(hits[2::4]) + sum(hits[3::4])
                result.update(spatial_hits=sum(hits), spatial_crowded_hits=dense,
                              spatial_crowded_recall_pct=100 * dense / 8000,
                              spatial_recall_pct=100 * sum(hits) / 9500)
        if task == "ade72":
            for role in (*REUSED, *FRESH):
                key = role + "_d2_k72"
                rank = role.startswith("q")
                diagnostics = dict(pre_teacher_hits=[10 + int(rank)], quota_unique=[70],
                                   quota_teacher_hits=[8, 0, 12, 4] if rank else [4, 0, 10, 2],
                                   retained_teacher_hits=[6, 0, 12, 2] if rank else [1, 0, 5, 2])
                for field, pattern in diagnostics.items():
                    values = rows[key]["spatial_" + field] = pattern * (2000 // len(pattern))
                    results[key]["spatial_" + field.removesuffix("_hits") + "_pct"] = 100 * sum(values) / 144000
        _save(root / task, report, rows)
        (root / f"{task}.log").write_text("".join(f"Completed quota cleanup rank={i}" for i in range(4)))
    return root


def test_cli_prior_replay_and_two_seed_gate(quota, group, monkeypatch, capsys):
    args = ["quota_study_stats", str(quota), "--pr26", str(group)]
    monkeypatch.setattr(sys, "argv", [*args, "--stdout"])
    before = torch.random.get_rng_state()
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert not (quota / "comparison.json").exists()
    assert report["order"] == [*FRESH, "hr72", "ade72"]
    assert report["evidence"] == dict(status_verified=True, cleanup_verified=["hr72", "ade72"],
                                      matched_manifests=["prior.sha256", "outputs.sha256"])
    assert set(report["prior_metrics_sha256"]) == {*REUSED, "hr72", "ade72"}
    assert report["training"]["reused"] == list(REUSED)
    assert report["primary_success"] == {"rank": True, "spatial": False}
    pairs = report["training"]["comparisons"]
    assert len(pairs) == 12
    assert pairs["q42-vs-f42"]["top1"]["gain_pp"] == pytest.approx(100 / 3925)
    assert pairs["s43-vs-f43"]["crowded"]["low_pp"] == 0
    assert pairs["q43-vs-c43"]["crowded"]["gain_pp"] == pytest.approx(12.5)
    frozen = report["transfer"]["comparisons"]
    assert len(frozen) == 36
    assert frozen["q42_d2-vs-f42_d2"]["crowded"] == pairs["q42-vs-f42"]["crowded"]
    assert frozen["q42_d2-vs-grid"]["ade_miou"]["gain_pp"] == pytest.approx(75)
    assert frozen["s42_d2-vs-lookwhere"]["hr_top1"]["gain_pp"] == 100
    assert frozen["s43_d2-vs-lookwhere_nms"]["crowded"]["gain_pp"] == pytest.approx(-6.25)
    assert "retained_teacher" not in frozen["q42_d2-vs-lookwhere_nms"]
    monkeypatch.setattr(sys, "argv", args[:2])
    stats.main()
    report["prior_metrics_sha256"] = {}
    assert _read(quota, "comparison.json") == report


def test_retention_uses_pooled_hits_and_paired_whole_images(quota):
    report = stats.compare(quota)
    pair = report["transfer"]["comparisons"]["q42_d2-vs-c42_d2"]
    assert pair["pre_teacher"]["gain_pp"] == pytest.approx(100 / 72)
    assert pair["quota_unique"]["gain_pp"] == 0
    assert pair["quota_teacher"]["gain_pp"] == pytest.approx(200 / 72)
    assert pair["retained_teacher"]["gain_pp"] == pytest.approx(300 / 72)
    assert pair["teacher_overlap"]["gain_pp"] == 0
    assert pair["retention"]["gain_pp"] == pytest.approx(100 * (20 / 24 - 8 / 16))
    assert report["transfer"]["diagnostics"]["q42_d2"]["retained_teacher_hits"] == 10000
    # Independent direct gather, including zero-hit images and replacements.
    indices = torch.randint(2000, (64, 2000), generator=torch.Generator().manual_seed(42))
    rows = _read(quota / "ade72", "per_image.json")

    def rate(role):
        row = rows[role + "_d2_k72"]
        hits = torch.tensor(row["spatial_quota_teacher_hits"])[indices].sum(1)
        kept = torch.tensor(row["spatial_retained_teacher_hits"])[indices].sum(1)
        return kept.double() / hits

    gains = 100 * (rate("q42") - rate("c42"))
    assert pair["retention"]["low_pp"] == pytest.approx(float(gains.quantile(.025)))
    assert pair["retention"]["high_pp"] == pytest.approx(float(gains.quantile(.975)))


@pytest.mark.parametrize("error", ["rank", "mixture", "history", "pairing", "source", "flag", "order", "status"])
def test_reject_mixed_protocol(quota, error):
    if error in ("rank", "mixture", "history", "pairing"):
        folder = quota / ("c42" if error == "mixture" else "q42")
        (quota / ("prior.sha256" if error == "mixture" else "outputs.sha256")).unlink()
        run = _read(folder)
        if error == "history":
            run["history"][0].pop("coverage_kl")
        elif error == "pairing":
            run["pairing"]["epoch_order_sha256"].reverse()
        else:
            run["config"]["coverage_assignment"] = "spatial"
        _save(folder, run)
    elif error == "status":
        (quota / "s43.status").unlink()
    else:
        run = _read(quota / "hr72")
        cfg = run["config"]
        if error == "source":
            cfg["stage2"]["s43"]["coverage_assignment"] = "rank"
        elif error == "flag":
            cfg["coverage_study"] = True
        else:
            cfg["methods"].reverse()
        _save(quota / "hr72", run)
    with pytest.raises(ValueError, match="coverage_assignment|coverage_kl|pairing|conflicting|methods|failed"):
        stats.compare(quota)


@pytest.mark.parametrize("error", ["manifest", "copied", "bank", "retained", "unique", "rate", "control", "missing"])
def test_reject_corrupt_evidence(quota, group, error):
    folder = quota / "ade72"
    rows, report = _read(folder, "per_image.json"), _read(folder)
    key = "q42_d2_k72"
    if error == "manifest":
        (quota / "prior.sha256").write_bytes((quota / "outputs.sha256").read_bytes())
    elif error == "copied":
        with (group / "f42" / "metrics.json").open("a") as f:
            f.write("\n")
    elif error == "bank":
        rows["c42_d2_k72"]["bank_sha256"] = _hash("wrong")
    elif error == "retained":
        rows[key]["spatial_retained_teacher_hits"][0] = 9  # Quota has only eight.
    elif error == "unique":
        rows[key]["spatial_quota_unique"][0] = 17
    elif error == "rate":
        report["results"][key]["spatial_retained_teacher_pct"] += .01
    elif error == "control":
        rows["grid_k72"]["spatial_pre_teacher_hits"] = [0] * 2000
    else:
        del rows[key]["spatial_quota_teacher_hits"]
    _save(folder, report, rows)
    with pytest.raises(ValueError, match="manifest|PR26|quota|retained_teacher"):
        stats.compare(quota, pr26=group)
