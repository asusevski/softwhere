"""Freeze the two quota assignments and measure exact teacher-site retention."""

import json

import pytest
import torch

import sparsity_spatial as spatial
from sparsity_scores import QUOTA_SOURCES, validate_sources
from stage2_transfer import Stage2Transfer
from test_ablation_features import weights  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401
from test_stage2_transfer import source
from transfer_eval import parse_args


def test_quota_study_requires_full_ordered_design():
    args = ["--task", "ade", "--output", "out", "--native-nms", "--compile",
            "--native-knn", "--deterministic-knn", "--budgets", "72", "--quota-study"]
    for name in QUOTA_SOURCES:
        args.extend(["--stage2-source", f"{name}=study/{name}"])
    parsed = parse_args(args)
    assert parsed.quota_study and parsed.distances == [2] and tuple(parsed.stage2_source) == QUOTA_SOURCES
    for bad in (args[:-2], args[:-4] + args[-2:] + args[-4:-2], args + ["--coverage-study"],
                args + ["--limit", "1"], args + ["--budgets", "128"], args + ["--distances", "1"],
                [a for a in args if a != "--compile"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_quota_diagnostics_count_unique_ids_and_separate_replacements():
    maps = torch.zeros(2, 4, 37**2)
    teacher = torch.zeros(2, 37**2, dtype=torch.bool)
    teacher[:, [0, 17, 18, 71, 72, 73]] = True
    # Equal scores favor the lowest flat IDs. All maps in row 0 choose the
    # same 18 sites. 0 survives, 17 disappears and 72 is a replacement.
    picks = torch.arange(72).expand(2, -1).clone()
    picks[:, 17] = 72
    for j in range(4):
        maps[1, j, 18*j:18*(j+1)] = 1
    counts = spatial._quota_rows(maps, teacher, picks)
    assert counts.tolist() == [[4, 2, 18, 1], [4, 4, 72, 3]]
    with pytest.raises(ValueError, match="four"):
        spatial._quota_rows(maps[:, :2], teacher, picks)


def test_quota_frozen_transfer_provenance_and_spatial_padding(weights, tmp_path, split):
    checkpoint, _, device = weights
    sources = {label: tmp_path / label for label in QUOTA_SOURCES}
    for label, path in sources.items():
        _, report = source(path, checkpoint)
        cfg = report["config"]
        cfg.update(seed=int(label[1:]), map_weight=1, transport="fp32", batch_size=16,
                   batch_bytes=16 * 3 * 518**2 * 4)
        if label[0] in "cqs":
            cfg.update(coverage_temperature=0.25, coverage_weight=0.1)
        if label[0] in "qs":
            cfg["coverage_assignment"] = "rank" if label[0] == "q" else "spatial"
        (path / "metrics.json").write_text(json.dumps(report))

    model = Stage2Transfer(checkpoint, sources, device, (2,), native_nms=True)
    validate_sources(model.provenance, quota=True)
    for name, bad in [("f42", "rank"), ("c43", "spatial"), ("s42", "rank"), ("q43", None)]:
        info = {**model.provenance, name: {**model.provenance[name], "coverage_assignment": bad}}
        with pytest.raises(ValueError, match="provenance"):
            validate_sources(info, quota=True)

    scores, rows = spatial.evaluate_spatial(model, _ctx(), split, 3, 0, 72)
    assert len(rows) == 11
    for name, row in rows.items():
        if not name.endswith("_d2_k72"):
            assert "spatial_quota_unique" not in row
            continue
        assert len(row["spatial_quota_unique"]) == 5
        for field in spatial._QUOTA:
            values = row["spatial_" + field]
            pct = scores[name]["spatial_" + field.removesuffix("_hits") + "_pct"]
            assert pct == pytest.approx(100 * sum(values) / (72 * 5))
        for i, unique in enumerate(row["spatial_quota_unique"]):
            kept = row["spatial_retained_teacher_hits"][i]
            assert 0 <= kept <= row["spatial_quota_teacher_hits"][i] <= unique <= 72
            assert kept <= row["spatial_teacher_overlap"][i]

    # Replay both policies through the full padded loader. Each real row must
    # appear once per learned head. Hash the same input maps before selection.
    audits = []
    for flag in (False, True):
        model.score_merge = flag
        folder = tmp_path / ("merged" if flag else "sequential")
        folder.mkdir()
        _, counts = spatial.evaluate_spatial(model, _ctx(), split, 3, 0, 72, audit_dir=folder)
        log = (folder / "selections-0.jsonl").read_text().splitlines()
        observations = [json.loads(line) for line in log]
        assert len(observations) == 5 * len(sources)
        seen = {}
        for item in observations:
            i, method = item["image"], item["method"]
            assert i < 5 and (i, method) not in seen
            seen[i, method] = item["maps_sha256"]
            row = counts[method + "_k72"]
            assert row["spatial_quota_dropped"][i] == len(item["dropped"])
            assert row["spatial_replacements"][i] == len(item["replacements"])
            for j in range(4):
                assert row[f"spatial_map{j}_picks"][i] == item["owners"].count(j) == 18
        audits.append(seen)
    assert audits[0] == audits[1]
