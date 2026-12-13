"""A coverage-trained selector must keep its identity through frozen evaluation."""

import json
from types import SimpleNamespace

import pytest
import torch

import sparsity_spatial
from sparsity_scores import COVERAGE_SOURCES, validate_sources
from stage2_transfer import Stage2Transfer, _source
from test_ablation_features import weights  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401
from test_stage2_transfer import source
from transfer_eval import parse_args
from tpu.verify_native import check_coverage


def test_reference_gradient_check():
    check_coverage(SimpleNamespace(device=torch.device("cpu"), rank=0))


def test_coverage_requires_full_matched_study():
    cli = ["--task", "hr", "--output", "out", "--native-nms", "--compile",
           "--deterministic-knn", "--native-knn", "--coverage-study", "--budgets", "72"]
    for role in COVERAGE_SOURCES:
        cli.extend(["--stage2-source", f"{role}=weights/{role}"])
    args = parse_args(cli)
    assert args.coverage_study and args.spacing_control and args.distances == [2]
    for invalid in (cli[:-2], cli + ["--sparsity-study"], cli + ["--budgets", "16"],
                    cli + ["--limit", "3"], cli + ["--distances", "1"], cli + ["--compare-knn"],
                    [v.replace("c42=", "b42=") for v in cli], [v for v in cli if v != "--compile"]):
        with pytest.raises(SystemExit):
            parse_args(invalid)


def test_frozen_head_metadata_and_coverage_masks(weights, tmp_path, split):
    checkpoint, _, device = weights
    sources = {label: tmp_path / label for label in COVERAGE_SOURCES}
    for role, folder in sources.items():
        _, report = source(folder, checkpoint)
        cfg = report["config"]
        cfg.update(map_weight=1, seed=int(role[1:]), transport="fp32", batch_size=16,
                   batch_bytes=16 * 3 * 518**2 * 4)
        if role.startswith("c"):
            cfg.update(coverage_weight=0.1, coverage_temperature=0.25)
        (folder / "metrics.json").write_text(json.dumps(report))

    model = Stage2Transfer(checkpoint, sources, device, (2,), native_nms=True)
    validate_sources(model.provenance, coverage=True)
    scores, rows = sparsity_spatial.evaluate_spatial(model, _ctx(), split, 3, 0, 72)
    for label in COVERAGE_SOURCES:
        key = f"{label}_d2_k72"
        assert scores[key]["spatial_spacing_violation_pct"] == 0
        assert len(rows[key]["spatial_pairwise_jaccard"]) == scores[key]["spatial_images"]
        assert rows[key]["spatial_totals"] == rows["lookwhere_nms_k72"]["spatial_totals"]

    for role, change in [("f42", {"coverage_weight": 0.1}), ("f43", {"seed": 42}),
                         ("c42", {"coverage_temperature": 1}), ("c43", {"coverage_weight": 0}),
                         ("c42", {"transport": "bf16"})]:
        info = {**model.provenance, role: {**model.provenance[role], **change}}
        with pytest.raises(ValueError, match="provenance"):
            validate_sources(info, coverage=True)
    path = sources["c42"] / "metrics.json"
    report = json.loads(path.read_text())
    del report["config"]["coverage_temperature"]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="coverage_temperature"):
        _source(path.parent, report["config"]["checkpoint_sha256"])
