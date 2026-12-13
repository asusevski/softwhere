"""Validate both ordered, twelve-policy frozen feature-loss transfers."""

import json

import pytest
import torch

import distillation_protocol as protocol
import sparsity_spatial as spatial
from sparsity_scores import TASK_GRADIENT_SOURCES, validate_sources
from stage2_transfer import Stage2Transfer
from test_ablation_features import weights  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401
from test_stage2_transfer import source
from transfer_eval import parse_args


def test_balanced_loss_order():
    a, b = protocol.GROUPS
    assert a == ("f42", "c0142", "c0542", "c1042", "c2042", "p0142", "p0542", "p1042", "r42")
    assert b[0] == "f43" and b[-1] == "r43"
    assert [protocol.weights(k) for k in a] == [protocol.weights(k) for k in reversed(b)]
    assert len(set(protocol.TRAIN_ROLES)) == 18
    assert protocol.TRANSFER_ROLES == ("hr42", "ade42", "hr43", "ade43")
    with pytest.raises(ValueError):
        protocol.roles(44)
    with pytest.raises(ValueError):
        protocol.weights("p2042")


@pytest.mark.parametrize("task", ["hr", "ade"])
@pytest.mark.parametrize("labels", protocol.GROUPS)
def test_ordered_full_transfer_only(labels, task):
    args = ["--task", task, "--output", "out", "--native-nms", "--compile", "--native-knn",
            "--deterministic-knn", "--budgets", "72", "--distillation-study"]
    for label in labels:
        args.extend(["--stage2-source", f"{label}=models/{label}"])
    parsed = parse_args(args)
    assert parsed.distillation_study and tuple(parsed.stage2_source) == labels
    assert parsed.query_chunk_size == 1024 and parsed.bank_chunk_size == 8192
    for bad in (args[:-2], args[:-4] + args[-2:] + args[-4:-2], args + ["--limit", "20"],
                args + ["--seed", "43"], args + ["--query-chunk-size", "512"],
                args + ["--budgets", "16"], args + ["--distances", "1"], args + ["--quota-study"],
                [a for a in args if a != "--compile"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


@pytest.mark.parametrize("bad", [(0, 0), (0.5, 1), (0.1, None), (float("inf"), 0),
                                  (False, 1), (0, -0.1), (0, float("nan"))])
def test_reject_ambiguous_features(bad):
    with pytest.raises(ValueError):
        protocol.feature_weights(dict(zip(("lambda_cls", "lambda_pat"), bad)))


def test_old_study_cannot_consume_distilled_heads():
    fixed = {label: dict(arm="fixed", seed=int(label[1:]), foveas=4, map_weight=1,
                         stop_task_gradient=label[0] == "t", transport="fp32", nms_distance=2)
             for label in TASK_GRADIENT_SOURCES}
    fixed["f42"].update(lambda_cls=1, lambda_pat=0)
    with pytest.raises(ValueError, match="f42"):
        validate_sources(fixed, task_gradient=True)


@pytest.mark.parametrize("seed", protocol.SEEDS)
def test_frozen_provenance_and_allocation_audit(weights, tmp_path, split, seed):
    checkpoint, _, device = weights
    sources = {label: tmp_path / label for label in protocol.roles(seed)}
    for label, path in sources.items():
        _, report = source(path, checkpoint)
        cfg = report["config"]
        cfg.update(seed=seed, k=72, map_weight=1, transport="fp32", batch_size=16,
                   batch_bytes=16 * 3 * 518**2 * 4)
        cls, pat = protocol.weights(label)
        if cls or pat:
            cfg.update(lambda_cls=cls, lambda_pat=pat)
        (path / "metrics.json").write_text(json.dumps(report))
    model = Stage2Transfer(checkpoint, sources, device, (2,), native_nms=True).eval()
    protocol.validate_distillation_sources(model.provenance)
    for change in (dict(seed=85-seed), dict(lambda_pat=0.5), dict(stop_task_gradient=True)):
        label = f"p01{seed}"
        changed = {**model.provenance, label: dict(model.provenance[label], **change)}
        with pytest.raises(ValueError):
            protocol.validate_distillation_sources(changed)

    measures, rows = spatial.evaluate_spatial(model, _ctx(), split, 3, 0, 72)
    assert len(measures) == len(rows) == 12
    for policy in measures:
        assert len(rows[policy]["spatial_hits"]) == 5
    # A permutation keeps the same set and spacing but breaks map ownership.
    ids, maps = model.spatial_selections(torch.randn(1, 3, 518, 518), 72)
    ids[f"f{seed}_d2"] = ids[f"f{seed}_d2"].roll(18, dims=1)
    with pytest.raises(ValueError, match="allocation"):
        list(spatial._batch_rows(ids, maps, [[]], 1, 72))
