"""Training-time spacing versus inference-only suppression at fixed K72."""

import json

import pytest
import torch

import distance_protocol as protocol
import sparsity_spatial as spatial
import stage2_recall
from patch_selection import select_per_map_nms_batched
from stage2_model import Stage2Model
from stage2_transfer import Stage2Transfer
from test_ablation_features import weights  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401
from test_stage2_transfer import source
from transfer_eval import parse_args


def test_distance_schedule():
    assert protocol.TRAIN_ROLES == ("t142", "t242", "t342", "t343", "t243", "t143")
    assert protocol.TRANSFER_ROLES == ("hr42", "ade42", "hr43", "ade43")
    assert [protocol.distance(s) for s in protocol.TRAIN_ROLES] == [1, 2, 3, 3, 2, 1]
    with pytest.raises(ValueError):
        protocol.roles(42.0)
    with pytest.raises(ValueError):
        protocol.distance("t342_d1")


@pytest.mark.parametrize("task", ["hr", "ade"])
@pytest.mark.parametrize("seed", protocol.SEEDS)
def test_full_distance_cross_only(task, seed):
    labels = protocol.roles(seed)
    args = ["--task", task, "--output", "out", "--native-nms", "--compile", "--native-knn",
            "--deterministic-knn", "--budgets", "72", "--distance-study", "--distances", "1", "2", "3"]
    for label in labels:
        args.extend(["--stage2-source", f"{label}=models/{label}"])
    parsed = parse_args(args)
    assert parsed.distance_study and tuple(parsed.stage2_source) == labels
    assert (parsed.query_chunk_size, parsed.bank_chunk_size) == (1024, 8192)
    for bad in (args[:-2], args[:-4] + args[-2:] + args[-4:-2], args + ["--limit", "1"],
                args + ["--seed", "43"], args + ["--query-chunk-size", "512"],
                args + ["--budgets", "16"], args + ["--distances", "2"], args + ["--quota-study"],
                [a for a in args if a != "--compile"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


@pytest.mark.parametrize("seed", protocol.SEEDS)
def test_transfer_matrix_and_replay(weights, tmp_path, split, seed):
    checkpoint, _, device = weights
    labels = protocol.roles(seed)
    sources = {label: tmp_path / label for label in labels}
    for label, path in sources.items():
        _, report = source(path, checkpoint)
        report["config"].update(seed=seed, k=72, map_weight=1, transport="fp32", batch_size=16,
                                batch_bytes=16 * 3 * 518**2 * 4, nms_distance=protocol.distance(label))
        (path / "metrics.json").write_text(json.dumps(report))
    model = Stage2Transfer(checkpoint, sources, device, (1, 2, 3), native_nms=True).eval()
    protocol.validate_distance_sources(model.provenance)
    for update in (dict(seed=85-seed), dict(nms_distance=2), dict(stop_task_gradient=True),
                   dict(lambda_pat=1, lambda_cls=0), dict(coverage_weight=1)):
        with pytest.raises(ValueError, match=labels[0]):
            protocol.validate_distance_sources({
                **model.provenance, labels[0]: {**model.provenance[labels[0]], **update}})
    measures, rows = spatial.evaluate_spatial(model, _ctx(), split, 3, 0, 72)
    assert len(measures) == len(rows) == 13
    for label in labels:
        for dist in protocol.DISTANCES:
            row = rows[f"{label}_d{dist}_k72"]
            assert len(row["spatial_hits"]) == 5
            if dist < 3:
                assert row["spatial_spacing_violations"] == [0] * 5
    ids, maps = model.spatial_selections(torch.randn(1, 3, 518, 518), 72)
    for dist in protocol.DISTANCES:
        key = f"{labels[0]}_d{dist}"
        with pytest.raises(ValueError, match="allocation"):
            list(spatial._batch_rows({**ids, key: ids[key].roll(18, dims=1)}, maps, [[]], 1, 72))


@pytest.mark.parametrize("distance", protocol.DISTANCES)
def test_training_recall_uses_trained_student_and_d2_teacher(weights, distance):
    model = Stage2Model(*weights, num_classes=10, nms_distance=distance).eval()
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(32))
    with torch.no_grad():
        picks, control = stage2_recall._selections(model, images, 72)
        raw = model.selector(images, fp32_resize=True)
        maps = model.maps(raw["patch_tokens"], 37)
    assert picks == select_per_map_nms_batched(maps, 72, 37, distance).tolist()
    assert control == select_per_map_nms_batched(raw["selector_map"][:, None], 72, 37, 2).tolist()
