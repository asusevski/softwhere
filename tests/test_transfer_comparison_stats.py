"""Full-split transfer comparison, including void images and paired uncertainty."""

import hashlib
import json
import sys

import numpy as np
import pytest
import torch

import transfer_comparison as comparison
from transfer_data import IMAGENET_REVISION


_BUDGETS = [16, 72, 128]
_METHODS = ("lookwhere", "lookwhere_nms", "softwhere", "baseline", "regularized")


def _fixture(task):
    hr = task == "hr"
    config = dict(
        task=task, images=5000 if hr else 22210, train_count=0 if hr else 20210, neighbors=3 if hr else 20,
        seed=42, limit=None, world_size=4, batch_per_chip=16, budgets=_BUDGETS,
        resolution=518, architecture="DINOv2 ViT-B/14", foveas=4, nms_distance=2, spacing_control=True,
        map_resize_dtype="float32", spatial_tie_break="lowest flat patch ID",
        bootstrap_unit="image", bootstrap_draws=2000, vote="uniform cosine, lowest class on ties",
        checkpoint_sha256="a" * 64, head_sha256="b" * 64, baseline_sha256="c" * 64,
        regularized_sha256="d" * 64,
    )
    if hr:
        config.update(dataset_revision=IMAGENET_REVISION)
    queries = [1] * 5000 if hr else [0, 1, 10, 5] * 500
    results, counts = {}, {}
    for i, k in enumerate(_BUDGETS):
        for j, method in enumerate(_METHODS):
            key = f"{method}_k{k}"
            hits = [q if (row + i) % 5 < j else 0 for row, q in enumerate(queries)]
            counts[key] = dict(correct=hits, queries=queries.copy())
            results[key] = dict(correct=sum(hits), queries=sum(queries), top1_pct=100 * sum(hits) / sum(queries))
            if not hr:
                results[key].update(sample_miou_pct=10.5 + j, keys=201930)
    return dict(config=config, results=results, scoring_seconds=1 if hr else 12), counts


def _save(path, report, counts):
    path.mkdir()
    data = (json.dumps(counts, sort_keys=True) + "\n").encode()
    (path / "per_image.json").write_bytes(data)
    report["per_image_sha256"] = hashlib.sha256(data).hexdigest()
    (path / "metrics.json").write_text(json.dumps(report))


def test_cli_paired_intervals_and_descriptive_scores(tmp_path, monkeypatch, capsys):
    for task in ("hr", "ade"):
        report, counts = _fixture(task)
        _save(tmp_path / task, report, counts)
    monkeypatch.setattr(sys, "argv", ["transfer_comparison.py", str(tmp_path)])
    before = torch.random.get_rng_state()
    comparison.main()
    assert torch.equal(before, torch.random.get_rng_state())
    output = json.loads(capsys.readouterr().out)
    assert output["bootstrap_draws"] == 20_000 and output["seed"] == 42
    assert output["family_size"] == len(output["contrasts"]) == 12
    assert output["interval_pct"] == pytest.approx(100 - 5 / 12)
    assert output["queries"] == {"hr": 5000, "ade": 8000}
    assert output["ade_keys"] == 201930
    assert output["per_image_sha256"]["ade"] == report["per_image_sha256"]
    assert output["hashes"]["regularized_sha256"] == "d" * 64
    assert set(output["sample_miou_pct"]) == {"ade"}
    assert output["sample_miou_pct"]["ade"]["baseline_k128"] == 13.5
    for task in ("hr", "ade"):
        assert len(output["top1_pct"][task]) == 15
        for k in _BUDGETS:
            assert output["top1_pct"][task][f"regularized_k{k}"] == 80
            for ref, gain in (("lookwhere", 80), ("lookwhere_nms", 60)):
                suffix = f"_k{k}-{ref}_k{k}"
                interval = output["contrasts"][f"{task}/regularized{suffix}"]
                assert interval["gain_pp"] == gain
                assert interval["low_pp"] < gain < interval["high_pp"]
                assert output["descriptive_gain_pp"][f"{task}/softwhere{suffix}"] == gain - 40
                assert output["descriptive_gain_pp"][f"{task}/baseline{suffix}"] == gain - 20

    # Independently gather whole ADE images and pool patch counts, retaining
    # all-void rows. The reference uses direct indexing instead of multiplicities.
    queries = np.array(counts["regularized_k72"]["queries"])
    delta = np.array(counts["regularized_k72"]["correct"]) - counts["lookwhere_nms_k72"]["correct"]
    rng = torch.Generator(device="cpu").manual_seed(42)
    draws = []
    for _ in range(200):
        ids = torch.randint(len(queries), (100, len(queries)), generator=rng).numpy()
        draws.extend(100 * delta[ids].sum(1) / queries[ids].sum(1))
    low, high = np.percentile(draws, [2.5 / 12, 100 - 2.5 / 12])
    assert output["contrasts"]["ade/regularized_k72-lookwhere_nms_k72"] == pytest.approx(
        dict(gain_pp=60, low_pp=low, high_pp=high)
    )


@pytest.mark.parametrize("key,value", [
    ("limit", 5000), ("spacing_control", False), ("train_count", 20209), ("images", 22209),
    ("budgets", [16, 72]), ("map_resize_dtype", "bfloat16"), ("seed", 43),
    ("regularized_sha256", "invalid"), ("regularized_sha256", "c" * 64),
    ("baseline_sha256", "f" * 64),
])
def test_rejects_protocol_or_weight_mismatch(tmp_path, key, value):
    _save(tmp_path / "hr", *_fixture("hr"))
    report, counts = _fixture("ade")
    report["config"][key] = value
    _save(tmp_path / "ade", report, counts)
    with pytest.raises(ValueError, match=key + "|distinct"):
        comparison.compare(tmp_path)


def test_hr_requires_exactly_one_query_per_image_even_if_totals_match(tmp_path):
    report, counts = _fixture("hr")
    for row in counts.values():
        row["queries"][:2] = [0, 2]
        row["correct"][:2] = [0, sum(row["correct"][:2])]
    _save(tmp_path / "hr", report, counts)
    with pytest.raises(ValueError, match="per-image query count"):
        comparison.compare(tmp_path)


@pytest.mark.parametrize("problem,match", [
    ("tamper", "per_image_sha256"), ("missing", "five methods"), ("unpaired", "same images"),
    ("dropped_void", "number of query images"), ("oversize", "per-image query count"),
    ("correct", "metrics counts"), ("queries", "metrics counts"), ("top1_pct", "top1_pct"),
    ("sample_miou_pct", "sample_miou_pct"), ("keys", "training keys"),
])
def test_rejects_invalid_ade_inputs(tmp_path, problem, match):
    report, counts = _fixture("ade")
    key = "baseline_k16"
    if problem == "missing":
        del report["results"][key]
    elif problem == "unpaired":
        counts[key]["queries"][1:3] = [2, 9]
        counts[key]["correct"][1:3] = [2, 9]
    elif problem == "dropped_void":
        for row in counts.values():
            row["correct"].pop(0)
            row["queries"].pop(0)
    elif problem == "oversize":
        for row in counts.values():
            row["queries"][2] = 11
    elif problem != "tamper":
        report["results"][key][problem] += 100
    path = tmp_path / "ade"
    _save(path, report, counts)
    if problem == "tamper":
        with (path / "per_image.json").open("ab") as f:
            f.write(b" ")
    with pytest.raises(ValueError, match=match):
        comparison._read(path, "ade")
