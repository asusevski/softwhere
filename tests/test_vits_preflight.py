"""Offline tests. Tiny files exercise the real sampler, Arrow readers and tensor contract."""

import hashlib
import io
import json

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from lookwhere.transfer_data import TransferDataset
from tools import vits_preflight as preflight


def run(capsys, *args, status=1):
    assert preflight.main([str(arg) for arg in args]) == status
    text = capsys.readouterr().out
    assert "private-source" not in text
    return json.loads(text)


def test_missing_inputs_block_without_any_hub_calls(capsys, monkeypatch):
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: pytest.fail("called hub loader"))
    report = run(capsys)
    assert report["expected_images"] == {"hr_test": 5000, "ade_training": 20210, "ade_validation": 2000}
    assert set(report["input_errors"]) == {"checkpoint", *preflight.EXPECTED}
    assert not report["inputs_ready"] and not report["benchmark_ready"]
    assert "manifest_sha256" not in report


def write_pair(tmp_path, change=None):
    states = preflight._reference_states()
    # Use expanded scalars so a complete, correctly shaped fixture takes only kilobytes.
    backbone, head, extractor = [
        {key: torch.tensor(1.0).expand(t.shape) for key, t in state.items()}
        for state in states.values()
    ]
    assert backbone["pos_embed"].shape == (1, 49, 384)
    assert extractor["pos_embed"].shape == (1, 1369, 384)
    assert head["w2.weight"].shape == (36, 1536)
    pair = {"selector": {"backbone": backbone, "head": head}, "extractor": extractor}
    if change:
        change(pair)
    checkpoint = tmp_path / "pair.pt"
    torch.save(pair, checkpoint)
    metadata = {
        "origin": "reconstruction", "epochs": 400, "method": "stop-gradient",
        "selector_source": "private-source", "extractor_source": "private-source",
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    provenance = tmp_path / "pair.json"
    provenance.write_text(json.dumps(metadata))
    return checkpoint, provenance


@pytest.mark.parametrize("change,error", [
    (lambda pair: pair.pop("extractor"), "joint"),
    (lambda pair: pair["selector"]["backbone"].update(cls_token=torch.ones(1, 1, 768)), "cls_token"),
    (lambda pair: pair["selector"]["backbone"].pop("blocks.5.norm1.weight"), "keys"),
    (lambda pair: pair["selector"]["head"].update({"w2.bias": torch.ones(16)}), "w2.bias"),
    (lambda pair: pair["extractor"].pop("blocks.11.norm2.bias"), "keys"),
    (lambda pair: pair["extractor"].update(reg_token=torch.full((1, 4, 384), torch.nan)), "reg_token"),
])
def test_pin_alone_does_not_validate_weights(tmp_path, change, error):
    with pytest.raises(ValueError, match=error):
        preflight.audit_checkpoint(*write_pair(tmp_path, change))


@pytest.mark.parametrize("changes", [
    {"sha256": "f" * 64}, {"origin": "ViT-B"}, {"epochs": 300},
    {"method": "REINFORCE"}, {"extractor_source": "other-step"},
])
def test_bad_provenance_fails_before_deserialization(tmp_path, changes, monkeypatch):
    checkpoint, provenance = write_pair(tmp_path)
    provenance.write_text(json.dumps(json.loads(provenance.read_text()) | changes))
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("deserialized an untrusted file"))
    with pytest.raises(ValueError):
        preflight.audit_checkpoint(checkpoint, provenance)


def test_corrupt_shard_and_checkpoint_report_independent_errors(tmp_path, capsys):
    checkpoint, provenance = write_pair(tmp_path)
    checkpoint.write_bytes(b"invalid")
    pin = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    provenance.write_text(json.dumps(json.loads(provenance.read_text()) | {"sha256": pin}))
    shard = tmp_path / "broken.parquet"
    shard.write_bytes(b"invalid")
    report = run(capsys, "--checkpoint", checkpoint, "--provenance", provenance,
                 "--hr-shards", shard, "--hr-revision", preflight.IMAGENET_REVISION)
    assert "weights-only" in report["input_errors"]["checkpoint"]
    assert "hr_test" in report["input_errors"]
    assert "manifest_sha256" not in report


def hr_shard(path, entries):
    records = []
    for index, labels in entries:
        data = io.BytesIO()
        Image.new("RGB", (1024, 1024), color=(index, 0, 0)).save(data, format="PNG")
        records.append({"image": {"bytes": data.getvalue(), "path": None}, "labels": labels})
    table = pa.Table.from_pylist(records)
    if path.suffix == ".arrow":
        with pa.ipc.new_stream(str(path), table.schema) as stream:
            stream.write_table(table)
    else:
        pq.write_table(table, path)
    return path


HR = [(1, [999, 5]), (2, [0]), (3, [6]), (4, [8])]


def test_hr_order_multilabel_and_shard_independence(tmp_path):
    rev = preflight.IMAGENET_REVISION
    assert rev == "43eb61e9e5a0433c3d0661171ebe95adccbf0dc5"
    first = hr_shard(tmp_path / "z.arrow", HR[:2])
    second = hr_shard(tmp_path / "a.arrow", HR[2:])
    all_rows = hr_shard(tmp_path / "test.parquet", [(1, [5, 999]), *HR[1:]])
    rows = preflight.hr_rows([first, second], rev)
    assert rows == preflight.hr_rows([all_rows], rev)
    assert rows[0]["labels"] == [5, 999]
    assert rows != preflight.hr_rows([second, first], rev)
    with pytest.raises(ValueError, match="revision"):
        preflight.hr_rows([first], "main")
    with pytest.raises(ValueError, match="repeated"):
        preflight.hr_rows([second, second], rev)


@pytest.mark.parametrize("labels", [[], [0, 0], [True], [1.5], [1000], [-1]])
def test_hr_bad_labels(tmp_path, labels):
    shard = hr_shard(tmp_path / "part.arrow", [(1, labels)])
    with pytest.raises(ValueError, match="labels"):
        preflight.hr_rows([shard], preflight.IMAGENET_REVISION)


def test_no_external_image_resolution(tmp_path):
    path = tmp_path / "test.parquet"
    table = pa.Table.from_pylist([{"image": {"path": "missing.jpg", "bytes": None}, "labels": [0]}])
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="embedded"):
        preflight.hr_rows([path], preflight.IMAGENET_REVISION)


def write_ade(root, split, stem, color, raw):
    for folder in ("images", "annotations"):
        (root / folder / split).mkdir(parents=True, exist_ok=True)
    Image.new("RGB", raw.shape[::-1], color=(color, color, color)).save(root / "images" / split / f"{stem}.jpg")
    Image.fromarray(raw).save(root / "annotations" / split / f"{stem}.png")


@pytest.fixture
def ade(tmp_path):
    full = np.full((518, 518), 150, dtype=np.uint8)
    write_ade(tmp_path, "training", "b", 20, full)
    write_ade(tmp_path, "training", "a", 10, full)
    raw = np.zeros_like(full)
    write_ade(tmp_path, "validation", "a", 30, raw)
    raw[:14, :14] = 1
    write_ade(tmp_path, "validation", "b", 40, raw)
    return tmp_path


def test_ade_manifest_replays_actual_positions_labels_and_padding(ade):
    data = TransferDataset("ade", ade, seed=42)
    bank = preflight.ade_rows(ade, "training", 42)
    queries = preflight.ade_rows(ade, "validation", 42)
    for i, row in enumerate(bank + queries):
        _, labels, positions = data[i]
        assert row["id"] == data.items[i].relative_to(ade / "images").as_posix()
        assert row["positions"] == positions.tolist() and row["labels"] == labels.tolist()
    assert queries[1]["positions"] == [0] + [-1] * 9
    assert queries[1]["labels"] == [0] + [-1] * 9
    assert preflight.summarize(queries, False)["padding"] == 19
    assert preflight.ade_rows(ade, "training", 43) != bank


def test_ade_native_mask_and_pair_validation(ade):
    raw = np.zeros((518, 900), dtype=np.uint8)
    raw[0, 0] = 151  # Would be discarded by the center crop.
    write_ade(ade, "training", "a", 10, raw)
    with pytest.raises(ValueError, match="raw mask"):
        preflight.ade_rows(ade, "training", 42)
    mask = ade / "annotations/training/a.png"
    Image.new("L", (40, 60)).save(mask)
    with pytest.raises(ValueError, match="size"):
        preflight.ade_rows(ade, "training", 42)
    mask.unlink()
    with pytest.raises(ValueError, match="inventories"):
        preflight.ade_rows(ade, "training", 42)


def test_label_hashes_match_study_tensors_and_reject_wrong_pins(ade, capsys):
    shard = hr_shard(ade / "test.parquet", HR)
    hr = torch.zeros(4, 1000, dtype=torch.bool)
    for i, (_, labels) in enumerate(HR):
        hr[i, labels] = True
    data = TransferDataset("ade", ade, seed=42)
    targets = torch.stack([data[i][1] for i in range(len(data))])
    expected = {key: hashlib.sha256(tensor.contiguous().numpy()).hexdigest()
                for key, tensor in (("hr", hr), ("ade", targets))}
    args = ["--hr-shards", shard, "--hr-revision", preflight.IMAGENET_REVISION, "--ade-root", ade]
    report = run(capsys, *args, "--expect-hr-labels-sha256", expected["hr"],
                 "--expect-ade-labels-sha256", expected["ade"])
    assert report["manifest"]["labels_sha256"] == expected
    assert report["verified_data_pins"] == ["hr_labels", "ade_labels"]
    assert not {"hr_labels", "ade_labels"}.intersection(report["input_errors"])
    report = run(capsys, *args, "--expect-hr-labels-sha256", "a" * 64,
                 "--expect-ade-labels-sha256", "b" * 64)
    assert {"hr_labels", "ade_labels"}.issubset(report["input_errors"])
    assert not report["verified_data_pins"]


def test_portable_offline_audit_replay_and_data_changes(ade, capsys, monkeypatch):
    monkeypatch.setattr(preflight, "EXPECTED", {"hr_test": 4, "ade_training": 2, "ade_validation": 2})
    checkpoint, provenance = write_pair(ade)
    shard = hr_shard(ade / "test.parquet", HR)
    args = ["--checkpoint", checkpoint, "--provenance", provenance, "--hr-shards", shard,
            "--hr-revision", preflight.IMAGENET_REVISION, "--ade-root", ade]
    report = run(capsys, *args, status=0)
    assert report["inputs_ready"] and not report["benchmark_ready"]
    assert report["checkpoint"]["declared_origin"] == "reconstruction"
    assert "rows" not in report and str(ade) not in json.dumps(report)
    assert report["manifest"]["splits"]["ade_training"]["valid_patches"] == 20
    assert report["manifest"]["splits"]["ade_validation"]["empty_images"] == 1
    assert report["manifest"]["splits"]["hr_test"]["multilabel_images"] == 1
    pin = report["manifest_sha256"]
    assert pin == preflight.digest(report["manifest"])
    args += ["--expect-manifest-sha256", pin]
    replay = run(capsys, *args, "--include-rows", status=0)
    rows = replay.pop("rows")
    assert replay == report | {"verified_data_pins": ["manifest"]}
    for name, records in rows.items():
        assert preflight.digest(records) == report["manifest"]["splits"][name]["rows_sha256"]

    hr_shard(shard, [(1, [999]), *HR[1:]])
    changed = run(capsys, *args)
    assert set(changed["input_errors"]) == {"manifest"}
    original = report["manifest"]["splits"]
    assert changed["manifest"]["splits"]["hr_test"]["targets_sha256"] != original["hr_test"]["targets_sha256"]

    hr_shard(shard, HR)
    mask = ade / "annotations/training/a.png"
    Image.new("L", (518, 518), 149).save(mask)
    changed = run(capsys, *args)
    assert set(changed["input_errors"]) == {"manifest"}
    key = "ade_training"
    assert changed["manifest"]["splits"][key]["targets_sha256"] != original[key]["targets_sha256"]

    # A new JPEG can leave all sampled labels and coordinates unchanged.
    write_ade(ade, "training", "a", 90, np.full((518, 518), 150, dtype=np.uint8))
    changed = run(capsys, *args)
    assert set(changed["input_errors"]) == {"manifest"}
    assert changed["manifest"]["splits"][key]["targets_sha256"] == original[key]["targets_sha256"]
    assert changed["manifest"]["splits"][key]["rows_sha256"] != original[key]["rows_sha256"]


def test_duplicate_leakage_and_incomplete_split(ade, capsys, monkeypatch):
    monkeypatch.setattr(preflight, "EXPECTED", {"hr_test": 4, "ade_training": 2, "ade_validation": 2})
    (ade / "images/validation/a.jpg").write_bytes((ade / "images/training/a.jpg").read_bytes())
    shard = hr_shard(ade / "test.parquet", [*HR[:3], HR[0]])
    args = ["--hr-shards", shard, "--hr-revision", preflight.IMAGENET_REVISION, "--ade-root", ade]
    report = run(capsys, *args)
    assert report["ade_cross_split_duplicates"] == 1
    assert set(report["input_errors"]) == {"checkpoint", "hr_test", "ade_overlap"}
    hr_shard(shard, HR[:3])
    assert "expected 4" in run(capsys, *args)["input_errors"]["hr_test"]
