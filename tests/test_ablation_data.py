"""Offline checks for the training-only ADE manifest and dataset."""

import hashlib
import json
import shutil

import pytest
import torch
from PIL import Image

from lookwhere.ablation_data import AblationDataset, build_manifest
from lookwhere.transfer_data import TransferDataset


@pytest.fixture
def ade(tmp_path):
    root = tmp_path / "ADEChallengeData2016"
    images = root / "images/training"
    masks = root / "annotations/training"
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    for i in reversed(range(1, 8)):
        Image.new("RGB", (75, 48), (i * 30, 90, 115)).save(images / f"{i}.jpg")
        Image.new("L", (75, 48), i).save(masks / f"{i}.png")
    shutil.copyfile(images / "3.jpg", images / "alias.jpg")
    shutil.copyfile(masks / "3.png", masks / "alias.png")
    return root


def test_selection_by_seeded_path_hash_and_portable_identity(ade):
    manifest = build_manifest(ade, holdout=3)
    names = [f"training/{i}.jpg" for i in range(1, 8)]
    ranked = sorted(names, key=lambda p: hashlib.sha256(("42/" + p).encode()).hexdigest())
    assert manifest["queries"] == ranked[:3]
    paths = "\n".join(ranked[:3]) + "\n"
    assert manifest["queries_sha256"] == hashlib.sha256(paths.encode()).hexdigest()
    assert manifest["train"] == ranked[3:]
    assert manifest["source_count"] == 8
    assert manifest["duplicates_removed"] == 1
    assert manifest["seed"] == 42 and manifest["holdout"] == 3
    assert manifest["content_sha256"] == {
        name: hashlib.sha256((ade / "images" / name).read_bytes()).hexdigest() for name in names
    }
    encoded = json.dumps(manifest)
    assert str(ade) not in encoded
    moved = ade.rename(ade.parent / "other")
    (moved / "images/validation").mkdir()
    (moved / "images/validation/ignore.jpg").write_bytes(b"ignored")
    assert build_manifest(moved, holdout=3) == json.loads(encoded)
    assert build_manifest(moved, holdout=3, seed=11)["queries"] != ranked[:3]
    (moved / "images/training/1.jpg").write_bytes(b"changed")
    updated = build_manifest(moved, holdout=3)
    assert updated["queries"] == ranked[:3]
    assert updated["inventory_sha256"] != manifest["inventory_sha256"]


@pytest.mark.parametrize("excluded", [("3",), ("alias",), ("3", "alias")])
def test_exclusion_removes_all_byte_identical_copies(ade, excluded):
    path = ade.parent / "exclusions.txt"
    lines = [f"training/{name}.jpg" for name in excluded]
    path.write_text("\n".join(lines + ["", "training/1.jpg", "training/1.jpg"]))
    manifest = build_manifest(ade, holdout=2, exclude=path)
    expected = {f"training/{i}.jpg" for i in (2, 4, 5, 6, 7)}
    assert set(manifest["train"] + manifest["queries"]) == expected
    assert set(manifest["content_sha256"]) == expected
    assert len(manifest["queries"]) == 2
    assert manifest["excluded_unique_count"] == 2
    assert str(ade.parent) not in json.dumps(manifest)


def test_bank_then_queries_preserves_transfer_pixels_and_positions(ade):
    manifest = build_manifest(ade, holdout=2)
    dataset = AblationDataset(ade, json.loads(json.dumps(manifest)))
    assert dataset.train_count == 5 and len(dataset) == 7
    assert AblationDataset.__getitem__ is TransferDataset.__getitem__
    # The inherited reader works without a validation directory.
    assert (dataset[5][1] >= 0).all()
    (ade / "images/validation").mkdir()
    (ade / "images/validation/ignored.jpg").touch()
    reference = TransferDataset("ade", ade)
    for i, name in enumerate(manifest["train"] + manifest["queries"]):
        src = reference.items.index(ade / "images" / name)
        torch.testing.assert_close(dataset[i], reference[src], rtol=0, atol=0)
    altered = build_manifest(ade, holdout=4)
    other = AblationDataset(ade, altered)
    for name in altered["queries"][2:]:
        path = ade / "images" / name
        assert torch.equal(dataset[dataset.items.index(path)][2], other[other.items.index(path)][2])


def test_invalid_exclusions_and_empty_splits_fail(ade):
    with pytest.raises(FileNotFoundError):
        build_manifest(ade.parent, holdout=1)
    for n in (0, -1, 7, 8):
        with pytest.raises(ValueError, match="holdout"):
            build_manifest(ade, holdout=n)
    path = ade.parent / "exclusions.txt"
    path.write_text("training/unknown.jpg\n")
    with pytest.raises(ValueError, match="exclusion"):
        build_manifest(ade, holdout=1, exclude=path)
    path.write_text("training/alias.jpg\n")
    with pytest.raises(ValueError, match="bank"):
        build_manifest(ade, holdout=6, exclude=path)


def test_reject_tampered_manifest(ade):
    manifest = build_manifest(ade, holdout=2)
    manifest["queries"][0] = manifest["train"][0]
    with pytest.raises(ValueError, match="Duplicate"):
        AblationDataset(ade, manifest)
    manifest["queries"][0] = "validation/other.jpg"
    with pytest.raises(ValueError, match="relative"):
        AblationDataset(ade, manifest)
