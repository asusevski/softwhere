"""Offline contract and parity tests for the frozen-feature inputs."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from lookwhere.softwhere_experiment_utils import image_transform, mask_to_patch_labels
from lookwhere.transfer_data import IMAGENET_REVISION, TransferDataset, _patch_modes


@pytest.mark.parametrize("shape", [(321, 604), (810, 517), (518, 518)])
def test_modes_match_reference(shape):
    raw = np.random.default_rng(7).integers(0, 151, shape, dtype=np.uint8)
    if shape == (518, 518):
        raw[:14, :28] = 150
        raw[:7, :14] = 0
        raw[:7, 14:28] = 13
    mask = Image.fromarray(raw)
    modes = _patch_modes(mask)
    np.testing.assert_array_equal(modes, mask_to_patch_labels(mask))
    if shape == (518, 518):
        assert modes[0, :2].tolist() == [0, 13]


def write_pair(root, split, name, raw):
    for folder in ("images", "annotations"):
        (root / folder / split).mkdir(parents=True, exist_ok=True)
    Image.fromarray(raw).save(root / "annotations" / split / f"{name}.png")
    Image.fromarray(raw).convert("RGB").save(root / "images" / split / f"{name}.jpg")


def test_ade_order_limit_sampling_and_image_alignment(tmp_path):
    raw = np.tile(np.arange(803) % 151, (465, 1)).astype(np.uint8)
    for split in ("training", "validation"):
        for name in ("b", "a"):
            write_pair(tmp_path, split, name, raw if name == "a" else np.full_like(raw, 150))
    full = TransferDataset("ade", tmp_path)
    small = TransferDataset("ade", tmp_path, seed=42, limit=1)
    assert (len(full), full.train_count) == (4, 2)
    assert (len(small), small.train_count) == (2, 1)
    modes = mask_to_patch_labels(Image.fromarray(raw)).ravel()
    with Image.open(tmp_path / "images/training/a.jpg") as rgb:
        expected = image_transform()(rgb)
    for i in (1, 0):
        image, labels, positions = small[i]
        torch.testing.assert_close(image, expected, atol=0, rtol=0)
        assert image.shape == (3, 518, 518) and image.dtype == torch.float32
        assert positions.shape == labels.shape == (10,)
        assert positions.dtype == labels.dtype == torch.long
        assert positions.unique().numel() == 10 and positions.min() >= 0
        assert labels.min() >= 0
        np.testing.assert_array_equal(labels, modes[positions.numpy()] - 1)
        torch.testing.assert_close(full[2 * i], (image, labels, positions))
        assert (full[2 * i + 1][1] == 149).all()
    assert not torch.equal(small[0][2], small[1][2])
    assert not torch.equal(small[0][2], TransferDataset("ade", tmp_path, seed=43)[0][2])


def test_ade_sparse_and_void_masks(tmp_path):
    raw = np.zeros((518, 518), dtype=np.uint8)
    write_pair(tmp_path, "validation", "void", raw)
    raw[:14, :14] = 1
    raw[-14:, -14:] = 150
    write_pair(tmp_path, "training", "sparse", raw)
    ds = TransferDataset("ade", tmp_path)
    _, labels, positions = next(iter(DataLoader(ds, batch_size=2)))
    assert sorted(zip(positions[0, :2].tolist(), labels[0, :2].tolist())) == [(0, 0), (1368, 149)]
    assert (positions[0, 2:] == -1).all() and (labels[0, 2:] == -1).all()
    assert (positions[1] == -1).all() and (labels[1] == -1).all()


def test_hr_multilabel_anonymous_pinned_and_limited(monkeypatch):
    image = Image.new("L", (800, 800), color=90)
    load = Mock(return_value=[
        {"image": image, "img_idx": 404, "labels": [0, 20, 999]},
        {"image": image, "img_idx": 77, "labels": [55]},
    ])
    monkeypatch.setattr("datasets.load_dataset", load)
    ds = TransferDataset("hr", None, limit=1)
    assert IMAGENET_REVISION == "43eb61e9e5a0433c3d0661171ebe95adccbf0dc5"
    load.assert_called_once_with(
        "antofuller/ImageNet-HR", revision=IMAGENET_REVISION, split="test", token=False
    )
    assert len(ds) == 1 and ds.train_count == 0
    with pytest.raises(IndexError):
        ds[1]
    pixels, labels, positions = ds[0]
    torch.testing.assert_close(pixels, image_transform()(image.convert("RGB")))
    assert labels.shape == (1000,) and labels.dtype == torch.bool
    assert labels.nonzero().flatten().tolist() == [0, 20, 999]
    assert positions.shape == (0,) and positions.dtype == torch.long


def test_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match="task"):
        TransferDataset("other", tmp_path)
    with pytest.raises(ValueError, match="limit"):
        TransferDataset("ade", tmp_path, limit=-1)
    with pytest.raises(FileNotFoundError, match="training"):
        TransferDataset("ade", tmp_path)
    with pytest.raises(ValueError, match="raw IDs"):
        _patch_modes(Image.new("L", (518, 518), 255))
