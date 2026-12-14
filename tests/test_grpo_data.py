"""Offline checks of Imagenette class IDs, input identity and full-epoch ownership."""

from hashlib import sha256
from pathlib import Path
import shutil

from PIL import Image
import pytest
from timm.data import ImageNetInfo
import torch
from torchvision.datasets import Imagenette

from lookwhere import grpo_data as data
from lookwhere.lookthere_eval import transform


WNIDS = sorted(Imagenette._WNID_TO_CLASS)


def make_split(root, split):
    for i, wnid in enumerate(reversed(WNIDS)):
        folder = root / split / wnid
        folder.mkdir(parents=True)
        Image.new("RGB", (17, 12), (i, 90, 180)).save(folder / "z.JPEG")
    Image.new("L", (20, 18), 32).save(root / split / WNIDS[0] / "a.JPEG")


@pytest.mark.parametrize("split,size", [("train", 9469), ("val", 3925)])
def test_split_mapping_and_preprocessing(tmp_path, monkeypatch, split, size):
    make_split(tmp_path, split)
    with pytest.raises(ValueError, match=str(size)):
        data.imagenette(tmp_path, split)
    monkeypatch.setitem(data._SIZES, split, 11)
    dataset = data.imagenette(tmp_path, split)
    synsets = ImageNetInfo("imagenet-1k").label_names()
    mapping = {name: synsets.index(name) for name in WNIDS}
    assert dataset.class_to_idx == mapping
    assert dataset.targets == [0, *mapping.values()]
    assert [Path(p) for p, _ in dataset.samples] == sorted((tmp_path / split).glob("*/*.JPEG"))
    with Image.open(dataset.samples[0][0]) as image:
        expected = transform()(image.convert("RGB"))
    actual, target, row = dataset[0]
    assert (target, row) == (0, 0) and dataset[10][1:] == (701, 10)
    assert actual.shape == (3, 518, 518) and actual.dtype == torch.float32
    assert torch.equal(actual, expected) and torch.equal(actual, dataset[0][0])


def test_digest_binds_relative_path_order_target_and_bytes(tmp_path, monkeypatch):
    root = tmp_path / "one"
    make_split(root, "train")
    monkeypatch.setitem(data._SIZES, "train", 11)
    dataset = data.imagenette(root, "train")
    expected = sha256()
    for row, (path, label) in enumerate(dataset.samples):
        name = Path(path).relative_to(root).as_posix().encode()
        raw = Path(path).read_bytes()
        expected.update(row.to_bytes(4) + label.to_bytes(4) + len(name).to_bytes(4)
                        + len(raw).to_bytes(8) + name + raw)
    assert dataset.digest == expected.hexdigest()
    copy = shutil.copytree(root, tmp_path / "two")
    assert data.imagenette(copy, "train").digest == dataset.digest
    path = copy / "train" / WNIDS[0] / "a.JPEG"
    moved = path.rename(path.with_name("b.JPEG"))
    assert data.imagenette(copy, "train").digest != dataset.digest
    moved.rename(path)
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert data.imagenette(copy, "train").digest != dataset.digest


def test_unknown_split_or_substituted_class(tmp_path):
    with pytest.raises(ValueError, match="train or val"):
        data.imagenette(tmp_path, "test")
    make_split(tmp_path, "val")
    (tmp_path / "val" / WNIDS[1]).rename(tmp_path / "val/n00000000")
    with pytest.raises(ValueError, match="WNIDs"):
        data.imagenette(tmp_path, "val")


def test_epoch_reconstructs_the_exact_permutation_and_masked_tail():
    state = torch.random.get_rng_state()
    shards = [data.epoch_indices(r) for r in range(4)]
    assert torch.equal(torch.random.get_rng_state(), state)
    assert all(len(ids) == len(mask) == 2368 for ids, mask in shards)
    assert all(type(v) is bool for _, mask in shards for v in mask)
    assert all(type(i) is int for ids, _ in shards for i in ids)
    ids, valid = [torch.tensor(parts).reshape(4, 148, 16).transpose(0, 1).flatten()
                  for parts in zip(*shards, strict=True)]
    expected = torch.randperm(9469, generator=torch.Generator(device="cpu").manual_seed(42))
    assert torch.equal(ids[valid], expected)
    assert ids[~valid].tolist() == [expected[-1].item()] * 3
    assert valid.tolist() == [True] * 9469 + [False] * 3
    assert data.epoch_indices(3) == shards[3]


@pytest.mark.parametrize("rank", [-1, 4, True, 1.0])
def test_rank_guard(rank):
    with pytest.raises(ValueError, match="rank"):
        data.epoch_indices(rank)
