"""CPU checks for the matched Imagenette training and validation draws."""

import hashlib
import json

import pytest
import torch
from PIL import Image
from torch.utils.data import DistributedSampler

from lookwhere.softwhere_experiment_utils import image_transform
from lookwhere.stage2_data import _TrainSampler, make_loaders


@pytest.fixture
def root(tmp_path):
    for split, count in (("train", 9), ("val", 5)):
        for i in reversed(range(count)):
            folder = tmp_path / split / ("z" if i % 2 else "a")
            folder.mkdir(parents=True, exist_ok=True)
            image = Image.new("L", (19, 27), 20 * i)
            image.putpixel((7, 11), 255)
            image.save(folder / f"{i}.png")
    return tmp_path


def loaders(root, **kwargs):
    opts = dict(rank=0, world_size=1, batch_size=2, workers=0, seed=42)
    return make_loaders(root, **{**opts, **kwargs})


def test_manifest_order_classes_and_portability(root):
    def expected(split, count):
        rows = "".join(f"{split}/{name}/{i}.png\t{label}\n"
                       for label, name in enumerate(("a", "z"))
                       for i in range(label, count, 2))
        return hashlib.sha256(rows.encode()).hexdigest()

    train, val, info = loaders(root, pin_memory=True)
    assert train.pin_memory and val.pin_memory
    assert json.loads(json.dumps(info)) == {
        "classes": ["a", "z"], "train_count": 9, "val_count": 5,
        "train_sha256": expected("train", 9), "val_sha256": expected("val", 5),
    }
    moved = root / "moved"
    moved.mkdir()
    for split in ("train", "val"):
        (root / split).rename(moved / split)
    assert loaders(moved, rank=1, world_size=2, seed=17)[2] == info


@pytest.mark.parametrize("size,world,batch", [(9, 1, 2), (9, 4, 2), (8, 2, 2), (9469, 4, 16)])
def test_epochs_cover_disjoint_shards_with_only_local_padding(size, world, batch):
    data = range(size)
    for epoch in range(3):
        order = torch.randperm(size, generator=torch.Generator().manual_seed(42 + epoch)).tolist()
        seen = set()
        for rank in range(world):
            sampler = _TrainSampler(data, num_replicas=world, rank=rank, batch_size=batch, seed=42)
            sampler.set_epoch(epoch)
            ids = list(sampler)
            assert len(ids) == len(sampler) == ((size + world * batch - 1) // (world * batch)) * batch
            shard = order[rank::world]
            assert ids == [shard[i % len(shard)] for i in range(len(ids))]
            assert seen.isdisjoint(ids)
            seen.update(ids)
        assert seen == set(data)


def test_loader_transform_seed_and_worker_independence(root):
    single, _, _ = loaders(root)
    multi, _, _ = loaders(root, workers=1)
    other, _, _ = loaders(root, seed=17)
    assert isinstance(single.sampler, DistributedSampler)
    assert list(single.sampler) != list(other.sampler)
    single.sampler.set_epoch(2)
    multi.sampler.set_epoch(2)
    assert list(single.sampler) == list(multi.sampler)
    rng = torch.random.get_rng_state()
    for ids, batch, repeat in zip(single.batch_sampler, single, multi, strict=True):
        images, targets = batch
        torch.testing.assert_close(batch, repeat, atol=0, rtol=0)
        assert images.shape == (2, 3, 518, 518) and images.dtype == torch.float32
        assert targets.dtype == torch.long
        for i, index in enumerate(ids):
            path, label = single.dataset.samples[index]
            with Image.open(path) as image:
                assert torch.equal(images[i], image_transform()(image.convert("RGB")))
            assert targets[i] == label
    assert torch.equal(rng, torch.random.get_rng_state())


def test_val_preserves_original_ids_and_partial_batches(root):
    rows = []
    for rank in range(2):
        train, val, _ = loaders(root, rank=rank, world_size=2)
        assert isinstance(train.sampler, DistributedSampler)
        assert isinstance(val.sampler, DistributedSampler)
        val.sampler.set_epoch(2)
        assert len(val) == 2
        for images, targets, indices in val:
            assert targets.dtype == indices.dtype == torch.long
            for image, target, index in zip(images, targets, indices.tolist(), strict=True):
                path, label = val.dataset.samples[index]
                assert target == label
                with Image.open(path) as original:
                    assert torch.equal(image, image_transform()(original.convert("RGB")))
                rows.append(index)
    assert rows == [0, 2, 4, 1, 3, 0]
    assert sorted(set(rows)) == list(range(5))


def test_bad_splits_and_impossible_batches(root):
    with pytest.raises(ValueError, match="batch_size"):
        loaders(root, batch_size=0)
    with pytest.raises(ValueError, match="one image per rank"):
        loaders(root, world_size=10)
    (root / "val" / "a").rename(root / "val" / "b")
    with pytest.raises(ValueError, match="class names"):
        loaders(root)


@pytest.mark.parametrize("split", ["train", "val"])
def test_reject_empty_split(root, split):
    for path in (root / split).glob("*/*.png"):
        path.unlink()
    with pytest.raises(FileNotFoundError, match="empty"):
        loaders(root)
