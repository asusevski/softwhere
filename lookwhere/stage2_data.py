"""Deterministic Imagenette inputs for the stage-two curriculum pilot."""

import hashlib
import math
from itertools import cycle, islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.datasets import ImageFolder

if __package__:
    from .image_transport import bf16_transform
    from .softwhere_experiment_utils import DEFAULT_HIGH_RES, image_transform
else:
    from image_transport import bf16_transform
    from softwhere_experiment_utils import DEFAULT_HIGH_RES, image_transform


def training_batch_bytes(mode, batch_size):
    """Per-rank normalized image payload, excluding labels and host metadata."""
    if mode not in ("fp32", "bf16"):
        raise ValueError("Training transport must be fp32 or bf16")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    dtype = torch.bfloat16 if mode == "bf16" else torch.float32
    return batch_size * 3 * DEFAULT_HIGH_RES**2 * dtype.itemsize


class _TrainSampler(DistributedSampler):
    """Keep all shuffled rows and fill full batches without sharing images across ranks."""

    def __init__(self, dataset, *, batch_size, **kwargs):
        super().__init__(dataset, **kwargs)
        if len(dataset) < self.num_replicas:
            raise ValueError("Training needs at least one image per rank")
        self.size = math.ceil(self.num_samples / batch_size) * batch_size

    def __len__(self):
        return self.size

    def __iter__(self):
        # Remove DistributedSampler's cross-rank padding, then cycle our own prefix.
        valid = len(range(self.rank, len(self.dataset), self.num_replicas))
        local = islice(super().__iter__(), valid)
        return islice(cycle(local), self.size)


class _IndexedFolder(ImageFolder):
    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        return image, target, index


def _digest(root, dataset):
    """Hash ImageFolder order as UTF-8 root-relative POSIX path, tab, label, LF."""
    digest = hashlib.sha256()
    for path, label in dataset.samples:
        name = Path(path).relative_to(root).as_posix()
        digest.update(f"{name}\t{label}\n".encode("utf-8"))
    return digest.hexdigest()


def make_loaders(root, *, rank, world_size, batch_size, workers, seed, pin_memory=False, transport="fp32"):
    """Use transfer crops for both splits. Call train.sampler.set_epoch before each pass.

    Only training may round the normalized FP32 crop to BF16 in the loader.
    Validation pads to equal rank lengths only. Deduplicate its original image
    indices across ranks before reporting metrics. Counts exclude all padding.
    """
    training_batch_bytes(transport, batch_size)
    root = Path(root)
    train_transform = bf16_transform() if transport == "bf16" else image_transform()
    try:
        train = ImageFolder(root / "train", transform=train_transform)
        val = _IndexedFolder(root / "val", transform=image_transform())
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing or empty Imagenette split or class: {exc}") from exc
    if train.class_to_idx != val.class_to_idx:
        raise ValueError("Imagenette train and val must have identical class names")

    dist = dict(rank=rank, num_replicas=world_size, seed=seed)
    train_sampler = _TrainSampler(train, batch_size=batch_size, shuffle=True, **dist)
    val_sampler = DistributedSampler(val, shuffle=False, **dist)

    def loader(dataset, sampler):
        return DataLoader(
            dataset, sampler=sampler, batch_size=batch_size, num_workers=workers,
            pin_memory=pin_memory, prefetch_factor=1 if workers else None,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        )

    info = {
        "train_count": len(train), "val_count": len(val), "classes": train.classes,
        "train_sha256": _digest(root, train), "val_sha256": _digest(root, val),
    }
    return loader(train, train_sampler), loader(val, val_sampler), info
