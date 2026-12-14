"""Deterministic Imagenette rows for the 1,000-way LookThere classifier."""

from hashlib import sha256
from pathlib import Path
import struct

import torch
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import pil_loader

if __package__:
    from .lookthere_eval import transform
else:
    from lookthere_eval import transform


# Zero-based positions in the ImageNet-1K synset list, not local folder indices.
_TARGETS = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
    "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701,
}
_SIZES = {"train": 9469, "val": 3925}


class _Imagenette(ImageFolder):
    def find_classes(self, directory):
        classes, _ = super().find_classes(directory)
        if classes != sorted(_TARGETS):
            raise ValueError("Expected exactly the ten Imagenette WNIDs")
        return classes, _TARGETS.copy()

    def __getitem__(self, row):
        image, label = super().__getitem__(row)
        return image, label, row


def imagenette(root: Path, split: str) -> _Imagenette:
    """Load a full split with PR36 preprocessing and a location-independent SHA-256."""
    if split not in _SIZES:
        raise ValueError("Expected train or val")
    dataset = _Imagenette(root / split, loader=pil_loader, transform=transform())
    if len(dataset) != _SIZES[split]:
        raise ValueError(f"Expected {_SIZES[split]} Imagenette {split} images, got {len(dataset)}")

    digest = sha256()
    for row, (filename, label) in enumerate(dataset.samples):
        path = Path(filename)
        name = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        # Big-endian row, ImageNet target, path byte count and raw image byte count.
        digest.update(struct.pack(">IIIQ", row, label, len(name), len(data)))
        digest.update(name)
        digest.update(data)
    dataset.digest = digest.hexdigest()
    return dataset


def epoch_order(seed: int = 42) -> torch.Tensor:
    """Global row order before padding and sharding."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(_SIZES["train"], generator=rng, dtype=torch.int64, device="cpu")


def epoch_indices(rank: int, seed: int = 42) -> tuple[list[int], list[bool]]:
    """Slice each 64-image step across four ranks. Mask the three repeated tail rows."""
    if type(rank) is not int or not 0 <= rank < 4:
        raise ValueError("Expected rank 0 through 3")
    order = epoch_order(seed)
    n = order.numel()
    slots = torch.arange(n + (-n % 64), device="cpu").reshape(-1, 4, 16)[:, rank].flatten()
    return order[slots.clamp_max(n - 1)].tolist(), (slots < n).tolist()
