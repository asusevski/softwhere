"""CPU inputs for frozen LookWhere image and patch kNN evaluation."""

from hashlib import blake2b
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

if __package__:
    from .softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE, image_transform
else:  # Entry points launched from lookwhere/
    from softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE, image_transform


IMAGENET_REVISION = "43eb61e9e5a0433c3d0661171ebe95adccbf0dc5"
_GRID = DEFAULT_HIGH_RES // PATCH_SIZE
_RAW_IDS = 151  # ADEChallengeData2016 uses 0 for void and 1..150 for classes.
_PATCHES = 10
_OFFSETS = np.arange(_GRID**2, dtype=np.intp).reshape(_GRID, 1, _GRID, 1) * _RAW_IDS


def _patch_modes(mask: Image.Image) -> np.ndarray:
    """Vectorized mask_to_patch_labels, including void votes and lowest-ID ties."""
    resized = transforms.functional.resize(
        mask, DEFAULT_HIGH_RES, interpolation=transforms.InterpolationMode.NEAREST
    )
    raw = np.asarray(transforms.functional.center_crop(resized, DEFAULT_HIGH_RES))
    if raw.ndim != 2 or raw.min() < 0 or raw.max() >= _RAW_IDS:
        raise ValueError("Expected a single-channel ADE mask with raw IDs 0..150")
    # Give each patch its own consecutive histogram bins in one bincount.
    bins = raw.reshape(_GRID, PATCH_SIZE, _GRID, PATCH_SIZE) + _OFFSETS
    counts = np.bincount(bins.ravel(), minlength=_GRID**2 * _RAW_IDS)
    return counts.reshape(_GRID, _GRID, _RAW_IDS).argmax(axis=-1)


def _sample_patches(modes: np.ndarray, seed: int, image_id: str):
    """Uniform draw without replacement keyed by split/name, independent of workers."""
    key = blake2b(f"{seed}:{image_id}".encode(), digest_size=16).digest()
    rng = np.random.default_rng(int.from_bytes(key, "little"))
    valid = np.flatnonzero(modes > 0)
    count = min(_PATCHES, len(valid))
    positions = np.full(_PATCHES, -1, dtype=np.int64)
    labels = np.full_like(positions, -1)
    if count:
        chosen = rng.choice(valid, size=count, replace=False)
        positions[:count] = chosen
        labels[:count] = modes.ravel()[chosen] - 1
    return torch.from_numpy(labels), torch.from_numpy(positions)


class TransferDataset(Dataset):
    """Return (normalized RGB [3,518,518], labels, flat patch positions).

    HR keeps the pinned test split's order. Each row represents one unique
    image, with all its zero-based labels in a bool[1000] and no positions.
    ADE takes the ADEChallengeData2016 directory. Sorted training images come
    first, then sorted validation images. A positive limit caps each split.

    For ADE we assume aligned image/mask pairs and sample from the entire
    37x37 grid after center cropping, independently of the selector. A raw
    mode of zero disqualifies the patch. Both long[10] outputs use -1 for
    missing slots. Filter those slots before indexing the row-major grid.
    """

    def __init__(self, task, ade_root, seed=42, limit=None):
        if task not in ("hr", "ade"):
            raise ValueError("task must be 'hr' or 'ade'")
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        self.task = task
        self.seed = seed
        self.transform = image_transform()
        self.train_count = 0
        if task == "hr":
            from datasets import load_dataset

            self.hr = load_dataset(
                "antofuller/ImageNet-HR", revision=IMAGENET_REVISION, split="test", token=False
            )
            self.items = range(len(self.hr))[:limit]
        else:
            self.root = Path(ade_root)
            self.items = []
            for split in ("training", "validation"):
                directory = self.root / "images" / split
                paths = sorted(directory.glob("*.jpg"))[:limit]
                if not paths:
                    raise FileNotFoundError(f"No ADE images in {directory}")
                self.items.extend(paths)
                if split == "training":
                    self.train_count = len(paths)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        if self.task == "hr":
            row = self.hr[item]
            ids = row["labels"]
            if not len(ids) or min(ids) < 0 or max(ids) >= 1000:
                raise ValueError(f"Invalid ImageNet-HR labels at row {item}: {ids}")
            labels = torch.zeros(1000, dtype=torch.bool)
            labels[ids] = True
            image = self.transform(row["image"].convert("RGB"))
            return image, labels, torch.empty(0, dtype=torch.long)

        relative = item.relative_to(self.root / "images")
        mask_path = self.root / "annotations" / relative.with_suffix(".png")
        with Image.open(item) as rgb, Image.open(mask_path) as mask:
            if rgb.size != mask.size:
                raise ValueError(f"Image and mask sizes differ for {relative}")
            image = self.transform(rgb.convert("RGB"))
            modes = _patch_modes(mask)
        labels, positions = _sample_patches(modes, self.seed, relative.as_posix())
        return image, labels, positions
