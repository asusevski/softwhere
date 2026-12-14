"""Random-access reader for the verified ImageNet-1K pack."""

import hashlib
import io
import json
import mmap
import operator
import os
from pathlib import Path
import random
import sys

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

if not __package__:  # Also support python lookwhere/imagenet_train.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookwhere.data.augment import new_data_aug_generator
from tools import pack_imagenet as packed


def _transform(split):
    normalize = T.Normalize((.485, .456, .406), (.229, .224, .225))
    if split == "train":
        augment = new_data_aug_generator(simple_random_crop=False, color_jitter=.3, img_size=518)
        return T.Compose([*augment, T.ToTensor(), normalize])
    return T.Compose([T.ToTensor(), T.Resize(518, antialias=True), T.CenterCrop(518), normalize])


def _split_info(manifest, split):
    info = manifest["splits"][split]
    if (manifest["format"] != packed.FORMAT or info["images"] != packed.COUNTS[split]
            or info["classes"] != packed.CLASSES):
        raise ValueError("Incompatible ImageNet pack")
    return info


def _verified_index(root, split, info):
    with (root / (split + ".idx")).open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != info["images"] * packed.RECORD.size:
            raise ValueError("Invalid ImageNet index size")
        index = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    if hashlib.sha256(index).hexdigest() != info["sha256"]:
        index.close()
        raise ValueError("ImageNet index checksum mismatch")
    return index


def validation_overlap(root: Path) -> torch.Tensor:
    """Mark each validation row whose encoded image SHA-256 also occurs in training."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    val = _split_info(manifest, "val")
    with _verified_index(root, "val", val) as index:
        rows = [record[-1] for record in packed.RECORD.iter_unpack(index)]
    # Stream training hashes against the much smaller validation set on each rank.
    with _verified_index(root, "train", _split_info(manifest, "train")) as index:
        seen = set(rows).intersection(record[-1] for record in packed.RECORD.iter_unpack(index))
    mask = torch.tensor([sha in seen for sha in rows], dtype=torch.bool, device="cpu")
    expected = val.get("train_overlap")
    if type(expected) is not int or mask.sum().item() != expected:
        raise ValueError("ImageNet validation overlap count differs from manifest")
    return mask


class ImageNetDataset(Dataset):
    """Return normalized image, ImageNet-1K label and stable split-local row number."""

    def __init__(self, root: Path, split: str, epoch: int = 0, seed: int = 42):
        if split not in packed.COUNTS:
            raise ValueError("Expected train or val")
        self.root, self.split, self.seed = Path(root), split, seed
        manifest = json.loads((self.root / "manifest.json").read_bytes())
        self._info = _split_info(manifest, split)
        self._index = _verified_index(self.root, split, self._info)
        self.size, self.digest, self.shards = self._info["images"], self._info["sha256"], self._info["shards"]
        self._files = {}
        self.transform = _transform(split)
        # The parent changes this between epochs, including with persistent workers.
        self._epoch = torch.empty((), dtype=torch.int64, device="cpu").share_memory_()
        self.set_epoch(epoch)

    def __getstate__(self):
        # Spawned workers reopen the read-only mapping and payloads lazily.
        return {**self.__dict__, "_index": None, "_files": {}}

    @property
    def epoch(self):
        return self._epoch.item()

    def set_epoch(self, epoch: int):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Expected a nonnegative epoch")
        self._epoch.fill_(epoch)

    epoch = epoch.setter(set_epoch)

    def __len__(self):
        return self.size

    def _augment(self, image, row):
        # timm uses Python random, torchvision uses the CPU torch generator.
        key = f"{self.seed}:{self.epoch}:{row}".encode()
        seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest())
        state = random.getstate()
        try:
            with torch.random.fork_rng(devices=[]):
                random.seed(seed)
                torch.default_generator.manual_seed(seed)
                return self.transform(image)
        finally:
            random.setstate(state)

    def __getitem__(self, row):
        row = operator.index(row)
        if not 0 <= row < self.size:
            raise IndexError(row)
        if self._index is None:
            self._index = _verified_index(self.root, self.split, self._info)
        shard, offset, length, label, sha = packed.RECORD.unpack_from(self._index, row * packed.RECORD.size)
        if shard >= self.shards or label >= packed.CLASSES:
            raise ValueError("Invalid ImageNet index entry")
        if shard not in self._files:
            path = self.root / f"{self.split}-{shard:05}" / "data.bin"
            self._files[shard] = path.open("rb", buffering=0)
        # pread has no shared file position, even after a DataLoader fork.
        raw = os.pread(self._files[shard].fileno(), length, offset)
        if len(raw) != length or hashlib.sha256(raw).digest() != sha:
            raise ValueError(f"ImageNet payload checksum mismatch at {self.split} row {row}")
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
        tensor = self._augment(image, row) if self.split == "train" else self.transform(image)
        return tensor.float(), label, row
