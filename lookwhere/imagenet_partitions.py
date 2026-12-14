"""Private PR41 row manifests. Only training rows are ever returned for scoring."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from tools import pack_imagenet as packed


# Bind the partition to the exact ordered PR40 index, including labels and encoded hashes.
_PINS = {
    "train": "fed3dbff016200c4d6a9a1f76469dfc90ea44322b8bb12136f9902a61738a245",
    "val": "d17756897a44bca8034bd6ddac3e03243698cfd5a187841683206a979bb3582e",
}
_RECORD = np.dtype([("shard", "<u2"), ("offset", "<u8"), ("size", "<u4"), ("label", "<u2"), ("sha", "V32")])
_SPLITS = ("train", "tune", "confirm")
_SEED, _PER_CLASS = 42, 5
_PR40_PREFIX = (16_000 + 116) * 64  # Committed updates plus conservative replay margin.


def _check_prefix(exclude_first, size):
    minimum = _PR40_PREFIX if size == packed.TRAIN_IMAGES else 0
    if type(exclude_first) is not int or not minimum <= exclude_first < size:
        raise ValueError(f"Expected a PR40 prefix of at least {minimum} global training rows")


def _index(root, info, split):
    path = root / f"{split}.idx"
    if (path.is_symlink() or info["images"] != packed.COUNTS[split] or info["classes"] != packed.CLASSES
            or info["sha256"] != _PINS[split] or path.stat().st_size != info["images"] * packed.RECORD.size):
        raise ValueError("Unexpected ImageNet index metadata")
    data = np.memmap(path, mode="r", dtype=_RECORD)
    if hashlib.sha256(data).hexdigest() != _PINS[split] or data["label"].max() >= packed.CLASSES:
        raise ValueError("ImageNet index hash or label mismatch")
    return data


def _partition(train, validation, exclude_first):
    """Exclude repeated byte groups entirely. Only holdouts must be unseen by PR40."""
    import torch

    _check_prefix(exclude_first, len(train))
    rng = torch.Generator(device="cpu").manual_seed(_SEED)
    order = torch.randperm(len(train), generator=rng, device="cpu").numpy()
    _, first, counts = np.unique(train["sha"], return_index=True, return_counts=True)
    clean = np.zeros(len(train), dtype=bool)
    clean[first[counts == 1]] = True
    duplicate_rows = int((~clean).sum())
    overlap = np.isin(train["sha"], validation["sha"])
    clean &= ~overlap

    tail = order[exclude_first:]
    candidates = tail[clean[tail]]
    labels = train["label"][candidates]
    sizes = np.bincount(labels, minlength=packed.CLASSES)
    if sizes.min() < 2 * _PER_CLASS:
        raise ValueError("Insufficient unseen unique training examples in at least one class")
    # Stable grouping preserves the seed-42 permutation within each class.
    start = sizes.cumsum() - sizes
    held = candidates[labels.argsort(kind="stable")[start[:, None] + np.arange(2 * _PER_CLASS)]]
    group = np.where(clean, 0, -1)
    group[held[:, :_PER_CLASS]] = 1
    group[held[:, _PER_CLASS:]] = 2
    assignment = group[order]
    rows = {name: order[assignment == i] for i, name in enumerate(_SPLITS)}
    return rows, dict(duplicate_rows=duplicate_rows, validation_overlap_rows=int(overlap.sum()))


def build(data, output, exclude_first):
    """Seal a private directory atomically, allowing only identical retries."""
    data, output = Path(data), Path(output)
    pack = json.loads((data / "manifest.json").read_bytes())
    if pack["format"] != packed.FORMAT:
        raise ValueError("Incompatible ImageNet pack")
    train, val = (_index(data, pack["splits"][split], split) for split in ("train", "val"))
    rows, audit = _partition(train, val, exclude_first)
    meta = dict(version=1, seed=_SEED, per_class=_PER_CLASS, exclude_first=exclude_first,
                index_sha256=_PINS, **audit, splits={})
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".partition-") as temporary:
        tmp = Path(temporary)
        for name, ids in rows.items():
            path = tmp / f"{name}.npy"
            np.save(path, ids, allow_pickle=False)
            path.chmod(0o600)
            meta["splits"][name] = dict(count=len(ids), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        seal = tmp / "manifest.json"
        seal.write_text(json.dumps(meta, sort_keys=True) + "\n")
        seal.chmod(0o600)
        if output.is_symlink():
            raise ValueError("Linked partition directory")
        if output.exists() and any(output.iterdir()):
            if metadata(output) != meta:
                raise ValueError("Existing partition differs")
            for split in _SPLITS:
                rows_for(output, split)
        else:
            tmp.rename(output)
    return meta


def metadata(manifest):
    directory = Path(manifest)
    path = directory / "manifest.json"
    st = directory.stat()
    if directory.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077 or path.is_symlink():
        raise ValueError("Expected a private partition directory")
    info = json.loads(path.read_bytes())
    _check_prefix(info["exclude_first"], packed.COUNTS["train"])
    if (info["version"] != 1 or info["index_sha256"] != _PINS or info["seed"] != _SEED
            or info["per_class"] != _PER_CLASS or set(info["splits"]) != set(_SPLITS)):
        raise ValueError("Unexpected partition manifest")
    return info


def rows_for(manifest, split):
    """Return the sealed one-dimensional int64 global training row IDs in trial order."""
    if split not in _SPLITS:
        raise ValueError("Expected train, tune or confirm")
    entry = metadata(manifest)["splits"][split]
    path = Path(manifest) / f"{split}.npy"
    raw = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("Partition SHA-256 mismatch")
    ids = np.load(io.BytesIO(raw), allow_pickle=False)
    if (ids.dtype != np.int64 or ids.shape != (entry["count"],) or not len(ids)
            or ids.min() < 0 or ids.max() >= packed.COUNTS["train"]
            or (split != "train" and len(ids) != packed.CLASSES * _PER_CLASS)):
        raise ValueError("Invalid partition rows")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-first", type=int, required=True, help="Global rows, including possible replay")
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.data, args.output, args.exclude_first), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error) if isinstance(error, ValueError) else "Cannot verify private inputs")


if __name__ == "__main__":
    main()
