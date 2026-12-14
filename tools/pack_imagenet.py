"""Pack the sealed ILSVRC Parquet snapshot into private, random-access image shards."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import warnings

if __package__:
    from .imagenet_schedule import CLASSES, TRAIN_IMAGES, VAL_IMAGES
else:
    from imagenet_schedule import CLASSES, TRAIN_IMAGES, VAL_IMAGES


# Shard number, byte offset, encoded length, classifier ID and encoded SHA-256.
RECORD = struct.Struct("<HQIH32s")
FORMAT = "imagenet-encoded-v1"
COUNTS = {"train": TRAIN_IMAGES, "val": VAL_IMAGES}
_RAM_ROOT = Path("/dev/shm")


class PackError(ValueError):
    """Public errors must contain no private filenames or image content."""


def _require(ok, message):
    if not ok:
        raise PackError(message)


def _digest(path):
    _require(path.is_file() and not path.is_symlink(), "Expected a regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sources(source):
    # Share the exact revision and layout, without calling the downloader.
    if __package__:
        from .stage_imagenet import REVISION, SPLITS, TOTAL
    else:
        from stage_imagenet import REVISION, SPLITS, TOTAL

    seal = source / "files.sha256"
    _require(not seal.is_symlink() and not (source / "data").is_symlink(), "Linked input")
    raw = seal.read_bytes()
    lines = raw.decode("ascii").splitlines()
    _require(len(lines) == sum(SPLITS.values()), "Incomplete source manifest")
    jobs = []
    for split, count in SPLITS.items():
        for i in range(count):
            name = f"data/{split}-{i:05}-of-{count:05}.parquet"
            sha, _, path = lines[len(jobs)].partition("  ")
            _require(path == name and re.fullmatch("[a-f0-9]{64}", sha), "Unexpected source manifest")
            src = source / name
            _require(src.is_file() and not src.is_symlink(), "Missing or linked source shard")
            jobs.append(("val" if split == "validation" else split, i, src, sha))
    _require(sum(src.stat().st_size for _, _, src, _ in jobs) == TOTAL, "Wrong source size")
    _require(set((source / "data").glob("*.parquet")) == {job[2] for job in jobs}, "Unexpected shard set")
    return REVISION, hashlib.sha256(raw).hexdigest(), jobs


def _encode(src, data, index, number):
    from PIL import Image
    import pyarrow.parquet as pq

    payload = hashlib.sha256()
    offset = 0
    with pq.ParquetFile(src) as table, data.open("wb") as dst, index.open("wb") as idx:
        for batch in table.iter_batches(batch_size=32, columns=["image.bytes", "label"], use_threads=False):
            images = batch.column("image")
            labels = batch.column("label")
            _require(not images.null_count and not labels.null_count, "Null image or label")
            for item, target in zip(images.field("bytes"), labels, strict=True):
                label = target.as_py()
                encoded = item.as_py()
                _require(type(label) is int and 0 <= label < CLASSES, "Invalid classifier ID")
                _require(isinstance(encoded, bytes) and encoded, "Missing image bytes")
                with Image.open(io.BytesIO(encoded)) as image:
                    image.convert("RGB")  # Fully decode once before publishing this shard.
                dst.write(encoded)
                payload.update(encoded)
                idx.write(RECORD.pack(number, offset, len(encoded), label, hashlib.sha256(encoded).digest()))
                offset += len(encoded)
        _require(offset and idx.tell() == table.metadata.num_rows * RECORD.size, "Incomplete shard")
    return payload.hexdigest()


def _one(output, split, number, src, expected):
    directory = output / f"{split}-{number:05}"
    original = src.stat()
    _require(_digest(src) == expected, "Source checksum mismatch")
    if directory.exists():
        _require(not directory.is_symlink(), "Linked shard")
        seal = json.loads((directory / "receipt.json").read_bytes())
        _require(seal == dict(format=FORMAT, source=expected, data=_digest(directory / "data.bin"),
                              index=_digest(directory / "index.bin")), "Packed shard checksum mismatch")
        return
    # Only the uncommitted work directory may be reused after interruption.
    partial = output / f".{directory.name}.partial"
    partial.mkdir(mode=0o700, exist_ok=True)
    _require(not partial.is_symlink() and all(
        p.name in {"data.bin", "index.bin", "receipt.json"} and not p.is_symlink()
        and p.is_file() and p.stat().st_nlink == 1 for p in partial.iterdir()), "Unexpected partial shard")
    index = partial / "index.bin"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        data_hash = _encode(src, partial / "data.bin", index, number)
    current = src.stat()
    _require(os.path.samestat(original, current) and original.st_mtime_ns == current.st_mtime_ns,
             "Source changed during conversion")
    receipt = dict(format=FORMAT, source=expected, data=data_hash, index=_digest(index))
    (partial / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    partial.rename(directory)


def _publish(path, content):
    if path.exists():
        _require(not path.is_symlink() and path.read_bytes() == content, "Existing output differs")
        return
    tmp = path.with_suffix(".tmp")
    _require(not tmp.is_symlink() and (not tmp.exists() or (tmp.is_file() and tmp.stat().st_nlink == 1)),
             "Unexpected temporary file")
    tmp.write_bytes(content)
    tmp.replace(path)


def _summarize(output, split, count, train_hashes):
    labels = [0] * CLASSES
    seen = train_hashes if split == "train" else set()
    overlap = size = 0
    index = bytearray()
    for i in range(count):
        directory = output / f"{split}-{i:05}"
        chunk = (directory / "index.bin").read_bytes()
        end = 0
        for shard, offset, length, label, sha in RECORD.iter_unpack(chunk):
            _require(shard == i and offset == end and length and label < CLASSES, "Invalid index")
            end += length
            labels[label] += 1
            if split == "val":
                overlap += sha in train_hashes
            seen.add(sha)
        _require(end and end == (directory / "data.bin").stat().st_size, "Invalid payload length")
        size += end
        index.extend(chunk)
    total = sum(labels)
    _require(total == COUNTS[split] and min(labels) > 0, "Incomplete split or class coverage")
    if split == "val":
        _require(all(n == 50 for n in labels), "Expected 50 validation images per class")
    _publish(output / (split + ".idx"), index)
    info = dict(images=total, classes=CLASSES, shards=count, bytes=size, duplicate_content=total - len(seen),
                sha256=hashlib.sha256(index).hexdigest())
    if split == "val":
        info["train_overlap"] = overlap
    return info


def _private(path):
    st = path.stat()
    _require(path.is_dir() and not path.is_symlink() and st.st_uid == os.getuid() and not st.st_mode & 0o077,
             "Use owner-only directories")


def pack(source: Path, output: Path, workers: int = 16) -> dict:
    _require(workers > 0, "Expected positive worker count")
    _private(source)
    _require(not output.resolve().is_relative_to(source.resolve())
             and not source.resolve().is_relative_to(output.resolve()), "Use separate source and output roots")
    revision, source_hash, jobs = _sources(source)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private(output)
    lock = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "manifest.json"
        if manifest.exists():
            _require(not manifest.is_symlink() and json.loads(manifest.read_bytes())["source_sha256"] == source_hash,
                     "Existing pack uses a different source")
        needed = sum(src.stat().st_size for split, i, src, _ in jobs
                     if not (output / f"{split}-{i:05}").exists())
        _require(not needed or shutil.disk_usage(output).free >= needed + 2 * 2**30, "Insufficient packing space")
        # Start clean interpreters rather than forking an active Arrow thread pool.
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_one, output, *job) for job in jobs]
            try:
                for n, result in enumerate(as_completed(futures), 1):
                    result.result()
                    if n % 10 == 0 or n == len(jobs):
                        print(f"Verified {n}/{len(jobs)} shards", file=sys.stderr, flush=True)
            finally:
                for f in futures:
                    f.cancel()
        train_hashes = set()
        splits = {s: _summarize(output, s, sum(job[0] == s for job in jobs), train_hashes)
                  for s in ("train", "val")}
        _require(_digest(source / "files.sha256") == source_hash, "Source manifest changed during conversion")
        report = dict(format=FORMAT, revision=revision, source_sha256=source_hash, splits=splits)
        _publish(manifest, (json.dumps(report, sort_keys=True) + "\n").encode())
        return report
    finally:
        os.close(lock)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    try:
        _require(all(p.resolve().is_relative_to(_RAM_ROOT) for p in (args.source, args.output)),
                 "Use private RAM staging for this snapshot")
        result = pack(args.source, args.output, args.workers)
    except PackError as exc:
        parser.exit(2, f"Packing failed: {exc}\n")
    except Exception as exc:
        parser.exit(2, f"Packing failed ({type(exc).__name__})\n")
    print(json.dumps({s: info["sha256"] for s, info in result["splits"].items()}, sort_keys=True))


if __name__ == "__main__":
    main()
