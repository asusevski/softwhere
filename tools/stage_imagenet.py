"""Materialize the gated ILSVRC train/validation snapshot using the current HF login.

Only the training and validation shards are needed. Interrupted transfers can be
restarted. A seal appears only after every LFS hash has been checked.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
import os
from pathlib import Path
import shutil
import time

from huggingface_hub import HfApi, hf_hub_download


DATASET = "ILSVRC/imagenet-1k"
REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
SPLITS = {"validation": 14, "train": 294}
TOTAL = 153_170_724_399


def inventory(api):
    metadata = api.dataset_info(DATASET, revision=REVISION, files_metadata=True, timeout=45)
    table = {entry.rfilename: entry for entry in metadata.siblings}
    rows = []
    for split, count in SPLITS.items():
        for i in range(count):
            name = f"data/{split}-{i:05}-of-{count:05}.parquet"
            item = table[name]
            if item.size <= 0 or not item.lfs or item.lfs.size != item.size or len(bytes.fromhex(item.lfs.sha256)) != 32:
                raise ValueError("Incomplete shard metadata")
            rows.append((name, item.size, item.lfs.sha256))
    if metadata.sha != REVISION or sum(n for _, n, _ in rows) != TOTAL:
        raise ValueError("Unexpected dataset revision or byte count")
    return rows


def materialize(root, rows, workers):
    def checked(p, n, digest):
        if not p.is_file() or p.is_symlink() or p.stat().st_size != n:
            return False
        with p.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == digest

    required = sum(n for name, n, _ in rows if not (root / name).is_file())
    if shutil.disk_usage(root).free < required + 2 * 2**30:
        raise ValueError("Insufficient space for all remaining shards and scratch")

    def fetch(row):
        name, n, digest = row
        p = root / name
        if p.exists():
            if checked(p, n, digest):
                return n
            raise ValueError("Existing shard failed checksum. Preserve it and investigate.")
        for attempt in range(6):
            try:
                hf_hub_download(DATASET, name, revision=REVISION, repo_type="dataset",
                                local_dir=root, token=True, endpoint="https://huggingface.co",
                                etag_timeout=45)
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                print(name, "attempt", attempt + 1, type(exc).__name__, status, flush=True)
                if status in (401, 403, 404) or attempt == 5:
                    raise RuntimeError("Check dataset permissions or transfer status") from None
                time.sleep(2 ** attempt)
                continue
            if not checked(p, n, digest):
                raise ValueError("Shard failed checksum")
            return n

    started = time.monotonic()
    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in enumerate(pool.map(fetch, rows), 1):
            total += n
            if i in (1, 14, len(rows)) or i % 10 == 0:
                print(f"Verified {i}/{len(rows)} shards, {total} bytes in {time.monotonic()-started:.1f}s", flush=True)
    manifest = "".join(f"{digest}  {name}\n" for name, _, digest in rows)
    with (root / "files.sha256.tmp").open("w", encoding="ascii") as f:
        f.write(manifest)
    (root / "files.sha256.tmp").replace(root / "files.sha256")
    print("Manifest", hashlib.sha256(manifest.encode()).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    root = args.root
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("Use an owner-only staging directory")
    rows = inventory(HfApi(token=True, endpoint="https://huggingface.co"))
    materialize(root, rows, args.workers)


if __name__ == "__main__":
    main()
