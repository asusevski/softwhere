"""Read-only audit of staged ImageNet-1K ImageFolder data, independent of accelerator drivers."""

import hashlib
from importlib import metadata
import os
from pathlib import Path
import stat
import struct
import warnings

from .imagenet_schedule import CLASSES, TRAIN_IMAGES, VAL_IMAGES


LABEL_SHA256 = "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15"
_EXPECTED = {"train": TRAIN_IMAGES, "val": VAL_IMAGES}
_VAL_PER_CLASS = 50
# torchvision.datasets.folder.IMG_EXTENSIONS, without importing torch or torchvision.
_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")
# Use raster decoders only. An ImageFolder suffix need not match the actual encoding.
_FORMATS = ("JPEG", "PNG", "PPM", "BMP", "TIFF", "WEBP", "GIF")


def _labels() -> tuple[str, ...]:
    path = metadata.distribution("timm").locate_file("timm/data/_info/imagenet_synsets.txt")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LABEL_SHA256:
        raise ValueError("label_sha256")
    labels = tuple(raw.decode("ascii").splitlines())
    if len(labels) != CLASSES or tuple(sorted(set(labels))) != labels:
        raise ValueError("label_order")
    return labels


def _images(folder, directories, issues):
    """Traverse each class in deterministic order without following links."""
    pending = [folder]
    while pending:
        path = pending.pop()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            issues.add("symlink")
        elif stat.S_ISDIR(info.st_mode):
            key = info.st_dev, info.st_ino
            if key in directories:
                issues.add("directory_alias")
                continue
            directories.add(key)
            pending.extend(sorted(path.iterdir(), reverse=True))
        elif not stat.S_ISREG(info.st_mode):
            issues.add("nonregular")
        elif info.st_nlink != 1:
            issues.add("hardlink")
        elif not path.name.lower().endswith(_EXTENSIONS):
            issues.add("unsupported")
        elif not info.st_size:
            issues.add("empty_file")
        else:
            yield path, info


def _content(path, info):
    from PIL import Image

    # Reject a file swapped for a link or a pipe between inventory and reading.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream, warnings.catch_warnings():
        if os.fstat(fd) != info:
            raise OSError("changed_file")
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        digest = hashlib.file_digest(stream, "sha256").digest()
        stream.seek(0)
        with Image.open(stream, formats=_FORMATS) as image:
            image.verify()
        stream.seek(0)
        with Image.open(stream, formats=_FORMATS) as image:
            image.convert("RGB")
        if os.fstat(fd).st_ctime_ns != info.st_ctime_ns:
            raise OSError("changed_file")
        return digest


def _scan(root, split, labels, summary, directories, train_hashes, issues, content):
    base = root / split
    if base.is_symlink():
        issues.add("symlink")
        return
    if not base.is_dir():
        issues.add("missing")
        return
    entries = {p.name for p in base.iterdir()}
    if entries != set(labels):
        issues.add("vocabulary")
    seen = train_hashes if split == "train" else set()
    digest = hashlib.sha256()
    for label in labels:
        if label not in entries:
            continue
        folder = base / label
        if not stat.S_ISDIR(folder.lstat().st_mode):
            issues.add("symlink" if folder.is_symlink() else "class_directory")
            continue
        summary["classes"] += 1
        start = summary["images"]
        for path, info in _images(folder, directories, issues):
            summary["images"] += 1
            summary["bytes"] += info.st_size
            if content:
                try:
                    sha = _content(path, info)
                except Exception:  # Decoder errors vary by plugin and can contain filenames.
                    issues.add("unreadable_image")
                    continue
                summary["duplicate_content"] += int(sha in seen)
                if split == "val":
                    summary["train_overlap"] += int(sha in train_hashes)
                seen.add(sha)
                # Big-endian path length and file size, UTF-8 relative name, raw SHA-256.
                name = path.relative_to(root).as_posix().encode("utf-8", "surrogateescape")
                digest.update(struct.pack(">QQ", len(name), info.st_size))
                digest.update(name)
                digest.update(sha)
        count = summary["images"] - start
        if not count:
            issues.add("empty_class")
        if split == "val" and count != _VAL_PER_CLASS:
            issues.add("per_class_count")
    if summary["images"] != _EXPECTED[split]:
        issues.add("image_count")
    if content and not issues:
        summary["sha256"] = digest.hexdigest()


def audit(root: Path, content: bool = False) -> dict:
    """Check layout, optionally decode RGB and count byte repeats without dropping rows.

    Duplicate counts are diagnostics. A successful audit cannot establish provenance,
    licensing, or correct labeling of the individual images.
    """
    splits = {key: dict(classes=0, images=0, bytes=0) for key in ("train", "val")}
    if content:
        for summary in splits.values():
            summary.update(sha256=None, duplicate_content=0)
        splits["val"]["train_overlap"] = 0
    report = dict(valid=False, scope="content" if content else "structure",
                  issues=[], splits=splits, label_sha256=None)
    try:
        labels = _labels()
    except (OSError, ValueError, metadata.PackageNotFoundError):
        report["issues"].append("invalid_label_metadata")
        return report
    report["label_sha256"] = LABEL_SHA256
    try:
        root = Path(root).absolute()
        if any(p.is_symlink() for p in (*reversed(root.parents), root)):
            report["issues"].append("root_symlink")
        elif not root.is_dir():
            report["issues"].append("root_missing")
    except (OSError, ValueError):
        report["issues"].append("root_unavailable")
    if report["issues"]:
        return report

    directories, train_hashes = set(), set()
    for split, summary in splits.items():
        issues = set()
        try:
            _scan(root, split, labels, summary, directories, train_hashes, issues, content)
        except OSError:
            issues.add("unavailable")
        report["issues"].extend(f"{split}_{issue}" for issue in sorted(issues))
    report["valid"] = not report["issues"]
    return report
