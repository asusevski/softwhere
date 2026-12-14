"""Offline checks for the ImageNet-1K inventory. Fixtures contain only tiny generated JPEGs."""

from hashlib import sha256
from importlib.metadata import distribution
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from tools import imagenet_inventory as inventory


PIN = "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15"
LABEL_FILE = "timm/data/_info/imagenet_synsets.txt"
IMAGENETTE = ("n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
              "n03394916", "n03417042", "n03425413", "n03445777", "n03888257")
PRIVATE = "private-staging-marker"
SYNSETS = ("n01440764", "n01443537")


def checked(root, capsys, *, content=False, valid=False):
    report = inventory.audit(root, content=content)
    captured = capsys.readouterr()
    public = json.dumps(report, allow_nan=False) + captured.out + captured.err
    assert PRIVATE not in public and str(root) not in public
    assert {"scope", "valid", "label_sha256", "splits", "issues"} <= report.keys()
    assert report["valid"] is valid
    assert bool(report["issues"]) is not valid
    assert report["scope"] == ("content" if content else "structure")
    return report


def test_official_pin_and_imagenette_is_incomplete(tmp_path, capsys):
    raw = distribution("timm").locate_file(LABEL_FILE).read_bytes()
    labels = raw.decode("ascii").splitlines()
    assert sha256(raw).hexdigest() == PIN == inventory.LABEL_SHA256
    assert inventory._EXPECTED == {"train": 1_281_167, "val": 50_000}
    assert inventory.CLASSES == 1000 and inventory._VAL_PER_CLASS == 50
    assert len(labels) == 1000 and labels == sorted(set(labels))
    assert [labels.index(name) for name in IMAGENETTE] == [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]
    root = tmp_path / PRIVATE
    for split in ("train", "val"):
        for name in IMAGENETTE:
            folder = root / split / name
            folder.mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(folder / "one.JPEG")
    report = checked(root, capsys)
    assert report["label_sha256"] == PIN
    assert {"train_vocabulary", "val_vocabulary"} <= set(report["issues"])


@pytest.mark.parametrize("content", [False, True])
def test_missing_or_non_directory_root_is_private(tmp_path, capsys, content):
    root = tmp_path / PRIVATE
    checked(root, capsys, content=content)
    assert not root.exists()
    root.write_bytes(b"not a directory")
    checked(root, capsys, content=content)
    assert root.read_bytes() == b"not a directory"


def use_label_file(monkeypatch, path):
    def locate(name):
        assert name == LABEL_FILE
        return path

    def package(name):
        assert name == "timm"
        return SimpleNamespace(locate_file=locate)

    monkeypatch.setattr(inventory.metadata, "distribution", package)


@pytest.mark.parametrize("defect", ["missing", "changed", "reordered", "duplicate", "short"])
def test_label_errors_fail_before_scan(tmp_path, monkeypatch, capsys, defect):
    path = tmp_path / PRIVATE
    labels = distribution("timm").locate_file(LABEL_FILE).read_text().splitlines()
    if defect == "changed":
        labels[0] = "n00000000"  # Still sorted, unique and the right length.
    elif defect == "reordered":
        labels.reverse()
    elif defect == "duplicate":
        labels[0] = labels[1]
    elif defect == "short":
        labels.pop()
    if defect != "missing":
        path.write_text("\n".join(labels) + "\n")
    if defect in {"reordered", "duplicate", "short"}:
        # Exercise the independent cardinality and ordering checks after the byte pin.
        monkeypatch.setattr(inventory, "LABEL_SHA256", sha256(path.read_bytes()).hexdigest())
    use_label_file(monkeypatch, path)
    report = checked(tmp_path, capsys)
    assert report["label_sha256"] is None and "invalid_label_metadata" in report["issues"]


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """Two classes and seven local files. Keep the production audit path unchanged."""
    root = tmp_path / PRIVATE
    monkeypatch.setattr(inventory, "CLASSES", 2)
    monkeypatch.setattr(inventory, "_EXPECTED", {"train": 3, "val": 4})
    monkeypatch.setattr(inventory, "_VAL_PER_CLASS", 2)
    labels = tmp_path / "synsets.txt"
    labels.write_text("\n".join(SYNSETS) + "\n")
    monkeypatch.setattr(inventory, "LABEL_SHA256", sha256(labels.read_bytes()).hexdigest())
    use_label_file(monkeypatch, labels)
    for split, counts in (("train", (1, 2)), ("val", (2, 2))):
        for name, count in zip(SYNSETS, counts, strict=True):
            folder = root / split / name
            folder.mkdir(parents=True)
            for j in range(count):
                Image.new("RGB", (16, 16), (j * 90, SYNSETS.index(name) * 90, 90 * (split == "val"))).save(
                    folder / f"{PRIVATE}-{j}.JPEG")
    return root


def test_structure_does_not_decode_content_and_audits_are_read_only(staged, monkeypatch, capsys):
    def snapshot():
        return {p.relative_to(staged): (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest())
                for p in staged.rglob("*") if p.is_file()}

    before = snapshot()
    with monkeypatch.context() as mp:
        mp.setattr(Image, "open", lambda *a, **kw: pytest.fail("decoded in structure mode"))
        result = checked(staged, capsys, valid=True)
    for split, count in (("train", 3), ("val", 4)):
        info = result["splits"][split]
        assert (info["classes"], info["images"]) == (2, count)
        assert "sha256" not in info
    full = checked(staged, capsys, valid=True, content=True)
    for info in full["splits"].values():
        assert len(info["sha256"]) == 64 and info["duplicate_content"] == 0
    assert snapshot() == before
    moved = staged.rename(staged.with_name("relocated"))
    assert checked(moved, capsys, content=True, valid=True) == full


@pytest.mark.parametrize("corrupt", ["unrecognized", "truncated"])
def test_corruption_requires_content_check(staged, corrupt, capsys):
    image = next((staged / "train" / SYNSETS[0]).iterdir())
    image.write_bytes(b"not an image" if corrupt == "unrecognized" else image.read_bytes()[:-2])
    checked(staged, capsys, valid=True)
    report = checked(staged, capsys, content=True)
    assert "train_unreadable_image" in report["issues"] and report["splits"]["train"]["sha256"] is None


@pytest.mark.parametrize(("damage", "issue"), [
    ("missing_split", "val_missing"),
    ("partial", "train_image_count"),
    ("unknown_class", "train_vocabulary"),
    ("empty_class", "train_empty_class"),
    ("imbalanced_val", "val_per_class_count"),
    ("flat_val", "val_vocabulary"),
    ("unsupported", "train_unsupported"),
    ("empty_file", "train_empty_file"),
    ("extra_class", "train_vocabulary"),
])
def test_unexpected_layout_is_ineligible(staged, capsys, damage, issue):
    train, val = staged / "train", staged / "val"
    first, second = SYNSETS
    image = next((train / first).iterdir())
    if damage == "missing_split":
        val.rename(staged.parent / "withheld")
    elif damage == "partial":
        next((train / second).iterdir()).unlink()
    elif damage == "unknown_class":
        (train / first).rename(train / "n00000000")
    elif damage == "empty_class":
        image.rename(train / second / "moved.JPEG")
    elif damage == "imbalanced_val":
        next((val / first).iterdir()).rename(val / second / "moved.JPEG")
    elif damage == "flat_val":
        next((val / first).iterdir()).rename(val / f"{PRIVATE}.JPEG")
    elif damage == "unsupported":
        (image.parent / f"{PRIVATE}.txt").write_bytes(b"unexpected")
    elif damage == "empty_file":
        image.write_bytes(b"")
    else:
        (train / PRIVATE).mkdir()
    assert issue in checked(staged, capsys)["issues"]


@pytest.mark.parametrize("alias", ["root", "split", "class", "image", "hardlink"])
def test_alias_cannot_substitute_for_staged_files(staged, capsys, alias):
    val = staged / "val"
    image = next((val / SYNSETS[0]).iterdir())
    if alias == "hardlink":
        image.unlink()
        image.hardlink_to(next((staged / "train" / SYNSETS[0]).iterdir()))
    else:
        target = {"root": staged, "split": val, "class": image.parent, "image": image}[alias]
        moved = target.rename(staged.parent / f"{PRIVATE}-target")
        target.symlink_to(moved, target_is_directory=moved.is_dir())
    issue = {"root": "root_symlink", "hardlink": "val_hardlink"}.get(alias, "val_symlink")
    assert issue in checked(staged, capsys)["issues"]


def test_duplicate_bytes_are_counted_without_dropping_rows(staged, capsys):
    image = next((staged / "train" / SYNSETS[0]).iterdir())
    for path in (staged / "val" / SYNSETS[1]).iterdir():
        path.write_bytes(image.read_bytes())
    val = checked(staged, capsys, content=True, valid=True)["splits"]["val"]
    assert (val["images"], val["duplicate_content"], val["train_overlap"]) == (4, 1, 2)


def test_nested_image_and_unreadable_content(staged, capsys, monkeypatch):
    image = next((staged / "train" / SYNSETS[0]).iterdir())
    nested = image.parent / PRIVATE
    nested.mkdir()
    image.rename(nested / "one.JpEg")
    checked(staged, capsys, content=True, valid=True)

    def denied(path, info):
        raise PermissionError(f"cannot read {path}")

    monkeypatch.setattr(inventory, "_content", denied)
    report = checked(staged, capsys, content=True)
    assert "train_unreadable_image" in report["issues"]
