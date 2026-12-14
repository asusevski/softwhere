"""Generated Parquet only. No access to the gated dataset or Hub is needed."""

from hashlib import sha256
import io
import json
import random
from types import SimpleNamespace

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tools import pack_imagenet as packing, stage_imagenet as stage


def _image(n, mode="RGB"):
    stream = io.BytesIO()
    im = Image.linear_gradient("L").resize((39 + n, 51))
    im.convert(mode).save(stream, "PNG")
    return stream.getvalue()


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    source, output = tmp_path / "private-source", tmp_path / "packed"
    source.mkdir(mode=0o700)
    (source / "data").mkdir()
    monkeypatch.setattr(stage, "SPLITS", {"validation": 1, "train": 2})
    monkeypatch.setattr(packing, "CLASSES", 2)
    monkeypatch.setattr(packing, "COUNTS", {"train": 4, "val": 100})
    monkeypatch.setattr(packing.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 << 40))

    def write(train=None, val=None):
        a, b, c = _image(0, "L"), _image(1), _image(2)
        train = train or [(a, 1), (b, 0), (b, 1), (a, 0)]
        val = val or [(a, 0), (a, 1)] + [(c, i % 2) for i in range(98)]
        files = []
        for split, shards in (("validation", [val]), ("train", [train[:2], train[2:]])):
            for i, rows in enumerate(shards):
                file = source / "data" / f"{split}-{i:05}-of-{len(shards):05}.parquet"
                table = pa.table({"image": [{"bytes": img, "path": "private-name"} for img, _ in rows],
                                  "label": [label for _, label in rows]})
                pq.write_table(table, file, row_group_size=7)
                files.append(file)
        monkeypatch.setattr(stage, "TOTAL", sum(f.stat().st_size for f in files))
        lines = [f"{sha256(f.read_bytes()).hexdigest()}  {f.relative_to(source)}\n" for f in files]
        (source / "files.sha256").write_text("".join(lines))
        return files

    return source, output, write


def test_pack_parallel_rows_overlap_resume_and_tamper(snapshot, capsys, monkeypatch):
    source, output, write = snapshot
    files = write()
    monkeypatch.setattr(packing, "_RAM_ROOT", source.parent)
    packing.main(["--source", str(source), "--output", str(output), "--workers", "2"])
    result = json.loads((output / "manifest.json").read_bytes())
    stdout, stderr = capsys.readouterr()
    assert json.loads(stdout) == {s: info["sha256"] for s, info in result["splits"].items()}
    assert "private" not in json.dumps(result) + stdout + stderr
    assert result["source_sha256"] == sha256((source / "files.sha256").read_bytes()).hexdigest()
    train, val = (result["splits"][s] for s in ("train", "val"))
    assert (train["images"], train["duplicate_content"], val["train_overlap"]) == (4, 2, 2)
    assert (val["images"], val["duplicate_content"]) == (100, 98)
    index = (output / "train.idx").read_bytes()
    assert sha256(index).hexdigest() == train["sha256"]
    assert [(shard, label) for shard, _, _, label, _ in packing.RECORD.iter_unpack(index)] == [
        (0, 1), (0, 0), (1, 1), (1, 0)]
    payload = output / "train-00000" / "data.bin"
    saved = payload.stat().st_mtime_ns
    (output / "manifest.json").unlink()
    assert packing.pack(source, output, workers=1) == result
    assert payload.stat().st_mtime_ns == saved
    payload.write_bytes(b"x" * payload.stat().st_size)
    with pytest.raises(packing.PackError, match="Packed shard"):
        packing.pack(source, output, workers=2)
    raw = files[0].read_bytes()
    files[0].write_bytes(b"!" + raw[1:])
    with pytest.raises(packing.PackError, match="Source checksum"):
        packing.pack(source, output, workers=1)


@pytest.mark.parametrize("problem", ["label", "decode", "balance", "count", "manifest", "space"])
def test_no_manifest_on_invalid_pack(snapshot, problem, monkeypatch):
    source, output, write = snapshot
    img = _image(1)
    if problem == "balance":
        write(val=[(img, 0)] * 49 + [(img, 1)] * 51)
    elif problem == "decode":
        write(train=[(img, 0), (img, 1), (b"corrupt", 0), (img, 1)])
    elif problem == "label":
        write(train=[(img, 0), (img, 1), (img, -1), (img, 1)])
    else:
        write()
        if problem == "count":
            monkeypatch.setitem(packing.COUNTS, "train", 5)
        elif problem == "manifest":
            path = source / "files.sha256"
            path.write_text(path.read_text().replace("data/train", "../wrong"))
        else:
            monkeypatch.setattr(packing.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises((packing.PackError, OSError)):
        packing.pack(source, output, workers=1)
    assert not (output / "manifest.json").exists()


def test_cli_refuses_persistent_storage_without_disclosing_paths(snapshot, capsys, monkeypatch):
    source, output, _ = snapshot
    monkeypatch.setattr(packing, "_RAM_ROOT", source.parent / "ram")
    with pytest.raises(SystemExit) as exc:
        packing.main(["--source", str(source), "--output", str(output)])
    assert exc.value.code == 2 and not output.exists()
    stdout, stderr = capsys.readouterr()
    assert not stdout and "private-source" not in stderr and "RAM" in stderr


def test_indexed_rgb_rows_reproducible_across_epochs_and_workers(snapshot):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms as T
    from lookwhere.imagenet_data import ImageNetDataset

    source, output, write = snapshot
    write()
    manifest = packing.pack(source, output, workers=2)
    train = ImageNetDataset(output, "train")
    assert len(train) == 4 and train.digest == manifest["splits"]["train"]["sha256"]
    state, rng = random.getstate(), torch.get_rng_state()
    first, label, row = train[0]
    assert (label, row) == (1, 0) and first.shape == (3, 518, 518) and first.dtype == torch.float32
    assert train[3][1:] == (0, 3) and torch.equal(first, train[0][0])
    assert random.getstate() == state and torch.equal(torch.get_rng_state(), rng)
    assert not torch.equal(first, ImageNetDataset(output, "train", seed=43)[0][0])

    loader = DataLoader(train, batch_size=1, sampler=[0], num_workers=1, timeout=45,
                        multiprocessing_context="spawn", persistent_workers=True)
    assert torch.equal(next(iter(loader))[0][0], first)
    train.set_epoch(1)
    second = next(iter(loader))[0][0]
    assert not torch.equal(first, second) and torch.equal(train[0][0], second)
    del loader
    train.epoch = 0
    assert torch.equal(train[0][0], first)

    val = ImageNetDataset(output, "val", epoch=9, seed=123)
    image, label, row = val[1]
    assert (label, row) == (1, 1) and len(val) == 100
    reference = T.Compose([T.ToTensor(), T.Resize(518, antialias=True), T.CenterCrop(518),
                           T.Normalize((.485, .456, .406), (.229, .224, .225))])
    with Image.open(io.BytesIO(_image(0, "L"))) as raw:
        assert torch.equal(image, reference(raw.convert("RGB")))
    with pytest.raises(IndexError):
        val[-1]
    with pytest.raises(IndexError):
        train[len(train)]
    with pytest.raises(ValueError, match="train or val"):
        ImageNetDataset(output, "validation")


def test_reader_fails_closed_on_changed_payload_or_index(snapshot):
    from lookwhere.imagenet_data import ImageNetDataset

    source, output, write = snapshot
    write()
    packing.pack(source, output, workers=1)
    train = ImageNetDataset(output, "train")
    (output / "train-00000" / "data.bin").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="payload checksum"):
        train[1]
    path = output / "val.idx"
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="index checksum"):
        ImageNetDataset(output, "val")


@pytest.mark.parametrize("matches", [[], [0, 17, 91, 99], list(range(100))], ids=["none", "repeated", "all"])
def test_validation_overlap_by_encoded_hash_in_row_order(snapshot, matches):
    import torch
    from lookwhere.imagenet_data import validation_overlap

    source, output, write = snapshot
    shared, other = _image(1), _image(2)
    write(val=[(shared if i in matches else other, i % 2) for i in range(100)])
    packing.pack(source, output, workers=1)
    # Only the two indices and manifest are needed, even for cross-label repeats.
    for payload in output.glob("*/data.bin"):
        payload.unlink()
    mask = validation_overlap(output)
    assert mask.dtype == torch.bool and mask.device.type == "cpu" and mask.shape == (100,)
    assert mask.nonzero().flatten().tolist() == matches


def test_validation_overlap_rejects_changed_indices_or_manifest_count(snapshot):
    from lookwhere.imagenet_data import validation_overlap

    source, output, write = snapshot
    write()
    manifest = packing.pack(source, output, workers=1)
    for split in ("train", "val"):
        index = output / (split + ".idx")
        original = index.read_bytes()
        # Change a non-hash byte so the overlap count itself would still match.
        index.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        with pytest.raises(ValueError, match="index checksum"):
            validation_overlap(output)
        index.write_bytes(original)
    manifest["splits"]["val"]["train_overlap"] = 1  # Two matching rows, one unique hash.
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlap count"):
        validation_overlap(output)
