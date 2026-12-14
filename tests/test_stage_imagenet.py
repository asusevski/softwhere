from hashlib import sha256
from types import SimpleNamespace

import pytest

from tools import stage_imagenet as stage


def test_pin_inventory(monkeypatch):
    monkeypatch.setattr(stage, "SPLITS", {"train": 1})
    monkeypatch.setattr(stage, "TOTAL", 5)
    item = SimpleNamespace(rfilename="data/train-00000-of-00001.parquet", size=5,
                           lfs=SimpleNamespace(size=5, sha256="ab" * 32))
    metadata = SimpleNamespace(sha=stage.REVISION, siblings=[item])
    api = SimpleNamespace(dataset_info=lambda *a, **kw: metadata)
    assert stage.inventory(api) == [(item.rfilename, 5, item.lfs.sha256)]
    metadata.sha = "drift"
    with pytest.raises(ValueError, match="revision"):
        stage.inventory(api)


def test_redownload_only_missing_and_reject_corruption(tmp_path, monkeypatch):
    names = ["shard1", "shard2"]
    digest = sha256(b"ok").hexdigest()
    rows = [(name, 2, digest) for name in names]
    calls = []

    def fetch(repo, name, **kwargs):
        assert repo == stage.DATASET and kwargs["revision"] == stage.REVISION
        calls.append(name)
        (kwargs["local_dir"] / name).write_bytes(b"ok")

    monkeypatch.setattr(stage, "hf_hub_download", fetch)
    monkeypatch.setattr(stage.shutil, "disk_usage", lambda _: SimpleNamespace(free=3 * 2**30))
    (tmp_path / names[0]).write_bytes(b"ok")
    stage.materialize(tmp_path, rows, 2)
    stage.materialize(tmp_path, rows, 2)
    assert calls == ["shard2"]
    assert (tmp_path / "files.sha256").read_text().splitlines() == [f"{digest}  {n}" for n in names]
    (tmp_path / names[0]).write_bytes(b"no")
    with pytest.raises(ValueError, match="checksum"):
        stage.materialize(tmp_path, rows, 2)
    assert (tmp_path / names[0]).read_bytes() == b"no"
