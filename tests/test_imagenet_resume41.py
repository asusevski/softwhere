"""PR41 read-only launch checks and exact PR40 next-batch rehearsal."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from lookwhere import imagenet_perf as perf
from lookwhere.imagenet_train import Batches


LAUNCHER = Path(__file__).resolve().parents[1] / "tpu/run_imagenet_study.sh"


def _check(group):
    return subprocess.run(["bash", str(LAUNCHER), "--check-resume", str(group)],
                          env={"PATH": "/usr/bin:/bin"}, text=True, capture_output=True)


def _pointer(group):
    path = group / "train/recovery/latest.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"completed": 16000}')
    return path


def test_preflight_is_read_only_and_allows_fresh_or_committed(tmp_path):
    assert _check(tmp_path).returncode == 0
    assert not list(tmp_path.iterdir())
    train = tmp_path / "train"
    train.mkdir()
    assert _check(tmp_path).returncode == 0
    pointer = _pointer(tmp_path)
    (train / "history.ndjson").write_text("{}\n")
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    assert _check(tmp_path).returncode == 0
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before
    assert json.loads(pointer.read_bytes()) == {"completed": 16000}


@pytest.mark.parametrize("partial", ["config.json", "history.ndjson", "telemetry.json", ".pending",
                                     "recovery/checkpoint-0.pt", "recovery/.latest.tmp"])
def test_partial_state_cannot_restart_at_zero(tmp_path, partial):
    path = tmp_path / "train" / partial
    path.parent.mkdir(parents=True)
    path.touch()
    result = _check(tmp_path)
    assert result.returncode != 0 and "latest.json" in result.stderr
    assert not (tmp_path / "train/recovery/latest.json").exists()


@pytest.mark.parametrize("kind", ["symlink", "dangling", "hardlink", "empty", "directory"])
def test_reject_unsafe_pointers(tmp_path, kind):
    path = _pointer(tmp_path)
    target = path.rename(tmp_path / "saved")
    if kind in ("symlink", "dangling"):
        path.symlink_to(target if kind == "symlink" else tmp_path / "missing")
    elif kind == "hardlink":
        path.hardlink_to(target)
    elif kind == "empty":
        path.touch()
    else:
        path.mkdir()
    assert _check(tmp_path).returncode != 0


@pytest.mark.parametrize("directory", ["train", "train/recovery"])
def test_linked_train_or_recovery_directory(tmp_path, directory):
    _pointer(tmp_path)
    path = tmp_path / directory
    path.symlink_to(path.rename(tmp_path / "saved"), target_is_directory=True)
    assert _check(tmp_path).returncode != 0


def test_pause_wins_even_with_committed_pointer(tmp_path):
    pause = tmp_path / "INTENTIONAL_PAUSE.json"
    pause.touch()
    assert _check(tmp_path).returncode != 0
    _pointer(tmp_path)
    result = _check(tmp_path)
    assert result.returncode != 0 and "intentionally paused" in result.stderr
    pause.unlink()
    pause.symlink_to(tmp_path / "missing")
    assert _check(tmp_path).returncode != 0


def test_restore_rehearses_exact_next_pr40_rows_on_all_four_ranks(tmp_path, monkeypatch):
    # A filtered PR41 training window must never replace the original epoch permutation.
    monkeypatch.setattr(perf, "rows_for", lambda manifest, split: np.arange(64, dtype=np.int64))
    pointer = _pointer(tmp_path)
    spec = dict(mode="restore", manifest=tmp_path, recovery=tmp_path / "train", seed=42,
                images=64, batch=16, offset=0)

    class EpochZero:
        epoch = 0

        def __len__(self):
            return perf.PLAN["train_images"]

    rows = perf._rows(spec, "train")
    assert rows.shape == (64,)
    for rank in range(4):
        sampler = Batches(EpochZero(), SimpleNamespace(world_size=4, rank=rank), 16, shuffle=True)
        sampler.start = 16_000
        positions = perf._slots(len(rows), 16, rank)[0]
        assert rows[positions].tolist() == next(iter(sampler))

    for step in (0, 16_116):  # No committed update, or next row outside the protected prefix.
        pointer.write_text(json.dumps({"completed": step}))
        with pytest.raises(ValueError, match="protected PR40 prefix"):
            perf._rows(spec, "train")
