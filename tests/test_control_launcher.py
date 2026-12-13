"""Exercise the actual PR38 queue with offline workers and a stubbed single-job parser."""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from test_coverage_launcher import ROOT, SCRATCH, attempts, manifest
from test_distillation_launcher import setup
from test_grpo_launcher import AUDIT, IMAGENETTE, PINS, ROWS

SCRIPT = Path("tpu/run_control_study.sh")
ORDER = ("ea42 tb42 eb42 tc42 ec42 td42 ed42 te42 ee42 "
         "te43 ee43 td43 ed43 tc43 ec43 tb43 eb43 ea43").split()

WORKER = """
import fcntl, json, os, sys
from pathlib import Path
role, folder = sys.argv[3], Path(sys.argv[5])
with open("attempted","a") as f:
    print(json.dumps(sys.argv[1:]), file=f)
with open("personal/tpu-study.lock") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("queue lock is missing")
print("==> Launching torchrun --nproc_per_node=4 test")
assert os.environ["SOFTWHERE_DEVICE"] == "tpu" and os.environ["SOFTWHERE_XPROF"] == "1"
fault = os.environ["FAULT"] if role == "eb42" else ""
folder.mkdir()
cfg = dict(world_size=4, training_digest="x", val_digest="y" if fault!="split" else "z")
(folder / "metrics.json").write_text(json.dumps(dict(config=cfg, model_sha256="changed" if fault=="model" else role[1:])))
(folder / "evidence.json").write_text("{}")
if role.startswith("t"):
    (folder / "model.pt").write_text(role)
if fault == "tamper":
    (folder.parent / "ea42.sha256").write_text("bad")
if fault == "worker":
    sys.exit(9)
# Concurrent workers sometimes share a log line.
print("".join("Completed GRPO cleanup rank=" + str(i) for i in range(3 if fault=="rank" else 4)))
"""


@pytest.fixture
def run(tmp_path):
    setup(tmp_path)
    (tmp_path / AUDIT.parent).mkdir(parents=True)
    (tmp_path / ROWS).write_text("private inventory")
    for split in ("train", "val"):
        (tmp_path / IMAGENETTE / split).mkdir(parents=True)
    script = (ROOT / SCRIPT).read_text()
    for path, pin in PINS.items():
        (tmp_path / path).write_bytes(path.name.encode())
        script = script.replace(pin, sha256(path.name.encode()).hexdigest())
    (tmp_path / SCRIPT).write_text(script)
    shutil.copymode(ROOT / SCRIPT, tmp_path / SCRIPT)
    (tmp_path / "lookwhere/control_stats.py").write_text(
        "import json\ndef _job(root, role, group):\n"
        "    return json.loads((root / role / 'metrics.json').read_bytes()), None, None\n"
    )
    (tmp_path / "tpu/run_tpu_dist.sh").write_text(f"#!{sys.executable} -ISB\n" + WORKER)
    (tmp_path / "bin/stat").write_text('#!/usr/bin/env bash\n[[ ${!#} == / ]] && echo 1 || echo 2\n')

    def launch(**settings):
        env = dict(HOME=str(tmp_path), PATH=str(tmp_path / "bin"), PY=sys.executable, COMMIT="abcdef0123456789",
                   FREE="33000000", BOOT="33000000", FAULT="", PACKAGES="test", SOFTWHERE_SCRATCH=str(SCRATCH))
        return subprocess.run([str(SCRIPT)], cwd=tmp_path, env=env | settings,
                              capture_output=True, text=True, timeout=45)
    return launch


def test_two_seed_blocks_and_reversed_order(run, tmp_path):
    proc = run()
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "personal/controls-abcdef0"
    for args, role in zip(attempts(tmp_path), ORDER, strict=True):
        assert args == ["lookwhere/grpo_study.py", "--role", role, "--output", f"personal/{out.name}/{role}"]
        assert shlex.split((out / f"{role}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *args]
        assert (out / f"{role}.verified").read_text().strip() == role
        paths = [f"{role}.{ext}" for ext in ("command", "log", "status", "wall")]
        paths += [f"{role}/metrics.json", f"{role}/evidence.json"]
        if role.startswith("t"):
            paths.append(f"{role}/model.pt")
        assert (out / f"{role}.sha256").read_text() == manifest(out, paths)
    assert run().returncode != 0
    assert len(attempts(tmp_path)) == 18


@pytest.mark.parametrize("fault", ["rank", "model", "split", "worker", "tamper"])
def test_halt_on_bad_evidence(run, tmp_path, fault):
    assert run(FAULT=fault).returncode != 0
    assert [a[2] for a in attempts(tmp_path)] == ORDER[:3]


@pytest.mark.parametrize("settings", [dict(WANDB_GROUP="controls-1234567"), dict(FREE="1000000"), dict(BOOT="19000000")])
def test_preflight_before_any_work(run, tmp_path, settings):
    assert run(**settings).returncode != 0
    assert not (tmp_path / "attempted").exists()
