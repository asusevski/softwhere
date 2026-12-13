"""Exercise the real GRPO queue and study guards with isolated offline workers."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from test_coverage_launcher import ROOT, SCRATCH, attempts, manifest
from test_distillation_launcher import setup as setup_tools, snapshot

SCRIPT = Path("tpu/run_grpo_study.sh")
GROUP = "grpo-abcdef0"
ORDER = ("t02", "e02", "t05", "e05", "t20", "e20", "t50", "e50")
MODEL = Path("personal/lookthere90.pt")
AUDIT = Path("personal/vits-a3fa659/audit.json")
ROWS = AUDIT.with_suffix(".rows.json")
IMAGENETTE = Path("Open-TokenLearner/data/imagenette2-320")
PINS = {MODEL: "588fd2cdc4d21450ab7f9e08ba17b350e8e8286e5d4ebcfcade0e36b5610a75b",
        AUDIT: "32f20ea42b7c82de7f747103b686ee7b8ad85141862d409babbc45abaa792d13"}

WORKER = r"""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

args, env = sys.argv[1:], os.environ
with open("attempted", "a") as f:
    print(json.dumps(args), file=f)
with open("personal/tpu-study.lock") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("missing queue lock")
role, dest = args[2], Path(args[-1])
root, arm = dest.parent, role[1:]
assert root == Path("personal") / env["WANDB_GROUP"]
assert env["SOFTWHERE_BACKEND"] == env["SOFTWHERE_DEVICE"] == "tpu"
assert env["SOFTWHERE_AMP_DTYPE"] == "bfloat16"
assert env["HF_HOME"] == "/mnt/data/hf-cache"
assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == env["SOFTWHERE_XPROF"] == "1"
scratch = Path(env["SOFTWHERE_SCRATCH"]) / root.name
assert env["SOFTWHERE_XPROF_STEPS"] == "5" and Path(env["SOFTWHERE_XPROF_DIR"]) == scratch / "xprof"
assert Path(env["WANDB_DIR"]) == scratch / "wandb"
fault = env["FAULT"] if role == env["AT"] else ""
print("==> Launching torchrun --nproc_per_node=4 fixture")
dest.mkdir()
checkpoint = Path("personal/lookthere90.pt")
audit = Path("personal/vits-a3fa659/audit.json")
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

weight = {"02": .2, "05": .5, "20": 2., "50": 5.}[arm]
cfg = dict(role=role, world_size=4, device="tpu", seed=42, checkpoint_sha256=digest(checkpoint),
           weight=weight, training_digest="a"*64, val_digest="b"*64)
if fault in cfg: cfg[fault] = "c"*64
if fault == "setting": cfg["optimizer"] = "SGD"
if fault == "same": cfg["val_digest"] = cfg["training_digest"]
if fault == "short": cfg["val_digest"] = "xyz"
model = root / ("t" + arm) / "model.pt"
if role.startswith("t"):
    model.write_bytes(b"t02" if fault == "reused" else role.encode())
    data = dict(steps=[dict(step=i, valid=64 if i < 148 or fault == "tail" else 61) for i in range(1,149)])
else:
    assert (root / ("t" + arm + ".sha256")).is_file()
    data = {s: dict(row_ids=list(range(n))) for s, n in (("hr",5000),("val",3925))}
    if fault == "order": data["val"]["row_ids"].reverse()
    if fault == "partial": data["hr"]["row_ids"].pop()
evidence = dest / "evidence.json"
evidence.write_text(json.dumps(data))
report = dict(config=cfg, evidence_sha256=digest(evidence), model_sha256=digest(model),
              results={}, timing={}, wandb_url=None)
if fault == "other-model": report["model_sha256"] = digest(root / "t02/model.pt")
(dest / "metrics.json").write_text(json.dumps(report))
if fault == "model": model.write_bytes(b"changed")
if fault == "evidence": evidence.write_bytes(b"changed")
if fault == "earlier": (root / "e02/metrics.json").write_text("{}")
if fault == "seal": (root / "t02.sha256").write_text("changed")
for path in (checkpoint, audit, audit.with_suffix(".rows.json"), root / "inputs.sha256"):
    if fault == path.name: path.write_text("changed")
for rank in (2, 0, 3, 10 if fault == "missing-rank" else 1):
    print(f"Completed GRPO cleanup rank={rank}", end="")
if fault == "duplicate": print("Completed GRPO cleanup rank=3")
if fault == "fatal": print("SIGSEGV")
if fault == "exit": sys.exit(7)
"""


@pytest.fixture
def launch(tmp_path):
    setup_tools(tmp_path)
    (tmp_path / AUDIT.parent).mkdir(parents=True)
    (tmp_path / ROWS).write_bytes(b"private rows")
    for split in ("train", "val"):
        (tmp_path / IMAGENETTE / split).mkdir(parents=True)
    script = (ROOT / SCRIPT).read_text()
    for path, pin in PINS.items():
        assert script.count(pin) == 1
        raw = path.name.encode()
        (tmp_path / path).write_bytes(raw)
        script = script.replace(pin, sha256(raw).hexdigest())
    (tmp_path / SCRIPT).write_text(script)
    shutil.copymode(ROOT / SCRIPT, tmp_path / SCRIPT)
    (tmp_path / "bin/stat").write_text("""#!/usr/bin/env bash
if [[ ${!#} == personal/* && $FAULT != single ]]; then echo 2
elif [[ ${!#} != / && $FAULT == disk ]]; then echo 3
else echo 1; fi
""")
    (tmp_path / "tpu/run_tpu_dist.sh").write_text(f"#!{sys.executable} -ISB\n" + WORKER)

    def run(*args, fault="", at="t02", **options):
        env = dict(HOME=str(tmp_path), PATH=str(tmp_path / "bin"), PY=sys.executable,
                   COMMIT="abcdef0123456789", PACKAGES="test", FREE="5000000", BOOT="12000000",
                   SOFTWHERE_SCRATCH=str(SCRATCH), AT=at, FAULT=fault, SOFTWHERE_DEVICE="cpu")
        return subprocess.run([str(SCRIPT), *args], cwd=tmp_path, env=env | options,
                              capture_output=True, text=True, timeout=25)
    return run


@pytest.mark.parametrize("group", [GROUP, GROUP + "-r1"])
def test_serial_pairs_and_seals(tmp_path, launch, group):
    run = launch() if group == GROUP else launch(WANDB_GROUP=group)
    assert run.returncode == 0, run.stderr
    out = Path("personal") / group
    root = tmp_path / out
    assert (root / "inputs.sha256").read_text() == manifest(tmp_path, [MODEL, AUDIT])
    assert not (root / ROWS.name).exists()
    for role, args in zip(ORDER, attempts(tmp_path), strict=True):
        assert args == ["lookwhere/grpo_study.py", "--role", role, "--output", str(out / role)]
        assert shlex.split((root / f"{role}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *args]
        assert (root / f"{role}.status").read_text() == "0\n"
        files = [f"{role}.{ext}" for ext in ("command", "log", "status", "wall")]
        files += [f"{role}/metrics.json", f"{role}/evidence.json"]
        if role.startswith("t"):
            files.append(f"{role}/model.pt")
        assert (root / f"{role}.sha256").read_text() == manifest(root, files)
    before = snapshot(root)
    shutil.rmtree(tmp_path / SCRATCH / group)
    assert launch(WANDB_GROUP=group).returncode != 0
    assert snapshot(root) == before and len(attempts(tmp_path)) == 8


@pytest.mark.parametrize("fault", ["missing-rank", "duplicate", "fatal", "exit", "device", "world_size",
                                    "role", "weight", "seed", "checkpoint_sha256", "short", "same", "model", "tail",
                                    "evidence", MODEL.name, AUDIT.name, ROWS.name, "inputs.sha256", "busy"])
def test_invalid_fit_stops_queue(tmp_path, launch, fault):
    run = launch(fault=fault)
    assert run.returncode != 0 and len(attempts(tmp_path)) == 1
    if fault != "busy":
        assert not (tmp_path / "personal" / GROUP / "t02.sha256").exists()
    if fault == "exit":
        assert run.returncode == 7


@pytest.mark.parametrize("at,fault", [("e02", "model"), ("e02", "order"), ("e02", "partial"),
                                      ("e02", "seal"), ("e02", "missing-rank"), ("t05", "earlier"),
                                      ("t05", "reused"), ("t05", "setting"), ("t05", "training_digest"),
                                      ("e05", "val_digest"), ("e05", "other-model")])
def test_cross_job_integrity(tmp_path, launch, at, fault):
    assert launch(at=at, fault=fault).returncode != 0
    assert len(attempts(tmp_path)) == ORDER.index(at) + 1
    assert not (tmp_path / "personal" / GROUP / f"{at}.sha256").exists()


@pytest.mark.parametrize("target", [MODEL, AUDIT, ROWS, IMAGENETTE / "val", IMAGENETTE / "train"])
def test_missing_or_wrong_inputs(tmp_path, launch, target):
    path = tmp_path / target
    if path.is_dir():
        path.rmdir()
    else:
        path.write_bytes(b"" if target == ROWS else b"invalid")
    assert launch().returncode != 0 and not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("options", [dict(fault="single"), dict(fault="disk"), dict(fault="dirty"),
                                     dict(FREE="4194304"), dict(BOOT="10485760")])
def test_storage_and_checkout(tmp_path, launch, options):
    assert launch(**options).returncode != 0 and not (tmp_path / "attempted").exists()


def test_fresh_group_and_lock(tmp_path, launch):
    assert launch("--smoke").returncode != 0
    assert launch(WANDB_GROUP="grpo-9999999").returncode != 0
    with (tmp_path / "personal/tpu-study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert launch().returncode != 0
    (tmp_path / SCRATCH / GROUP).mkdir(parents=True)
    assert launch().returncode != 0 and not (tmp_path / "attempted").exists()
