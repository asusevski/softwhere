"""Exercise the actual study lock and launcher with offline synthetic workers."""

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

SCRIPT = Path("tpu/run_lookthere_study.sh")
GROUP = "lookthere-abcdef0"
MODEL = Path("personal/lookthere90.pt")
AUDIT = Path("personal/vits-a3fa659/audit.json")
ROWS = AUDIT.with_suffix(".rows.json")
REFERENCE = Path("personal/resnet18.pth")
MODEL_PIN = "588fd2cdc4d21450ab7f9e08ba17b350e8e8286e5d4ebcfcade0e36b5610a75b"
AUDIT_PIN = "32f20ea42b7c82de7f747103b686ee7b8ad85141862d409babbc45abaa792d13"
DATA_PIN = "498073c22538a6e529adbd143dcfa7b51f0ba37970f1b178b06dc6c5c11a2aaa"
LABELS = "67d84b2be5f10b0de2ff904ca57a45945ba75d0f6e4059456b2e3db0c6349b92"

WORKER = r"""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

args, env = sys.argv[1:], os.environ
def arg(key):
    return args[args.index(key) + 1]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

dest, role = Path(arg("--output")), arg("--role")
root = dest.parent
fault = env["FAULT"] if env["AT"] == role else ""
with open("attempted", "a") as stream:
    print(json.dumps(args), file=stream)
with open("personal/tpu-study.lock") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("study lock missing")
assert root == Path("personal") / env["WANDB_GROUP"]
assert env["SOFTWHERE_AMP_DTYPE"] == "bfloat16"
assert env["SOFTWHERE_DEVICE"] == env["SOFTWHERE_BACKEND"] == "tpu"
assert env["SOFTWHERE_XPROF"] == env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "1"
assert env["SOFTWHERE_XPROF_STEPS"] == "5"
assert Path(env["SOFTWHERE_XPROF_DIR"]) == Path(env["SOFTWHERE_SCRATCH"]) / root.name / "xprof"
assert (root / "native.sha256").is_file() == (role == "fixed")
print("==> Launching torchrun --nproc_per_node=4 test")
dest.mkdir()
model, audit, reference = (Path(arg(k)) for k in ("--checkpoint", "--audit", "--reference"))
data = json.loads(audit.read_bytes())
methods = (["native0", "native1", "native2", "threshold"] if role == "native"
           else ["threshold", "k16", "k72", "k128", "k136", "k219"])
config = dict(role=role, device="tpu", world_size=4, images=5000, methods=methods, seeds=[0,1,2],
              architecture="LookThere DINOv2-B/14 reg4", resolution=518, batch_per_chip=8, workers=4,
              checkpoint_sha256=digest(model), reference_sha256=digest(reference), profile_after_scoring=True,
              manifest_sha256=data["manifest_sha256"], labels_sha256=data["manifest"]["labels_sha256"]["hr"])
if fault in config: config[fault] = None
if fault == "subset": config["limit"] = 32
rows = dict(row_ids=list(range(5000)), labels=[[2]]*5000, reference=[2]*5000,
            policies={k: dict(predictions=[2]*5000) for k in methods})
results = {k: dict(correct=5000) for k in methods}
if fault == "order": rows["row_ids"].reverse()
if fault == "threshold": rows["policies"]["threshold"]["predictions"][1] = 1
if fault == "reference": rows["reference"][0] = 1
if fault == "scores": results["threshold"]["correct"] -= 1
if fault == "missing": rows["policies"].pop(methods[-1])
path = dest / "per_image.json"
path.write_text(json.dumps(rows))
report = dict(config=config, results=results, per_image_sha256=digest(path))
report["timing"] = dict(reference_top1_pct=20 if fault == "low" else 100)
(dest / "metrics.json").write_text(json.dumps(report))
if fault == "digest": path.write_text("{}")
for target in (model, audit, reference, audit.with_suffix(".rows.json"), root / "inputs.sha256"):
    if fault == target.name: target.write_text("changed")
if fault == "earlier": (root / "native/metrics.json").write_text("{}")
for rank in (2, 0, 3, 10 if fault == "cleanup" else 1):
    print(f"Completed LookThere cleanup rank={rank}", end="")
if fault == "duplicate": print("Completed LookThere cleanup rank=3")
if fault == "fatal": print("SLICE_FAILURE_CHIP_DRIVER_ERROR")
if fault == "exit": sys.exit(7)
"""


@pytest.fixture
def launch(tmp_path):
    setup_tools(tmp_path)
    (tmp_path / AUDIT.parent).mkdir(parents=True)
    (tmp_path / MODEL).write_bytes(b"model")
    (tmp_path / REFERENCE).write_bytes(b"reference")
    (tmp_path / ROWS).write_bytes(b"private")
    audit = dict(manifest={"labels_sha256": {"hr": LABELS}}, manifest_sha256=DATA_PIN)
    (tmp_path / AUDIT).write_text(json.dumps(audit))
    # Substitute pins only in the isolated launcher copy.
    script = (ROOT / SCRIPT).read_text()
    for expected, replacement in ((MODEL_PIN, sha256(b"model").hexdigest()),
                                  (AUDIT_PIN, sha256((tmp_path / AUDIT).read_bytes()).hexdigest()),
                                  ("f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec", sha256(b"reference").hexdigest())):
        assert script.count(expected) == 1
        script = script.replace(expected, replacement)
    (tmp_path / SCRIPT).write_text(script)
    shutil.copymode(ROOT / SCRIPT, tmp_path / SCRIPT)
    (tmp_path / "bin/stat").write_text("""#!/usr/bin/env bash
if [[ ${!#} == personal/* && $FAULT != same ]]; then echo 2
elif [[ ${!#} != / && $FAULT == disk ]]; then echo 3
else echo 1; fi
""")
    (tmp_path / "tpu/run_tpu_dist.sh").write_text(f"#!{sys.executable} -ISB\n" + WORKER)

    def run(*flags, at="native", fault="", **options):
        env = dict(PATH=str(tmp_path / "bin"), HOME=str(tmp_path), PY=sys.executable,
                   COMMIT="abcdef0123456789", SOFTWHERE_SCRATCH=str(SCRATCH), SOFTWHERE_DEVICE="cpu",
                   PACKAGES="fixture", AT=at, FAULT=fault, FREE="3000000", BOOT="12000000")
        return subprocess.run([str(SCRIPT), *flags], cwd=tmp_path, env=env | options,
                              capture_output=True, text=True, timeout=15)
    return run


@pytest.mark.parametrize("group", [GROUP, GROUP + "-r1"])
def test_commands_and_seals(tmp_path, launch, group):
    result = launch() if group == GROUP else launch(WANDB_GROUP=group)
    assert result.returncode == 0, result.stderr
    out = Path("personal") / group
    root = tmp_path / out
    assert (root / "inputs.sha256").read_text() == manifest(tmp_path, [MODEL, AUDIT, REFERENCE])
    assert not (root / ROWS.name).exists()
    for role, args in zip(("native", "fixed"), attempts(tmp_path), strict=True):
        assert args == ["lookwhere/lookthere_eval.py", "--role", role, "--checkpoint", str(MODEL),
                        "--audit", str(AUDIT), "--reference", str(REFERENCE), "--output", str(out / role)]
        assert shlex.split((root / f"{role}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *args]
        assert (root / f"{role}.status").read_text() == "0\n"
        files = [Path(f"{role}.{ext}") for ext in ("command", "log", "status", "wall")]
        files += [Path(role) / name for name in ("metrics.json", "per_image.json")]
        assert (root / f"{role}.sha256").read_text() == manifest(root, files)
    before = snapshot(root)
    shutil.rmtree(tmp_path / SCRATCH / group)
    assert launch(WANDB_GROUP=group).returncode != 0
    assert snapshot(root) == before and len(attempts(tmp_path)) == 2


@pytest.mark.parametrize("fault", ["cleanup", "duplicate", "fatal", "exit", "device", "seeds", "subset",
                                    "checkpoint_sha256", "manifest_sha256", "labels_sha256", "reference_sha256",
                                    "digest", "order", "missing", MODEL.name, AUDIT.name, ROWS.name, REFERENCE.name,
                                    "inputs.sha256", "busy", "low"])
def test_stop_before_fixed(tmp_path, launch, fault):
    result = launch(fault=fault)
    assert result.returncode != 0 and len(attempts(tmp_path)) == 1
    if fault != "busy":
        assert not (tmp_path / "personal" / GROUP / "native.sha256").exists()
    if fault == "exit":
        assert result.returncode == 7


@pytest.mark.parametrize("fault", ["earlier", "threshold", "scores", "reference", "methods", "role",
                                    "digest", "cleanup", ROWS.name])
def test_fixed_must_match_native(tmp_path, launch, fault):
    assert launch(at="fixed", fault=fault).returncode != 0
    assert len(attempts(tmp_path)) == 2
    assert not (tmp_path / "personal" / GROUP / "fixed.sha256").exists()


@pytest.mark.parametrize("target", [MODEL, REFERENCE, AUDIT, ROWS])
def test_bad_inputs(tmp_path, launch, target):
    file = tmp_path / target
    file.write_bytes(b"" if target == ROWS else file.read_bytes() + b"\n")
    assert launch().returncode != 0 and not (tmp_path / "attempted").exists()


def test_guard_before_group_creation(tmp_path, launch):
    assert launch("--smoke").returncode != 0
    assert launch(WANDB_GROUP="../bad").returncode != 0
    with (tmp_path / "personal/tpu-study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert launch().returncode != 0
    (tmp_path / SCRATCH / GROUP).mkdir(parents=True)
    assert launch().returncode != 0
    assert not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("kwargs", [dict(fault="same"), dict(fault="disk"), dict(fault="dirty"),
                                    dict(FREE="2097152"), dict(BOOT="10485760")])
def test_storage_and_checkout_guards(tmp_path, launch, kwargs):
    assert launch(**kwargs).returncode != 0
    assert not (tmp_path / "attempted").exists()
