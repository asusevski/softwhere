"""Offline ViT-S launcher tests with the real study guards and isolated fake workers."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from test_coverage_launcher import ROOT, SCRATCH, manifest
from test_distillation_launcher import setup as setup_tools, snapshot

SCRIPT = Path("tpu/run_vits_study.sh")
GROUP = "vits-abcdef0"
CHECKPOINT = Path("personal/vits-control.safetensors")
PAIR = ("--mode", "matched", "--checkpoint", "pair.pt", "--provenance", "pair.json", "--parity", "parity.pt")
CONTROL = "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d"
PIN = "498073c22538a6e529adbd143dcfa7b51f0ba37970f1b178b06dc6c5c11a2aaa"


WORKER = r"""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
def opt(key):
    return args[args.index(key) + 1]

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

env = os.environ
audit = Path(opt("--audit"))
root = audit.parent
role = "preflight" if "--preflight" in args else opt("--task")
mode = opt("--mode")
fault = env["FAULT"] if role == env["AT"] else ""
with open("calls", "a") as stream:
    print(json.dumps(args), file=stream)
if role != "preflight":
    Path("attempted").touch()
with open("personal/tpu-study.lock") as stream:
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("queue lock missing")
assert root == Path("personal") / env["WANDB_GROUP"]
assert env["HF_HOME"] == "/mnt/data/hf-cache"
assert env["HF_DATASETS_OFFLINE"] == env["HF_HUB_OFFLINE"] == "1"
identity = dict(checkpoint_sha256=digest(opt("--checkpoint")), origin="timm")
errors = dict(ade_overlap="review shared JPEGs between the key and query splits")
if mode == "controls":
    errors["checkpoint"] = "supply a local joint ViT-S checkpoint"
else:
    identity.update(origin="author", provenance_sha256=digest(opt("--provenance")), parity_sha256=digest(opt("--parity")))
if role == "preflight":
    assert env["SOFTWHERE_BACKEND"] == "cpu" and env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert env["WANDB_MODE"] == "disabled" and env["SOFTWHERE_XPROF"] == "0"
    if fault == "exit":
        sys.exit(8)
    evidence = dict(mode=mode, **identity, manifest=json.loads(Path("manifest").read_bytes()),
                    manifest_sha256=digest("manifest"), benchmark_ready=False, evaluator="ViT-S/14",
                    ade_cross_split_duplicates=9, input_errors=errors,
                    verified_data_pins=["hr_labels","ade_labels","manifest"])
    if fault == "pin": evidence["manifest_sha256"] = "0"*64
    if fault == "manifest": evidence["manifest"]["ade_seed"] = 43
    if fault == "partial": evidence["verified_data_pins"].pop()
    if fault == "overlap": evidence["ade_cross_split_duplicates"] = 10
    if fault == "private": evidence["rows"] = {}
    if fault == "checkpoint": evidence["checkpoint_sha256"] = "a"*64
    if fault == "data": errors["hr_test"] = "bad shard"
    if fault != "missing":
        audit.with_suffix(".rows.json").write_text("private inventory")
    audit.write_text(json.dumps(evidence))
    sys.exit(0)

print("==> Launching torchrun --nproc_per_node=4 test")
assert env["SOFTWHERE_BACKEND"] == "tpu" and env["SOFTWHERE_XPROF_STEPS"] == "5"
assert env["SOFTWHERE_XPROF"] == "1"
scratch = Path(env["SOFTWHERE_SCRATCH"]) / root.name
assert Path(env["WANDB_DIR"]) == scratch / "wandb"
assert Path(env["SOFTWHERE_XPROF_DIR"]) == scratch / "xprof"
dest = Path(opt("--output"))
assert dest == root / role
dest.mkdir()
shards = Path(opt("--shard-dir"))
shards.mkdir()
if fault != "leak":
    shards.rmdir()
if role == "ade":
    assert (root / "hr.sha256").is_file()
report = json.loads(audit.read_bytes())
methods = ["grid", "random"] if mode == "controls" else ["lookwhere"]
hr = role == "hr"
cfg = dict(task=role, mode=mode, device="tpu", vits_study=True, architecture="DINOv2 ViT-S/14 reg4",
           width=384, seed=42, grid=37, resolution=518, world_size=4, batch_size=16, batch_per_chip=16,
           workers=4, score_threads=8, neighbors=3 if hr else 20, native_knn=True, deterministic_knn=True,
           query_chunk_size=1024, bank_chunk_size=8192, profile_after_scoring=True,
           budgets=[16,72,128], methods=methods, images=5000 if hr else 22210, train_count=0 if hr else 20210,
           manifest_sha256=report["manifest_sha256"], labels_sha256=report["manifest"]["labels_sha256"][role],
           audit_sha256=digest(audit), **identity)
if fault == "ranks": cfg["world_size"] = 1
if fault == "width": cfg["width"] = 768
if fault == "mode": cfg["mode"] = "matched"
if fault == "seed": cfg["seed"] = 43
if fault == "audit-sha": cfg["audit_sha256"] = "a"*64
if fault == "subset": cfg["images"] -= 1
if fault == "knn": cfg["deterministic_knn"] = False
if fault == "checkpoint": cfg["checkpoint_sha256"] = "a"*64
n = 5000 if hr else 20000
pred = [0]*n
rows, scores = {}, {}
for k in (16,72,128):
    for policy in methods:
        key = f"{policy}_k{k}"
        rows[key] = dict(queries=[1]*5000 if hr else [10]*2000, labels=pred, cpu_labels=pred,
                         labels_sha256=cfg["labels_sha256"], bank_sha256=sha256((key if fault != "duplicate" else "same").encode()).hexdigest())
        scores[key] = dict(queries=n, cpu_changed=int(fault == "cpu"))
        if not hr: scores[key]["keys"] = 202100 if fault == "padding" else 201930
if fault == "policy": rows.pop(key)
data = dest / "per_image.json"
data.write_text(json.dumps(rows))
metrics = dict(config=cfg, per_image_sha256=digest(data), results=scores, extraction_seconds=3., scoring_seconds=2.,
               first_batch_seconds=1., images_per_second=cfg["images"]/3., warmup_seconds=2.)
(dest / "metrics.json").write_text(json.dumps(metrics))
if fault == "digest": data.write_bytes(b"{}")
if fault == "audit": audit.write_text("{}")
if fault == "inventory": audit.with_suffix(".rows.json").write_text("changed")
if fault == "weights": Path(opt("--checkpoint")).write_text("changed")
if fault == "parity": Path(opt("--parity")).write_text("changed")
if fault == "earlier": (root / "hr/metrics.json").write_text("{}")
for rank in (2,0,3,10 if fault == "cleanup" else 1):
    print(f"Completed ViT-S cleanup rank={rank}", end="")
if fault == "fatal": print("SIGSEGV")
if fault == "exit": sys.exit(7)
"""


@pytest.fixture
def launch(tmp_path):
    setup_tools(tmp_path)
    (tmp_path / "personal").mkdir()
    (tmp_path / CHECKPOINT).write_bytes(b"test weights")
    for file in PAIR[3::2]:
        (tmp_path / file).write_bytes(file.encode())
    # Substitute fixture hashes only inside this temporary copy of the script.
    data = dict(ade_seed=42, labels_sha256={"hr": "1"*64, "ade": "2"*64})
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    (tmp_path / "manifest").write_bytes(raw)
    launcher = (ROOT / SCRIPT).read_text()
    assert launcher.count(CONTROL) == launcher.count(PIN) == 1
    launcher = launcher.replace(CONTROL, sha256(b"test weights").hexdigest()).replace(PIN, sha256(raw).hexdigest())
    (tmp_path / SCRIPT).write_text(launcher)
    shutil.copymode(ROOT / SCRIPT, tmp_path / SCRIPT)
    (tmp_path / "bin/stat").write_text("""#!/usr/bin/env bash
if [[ ${!#} == personal/* && $FAULT != same ]]; then echo 2
elif [[ ${!#} != / && $FAULT == disk ]]; then echo 3
else echo 1; fi
""")
    (tmp_path / "lookwhere/vits_eval.py").write_text(WORKER)
    (tmp_path / "tpu/run_tpu_dist.sh").write_text(f"#!{sys.executable} -ISB\n" + WORKER)

    def run(*flags, at="", fault="", **options):
        env = dict(HOME=str(tmp_path), PATH=str(tmp_path / "bin"), PY=sys.executable,
                   SOFTWHERE_SCRATCH=str(SCRATCH), AT=at, FAULT=fault, COMMIT="abcdef0123456789",
                   PACKAGES="fixture", FREE="3000000", BOOT="12000000")
        return subprocess.run([str(SCRIPT), *flags], cwd=tmp_path, env=env | options,
                              capture_output=True, text=True, timeout=15)
    return run


def calls(root):
    path = root / "calls"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("matched", [False, True])
def test_two_roles_and_seals(tmp_path, launch, matched):
    from vits_eval import CONTROL as model_pin, MANIFEST as data_pin, parse_args

    assert (CONTROL, PIN) == (model_pin, data_pin)
    group = GROUP + "-retry" if matched else GROUP
    out = Path("personal") / group
    source = list(PAIR) if matched else ["--mode", "controls", "--checkpoint", str(CHECKPOINT)]
    run = launch(*PAIR, WANDB_GROUP=group) if matched else launch()
    assert run.returncode == 0, run.stderr
    preflight, hr, ade = calls(tmp_path)
    audit = str(out / "audit.json")
    assert preflight == ["--preflight", "--audit", audit, *source]
    assert parse_args(preflight).preflight
    root = tmp_path / out
    assert (root / "audit.rows.json").stat().st_mode & 0o077 == 0
    assert (root / "inputs.sha256").read_text() == manifest(tmp_path, [Path(source[3])])
    for role, command in (("hr", hr), ("ade", ade)):
        assert command == ["lookwhere/vits_eval.py", "--task", role, *source, "--audit", audit,
                           "--shard-dir", str(SCRATCH / group / f"{role}-shards"), "--output", str(out / role)]
        parsed = parse_args(command[1:])
        assert parsed.task == role and parsed.mode == source[1] and parsed.audit == Path(audit)
        assert shlex.split((root / f"{role}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *command]
        assert (root / f"{role}.status").read_text() == "0\n"
        records = [Path(f"{role}.{suffix}") for suffix in ("command", "log", "status", "wall")]
        records += [Path(role) / "metrics.json", Path(role) / "per_image.json"]
        assert (root / f"{role}.sha256").read_text() == manifest(root, records)
        assert not (tmp_path / SCRATCH / group / f"{role}-shards").exists()
    before = snapshot(root)
    assert launch(WANDB_GROUP=group).returncode != 0
    assert snapshot(root) == before and len(calls(tmp_path)) == 3


@pytest.mark.parametrize("fault", ["exit", "pin", "partial", "manifest", "data", "overlap", "private",
                                   "missing", "checkpoint"])
def test_preflight_must_pass_before_worker(tmp_path, launch, fault):
    assert launch(at="preflight", fault=fault).returncode != 0
    assert len(calls(tmp_path)) == 1


@pytest.mark.parametrize("fault", ["fatal", "ranks", "cleanup", "leak", "width", "mode", "seed", "audit-sha",
                                   "subset", "knn", "checkpoint", "policy", "digest", "cpu", "duplicate", "inventory",
                                   "weights", "audit", "exit", "busy", "parity"])
def test_stop_before_ade(tmp_path, launch, fault):
    result = launch(*(PAIR if fault == "parity" else ()), at="hr", fault=fault)
    assert result.returncode != 0
    assert len(calls(tmp_path)) == 2
    if fault != "busy":
        assert not (tmp_path / "personal" / GROUP / "hr.sha256").exists()
    if fault == "exit":
        assert result.returncode == 7


@pytest.mark.parametrize("fault", ["padding", "earlier"])
def test_full_ade_bank_and_immutable_hr(tmp_path, launch, fault):
    assert launch(at="ade", fault=fault).returncode != 0
    assert len(calls(tmp_path)) == 3


def test_preflight_guards(tmp_path, launch):
    for flags in (("--mode", "unsafe"), ("--mode", "matched"), PAIR[:-2], ("--parity", "fixture"),
                  ("--checkpoint", "missing"), ("--limit", "1"), ("--mode", "controls", "--mode", "controls")):
        assert launch(*flags).returncode != 0
    for fault in ("dirty", "disk", "same"):
        assert launch(WANDB_GROUP=fault, fault=fault).returncode != 0
    assert launch(WANDB_GROUP="../unsafe").returncode != 0
    assert launch(WANDB_GROUP="low", FREE="2097152").returncode != 0
    assert launch(WANDB_GROUP="boot", BOOT="10485760").returncode != 0
    with (tmp_path / "personal/tpu-study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert launch().returncode != 0
    (tmp_path / SCRATCH / GROUP).mkdir(parents=True)
    assert launch().returncode != 0
    (tmp_path / CHECKPOINT).write_bytes(b"wrong")
    assert launch(WANDB_GROUP="pin").returncode != 0
    assert calls(tmp_path) == []
