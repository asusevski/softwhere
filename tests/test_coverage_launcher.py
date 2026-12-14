"""Run the real coverage queue and study guards against an isolated fake runner."""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path("tpu/run_coverage_study.sh")
BASE = Path("lookwhere/lookwhere_dinov2.pt")
HEAD = Path("lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
GROUP = "coverage-abcdef0"
TRAIN = ("f42", "c42", "c43", "f43")
TRANSFER = ("hr72", "ade72")
SCRATCH = Path("scratch disk")


RUNNER = r"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
def opt(key):
    return args[args.index(key) + 1]

dest = Path(opt("--output"))
role = dest.name
assert dest.parent == Path("personal") / os.environ["WANDB_GROUP"]
fault = os.environ["FAULT"] if role == os.environ["AT"] else ""
with open("attempted", "a") as stream:
    print(json.dumps(args), file=stream)
print("==> Launching torchrun --nproc_per_node=4 test")
dest.mkdir()
cfg = dict(world_size=1 if fault == "ranks" else 4)
report = dict(config=cfg)
if args[0] == "lookwhere/stage2_train.py":
    base, head = Path(opt("--checkpoint")), Path(opt("--head"))
    seed = int(opt("--seed"))
    cfg.update(arm="fixed", seed=seed, transport="fp32", epochs=3, grid=37, k=72,
               nms_distance=2, foveas=4, batch_size=16, workers=4, lr=3e-5, weight_decay=.01,
               map_weight=1, batch_bytes=16 * 3 * 518**2 * 4,
               checkpoint_sha256=sha256(base.read_bytes()).hexdigest(),
               head_sha256=sha256(head.read_bytes()).hexdigest(),
               train_sha256="train", val_sha256="val")
    history = [dict(epoch=i, resolution=37) for i in (1, 2, 3)]
    if "--coverage-weight" in args:
        cfg.update(coverage_weight=float(opt("--coverage-weight")), coverage_temperature=.25)
        for row in history:
            row.update(coverage_kl=1.5)
    pairing = dict(initial_trainable_sha256=str(seed), epoch_order_sha256=["a", "b", "c"])
    weights = role.encode()
    report.update(history=history, pairing=pairing, first_epoch=0, profile_after_training=True,
                  checkpoint_sha256=sha256(weights).hexdigest())
    if fault != "resume":
        Path(opt("--resume-output")).write_bytes(b"epoch 2")
    if fault != "missing":
        (dest / "weights.pt").write_bytes(b"corrupted" if fault == "digest" else weights)
    if fault == "head":
        head.write_bytes(b"changed")
    if fault == "pair":
        pairing["epoch_order_sha256"].reverse()
    if fault == "temperature":
        cfg["coverage_temperature"] = .5
    if fault == "baseline":
        cfg["coverage_weight"] = 0
    if fault == "history":
        history[-1].pop("coverage_kl")
else:
    # PR25 often logged multiple cleanup markers on one line.
    for rank in (0, 3, 2, 2 if fault == "cleanup" else 1):
        print(f"Completed sparsity cleanup rank={rank}", end="")
    if fault in ("weights.pt", "metrics.json"):
        (dest.parent / "c43" / fault).write_bytes(b"changed")
    if fault == "manifest":
        (dest.parent / "outputs.sha256").write_text("")
(dest / "metrics.json").write_text(json.dumps(report))
if fault == "crash":
    print("SLICE_FAILURE_CHIP_DRIVER_ERROR")
if fault == "exit":
    sys.exit(7)
"""


@pytest.fixture
def launch(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("awk", "bash", "cmp", "date", "dirname", "grep", "mkdir", "sha256sum"):
        (tools / name).symlink_to(shutil.which(name))
    for name, body in {
        "git": 'case $1 in diff) : ;; rev-parse) echo abcdef0123456789 ;; *) exit 2 ;; esac',
        "uv": '[[ "$*" == "pip freeze" ]]',
        "pgrep": "exit 1",
        "flock": '[[ "$*" == "-n 9" ]]',
        "df": 'echo "fs 0 0 20000000"',
    }.items():
        path = tools / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)
    (tmp_path / "uv.lock").write_text("fixture")
    (tmp_path / "lookwhere").mkdir()
    for path in (BASE, HEAD):
        (tmp_path / path).write_bytes(path.name.encode())
    (tmp_path / "tpu").mkdir()
    for path in (SCRIPT, Path("tpu/study.sh")):
        shutil.copy(ROOT / path, tmp_path / path)
    runner = tmp_path / "tpu/run_tpu_dist.sh"
    runner.write_text(f"#!{sys.executable} -ISB\n" + RUNNER)
    runner.chmod(0o755)

    def run(*args, at="", fault="", group=None):
        env = dict(HOME=str(tmp_path), PATH=str(tools), PY=sys.executable,
                   SOFTWHERE_SCRATCH=str(SCRATCH), SOFTWHERE_KNN_TILE="512x16384",
                   AT=at, FAULT=fault)
        if group is not None:
            env["WANDB_GROUP"] = group
        return subprocess.run([str(SCRIPT), *args], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=15)

    return run


def manifest(root, paths):
    return "".join(f"{sha256((root / p).read_bytes()).hexdigest()}  {p}\n" for p in paths)


def attempts(tmp_path):
    return [json.loads(line) for line in (tmp_path / "attempted").read_text().splitlines()]


@pytest.mark.parametrize("group", [None, "coverage-abcdef0-r1", "another_safe-group"])
def test_paired_training_and_full_transfer(tmp_path, launch, group):
    from stage2_train import parse_args as parse_training
    from transfer_eval import parse_args as parse_transfer

    result = launch(group=group)
    assert result.returncode == 0, result.stderr
    out = Path("personal") / (group or GROUP)
    scratch = SCRATCH / out.name
    root = tmp_path / out
    assert (root / "inputs.sha256").read_text() == manifest(tmp_path, [BASE, HEAD])
    finals = [Path(role) / f for role in TRAIN for f in ("weights.pt", "metrics.json")]
    assert (root / "outputs.sha256").read_text() == manifest(root, finals)
    for name, argv in zip(TRAIN + TRANSFER, attempts(tmp_path), strict=True):
        assert (root / f"{name}.status").read_text().strip() == "0"
        assert shlex.split((root / f"{name}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *argv]
        if name in TRAIN:
            args = parse_training(argv[1:])
            assert args.coverage_weight == (0.1 if name.startswith("c") else 0)
            assert not args.native_nms and not args.compile and args.resume is None
            assert argv == [
                "lookwhere/stage2_train.py", "--checkpoint", str(BASE), "--head", str(HEAD),
                "--arm", "fixed", "--profile-after-training", "--epochs", "3", "--lr", "3e-5",
                "--map-weight", "1", "--batch-size", "16", "--workers", "4", "--seed", name[1:],
                "--transport", "fp32", "--resume-output", str(scratch / f"{name}-resume.pt"),
                *(["--coverage-weight", "0.1"] if name.startswith("c") else []),
                "--output", str(out / name),
            ]
        else:
            args = parse_transfer(argv[1:])
            assert args.coverage_study and not args.sparsity_study and args.limit is None
            assert list(args.stage2_source) == list(TRAIN)
            assert argv == [
                "lookwhere/transfer_eval.py", "--task", name[:-2],
                *(item for role in TRAIN for item in ("--stage2-source", f"{role}={out / role}")),
                "--distances", "2", "--budgets", "72", "--seed", "42", "--native-nms", "--compile",
                "--native-knn", "--deterministic-knn", "--query-chunk-size", "1024",
                "--bank-chunk-size", "8192", "--score-threads", "8", "--batch-size", "16",
                "--workers", "4", "--shard-dir", str(scratch / f"{name}-shards"),
                "--coverage-study", "--output", str(out / name),
            ]
    assert launch(group=group).returncode != 0
    assert len(attempts(tmp_path)) == 6


@pytest.mark.parametrize("at,fault,count", [
    ("f42", "head", 1), ("f43", "head", 4), ("c42", "missing", 2), ("f42", "resume", 1),
    ("c43", "digest", 4), ("c43", "temperature", 4), ("f42", "baseline", 4),
    ("c42", "history", 4), ("f43", "pair", 4), ("c43", "crash", 3),
])
def test_bad_training_never_seals_or_transfers(tmp_path, launch, at, fault, count):
    assert launch(at=at, fault=fault).returncode != 0
    assert len(attempts(tmp_path)) == count
    assert not (tmp_path / "personal" / GROUP / "outputs.sha256").exists()


@pytest.mark.parametrize("at", TRANSFER)
@pytest.mark.parametrize("fault", ["weights.pt", "metrics.json", "manifest", "cleanup", "ranks", "crash", "exit"])
def test_transfer_failure_including_final_postcheck(tmp_path, launch, at, fault):
    result = launch(at=at, fault=fault)
    assert result.returncode != 0
    assert len(attempts(tmp_path)) == 5 + TRANSFER.index(at)
    if fault == "cleanup":
        assert f"Missing {at} cleanup for rank 1" in result.stderr
    if fault in ("ranks", "crash", "exit"):
        status = (tmp_path / "personal" / GROUP / f"{at}.status").read_text()
        assert result.returncode == int(status) == (7 if fault == "exit" else 15)
        # Even a failed command must be bracketed by successful source checks.
        assert result.stdout.count("f42/weights.pt: OK") == 3 + 2 * TRANSFER.index(at)


@pytest.mark.parametrize("path,count", [("c42-resume.pt", 1), ("ade72-shards", 5)])
def test_stale_scratch_is_preserved(tmp_path, launch, path, count):
    stale = tmp_path / SCRATCH / GROUP / path
    stale.parent.mkdir(parents=True)
    stale.symlink_to("missing")
    result = launch()
    assert result.returncode != 0 and path in result.stderr
    assert stale.is_symlink() and len(attempts(tmp_path)) == count


@pytest.mark.parametrize("args,group", [(["other"], None), ([], "../unsafe"), ([], "")])
def test_bad_invocation_stops_before_setup(tmp_path, launch, args, group):
    assert launch(*args, group=group).returncode != 0
    assert not (tmp_path / "attempted").exists()
    assert not (tmp_path / "personal").exists()
