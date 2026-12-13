"""Exercise the real quota queue and study guards with a local synthetic PR26 group."""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path("tpu/run_quota_study.sh")
BASE = Path("lookwhere/lookwhere_dinov2.pt")
HEAD = Path("lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
PRIOR = Path("personal/coverage-0a5fdbd")
REVISION = "0a5fdbd1e4e49a6c8a43b648f60f04f220ed4b9b"
GROUP = "quota-abcdef0"
SCRATCH = Path("scratch disk")
OLD = ("f42", "c42", "c43", "f43")
NEW = ("q42", "s42", "s43", "q43")
TRANSFER = ("hr72", "ade72")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest(root, roles):
    return "".join(f"{digest(root / role / name)}  {role}/{name}\n"
                   for role in roles for name in ("weights.pt", "metrics.json"))


def make_prior(tmp):
    root = tmp / PRIOR
    root.mkdir(parents=True)
    (root / "commit").write_text(REVISION + "\n")
    (root / "inputs.sha256").write_text("".join(f"{digest(tmp / p)}  {p}\n" for p in (BASE, HEAD)))
    for role in OLD:
        (root / role).mkdir()
        (root / f"{role}.status").write_text("0\n")
        weights = root / role / "weights.pt"
        weights.write_bytes(role.encode())
        seed = int(role[1:])
        cfg = dict(arm="fixed", seed=seed, transport="fp32", epochs=3, grid=37, k=72,
                   nms_distance=2, foveas=4, batch_size=16, workers=4, lr=3e-5, weight_decay=.01,
                   map_weight=1, world_size=4, batch_bytes=16 * 3 * 518**2 * 4,
                   checkpoint_sha256=digest(tmp / BASE), head_sha256=digest(tmp / HEAD),
                   train_sha256="a" * 64, val_sha256="b" * 64)
        history = [dict(epoch=i, resolution=37) for i in (1, 2, 3)]
        if role.startswith("c"):
            cfg.update(coverage_weight=.1, coverage_temperature=.25)
            for row in history:
                row.update(coverage_kl=1.5)
        pairing = dict(initial_trainable_sha256=sha256(str(seed).encode()).hexdigest(),
                       epoch_order_sha256=[sha256(f"{seed}-{i}".encode()).hexdigest() for i in range(3)])
        report = dict(config=cfg, history=history, pairing=pairing, first_epoch=0,
                      profile_after_training=True, checkpoint_sha256=digest(weights))
        (root / role / "metrics.json").write_text(json.dumps(report) + "\n")
    (root / "outputs.sha256").write_text(manifest(root, OLD))


RUNNER = r"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

argv = sys.argv[1:]
def opt(key):
    return argv[argv.index(key) + 1]

dest = Path(opt("--output"))
root, name = dest.parent, dest.name
assert root == Path("personal") / os.environ["WANDB_GROUP"]
prior = Path(os.environ["PRIOR"])
fault = os.environ["FAULT"] if name == os.environ["AT"] else ""
with open("attempted", "a") as stream:
    print(json.dumps(argv), file=stream)
print("==> Launching torchrun --nproc_per_node=4 test")
dest.mkdir()
if argv[0] == "lookwhere/stage2_train.py":
    report = json.loads((root / ("c" + opt("--seed")) / "metrics.json").read_bytes())
    cfg = report["config"]
    cfg.update(coverage_assignment=opt("--coverage-assignment"), coverage_weight=float(opt("--coverage-weight")))
    data = name.encode()
    report["checkpoint_sha256"] = sha256(data).hexdigest()
    (dest / "weights.pt").write_bytes(b"corrupt" if fault == "digest" else data)
    if fault != "resume":
        Path(opt("--resume-output")).write_bytes(b"epoch 2")
    if fault == "pair":
        report["pairing"]["epoch_order_sha256"].reverse()
    if fault == "init":
        report["pairing"]["initial_trainable_sha256"] = "c" * 64
    if fault == "assignment":
        cfg["coverage_assignment"] = "spatial"
    if fault == "split":
        cfg["train_sha256"] = "c" * 64
    if fault == "history":
        report["history"][-1].pop("coverage_kl")
    if fault == "head":
        Path(opt("--head")).write_bytes(b"changed")
else:
    report = dict(config=dict(world_size=1 if fault == "ranks" else 4))
    for rank in (0, 3, 2, 2 if fault == "cleanup" else 1):
        print(f"Completed sparsity cleanup rank={rank}", end="")
(dest / "metrics.json").write_text(json.dumps(report))
if fault.startswith("prior/"):
    (prior / fault[6:]).write_bytes(b"changed")
if fault.startswith("out/"):
    (root / fault[4:]).write_bytes(b"changed")
if fault == "crash":
    print("SLICE_FAILURE_CHIP_DRIVER_ERROR")
if fault == "exit":
    sys.exit(7)
"""


@pytest.fixture
def launch(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("awk", "bash", "cmp", "cp", "date", "dirname", "grep", "mkdir", "sha256sum"):
        (tools / name).symlink_to(shutil.which(name))
    for name, body in {
        "git": 'case $1 in diff) : ;; rev-parse) echo abcdef0123456789 ;; *) exit 2 ;; esac',
        "uv": '[[ "$*" == "pip freeze" ]]',
        "pgrep": 'if [[ $FAULT == busy && -f attempted ]]; then exit 0; fi; exit 1',
        "flock": '[[ "$*" == "-n 9" ]]',
        "df": 'echo "fs 0 0 20000000"',
        "stat": 'if [[ $FAULT == disk && ${!#} != / ]]; then echo 2; else echo 1; fi',
    }.items():
        path = tools / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)
    (tmp_path / "uv.lock").write_text("fixture")
    (tmp_path / "lookwhere").mkdir()
    for path in (BASE, HEAD):
        (tmp_path / path).write_bytes(path.name.encode())
    make_prior(tmp_path)
    (tmp_path / "tpu").mkdir()
    for path in (SCRIPT, Path("tpu/study.sh")):
        shutil.copy(ROOT / path, tmp_path / path)
    runner = tmp_path / "tpu/run_tpu_dist.sh"
    runner.write_text(f"#!{sys.executable} -ISB\n" + RUNNER)
    runner.chmod(0o755)

    def run(*args, at="", fault="", group=None):
        env = dict(PATH=str(tools), PY=sys.executable, HOME=str(tmp_path), SOFTWHERE_SCRATCH=str(SCRATCH),
                   PRIOR=str(PRIOR), SOFTWHERE_KNN_TILE="512x16384", AT=at, FAULT=fault)
        if group is not None:
            env["WANDB_GROUP"] = group
        return subprocess.run([str(SCRIPT), *args], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=20)
    return run


def attempts(tmp):
    return [json.loads(line) for line in (tmp / "attempted").read_text().splitlines()]


@pytest.mark.parametrize("group", [None, "quota-abcdef0-r1"])
def test_paired_quota_queue(tmp_path, launch, group):
    from stage2_train import parse_args as parse_training
    from transfer_eval import parse_args as parse_transfer

    prior = tmp_path / PRIOR
    before = manifest(prior, OLD)
    result = launch(PRIOR, group=group)
    assert result.returncode == 0, result.stderr
    out = Path("personal") / (group or GROUP)
    root, scratch = tmp_path / out, SCRATCH / out.name
    assert (root / "inputs.sha256").read_bytes() == (prior / "inputs.sha256").read_bytes()
    assert (root / "prior.commit").read_text() == REVISION + "\n"
    assert (root / "prior.sha256").read_text() == before == manifest(prior, OLD)
    assert (root / "outputs.sha256").read_text() == manifest(root, NEW)
    for name in OLD:
        assert list(root.glob(name + ".*")) == []
        assert list((root / name).iterdir()) == [root / name / "metrics.json"]
        report = root / name / "metrics.json"
        assert report.read_bytes() == (prior / name / "metrics.json").read_bytes()
        assert not report.samefile(prior / name / "metrics.json")
    for name, argv in zip(NEW + TRANSFER, attempts(tmp_path), strict=True):
        assert (root / f"{name}.status").read_text().strip() == "0"
        assert shlex.split((root / f"{name}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *argv]
        if name in NEW:
            assignment = "rank" if name.startswith("q") else "spatial"
            args = parse_training(argv[1:])
            assert not args.native_nms and not args.compile and args.resume is None
            assert args.coverage_assignment == assignment and args.coverage_weight == .1
            assert argv == [
                "lookwhere/stage2_train.py", "--checkpoint", str(BASE), "--head", str(HEAD),
                "--arm", "fixed", "--profile-after-training", "--epochs", "3", "--lr", "3e-5",
                "--map-weight", "1", "--batch-size", "16", "--workers", "4", "--seed", name[1:],
                "--transport", "fp32", "--resume-output", str(scratch / f"{name}-resume.pt"),
                "--coverage-weight", "0.1", "--coverage-assignment", assignment, "--output", str(out / name),
            ]
        else:
            args = parse_transfer(argv[1:])
            assert args.quota_study and not args.sparsity_study and not args.coverage_study and args.limit is None
            assert tuple(args.stage2_source) == OLD + NEW
            assert argv == [
                "lookwhere/transfer_eval.py", "--task", name[:-2],
                *(x for role in OLD + NEW for x in ("--stage2-source", f"{role}={(PRIOR if role in OLD else out) / role}")),
                "--distances", "2", "--budgets", "72", "--seed", "42", "--native-nms", "--compile",
                "--native-knn", "--deterministic-knn", "--query-chunk-size", "1024",
                "--bank-chunk-size", "8192", "--score-threads", "8", "--batch-size", "16",
                "--workers", "4", "--shard-dir", str(scratch / f"{name}-shards"),
                "--quota-study", "--output", str(out / name),
            ]
    assert launch(PRIOR, group=group).returncode != 0
    assert len(attempts(tmp_path)) == 6


@pytest.mark.parametrize("fault", [
    "commit", "inputs.sha256", "outputs.sha256", "f43.status", "c43/weights.pt", "c42/metrics.json",
    "rehashed", "pair", "assignment", "initial",
])
def test_reject_invalid_prior_before_setup(tmp_path, launch, fault):
    prior = tmp_path / PRIOR
    if fault == "initial":
        (tmp_path / HEAD).write_bytes(b"changed")
    elif fault in ("rehashed", "pair", "assignment"):
        path = prior / "c42/metrics.json"
        report = json.loads(path.read_bytes())
        if fault == "rehashed":
            (prior / "c42/weights.pt").write_bytes(b"new weights")
        elif fault == "pair":
            report["pairing"]["initial_trainable_sha256"] = "c" * 64
        else:
            report["config"]["coverage_assignment"] = "rank"
        path.write_text(json.dumps(report))
        (prior / "outputs.sha256").write_text(manifest(prior, OLD))
    else:
        path = prior / fault
        # A change to whitespace in an otherwise valid report must break the manifest.
        path.write_bytes(path.read_bytes() + (b"\n" if path.suffix == ".json" else b"changed"))
    assert launch(PRIOR).returncode != 0
    assert not (tmp_path / "personal" / GROUP).exists()
    assert not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("fault", [
    "resume", "digest", "assignment", "pair", "init", "split", "history", "head", "busy", "crash",
    "prior/f43/weights.pt", "out/f42/metrics.json",
])
def test_stop_after_bad_fit_or_drift(tmp_path, launch, fault):
    assert launch(PRIOR, at="q42", fault=fault).returncode != 0
    assert len(attempts(tmp_path)) == 1
    assert not (tmp_path / "personal" / GROUP / "outputs.sha256").exists()


@pytest.mark.parametrize("at,fault", [
    ("hr72", "cleanup"), ("hr72", "ranks"), ("hr72", "exit"), ("hr72", "prior/outputs.sha256"),
    ("ade72", "prior/c43/weights.pt"), ("ade72", "out/f43/metrics.json"), ("ade72", "out/q42/weights.pt"),
    ("ade72", "out/prior.sha256"), ("ade72", "out/outputs.sha256"), ("ade72", "cleanup"),
])
def test_guard_both_transfers_including_last_postcheck(tmp_path, launch, at, fault):
    result = launch(PRIOR, at=at, fault=fault)
    assert result.returncode != 0
    assert len(attempts(tmp_path)) == 5 + TRANSFER.index(at)
    if fault == "cleanup":
        assert f"Missing {at} cleanup for rank 1" in result.stderr
    if fault in ("ranks", "exit"):
        assert result.returncode == (7 if fault == "exit" else 15)


@pytest.mark.parametrize("path,count", [("q42-resume.pt", 0), ("hr72-shards", 4)])
def test_preserve_stale_scratch(tmp_path, launch, path, count):
    stale = tmp_path / SCRATCH / GROUP / path
    stale.parent.mkdir(parents=True)
    stale.symlink_to("missing")
    result = launch(PRIOR)
    assert result.returncode != 0 and path in result.stderr
    assert stale.is_symlink()
    if count:
        assert len(attempts(tmp_path)) == count
    else:
        assert not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("args,options", [
    ([], {}), ([PRIOR, PRIOR], {}), (["missing"], {}), ([PRIOR], {"group": "../bad"}), ([PRIOR], {"fault": "disk"}),
])
def test_bad_invocation_or_scratch_device(tmp_path, launch, args, options):
    assert launch(*args, **options).returncode != 0
    assert not (tmp_path / "attempted").exists()
