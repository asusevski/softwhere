"""Exercise the real single-host guard with synthetic PR31 workers, entirely offline."""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from test_coverage_launcher import BASE, HEAD, ROOT, SCRATCH, attempts, manifest


SCRIPT = Path("tpu/run_distillation_study.sh")
GROUP = "distill-abcdef0"
OUT = Path("personal") / GROUP
FIRST = ("f42", "c0142", "c0542", "c1042", "c2042", "p0142", "p0542", "p1042", "r42")
SECOND = ("f43", "p1043", "p0543", "p0143", "c2043", "c1043", "c0543", "c0143", "r43")
TRAIN = FIRST + SECOND
TRANSFER = ("hr42", "ade42", "hr43", "ade43")
COEFFICIENTS = {"c01": (.1, 0.), "c05": (.5, 0.), "c10": (1., 0.), "c20": (2., 0.),
                "p01": (0., .1), "p05": (0., .5), "p10": (0., 1.)}


RUNNER = r"""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
env = os.environ
def opt(key):
    return args[args.index(key) + 1]

def digest(data):
    return sha256(data).hexdigest()

dest = Path(opt("--output"))
root, name = dest.parent, dest.name
fault = env["FAULT"] if name == env["AT"] else ""
with open("attempted", "a") as stream:
    print(json.dumps(args), file=stream)
with open("personal/tpu-study.lock") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("worker started without study lock")
scratch = Path(env["SOFTWHERE_SCRATCH"]) / env["WANDB_GROUP"]
assert root == Path("personal") / env["WANDB_GROUP"]
assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == env["SOFTWHERE_XPROF"] == "1"
assert env["SOFTWHERE_XPROF_DIR"] == str(scratch / "xprof") and env["SOFTWHERE_XPROF_STEPS"] == "5"
assert env["WANDB_DIR"] == str(scratch / "wandb") and env["WANDB_DATA_DIR"] == str(scratch / "data")
assert env["WANDB_CACHE_DIR"] == str(scratch / "cache")
print("==> Launching torchrun --nproc_per_node=4 test")
dest.mkdir()
cfg = dict(seed=int(opt("--seed")), device="tpu", world_size=1 if fault == "ranks" else 4)
report = dict(config=cfg)
if args[0] == "lookwhere/stage2_train.py":
    assert "--resume" not in args and Path(opt("--resume-output")) == root / (name + "-resume.pt")
    seed = opt("--seed")
    cfg.update(arm="fixed", transport="fp32", epochs=3, grid=37, k=72, nms_distance=2, foveas=4,
               batch_size=16, workers=4, lr=3e-5, weight_decay=.01, map_weight=1, batch_bytes=16 * 3 * 518**2 * 4,
               train_count=9469, val_count=3925, steps_per_epoch=148, draws_per_epoch=9472,
               train_sha256=digest(b"train"), val_sha256=digest(b"val"),
               checkpoint_sha256=digest(Path(opt("--checkpoint")).read_bytes()),
               head_sha256=digest(Path(opt("--head")).read_bytes()))
    pairing = dict(initial_trainable_sha256=digest(seed.encode()),
                   epoch_order_sha256=[digest(f"{seed}-{i}".encode()) for i in range(3)])
    history = [dict(epoch=i, resolution=37) for i in (1, 2, 3)]
    if "--lambda-cls" in args:
        cls, pat = float(opt("--lambda-cls")), float(opt("--lambda-pat"))
        cfg.update(lambda_cls=cls, lambda_pat=pat)
        for row in history:
            row.update(cls_loss=float(bool(cls)), pat_loss=float(bool(pat)), weighted_cls_loss=cls, weighted_pat_loss=pat)
    data = name.encode()
    report.update(pairing=pairing, history=history, first_epoch=0, profile_after_training=True,
                  checkpoint_sha256=digest(data))
    if fault != "resume":
        Path(opt("--resume-output")).write_bytes(b"epoch two")
    (dest / "weights.pt").write_bytes(b"changed" if fault == "digest" else data)
    if fault == "baseline":
        cfg.update(lambda_cls=0, lambda_pat=0)
    if fault == "partial":
        cfg.pop("lambda_pat")
    if fault == "wrong":
        cfg.update(lambda_cls=0, lambda_pat=.1)
    if fault == "initial":
        pairing["initial_trainable_sha256"] = digest(b"changed")
    if fault == "order":
        pairing["epoch_order_sha256"].reverse()
    if fault == "resumed":
        report["first_epoch"] = 1
    if fault == "loss":
        history[-1]["weighted_cls_loss"] = 2
    if fault == "head":
        Path(opt("--head")).write_bytes(b"changed")
else:
    assert (root / "outputs.sha256").is_file()
    shards = Path(opt("--shard-dir"))
    shards.mkdir()
    if fault not in ("leak", "exit"):
        shards.rmdir()
    sources = {}
    for i, arg in enumerate(args):
        if arg != "--stage2-source":
            continue
        role, path = args[i+1].split("=", 1)
        trained = json.loads((Path(path) / "metrics.json").read_bytes())
        info = trained["config"]
        fields = ("seed", "foveas", "arm", "map_weight", "nms_distance", "transport", "batch_bytes",
                  "lambda_cls", "lambda_pat")
        sources[role] = {k: info[k] for k in fields if k in info}
        sources[role]["weights_sha256"] = trained["checkpoint_sha256"]
    methods = ["lookwhere", "lookwhere_nms", "grid", *(x + "_d2" for x in sources)]
    images, train = (5000, 0) if opt("--task") == "hr" else (22210, 20210)
    cfg.update(task=opt("--task"), distillation_study="--distillation-study" in args, sparsity_study=True,
               images=images, train_count=train, batch_per_chip=16, workers=4, score_threads=8,
               checkpoint_sha256=info["checkpoint_sha256"], profile_after_scoring=True,
               selector_dtype="float32", extractor="shared frozen LookWhere", neighbors=3 if opt("--task") == "hr" else 20,
               bootstrap_draws=20000, bootstrap_analysis="offline",
               methods=methods, stage2=sources, distances=[2], budgets=[72], native_nms=True, compile=True,
               native_knn=True, deterministic_knn=True, query_chunk_size=1024, bank_chunk_size=8192)
    if fault == "source-order":
        sources["f42"] = sources.pop("f42")
    if fault == "provenance":
        del sources["c0142"]["lambda_pat"]
    if fault == "source":
        sources["r42"]["weights_sha256"] = sources["f42"]["weights_sha256"]
    if fault == "study":
        cfg["task_gradient_study"] = True
    if fault == "weights":
        (root / "r43/weights.pt").write_bytes(b"other")
    report["results"] = {m + "_k72": {} for m in methods}
    data = json.dumps(report["results"]).encode()
    report["per_image_sha256"] = digest(data)
    (dest / "per_image.json").write_bytes(b"{}" if fault == "per-image" else data)
    for rank in (2, 0, 3, 10 if fault == "cleanup" else 1):
        print(f"Completed sparsity cleanup rank={rank}", end="")
(dest / "metrics.json").write_text(json.dumps(report))
if fault == "crash":
    print("SIGSEGV")
if fault == "exit":
    sys.exit(7)
"""


def setup(root):
    tools = root / "bin"
    tools.mkdir()
    for name in ("awk", "bash", "cmp", "date", "dirname", "flock", "grep", "mkdir", "sha256sum"):
        (tools / name).symlink_to(shutil.which(name))
    for name, body in {
        "git": 'case $1 in diff) [[ $FAULT != dirty ]] ;; rev-parse) echo "$COMMIT" ;; *) exit 2 ;; esac',
        "uv": '[[ "$*" == "pip freeze" ]]; echo "$PACKAGES"',
        "pgrep": 'if [[ $FAULT == busy && -f attempted ]]; then exit 0; fi; exit 1',
        "df": 'if [[ $3 == personal/* ]]; then echo "fs 0 0 $FREE"; else echo "fs 0 0 $BOOT"; fi',
        "stat": 'if [[ $FAULT == disk && ${!#} != / ]]; then echo 2; else echo 1; fi',
    }.items():
        path = tools / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)
    (root / "uv.lock").write_text("fixture")
    (root / "lookwhere").mkdir()
    for path in (BASE, HEAD):
        (root / path).write_bytes(path.name.encode())
    (root / "tpu").mkdir()
    for path in (SCRIPT, "tpu/study.sh", "tpu/distillation_study.py", "lookwhere/distillation_protocol.py"):
        shutil.copy(ROOT / path, root / path)
    runner = root / "tpu/run_tpu_dist.sh"
    runner.write_text(f"#!{sys.executable} -ISB\n" + RUNNER)
    runner.chmod(0o755)


def launch(root, *flags, at="", fault="", group=None, **overrides):
    env = dict(HOME=str(root), PATH=str(root / "bin"), PY=sys.executable, SOFTWHERE_SCRATCH=str(SCRATCH),
               AT=at, FAULT=fault, COMMIT="abcdef0123456789", PACKAGES="torch==test", FREE="30000000", BOOT="15000000")
    if group is not None:
        env["WANDB_GROUP"] = group
    return subprocess.run([str(SCRIPT), *flags], cwd=root, env=env | overrides,
                          capture_output=True, text=True, timeout=40)


def names(root):
    return [Path(argv[-1]).name for argv in attempts(root)]


def snapshot(root):
    return {p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}


def test_full_serial_queue_and_real_parsers(tmp_path):
    from distillation_protocol import validate_distillation_sources
    from stage2_train import parse_args as parse_training
    from stage2_transfer import _source, methods
    from transfer_eval import parse_args as parse_transfer

    setup(tmp_path)
    result = launch(tmp_path)
    assert result.returncode == 0, result.stderr
    root, scratch = tmp_path / OUT, SCRATCH / GROUP
    assert (root / "inputs.sha256").read_text() == manifest(tmp_path, [BASE, HEAD])
    finals = [Path(role) / f for role in TRAIN for f in ("weights.pt", "metrics.json")]
    assert (root / "outputs.sha256").read_text() == manifest(root, finals)
    checkpoint = sha256((tmp_path / BASE).read_bytes()).hexdigest()
    for name, argv in zip(TRAIN + TRANSFER, attempts(tmp_path), strict=True):
        assert (root / f"{name}.status").read_text() == "0\n"
        assert (root / f"{name}.sha256").is_file()
        assert shlex.split((root / f"{name}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *argv]
        assert argv[-2:] == ["--output", str(OUT / name)]
        if name in TRAIN:
            args = parse_training(argv[1:])
            coefficients = COEFFICIENTS.get(name[:-2])
            assert (args.lambda_cls, args.lambda_pat) == (coefficients or (0., 0.))
            assert ("--lambda-cls" in argv) == ("--lambda-pat" in argv) == bool(coefficients)
            assert args.seed == int(name[-2:]) and args.resume is None
            assert args.resume_output == OUT / f"{name}-resume.pt"
            assert args.checkpoint == BASE and args.head == HEAD and args.arm == "fixed"
            assert args.epochs == 3 and args.lr == 3e-5 and args.map_weight == 1
            assert args.batch_size == 16 and args.workers == 4 and args.transport == "fp32"
            assert args.profile_after_training and not args.native_nms and not args.compile
            assert not args.stop_task_gradient and not args.coverage_weight and not args.fresh_head
        else:
            args = parse_transfer(argv[1:])
            sources = FIRST if name.endswith("42") else SECOND
            assert tuple(args.stage2_source) == sources and args.seed == 42 and args.task == name[:-2]
            assert args.distillation_study and not args.sparsity_study and not args.task_gradient_study
            assert args.budgets == [72] and args.distances == [2] and args.limit is None
            assert args.native_nms and args.compile and args.native_knn and args.deterministic_knn
            assert (args.query_chunk_size, args.bank_chunk_size) == (1024, 8192)
            assert (args.score_threads, args.workers, args.batch_size) == (8, 4, 16)
            assert args.shard_dir == scratch / f"{name}-shards"
            assert not (tmp_path / args.shard_dir).exists()
            config = json.loads((root / name / "metrics.json").read_bytes())["config"]
            assert config["methods"] == methods(sources, (2,))
            assert config["stage2"] == {role: _source(root / role, checkpoint)[1] for role in sources}
            validate_distillation_sources(config["stage2"])
    before = snapshot(root)
    assert launch(tmp_path).returncode != 0
    assert launch(tmp_path, "--continue").returncode == 0
    assert snapshot(root) == before and names(tmp_path) == list(TRAIN + TRANSFER)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("trained")
    setup(root)
    result = launch(root, "--training-only")
    assert result.returncode == 0, result.stderr
    assert names(root) == list(TRAIN)
    return root


def test_interrupted_training_restarts_only_unfinished_role(tmp_path):
    setup(tmp_path)
    group = GROUP + "-r1"
    out = tmp_path / "personal" / group
    assert launch(tmp_path, at="c0142", fault="exit", group=group).returncode == 7
    before = snapshot(out / "f42")
    assert launch(tmp_path, "--transfer-only", group=group).returncode != 0
    result = launch(tmp_path, "--continue", "--training-only", group=group)
    assert result.returncode == 0, result.stderr
    assert snapshot(out / "f42") == before
    assert names(tmp_path) == ["f42", "c0142", *TRAIN[1:]]
    saved, = out.glob("interrupted-c0142-*")
    assert (saved / "c0142.status").read_text() == "7\n"
    assert (saved / "c0142-resume.pt").read_bytes() == b"epoch two"
    assert attempts(tmp_path)[1] == attempts(tmp_path)[2]


def test_split_and_interrupted_transfer(tmp_path, trained):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    out = tmp_path / OUT
    before = snapshot(out)
    assert launch(tmp_path, "--transfer-only", at="ade42", fault="exit").returncode == 7
    # Simulate an interruption before the trial status was recorded.
    (out / "ade42.status").unlink()
    result = launch(tmp_path, "--continue", "--transfer-only")
    assert result.returncode == 0, result.stderr
    assert names(tmp_path) == [*TRAIN, "hr42", "ade42", *TRANSFER[1:]]
    assert before.items() <= snapshot(out).items()
    saved, = out.glob("interrupted-ade42-*")
    assert (saved / "ade42.log").is_file() and (tmp_path / SCRATCH / GROUP / saved.name).is_dir()


@pytest.mark.parametrize("fault", ["cleanup", "leak", "source", "source-order", "provenance", "study", "per-image", "weights"])
def test_invalid_transfer_stops_queue(tmp_path, trained, fault):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    assert launch(tmp_path, "--transfer-only", at="hr42", fault=fault).returncode != 0
    assert names(tmp_path) == [*TRAIN, "hr42"]
    assert not (tmp_path / OUT / "hr42.sha256").exists()


@pytest.mark.parametrize("fault", ["ranks", "crash", "resume", "digest", "baseline", "resumed", "head",
                                   "partial", "wrong", "initial", "order", "loss", "busy"])
def test_training_fails_closed(tmp_path, fault):
    setup(tmp_path)
    at = "c0142" if fault in {"partial", "wrong", "initial", "order", "loss"} else "f42"
    assert launch(tmp_path, at=at, fault=fault).returncode != 0
    assert names(tmp_path) == (["f42", "c0142"] if at == "c0142" else ["f42"])


@pytest.mark.parametrize("changed", ["f42/weights.pt", "f42/metrics.json", "f42-resume.pt", "f42.log", "f42.status",
                                     "outputs.sha256", "inputs.sha256", "lock.sha256", "packages.txt", "commit"])
def test_continuation_refuses_modified_receipts(tmp_path, trained, changed):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    path = tmp_path / OUT / changed
    path.write_bytes(path.read_bytes() + b"changed")
    before = snapshot(tmp_path / OUT)
    assert launch(tmp_path, "--continue").returncode != 0
    assert names(tmp_path) == list(TRAIN) and snapshot(tmp_path / OUT) == before


def test_continue_requires_same_commit_inputs_and_intact_prefix(tmp_path, trained):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    assert launch(tmp_path, "--continue", COMMIT="abcdef0123456780").returncode != 0
    assert launch(tmp_path, "--continue", PACKAGES="another").returncode != 0
    (tmp_path / HEAD).write_bytes(b"unexpected")
    assert launch(tmp_path, "--continue").returncode != 0
    (tmp_path / HEAD).write_bytes(HEAD.name.encode())
    (tmp_path / OUT / "f42.sha256").unlink()
    assert launch(tmp_path, "--continue").returncode != 0
    assert names(tmp_path) == list(TRAIN)


def test_interruption_after_zero_before_receipt(tmp_path, trained):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    out = tmp_path / OUT
    receipt = out / "r43.sha256"
    proof = receipt.read_bytes()
    receipt.unlink()
    before = snapshot(out)
    result = launch(tmp_path, "--continue", "--training-only", FREE="3000000")
    assert result.returncode == 0, result.stderr
    assert receipt.read_bytes() == proof and before.items() <= snapshot(out).items()
    assert names(tmp_path) == list(TRAIN)


def test_guards_before_first_worker(tmp_path):
    setup(tmp_path)
    for flags in (("--invalid",), ("--training-only", "--transfer-only"), ("--continue",), ("--transfer-only",)):
        assert launch(tmp_path, *flags).returncode != 0
    assert launch(tmp_path, group="../unsafe").returncode != 0
    assert launch(tmp_path, fault="dirty").returncode != 0
    assert launch(tmp_path, group="disk", fault="disk").returncode != 0
    assert launch(tmp_path, group="out", FREE="25000000").returncode != 0
    assert launch(tmp_path, group="boot", BOOT="10485760").returncode != 0
    assert not (tmp_path / "attempted").exists()
