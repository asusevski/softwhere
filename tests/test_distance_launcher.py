"""Run the PR32 queue locally with real study guards and synthetic workers."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from test_coverage_launcher import BASE, HEAD, ROOT, SCRATCH, attempts, manifest
from test_distillation_launcher import names, setup as setup_tools, snapshot


SCRIPT = Path("tpu/run_distance_study.sh")
GROUP = "distance-abcdef0"
OUT = Path("personal") / GROUP
TRAIN = ("t142", "t242", "t342", "t343", "t243", "t143")
TRANSFER = ("hr42", "ade42", "hr43", "ade43")


RUNNER = r"""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
def opt(key):
    return args[args.index(key) + 1]

def digest(data):
    return sha256(data).hexdigest()

env = os.environ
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
        raise AssertionError("study lock released during trial")
scratch = Path(env["SOFTWHERE_SCRATCH"]) / env["WANDB_GROUP"]
assert root == Path("personal") / env["WANDB_GROUP"]
assert env["SOFTWHERE_XPROF"] == "1" and env["SOFTWHERE_XPROF_STEPS"] == "5"
for var, sub in [("SOFTWHERE_XPROF_DIR","xprof"), ("WANDB_DIR","wandb"), ("WANDB_CACHE_DIR","cache"), ("WANDB_DATA_DIR","data")]:
    assert Path(env[var]) == scratch / sub and Path(env[var]).is_dir()
print("==> Launching torchrun --nproc_per_node=4 local fixture")
dest.mkdir()
cfg = dict(seed=int(opt("--seed")), device="tpu", workers=4, world_size=1 if fault == "ranks" else 4)
report = dict(config=cfg)
if name.startswith("t"):
    assert "--resume" not in args
    seed = opt("--seed")
    cfg.update(arm="fixed", epochs=3, steps_per_epoch=148, draws_per_epoch=9472, lr=3e-5, weight_decay=.01,
               grid=37, k=72, foveas=4, map_weight=1., batch_size=16, transport=opt("--transport"),
               nms_distance=int(opt("--nms-distance")), batch_bytes=16 * 3 * 518**2 * 4,
               checkpoint_sha256=digest(Path(opt("--checkpoint")).read_bytes()),
               head_sha256=digest(Path(opt("--head")).read_bytes()),
               train_count=9469, val_count=3925,
               train_sha256="7c590d1ed384ddb6c7a76c46513bc4e44fa32964db70d46076966f01edeadf98",
               val_sha256="1b9c227052e0ef4811e2361d47cfb4d26b920b2cd03adf28788747ebfb5b405f")
    pairing = dict(initial_trainable_sha256=digest(seed.encode()),
                   epoch_order_sha256=[digest(f"{seed}-{i}".encode()) for i in range(3)])
    ade = dict(sha256="84f597dd7a395059428dc65fe0a5f89cef1858b26f7d71118aa8ba9743a1630b",
               totals=[6]*1227 + [5]*773, hits=[cfg["nms_distance"]]*2000, nms_hits=[2]*2000)
    report.update(first_epoch=0, profile_after_training=True, val_hits=[1]*3925, ade=ade, pairing=pairing,
                  history=[dict(epoch=i, resolution=37) for i in (1,2,3)], checkpoint_sha256=digest(name.encode()))
    (dest / "weights.pt").write_bytes(name.encode())
    Path(opt("--resume-output")).write_bytes(b"epoch two")
    if fault == "duplicate":
        (dest / "weights.pt").write_bytes(b"t142")
        report["checkpoint_sha256"] = digest(b"t142")
    if fault == "fit-distance": cfg["nms_distance"] = 2
    if fault == "wrong-seed": cfg["seed"] = 42
    if fault == "extra": cfg["lambda_pat"] = 0.
    if fault == "order": pairing["epoch_order_sha256"].reverse()
    if fault == "init": pairing["initial_trainable_sha256"] = digest(b"other")
    if fault == "teacher": ade["nms_hits"][0] = 1
    if fault == "split": cfg["train_sha256"] = digest(b"other")
    if fault == "resume": report["first_epoch"] = 1
    if fault == "input": Path(opt("--head")).write_bytes(b"changed")
else:
    shards = Path(opt("--shard-dir"))
    shards.mkdir()
    if fault not in ("exit", "leak"):
        shards.rmdir()
    sources = {}
    for i, arg in enumerate(args):
        if arg == "--stage2-source":
            role, path = args[i+1].split("=", 1)
            fit = json.loads((Path(path) / "metrics.json").read_bytes())
            fields = ("seed", "foveas", "arm", "map_weight", "nms_distance", "transport", "batch_bytes")
            sources[role] = {key:fit["config"][key] for key in fields}
            sources[role]["weights_sha256"] = fit["checkpoint_sha256"]
    methods = ["lookwhere", "lookwhere_nms", "grid", "lookwhere_d3",
               *(f"{role}_d{d}" for role in sources for d in (1,2,3))]
    hr = opt("--task") == "hr"
    cfg.update(task=opt("--task"), distance_study="--distance-study" in args, sparsity_study=True,
               distances=[1,2,3], budgets=[72], batch_per_chip=16, score_threads=8, stage2=sources,
               images=5000 if hr else 22210, train_count=0 if hr else 20210, neighbors=3 if hr else 20,
               bootstrap_draws=20000, bootstrap_analysis="offline", bootstrap_unit="image", methods=methods,
               vote="uniform cosine, lowest class on ties", native_nms=True, compile=True, native_knn=True,
               deterministic_knn=True, query_chunk_size=1024, bank_chunk_size=8192, profile_after_scoring=True,
               spacing_control=True, architecture="DINOv2 ViT-B/14", resolution=518, selector_dtype="float32",
               extractor="shared frozen LookWhere", neighbor_ties="lowest global bank ID", map_resize_dtype="float32",
               spatial_tie_break="lowest flat patch ID", checkpoint_sha256=fit["config"]["checkpoint_sha256"])
    if hr: cfg["dataset_revision"] = "43eb61e9e5a0433c3d0661171ebe95adccbf0dc5"
    if fault == "source": sources["t142"]["nms_distance"] = 2
    if fault == "source-order": sources["t142"] = sources.pop("t142")
    if fault == "policies": methods.reverse()
    if fault == "study": cfg["distillation_study"] = True
    if fault == "sampling": cfg["seed"] = 43
    if fault == "weights": (root / "t143/weights.pt").write_bytes(b"changed")
    report["results"] = results = {}
    counts = {}
    for method in methods:
        key = method + "_k72"
        labels = ("67d84b2be5f10b0de2ff904ca57a45945ba75d0f6e4059456b2e3db0c6349b92" if hr else
                  "500cf95ccda0d7ccdf61878c106656205d4d0a2ce5f758b0969ba20aeabfcf4b")
        results[key] = {}
        counts[key] = dict(labels_sha256=digest(b"other") if fault == "labels" else labels,
                           bank_sha256=digest(key.encode()))
        if not hr:
            n = int(method.endswith("_d3") or method == "lookwhere" or fault == "d2")
            counts[key]["spatial_spacing_violations"] = [n]*2000
            results[key]["spatial_spacing_violation_pct"] = 100*n/72 if fault != "pct" else 0
    data = json.dumps(counts).encode()
    (dest / "per_image.json").write_bytes(b"{}" if fault == "per-image" else data)
    report["per_image_sha256"] = digest(data)
    for rank in (2, 0, 3, 10 if fault == "cleanup" else 1):
        print(f"Completed sparsity cleanup rank={rank}", end="")
(dest / "metrics.json").write_text(json.dumps(report))
if fault == "crash":
    print("SLICE_FAILURE_CHIP_DRIVER_ERROR")
if fault == "exit":
    sys.exit(7)
"""


def setup(root):
    setup_tools(root)
    for path in (SCRIPT, "lookwhere/distance_protocol.py"):
        shutil.copy(ROOT / path, root / path)
    # Substitute only the two pinned binary hashes in the private fixture checkout.
    helper = Path("tpu/distance_study.py")
    src = (ROOT / helper).read_text()
    for path, pin in ((BASE, "14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1"),
                      (HEAD, "ab23ec74a78c66f747f8ba2a23c1e31b290a633832d25a0068026f328bed7898")):
        assert src.count(pin) == 1
        src = src.replace(pin, sha256((root / path).read_bytes()).hexdigest())
    (root / helper).write_text(src)
    (root / "bin/stat").write_text("""#!/usr/bin/env bash
if [[ ${!#} == personal/* && $FAULT != same ]]; then echo 2
elif [[ ${!#} != / && $FAULT == disk ]]; then echo 3
else echo 1; fi
""")
    (root / "tpu/run_tpu_dist.sh").write_text(f"#!{sys.executable} -ISB\n" + RUNNER)


def launch(root, *flags, at="", fault="", **options):
    env = dict(HOME=str(root), PATH=str(root / "bin"), PY=sys.executable, SOFTWHERE_SCRATCH=str(SCRATCH),
               AT=at, FAULT=fault, COMMIT="abcdef0123456789", PACKAGES="torch==test",
               FREE=str(26 * 1024**2), BOOT=str(25 * 1024**2))
    return subprocess.run([str(SCRIPT), *flags], cwd=root, env=env | options,
                          capture_output=True, text=True, timeout=40)


def test_full_queue_and_integrated_parsers(tmp_path):
    from distance_protocol import validate_distance_sources
    from stage2_train import parse_args as parse_fit
    from stage2_transfer import _source, methods
    from transfer_eval import parse_args as parse_transfer

    setup(tmp_path)
    result = launch(tmp_path)
    assert result.returncode == 0, result.stderr
    out = tmp_path / OUT
    assert (out / "inputs.sha256").read_text() == manifest(tmp_path, (BASE, HEAD))
    metadata = ("commit", "lock.sha256", "packages.txt", "inputs.sha256")
    assert (out / "distance.sha256").read_text() == manifest(tmp_path, [OUT / f for f in metadata])
    assert not (out / "distillation.sha256").exists()
    finals = [Path(role) / f for role in TRAIN for f in ("weights.pt", "metrics.json")]
    assert (out / "outputs.sha256").read_text() == manifest(out, finals)
    checkpoint = sha256((tmp_path / BASE).read_bytes()).hexdigest()
    for name, argv in zip(TRAIN + TRANSFER, attempts(tmp_path), strict=True):
        assert argv[-2:] == ["--output", str(OUT / name)]
        assert (out / f"{name}.status").read_text() == "0\n"
        assert (out / f"{name}.sha256").is_file()
        assert shlex.split((out / f"{name}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *argv]
        if name in TRAIN:
            args = parse_fit(argv[1:])
            assert args.seed == int(name[-2:]) and args.nms_distance == int(name[1])
            assert "--nms-distance" in argv and "--lambda-cls" not in argv and "--lambda-pat" not in argv
            assert args.checkpoint == BASE and args.head == HEAD and args.resume is None
            assert args.resume_output == OUT / f"{name}-resume.pt"
            assert args.arm == "fixed" and args.transport == "fp32" and args.profile_after_training
            assert not (args.fresh_head or args.stop_task_gradient or args.native_nms or args.compile or args.coverage_weight)
            assert (args.epochs, args.batch_size, args.workers, args.lr, args.map_weight) == (3,16,4,3e-5,1)
        else:
            args = parse_transfer(argv[1:])
            ordered = tuple(f"t{d}{name[-2:]}" for d in (1,2,3))
            assert tuple(args.stage2_source) == ordered and args.task == name[:-2] and args.seed == 42
            assert args.distances == [1,2,3] and args.budgets == [72] and args.limit is None
            assert args.distance_study and not args.distillation_study and not args.sparsity_study
            assert args.native_nms and args.compile and args.native_knn and args.deterministic_knn
            assert (args.query_chunk_size, args.bank_chunk_size) == (1024,8192)
            assert (args.batch_size, args.workers, args.score_threads) == (16,4,8)
            assert args.shard_dir == SCRATCH / GROUP / f"{name}-shards" and not (tmp_path / args.shard_dir).exists()
            cfg = json.loads((out / name / "metrics.json").read_bytes())["config"]
            assert cfg["methods"] == methods(ordered, (1,2,3)) and len(cfg["methods"]) == 13
            assert cfg["stage2"] == {r: _source(out / r, checkpoint)[1] for r in ordered}
            validate_distance_sources(cfg["stage2"])
    before = snapshot(out)
    assert launch(tmp_path).returncode != 0
    assert launch(tmp_path, "--continue").returncode == 0
    assert snapshot(out) == before and names(tmp_path) == list(TRAIN + TRANSFER)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("fits")
    setup(root)
    result = launch(root, "--training-only")
    assert result.returncode == 0, result.stderr
    assert names(root) == list(TRAIN)
    return root


def test_retry_keeps_verified_fits_and_restarts_from_epoch_zero(tmp_path):
    setup(tmp_path)
    group = GROUP + "-r1"
    out = tmp_path / "personal" / group
    assert launch(tmp_path, WANDB_GROUP=group, at="t243", fault="exit").returncode == 7
    before = snapshot(out / "t343")
    assert launch(tmp_path, "--transfer-only", WANDB_GROUP=group).returncode != 0
    result = launch(tmp_path, "--continue", "--training-only", WANDB_GROUP=group)
    assert result.returncode == 0, result.stderr
    saved, = out.glob("interrupted-t243-*")
    assert (saved / "t243-resume.pt").read_bytes() == b"epoch two"
    assert names(tmp_path) == [*TRAIN[:5], *TRAIN[4:]] and attempts(tmp_path)[4] == attempts(tmp_path)[5]
    assert snapshot(out / "t343") == before


def test_split_and_transfer_recovery(tmp_path, trained):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    out = tmp_path / OUT
    assert launch(tmp_path, "--transfer-only", at="ade42", fault="exit").returncode == 7
    (out / "ade42.status").unlink()
    before = snapshot(out / "hr42")
    assert launch(tmp_path, "--continue").returncode == 0
    saved, = out.glob("interrupted-ade42-*")
    assert (tmp_path / SCRATCH / GROUP / saved.name).is_dir()
    assert snapshot(out / "hr42") == before and names(tmp_path) == [*TRAIN, "hr42", "ade42", *TRANSFER[1:]]


@pytest.mark.parametrize("fault", ["source", "source-order", "policies", "study", "sampling", "weights",
                                   "per-image", "cleanup", "leak", "labels", "d2", "pct"])
def test_invalid_transfer_stops_queue(tmp_path, trained, fault):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    at = "ade42" if fault in ("pct", "d2") else "hr42"
    assert launch(tmp_path, "--transfer-only", at=at, fault=fault).returncode != 0
    assert names(tmp_path) == [*TRAIN, *TRANSFER[:TRANSFER.index(at)+1]]
    assert not (tmp_path / OUT / f"{at}.sha256").exists()


@pytest.mark.parametrize("at,fault", [
    ("t142", "fit-distance"), ("t142", "split"), ("t142", "extra"), ("t142", "ranks"),
    ("t142", "resume"), ("t142", "input"), ("t142", "crash"), ("t142", "busy"),
    ("t242", "duplicate"), ("t242", "order"), ("t243", "init"), ("t343", "wrong-seed"), ("t342", "teacher"),
])
def test_invalid_fit_stops_queue(tmp_path, at, fault):
    setup(tmp_path)
    assert launch(tmp_path, at=at, fault=fault).returncode != 0
    assert names(tmp_path) == list(TRAIN[:TRAIN.index(at)+1])


@pytest.mark.parametrize("changed", ["t342/weights.pt", "t343/metrics.json", "t142-resume.pt", "t343.log",
                                     "t243.command", "t243.status", "distance.sha256", "outputs.sha256", "inputs.sha256"])
def test_changed_receipts_fail_closed(tmp_path, trained, changed):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    path = tmp_path / OUT / changed
    path.write_bytes(path.read_bytes() + b"changed")
    before = snapshot(tmp_path / OUT)
    assert launch(tmp_path, "--continue").returncode != 0
    assert names(tmp_path) == list(TRAIN) and snapshot(tmp_path / OUT) == before


def test_preflight_and_space(tmp_path):
    setup(tmp_path)
    for args in (("--invalid",), ("--transfer-only", "--training-only"), ("--continue",), ("--transfer-only",)):
        assert launch(tmp_path, *args).returncode != 0
    assert launch(tmp_path, WANDB_GROUP="../unsafe").returncode != 0
    for fault in ("dirty", "disk", "same"):
        assert launch(tmp_path, WANDB_GROUP=fault, fault=fault).returncode != 0
    assert launch(tmp_path, WANDB_GROUP="small", FREE=str(9 * 1024**2)).returncode != 0
    # More than study.sh's 10 GiB floor, still too small for 13 policies and 2 GiB reserve.
    assert launch(tmp_path, WANDB_GROUP="shards", BOOT=str(10 * 1024**2 + 1)).returncode != 0
    (tmp_path / HEAD).write_bytes(b"other")
    assert launch(tmp_path, WANDB_GROUP="pin").returncode != 0
    assert not (tmp_path / "attempted").exists()


def test_recheck_lock_commit_and_boot(tmp_path, trained):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, symlinks=True)
    with (tmp_path / "personal/tpu-study.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert launch(tmp_path, "--continue").returncode != 0
    for options in (dict(COMMIT="abcdef012345678a"), dict(PACKAGES="other"), dict(BOOT="10500000")):
        assert launch(tmp_path, "--continue", **options).returncode != 0
    assert names(tmp_path) == list(TRAIN)
