"""Exercise the task-gradient queue with real study guards and a local fake runner."""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from test_coverage_launcher import BASE, HEAD, ROOT, SCRATCH, TRANSFER, attempts, manifest


SCRIPT = Path("tpu/run_task_gradient_study.sh")
GROUP = "task-gradient-abcdef0"
TRAIN = ("f42", "t42", "t43", "f43")
QUEUE = TRAIN + TRANSFER


RUNNER = r"""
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

dest = Path(opt("--output"))
root, name = dest.parent, dest.name
env = os.environ
fault = env["FAULT"] if name == env["AT"] else ""
with open("attempted", "a") as stream:
    print(json.dumps(args), file=stream)
scratch = Path(env["SOFTWHERE_SCRATCH"]) / env["WANDB_GROUP"]
assert root == Path("personal") / env["WANDB_GROUP"]
assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == env["SOFTWHERE_XPROF"] == "1"
assert env["SOFTWHERE_XPROF_DIR"] == str(scratch / "xprof") and env["SOFTWHERE_XPROF_STEPS"] == "5"
assert env["WANDB_DIR"] == str(scratch / "wandb")
print("==> Launching torchrun --nproc_per_node=4 test")
dest.mkdir()
cfg = dict(world_size=1 if fault == "ranks" else 4, seed=int(opt("--seed")))
report = dict(config=cfg)
if args[0] == "lookwhere/stage2_train.py":
    seed = opt("--seed")
    cfg.update(arm="fixed", transport="fp32", epochs=3, grid=37, k=72, nms_distance=2, foveas=4,
               batch_size=16, workers=4, lr=3e-5, weight_decay=.01, map_weight=1,
               batch_bytes=16 * 3 * 518**2 * 4, train_sha256=digest(b"train"), val_sha256=digest(b"val"),
               checkpoint_sha256=digest(Path(opt("--checkpoint")).read_bytes()),
               head_sha256=digest(Path(opt("--head")).read_bytes()))
    if "--stop-task-gradient" in args and fault != "flag":
        cfg["stop_task_gradient"] = True
    pairing = dict(initial_trainable_sha256=digest(seed.encode()),
                   epoch_order_sha256=[digest(f"{seed}-{i}".encode()) for i in range(3)])
    history = [dict(epoch=i, resolution=37) for i in (1, 2, 3)]
    data = name.encode()
    report.update(pairing=pairing, history=history, first_epoch=0, profile_after_training=True,
                  checkpoint_sha256=digest(data))
    if fault != "resume":
        Path(opt("--resume-output")).write_bytes(b"epoch 2")
    if fault != "missing":
        (dest / "weights.pt").write_bytes(b"corrupt" if fault == "digest" else data)
    if fault == "baseline":
        cfg["stop_task_gradient"] = False
    if fault == "numeric":
        cfg["stop_task_gradient"] = 1
    if fault == "coverage":
        cfg["coverage_weight"] = .1
    if fault == "split":
        cfg["train_sha256"] = digest(b"other")
    if fault == "seed":
        cfg["seed"] = 42
    if fault == "initial":
        pairing["initial_trainable_sha256"] = digest(b"other")
    if fault == "order":
        pairing["epoch_order_sha256"].reverse()
    if fault == "history":
        history[1]["resolution"] = 18
    if fault == "resume-input":
        report["first_epoch"] = 1
    if fault == "head":
        Path(opt("--head")).write_bytes(b"changed")
else:
    shards = Path(opt("--shard-dir"))
    shards.mkdir()
    if fault != "leak":
        shards.rmdir()
    sources = {}
    for i, arg in enumerate(args):
        if arg != "--stage2-source":
            continue
        role, path = args[i+1].split("=", 1)
        trained = json.loads((Path(path) / "metrics.json").read_bytes())
        info = trained["config"]
        fields = ("seed", "foveas", "arm", "map_weight", "nms_distance", "transport", "batch_bytes", "stop_task_gradient")
        sources[role] = {k: info[k] for k in fields if k in info}
        sources[role]["weights_sha256"] = trained["checkpoint_sha256"]
    methods = ["lookwhere", "lookwhere_nms", "grid", *(x + "_d2" for x in sources)]
    images, train = (5000, 0) if opt("--task") == "hr" else (22210, 20210)
    cfg.update(task=opt("--task"), task_gradient_study="--task-gradient-study" in args, sparsity_study=True,
               images=images, train_count=train, batch_per_chip=16, workers=4, score_threads=8,
               checkpoint_sha256=info["checkpoint_sha256"],
               methods=methods, stage2=sources, distances=[2], budgets=[72], native_nms=True, compile=True,
               native_knn=True, deterministic_knn=True, query_chunk_size=1024, bank_chunk_size=8192)
    if fault == "subset":
        cfg["images"] -= 1
    if fault == "provenance":
        del sources["t43"]["stop_task_gradient"]
    if fault == "source":
        sources["t42"]["weights_sha256"] = sources["f42"]["weights_sha256"]
    if fault == "selector":
        cfg["score_merge"] = True
    if fault == "study":
        cfg["coverage_study"] = True
    report["results"] = {m + "_k72": {} for m in methods}
    data = json.dumps(report["results"]).encode()
    report["per_image_sha256"] = digest(data)
    (dest / "per_image.json").write_bytes(b"{}" if fault == "per-image" else data)
    for rank in (2, 0, 3, 10 if fault == "cleanup" else 1):
        print(f"Completed sparsity cleanup rank={rank}", end="")
(dest / "metrics.json").write_text(json.dumps(report))
if fault.startswith("out/"):
    (root / fault[4:]).write_bytes(b"changed")
if fault == "crash":
    print("SIGSEGV")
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
        "pgrep": 'if [[ $FAULT == busy && -f attempted ]]; then exit 0; fi; exit 1',
        "flock": '[[ "$*" == "-n 9" && $FAULT != locked ]]',
        "df": 'if [[ $FAULT == low ]]; then echo "fs 0 0 10485760"; else echo "fs 0 0 20000000"; fi',
        "stat": 'if [[ $FAULT == disk && ${!#} != / ]]; then echo 2; else echo 1; fi',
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
                              capture_output=True, text=True, timeout=20)
    return run


@pytest.mark.parametrize("group", [None, "task-gradient-abcdef0-r1"])
def test_paired_fits_and_full_transfer(tmp_path, launch, group):
    from sparsity_scores import validate_sources
    from stage2_train import parse_args as parse_training
    from stage2_transfer import _source, methods
    from transfer_eval import parse_args as parse_transfer

    result = launch(group=group)
    assert result.returncode == 0, result.stderr
    out = Path("personal") / (group or GROUP)
    root, scratch = tmp_path / out, SCRATCH / out.name
    assert (root / "inputs.sha256").read_text() == manifest(tmp_path, [BASE, HEAD])
    finals = [Path(role) / f for role in TRAIN for f in ("weights.pt", "metrics.json")]
    assert (root / "outputs.sha256").read_text() == manifest(root, finals)
    checkpoint = sha256((tmp_path / BASE).read_bytes()).hexdigest()
    provenance = {role: _source(root / role, checkpoint)[1] for role in TRAIN}
    validate_sources(provenance, task_gradient=True)
    for name, argv in zip(QUEUE, attempts(tmp_path), strict=True):
        assert (root / f"{name}.status").read_text() == "0\n"
        assert shlex.split((root / f"{name}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *argv]
        if name in TRAIN:
            args = parse_training(argv[1:])
            assert args.stop_task_gradient == name.startswith("t")
            assert args.coverage_weight == 0 and args.coverage_assignment is None
            assert not args.native_nms and not args.compile and args.resume is None
            assert argv == [
                "lookwhere/stage2_train.py", "--checkpoint", str(BASE), "--head", str(HEAD),
                "--arm", "fixed", "--profile-after-training", "--epochs", "3", "--lr", "3e-5",
                "--map-weight", "1", "--batch-size", "16", "--workers", "4", "--seed", name[1:],
                "--transport", "fp32", "--resume-output", str(scratch / f"{name}-resume.pt"),
                *(["--stop-task-gradient"] if name.startswith("t") else []), "--output", str(out / name),
            ]
        else:
            args = parse_transfer(argv[1:])
            assert args.task_gradient_study and not args.coverage_study and not args.sparsity_study
            assert not args.score_merge and not args.merge_replay and args.limit is None
            assert tuple(args.stage2_source) == TRAIN
            cfg = json.loads((root / name / "metrics.json").read_bytes())["config"]
            assert cfg["stage2"] == provenance and cfg["methods"] == methods(args.stage2_source, args.distances)
            assert cfg["task_gradient_study"] and cfg["sparsity_study"] and "coverage_study" not in cfg
            assert not (tmp_path / scratch / f"{name}-shards").exists()
            assert argv == [
                "lookwhere/transfer_eval.py", "--task", name[:-2],
                *(item for role in TRAIN for item in ("--stage2-source", f"{role}={out / role}")),
                "--distances", "2", "--budgets", "72", "--seed", "42", "--native-nms", "--compile",
                "--native-knn", "--deterministic-knn", "--query-chunk-size", "1024",
                "--bank-chunk-size", "8192", "--score-threads", "8", "--batch-size", "16",
                "--workers", "4", "--shard-dir", str(scratch / f"{name}-shards"),
                "--task-gradient-study", "--output", str(out / name),
            ]
    assert launch(group=group).returncode != 0
    assert len(attempts(tmp_path)) == len(QUEUE)


@pytest.mark.parametrize("at,fault", [
    ("f42", "baseline"), ("f42", "resume"), ("f42", "digest"), ("f42", "head"), ("f42", "busy"),
    ("t42", "missing"), ("t42", "flag"), ("t42", "coverage"), ("t42", "initial"), ("t42", "split"),
    ("t43", "history"), ("t43", "seed"), ("t43", "resume-input"), ("t43", "numeric"), ("f43", "order"),
    ("f43", "out/f42/weights.pt"), ("f43", "out/t42/metrics.json"), ("f43", "out/inputs.sha256"),
])
def test_stop_before_transfer_on_bad_fit(tmp_path, launch, at, fault):
    assert launch(at=at, fault=fault).returncode != 0
    assert len(attempts(tmp_path)) == QUEUE.index(at) + 1
    assert not (tmp_path / "personal" / GROUP / "outputs.sha256").exists()


@pytest.mark.parametrize("at,fault", [
    ("hr72", "leak"), ("hr72", "cleanup"), ("hr72", "ranks"), ("hr72", "crash"), ("hr72", "exit"),
    ("hr72", "source"), ("hr72", "study"), ("hr72", "selector"), ("ade72", "provenance"),
    ("ade72", "subset"), ("ade72", "per-image"), ("ade72", "out/t43/weights.pt"), ("ade72", "out/f42/metrics.json"),
    ("ade72", "out/outputs.sha256"), ("ade72", "cleanup"), ("ade72", "leak"),
])
def test_transfer_guard_and_final_postcheck(tmp_path, launch, at, fault):
    result = launch(at=at, fault=fault)
    assert result.returncode != 0
    assert len(attempts(tmp_path)) == QUEUE.index(at) + 1
    if fault == "cleanup":
        assert f"Missing {at} cleanup for rank 1" in result.stderr
    if fault == "leak":
        assert (tmp_path / SCRATCH / GROUP / f"{at}-shards").is_dir()
    if fault in ("ranks", "crash", "exit"):
        status = (tmp_path / "personal" / GROUP / f"{at}.status").read_text()
        assert result.returncode == int(status) == (7 if fault == "exit" else 15)
        # Even failed transfers must be bracketed by successful source checks.
        assert result.stdout.count("f42/weights.pt: OK") == 4


@pytest.mark.parametrize("path,count", [("t42-resume.pt", 1), ("ade72-shards", 5)])
def test_preserve_stale_scratch(tmp_path, launch, path, count):
    stale = tmp_path / SCRATCH / GROUP / path
    stale.parent.mkdir(parents=True)
    stale.symlink_to("missing")
    result = launch()
    assert result.returncode != 0 and path in result.stderr
    assert stale.is_symlink() and len(attempts(tmp_path)) == count


@pytest.mark.parametrize("args,options", [
    (["extra"], {}), ([], {"group": "../unsafe"}), ([], {"group": ""}),
    ([], {"fault": "locked"}), ([], {"fault": "disk"}), ([], {"fault": "low"}),
])
def test_bad_invocation_or_resources(tmp_path, launch, args, options):
    assert launch(*args, **options).returncode != 0
    assert not (tmp_path / "attempted").exists()
