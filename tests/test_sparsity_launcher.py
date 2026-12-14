"""Exercise the six sparsity trials with real study guards in a disposable repo.

Only the launcher, study.sh and synthetic PR24 results are copied into the tree.
A fake runner records its arguments. No accelerator, datasets or Git checkout are needed.
"""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
INSTALLED = Path("tpu/run_sparsity_study.sh")
ROLES = ("f42", "b42", "b43", "f43")
TRIALS = ("hr16", "ade16", "ade72", "hr72", "hr128", "ade128")
TRAIN = Path("bf16 results")
OUT = Path("personal/sparsity-test")
SCRATCH = Path("scratch disk") / OUT.name


def manifest(root):
    paths = [Path(role) / name for role in ROLES for name in ("weights.pt", "metrics.json")]
    return "".join(f"{sha256((root / p).read_bytes()).hexdigest()}  {p}\n" for p in paths)


@pytest.fixture
def launch(tmp_path):
    def stub(path, body):
        path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body + "\n")
        path.chmod(0o755)

    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("awk", "bash", "cmp", "date", "dirname", "grep", "mkdir", "sha256sum"):
        (tools / name).symlink_to(shutil.which(name))
    stub(tools / "git", 'case $1 in diff) : ;; rev-parse) echo fixed ;; *) exit 2 ;; esac')
    stub(tools / "uv", '[[ "$*" == "pip freeze" ]]')
    stub(tools / "pgrep", "exit 1")
    stub(tools / "flock", '[[ "$*" == "-n 9" ]]')
    stub(tools / "df", r"""
        case ${!#} in
            "$SOFTWHERE_SCRATCH"/*) echo "fs 0 0 $SCRATCH_KIB" ;;
            "personal/$WANDB_GROUP") echo "fs 0 0 $OUT_KIB" ;;
            *) exit 2 ;;
        esac
    """)
    (tmp_path / "uv.lock").write_text("fixture")
    (tmp_path / "tpu").mkdir()
    shutil.copyfile(ROOT / INSTALLED, tmp_path / INSTALLED)
    shutil.copyfile(ROOT / "tpu/study.sh", tmp_path / "tpu/study.sh")
    stub(tmp_path / "tpu/run_tpu_dist.sh", r"""
        printf '%q ' "$@" >>attempted
        echo >>attempted
        dest=${!#}
        [[ $dest == "personal/$WANDB_GROUP/"* ]]
        mkdir "$dest"
        echo "==> Launching torchrun --nproc_per_node=4 test"
        echo '{"config":{"world_size":4}}' > "$dest/metrics.json"
        case $FAULT in
            weights.pt|metrics.json) echo changed >> "$TRAIN/f43/$FAULT" ;;
            crash) echo "SIGSEGV" ;;
            ranks) echo '{"config":{"world_size":1}}' > "$dest/metrics.json" ;;
            exit) exit 7 ;;
        esac
    """)

    train = tmp_path / TRAIN
    for role in ROLES:
        folder = train / role
        folder.mkdir(parents=True)
        weights = role.encode()
        (folder / "weights.pt").write_bytes(weights)
        fp32 = role.startswith("f")
        config = dict(arm="fixed", grid=37, epochs=3, seed=int(role[1:]), world_size=4,
                      batch_size=16, workers=4, map_weight=1, lr=3e-5, weight_decay=.01, k=72, nms_distance=2, foveas=4,
                      transport="fp32" if fp32 else "bf16", batch_bytes=16 * 3 * 518**2 * (4 if fp32 else 2),
                      checkpoint_sha256="a" * 64, head_sha256="b" * 64,
                      train_sha256="c" * 64, val_sha256="d" * 64)
        report = dict(config=config, first_epoch=0, checkpoint_sha256=sha256(weights).hexdigest(),
                      pairing=dict(epoch_order_sha256=["a", "b", "c"], initial_trainable_sha256=role[1:]),
                      history=[dict(epoch=i, resolution=37) for i in range(1, 4)])
        (folder / "metrics.json").write_text(json.dumps(report))
        (train / f"{role}.status").write_text("0\n")
    (train / "outputs.sha256").write_text(manifest(train))

    def run(*args, **options):
        env = dict(PATH=str(tools), PY=sys.executable, HOME=str(tmp_path), WANDB_GROUP=OUT.name,
                   SOFTWHERE_SCRATCH=str(SCRATCH.parent), TRAIN=str(TRAIN), FAULT="",
                   SCRATCH_KIB="10485761", OUT_KIB="2097153")
        return subprocess.run(["bash", str(INSTALLED), *args], cwd=tmp_path, env={**env, **options},
                              capture_output=True, text=True, timeout=15)

    return run


@pytest.mark.parametrize("tile", [None, "512x16384", "1024x8192"])
def test_six_trials_and_input_manifest(tmp_path, launch, tile):
    train = tmp_path / TRAIN
    expected = manifest(train)
    if tile == "512x16384":
        # A portable copy of just the four result directories has no launcher sidecars.
        (train / "outputs.sha256").unlink()
        for role in ROLES:
            (train / f"{role}.status").unlink()
    options = {} if tile is None else {"SOFTWHERE_KNN_TILE": tile}
    result = launch(TRAIN, **options)
    assert result.returncode == 0, result.stderr
    out = tmp_path / OUT
    assert (out / "inputs.sha256").read_text() == manifest(train) == expected
    query, bank = (tile or "512x16384").split("x")
    commands = (tmp_path / "attempted").read_text().splitlines()
    for line, name in zip(commands, TRIALS, strict=True):
        argv = shlex.split(line)
        task = name.rstrip("0123456789")
        assert argv == [
            "lookwhere/transfer_eval.py", "--task", task,
            *(arg for role in ROLES for arg in ("--stage2-source", f"{role}={TRAIN / role}")),
            "--distances", "2", "--budgets", name[len(task):], "--seed", "42",
            "--native-nms", "--compile", "--native-knn", "--deterministic-knn",
            "--query-chunk-size", query, "--bank-chunk-size", bank,
            "--score-threads", "8", "--batch-size", "16", "--workers", "4",
            "--shard-dir", str(SCRATCH / f"{name}-shards"), "--sparsity-study", "--output", str(OUT / name),
        ]
        assert shlex.split((out / f"{name}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *argv]
        assert (out / f"{name}.status").read_text().strip() == "0"


@pytest.mark.parametrize("args,options", [
    ([], {}), ([TRAIN, TRAIN], {}), (["absent"], {}),
    ([TRAIN], {"SOFTWHERE_KNN_TILE": ""}), ([TRAIN], {"SOFTWHERE_KNN_TILE": "512x8192"}),
    ([TRAIN], {"SOFTWHERE_KNN_TILE": "1024x16384"}),
])
def test_bad_invocation_stops_before_setup(tmp_path, launch, args, options):
    assert launch(*args, **options).returncode == 2
    assert not (tmp_path / OUT).exists()
    assert not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("field,bad", [
    ("arm", "progressive"), ("seed", 42), ("transport", "fp32"), ("native_nms", True),
    ("first_epoch", 2), ("head_sha256", "c" * 64), ("checkpoint_sha256", "d" * 64),
    ("batch_bytes", 1), ("nms_distance", 1), ("weight_decay", .02), ("k", 128),
    ("train_sha256", "e" * 64), ("val_sha256", "f" * 64),
    ("pairing", dict(epoch_order_sha256=["b", "a", "c"], initial_trainable_sha256="43")),
])
def test_reject_wrong_training_pair_even_with_matching_manifest(tmp_path, launch, field, bad):
    train = tmp_path / TRAIN
    path = train / "b43/metrics.json"
    report = json.loads(path.read_bytes())
    target = report if field in {"first_epoch", "pairing"} else report["config"]
    target[field] = bad
    path.write_text(json.dumps(report))
    (train / "outputs.sha256").write_text(manifest(train))
    assert launch(TRAIN).returncode != 0
    assert not (tmp_path / OUT).exists()


@pytest.mark.parametrize("fault", [
    "missing-status", "failed-status", "missing-manifest", "weights", "metrics", "missing-file",
])
def test_reject_incomplete_or_corrupt_sources(tmp_path, launch, fault):
    train = tmp_path / TRAIN
    if fault == "missing-status":
        (train / "f43.status").unlink()
    elif fault == "failed-status":
        (train / "b42.status").write_text("15\n")
    elif fault == "missing-manifest":
        (train / "outputs.sha256").unlink()
    elif fault == "weights":
        # The metrics digest must protect weights independently of the group manifest.
        (train / "f42/weights.pt").write_bytes(b"changed")
        (train / "outputs.sha256").unlink()
        for role in ROLES:
            (train / f"{role}.status").unlink()
    elif fault == "metrics":
        # Semantically identical JSON with a different SHA must fail the group check.
        with (train / "b42/metrics.json").open("a") as f:
            f.write("\n")
    else:
        (train / "f43/metrics.json").unlink()
    assert launch(TRAIN).returncode != 0
    assert not (tmp_path / OUT).exists()
    assert not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("fault,status", [
    ("weights.pt", 0), ("metrics.json", 0), ("crash", 15), ("ranks", 15), ("exit", 7),
])
def test_stop_after_first_trial_on_input_drift_or_failure(tmp_path, launch, fault, status):
    result = launch(TRAIN, FAULT=fault)
    assert result.returncode != 0
    assert len((tmp_path / "attempted").read_text().splitlines()) == 1
    assert (tmp_path / OUT / "hr16.status").read_text().strip() == str(status)
    assert not (tmp_path / OUT / "ade16.command").exists()


@pytest.mark.parametrize("dangling", [False, True])
def test_existing_shards_are_preserved(tmp_path, launch, dangling):
    stale = tmp_path / SCRATCH / "ade16-shards"
    stale.parent.mkdir(parents=True)
    if dangling:
        stale.symlink_to("missing")
    else:
        stale.mkdir()
        (stale / "rank-0.pt").write_bytes(b"keep")
    result = launch(TRAIN)
    assert result.returncode != 0 and stale.name in result.stderr
    assert len((tmp_path / "attempted").read_text().splitlines()) == 1
    assert stale.is_symlink() if dangling else (stale / "rank-0.pt").read_bytes() == b"keep"


@pytest.mark.parametrize("options", [{"SCRATCH_KIB": "10485760"}, {"OUT_KIB": "2097152"}])
def test_disk_guards_require_more_than_threshold(tmp_path, launch, options):
    result = launch(TRAIN, **options)
    assert result.returncode != 0 and "GiB free" in result.stderr
    assert not (tmp_path / "attempted").exists()
