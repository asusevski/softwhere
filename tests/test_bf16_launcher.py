"""Offline BF16 launcher contract. Run with pytest on this file from the repo root.

Use the real study guards and SHA-256 checks in a temporary tree. The fake runner
has no access to the actual TPU launcher, host processes, Git, uv or credentials.
"""

from hashlib import sha256
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path("tpu/run_bf16_study.sh")
BASE = Path("lookwhere/lookwhere_dinov2.pt")
HEAD = Path("lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
GROUP = "bf16-test"
OUT = Path("personal") / GROUP
SCRATCH = Path("scratch disk") / GROUP
ROLES = (("f42", "fp32", 42), ("b42", "bf16", 42), ("b43", "bf16", 43), ("f43", "fp32", 43))


@pytest.fixture
def launch(tmp_path):
    def stub(path, body):
        path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body + "\n")
        path.chmod(0o755)

    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("awk", "bash", "date", "dirname", "grep", "mkdir", "sha256sum"):
        (tools / name).symlink_to(shutil.which(name))
    stub(tools / "git", 'case $1 in diff) : ;; rev-parse) echo fixed ;; *) exit 2 ;; esac')
    stub(tools / "uv", '[[ "$*" == "pip freeze" ]]')
    stub(tools / "pgrep", "exit 1")
    stub(tools / "flock", '[[ "$*" == "-n 9" ]]')
    stub(tools / "df", 'echo "mock 0 0 20000000"')
    (tmp_path / "uv.lock").write_text("fixture")
    (tmp_path / "lookwhere").mkdir()
    for path in (BASE, HEAD):
        (tmp_path / path).write_bytes(path.name.encode())
    (tmp_path / "tpu").mkdir()
    shutil.copyfile(ROOT / SCRIPT, tmp_path / SCRIPT)
    shutil.copyfile(ROOT / "tpu/study.sh", tmp_path / "tpu/study.sh")
    stub(tmp_path / "tpu/run_tpu_dist.sh", r"""
        printf '%q ' "$@" >>attempted
        echo >>attempted
        while (( $# )); do
            case $1 in
                --resume-output) resume=$2; shift ;;
                --output) dest=$2; shift ;;
                --checkpoint) base=$2; shift ;;
                --head) head=$2; shift ;;
            esac
            shift
        done
        role=${dest##*/}
        [[ $dest == "personal/$WANDB_GROUP/$role" && $resume == "scratch disk/$WANDB_GROUP/$role-resume.pt" ]]
        [[ $base == lookwhere/lookwhere_dinov2.pt && $head == lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt ]]
        echo "==> Launching torchrun --nproc_per_node=4 test"
        mkdir "$dest"
        echo '{"config":{"world_size":4}}' > "$dest/metrics.json"
        if [[ $FAULT != no-final ]]; then echo "weights $role" > "$dest/weights.pt"; fi
        if [[ $FAULT != no-resume ]]; then echo "epoch 2 $role" > "$resume"; fi
        case $FAULT in
            base) echo changed >> "$base" ;;
            head) echo changed >> "$head" ;;
            last) if [[ $role == f43 ]]; then echo changed >> "$head"; fi ;;
            crash) echo "SIGSEGV" ;;
        esac
    """)

    def run(*args, fault=""):
        env = dict(PATH=str(tools), PY=sys.executable, HOME=str(tmp_path), WANDB_GROUP=GROUP,
                   SOFTWHERE_SCRATCH=str(SCRATCH.parent), FAULT=fault)
        return subprocess.run(["bash", str(SCRIPT), *args], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=15)

    return run


def manifest(root, files):
    return "".join(f"{sha256((root / p).read_bytes()).hexdigest()}  {p}\n" for p in files)


def test_fresh_fixed_pairs_and_portable_manifest(tmp_path, launch):
    result = launch()
    assert result.returncode == 0, result.stderr
    out = tmp_path / OUT
    assert (out / "inputs.sha256").read_text() == manifest(tmp_path, (BASE, HEAD))
    commands = (tmp_path / "attempted").read_text().splitlines()
    finals = []
    for line, (role, mode, seed) in zip(commands, ROLES, strict=True):
        argv = shlex.split(line)
        assert shlex.split((out / f"{role}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *argv]
        assert argv.pop(0) == "lookwhere/stage2_train.py"
        assert argv.count("--profile-after-training") == 1
        argv.remove("--profile-after-training")
        # Exact options exclude --resume, native NMS, compilation and a fresh random head.
        expected = {
            "--checkpoint": str(BASE), "--head": str(HEAD), "--arm": "fixed", "--epochs": "3",
            "--lr": "3e-5", "--map-weight": "1", "--batch-size": "16", "--workers": "4",
            "--seed": str(seed), "--transport": mode, "--output": str(OUT / role),
            "--resume-output": str(SCRATCH / f"{role}-resume.pt"),
        }
        assert len(argv) == 2 * len(expected)
        assert dict(zip(argv[::2], argv[1::2], strict=True)) == expected
        assert (out / f"{role}.status").read_text().strip() == "0"
        assert not (out / role / "resume.pt").exists()
        assert (tmp_path / SCRATCH / f"{role}-resume.pt").read_text().strip() == f"epoch 2 {role}"
        finals.extend([Path(role) / "weights.pt", Path(role) / "metrics.json"])
    assert (out / "outputs.sha256").read_text() == manifest(out, finals)


@pytest.mark.parametrize("fault,attempts", [
    ("base", 1), ("head", 1), ("last", 4), ("no-final", 1), ("no-resume", 1), ("crash", 1),
])
def test_incomplete_study_never_publishes_manifest(tmp_path, launch, fault, attempts):
    result = launch(fault=fault)
    assert result.returncode != 0
    assert len((tmp_path / "attempted").read_text().splitlines()) == attempts
    assert not (tmp_path / OUT / "outputs.sha256").exists()
    if fault == "crash":
        assert (tmp_path / OUT / "f42.status").read_text().strip() == "15"


@pytest.mark.parametrize("dangling", [False, True])
def test_existing_recovery_checkpoint_is_preserved(tmp_path, launch, dangling):
    path = tmp_path / SCRATCH / "b42-resume.pt"
    path.parent.mkdir(parents=True)
    if dangling:
        path.symlink_to("missing")
    else:
        path.write_bytes(b"keep")
    result = launch()
    assert result.returncode != 0 and path.name in result.stderr
    assert len((tmp_path / "attempted").read_text().splitlines()) == 1
    assert path.is_symlink() if dangling else path.read_bytes() == b"keep"
    assert not (tmp_path / OUT / "outputs.sha256").exists()


@pytest.mark.parametrize("bad_input", [BASE, HEAD, None])
def test_reject_invalid_inputs_before_setup(tmp_path, launch, bad_input):
    if bad_input is not None:
        (tmp_path / bad_input).write_bytes(b"")
    result = launch() if bad_input is not None else launch("extra")
    assert result.returncode != 0
    assert not (tmp_path / OUT).exists()
    assert not (tmp_path / "attempted").exists()
