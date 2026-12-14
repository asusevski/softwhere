"""Exercise the study shell guards in a disposable tree with a fake TPU runner."""

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


TPU = Path(__file__).resolve().parents[1] / "tpu"
FIXED = "fixed 42"
OUT = Path("personal/test-group")


@pytest.fixture
def launch(tmp_path):
    # Copy only the scripts under test. Neither the actual distributed launcher
    # nor any host credentials, processes, Git checkout or installation are used.
    (tmp_path / "tpu").mkdir()
    for name in ("study.sh", "run_knn_study.sh"):
        shutil.copyfile(TPU / name, tmp_path / "tpu" / name)
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("awk", "bash", "date", "dirname", "grep", "ln", "mkdir", "sha256sum"):
        (tools / name).symlink_to(shutil.which(name))

    def stub(path, script):
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + script + "\n")
        path.chmod(0o755)

    stub(tools / "uv", '[[ "$*" == "pip freeze" ]]')
    stub(tools / "flock", '[[ "$*" == "-n 9" ]] && exit "${LOCK_RC:-0}"')
    stub(tools / "git", """
        case $1 in
            diff) [[ "${DIRTY:-}" != "$*" ]] ;;
            rev-parse) if [[ -e moved ]]; then echo changed; else echo initial; fi ;;
            *) exit 2 ;;
        esac
    """)
    stub(tools / "pgrep", """
        [[ $1 == -x ]] || exit 2
        if [[ $2 == "${BUSY:-}" && -e attempted ]]; then exit 0; fi
        exit "${PROBE_RC:-1}"
    """)
    stub(tools / "df", """
        case ${!#} in
            personal/*) space=${OUT_KIB:-3000000} ;;
            *) space=${SCRATCH_KIB:-12000000} ;;
        esac
        echo "mock 0 0 $space"
    """)
    stub(tmp_path / "tpu/run_tpu_dist.sh", r"""
        printf '%q ' "$@" >>attempted
        echo >>attempted
        dest=${!#}
        mkdir "$dest"
        echo "==> Launching torchrun --nproc_per_node=${RANKS:-4} test"
        case ${AFTER:-} in
            missing) ;;
            symlink) ln -s "$PWD/valid.json" "$dest/metrics.json" ;;
            *) printf '%s' "$METRICS" > "$dest/metrics.json" ;;
        esac
        case ${AFTER:-} in
            crash) printf '\0device teardown: sigsegv\n' ;;
            input) echo changed >>"fixed 42/weights.pt" ;;
            lockfile) echo changed >>uv.lock ;;
            commit) echo changed >moved ;;
            collision) ln -s absent "personal/$WANDB_GROUP/ade512.status" ;;
        esac
        exit "${RUN_RC:-0}"
    """)
    fixed = tmp_path / FIXED
    fixed.mkdir()
    (fixed / "metrics.json").write_text(json.dumps({"config": {"arm": "fixed", "seed": 42}}))
    (fixed / "weights.pt").write_bytes(b"weights")
    (tmp_path / "uv.lock").write_text("test lock")
    valid = json.dumps({"config": {"world_size": 4}})
    (tmp_path / "valid.json").write_text(valid)

    def run(*source, **options):
        env = {"HOME": str(tmp_path), "PATH": str(tools), "PY": sys.executable,
               "WANDB_GROUP": "test-group", "SOFTWHERE_SCRATCH": "scratch dir", "METRICS": valid}
        return subprocess.run(["bash", "tpu/run_knn_study.sh", *source], cwd=tmp_path,
                              env={**env, **options}, capture_output=True, text=True, timeout=15)

    return run


@pytest.mark.parametrize("options,compiled", [({}, True), ({"SOFTWHERE_COMPILE_NMS": "0"}, False)])
def test_knn_study_invokes_valid_transfer_commands_in_order(tmp_path, launch, options, compiled):
    from transfer_eval import parse_args

    result = launch(FIXED, **options)
    assert result.returncode == 0, result.stderr
    commands = (tmp_path / "attempted").read_text().splitlines()
    for line, name in zip(commands, ("hr512", "ade512", "ade1024", "hr1024"), strict=True):
        script, *argv = shlex.split(line)
        assert script == "lookwhere/transfer_eval.py"
        args = parse_args(argv)
        assert args.task == name.rstrip("0123456789")
        assert (args.query_chunk_size, args.bank_chunk_size) == (
            (512, 16384) if name.endswith("512") else (1024, 8192))
        assert args.native_nms and args.compile is compiled and args.compare_knn and args.deterministic_knn
        assert args.stage2_source == {"f42": Path(FIXED)} and args.seed == 42
        assert args.budgets == [72] and args.distances == [2] and args.limit is None
        assert (args.batch_size, args.workers, args.score_threads) == (16, 4, 8)
        assert args.output == OUT / name and args.shard_dir == Path("scratch dir/test-group") / f"{name}-shards"
        assert (tmp_path / OUT / f"{name}.status").read_text().strip() == "0"
        command = (tmp_path / OUT / f"{name}.command").read_text()
        assert shlex.split(command) == ["./tpu/run_tpu_dist.sh", script, *argv]


@pytest.mark.parametrize("source,options", [
    ([], {}), ([FIXED, FIXED], {}), ([FIXED], {"SOFTWHERE_COMPILE_NMS": ""}),
    ([FIXED], {"SOFTWHERE_COMPILE_NMS": "yes"}), ([FIXED], {"WANDB_GROUP": "../escape"}),
])
def test_invalid_study_arguments_stop_before_setup(tmp_path, launch, source, options):
    assert launch(*source, **options).returncode == 2
    assert not (tmp_path / "personal").exists()


@pytest.mark.parametrize("filename,content", [
    ("weights.pt", ""), ("metrics.json", "{"),
    ("metrics.json", '{"config":{"arm":"progressive","seed":42}}'),
    ("metrics.json", '{"config":{"arm":"fixed","seed":43}}'),
])
def test_wrong_training_source_stops_before_setup(tmp_path, launch, filename, content):
    (tmp_path / FIXED / filename).write_text(content)
    assert launch(FIXED).returncode != 0
    assert not (tmp_path / "personal").exists()


@pytest.mark.parametrize("options", [
    {"LOCK_RC": "1"}, {"PROBE_RC": "2"}, {"PROBE_RC": "0"},
    {"DIRTY": "diff --quiet"}, {"DIRTY": "diff --cached --quiet"},
    {"SCRATCH_KIB": "10485760"}, {"OUT_KIB": "2097152"},
])
def test_failed_preflight_never_invokes_runner(tmp_path, launch, options):
    assert launch(FIXED, **options).returncode != 0
    assert not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("dangling", [False, True])
def test_reject_existing_shard_path(tmp_path, launch, dangling):
    shards = tmp_path / "scratch dir/test-group/hr512-shards"
    shards.parent.mkdir(parents=True)
    if dangling:
        shards.symlink_to("absent")
    else:
        shards.mkdir()
    result = launch(FIXED)
    assert result.returncode != 0 and "hr512-shards" in result.stderr
    assert not (tmp_path / "attempted").exists()
    assert shards.is_symlink() if dangling else shards.is_dir()


@pytest.mark.parametrize("options", [
    {"BUSY": "pt_elastic"}, {"BUSY": "torchrun"}, {"AFTER": "input"}, {"AFTER": "lockfile"},
    {"AFTER": "commit"}, {"AFTER": "collision"},
])
def test_rechecks_between_trials(tmp_path, launch, options):
    assert launch(FIXED, **options).returncode != 0
    assert (tmp_path / OUT / "hr512.status").read_text().strip() == "0"
    assert len((tmp_path / "attempted").read_text().splitlines()) == 1
    if options.get("AFTER") == "collision":
        assert (tmp_path / OUT / "ade512.status").is_symlink()


@pytest.mark.parametrize("options", [
    {"RANKS": "40"}, {"METRICS": '{"config":{"world_size":1}}'}, {"METRICS": "{"},
    {"AFTER": "missing"}, {"AFTER": "symlink"}, {"AFTER": "crash"}, {"RUN_RC": "23"},
])
def test_failed_or_unverifiable_trial_records_status_and_stops(tmp_path, launch, options):
    result = launch(FIXED, **options)
    assert result.returncode == int(options.get("RUN_RC", "15"))
    assert (tmp_path / OUT / "hr512.status").read_text().strip() == str(result.returncode)
    assert len((tmp_path / "attempted").read_text().splitlines()) == 1
