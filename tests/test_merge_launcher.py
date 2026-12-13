"""Run the PR28 launcher and shared guards in isolation with a fake TPU runner."""

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from test_quota_launcher import BASE, HEAD, NEW, OLD, PRIOR, REVISION, SCRATCH, digest, make_prior, manifest

SCRIPT = Path("tpu/run_merge_study.sh")
ROOT = Path(__file__).resolve().parents[1]
QUOTA = Path("personal/quota-1aae8d8")
PR27 = "1aae8d8be2176647bd4311cb7adf1a8443e9c946"
GROUP = "merge-abcdef0"
TRIALS = ("seq_hr72", "merge_hr72", "merge_ade72", "seq_ade72")


def make_quota(tmp):
    make_prior(tmp)
    prior, quota = tmp / PRIOR, tmp / QUOTA
    quota.mkdir()
    (quota / "commit").write_text(PR27 + "\n")
    shutil.copy(prior / "commit", quota / "prior.commit")
    shutil.copy(prior / "outputs.sha256", quota / "prior.sha256")
    shutil.copy(prior / "inputs.sha256", quota)
    for role in OLD:
        (quota / role).mkdir()
        shutil.copy(prior / role / "metrics.json", quota / role)
    for role in NEW:
        (quota / role).mkdir()
        (quota / f"{role}.status").write_text("0\n")
        weights = quota / role / "weights.pt"
        weights.write_bytes(role.encode())
        report = json.loads((prior / ("c" + role[1:]) / "metrics.json").read_bytes())
        report["config"]["coverage_assignment"] = "rank" if role.startswith("q") else "spatial"
        report["checkpoint_sha256"] = digest(weights)
        (quota / role / "metrics.json").write_text(json.dumps(report))
    (quota / "outputs.sha256").write_text(manifest(quota, NEW))


RUNNER = r"""
import json
import os
from pathlib import Path
import sys

argv = sys.argv[1:]
with open("attempted", "a") as stream:
    print(json.dumps(argv), file=stream)
dest = Path(argv[argv.index("--output") + 1])
shards = Path(argv[argv.index("--shard-dir") + 1])
scratch = shards.parent
env = os.environ
assert env["WANDB_GROUP"] == dest.parent.name == scratch.name
assert env["SOFTWHERE_XPROF"] == "1" and env["SOFTWHERE_XPROF_STEPS"] == "5"
assert env["SOFTWHERE_XPROF_DIR"] == str(scratch / "xprof")
assert env["WANDB_DIR"] == str(scratch / "wandb")
assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "1"
fault = env["FAULT"] if env["AT"] == dest.name else ""
print("==> Launching torchrun --nproc_per_node=4 test")
dest.mkdir()
shards.mkdir()
if fault != "leak":
    shards.rmdir()
config = dict(world_size=1 if fault == "ranks" else 4)
(dest / "metrics.json").write_text(json.dumps(dict(config=config)))
for rank in (3, 2, 0, 10 if fault == "cleanup" else 1):
    print(f"Completed sparsity cleanup rank={rank}", end="")
if fault.startswith(("personal/", "lookwhere/")):
    Path(fault).write_bytes(b"changed")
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
        "df": ('if [[ $FAULT == low && -f attempted && ${!#} == scratch* ]]; then '
               'echo "fs 0 0 10485760"; else echo "fs 0 0 20000000"; fi'),
        "stat": 'if [[ $FAULT == disk && ${!#} != / ]]; then echo 2; else echo 1; fi',
    }.items():
        script = tools / name
        script.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        script.chmod(0o755)
    (tmp_path / "uv.lock").write_text("fixture")
    (tmp_path / "lookwhere").mkdir()
    for path in (BASE, HEAD):
        (tmp_path / path).write_bytes(path.name.encode())
    make_quota(tmp_path)
    (tmp_path / "tpu").mkdir()
    for path in (SCRIPT, Path("tpu/study.sh")):
        shutil.copy(ROOT / path, tmp_path / path)
    runner = tmp_path / "tpu/run_tpu_dist.sh"
    runner.write_text(f"#!{sys.executable} -ISB\n" + RUNNER)
    runner.chmod(0o755)

    def run(*args, at=TRIALS[0], fault="", group=None):
        env = dict(PATH=str(tools), PY=sys.executable, HOME=str(tmp_path), SOFTWHERE_SCRATCH=str(SCRATCH),
                   SOFTWHERE_KNN_TILE="512x16384", FAULT=str(fault), AT=at)
        if group is not None:
            env["WANDB_GROUP"] = group
        return subprocess.run([str(SCRIPT), *args], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=20)
    return run


def attempts(tmp):
    return [json.loads(line) for line in (tmp / "attempted").read_text().splitlines()]


@pytest.mark.parametrize("group", [None, "merge-abcdef0-r1"])
def test_frozen_replay_queue(tmp_path, launch, group):
    from transfer_eval import parse_args

    prior, quota = tmp_path / PRIOR, tmp_path / QUOTA
    before = manifest(prior, OLD), manifest(quota, NEW)
    result = launch(f"{PRIOR}/", QUOTA, group=group)
    assert result.returncode == 0, result.stderr
    out = Path("personal") / (group or GROUP)
    root = tmp_path / out
    assert (root / "inputs.sha256").read_bytes() == (prior / "inputs.sha256").read_bytes()
    assert (root / "coverage.commit").read_text() == REVISION + "\n"
    assert (root / "quota.commit").read_text() == PR27 + "\n"
    assert (root / "coverage.sha256").read_text() == before[0] == manifest(prior, OLD)
    assert (root / "quota.sha256").read_text() == before[1] == manifest(quota, NEW)
    assert {p.name for p in root.iterdir() if p.is_dir()} == set(TRIALS)
    for name, argv in zip(TRIALS, attempts(tmp_path), strict=True):
        assert (root / f"{name}.status").read_text() == "0\n"
        assert shlex.split((root / f"{name}.command").read_text()) == ["./tpu/run_tpu_dist.sh", *argv]
        args = parse_args(argv[1:])
        assert args.quota_study and args.merge_replay and args.limit is None
        assert args.score_merge == name.startswith("merge_")
        assert tuple(args.stage2_source) == OLD + NEW
        assert argv == [
            "lookwhere/transfer_eval.py", "--task", name.split("_")[1][:-2],
            *(x for role in OLD + NEW for x in ("--stage2-source", f"{role}={(PRIOR if role in OLD else QUOTA) / role}")),
            "--distances", "2", "--budgets", "72", "--seed", "42", "--native-nms", "--compile",
            "--native-knn", "--deterministic-knn", "--query-chunk-size", "1024",
            "--bank-chunk-size", "8192", "--score-threads", "8", "--batch-size", "16",
            "--workers", "4", "--shard-dir", str(SCRATCH / out.name / f"{name}-shards"),
            "--quota-study", "--merge-replay", *(["--score-merge"] if name.startswith("merge_") else []),
            "--output", str(out / name),
        ]
    assert launch(PRIOR, QUOTA, group=group).returncode != 0
    assert len(attempts(tmp_path)) == 4


@pytest.mark.parametrize("path", [
    BASE, HEAD, PRIOR / "commit", QUOTA / "commit", PRIOR / "inputs.sha256", QUOTA / "inputs.sha256",
    PRIOR / "outputs.sha256", QUOTA / "outputs.sha256", QUOTA / "prior.commit", QUOTA / "prior.sha256",
    PRIOR / "c42.status", QUOTA / "q43.status", PRIOR / "f42/weights.pt", QUOTA / "s43/weights.pt",
    PRIOR / "c43/metrics.json", QUOTA / "c43/metrics.json", QUOTA / "q42/metrics.json",
])
def test_invalid_source_before_setup(tmp_path, launch, path):
    target = tmp_path / path
    target.write_bytes(target.read_bytes() + (b"\n" if target.suffix == ".json" else b"changed"))
    assert launch(PRIOR, QUOTA).returncode != 0
    assert not (tmp_path / "personal" / GROUP).exists()
    assert not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("fault", ["digest", "pair", "assignment"])
def test_invalid_fit_even_with_updated_manifest(tmp_path, launch, fault):
    quota = tmp_path / QUOTA
    path = quota / "q42/metrics.json"
    report = json.loads(path.read_bytes())
    if fault == "digest":
        (quota / "q42/weights.pt").write_bytes(b"changed")
    elif fault == "pair":
        report["pairing"]["epoch_order_sha256"].reverse()
    else:
        report["config"]["coverage_assignment"] = "spatial"
    path.write_text(json.dumps(report))
    (quota / "outputs.sha256").write_text(manifest(quota, NEW))
    assert launch(PRIOR, QUOTA).returncode != 0
    assert not (tmp_path / "attempted").exists()


@pytest.mark.parametrize("at,fault", [
    (0, "ranks"), (0, "crash"), (0, "exit"), (0, "busy"), (0, "low"), (0, "leak"),
    (1, "cleanup"), (2, PRIOR / "commit"), (2, QUOTA / "prior.sha256"),
    (3, PRIOR / "c43/weights.pt"), (3, QUOTA / "s42/weights.pt"), (3, QUOTA / "q43/metrics.json"),
    (3, BASE), (3, Path("personal") / GROUP / "quota.sha256"),
])
def test_stop_on_failed_trial_or_drift_including_last_check(tmp_path, launch, at, fault):
    result = launch(PRIOR, QUOTA, at=TRIALS[at], fault=fault)
    assert result.returncode != 0
    assert len(attempts(tmp_path)) == at + 1
    if fault in ("ranks", "crash", "exit"):
        assert result.returncode == (7 if fault == "exit" else 15)
    if fault == "cleanup":
        assert "Missing merge_hr72 cleanup for rank 1" in result.stderr
    if fault == "low":
        assert "more than 10 GiB" in result.stderr


@pytest.mark.parametrize("args,options", [
    ([], {}), ([PRIOR], {}), ([QUOTA, PRIOR], {}), ([PRIOR, QUOTA], {"group": "../bad"}),
    ([PRIOR, QUOTA], {"fault": "disk"}), ([PRIOR, QUOTA], {"fault": "locked"}),
])
def test_invalid_invocation_or_resource(tmp_path, launch, args, options):
    assert launch(*args, **options).returncode != 0
    assert not (tmp_path / "attempted").exists()


def test_preserve_stale_scratch(tmp_path, launch):
    stale = tmp_path / SCRATCH / GROUP / "merge_hr72-shards"
    stale.parent.mkdir(parents=True)
    stale.symlink_to("missing")
    result = launch(PRIOR, QUOTA)
    assert result.returncode != 0 and stale.name in result.stderr
    assert stale.is_symlink()
    assert len(attempts(tmp_path)) == 1
