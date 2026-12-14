"""Synthetic allocations only. Both TorchTPU and the torchrun entry point are fakes."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tpu.run_tpu_hosts import allocation, check_addresses


LAUNCHER = Path(__file__).resolve().parents[1] / "tpu/run_tpu_hosts.py"
HOSTS = "TPU_WORKER_HOSTNAMES"
SESSION = "TORCH_TPU_XPROF_SESSION_ID"
TOPOLOGY = "TORCH_TPU_TOPOLOGY"
ADDRESSES = "TORCH_TPU_SLICEBUILDER_ADDRESSES"
ENV = {HOSTS: "alpha.test,192.0.2.2", SESSION: "shared-test-session", TOPOLOGY: "2,4,1"}
ENDPOINTS = ",".join(f"{host}:{8070 + d}" for host in ENV[HOSTS].split(",") for d in range(4))


@pytest.mark.parametrize("key,value", [
    (HOSTS, ""), (HOSTS, "alpha"), (HOSTS, "alpha,"), (HOSTS, "alpha,ALPHA"),
    (HOSTS, "alpha,localhost"), (HOSTS, "alpha,127.0.0.1"), (HOSTS, "alpha,beta:1234"),
    (HOSTS, "alpha,bad..test"), (HOSTS, "alpha,192.0.2.999"), (HOSTS, "alpha,alpha."),
    (SESSION, ""), (SESSION, " "), (TOPOLOGY, ""), (TOPOLOGY, "2,2"), (TOPOLOGY, "2,0,4"),
    (TOPOLOGY, "2x4"), ("NNODES", "3"), ("NODE_RANK", "0"), ("MASTER_ADDR", "192.0.2.2"),
    ("MASTER_PORT", "65536"), ("MASTER_PORT", "8072"), ("TORCH_TPU_BASE_PORT", "65534"),
    ("WORLD_SIZE", "4"), ("LOCAL_WORLD_SIZE", "8"), ("TORCH_TPU_DEVICES_PER_HOST", "8"),
    ("NPROC_PER_NODE", "8"), ("LOCAL_RANK", "1"), ("RANK", "4"), ("PET_STANDALONE", "1"),
    ("SOFTWHERE_DEVICE", "cpu"),
])
def test_inconsistent_allocation(key, value):
    with pytest.raises(ValueError):
        allocation(2, 4, 1, ENV | {key: value})


@pytest.mark.parametrize("nodes,local,rank", [(0, 4, 0), (2, 0, 1), (2, 4, -1), (2, 4, 2)])
def test_invalid_counts_or_rank(nodes, local, rank):
    with pytest.raises(ValueError):
        allocation(nodes, local, rank, ENV)


@pytest.mark.parametrize("key", [HOSTS, SESSION, TOPOLOGY])
def test_missing_shared_settings(key):
    with pytest.raises(ValueError, match=key):
        allocation(2, 4, 1, {k: v for k, v in ENV.items() if k != key})


def test_slice_order_and_ports():
    expected = allocation(2, 4, 1, ENV)
    check_addresses(expected, ENDPOINTS)
    for bad in ("", ENDPOINTS.split(",")[0], ENDPOINTS.replace("8070", "8071"),
                ENDPOINTS.replace("8073", "9000"), ",".join(reversed(ENDPOINTS.split(",")))):
        with pytest.raises(ValueError):
            check_addresses(expected, bad)


# Test the real execv boundary without contacting devices, sockets or a shell.
API = r"""
import os

def set_tpu_launch_env(*, nnodes, nproc_per_node):
    env = os.environ
    assert env["SOFTWHERE_BACKEND"] == env["SOFTWHERE_DEVICE"] == "tpu"
    assert "RANK" not in env and "LOCAL_RANK" not in env
    assert int(env["WORLD_SIZE"]) == nnodes * nproc_per_node
    assert int(env["LOCAL_WORLD_SIZE"]) == nproc_per_node
    env["CALLED"] = f"{nnodes},{nproc_per_node}"
    if nnodes == 1:
        env["TORCH_TPU_TOPOLOGY"] = "2,2"
        endpoints = ["localhost:9301", "localhost:9381", "localhost:9471", "localhost:9389"]
    else:
        base = int(env.get("TORCH_TPU_BASE_PORT", "8070"))
        endpoints = [f"{h}:{base+i}" for h in env["TPU_WORKER_HOSTNAMES"].split(",")
                     for i in range(nproc_per_node)]
    env.setdefault("TORCH_TPU_SLICEBUILDER_ADDRESSES", ",".join(endpoints))
    if env.get("CHANGE"):
        env[env["CHANGE"]] = "wrong"
"""
TORCHRUN = r"""
import json, os, sys

print(json.dumps(dict(args=sys.argv[1:], setup=os.environ["CALLED"],
                      world=os.environ["WORLD_SIZE"], local=os.environ["LOCAL_WORLD_SIZE"],
                      endpoints=os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"])))
"""


@pytest.fixture
def launch(tmp_path):
    torch = tmp_path / "torch"
    (torch / "tpu").mkdir(parents=True)
    (torch / "distributed").mkdir()
    (torch / "__init__.py").write_text('import os\nassert "NO_IMPORT" not in os.environ\n')
    (torch / "tpu/__init__.py").touch()
    (torch / "tpu/distributed.py").write_text(API)
    (torch / "distributed/__init__.py").touch()
    (torch / "distributed/run.py").write_text(TORCHRUN)

    def run(*args, env=ENV, nodes=2, local=4, rank=1, dry=False):
        command = [sys.executable, "-BS", str(LAUNCHER), "--nnodes", str(nodes),
                   "--nproc-per-node", str(local), "--node-rank", str(rank)]
        if dry:
            command.append("--dry-run")
        return subprocess.run([*command, "worker script.py", *args], cwd=tmp_path,
                              env=dict(PYTHONPATH=str(tmp_path), PYTHONDONTWRITEBYTECODE="1") | env,
                              capture_output=True, text=True, timeout=10)
    return run


def test_dry_run_shared_layout_no_import_or_disclosure(launch):
    env = ENV | {"NO_IMPORT": "1"}
    def plan(rank, values):
        proc = launch("--private", "opaque-argument", rank=rank, env=values, dry=True)
        assert proc.returncode == 0, proc.stderr
        for value in ("alpha.test", env[SESSION], "opaque-argument"):
            assert value not in proc.stdout + proc.stderr
        parsed = json.loads(proc.stdout)
        assert parsed["node_rank"] == rank and parsed["world_size"] == 8 and parsed["local_world_size"] == 4
        return parsed["layout_sha256"]

    digest = plan(0, env)
    assert digest == plan(1, env)
    for updates in ({SESSION: "different"}, {TOPOLOGY: "4,2,1"}, {HOSTS: "alpha.test,bravo.test"},
                    {"MASTER_PORT": "23456"}, {"TORCH_TPU_BASE_PORT": "9030"}):
        assert digest != plan(1, env | updates)


def test_exec_static_torchrun_with_local_size_and_literal_args(launch):
    args = ["--train", "a b", "$(exit 88)", "--node-rank", "9", "--dry-run"]
    for rank in (0, 1):
        proc = launch(*args, rank=rank)
        assert proc.returncode == 0, proc.stderr
        result = json.loads(proc.stdout)
        assert (result["setup"], result["local"], result["world"]) == ("2,4", "4", "8")
        assert result["endpoints"] == ENDPOINTS
        argv = result["args"]
        assert argv[-len(args)-1:] == ["worker script.py", *args]
        assert {"--nnodes=2", "--nproc-per-node=4", f"--node-rank={rank}", "--master-addr=alpha.test",
                "--master-port=29500", "--rdzv-backend=static", "--max-restarts=0"} <= set(argv)
        digest = json.loads(launch(rank=rank, dry=True).stdout)["layout_sha256"]
        assert f"--rdzv-id={digest}" in argv


@pytest.mark.parametrize("key", ["WORLD_SIZE", "LOCAL_WORLD_SIZE", "NNODES", "NODE_RANK", "MASTER_PORT",
                                 "MASTER_ADDR", SESSION, HOSTS, TOPOLOGY, ADDRESSES])
def test_runtime_cannot_change_allocation(launch, key):
    proc = launch(env=ENV | {"CHANGE": key})
    assert proc.returncode != 0 and not proc.stdout


def test_custom_ports_and_stale_address_rejection(launch):
    env = ENV | {"MASTER_PORT": "27777", "TORCH_TPU_BASE_PORT": "8123"}
    result = json.loads(launch(env=env).stdout)
    assert "--master-port=27777" in result["args"]
    assert result["endpoints"].split(",")[0] == "alpha.test:8123"
    assert launch(env=env | {ADDRESSES: ENDPOINTS}, dry=True).returncode != 0


def test_alternate_synthetic_shape(launch):
    env = ENV | {HOSTS: "a.test,b.test,c.test", TOPOLOGY: "2,3", "NODE_RANK": "2",
                 "NNODES": "3", "WORLD_SIZE": "6", "LOCAL_WORLD_SIZE": "2"}
    proc = launch(env=env, nodes=3, local=2, rank=2)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert (result["setup"], result["local"], result["world"]) == ("3,2", "2", "6")
    assert len(result["endpoints"].split(",")) == 6
    assert "--nproc-per-node=2" in result["args"]


def test_single_host_runtime_discovers_local_ports(launch):
    proc = launch(env={}, nodes=1, rank=0)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["setup"] == "1,4" and result["world"] == result["local"] == "4"
    assert len(result["endpoints"].split(",")) == 4
