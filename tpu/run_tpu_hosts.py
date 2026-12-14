"""Bootstrap one torchrun parent per already allocated TPU host.

For multiple hosts, supply the same ordered TPU_WORKER_HOSTNAMES, full
TORCH_TPU_TOPOLOGY (comma-separated dimensions) and TORCH_TPU_XPROF_SESSION_ID
on each host. The first worker is the rendezvous master. Compare --dry-run
layout digests across hosts before dispatch. No discovery or launch in dry-run.
"""

import argparse
import hashlib
from ipaddress import IPv4Address
import json
import math
import os
import re
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive(text, field):
    require(re.fullmatch(r"[1-9][0-9]*", text), f"Expected a positive integer in {field}")
    return int(text)


def check_topology(topology, world):
    dimensions = [positive(d, "TORCH_TPU_TOPOLOGY") for d in topology.split(",")]
    require(math.prod(dimensions) == world, "TORCH_TPU_TOPOLOGY must cover the global WORLD_SIZE")


def valid_host(host, multiple):
    """Check literal addresses and DNS labels without a network lookup."""
    if re.fullmatch(r"[0-9.]+", host):
        try:
            addr = IPv4Address(host)
        except ValueError:
            return False
        return not addr.is_unspecified and not addr.is_multicast and not (multiple and addr.is_loopback)
    name = host.removesuffix(".")
    label = r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    return (len(name) <= 253 and not (multiple and name.lower() == "localhost")
            and all(re.fullmatch(label, part) for part in name.split(".")))


def allocation(nodes, local, rank, env):
    """Validate caller-supplied values before TorchTPU can memoize them."""
    require(nodes > 0 and local > 0, "Expected positive --nnodes and --nproc-per-node")
    require(0 <= rank < nodes, "--node-rank must be in [0, nnodes)")
    require(not {"RANK", "LOCAL_RANK", "GROUP_RANK"}.intersection(env),
            "Run once per host outside an existing torchrun worker")
    require(env.get("PET_STANDALONE", "0") == "0", "PET_STANDALONE conflicts with static rendezvous")
    world = nodes * local
    workers = env.get("TPU_WORKER_HOSTNAMES", "").split(",")
    if nodes == 1 and "TPU_WORKER_HOSTNAMES" not in env:
        workers = [env.get("MASTER_ADDR", "127.0.0.1")]
    require(len(workers) == nodes and len({w.lower().removesuffix(".") for w in workers}) == nodes
            and all(valid_host(w, nodes > 1) for w in workers),
            "TPU_WORKER_HOSTNAMES must specify one distinct hostname or IPv4 address per node")
    port = positive(env.get("MASTER_PORT", "29500"), "MASTER_PORT")
    require(port <= 65535, "Invalid MASTER_PORT")
    expected = dict(NNODES=str(nodes), NODE_RANK=str(rank), MASTER_ADDR=workers[0],
                    MASTER_PORT=str(port), WORLD_SIZE=str(world), LOCAL_WORLD_SIZE=str(local),
                    TORCH_TPU_DEVICES_PER_HOST=str(local), SOFTWHERE_BACKEND="tpu", SOFTWHERE_DEVICE="tpu")
    if "NPROC_PER_NODE" in env:
        require(env["NPROC_PER_NODE"] == str(local), "Conflicting NPROC_PER_NODE")
    if nodes > 1 or "TORCH_TPU_TOPOLOGY" in env:
        topology = env.get("TORCH_TPU_TOPOLOGY", "")
        check_topology(topology, world)
        expected["TORCH_TPU_TOPOLOGY"] = topology
    if nodes > 1:
        session = env.get("TORCH_TPU_XPROF_SESSION_ID", "")
        require(session and not any(c.isspace() for c in session), "Set one shared TORCH_TPU_XPROF_SESSION_ID")
        base = positive(env.get("TORCH_TPU_BASE_PORT", "8070"), "TORCH_TPU_BASE_PORT")
        require(base + local <= 65536, "TORCH_TPU_BASE_PORT range exceeds 65535")
        require(not base <= port < base + local, "MASTER_PORT overlaps the TPU device ports")
        expected.update(TPU_WORKER_HOSTNAMES=",".join(workers), TORCH_TPU_XPROF_SESSION_ID=session,
                        TORCH_TPU_BASE_PORT=str(base))
    for key, value in expected.items():
        require(env.get(key, value) == value, f"Conflicting {key}")
    return expected


def check_addresses(expected, addresses):
    endpoints = addresses.split(",")
    local = int(expected["LOCAL_WORLD_SIZE"])
    require(len(endpoints) == int(expected["WORLD_SIZE"]) and len(set(endpoints)) == len(endpoints),
            "Expected one distinct TORCH_TPU_SLICEBUILDER_ADDRESSES endpoint per global chip")
    if int(expected["NNODES"]) > 1:
        base = int(expected["TORCH_TPU_BASE_PORT"])
        workers = expected["TPU_WORKER_HOSTNAMES"].split(",")
        require(endpoints == [f"{host}:{base + i}" for host in workers for i in range(local)],
                "TORCH_TPU_SLICEBUILDER_ADDRESSES differs from worker order or device ports")
    else:
        # Single-host discovery picks unused local ports dynamically.
        for endpoint in endpoints:
            host, _, port = endpoint.rpartition(":")
            require(valid_host(host, False) and positive(port, "device port") <= 65535
                    and port != expected["MASTER_PORT"], "Invalid local TPU endpoint")


def bootstrap(expected):
    # Set the static allocation before importing torch. TorchTPU owns slice
    # setup. Worker RANK and LOCAL_RANK are assigned only by torchrun.
    os.environ.update(expected)
    try:
        from torch.tpu import distributed
    except ImportError:
        raise SystemExit("TorchTPU is required for a live launch") from None
    distributed.set_tpu_launch_env(
        nnodes=int(expected["NNODES"]), nproc_per_node=int(expected["LOCAL_WORLD_SIZE"])
    )
    for key, value in expected.items():
        require(os.environ.get(key) == value, f"TorchTPU changed {key}")
    check_topology(os.environ.get("TORCH_TPU_TOPOLOGY", ""), int(expected["WORLD_SIZE"]))
    check_addresses(expected, os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--nnodes", type=int, required=True)
    parser.add_argument("--nproc-per-node", type=int, required=True, help="Local chips per host")
    parser.add_argument("--node-rank", type=int, required=True, help="Index in the ordered worker list")
    parser.add_argument("--dry-run", action="store_true", help="Check static allocation without importing torch")
    parser.add_argument("script")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if not args.script or args.script.startswith("-"):
        parser.error("Expected a worker script")
    try:
        env = allocation(args.nnodes, args.nproc_per_node, args.node_rank, os.environ)
        if "TORCH_TPU_SLICEBUILDER_ADDRESSES" in os.environ:
            check_addresses(env, os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"])
        # Static TCP rendezvous uses the run ID as its shared store prefix.
        shared = {k: v for k, v in env.items() if k != "NODE_RANK"}
        digest = hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest()
        if args.dry_run:
            print(json.dumps(dict(nnodes=args.nnodes, node_rank=args.node_rank, local_world_size=args.nproc_per_node,
                                  world_size=int(env["WORLD_SIZE"]), layout_sha256=digest)))
            return
        bootstrap(env)
    except ValueError as exc:
        parser.error(str(exc))
    os.execv(sys.executable, [
        sys.executable, "-m", "torch.distributed.run", "--rdzv-backend=static", "--rdzv-endpoint=",
        f"--rdzv-id={digest}", f"--nnodes={args.nnodes}", f"--nproc-per-node={args.nproc_per_node}",
        f"--node-rank={args.node_rank}", f"--master-addr={env['MASTER_ADDR']}",
        f"--master-port={env['MASTER_PORT']}", "--max-restarts=0", args.script, *args.args,
    ])


if __name__ == "__main__":
    main()
