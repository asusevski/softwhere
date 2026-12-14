"""Replicated readiness checkpoints on a shared POSIX directory.

The caller provides a fresh directory, barriers after rank writes, commits
once and barriers again before reading. No process group is needed here.
"""

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import tempfile

import torch

from lookwhere.device_utils import cpu_state_dict


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _canonical(value):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite checkpoint tensor")
        # Flatten first for scalar Adam steps. Byte views also work for BF16.
        flat = tensor.reshape(-1).clone(memory_format=torch.contiguous_format)
        return ["tensor", str(tensor.dtype), list(tensor.shape),
                sha256(flat.view(torch.uint8).numpy()).hexdigest()]
    if isinstance(value, dict):
        # JSON object keys would collapse optimizer parameter 0 and string "0".
        return ["dict", [[_canonical(k), _canonical(value[k])] for k in sorted(value, key=_json)]]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [_canonical(v) for v in value]]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"Unsupported checkpoint value {type(value).__name__}")


def state_digest(state: dict) -> str:
    """Hash logical tensor values, shapes, dtypes and typed nested metadata."""
    if not isinstance(state, dict):
        raise ValueError("Expected a state dictionary")
    return sha256(_json(_canonical(state))).hexdigest()


def _check(root, rank, world, step):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a checkpoint directory")
    if (any(type(n) is not int for n in (rank, world, step))
            or not 0 <= rank < world or step < 0):
        raise ValueError("Invalid checkpoint rank, world or step")


def _publish(path, data):
    # A same-directory hard link publishes complete bytes without replacement,
    # even when another writer races us. Persist the directory entry as well.
    with tempfile.NamedTemporaryFile(dir=path.parent) as pending:
        pending.write(data)
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid checkpoint file {path.name}")
    return path.read_bytes()


def _filename(rank):
    return f"rank-{rank:04d}.pt"


def _receipt(rank, world, step, state):
    if (not isinstance(state, dict) or set(state) != {"model", "optimizer"}
            or not all(isinstance(v, dict) for v in state.values())):
        raise ValueError("Expected model and optimizer state dictionaries")
    return dict(rank=rank, world=world, step=step, state_sha256=state_digest(state))


def write_rank(root: Path, rank: int, world: int, step: int, state: dict) -> None:
    """Durably publish this rank's detached CPU snapshot exactly once."""
    _check(root, rank, world, step)
    if (root / "manifest.json").exists():
        raise FileExistsError("Checkpoint already committed")
    state = cpu_state_dict(state)
    stream = io.BytesIO()
    torch.save(dict(state=state, **_receipt(rank, world, step, state)), stream)
    _publish(root / _filename(rank), stream.getvalue())


def _read_rank(root, rank, world, step, expected=None):
    data = _read(root / _filename(rank))
    digest = sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Shard SHA-256 mismatch for rank {rank}")
    try:
        record = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    except Exception as exc:
        raise ValueError(f"Unreadable checkpoint for rank {rank}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"Invalid checkpoint for rank {rank}")
    state = record.pop("state", None)
    receipt = _receipt(rank, world, step, state)
    if _json(record) != _json(receipt):
        raise ValueError(f"Checkpoint metadata or state mismatch for rank {rank}")
    return state, receipt["state_sha256"], digest


def _manifest(world, step, identity, state_hash, shards):
    if not isinstance(identity, dict) or json.loads(_json(identity)) != identity:
        raise ValueError("Expected a JSON object for checkpoint identity")
    if not isinstance(shards, dict) or set(shards) != {_filename(i) for i in range(world)}:
        raise ValueError("Expected one manifest entry per rank")
    if any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h)
           for h in (state_hash, *shards.values())):
        raise ValueError("Invalid checkpoint manifest SHA-256")
    body = dict(version=1, world=world, step=step, identity=identity,
                state_sha256=state_hash, shards=shards)
    # Check the full index on each read without opening another rank's file.
    body["body_sha256"] = sha256(_json(body)).hexdigest()
    return _json(body) + b"\n"


def commit(root: Path, world: int, step: int, identity: dict) -> str:
    """Validate all replicas and publish the manifest last. Return its file SHA-256."""
    _check(root, 0, world, step)
    path = root / "manifest.json"
    if path.exists():
        raise FileExistsError("Checkpoint already committed")
    if {p.name for p in root.iterdir()} != {_filename(i) for i in range(world)}:
        raise ValueError("Expected exactly one checkpoint shard per rank")
    shards, common = {}, None
    for rank in range(world):
        _, digest, shards[_filename(rank)] = _read_rank(root, rank, world, step)
        if common is not None and digest != common:
            raise ValueError(f"Model or optimizer differs at rank {rank}")
        common = digest
    data = _manifest(world, step, identity, common, shards)
    _publish(path, data)
    return sha256(data).hexdigest()


def load_rank(root: Path, rank: int, world: int, step: int, identity: dict) -> dict:
    """Verify the committed index and local shard before returning CPU state."""
    _check(root, rank, world, step)
    data = _read(root / "manifest.json")
    index = json.loads(data)
    if not isinstance(index, dict):
        raise ValueError("Invalid checkpoint manifest")
    shards, common = index.get("shards"), index.get("state_sha256")
    if data != _manifest(world, step, identity, common, shards):
        raise ValueError("Checkpoint manifest or identity mismatch")
    state, digest, _ = _read_rank(root, rank, world, step, shards[_filename(rank)])
    if digest != common:
        raise ValueError("Committed checkpoint state mismatch")
    return state
