"""Deterministic CPU sample ownership for the full and resumed readiness runs."""

from collections.abc import Mapping
from hashlib import sha256
import json

import torch


_SIZE, _BATCH, _SEED = 509, 64, 42


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _partition(world, batch):
    _integer(world, "world", 1)
    _integer(batch, "batch", 1)
    if batch % world:
        raise ValueError("global batch must divide evenly across ranks")
    return batch // world


def _padded_order(size, batch, seed, epoch):
    if seed + epoch >= 2**64:
        raise ValueError("epoch seed exceeds the torch generator range")
    generator = torch.Generator(device="cpu").manual_seed(seed + epoch)
    order = torch.randperm(size, generator=generator, device="cpu").tolist()
    return order + [-1] * (-size % batch)


def batch_ids(step: int, rank: int, world: int, *, size: int = _SIZE,
              batch: int = _BATCH, seed: int = _SEED) -> list[int]:
    """Return this rank's contiguous slice at a zero-based global update. Mask -1 slots."""
    width = _partition(world, batch)
    _integer(step, "step")
    _integer(rank, "rank")
    _integer(size, "size", 1)
    _integer(seed, "seed")
    if rank >= world:
        raise ValueError("rank outside world")
    epoch, index = divmod(step, (size + batch - 1) // batch)
    start = index * batch + rank * width
    return _padded_order(size, batch, seed, epoch)[start:start + width]


def check_layout(env: Mapping[str, str], rank: int, world: int) -> dict[str, int]:
    """Validate a homogeneous, contiguous torchrun layout using only five numeric fields."""
    _integer(rank, "rank")
    _integer(world, "world", 1)

    def read(name):
        text = env.get(name)
        if not isinstance(text, str) or not text.isascii() or not text.isdecimal():
            raise ValueError(f"missing or invalid torchrun {name}")
        return int(text)

    if read("RANK") != rank or read("WORLD_SIZE") != world or rank >= world:
        raise ValueError("torchrun rank or world disagrees with the process group")
    width, host, local = read("LOCAL_WORLD_SIZE"), read("GROUP_RANK"), read("LOCAL_RANK")
    if not width or world % width:
        raise ValueError("LOCAL_WORLD_SIZE must divide WORLD_SIZE")
    hosts = world // width
    if host >= hosts or local >= width or host * width + local != rank:
        raise ValueError("inconsistent host and local rank for contiguous torchrun groups")
    return dict(rank=rank, local_rank=local, host=host, hosts=hosts, world_size=world, local_world_size=width)


def check_epoch(shards: dict[int, list[list[int]]], epoch: int) -> str:
    """Check all eight steps and hash compact JSON ordered by step, global rank, local slot."""
    _integer(epoch, "epoch")
    if not isinstance(shards, dict) or not shards or any(type(r) is not int for r in shards):
        raise ValueError("expected nonempty integer rank shards")
    world = len(shards)
    width = _partition(world, _BATCH)
    if set(shards) != set(range(world)):
        raise ValueError("expected contiguous ranks starting at zero")
    order = _padded_order(_SIZE, _BATCH, _SEED, epoch)
    steps = len(order) // _BATCH
    for rank, rows in shards.items():
        if not isinstance(rows, list) or len(rows) != steps:
            raise ValueError(f"rank {rank} must supply {steps} steps")
        for step, ids in enumerate(rows):
            start = step * _BATCH + rank * width
            # Equality to the full permutation plus its exact tail covers duplicates,
            # omissions, misplaced padding and ownership swaps with unchanged totals.
            if (not isinstance(ids, list) or len(ids) != width or any(type(x) is not int for x in ids)
                    or ids != order[start:start + width]):
                raise ValueError(f"wrong sample ownership or padding at step {step}, rank {rank}")
    layout = [[shards[r][s] for r in range(world)] for s in range(steps)]
    return sha256(json.dumps(layout, separators=(",", ":")).encode("ascii")).hexdigest()
