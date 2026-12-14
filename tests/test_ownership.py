"""Analytical CPU checks for readiness ownership. The torchrun smoke is separate."""

from hashlib import sha256
import json

import pytest
import torch

from tpu.ownership import batch_ids, check_epoch, check_layout


def _shards(epoch, world=4):
    return {rank: [batch_ids(s, rank, world) for s in range(8 * epoch, 8 * epoch + 8)]
            for rank in range(world)}


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_exact_global_permutation_valid_counts_and_digest(world):
    for epoch in (0, 1):
        shards = _shards(epoch, world)
        steps = [[shards[r][i] for r in range(world)] for i in range(8)]
        batches = [[x for part in parts for x in part] for parts in steps]
        serial = torch.randperm(509, generator=torch.Generator(device="cpu").manual_seed(42 + epoch))
        assert all(len(part) == 64 // world for parts in steps for part in parts)
        assert [sum(x != -1 for x in batch) for batch in batches] == [64] * 7 + [61]
        assert [x for batch in batches for x in batch] == serial.tolist() + [-1] * 3
        assert sum(x for batch in batches for x in batch if x >= 0) == 508 * 509 // 2
        expected = sha256(json.dumps(steps, separators=(",", ":")).encode("ascii")).hexdigest()
        assert check_epoch(dict(reversed(shards.items())), epoch) == expected


def test_restart_is_random_access_and_rng_neutral():
    before = torch.random.get_rng_state()
    full = {r: [batch_ids(s, r, 4) for s in range(16)] for r in range(4)}
    assert [sum(i >= 0 for i in full[r][7]) for r in range(4)] == [16, 16, 16, 13]
    # Request the second epoch out of order, with no preceding calls on a sampler.
    resume = {r: [batch_ids(s, r, 4) for s in reversed(range(8, 16))][::-1] for r in reversed(range(4))}
    tail = {r: ids[8:] for r, ids in full.items()}
    assert resume == tail and check_epoch(resume, 1) == check_epoch(tail, 1)
    assert check_epoch(_shards(0), 0) != check_epoch(resume, 1)
    assert torch.equal(before, torch.random.get_rng_state())


def test_custom_sizes_and_masked_only_ranks():
    # No drop-last or resampling a real example to fill a partial step.
    assert batch_ids(0, 0, 4, size=1, batch=8) == [0, -1]
    assert batch_ids(0, 3, 4, size=1, batch=8) == [-1, -1]
    for step in (0, 1, 2, 3):
        order = torch.randperm(12, generator=torch.Generator().manual_seed(19 + step // 2)).tolist()
        assert batch_ids(step, 1, 2, size=12, batch=6, seed=19) == order[step % 2 * 6 + 3:step % 2 * 6 + 6]


@pytest.mark.parametrize("bad", [
    dict(step=-1), dict(step=True), dict(rank=-1), dict(rank=4), dict(world=0), dict(world=3),
    dict(world=False), dict(batch=0), dict(batch=2), dict(size=0), dict(seed=-1), dict(step=8, seed=2**64-1),
])
def test_bad_sample_geometry(bad):
    with pytest.raises(ValueError):
        batch_ids(**{**dict(step=0, rank=0, world=4), **bad})


def test_reject_permutation_preserving_ownership_and_padding_errors():
    shards = _shards(1)
    with pytest.raises(ValueError):
        check_epoch(shards, 0)
    shards[0], shards[1] = shards[1], shards[0]
    with pytest.raises(ValueError):
        check_epoch(shards, 1)
    shards = _shards(1)
    shards[2][0], shards[2][1] = shards[2][1], shards[2][0]
    with pytest.raises(ValueError):
        check_epoch(shards, 1)
    shards = _shards(1)
    tail = shards[3][-1]
    tail[-1], tail[-4] = tail[-4], tail[-1]
    with pytest.raises(ValueError):
        check_epoch(shards, 1)


def test_missing_rank_step_duplicate_and_non_integer_ids():
    shards = _shards(0)
    for bad in ({}, {1: shards[1]}, {False: shards[0], 1: shards[1], 2: shards[2], 3: shards[3]},
                {**shards, 3: shards[3][:-1]}):
        with pytest.raises(ValueError):
            check_epoch(bad, 0)
    for invalid in (shards[0][0][1], float(shards[0][0][0]), -1, 509):
        shards[0][0][0] = invalid
        with pytest.raises(ValueError):
            check_epoch(shards, 0)
    with pytest.raises(ValueError):
        check_epoch(_shards(0), -1)


def _env(rank, width=2):
    return dict(RANK=str(rank), WORLD_SIZE="4", LOCAL_RANK=str(rank % width),
                LOCAL_WORLD_SIZE=str(width), GROUP_RANK=str(rank // width))


@pytest.mark.parametrize("width", [2, 4])
def test_single_and_two_group_layout_is_numeric_only(width):
    for rank in range(4):
        env = dict(_env(rank, width), UNUSED="ignored")
        info = check_layout(env, rank, 4)
        assert info == dict(rank=rank, local_rank=rank % width, host=rank // width, hosts=4 // width,
                            world_size=4, local_world_size=width)
        assert all(type(v) is int for v in info.values())


@pytest.mark.parametrize("key", list(_env(2)))
def test_missing_or_malformed_layout_is_redacted(key):
    env = _env(2)
    del env[key]
    with pytest.raises(ValueError):
        check_layout(env, 2, 4)
    for bad in ("unrelated-text", " 2", "-1", 2, "2.0"):
        env[key] = bad
        with pytest.raises(ValueError) as caught:
            check_layout(env, 2, 4)
        assert "unrelated-text" not in str(caught.value)


@pytest.mark.parametrize("change", [
    dict(RANK="0"), dict(WORLD_SIZE="8"), dict(LOCAL_WORLD_SIZE="0"), dict(LOCAL_WORLD_SIZE="3"),
    dict(GROUP_RANK="0"), dict(GROUP_RANK="2"), dict(LOCAL_RANK="1"), dict(GROUP_RANK="0", LOCAL_RANK="2"),
])
def test_invalid_or_noncontiguous_layout(change):
    with pytest.raises(ValueError):
        check_layout(dict(_env(2), **change), 2, 4)
