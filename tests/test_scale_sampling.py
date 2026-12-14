"""Check shuffled training draws at both study sizes without models or image I/O."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

import mini_end_to_end as mini


def test_shuffle_is_opt_in_and_needs_an_explicit_seed(capsys):
    assert mini.parse_args([]).sampling == "replacement"
    assert mini.parse_args(["--seed", "42"]).sampling == "replacement"
    with pytest.raises(SystemExit) as exc:
        mini.parse_args(["--sampling", "shuffle"])
    assert exc.value.code == 2
    assert "--seed" in capsys.readouterr().err.split("error:")[-1]
    args = mini.parse_args(["--sampling", "shuffle", "--seed", "0"])
    assert args.sampling == "shuffle" and args.seed == 0


def _reference(count, draws, seed):
    """Concatenate complete permutations before slicing into training steps."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    epochs = (draws + count - 1) // count
    return torch.cat([torch.randperm(count, generator=rng, device="cpu") for _ in range(epochs)])[:draws]


@pytest.mark.parametrize("count,batch", [(1, 16), (3, 16), (17, 16), (16, 16), (19, 1)])
def test_permutation_boundaries_and_rng_isolation(count, batch):
    expected = _reference(count, 40 * batch, 42).view(40, batch)
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        baseline = mini.shuffled_batches(count, batch, seed=42)
        regularized = mini.shuffled_batches(count, batch, seed=42)
        assert torch.equal(state, torch.get_rng_state())
        for row in expected:
            for stream in (baseline, regularized):
                # An unrelated consumer of global randomness cannot unpair B and C.
                torch.rand(7)
                state = torch.get_rng_state()
                ids = next(stream)
                assert torch.equal(state, torch.get_rng_state())
                assert ids.dtype == torch.long and ids.device.type == "cpu"
                assert torch.equal(ids, row)


@pytest.mark.parametrize("count,first_pass,histogram", [
    (512, 8, {31: 384, 32: 128}),
    (9469, 148, {1: 2938, 2: 6531}),
])
def test_four_rank_scale_draws(monkeypatch, count, first_pass, histogram):
    # Uneven class sizes exercise round-robin exhaustion in the full pool.
    sizes = [900] + [950] * 8 + [969]
    pool = [f"train/n{c}/{i:04}.JPEG" for c, size in enumerate(sizes) for i in range(size)]
    monkeypatch.setattr(mini, "collect_image_paths", lambda pattern, n_images: pool[:n_images])
    flags = ["--stratified", "--image-glob", "train/*/*.JPEG", "--seed", "42",
             "--budget", "72", "--steps", "250", "--batch-size", "16"]
    args = mini.parse_args([*flags, "--sampling", "shuffle", "--n-images", str(count)])
    paths = mini.training_image_paths(args)
    legacy = mini.parse_args([*flags, "--n-images", "9469"])
    full = mini.training_image_paths(legacy)
    assert set(full) == set(pool) and paths == full[:count]
    assert [path.split("/")[1] for path in paths[:512]] == [f"n{i % 10}" for i in range(512)]

    visits = Counter()
    for rank in range(4):
        local = mini.shard_paths(paths, SimpleNamespace(world_size=4, rank=rank))
        assert local == paths[rank::4]
        stream = mini.shuffled_batches(len(local), args.batch_size, seed=args.seed + rank)
        steps = torch.stack([next(stream) for _ in range(args.steps)])
        assert steps.shape == (250, 16) and steps.dtype == torch.long and steps.device.type == "cpu"
        assert torch.equal(steps.flatten(), _reference(len(local), 4000, 42 + rank))
        # At step 148 the shorter 2367-image shards must keep all 15 tail
        # entries and take just one draw from their next permutation.
        assert steps[:first_pass - 1].unique().numel() < len(local)
        assert steps[:first_pass].unique().numel() == len(local)
        visits.update(local[i] for i in steps.flatten().tolist())

    assert visits.total() == 16_000
    assert set(visits) == set(paths)
    assert Counter(visits.values()) == histogram


@pytest.mark.parametrize("count,batch", [(0, 16), (-1, 16), (8, 0), (8, -1)])
def test_shuffle_rejects_nonpositive_sizes(count, batch):
    with pytest.raises(ValueError):
        next(mini.shuffled_batches(count, batch, seed=42))
