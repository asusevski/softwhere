"""Interrupt the real mini trainer mid-permutation using the offline tiny ViT."""

import random
from contextlib import nullcontext
from functools import partial

import numpy as np
from PIL import Image
import pytest
import torch

import mini_end_to_end as mini
from device_utils import DistributedContext, load_state_dict_cpu
from test_ablation_features import weights  # noqa: F401


class Interrupted(Exception):
    pass


@pytest.fixture
def trial(weights, tmp_path, monkeypatch):
    checkpoint, initial, device = weights
    ctx = DistributedContext(enabled=False, rank=0, local_rank=0, world_size=1,
                             backend=None, device=device)
    rng = np.random.default_rng(17)
    for i in range(9):
        folder = tmp_path / "train" / str(i % 2)
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(256, size=(32, 36, 3), dtype=np.uint8)).save(folder / f"{i}.jpg")

    monkeypatch.setattr(mini, "init_wandb", lambda *a, **kw: nullcontext(None))
    monkeypatch.setattr(mini.XProfCapture, "log_to_wandb", lambda *a, **kw: None)
    flags = [
        "--checkpoint", str(checkpoint), "--init-head", str(initial),
        "--image-glob", str(tmp_path / "train" / "*" / "*.jpg"), "--stratified",
        "--n-images", "9", "--seed", "42", "--sampling", "shuffle", "--input-mode", "device",
        "--batch-size", "2", "--budget", "72", "--lambda-div", "0",
        "--lr", "3e-5", "--no-xprof",
    ]
    batch, step = mini.MiniInputs.batch, mini.train_step

    def run(name, *, resume=False, stop_after=None, extra=(), short=False, penalty=1):
        args = [*flags, "--out", str(tmp_path / f"{name}.pt"), "--lambda-coverage", str(penalty), *extra]
        args.extend(["--steps", "2"] if short else
                    ["--steps", "7", "--save-steps", "2", "4", "6", "--checkpoint-every", "2"])
        if resume:
            args.extend(["--resume", str(tmp_path / f"{name}-resume.pt")])
        batches, before = [], []

        def fetch(inputs, idx):
            if len(batches) == stop_after:
                raise Interrupted
            batches.append(idx.tolist())
            return batch(inputs, idx)

        def observe(args, teacher, student, images, k, head):
            before.append({key: v.clone() for key, v in head.state_dict().items()})
            return step(args, teacher, student, images, k, head)

        with monkeypatch.context() as spy:
            spy.setattr(mini.MiniInputs, "batch", fetch)
            spy.setattr(mini, "train_step", observe)
            mini.train(mini.parse_args(args), ctx)
        return batches, before

    # Each invocation seeds all three global generators.
    py, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            yield run
        finally:
            random.setstate(py)
            np.random.set_state(np_state)


@pytest.mark.parametrize("penalty", [0, 1], ids=["baseline", "regularized"])
def test_resume_matches_uninterrupted_batches_and_raw_heads(trial, tmp_path, penalty):
    run = partial(trial, penalty=penalty)
    run("short", short=True)
    batches, before = run("full")
    rng = torch.Generator(device="cpu").manual_seed(42)
    expected = torch.cat([torch.randperm(9, generator=rng) for _ in range(2)])[:14]
    assert batches == expected.reshape(7, 2).tolist()
    # Earlier experiments saved only the raw final head at the shorter duration.
    torch.testing.assert_close(load_state_dict_cpu(tmp_path / "short.pt"), before[2], rtol=0, atol=0)
    for n in (2, 4, 6):
        # The raw export after update n must equal the head entering update n+1.
        saved = load_state_dict_cpu(tmp_path / f"full-step-{n}.pt")
        torch.testing.assert_close(saved, before[n], rtol=0, atol=0)
        assert any(not torch.equal(t, before[0][k]) for k, t in saved.items())

    # The first resumed batch needs the ninth draw and the next permutation's first.
    with pytest.raises(Interrupted):
        run("split", stop_after=4)
    recovery = load_state_dict_cpu(tmp_path / "split-resume.pt")
    assert recovery["global_step"] == 4
    torch.testing.assert_close(recovery["head"], before[4], rtol=0, atol=0)
    assert not (tmp_path / "split-step-6.pt").exists()
    assert not (tmp_path / "split.pt").exists()
    remaining, heads = run("split", resume=True)
    assert remaining == batches[4:]
    torch.testing.assert_close(heads, before[4:], rtol=0, atol=0)
    # Both trainers should advance the periodic optimizer snapshot to step 6.
    recovery = load_state_dict_cpu(tmp_path / "split-resume.pt")
    target = load_state_dict_cpu(tmp_path / "full-resume.pt")
    assert recovery["global_step"] == target["global_step"] == 6
    torch.testing.assert_close(recovery["optim"], target["optim"], rtol=0, atol=0)
    for suffix in ("-step-2", "-step-4", "-step-6", ""):
        actual = load_state_dict_cpu(tmp_path / f"split{suffix}.pt")
        expected = load_state_dict_cpu(tmp_path / f"full{suffix}.pt")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_resume_rejects_changed_recipe_and_manifest(trial, tmp_path):
    with pytest.raises(Interrupted):
        trial("split", stop_after=2)
    with pytest.raises(ValueError, match="raw head"):
        trial("split", extra=("--resume", str(tmp_path / "split-step-2.pt")))
    with pytest.raises(ValueError, match="step 2"):
        trial("split", resume=True, short=True)
    with pytest.raises(ValueError, match="lambda_coverage"):
        trial("split", resume=True, penalty=0)
    for flag, value in (("seed", "43"), ("batch-size", "3"), ("lr", "0.001")):
        with pytest.raises(ValueError, match=flag.replace("-", "_")):
            trial("split", resume=True, extra=(f"--{flag}", value))

    # Check a path-only change and a content-only change at fixed class counts.
    image = tmp_path / "train" / "0" / "0.jpg"
    renamed = image.rename(image.with_name("renamed.jpg"))
    with pytest.raises(ValueError, match="images_sha256"):
        trial("split", resume=True)
    renamed.rename(image)
    image.write_bytes(image.with_name("2.jpg").read_bytes())
    with pytest.raises(ValueError, match="images_sha256"):
        trial("split", resume=True)
    assert not (tmp_path / "split.pt").exists()
