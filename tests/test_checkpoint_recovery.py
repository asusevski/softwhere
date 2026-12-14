"""Exercise the actual training entry point across optimizer-step restarts."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import yaml
from PIL import Image

import train as otl
from tokenlearner.checkpoint import resume_step
from tokenlearner.device import save_checkpoint_cpu


def _fixture(root, world_size, workers, checkpoint_steps):
    cfg = otl.load_config(str(Path(otl.__file__).parent / "configs/vit_b16_imagenette.yaml"))
    cfg["model"].update(img_size=32, patch_size=8, embed_dim=32, depth=2, num_heads=2,
                        mlp_dim=64, tokenlearner_loc=1, num_tokens=4, num_classes=2,
                        drop_rate=0.2, drop_path_rate=0.1)
    cfg["data"].update(root=str(root), num_workers=workers)
    cfg["train"].update(epochs=2, batch_size=2, grad_accum_steps=2, warmup_epochs=0,
                        checkpoint_steps=checkpoint_steps, eval_steps=2)
    cfg["eval"].update(batch_size=2)
    (root / "train.yaml").write_text(yaml.safe_dump(cfg))
    rng = np.random.default_rng(8)
    # Three optimizer updates per rank per epoch, one leftover microbatch.
    for split, count in (("train", 14 * world_size), ("val", 5)):
        for i in range(count):
            folder = root / split / str(i % 2)
            folder.mkdir(parents=True, exist_ok=True)
            pixels = rng.integers(0, 256, size=(40, 48, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{i}.png")


def _run_pair(rank, root, world_size, saved_step):
    def snapshot(state, path):
        assert rank == 0
        save_checkpoint_cpu(state, path)
        if state["global_step"] == saved_step:
            shutil.copyfile(path, root / "restart.pt")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("WANDB_MODE", "disabled")
        mp.setenv("WORLD_SIZE", str(world_size))
        mp.setenv("RANK", str(rank))
        mp.setenv("LOCAL_RANK", str(rank))
        mp.setattr(otl, "save_checkpoint_cpu", snapshot)
        for name in ("full", "resumed"):
            argv = ["train.py", "--config", str(root / "train.yaml"), "--device", "cpu",
                    "--no-xprof", "--output", str(root / name)]
            if name == "resumed":
                argv.extend(["--resume", str(root / "restart.pt")])
            if world_size > 1:
                dist.init_process_group("gloo", rank=rank, world_size=world_size,
                                        init_method=(root / f"dist-{name}").as_uri())
            mp.setattr(sys, "argv", argv)
            otl.main()


@pytest.mark.parametrize("world_size,workers,step", [(1, 0, 4), (1, 1, 3), (1, 1, 2), (2, 0, 2)])
def test_restart_matches_uninterrupted_training(tmp_path, world_size, workers, step):
    _fixture(tmp_path, world_size, workers, step)
    if world_size == 1:
        _run_pair(0, tmp_path, world_size, step)
    else:
        torch.multiprocessing.spawn(_run_pair, args=(tmp_path, world_size, step), nprocs=world_size)
    full, resumed = [torch.load(tmp_path / name / "last.pt", map_location="cpu", weights_only=True)
                     for name in ("full", "resumed")]
    assert full["global_step"] == resumed["global_step"] == 6
    assert len(resumed["rng"]) == world_size
    for key in ("model", "optim", "rng", "scaler", "best_acc", "last_acc"):
        torch.testing.assert_close(resumed[key], full[key], rtol=0, atol=0)


def test_legacy_step_and_incompatible_schedule():
    cfg = {"train": {"epochs": 3, "batch_size": 4}, "world_size": 2, "steps_per_epoch": 10}
    assert resume_step({"epoch": 0}, cfg, 10) == 10
    assert resume_step({"epoch": 1, "global_step": 12}, cfg, 10) == 12
    with pytest.raises(ValueError, match="world_size"):
        resume_step({"cfg": {"world_size": 4}, "global_step": 12}, cfg, 10)
    with pytest.raises(ValueError, match="batch_size"):
        resume_step({"cfg": {"train": {"batch_size": 2}}, "global_step": 12}, cfg, 10)


def test_interrupted_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    save_checkpoint_cpu({"global_step": 2}, path)

    def fail(state, stream):
        stream.write(b"partial data")
        raise OSError("write interrupted")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="interrupted"):
        save_checkpoint_cpu({"global_step": 4}, path)
    assert torch.load(path, weights_only=True)["global_step"] == 2
    assert list(tmp_path.iterdir()) == [path]
