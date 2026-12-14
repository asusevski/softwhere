"""Optimizer-step recovery for the ImageFolder training loop."""

from itertools import islice

import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder


class TrainingImages(ImageFolder):
    """Make torchvision crops/flips independent of worker assignment and prefetch."""

    epoch_seed = 0

    def __getitems__(self, indices):
        # Torchvision's random crop and flip use the CPU generator. Keep this
        # stream separate from dropout even when the loader has no workers.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.epoch_seed + indices[0])
            return [self[index] for index in indices]


class TrainingSampler(DistributedSampler):
    """Rebuild the epoch permutation and skip indices before decoding images."""

    offset = 0

    def set_position(self, epoch, offset):
        self.set_epoch(epoch)
        self.offset = offset
        self.dataset.epoch_seed = self.seed + epoch * len(self.dataset)

    def __iter__(self):
        return islice(super().__iter__(), self.offset, None)

    def __len__(self):
        return super().__len__() - self.offset


def resume_step(checkpoint, cfg, steps_per_epoch):
    """Resolve completed optimizer steps, including older epoch-only saves."""
    previous = checkpoint.get("cfg", {})
    old_train = previous.get("train", {})
    for field in ("world_size", "train_images", "steps_per_epoch"):
        if field in previous and previous[field] != cfg[field]:
            raise ValueError(f"Cannot resume with changed {field}")
    for field, default in (("batch_size", None), ("grad_accum_steps", 1)):
        if old_train and old_train.get(field, default) != cfg["train"].get(field, default):
            raise ValueError(f"Cannot resume with changed {field}")
    if previous and previous.get("seed", 42) != cfg.get("seed", 42):
        raise ValueError("Cannot resume with changed seed")

    step = checkpoint.get("global_step")
    if step is None:
        step = (checkpoint["epoch"] + 1) * steps_per_epoch
    if not 0 <= step <= cfg["train"]["epochs"] * steps_per_epoch:
        raise ValueError(f"Checkpoint step {step} is outside this training schedule")
    return step


def capture_rng(ctx):
    """Collect each rank's torch generators in the single rank-zero checkpoint."""
    states = {"cpu": torch.get_rng_state()}
    backend = ctx.device.type
    module = getattr(torch, backend, None)
    if backend != "cpu" and hasattr(module, "set_rng_state"):
        # TorchTPU restricts direct get_rng_state calls to the framework on
        # PyTorch >= 2.13. Older releases only have the device module getter.
        rng = getattr(torch.accelerator, "random", None)
        if hasattr(rng, "get_rng_state"):
            states[backend] = rng.get_rng_state().cpu()
        elif hasattr(module, "get_rng_state"):
            states[backend] = module.get_rng_state().cpu()
    if not ctx.enabled:
        return [states]

    # Use tensor collectives on the process group's own device. int32 also
    # works on TPU where byte collectives are not universally supported.
    packed = torch.cat(list(states.values())).to(device=ctx.device, dtype=torch.int32)
    gathered = [torch.empty_like(packed) for _ in range(ctx.world_size)]
    dist.all_gather(gathered, packed)
    sizes = [state.numel() for state in states.values()]
    return [dict(zip(states, row.cpu().byte().split(sizes))) for row in gathered]


def restore_rng(ctx, states):
    if not states:
        return
    state = states[ctx.rank]
    torch.set_rng_state(state["cpu"])
    backend = ctx.device.type
    if backend != "cpu" and backend in state:
        getattr(torch, backend).set_rng_state(state[backend])
