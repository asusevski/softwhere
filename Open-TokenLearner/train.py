"""Minimal training entry point (TorchTPU, CUDA, and CPU).

Loads a YAML config, builds a :class:`TokenLearnerViT`, and trains on an
``ImageFolder``-style dataset with AdamW + linear/cosine schedule and optional
``torchrun`` DDP (``tpu_dist`` on TPU, ``nccl`` on CUDA, ``gloo`` on CPU).

Usage:
    python train.py --config configs/vit_b16_imagenet.yaml --output runs/b16
    # Multi-chip TPU via TorchTPU:
    ../tpu/run_tpu_dist.sh train.py --config configs/vit_b16_imagenet.yaml --output runs/b16
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from tokenlearner import TokenLearnerViT
from tokenlearner.inputs import NormalizeBatch
from tokenlearner.checkpoint import (
    TrainingImages,
    TrainingSampler,
    capture_rng,
    restore_rng,
    resume_step,
)
from tokenlearner.device import (
    all_reduce_sum,
    amp_autocast,
    cleanup_distributed,
    init_distributed,
    make_grad_scaler,
    maybe_compile,
    save_checkpoint_cpu,
    seed_all,
)
from tokenlearner.xprof_wandb import (
    finish_distributed_run,
    is_wandb_active,
    make_step_tracker,
    make_wandb_settings,
    make_xprof_capture,
    resolve_wandb_mode,
)


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int, device: torch.device | str | None = None) -> None:
    """Seed Python, NumPy, PyTorch, and active accelerator RNGs."""
    seed_all(seed, device=device)


def _seed_worker(worker_id: int) -> None:
    """Per-worker RNG seeding so DataLoader augmentation is reproducible."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_model(cfg: dict[str, Any]) -> TokenLearnerViT:
    m = dict(cfg["model"])
    m.pop("name", None)
    return TokenLearnerViT(**m)


def build_loaders(
    cfg: dict[str, Any],
    seed: int = 42,
    device: torch.device | str | None = None,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[DataLoader, DataLoader]:
    """ImageNet-style ImageFolder loaders. Override for other datasets."""
    from torchvision import datasets, transforms

    img_size = cfg["model"]["img_size"]
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    eval_cfg = cfg["eval"]

    dev_type = torch.device(device).type if device is not None else "cpu"
    pin_memory = bool(data_cfg.get("pin_memory", False)) and dev_type == "cuda"

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            *([transforms.PILToTensor()] if data_cfg.get("device_normalize")
              else [transforms.ToTensor(), normalize]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 256 / 224)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            normalize,
        ]
    )

    root = data_cfg["root"]
    train_ds = TrainingImages(os.path.join(root, data_cfg["train_split"]), train_tf)
    val_ds = datasets.ImageFolder(os.path.join(root, data_cfg["val_split"]), val_tf)

    train_sampler = TrainingSampler(train_ds, num_replicas=world_size, rank=rank, seed=seed)
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        if distributed
        else None
    )

    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed + rank)
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        sampler=train_sampler,
        num_workers=data_cfg["num_workers"],
        pin_memory=pin_memory,
        drop_last=True,
        worker_init_fn=_seed_worker,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_cfg["batch_size"],
        shuffle=False,
        sampler=val_sampler,
        num_workers=data_cfg["num_workers"],
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def lr_at_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    end_lr: float,
    schedule: str,
) -> float:
    """Learning rate with linear warmup then linear (default) or cosine decay."""
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    if schedule == "linear":
        return (base_lr - end_lr) * (1.0 - progress) + end_lr
    if schedule == "cosine":
        return end_lr + 0.5 * (base_lr - end_lr) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown lr_schedule {schedule!r}; expected 'linear' or 'cosine'.")


def compute_loss(
    loss_type: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    label_smoothing: float,
) -> torch.Tensor:
    """Training loss (Scenic ``sigmoid`` or standard ``softmax``)."""
    if loss_type == "sigmoid":
        onehot = F.one_hot(targets, num_classes).to(logits.dtype)
        per_class = F.binary_cross_entropy_with_logits(logits, onehot, reduction="none")
        return per_class.sum(dim=-1).mean()
    if loss_type == "softmax":
        return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss {loss_type!r}; expected 'sigmoid' or 'softmax'.")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mixed_precision: bool = False,
) -> float:
    model.eval()
    non_blocking = device.type == "cuda"
    # Keep equal forward counts on all ranks but exclude sampler padding.
    sampler = loader.sampler
    valid_count = len(loader.dataset)
    if isinstance(sampler, DistributedSampler):
        valid_count = len(range(sampler.rank, valid_count, sampler.num_replicas))
    correct = torch.zeros((), dtype=torch.int32, device=device)
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)
        with amp_autocast(device, enabled=mixed_precision):
            logits = model(images)
        n = min(targets.size(0), valid_count - total)
        correct += (logits[:n].argmax(dim=-1) == targets[:n]).sum(dtype=torch.int32)
        total += n

    # SPMD-safe reduction across distributed ranks (no-op for single process).
    stats = torch.stack([correct, correct.new_tensor(total)])
    hits, seen = all_reduce_sum(stats).cpu().tolist()
    return hits / max(1, seen)


def init_wandb(cfg: dict[str, Any], run_name: str, resume_run_id: str | None) -> wandb.sdk.wandb_run.Run:
    """Initialize a wandb run from the ``wandb:`` config section."""
    w = cfg.get("wandb", {}) or {}
    mode = resolve_wandb_mode(os.environ.get("WANDB_MODE") or w.get("mode"))
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT") or w.get("project", "opentokenlearner"),
        entity=os.environ.get("WANDB_ENTITY") or w.get("entity"),
        group=os.environ.get("WANDB_GROUP") or w.get("group"),
        name=run_name,
        tags=w.get("tags"),
        mode=mode,
        config=cfg,
        job_type="train",
        id=resume_run_id,
        resume="allow" if resume_run_id else None,
        settings=make_wandb_settings() if mode != "disabled" else None,
    )


def main(*, exit_after_training: bool = False) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="runs/exp")
    parser.add_argument("--resume", help="continue from an optimizer-step checkpoint (last.pt)")
    parser.add_argument("--run-name", default=None, help="wandb run name (defaults to output dir basename)")
    parser.add_argument("--device", default=None, help="optional backend/device override (default: softwhere_config.py)")
    parser.add_argument("--compile", action="store_true", help="compile model with torch.compile (backend='tpu' on TPU)")
    parser.add_argument("--xprof", dest="xprof", action="store_true", default=None, help="enable XProf / PyTorch profiling capture")
    parser.add_argument("--no-xprof", dest="xprof", action="store_false", help="disable XProf profiling capture")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dist_ctx = init_distributed(args.device)
    device = dist_ctx.device
    defer_cleanup = False

    try:
        out_dir = Path(args.output)
        if dist_ctx.is_main:
            out_dir.mkdir(parents=True, exist_ok=True)

        seed = int(cfg.get("seed", 42))
        set_seed(seed + dist_ctx.rank, device=device)

        raw_model = build_model(cfg).to(device)
        train_loader, val_loader = build_loaders(
            cfg,
            seed=seed,
            device=device,
            distributed=dist_ctx.enabled,
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
        )

        train_cfg = cfg["train"]
        normalize = NormalizeBatch(device) if cfg["data"].get("device_normalize") else None
        wandb_cfg = cfg.get("wandb", {}) or {}
        mixed_precision = bool(train_cfg.get("mixed_precision", True))
        loss_type = train_cfg.get("loss", "sigmoid")
        label_smoothing = train_cfg.get("label_smoothing") or 0.0
        lr_schedule = train_cfg.get("lr_schedule", "linear")
        num_classes = cfg["model"]["num_classes"]

        checkpoint = {}
        if args.resume:
            checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
            raw_model.load_state_dict(checkpoint.pop("model"))

        model: nn.Module = raw_model
        if dist_ctx.enabled:
            if device.type == "cuda":
                model = DDP(raw_model, device_ids=[dist_ctx.local_rank])
            else:
                model = DDP(raw_model)

        model = maybe_compile(model, device, enable=args.compile)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg["base_lr"],
            betas=tuple(train_cfg["betas"]),
            weight_decay=train_cfg["weight_decay"],
        )
        if "optim" in checkpoint:
            optimizer.load_state_dict(checkpoint.pop("optim"))

        scaler = make_grad_scaler(device, enabled=mixed_precision)
        if checkpoint.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])

        accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 1)))
        eval_steps = int(train_cfg.get("eval_steps") or 0)
        checkpoint_steps = int(train_cfg.get("checkpoint_steps") or 0)

        epochs = train_cfg["epochs"]
        steps_per_epoch = len(train_loader) // accum_steps
        if steps_per_epoch == 0:
            raise ValueError("training set is too small for one global optimizer step")
        if "steps_per_epoch" in train_cfg:
            limit = int(train_cfg["steps_per_epoch"])
            if not 1 <= limit <= steps_per_epoch:
                raise ValueError(f"train.steps_per_epoch must be between 1 and {steps_per_epoch}")
            steps_per_epoch = limit
        total_steps = epochs * steps_per_epoch
        cfg.update(world_size=dist_ctx.world_size, distributed_backend=dist_ctx.backend,
                   global_batch_size=train_cfg["batch_size"] * accum_steps * dist_ctx.world_size,
                   train_images=len(train_loader.dataset), val_images=len(val_loader.dataset),
                   steps_per_epoch=steps_per_epoch)
        first_step = resume_step(checkpoint, cfg, steps_per_epoch) if args.resume else 0
        start_epoch, completed_in_epoch = divmod(first_step, steps_per_epoch)
        if first_step == total_steps:
            if dist_ctx.is_main:
                print(f"Training already complete at step {first_step}")
            return
        if args.resume and dist_ctx.is_main:
            print(f"Resuming at epoch {start_epoch}, step {first_step}, "
                  f"skipping {completed_in_epoch * accum_steps} completed batches per rank")
        if train_cfg.get("warmup_steps") is not None:
            warmup_steps = int(train_cfg["warmup_steps"])
        elif train_cfg.get("warmup_fraction") is not None:
            warmup_steps = int(train_cfg["warmup_fraction"] * total_steps)
        else:
            warmup_steps = int(train_cfg.get("warmup_epochs", 0)) * steps_per_epoch

        run_name = args.run_name or out_dir.name
        log_freq = int(wandb_cfg.get("log_freq", 50))
        log_model = bool(wandb_cfg.get("log_model", False))
        non_blocking = device.type == "cuda"

        wandb_ctx = (
            init_wandb(cfg, run_name, checkpoint.get("wandb_run_id"))
            if dist_ctx.is_main
            else contextlib.nullcontext(None)
        )

        with wandb_ctx as run:
            if dist_ctx.is_main and run is not None and wandb_cfg.get("watch_model"):
                wandb.watch(raw_model, log="all", log_freq=max(log_freq, 100))

            best_acc = checkpoint.get("best_acc", 0.0)
            last_acc = checkpoint.get("last_acc", 0.0)
            lr = optimizer.param_groups[0]["lr"]
            global_step = first_step

            def evaluate_and_log(step: int, epoch: int) -> float:
                nonlocal best_acc, last_acc
                last_acc = evaluate(model, val_loader, device, mixed_precision=mixed_precision)
                model.train()
                improved = last_acc > best_acc
                best_acc = max(best_acc, last_acc)
                if dist_ctx.is_main and is_wandb_active(run):
                    wandb.log({"val/top1": last_acc, "epoch": epoch, "train/step": step})
                    if improved:
                        run.summary["val/best_top1"] = best_acc
                        run.summary["val/best_epoch"] = epoch
                return last_acc

            def save_checkpoint(epoch: int, step: int) -> None:
                rng = capture_rng(dist_ctx)
                if not dist_ctx.is_main:
                    return
                save_checkpoint_cpu(
                    {
                        "model": raw_model.state_dict(),
                        "optim": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "rng": rng,
                        "best_acc": best_acc,
                        "last_acc": last_acc,
                        "epoch": epoch,
                        "global_step": step,
                        "cfg": cfg,
                        "wandb_run_id": run.id if is_wandb_active(run) else checkpoint.get("wandb_run_id"),
                    },
                    out_dir / "last.pt",
                )

            tracker = make_step_tracker(device=device, warmup_steps=3, sync_every=0)
            xprof_enabled = False if not dist_ctx.is_main else args.xprof
            xprof_logged = False
            with make_xprof_capture(
                device=device,
                run_name=run_name,
                total_steps=steps_per_epoch - completed_in_epoch,
                enabled=xprof_enabled,
                profile_dir=out_dir / "xprof",
            ) as xprof:
                restore_rng(dist_ctx, checkpoint.get("rng"))
                for epoch in range(start_epoch, epochs):
                    skipped = completed_in_epoch if epoch == start_epoch else 0
                    skipped_images = skipped * accum_steps * train_cfg["batch_size"]
                    train_loader.sampler.set_position(epoch, skipped_images)
                    model.train()
                    t0 = time.time()
                    optimizer.zero_grad(set_to_none=True)
                    # Only full accumulation groups can produce an optimizer update.
                    batches = iter(train_loader)
                    for step in range(skipped, steps_per_epoch):
                        trace_step = global_step - first_step if epoch == start_epoch else -1
                        if dist_ctx.enabled and trace_step == xprof.end_step_exclusive:
                            torch.distributed.barrier()
                        tracker.start_step(measure_from=xprof.end_step_exclusive if epoch == start_epoch else None)
                        running_loss = 0.0
                        with xprof.step_context(trace_step, label="otl_train_step"):
                            for micro in range(accum_steps):
                                images, targets = next(batches)
                                images = images.to(device, non_blocking=non_blocking)
                                targets = targets.to(device, non_blocking=non_blocking)
                                if normalize is not None:
                                    images = normalize(images)

                                # DDP only needs to reduce the accumulated gradients once per update.
                                defer = dist_ctx.enabled and micro + 1 < accum_steps
                                with model.no_sync() if defer else contextlib.nullcontext():
                                    with amp_autocast(device, enabled=mixed_precision):
                                        logits = model(images)
                                        loss = compute_loss(
                                            loss_type, logits, targets, num_classes, label_smoothing
                                        ) / accum_steps
                                    scaler.scale(loss).backward()
                                running_loss = running_loss + loss.detach().float()

                            lr = lr_at_step(
                                global_step,
                                total_steps,
                                warmup_steps,
                                train_cfg["base_lr"],
                                train_cfg["min_lr"],
                                lr_schedule,
                            )
                            for g in optimizer.param_groups:
                                g["lr"] = lr

                            if train_cfg.get("grad_clip_norm"):
                                scaler.unscale_(optimizer)
                                nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip_norm"])
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad(set_to_none=True)

                        is_log = log_freq > 0 and global_step % log_freq == 0
                        step_perf = tracker.end_step(
                            global_step,
                            train_cfg["batch_size"] * accum_steps * dist_ctx.world_size,
                            force_sync=is_log or step + 1 == steps_per_epoch,
                        )
                        if is_log:
                            mean_loss = all_reduce_sum(running_loss) / dist_ctx.world_size
                            if dist_ctx.is_main and is_wandb_active(run):
                                # XProf logs additional rows. Use a separate optimizer step axis.
                                wandb.log({"train/loss": mean_loss.item(), "train/lr": lr,
                                           "epoch": epoch, "train/step": global_step, **step_perf})
                        global_step += 1

                        if eval_steps and global_step % eval_steps == 0:
                            acc = evaluate_and_log(global_step, epoch)
                            if dist_ctx.is_main:
                                print(f"step {global_step:7d}  lr {lr:.2e}  val_top1 {acc:.4f}")
                        if checkpoint_steps and global_step % checkpoint_steps == 0 and step + 1 < steps_per_epoch:
                            save_checkpoint(epoch, global_step)

                    del batches
                    if epoch == start_epoch and dist_ctx.is_main and not xprof_logged:
                        xprof.log_to_wandb(run, perf_tracker=tracker, title=f"{run_name} (epoch {epoch})")
                        xprof_logged = True

                    epoch_time = time.time() - t0
                    # Include final validation in a checkpoint taken at the epoch boundary.
                    if not eval_steps or (global_step == total_steps and global_step % eval_steps):
                        evaluate_and_log(global_step, epoch)
                    acc = last_acc
                    if dist_ctx.is_main:
                        print(
                            f"epoch {epoch:3d}  lr {lr:.2e}  val_top1 {acc:.4f}  time {epoch_time:.1f}s"
                        )
                        if is_wandb_active(run):
                            wandb.log({"epoch": epoch, "epoch_time_s": epoch_time, "train/step": global_step})
                    if (not checkpoint_steps or global_step % checkpoint_steps == 0
                            or global_step == total_steps):
                        save_checkpoint(epoch, global_step)

            if dist_ctx.is_main and run is not None and log_model:
                art = wandb.Artifact(
                    f"{run_name}-checkpoint",
                    type="model",
                    metadata={"epoch": epochs - 1, "val_top1": acc, "val_best_top1": best_acc},
                )
                art.add_file(str(out_dir / "last.pt"))
                run.log_artifact(art, aliases=["latest"])
        finish_distributed_run(dist_ctx)
        # TorchTPU 0.3 synchronizes workers during runtime shutdown only if
        # the group is still initialized. Rank zero can otherwise lose peers
        # while it releases W&B and profiler resources at interpreter exit.
        defer_cleanup = exit_after_training and dist_ctx.backend == "tpu_dist"
    finally:
        if not defer_cleanup:
            cleanup_distributed()


if __name__ == "__main__":
    main(exit_after_training=True)
