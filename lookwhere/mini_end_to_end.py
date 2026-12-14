"""SoftWhere experiment 3: mini end-to-end selector-signal training.

This is a small, local proxy for the proposal's full pretraining objective. It
keeps the selector backbone and extractor frozen, trains only the TokenLearner
selector head, and lets extractor-feature losses flow through a straight-through
gate on the selected patches.

The default teacher is the pretrained LookWhere MLP selector/extractor. That is
not the final paper teacher, but it is enough to test whether extractor-signal
gradients improve or destabilize the SoftWhere selector before spending full
ImageNet-scale compute.

Example:
  .venv/bin/python mini_end_to_end.py --tl-sr-mode conv --steps 1000
"""
import argparse
import hashlib
import math
import os
import random
import time
from collections import defaultdict
from itertools import islice, zip_longest
from pathlib import Path

import torch
import torch.nn.functional as F
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP

from device_utils import (
    all_reduce_sum,
    amp_autocast,
    cleanup_distributed,
    init_distributed,
    cpu_state_dict,
    load_state_dict_cpu,
    maybe_compile,
    save_checkpoint_cpu,
    seed_all,
    synchronize,
)
from modeling import LookWhereDownstream
from mini_recovery import load_recovery, recovery_config, save_update
from tokenlearner.checkpoint import restore_rng
from softwhere_experiment_utils import (
    DEFAULT_HIGH_RES,
    PATCH_SIZE,
    collect_image_paths,
    diversity_loss_from_head,
    foveal_maps_at_grid,
    image_transform,
    load_batch,
)
from wandb_xprof import (
    StepPerfTracker,
    XProfCapture,
    init_wandb_run,
    finish_distributed_run,
    is_wandb_active,
    log_checkpoint_artifact as _log_checkpoint_artifact,
)


WANDB_TAGS = [
    tag.strip()
    for tag in os.environ.get("WANDB_TAGS", "").split(",")
    if tag.strip()
]
WANDB_LOG_ARTIFACT = (
    os.environ.get("WANDB_LOG_ARTIFACT", "true").lower()
    not in {"0", "false", "no"}
)


COVERAGE_CELLS = (8, 9)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="lookwhere_dinov2.pt")
    parser.add_argument("--variant", choices=["v10", "v11"], default="v10")
    parser.add_argument("--num-tokens", type=int, default=4)
    parser.add_argument("--tl-agg", choices=["max", "mean", "logsumexp"], default="max")
    parser.add_argument("--tl-sr-mode", choices=["none", "conv"], default="conv")
    parser.add_argument("--steps", type=int, default=1000, help="total updates including resumed steps")
    parser.add_argument("--save-steps", type=int, nargs="+", default=[],
                        help="export raw heads after these completed updates")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="replace the local recovery checkpoint every N updates (0 disables)")
    parser.add_argument("--resume", help="continue from a local *-resume.pt checkpoint")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-images", type=int, default=512)
    parser.add_argument("--image-glob", default=None)
    parser.add_argument("--stratified", action="store_true",
                        help="shuffle within parent classes, then sample round robin using --seed")
    parser.add_argument("--sampling", choices=["replacement", "shuffle"], default="replacement",
                        help="draw with replacement or cycle shuffled rank-local permutations")
    parser.add_argument("--input-mode", choices=["auto", "stream", "device"], default="auto",
                        help="cache deterministic image transforms on device or stream each batch")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--k-ratio", type=float, default=0.10)
    size.add_argument("--budget", type=int, help="exact number of selected patches")
    parser.add_argument("--map-temp", type=float, default=1.0)
    parser.add_argument("--gate-temp", type=float, default=0.25)
    parser.add_argument("--lambda-cls", type=float, default=1.0)
    parser.add_argument("--lambda-pat", type=float, default=0.0)
    parser.add_argument("--lambda-map", type=float, default=1.0)
    parser.add_argument("--lambda-div", type=float, default=0.1)
    parser.add_argument("--lambda-coverage", type=float, default=0.0,
                        help="weight on uniform-to-cell KL for the 8x9 spatial grid")
    parser.add_argument("--init-head", default=None,
                        help="optional distilled TokenLearner head checkpoint")
    parser.add_argument("--out", default=None)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--verify-sync", action="store_true", help="check first gradients and final weights across ranks")
    parser.add_argument("--compile", action="store_true",
                        help="compile student selector with torch.compile (backend='tpu' on TPU)")
    parser.add_argument("--xprof", dest="xprof", action="store_true", default=None,
                        help="enable XProf / PyTorch profiling capture")
    parser.add_argument("--no-xprof", dest="xprof", action="store_false",
                        help="disable XProf profiling capture")
    parser.add_argument("--wandb-name", default=None)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.checkpoint_every < 0:
        parser.error("--steps must be positive and --checkpoint-every must be nonnegative")
    if len(set(args.save_steps)) != len(args.save_steps) or any(not 1 <= n <= args.steps for n in args.save_steps):
        parser.error("--save-steps must be distinct updates between 1 and --steps")
    if args.sampling == "shuffle" and args.seed is None:
        parser.error("--sampling shuffle requires --seed")
    if args.stratified and (not args.image_glob or args.seed is None):
        parser.error("--stratified requires --image-glob and --seed")
    if args.stratified and args.n_images < 1:
        parser.error("--stratified requires a positive --n-images")
    if not math.isfinite(args.lambda_coverage) or args.lambda_coverage < 0:
        parser.error("--lambda-coverage must be finite and nonnegative")
    if args.budget is not None:
        patches = (DEFAULT_HIGH_RES // PATCH_SIZE) ** 2
        if not 1 <= args.budget <= patches:
            parser.error(f"--budget must be between 1 and {patches}")
        args.k_ratio = None
    return args


def default_output_path(args):
    if args.out is not None:
        return args.out
    sr = "sr" if args.tl_sr_mode == "conv" else "lowres"
    return f"softwhere_head_{args.variant}_{sr}_mini_e2e.pt"


def wandb_config(args, device, grid, k, image_count, out):
    config = {
        key: value
        for key, value in vars(args).items()
        if key not in {"image_glob", "out", "resume"}
    }
    config.update({
        "checkpoint": Path(args.checkpoint).name if args.checkpoint else None,
        "init_head": Path(args.init_head).name if args.init_head else None,
        "output_checkpoint": Path(out).name,
        "image_glob_provided": args.image_glob is not None,
        "image_count": image_count,
        "device": str(device),
        "high_res": DEFAULT_HIGH_RES,
        "grid": grid,
        "coverage_cells": list(COVERAGE_CELLS),
        "k": k,
    })
    return config


def init_wandb(args, ctx, grid, k, image_count, out):
    """Initialize wandb with unified TPU hardware monitoring and offline fallback."""
    run_name = args.wandb_name or os.environ.get("WANDB_NAME") or Path(out).stem
    return init_wandb_run(
        name=run_name,
        job_type="mini-end-to-end-train",
        device=ctx.device,
        enabled=ctx.is_main,
        config=wandb_config(args, ctx.device, grid, k, image_count, out),
        tags=[*WANDB_TAGS, f"variant:{args.variant}", f"sr:{args.tl_sr_mode}", f"S:{args.num_tokens}"],
    )


def log_training_metrics(run, step, loss, parts, grad_norm, opt, step_perf=None):
    if not is_wandb_active(run):
        return
    metrics = {
        "train/step": step,
        "train/total_loss": loss.detach().float().item(),
        "train/grad_norm": float(grad_norm.detach().float().item()),
        "train/lr": opt.param_groups[0]["lr"],
    }
    metrics.update({
        f"train/{name}_loss": value.detach().float().item()
        for name, value in parts.items()
    })
    if step_perf:
        metrics.update(step_perf)
    wandb.log(metrics)
    run.summary.update({
        key.replace("train/", "final/"): value
        for key, value in metrics.items()
        if key.startswith("train/") and key != "train/step"
    })


def log_checkpoint_artifact(run, out, args, k, final_metrics, *, step=None):
    if not WANDB_LOG_ARTIFACT or not is_wandb_active(run):
        return
    metadata = {key.replace("final/", ""): value for key, value in final_metrics.items()}
    _log_checkpoint_artifact(
        run,
        out,
        artifact_prefix="softwhere-mini-e2e" if step is None else f"softwhere-mini-e2e-step-{step}",
        metadata={
            "variant": args.variant,
            "num_tokens": args.num_tokens,
            "tl_sr_mode": args.tl_sr_mode,
            "k": k,
            **metadata,
        },
    )


def make_softwhere(args, device, k, is_cls=True):
    return LookWhereDownstream(
        pretrained_params_path=args.checkpoint,
        high_res_size=DEFAULT_HIGH_RES,
        num_classes=0,
        k=k,
        is_cls=is_cls,
        device=device,
        head_type="tokenlearner",
        num_tokens=args.num_tokens,
        tl_variant=args.variant,
        tl_agg=args.tl_agg,
        tl_sr_mode=args.tl_sr_mode,
    )


def freeze_for_head_training(model):
    head_params = set(model.selector.head.parameters())
    for p in model.parameters():
        p.requires_grad_(p in head_params)
    return model.selector.head


def extractor_features(model, images, selector_dict, keep_indices, keep_gate=None,
                       return_only_cls=True):
    return model.extractor(
        x=images,
        selector_prefix_tokens=selector_dict["prefix_tokens"],
        keep_patch_indices=keep_indices,
        return_only_cls=return_only_cls,
        keep_gate=keep_gate,
    )


def st_keep_gate(selector_map, keep_indices, gate_temp):
    kth = torch.gather(selector_map.detach(), 1, keep_indices[:, -1:])
    gate_soft = torch.sigmoid((selector_map - kth) / gate_temp)
    gate_hard = torch.zeros_like(selector_map).scatter_(1, keep_indices, 1.0)
    gate_st = gate_hard + (gate_soft - gate_soft.detach())
    return torch.gather(gate_st, 1, keep_indices).unsqueeze(-1)


def cosine_loss(student, teacher):
    student = F.normalize(student.float(), dim=-1)
    teacher = F.normalize(teacher.float(), dim=-1)
    return 1.0 - (student * teacher).sum(dim=-1).mean()


def _cell_weights(size, cells, device):
    """Fraction of each cell covered by each patch along one axis."""
    # Use a common integer scale: one cell spans size units and one patch
    # spans cells units. This splits boundary patches fairly on a 37x37 grid.
    edges = torch.arange(cells + 1, device=device, dtype=torch.float32)[:, None] * size
    left = torch.arange(size, device=device, dtype=torch.float32) * cells
    overlap = torch.minimum(edges[1:], left + cells) - torch.maximum(edges[:-1], left)
    return overlap.clamp_min(0) / size


def coverage_loss(maps):
    """Mean KL(uniform || cell mass) on positive [B,S,H,W] foveal scores.

    Normalize each map separately before mixing to match equal pick quotas.
    Balance the mixture per image, allowing individual maps to specialize.
    """
    with torch.autocast(maps.device.type, enabled=False):
        rows = _cell_weights(maps.size(-2), COVERAGE_CELLS[0], maps.device)
        cols = _cell_weights(maps.size(-1), COVERAGE_CELLS[1], maps.device)
        cells = rows @ maps.float() @ cols.T
        cells = cells + 1e-6  # keep empty cells differentiable
        # Express mass relative to uniform, so the target is one in every cell.
        relative = cells / cells.mean(dim=(-2, -1), keepdim=True)
        return -relative.mean(dim=1).log().mean()


def train_step(args, teacher, student, images, k, head):
    with torch.no_grad():
        t_sel = teacher.selector(images)
        t_idx = torch.topk(t_sel["selector_map"], k=k, sorted=True).indices
        t_cls = extractor_features(teacher, images, t_sel, t_idx, return_only_cls=True)
        t_patch = None
        if args.lambda_pat > 0:
            t_patch = extractor_features(teacher, images, t_sel, t_idx, return_only_cls=False)
        t_map_dist = F.softmax(t_sel["selector_map"] / args.map_temp, dim=-1)

    s_sel = student.selector(images)
    s_idx = torch.topk(s_sel["selector_map"], k=k, sorted=True).indices
    keep_gate = st_keep_gate(s_sel["selector_map"], s_idx, args.gate_temp)

    s_cls = extractor_features(student, images, s_sel, s_idx, keep_gate, return_only_cls=True)
    losses = {}
    losses["cls"] = cosine_loss(s_cls, t_cls)
    losses["map"] = F.kl_div(
        F.log_softmax(s_sel["selector_map"] / args.map_temp, dim=-1),
        t_map_dist,
        reduction="batchmean",
    )
    if args.lambda_pat > 0:
        s_patch = extractor_features(student, images, s_sel, s_idx, keep_gate, return_only_cls=False)
        losses["pat"] = F.mse_loss(s_patch.float(), t_patch.float())
    else:
        losses["pat"] = s_cls.new_tensor(0.0)
    losses["div"] = diversity_loss_from_head(head)

    total = (
        args.lambda_cls * losses["cls"]
        + args.lambda_pat * losses["pat"]
        + args.lambda_map * losses["map"]
        + args.lambda_div * losses["div"]
    )
    if args.lambda_coverage > 0:
        grid = DEFAULT_HIGH_RES // PATCH_SIZE
        maps = foveal_maps_at_grid(head, grid).unflatten(-1, (grid, grid))
        losses["coverage"] = coverage_loss(maps)
        total = total + args.lambda_coverage * losses["coverage"]
    return total, losses


# Bound automatic HBM use to the small, repeatedly sampled diagnostic dataset.
AUTO_CACHE_BYTES = 2 * 1024**3


def input_mode(requested, device, count, draws):
    if requested != "auto":
        return requested
    size = count * 3 * DEFAULT_HIGH_RES**2 * 4
    if device.type == "tpu" and size <= AUTO_CACHE_BYTES and draws >= 2 * count:
        return "device"
    return "stream"


class MiniInputs:
    """Cache only deterministic input pixels. Sampling stays on CPU."""

    def __init__(self, paths, transform, device, mode):
        self.paths = paths
        self.transform = transform
        self.device = device
        self.cache = None
        if mode == "device":
            # Stage small chunks in one host allocation to avoid stacking two full copies.
            host = torch.empty((len(paths), 3, DEFAULT_HIGH_RES, DEFAULT_HIGH_RES),
                               dtype=torch.float32, device="cpu")
            for start in range(0, len(paths), 16):
                host[start:start + 16].copy_(load_batch(paths[start:start + 16], transform, "cpu"))
            self.cache = host.to(device)
            synchronize(device)

    def batch(self, idx):
        if self.cache is None:
            return load_batch([self.paths[i] for i in idx.tolist()], self.transform, self.device)
        return self.cache.index_select(0, idx.to(self.device))


def training_image_paths(args):
    """Build one ordered sample on every rank before taking rank-local shards."""
    if not args.stratified:
        return collect_image_paths(args.image_glob, args.n_images, include_ice_cream=args.image_glob is None)

    # None disables the usual prefix limit on the sorted glob. An independent
    # RNG keeps sampling identical across ranks despite rank-specific seeds.
    pool = collect_image_paths(args.image_glob, n_images=None)
    if len(pool) < args.n_images:
        raise ValueError(f"Requested {args.n_images} training images but found {len(pool)}")
    classes = defaultdict(list)
    for path in pool:
        classes[Path(path).parent.name].append(path)
    rng = random.Random(args.seed)
    groups = [classes[name] for name in sorted(classes)]
    for group in groups:
        rng.shuffle(group)
    rounds = (path for row in zip_longest(*groups) for path in row if path is not None)
    paths = list(islice(rounds, args.n_images))
    rows = "\n".join("/".join(Path(path).parts[-2:]) for path in paths)
    args.image_manifest_sha256 = hashlib.sha256(rows.encode("utf-8")).hexdigest()
    args.image_pool_count = len(pool)
    args.image_class_count = len(groups)
    return paths


def shard_paths(paths, ctx):
    """Disjoint, interleaved shards even when class folders are sorted."""
    if len(paths) < ctx.world_size:
        raise ValueError("need at least one input image per rank")
    return paths[ctx.rank::ctx.world_size]


def shuffled_batches(count, batch_size, *, seed):
    """Yield fixed-size CPU batches from consecutive permutations, carrying tails."""
    if count < 1 or batch_size < 1:
        raise ValueError("count and batch_size must be positive")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    pending = torch.empty(0, dtype=torch.long, device="cpu")
    while True:
        if len(pending) < batch_size:
            cycles = math.ceil((batch_size - len(pending)) / count)
            extra = [torch.randperm(count, generator=rng, device="cpu") for _ in range(cycles)]
            pending = torch.cat([pending, *extra])
        yield pending[:batch_size]
        pending = pending[batch_size:]


def distributed_losses(loss, parts, ctx):
    if not ctx.enabled:
        return loss, parts
    means = torch.stack([v.detach().float() for v in (loss, *parts.values())])
    all_reduce_sum(means)
    means = means / ctx.world_size
    return means[0], dict(zip(parts, means[1:].unbind()))


@torch.no_grad()
def check_replicas(tensors, label):
    flat = torch.cat([t.detach().float().reshape(-1) for t in tensors])
    reference = flat.clone()
    torch.distributed.broadcast(reference, src=0)
    mismatch = (flat - reference).abs().max().reshape(1)
    all_reduce_sum(mismatch)
    if mismatch.item() != 0:
        raise RuntimeError(f"replicas differ or are non-finite: {label}")


def main():
    args = parse_args()
    ctx = init_distributed()
    try:
        train(args, ctx)
        finish_distributed_run(ctx)
    except BaseException:
        cleanup_distributed()
        raise
    # TorchTPU needs the group for its final exit barrier after a clean run.
    if ctx.backend != "tpu_dist":
        cleanup_distributed()


def train(args, ctx):
    device = ctx.device
    args.world_size = ctx.world_size
    args.distributed_backend = ctx.backend
    args.global_batch_size = args.batch_size * ctx.world_size
    if args.verify_sync and not ctx.enabled:
        raise ValueError("--verify-sync requires a distributed launch")
    if ctx.enabled and args.seed is None:
        args.seed = 0
    if args.seed is not None:
        seed_all(args.seed + ctx.rank, device)
    grid = DEFAULT_HIGH_RES // PATCH_SIZE
    k = args.budget if args.budget is not None else int(args.k_ratio * grid * grid)
    out = default_output_path(args)

    paths = training_image_paths(args)
    if not paths:
        raise SystemExit("no training images found")
    cfg = state = None
    if args.checkpoint_every or args.resume:
        cfg = recovery_config(args, paths, device, grid, k)
    if args.resume:
        state = load_recovery(args.resume, cfg, args.steps)
    first_step = state["global_step"] if state else 0
    remaining = args.steps - first_step
    if cfg:
        # Identify the exact inputs and the segment in W&B without logging paths.
        args.first_step = first_step
        args.images_sha256 = cfg["images_sha256"]
        args.checkpoint_sha256 = cfg["checkpoint_sha256"]
        args.init_head_sha256 = cfg["init_head_sha256"]
    image_count = len(paths)
    paths = shard_paths(paths, ctx)
    args.local_image_count = len(paths)
    transform = image_transform(DEFAULT_HIGH_RES)
    max_shard = (image_count + ctx.world_size - 1) // ctx.world_size
    args.resolved_input_mode = input_mode(args.input_mode, device, max_shard, args.steps * args.batch_size)

    with init_wandb(args, ctx, grid, k, image_count, out) as run:
        teacher = LookWhereDownstream(args.checkpoint, DEFAULT_HIGH_RES, 0, k, True, device, head_type="mlp")
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        student = make_softwhere(args, device, k, is_cls=True)
        if state:
            student.selector.head.load_state_dict(state["head"])
        elif args.init_head:
            student.selector.head.load_state_dict(load_state_dict_cpu(args.init_head))
            print(f"initialized head from {args.init_head}")
        head = freeze_for_head_training(student)
        student.eval()
        student.selector.train()
        if args.compile:
            student.selector = maybe_compile(student.selector, device, enable=True)

        if ctx.enabled:
            ids = [ctx.local_rank] if device.type == "cuda" else None
            student.selector = DDP(student.selector, device_ids=ids)

        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        if state:
            opt.load_state_dict(state["optim"])
            print(f"resumed after {first_step} updates")
        print(f"rank={ctx.rank}/{ctx.world_size} local_images={len(paths)} global_batch={args.global_batch_size} steps={args.steps} k={k}")

        synchronize(device)
        started = time.perf_counter()
        inputs = MiniInputs(paths, transform, device, args.resolved_input_mode)
        batches = seen = None
        if args.sampling == "shuffle":
            batches = shuffled_batches(len(paths), args.batch_size, seed=args.seed + ctx.rank)
            seen = torch.zeros(len(paths), dtype=torch.bool, device="cpu")
            # Replay only CPU indices to reconstruct both the permutation tail
            # and the distinct-image counter without decoding or training.
            for _ in range(first_step):
                seen[next(batches)] = True
        setup_seconds = time.perf_counter() - started
        cache_bytes = inputs.cache.nbytes if inputs.cache is not None else 0
        print(f"input mode={args.resolved_input_mode} setup={setup_seconds:.3f}s cache={cache_bytes / 2**30:.3f} GiB")
        tracker = StepPerfTracker(device=device, warmup_steps=3, sync_every=max(1, args.log_every))
        run_label = args.wandb_name or Path(out).stem
        final_metrics = {
            "final/steps": args.steps,
            "final/image_count": image_count,
            "final/k": k,
        }
        with XProfCapture(device=device, run_name=run_label, total_steps=remaining, enabled=args.xprof if ctx.is_main else False) as xprof:
            if state:
                restore_rng(ctx, state["rng"])
            for local_step, step in enumerate(range(first_step, args.steps)):
                if ctx.enabled and local_step == xprof.end_step_exclusive:
                    # Let rank zero finish the trace before starting the timed window.
                    torch.distributed.barrier()
                tracker.start_step(measure_from=xprof.end_step_exclusive)
                with xprof.step_context(local_step, label="mini_e2e_step"):
                    if batches is None:
                        idx = torch.randint(0, len(paths), (args.batch_size,))
                    else:
                        idx = next(batches)
                        seen[idx] = True
                    with xprof.record_scope("mini_input"):
                        images = inputs.batch(idx)
                    with amp_autocast(device, dtype=torch.bfloat16):
                        loss, parts = train_step(args, teacher, student, images, k, head)
                    loss.backward()
                    if args.verify_sync and ctx.enabled and local_step == 0:
                        check_replicas((p.grad for p in head.parameters()), "gradients")
                    grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)

                completed = step + 1
                export = completed in args.save_steps
                recover = args.checkpoint_every > 0 and completed % args.checkpoint_every == 0
                is_log_step = export or (args.log_every > 0 and step % args.log_every == 0) or completed == args.steps
                step_perf = tracker.end_step(step, args.global_batch_size, force_sync=is_log_step)

                if is_log_step:
                    loss, parts = distributed_losses(loss, parts, ctx)
                if is_log_step and ctx.is_main:
                    final_metrics = {
                        "final/total_loss": loss.detach().float().item(),
                        "final/grad_norm": float(grad_norm.detach().float().item()),
                        "final/lr": opt.param_groups[0]["lr"],
                        "final/steps": completed,
                        "final/image_count": image_count,
                        "final/k": k,
                    }
                    final_metrics.update({
                        f"final/{name}_loss": value.detach().float().item()
                        for name, value in parts.items()
                    })
                    msg = " ".join(f"{name}={value.detach().float().item():.4f}" for name, value in parts.items())
                    print(
                        f"step={step:05d} total={loss.detach().float().item():.4f} {msg} "
                        f"({step_perf['perf/step_ms']:.1f} ms)"
                    )
                    log_training_metrics(run, step, loss, parts, grad_norm, opt, step_perf=step_perf)

                if export or recover:
                    raw = save_update(ctx, out, completed, head, opt, cfg, export=export, recover=recover)
                    if raw is not None:
                        log_checkpoint_artifact(run, raw, args, k, final_metrics, step=completed)

            # Include one-time decoding and transfer, exclude chart rendering and uploads.
            elapsed = time.perf_counter() - started
            if args.verify_sync and ctx.enabled:
                check_replicas(head.parameters(), "weights")
                if ctx.is_main:
                    print("PASS: first gradients and final head weights match on all ranks")
            if seen is not None:
                local = seen.sum(dtype=torch.int32).reshape(1).to(device)
                unique = int(all_reduce_sum(local).item())
                draws = args.steps * args.global_batch_size
                # Disjoint strided shards differ by at most one image, and
                # every rank draws the same number of complete batches.
                if unique != min(image_count, draws):
                    raise RuntimeError(f"Shuffle saw {unique} unique images, expected {min(image_count, draws)}")
                if ctx.is_main:
                    print(f"sampling=shuffle unique_images={unique} image_draws={draws}")
                    final_metrics.update({"final/unique_images": unique, "final/image_draws": draws})
            if not ctx.is_main:
                return
            input_metrics = {
                "input/setup_s": setup_seconds,
                "input/cache_gib": cache_bytes / 2**30,
                "input/setup_and_loop_s": elapsed,
                "input/setup_and_loop_imgs_per_sec": args.global_batch_size * remaining / elapsed,
            }
            print(f"input setup + loop: {elapsed:.3f}s")
            xprof.log_to_wandb(run, perf_tracker=tracker, title=run_label, extra_metrics=input_metrics)

        if is_wandb_active(run):
            wandb.log(final_metrics)
            run.summary.update(final_metrics)

        save_checkpoint_cpu(cpu_state_dict(head), out)
        print(f"saved {out}")
        log_checkpoint_artifact(run, out, args, k, final_metrics)


if __name__ == "__main__":
    main()
