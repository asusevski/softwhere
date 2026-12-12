"""Paired frozen-feature probes on ImageNet-HR and ADE20K, one shared host."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from device_utils import amp_autocast, cleanup_distributed, init_distributed, seed_all
from softwhere_experiment_utils import default_ade_root
from transfer_data import IMAGENET_REVISION, TransferDataset
from transfer_features import TransferFeatures
from transfer_scores import score_transfer
from transfer_stats import BOOTSTRAP_DRAWS, paired_gain
from wandb_xprof import (
    StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run, is_wandb_active,
    log_bar_comparison,
)

HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("hr", "ade"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory shared by all ranks")
    parser.add_argument("--checkpoint", type=Path, default=HERE / "lookwhere_dinov2.pt")
    parser.add_argument("--head", type=Path, default=HERE / "softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
    parser.add_argument("--ade-root", type=Path, default=default_ade_root())
    parser.add_argument("--budgets", nargs="+", type=int, default=[16, 72, 128])
    parser.add_argument("--spacing-control", action="store_true",
                        help="Also score LookWhere with the same distance-2 suppression as SoftWhere")
    parser.add_argument("--batch-size", type=int, default=16, help="Per chip")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Smoke test only, images per split")
    args = parser.parse_args()
    if args.workers < 0 or args.batch_size < 1 or (args.limit is not None and args.limit < 4):
        parser.error("Need nonnegative workers, positive batch size and limit >= 4")
    if len(set(args.budgets)) != len(args.budgets) or not all(5 <= k <= 37**2 for k in args.budgets):
        parser.error("Choose distinct budgets between 5 and 1369 patches")
    return args


def shard_indices(n, batch_size, rank, world_size):
    """Contiguous slices ensure rank-order concatenation restores the split boundary."""
    if n < 1:
        raise ValueError("Empty evaluation dataset")
    size = math.ceil(n / (batch_size * world_size)) * batch_size
    return [min(i, n - 1) for i in range(rank * size, (rank + 1) * size)]


def fingerprint(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


@torch.no_grad()
def extract(model, loader, budgets, device, tracker, profile):
    chunks = defaultdict(list)
    with profile:
        for step, (images, labels, positions) in enumerate(loader):
            tracker.start_step()
            with profile.step_context(step, label="paired_features"):
                with amp_autocast(device):
                    # Missing ADE positions have label -1 and are discarded during scoring.
                    outputs = model(images.to(device), positions.clamp_min(0), budgets)
                for name, features in outputs.items():
                    chunks[name].append(features)
                chunks["labels"].append(labels)
            tracker.end_step(step, len(images))
            if step % 25 == 0:
                print(f"Paired extraction {step+1}/{len(loader)}", flush=True)
    return {name: torch.cat(parts) for name, parts in chunks.items()}


def evaluate(shards, config):
    """Score a single global bank, dropping padded images before any neighbor search."""
    def combine(name):
        return torch.cat([part[name] for part in shards])[:config["images"]]

    labels = combine("labels")
    results = {}
    methods = ["lookwhere", "softwhere"]
    if config["spacing_control"]:
        methods.insert(1, "lookwhere_nms")
    for k in config["budgets"]:
        counts = {method: {} for method in methods}
        for method in methods:
            key = f"{method}_k{k}"
            features = combine(key)
            results[key] = score_transfer(config["task"], features, labels, config["train_count"],
                                          per_image=counts[method])
            del features
            if method != "lookwhere":
                results[key].update(paired_gain(counts["lookwhere"], counts[method], seed=config["seed"]))
            if method == "softwhere" and config["spacing_control"]:
                controlled = paired_gain(counts["lookwhere_nms"], counts[method], seed=config["seed"])
                results[key].update({f"vs_nms_{stat}": value for stat, value in controlled.items()})
            print(key, results[key], flush=True)
    return results


def run_eval(args, ctx):
    if ctx.is_main:
        args.output.mkdir(parents=True, exist_ok=False)
    if ctx.enabled:
        dist.barrier()
    seed_all(args.seed, ctx.device)
    data = TransferDataset(args.task, args.ade_root, seed=args.seed, limit=args.limit)
    sampler = shard_indices(len(data), args.batch_size, ctx.rank, ctx.world_size)
    loader = DataLoader(data, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=ctx.device.type == "cuda")
    name = f"vitb-{args.task}-{'smoke' if args.limit else 'transfer'}-{args.output.name}"
    config = {
        "task": args.task, "seed": args.seed, "limit": args.limit, "images": len(data),
        "train_count": data.train_count, "batch_per_chip": args.batch_size, "workers": args.workers,
        "budgets": args.budgets, "world_size": ctx.world_size, "architecture": "DINOv2 ViT-B/14",
        "head": args.head.name, "checkpoint": args.checkpoint.name, "resolution": 518,
        "nms_distance": 2, "spacing_control": args.spacing_control, "foveas": 4,
        "map_resize_dtype": "float32", "spatial_tie_break": "lowest flat patch ID",
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_unit": "image",
        "vote": "uniform cosine, lowest class on ties",
        "neighbors": 3 if args.task == "hr" else 20,
    }
    if args.task == "hr":
        config["dataset_revision"] = IMAGENET_REVISION
    if ctx.is_main:
        config.update(checkpoint_sha256=fingerprint(args.checkpoint), head_sha256=fingerprint(args.head))
    model = TransferFeatures(args.checkpoint, args.head, ctx.device,
                             spacing_control=args.spacing_control).eval()
    with init_wandb_run(name=name, job_type="frozen-transfer", config=config, device=ctx.device,
                        enabled=ctx.is_main, tags=[args.task, "vit-b", "smoke" if args.limit else "transfer"]) as run:
        tracker = StepPerfTracker(device=ctx.device)
        profile = XProfCapture(ctx.device, name, len(loader),
                               enabled=None if ctx.is_main and len(loader) > 3 else False, start_step=3)
        start = time.perf_counter()
        features = extract(model, loader, tuple(args.budgets), ctx.device, tracker, profile)
        # Keep large validation banks off HBM. On a single host each rank writes once.
        paths = [args.output / f"rank-{rank}.pt" for rank in range(ctx.world_size)]
        if ctx.enabled:
            torch.save(features, paths[ctx.rank])
            dist.barrier()
        if ctx.is_main:
            elapsed = time.perf_counter() - start
            shards = [torch.load(p, weights_only=True, map_location="cpu", mmap=True)
                      for p in paths] if ctx.enabled else [features]
            results = evaluate(shards, config)
            report = {"config": config, "results": results, "extraction_seconds": elapsed,
                      "wandb_url": run.url if is_wandb_active(run) else None}
            output = args.output / "metrics.json"
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(f"Saved {output}", flush=True)
            if ctx.enabled:
                for p in paths:
                    p.unlink()
            if is_wandb_active(run):
                run.log({f"eval/{key}/{metric}": value for key, row in results.items()
                         for metric, value in row.items()})
                metric = "ImageNet-HR image" if args.task == "hr" else "ADE20K sampled patch"
                # Each budget needs its own baseline for the table's delta column.
                for k in args.budgets:
                    keys = [key for key in results if key.endswith(f"_k{k}")]
                    log_bar_comparison(
                        run, chart_key=f"transfer/top1_k{k}", table_key=f"transfer/scores_k{k}",
                        title=f"{metric} top-1 · ViT-B/14 · {k} patches", ylabel="Accuracy (%)",
                        labels=keys, values=[results[key]["top1_pct"] for key in keys],
                        baseline_value=results[f"lookwhere_k{k}"]["top1_pct"],
                        out_path=args.output / f"top1_k{k}.png",
                    )
                run.save(str(output), base_path=str(args.output), policy="now")
            profile.log_to_wandb(run, perf_tracker=tracker, title=name)
    finish_distributed_run(ctx)


def _run_cli():
    context = init_distributed()
    defer_cleanup = False
    try:
        run_eval(parse_args(), context)
        # TorchTPU's exit hook needs the process group for its final barrier.
        # Only defer cleanup when all evaluation and logging completed normally.
        defer_cleanup = context.backend == "tpu_dist"
    finally:
        if not defer_cleanup:
            cleanup_distributed()


if __name__ == "__main__":
    _run_cli()
