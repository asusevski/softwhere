"""One-budget ADE20K selector ablation on one host with shared storage."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from ablation_data import AblationDataset, build_manifest
from ablation_features import AblationFeatures
from ablation_report import log_ablation
from ablation_scoring import score_shards
from ablation_stats import ARMS, BOOTSTRAP_DRAWS, MARGIN_PP, SEEDS, analyze
from device_utils import cleanup_distributed, get_amp_dtype, init_distributed, seed_all
from softwhere_experiment_utils import default_ade_root
from swap_audit import audit_selections
from swap_data import IndexedImages, pair_order, pair_shard_indices
from swap_features import SwapFeatures
from swap_report import log_swap
from swap_stats import analyze as analyze_swap
from transfer_eval import HERE, fingerprint, shard_indices
from wandb_xprof import (
    StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run, is_wandb_active,
)

SEED = 42


def add_data_arguments(parser):
    parser.add_argument("--output", type=Path, required=True, help="New shared output directory")
    parser.add_argument("--ade-root", type=Path, default=default_ade_root())
    parser.add_argument("--checkpoint", type=Path, default=HERE / "lookwhere_dinov2.pt")
    parser.add_argument("--head", type=Path, default=HERE / "softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
    parser.add_argument("--exclude", type=Path, help="Known training/selection paths, one per line")
    parser.add_argument("--holdout", type=int, default=2000, help="Number of ADE training images to query")
    parser.add_argument("--bank-limit", type=int, help="Optional smoke-test cap on reference images")
    parser.add_argument("--expect-manifest", help="Require this SHA-256 from a previous run")
    parser.add_argument("--batch-size", type=int, default=16, help="Per rank")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--score-threads", type=int, help="CPU threads per rank for the kNN vote")


def validate_data_arguments(parser, args):
    if min(args.batch_size, args.holdout) < 1 or args.workers < 0:
        parser.error("Batch size and holdout must be positive and workers nonnegative")
    if args.bank_limit is not None and args.bank_limit < 2:
        parser.error("The 20-neighbor vote requires at least two reference images")
    if args.score_threads is not None and args.score_threads < 1:
        parser.error("--score-threads must be positive")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--budget", type=int, choices=(16, 72, 128), default=72)
    parser.add_argument("--patch-swap", action="store_true",
                        help="Test own, exchanged and fixed-grid patch IDs at k=72 with FP32 selectors")
    parser.add_argument("--no-replay", dest="replay", action="store_false",
                        help="Omit BF16 selector sensitivity check")
    args = parser.parse_args(argv)
    validate_data_arguments(parser, args)
    if args.patch_swap:
        if args.budget != 72 or args.batch_size % 2 or args.holdout % 2 or (args.bank_limit or 0) % 2:
            parser.error("--patch-swap requires budget 72 and even batch, holdout and bank sizes")
        args.replay = False
    return args


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def prepare_data(args, ctx):
    """Only rank zero hashes source files. All ranks read the same split before loading weights."""
    path = args.output / "split.json"
    if ctx.is_main:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest = build_manifest(args.ade_root, seed=SEED, holdout=args.holdout, exclude=args.exclude)
        write_json(path, manifest)
    if ctx.enabled:
        dist.barrier()
    digest = fingerprint(path)
    if args.expect_manifest and digest != args.expect_manifest:
        raise ValueError("The ADE holdout or bank changed since the reference run")
    manifest = json.loads(path.read_text())
    if args.bank_limit:
        manifest["train"] = manifest["train"][:args.bank_limit]
    return AblationDataset(args.ade_root, manifest, seed=SEED), digest


def prepare(args, ctx):
    data, digest = prepare_data(args, ctx)
    if args.patch_swap:
        data = IndexedImages(data)
        sampler = pair_shard_indices(data.train_count, args.holdout, args.batch_size,
                                     ctx.rank, ctx.world_size)
        policies = 3
    else:
        sampler = shard_indices(len(data), args.batch_size, ctx.rank, ctx.world_size)
        policies = len(ARMS) * (2 if args.replay else 1)
    return make_loader(args, ctx, data, sampler, policies), digest


def make_loader(args, ctx, data, sampler, policies):
    # Shards store float32, ten queried patch features per image and policy.
    size = len(sampler) * ctx.world_size * 10 * 768 * 4 * policies
    if shutil.disk_usage(args.output).free < size + 256 * 1024**2:
        raise OSError(f"Need {size / 1024**3:.2f} GiB for features plus working space")
    return DataLoader(data, sampler=sampler, batch_size=args.batch_size, num_workers=args.workers,
                      pin_memory=ctx.device.type == "cuda")


def selection_counts(selections, ties, valid, budget):
    """Accumulate exact integer numerators, ignoring the padded tail on each rank."""
    counts = Counter()
    for key, ids in selections.items():
        ids = ids[:valid]
        if (ids.shape != (valid, budget) or (ids < 0).any() or (ids >= 37**2).any()
                or (ids[:, 1:] <= ids[:, :-1]).any()):
            raise ValueError(f"Invalid or repeated patch IDs in {key}")
        counts[key] = int(ties[key][:valid].sum())
        if key.startswith("bf16/"):
            base = selections[key.replace("bf16/", "fp32/")][:valid]
            matches = base.gather(1, torch.searchsorted(base, ids).clamp_max(budget - 1)) == ids
            counts["overlap/" + key.split("/")[1]] = int(matches.sum())
    return counts


@torch.no_grad()
def extract(args, ctx, model, loader, tracker, profile):
    chunks = defaultdict(list)
    patch_ids, row_ids = [], []
    counts = Counter()
    valid = max(0, len(loader.dataset) - ctx.rank * len(loader.sampler))
    with profile:
        for step, batch in enumerate(loader):
            images, labels, positions = batch[:3]
            tracker.start_step()
            with profile.step_context(step, label="ablation_features"):
                take = min(valid, len(images))
                inputs = images.to(ctx.device), positions.clamp_min(0)
                if args.patch_swap:
                    values, selected = model(*inputs)
                    row_ids.append(batch[3][:take])
                    patch_ids.append(torch.stack([selected[k][:take] for k in "OSG"], dim=1))
                else:
                    values, selected, ties = model(*inputs, args.budget, replay=args.replay)
                    counts.update(selection_counts(selected, ties, take, args.budget))
                valid -= take
                for key, features in values.items():
                    chunks[key].append(features)
                chunks["labels"].append(labels)
            tracker.end_step(step, len(images))
            if ctx.is_main and step % 25 == 0:
                print(f"Extraction {step + 1}/{len(loader)}", flush=True)
    features = {name: torch.cat(parts) for name, parts in chunks.items()}
    if args.patch_swap:
        torch.save((torch.cat(row_ids), torch.cat(patch_ids)), args.output / f"ids-{ctx.rank}.pt")
    return features, counts


def summarize(parts, config, *, overlap_pct=None):
    all_scores, totals = {}, Counter()
    for part in parts:
        if all_scores.keys() & part["scores"].keys():
            raise ValueError("A policy was scored more than once")
        all_scores.update(part["scores"])
        totals.update(part["selection"])
    if overlap_pct is not None:
        result = analyze_swap(all_scores, seed=SEED)
        result["metrics"] = {arm: row["metrics"] for arm, row in all_scores.items()}
        result["overlap_pct"] = overlap_pct
        return result, all_scores
    expected = {f"{mode}/{arm}" for mode in config["selectors"] for arm in ARMS}
    if set(all_scores) != expected or not expected <= totals.keys():
        raise ValueError("Incomplete selector ablation")
    queries = all_scores["fp32/L1"]["queries"]
    if any(row["queries"] != queries for row in all_scores.values()):
        raise ValueError("All policies must score the same queries")
    results = {}
    denom = config["images"] * config["budget"]
    for mode in config["selectors"]:
        scores = {arm: all_scores[f"{mode}/{arm}"] for arm in ARMS}
        results[mode] = analyze(scores, seed=SEED)
        results[mode]["metrics"] = {arm: row["metrics"] for arm, row in scores.items()}
        results[mode]["tie_fraction"] = {arm: totals[f"{mode}/{arm}"] / denom for arm in ARMS}
    if "bf16" in results:
        replay = results["bf16"]
        replay["overlap_fraction"] = {arm: totals["overlap/" + arm] / denom for arm in ARMS}
        replay["changed_decisions"] = [
            key for key, row in replay["contrasts"].items()
            if row["decision"] != results["fp32"]["contrasts"][key]["decision"]
        ]
    return results, all_scores


def run_ablation(args, ctx):
    seed_all(SEED, ctx.device)
    loader, digest = prepare(args, ctx)
    data = loader.dataset
    primary = args.budget == 72 and args.holdout == 2000 and not args.bank_limit
    config = {
        "budget": args.budget, "primary_budget": primary, "seed": SEED,
        "manifest_sha256": digest, "images": len(data),
        "train_count": data.train_count, "holdout": args.holdout, "bank_limit": args.bank_limit,
        "batch_per_chip": args.batch_size, "workers": args.workers, "world_size": ctx.world_size,
        "score_threads": args.score_threads or torch.get_num_threads(),
        "architecture": "DINOv2 ViT-B/14", "resolution": 518, "foveas": 4,
        "checkpoint": args.checkpoint.name, "head": args.head.name,
        "selectors": ["fp32", "bf16"] if args.replay else ["fp32"],
        "extractor_autocast": str(get_amp_dtype(ctx.device)), "neighbors": 20,
        "bootstrap_draws": BOOTSTRAP_DRAWS, "margin_pp": MARGIN_PP,
    }
    order = None
    if args.patch_swap:
        order = pair_order(data.train_count, args.holdout)
        config.update(interval_pct=95, primary_contrast="OO-SS", grid=[8, 9], nms_distance=2,
                      extractor_batch_per_chip=4 * args.batch_size, extractor_groups="OOSG",
                      swap_rule="within-split half rotation", bootstrap_unit="reciprocal query pair")
        model_type, log_results, job = SwapFeatures, log_swap, "patch-swap"
    else:
        config.update(interval_pct=99.375, head_seeds=list(SEEDS))
        model_type, log_results, job = AblationFeatures, log_ablation, "selector-ablation"
    if ctx.is_main:
        config.update(checkpoint_sha256=fingerprint(args.checkpoint), head_sha256=fingerprint(args.head))
        print(json.dumps(config), flush=True)
    model = model_type(args.checkpoint, args.head, ctx.device).eval()
    prefix = "swap" if args.patch_swap else "selector"
    name = f"ade-{prefix}-k{args.budget}-{args.output.name}"
    paths = [args.output / f"features-{i}.pt" for i in range(ctx.world_size)]
    parts = [args.output / f"counts-{i}.json" for i in range(ctx.world_size)]
    with init_wandb_run(name=name, job_type=job, config=config, device=ctx.device,
                        enabled=ctx.is_main, tags=["ade", "vit-b", f"k{args.budget}"]) as run:
        tracker = StepPerfTracker(device=ctx.device)
        profile = XProfCapture(ctx.device, name, len(loader),
                               enabled=None if ctx.is_main and len(loader) > 3 else False, start_step=3)
        if ctx.enabled:
            dist.barrier()
        start = time.perf_counter()
        features, counts = extract(args, ctx, model, loader, tracker, profile)
        torch.save(features, paths[ctx.rank])
        del features
        if ctx.enabled:
            dist.barrier()
        scoring_start = time.perf_counter()
        if args.score_threads:
            torch.set_num_threads(args.score_threads)
        if ctx.is_main:
            print("Extraction complete. Scoring against the full reference bank.", flush=True)
        scores = score_shards(paths, rank=ctx.rank, world_size=ctx.world_size,
                              images=len(data), train_count=data.train_count, swap_order=order)
        write_json(parts[ctx.rank], {"scores": scores, "selection": counts})
        if ctx.enabled:
            dist.barrier()
        if ctx.is_main:
            elapsed = time.perf_counter() - scoring_start
            overlap = None
            if args.patch_swap:
                id_paths = [args.output / f"ids-{i}.pt" for i in range(ctx.world_size)]
                overlap = audit_selections(id_paths, order, data.train_count, args.output)
                paths.extend(id_paths)
            results, per_image = summarize([json.loads(p.read_text()) for p in parts], config,
                                           overlap_pct=overlap)
            report = {"config": config, "results": results, "scoring_seconds": elapsed,
                      "extraction_seconds": scoring_start - start,
                      "wandb_url": run.url if is_wandb_active(run) else None}
            write_json(args.output / "per_image.json", per_image)
            write_json(args.output / "metrics.json", report)
            for path in paths + parts:
                path.unlink()
            print("Contrasts", results.get("fp32", results)["contrasts"], flush=True)
            log_results(run, report, args.output)
            profile.log_to_wandb(run, perf_tracker=tracker, title=name)
    finish_distributed_run(ctx)


if __name__ == "__main__":
    args = parse_args()
    context = init_distributed()
    try:
        run_ablation(args, context)
    except BaseException:
        cleanup_distributed()
        raise
    if context.backend != "tpu_dist":
        cleanup_distributed()
