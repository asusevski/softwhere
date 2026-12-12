"""Compare patch coverage controls on the shared ADE split, one host at k=72."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ablation_scoring import score_shards
from coverage_features import CoverageFeatures
from coverage_report import log_coverage
from coverage_stats import (
    BOOTSTRAP_DRAWS, CONTROL_ARMS, HEAD_ARMS, INTERVAL_PCT, MARGIN_PP, SEEDS, analyze, geometry,
)
from device_utils import cleanup_distributed, get_amp_dtype, init_distributed, seed_all
from selector_ablation import (
    SEED, add_data_arguments, make_loader, prepare_data, validate_data_arguments, write_json,
)
from swap_data import IndexedImages
from transfer_eval import fingerprint, shard_indices
from wandb_xprof import (
    StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run, is_wandb_active,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--study", choices=("controls", "heads"), required=True)
    parser.add_argument("--baseline", type=Path, help="Continued v10 head without coverage loss")
    parser.add_argument("--regularized", type=Path, help="Matched head trained with coverage loss")
    args = parser.parse_args(argv)
    validate_data_arguments(parser, args)
    if args.study == "heads":
        if not args.baseline or not args.regularized:
            parser.error("--study heads requires --baseline and --regularized")
    elif args.baseline or args.regularized:
        parser.error("Extra checkpoints are only used with --study heads")
    return args


@torch.no_grad()
def extract(ctx, loader, model, tracker, profile):
    features, ids = defaultdict(list), defaultdict(list)
    offset = ctx.rank * len(loader.sampler)
    with profile:
        for step, (images, labels, positions, rows) in enumerate(loader):
            tracker.start_step()
            with profile.step_context(step, label="coverage_features"):
                expected = torch.arange(offset, offset + len(rows)).clamp_max(len(loader.dataset) - 1)
                if not torch.equal(rows, expected):
                    raise ValueError("Coverage layouts require original manifest order")
                values, selected = model(images.to(ctx.device), positions.clamp_min(0), rows)
                features["labels"].append(labels)
                ids["positions"].append(positions)
                for arm, tensor in values.items():
                    features[arm].append(tensor)
                    ids[arm].append(selected[arm])
                offset += len(rows)
            tracker.end_step(step, len(rows))
            if ctx.is_main and step % 25 == 0:
                print(f"Extraction {step + 1}/{len(loader)}", flush=True)
    return ({arm: torch.cat(parts) for arm, parts in features.items()},
            {arm: torch.cat(parts) for arm, parts in ids.items()})


def audit_shard(ids, data, rank, path):
    """Count lattice sites on the full split, sampled patches on the query side only."""
    positions = ids["positions"]
    start = rank * len(positions)
    take = max(0, min(len(positions), len(data) - start))
    sampled = positions[:take].clone()
    sampled[:max(0, data.train_count - start)] = -1
    totals = {arm: geometry(tensor[:take], sampled).sum(0).tolist()
              for arm, tensor in ids.items() if arm != "positions"}
    torch.save({key: value[:take].short() for key, value in ids.items()}, path)
    return totals


def summarize(parts, selections, config):
    scores = {}
    for part in parts:
        if scores.keys() & part["scores"].keys():
            raise ValueError("A policy was scored more than once")
        scores.update(part["scores"])
    if set(scores) != set(config["arms"]) or set(selections) != {*scores, "positions"}:
        raise ValueError("Incomplete coverage study")
    if any(len(x) != config["images"] for x in selections.values()):
        raise ValueError("Expected unpadded selections in manifest order")
    positions = selections["positions"][config["train_count"]:]
    counts = (positions >= 0).sum(1).tolist()
    if scores["O"]["queries"] != counts:
        raise ValueError("Scored queries and sampled positions disagree")
    results = analyze(scores, seed=SEED)
    results["metrics"] = {arm: row["metrics"] for arm, row in scores.items()}
    coverage = results["coverage"] = {}
    for arm in scores:
        sums = [p["geometry"][arm] for p in parts]
        distance, within, sampled, close = map(sum, zip(*sums, strict=True))
        coverage[arm] = dict(mean_distance=distance / config["images"],
                             within_2_pct=100 * within / config["images"],
                             sample_mean_distance=sampled / sum(counts),
                             sample_within_2_pct=100 * close / sum(counts))
    if config["study"] == "controls":
        for arm in ("J", "R"):
            coverage[arm] = {key: sum(coverage[f"{arm}{s}"][key] for s in SEEDS) / len(SEEDS)
                             for key in coverage["G"]}
    return results, scores


def run_coverage(args, ctx):
    seed_all(SEED, ctx.device)
    dataset, digest = prepare_data(args, ctx)
    data = IndexedImages(dataset)
    arms = CONTROL_ARMS if args.study == "controls" else HEAD_ARMS
    sampler = shard_indices(len(data), args.batch_size, ctx.rank, ctx.world_size)
    loader = make_loader(args, ctx, data, sampler, len(arms))
    model = CoverageFeatures(args.checkpoint, args.head, ctx.device,
                             baseline=args.baseline, regularized=args.regularized).eval()
    config = {
        "study": args.study, "arms": list(arms), "budget": 72, "seed": SEED,
        "manifest_sha256": digest, "images": len(data), "train_count": data.train_count,
        "holdout": args.holdout, "bank_limit": args.bank_limit,
        "batch_per_chip": args.batch_size, "workers": args.workers, "world_size": ctx.world_size,
        "score_threads": args.score_threads or torch.get_num_threads(),
        "architecture": "DINOv2 ViT-B/14", "resolution": 518, "foveas": 4, "grid": [8, 9],
        "selector": "fp32", "nms_distance": 2, "neighbors": 20,
        "extractor_autocast": str(get_amp_dtype(ctx.device)),
        "extractor_batch_per_chip": 4 * args.batch_size, "extractor_groups": model.groups,
        "bootstrap_unit": "query image", "bootstrap_draws": BOOTSTRAP_DRAWS,
        "interval_pct": INTERVAL_PCT, "margin_pp": MARGIN_PP, "family_size": 4,
    }
    if ctx.is_main:
        if args.study == "controls":
            config["layout_seeds"] = list(SEEDS)
        for key in ("checkpoint", "head", "baseline", "regularized"):
            path = getattr(args, key)
            if path:
                config[key] = path.name
                config[key + "_sha256"] = fingerprint(path)
        print(json.dumps(config), flush=True)

    def shards(prefix, suffix):
        return [args.output / f"{prefix}-{i}.{suffix}" for i in range(ctx.world_size)]

    paths, ids, parts = shards("features", "pt"), shards("ids", "pt"), shards("counts", "json")
    name = f"ade-k72-{args.output.name}"
    with init_wandb_run(name=name, job_type="coverage", config=config, device=ctx.device,
                        enabled=ctx.is_main, tags=["ade", "k72", args.study]) as run:
        tracker = StepPerfTracker(device=ctx.device)
        profile = XProfCapture(ctx.device, name, len(loader),
                               enabled=None if ctx.is_main and len(loader) > 3 else False, start_step=3)
        if ctx.enabled:
            dist.barrier()
        start = time.perf_counter()
        features, picks = extract(ctx, loader, model, tracker, profile)
        torch.save(features, paths[ctx.rank])
        del features
        if ctx.enabled:
            dist.barrier()
        scoring_start = time.perf_counter()
        if args.score_threads:
            torch.set_num_threads(args.score_threads)
        if ctx.is_main:
            print("Extraction complete. Measuring coverage and scoring.", flush=True)
        totals = audit_shard(picks, data, ctx.rank, ids[ctx.rank])
        scores = score_shards(paths, rank=ctx.rank, world_size=ctx.world_size,
                              images=len(data), train_count=data.train_count)
        write_json(parts[ctx.rank], {"scores": scores, "geometry": totals})
        if ctx.enabled:
            dist.barrier()
        if ctx.is_main:
            elapsed = time.perf_counter() - scoring_start
            blocks = [torch.load(p, map_location="cpu", weights_only=True) for p in ids]
            selections = {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}
            results, per_image = summarize([json.loads(p.read_text()) for p in parts], selections, config)
            report = {"config": config, "results": results, "scoring_seconds": elapsed,
                      "extraction_seconds": scoring_start - start,
                      "wandb_url": run.url if is_wandb_active(run) else None}
            torch.save(selections, args.output / "selections.pt")
            write_json(args.output / "per_image.json", per_image)
            write_json(args.output / "metrics.json", report)
            for path in paths + parts + ids:
                path.unlink()
            print("Contrasts", results["contrasts"], flush=True)
            log_coverage(run, report, args.output)
            profile.log_to_wandb(run, perf_tracker=tracker, title=name)
    finish_distributed_run(ctx)


if __name__ == "__main__":
    args = parse_args()
    context = init_distributed()
    try:
        run_coverage(args, context)
    except BaseException:
        cleanup_distributed()
        raise
    if context.backend != "tpu_dist":
        cleanup_distributed()
