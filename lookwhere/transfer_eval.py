"""Paired frozen-feature probes on ImageNet-HR and ADE20K, one shared host."""

import argparse
from collections import defaultdict
import gc
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import re
import shutil
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from device_utils import amp_autocast, cleanup_distributed, init_distributed, seed_all, synchronize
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("hr", "ade"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory shared by all ranks")
    parser.add_argument("--shard-dir", type=Path,
                        help="New temporary directory for single-host distributed feature shards")
    parser.add_argument("--checkpoint", type=Path, default=HERE / "lookwhere_dinov2.pt")
    parser.add_argument("--head", type=Path, default=HERE / "softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
    parser.add_argument("--baseline", type=Path, help="Continued v10 head without coverage penalty")
    parser.add_argument("--regularized", type=Path, help="Matched v10 head with coverage penalty")
    parser.add_argument("--stage2-source", action="append", metavar="LABEL=DIR",
                        help="Final Stage 2 weights and metrics. Repeat for paired frozen heads.")
    parser.add_argument("--distances", nargs="+", type=int, choices=(1, 2, 3),
                        help="Stage 2 student distances. Defaults to 2 with a Stage 2 source.")
    parser.add_argument("--ade-root", type=Path, default=default_ade_root())
    parser.add_argument("--budgets", nargs="+", type=int, default=[16, 72, 128])
    parser.add_argument("--spacing-control", action="store_true",
                        help="Also score LookWhere with the same distance-2 suppression as SoftWhere")
    parser.add_argument("--batch-size", type=int, default=16, help="Per chip")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--score-threads", type=int, help="CPU threads per rank during kNN scoring")
    parser.add_argument("--native-nms", action="store_true", help="Select Stage 2 patches on the model device")
    parser.add_argument("--compile", action="store_true", help="Compile only the --native-nms selector")
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--native-knn", action="store_true", help="Run neighbor search on the model device")
    scoring.add_argument("--compare-knn", action="store_true",
                         help="Compare CPU and device scoring on one Stage 2 head and three controls")
    parser.add_argument("--deterministic-knn", action="store_true",
                        help="Rank cosine ties by ascending original bank ID on both CPU and device")
    parser.add_argument("--query-chunk-size", type=int)
    parser.add_argument("--bank-chunk-size", type=int)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--sparsity-study", action="store_true",
                       help="Time one budget across four frozen heads and three controls on full splits")
    study.add_argument("--coverage-study", action="store_true",
                       help="Pair baseline and coverage-trained FP32 heads at 72 patches on full splits")
    study.add_argument("--task-gradient-study", action="store_true",
                       help="Compare fixed and detached task gradients at 72 patches on full splits")
    study.add_argument("--distance-study", action="store_true",
                       help="Cross three training distances with all three evaluation distances at K72")
    study.add_argument("--distillation-study", action="store_true",
                       help="Compare nine same-seed feature-loss fits and three controls at 72 patches")
    study.add_argument("--quota-study", action="store_true",
                       help="Compare eight fixed, mixture and quota heads at 72 patches on full splits")
    parser.add_argument("--merge-replay", action="store_true",
                        help="Audit quota sites, replacements and map ownership in a paired study")
    parser.add_argument("--score-merge", action="store_true",
                        help="Choose the best available score across all maps with remaining slots")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Smoke test only, images per split")
    args = parser.parse_args(argv)
    if args.stage2_source:
        if args.baseline or args.regularized or any(k not in (16, 72, 128) for k in args.budgets):
            parser.error("Stage 2 needs budgets from 16, 72, 128 and no continuation heads")
        args.spacing_control = True
        args.distances = args.distances or [2]
        if len(set(args.distances)) != len(args.distances):
            parser.error("Use distinct Stage 2 distances")
        sources = {}
        for item in args.stage2_source:
            label, _, path = item.partition("=")
            if not re.fullmatch(r"[a-z][a-z0-9]*", label) or not path or label in sources or label == "lookwhere":
                parser.error("Use a unique lowercase alphanumeric LABEL=DIR per Stage 2 head")
            sources[label] = Path(path)
        args.stage2_source = sources
    elif args.distances is not None:
        parser.error("--distances requires --stage2-source")
    if args.compile and not args.native_nms:
        parser.error("--compile requires --native-nms")
    if args.merge_replay and not args.quota_study:
        parser.error("--merge-replay requires --quota-study")
    if args.score_merge and not args.merge_replay:
        parser.error("--score-merge requires --merge-replay")
    if args.distillation_study or args.distance_study:
        if args.distance_study:
            from distance_protocol import DISTANCES, SOURCE_GROUPS
            groups, distances = SOURCE_GROUPS, list(DISTANCES)
            requirement = "--distance-study requires ordered T1,T2,T3 sources from one seed, full K72 D1,D2,D3"
        else:
            from distillation_protocol import GROUPS
            groups, distances = GROUPS, [2]
            requirement = "--distillation-study requires nine ordered same-seed sources, full K72 D2"
        if (tuple(args.stage2_source or ()) not in groups or args.seed != 42 or args.limit is not None
                or args.budgets != [72] or args.distances != distances
                or not (args.compile and args.native_knn and args.deterministic_knn)
                or args.query_chunk_size not in (None, 1024) or args.bank_chunk_size not in (None, 8192)):
            parser.error(f"{requirement}, "
                         "seed 42 sampling, --native-nms --compile --native-knn --deterministic-knn "
                         "and 1024 x 8192 kNN chunks")
        args.query_chunk_size, args.bank_chunk_size = 1024, 8192
    if args.sparsity_study or args.coverage_study or args.quota_study or args.task_gradient_study:
        from sparsity_scores import study_sources

        expected = study_sources(coverage=args.coverage_study, quota=args.quota_study,
                                 task_gradient=args.task_gradient_study)
        if (set(args.stage2_source or {}) != set(expected) or args.distances != [2]
                or len(args.budgets) != 1 or args.limit is not None
                or not (args.compile and args.native_knn and args.deterministic_knn)):
            parser.error(f"Study requires {','.join(expected)} at d2, one full budget, "
                         "--native-nms --compile --native-knn --deterministic-knn")
        if args.coverage_study and args.budgets != [72]:
            parser.error("--coverage-study requires --budgets 72")
        if (args.quota_study or args.task_gradient_study) and (
                args.budgets != [72] or tuple(args.stage2_source) != expected):
            flag = "--quota-study" if args.quota_study else "--task-gradient-study"
            parser.error(f"{flag} requires --budgets 72 and source order {','.join(expected)}")
    if any(v is not None and v <= 0 for v in (args.query_chunk_size, args.bank_chunk_size)):
        parser.error("kNN tile sizes must be positive")
    if (args.query_chunk_size or args.bank_chunk_size) and not args.deterministic_knn:
        parser.error("Custom tile sizes require --deterministic-knn")
    if args.deterministic_knn and not (args.native_knn or args.compare_knn):
        parser.error("--deterministic-knn requires --native-knn or --compare-knn")
    if args.native_nms and not args.stage2_source:
        parser.error("--native-nms requires --stage2-source")
    if args.compare_knn and (len(args.stage2_source or {}) != 1 or args.distances != [2]
                             or len(args.budgets) != 1):
        parser.error("--compare-knn requires one Stage 2 source, distance 2 and one budget")
    if (args.baseline or args.regularized) and not (args.baseline and args.regularized and args.spacing_control):
        parser.error("Joint transfer requires --baseline, --regularized and --spacing-control")
    if args.score_threads is not None and args.score_threads < 1:
        parser.error("--score-threads must be positive")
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
def extract(model, loader, budgets, device, tracker, profile, *, steps=None):
    chunks = defaultdict(list)
    total = len(loader) if steps is None else steps
    with profile:
        for step, (images, labels, positions) in enumerate(islice(loader, total)):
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
                print(f"Paired extraction {step+1}/{total}", flush=True)
    return {name: torch.cat(parts) for name, parts in chunks.items()}


def _study_replay(model, loader, budgets, ctx, name, *, profile):
    """Use short independent iterators so a timed pass still covers every row."""
    steps = 8 if profile else 3
    capture = XProfCapture(ctx.device, name, steps, start_step=3, active_steps=5,
                           enabled=None if profile and ctx.is_main else False)
    tracker = StepPerfTracker(device=ctx.device)
    started = time.perf_counter()
    extract(model, loader, budgets, ctx.device, tracker, capture, steps=steps)
    synchronize(ctx.device)
    return capture, time.perf_counter() - started, tracker.step_ms[0] / 1000


def evaluate(shards, config, *, per_image=None, score_device=None):
    """Score a single global bank, dropping padded images before any neighbor search."""
    def combine(name):
        return torch.cat([part[name] for part in shards])[:config["images"]]

    labels = combine("labels")
    results = {}
    methods = ["lookwhere", "softwhere"]
    if config["spacing_control"]:
        methods.insert(1, "lookwhere_nms")
    if config.get("baseline") or config.get("regularized"):
        if not (config.get("baseline") and config.get("regularized") and config["spacing_control"]):
            raise ValueError("Joint transfer requires both heads and the spacing control")
        methods.extend(("baseline", "regularized"))
    if "stage2" in config:
        methods = config["methods"]
    search = {} if score_device is None else {"device": score_device}
    if config.get("deterministic_knn"):
        search.update(deterministic=True, query_chunk_size=config["query_chunk_size"],
                      bank_chunk_size=config["bank_chunk_size"])
    for k in config["budgets"]:
        counts = {method: {} for method in methods}
        for method in methods:
            key = f"{method}_k{k}"
            features = combine(key)
            results[key] = score_transfer(config["task"], features, labels, config["train_count"],
                                          per_image=counts[method], **search)
            del features
            if per_image is not None:
                per_image[key] = {field: values.tolist() for field, values in counts[method].items()}
            if method != "lookwhere":
                results[key].update(paired_gain(counts["lookwhere"], counts[method], seed=config["seed"]))
            if method not in ("lookwhere", "lookwhere_nms", "lookwhere_d3") and config["spacing_control"]:
                control = {"1": "lookwhere", "3": "lookwhere_d3"}.get(
                    method[-1] if "stage2" in config else "", "lookwhere_nms")
                controlled = paired_gain(counts[control], counts[method], seed=config["seed"])
                results[key].update({f"vs_nms_{stat}": value for stat, value in controlled.items()})
                if "stage2" in config and method != "grid":
                    grid = paired_gain(counts["grid"], counts[method], seed=config["seed"])
                    results[key].update({f"vs_grid_{stat}": value for stat, value in grid.items()})
            print(key, results[key], flush=True)
    return results


def score_budgets(paths, features, config, ctx):
    """Distribute budgets, never the neighbor bank. Only rank zero merges counts."""
    counts = {}
    device = ctx.device if config.get("native_knn") else None
    if not ctx.enabled:
        return evaluate([features], config, per_image=counts, score_device=device), counts

    outputs = [path.with_suffix(".json") for path in paths]
    assigned = config["budgets"][ctx.rank::ctx.world_size]
    scores = {}
    if assigned:
        shards = [torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in paths]
        scores = evaluate(shards, dict(config, budgets=assigned), per_image=counts, score_device=device)
        del shards
    outputs[ctx.rank].write_text(json.dumps([scores, counts], allow_nan=False))
    dist.barrier()
    if not ctx.is_main:
        return None, None
    results, rows = {}, {}
    for rank, path in enumerate(outputs):
        part, images = json.loads(path.read_text())
        budgets = config["budgets"][rank::ctx.world_size]
        if (part.keys() != images.keys() or results.keys() & part.keys()
                or any(f"lookwhere_k{k}" not in part for k in budgets)):
            raise ValueError("Inconsistent or duplicate transfer scores")
        results.update(part)
        rows.update(images)
        path.unlink()
    return results, rows


def _shard_directory(output, scratch, ctx):
    """Keep durable reports on the data disk even when banks use local scratch."""
    if scratch is None:
        return output
    if not ctx.enabled:
        raise ValueError("--shard-dir requires distributed evaluation")
    if ctx.is_main:
        scratch.mkdir(parents=True, exist_ok=False)
    return scratch


def log_transfer_scores(run, results, task, budgets, output, *, architecture="ViT-B/14", reference="lookwhere"):
    run.log({f"eval/{key}/{metric}": value for key, row in results.items()
             for metric, value in row.items()})
    metric = "ImageNet-HR image" if task == "hr" else "ADE20K sampled patch"
    charts = [("top1_pct", "top1", "top-1", "Accuracy (%)")]
    if task == "ade":
        charts.append(("sample_miou_pct", "miou", "mIoU", "Sampled mIoU (%)"))
    # Compare methods within budget only.
    for k in budgets:
        keys = [key for key in results if key.endswith(f"_k{k}")]
        for field, prefix, label, axis in charts:
            table = "scores" if prefix == "top1" else "miou_scores"
            log_bar_comparison(
                run, chart_key=f"transfer/{prefix}_k{k}", table_key=f"transfer/{table}_k{k}",
                title=f"{metric} {label} · {architecture} · {k} patches", ylabel=axis,
                labels=keys, values=[results[key][field] for key in keys],
                baseline_value=results[f"{reference}_k{k}"][field] if reference else None,
                baseline_label="Random baseline" if reference == "random" else "LookWhere baseline",
                out_path=output / f"{prefix}_k{k}.png",
            )


def run_eval(args, ctx):
    compare = getattr(args, "compare_knn", False)
    coverage = getattr(args, "coverage_study", False)
    quota = getattr(args, "quota_study", False)
    task_gradient = getattr(args, "task_gradient_study", False)
    distillation = getattr(args, "distillation_study", False)
    distance_study = getattr(args, "distance_study", False)
    study = distance_study or distillation or task_gradient or coverage or quota or getattr(args, "sparsity_study", False)
    native_nms = getattr(args, "native_nms", False)
    compile_nms = getattr(args, "compile", False)
    if compare and ctx.world_size not in (1, 2, 4):
        raise ValueError("Use one, two or four ranks for the four-bank kNN comparison")
    if ctx.is_main:
        args.output.mkdir(parents=True, exist_ok=False)
    shards = _shard_directory(args.output, getattr(args, "shard_dir", None), ctx)
    if ctx.enabled:
        dist.barrier()
    seed_all(args.seed, ctx.device)
    data = TransferDataset(args.task, args.ade_root, seed=args.seed, limit=args.limit)
    if study:
        from sparsity_scores import merge_spatial, score_policies, slowest, validate_sources, validate_split
        validate_split(args.task, len(data), data.train_count)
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
    extra = {}
    if getattr(args, "baseline", None):
        extra = dict(baseline=args.baseline, regularized=args.regularized)
        config.update({key: path.name for key, path in extra.items()})
    config["score_threads"] = getattr(args, "score_threads", None) or torch.get_num_threads()
    if native_nms:
        config["native_nms"] = True
    if compile_nms:
        config["compile"] = True
        name += "-compiled-nms"
    if getattr(args, "native_knn", False):
        config.update(native_knn=True, device=ctx.device.type)
    if compare:
        import knn_benchmark

        config.update(compare_knn=True, device=ctx.device.type, order=list(knn_benchmark.ORDER),
                      query_chunk_size=knn_benchmark.QUERY_CHUNK, bank_chunk_size=knn_benchmark.BANK_CHUNK)
    if getattr(args, "deterministic_knn", False):
        from native_knn import NATIVE_BANK_CHUNK_SIZE, NATIVE_QUERY_CHUNK_SIZE
        config.update(deterministic_knn=True, neighbor_ties="lowest global bank ID",
                      query_chunk_size=args.query_chunk_size or NATIVE_QUERY_CHUNK_SIZE,
                      bank_chunk_size=args.bank_chunk_size or NATIVE_BANK_CHUNK_SIZE)
        if compare:
            config["bootstrap_draws"] = 20_000
    if getattr(args, "stage2_source", None):
        from stage2_transfer import Stage2Transfer, methods

        distances = tuple(args.distances)
        keys = methods(tuple(args.stage2_source), distances)
        # Four rank shards share the disk. ADE stores ten FP32 ViT-B features per image.
        if ctx.enabled:
            count = len(sampler) * ctx.world_size * len(keys) * len(args.budgets)
            needed = count * 768 * 4 * (10 if args.task == "ade" else 1)
            if shutil.disk_usage(shards).free < needed + 2 * 1024**3:
                raise RuntimeError(f"Insufficient shard space for {needed / 1024**3:.1f} GiB plus 2 GiB reserve")
        merge = getattr(args, "score_merge", False)
        model = Stage2Transfer(args.checkpoint, args.stage2_source, ctx.device, distances,
                               native_nms=native_nms, compile_nms=compile_nms, score_merge=merge).eval()
        if getattr(args, "merge_replay", False):
            config["merge_replay"] = True
            if merge:
                config["score_merge"] = True
            name += "-score-merge" if merge else "-sequential"
        for field in ("head", "nms_distance", "foveas"):
            del config[field]
        config.update(methods=keys, stage2=model.provenance, distances=list(distances),
                      selector_dtype="float32", extractor="shared frozen LookWhere")
        if ctx.is_main:
            config["checkpoint_sha256"] = fingerprint(args.checkpoint)
    else:
        if ctx.is_main:
            config.update(checkpoint_sha256=fingerprint(args.checkpoint), head_sha256=fingerprint(args.head))
            config.update({key + "_sha256": fingerprint(path) for key, path in extra.items()})
        model = TransferFeatures(args.checkpoint, args.head, ctx.device,
                                 spacing_control=args.spacing_control, **extra).eval()
    job = "native-knn" if compare else "frozen-transfer"
    if study:
        if distance_study:
            from distance_protocol import validate_distance_sources
            validate_distance_sources(config["stage2"])
            config["distance_study"] = True
            name += f"-distance-{next(iter(config['stage2'].values()))['seed']}"
        elif distillation:
            from distillation_protocol import validate_distillation_sources
            validate_distillation_sources(config["stage2"])
            config["distillation_study"] = True
            name += f"-distill-{next(iter(config['stage2'].values()))['seed']}"
        else:
            validate_sources(config["stage2"], coverage=coverage, quota=quota, task_gradient=task_gradient)
        if task_gradient:
            config["task_gradient_study"] = True
            name += "-task-gradient"
        if quota:
            config["quota_study"] = True
            name += "-quota"
        if coverage:
            config["coverage_study"] = True
            name += "-coverage"
        if len(loader) < 8:
            raise ValueError("Sparsity profiling requires eight full batches per rank")
        config.update(sparsity_study=True, bootstrap_draws=20_000, bootstrap_unit="image",
                      bootstrap_analysis="offline", profile_after_scoring=True)
    with init_wandb_run(name=name, job_type=job, config=config, device=ctx.device,
                        enabled=ctx.is_main, tags=[args.task, "vit-b", "smoke" if args.limit else "transfer"]) as run:
        tracker = StepPerfTracker(device=ctx.device)
        profile = XProfCapture(ctx.device, name, len(loader),
                               enabled=None if not compare and not study and ctx.is_main and len(loader) > 3 else False,
                               start_step=3)
        extra_timing = {}
        if study:
            _, warm, cold = _study_replay(model, loader, tuple(args.budgets), ctx, name, profile=False)
        if ctx.enabled:
            dist.barrier()
        if study:
            synchronize(ctx.device)
        start = time.perf_counter()
        features = extract(model, loader, tuple(args.budgets), ctx.device, tracker, profile)
        if study:
            synchronize(ctx.device)
            extra_timing = slowest(ctx, extraction_seconds=time.perf_counter() - start,
                                   warmup_seconds=warm, first_batch_seconds=cold)
        # Keep large validation banks off HBM. On a single host each rank writes once.
        paths = [shards / f"rank-{rank}.pt" for rank in range(ctx.world_size)]
        if ctx.enabled:
            torch.save(features, paths[ctx.rank])
            features = None
            dist.barrier()
        scoring_start = time.perf_counter()
        if getattr(args, "score_threads", None):
            torch.set_num_threads(args.score_threads)
        if compare:
            results, counts, profile, tracker = knn_benchmark.compare_banks(paths, features, config, ctx, name)
        elif study:
            results, counts, elapsed = score_policies(paths, features, config, ctx)
            extra_timing.update(elapsed)
            profile, _, _ = _study_replay(model, loader, tuple(args.budgets), ctx, name, profile=True)
            if args.task == "ade":
                from sparsity_spatial import evaluate_spatial
                if ctx.enabled:
                    dist.barrier()
                started = time.perf_counter()
                spatial = evaluate_spatial(
                    model, ctx, args.ade_root, args.batch_size, args.workers, args.budgets[0],
                    audit_dir=args.output if config.get("merge_replay") else None,
                )
                extra_timing.update(slowest(ctx, spatial_seconds=time.perf_counter() - started))
                if ctx.is_main:
                    merge_spatial(results, counts, spatial)
        else:
            results, counts = score_budgets(paths, features, config, ctx)
        if ctx.is_main:
            timing = {"extraction_seconds": scoring_start - start,
                      "scoring_seconds": time.perf_counter() - scoring_start, **extra_timing}
            timing["images_per_second"] = len(data) / timing["extraction_seconds"]
            count_path = args.output / "per_image.json"
            count_path.write_text(json.dumps(counts, sort_keys=True, allow_nan=False) + "\n")
            report = {"config": config, "results": results, **timing, "per_image_sha256": fingerprint(count_path),
                      "wandb_url": run.url if is_wandb_active(run) else None}
            if compile_nms:
                report["nms_counters"] = model.compiled_nms.counters()
            if compare:
                report["summary"] = knn_benchmark.summary(results)
            output = args.output / "metrics.json"
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(f"Saved {output}", flush=True)
            if ctx.enabled:
                for p in paths:
                    p.unlink()
                if shards != args.output:
                    shards.rmdir()
            if is_wandb_active(run):
                run.log({f"transfer/{key}": value for key, value in timing.items()})
                run.save(str(output), base_path=str(args.output), policy="now")
                run.save(str(count_path), base_path=str(args.output), policy="now")
            if compare:
                if is_wandb_active(run):
                    run.log(report["summary"])
                    log_bar_comparison(
                        run, chart_key="knn/speedup", table_key="knn/timings",
                        title=f"{args.task} · CPU scoring time divided by device scoring time",
                        ylabel="Speedup", labels=list(results), baseline_value=1.0,
                        values=[row["speedup"] for row in results.values()], out_path=args.output / "speedup.png",
                    )
            elif is_wandb_active(run):
                log_transfer_scores(run, results, args.task, args.budgets, args.output)
            profile.log_to_wandb(run, perf_tracker=tracker, title=name)
    finish_distributed_run(ctx)


def _run_cli():
    context = init_distributed()
    defer_cleanup = False
    try:
        args = parse_args()
        run_eval(args, context)
        if context.backend == "tpu_dist" and (
                getattr(args, "sparsity_study", False) or getattr(args, "coverage_study", False)
                or getattr(args, "quota_study", False) or getattr(args, "task_gradient_study", False)
                or getattr(args, "distillation_study", False) or getattr(args, "distance_study", False)):
            # The model and the rank-zero trace live in run_eval. Drain cycles
            # and compiled graphs after that frame is gone, while all chips
            # and the runtime are still available. Keep the exit hook's barrier.
            torch.compiler.reset()
            gc.collect()
            synchronize(context.device)
            dist.barrier()
            synchronize(context.device)
            print(f"Completed sparsity cleanup rank={context.rank}", flush=True)
        # TorchTPU's exit hook needs the process group for its final barrier.
        # Only defer cleanup when all evaluation and logging completed normally.
        defer_cleanup = context.backend == "tpu_dist"
    finally:
        if not defer_cleanup:
            cleanup_distributed()


if __name__ == "__main__":
    _run_cli()
