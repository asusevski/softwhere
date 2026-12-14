"""Two frozen, full-split LookThere evaluations on a single four-chip TPU host."""

import argparse
import gc
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from device_utils import (all_reduce_sum, amp_autocast, cleanup_distributed, get_amp_dtype, init_distributed,
                          load_state_dict_cpu, seed_all, synchronize)
from lookthere_model import CHECKPOINT_SHA256, load_model, policies
from lookthere_stats import summary
from sparsity_scores import slowest
from transfer_eval import fingerprint, shard_indices
from vits_eval import LABELS, MANIFEST, ReviewedDataset
from wandb_xprof import StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run, is_wandb_active


REFERENCE = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
AUDIT = "32f20ea42b7c82de7f747103b686ee7b8ad85141862d409babbc45abaa792d13"
IMAGES, BATCH = 5000, 8
METHODS = {"native": ["native0", "native1", "native2", "threshold"],
           "fixed": ["threshold", "k16", "k72", "k128", "k136", "k219"]}
BUCKETS = (128, 256, 512, 1369)


def transform():
    # The authors resize a tensor. The existing PIL bicubic transfer path differs.
    return transforms.Compose([
        transforms.ToTensor(), transforms.Resize(518, antialias=True),
        transforms.CenterCrop(518), transforms.Normalize((.485, .456, .406), (.229, .224, .225))
    ])


def pack(sites, capacity):
    """Ascending, unique row-major IDs and a valid-key mask. No truncation."""
    ids = np.zeros((len(sites), capacity), dtype=np.int64)
    valid = np.zeros_like(ids, dtype=np.bool_)
    for i, selected in enumerate(sites):
        if (not 1 <= len(selected) <= capacity <= 1369 or selected != sorted(set(selected))
                or selected[0] < 0 or selected[-1] >= 1369):
            raise ValueError("Invalid selection or insufficient capacity")
        ids[i, :len(selected)] = selected
        valid[i, :len(selected)] = True
    return torch.from_numpy(ids), torch.from_numpy(valid)


def bucket(peak):
    if not 1 <= peak <= 1369:
        raise ValueError("Invalid maximum K")
    return next(k for k in BUCKETS if k >= peak)


def capacities(chosen, methods, ctx):
    # Sum disjoint rows with the same collective on every rank. All replicas then
    # take the same compilation path even when their local maximum K differs.
    maxima = torch.zeros(ctx.world_size, len(methods))
    maxima[ctx.rank] = torch.tensor([max(len(ids) for ids, _ in chosen[m]) for m in methods])
    peak = all_reduce_sum(maxima.to(ctx.device)).cpu().amax(dim=0).int().tolist()
    return {m: int(m[1:]) if m.startswith("k") else bucket(n)
            for m, n in zip(methods, peak, strict=True)}


def classify(model, images, prefix, ids, capacity):
    index, mask = pack(ids, capacity)
    logits = model.classify(images, prefix, index.to(images.device), mask.to(images.device)).float().cpu()
    if logits.shape != (len(ids), 1000) or not torch.isfinite(logits).all():
        raise ValueError("Unexpected classifier logits")
    return logits


@torch.no_grad()
def parity_probe(model, images, rows, ctx):
    """Measure precision sensitivity on the first local batch outside scoring."""
    features = images.to(ctx.device)
    # On TorchTPU, disabling autocast alone leaves FP32 matmuls at medium
    # precision. Use the full precision reference only for this untimed probe.
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        prefix, logits = model.select(features)
        chosen = policies(logits, rows, model)
        sites = [s[0] for s in chosen["k72"]]
        exact = classify(model, features, prefix, sites, 72)
        padded = classify(model, features, prefix, sites, 256)
    finally:
        torch.set_float32_matmul_precision(previous)
    if not torch.allclose(exact, padded, rtol=0.005, atol=0.02) or not torch.equal(
            exact.argmax(1), padded.argmax(1)):
        raise ValueError("FP32 mask padding changed classifier results")
    with amp_autocast(ctx.device):
        low_prefix, low_logits = model.select(features)
        same = classify(model, features, low_prefix, sites, 72)
        low_padded = classify(model, features, low_prefix, sites, 256)
    selected = policies(low_logits, rows, model)
    # Keep auxiliary diagnostics in the job log, separate from the per-image data.
    print("Precision probe", dict(rank=ctx.rank,
          bf16_padding_max_abs=(same-low_padded).abs().max().item(),
          bf16_padding_top1_changed=int((same.argmax(1) != low_padded.argmax(1)).sum()),
          bf16_native_sites_changed=[sum(a[0] != b[0] for a, b in zip(chosen[m], selected[m], strict=True))
                                     for m in METHODS["native"][:3]]), flush=True)
    return dict(rows=rows.tolist(), rank=ctx.rank, padding_max_abs=(exact-padded).abs().max().item(),
                bf16_same_sites_top1_changed=int((same.argmax(1) != exact.argmax(1)).sum()),
                bf16_threshold_sites_changed=sum(
                    a[0] != b[0] for a, b in zip(chosen["threshold"], selected["threshold"], strict=True)),
                bf16_selector_max_abs=(low_logits.cpu()-logits.cpu()).abs().max().item())


@torch.no_grad()
def smoke(model, images, ctx):
    """Exercise mixed sizes and the all-kept path before the full jobs."""
    images = images[:2].to(ctx.device)
    lengths = (1, 128, 129, 256, 257, 512, 513, 1369)
    with amp_autocast(ctx.device):
        prefix, _ = model.select(images)
        for k, cap in zip(lengths[::2], BUCKETS, strict=True):
            out = classify(model, images, prefix, [list(range(k)), list(range(cap))], cap)
            if not torch.isfinite(out).all():
                raise ValueError("Invalid masked logits")
    forced = policies(torch.full((2, 1369), -1000.), [0, 1], model)
    if any(x != ([0], True) for m in METHODS["native"] for x in forced[m]):
        raise ValueError("Empty selections did not recover deterministically")


def new_rows(methods):
    keys = ("predictions", "k", "capacity", "fallback", "selection_sha256")
    return dict(row_ids=[], labels=[], reference=[], policies={m: {k: [] for k in keys} for m in methods})


@torch.no_grad()
def extract(model, loader, methods, ctx, name, *, replay=False, warm=False,
            profile_label="lookthere_forward", selected_only=False):
    steps = 3 if warm else 8 if replay else len(loader)
    capture = XProfCapture(ctx.device, name, steps, start_step=3, active_steps=5,
                           enabled=None if replay and ctx.is_main else False)
    tracker, out = StepPerfTracker(ctx.device), new_rows(methods)
    dist.barrier()
    synchronize(ctx.device)
    start = time.perf_counter()
    with capture:
        for step, (images, labels, indices) in enumerate(islice(loader, steps)):
            tracker.start_step()
            with capture.step_context(step, label=profile_label):
                rows = indices[:, 0].tolist()
                out["row_ids"].extend(rows)
                out["labels"].extend([x.nonzero().flatten().tolist() for x in labels])
                images = images.to(ctx.device)
                with amp_autocast(ctx.device):
                    prefix, logits = model.select(images)
                # Keep PR #36 timings reproducible. Standalone policy timings should
                # build only the requested masks, including on the host.
                chosen = (policies(logits, rows, model, methods=methods) if selected_only
                          else policies(logits, rows, model))
                widths = capacities(chosen, methods, ctx)
                for method in methods:
                    sites, fallback = zip(*chosen[method], strict=True)
                    width = widths[method]
                    with amp_autocast(ctx.device):
                        scores = classify(model, images, prefix, sites, width)
                    record = out["policies"][method]
                    record["predictions"].extend(scores.argmax(1).tolist())
                    record["k"].extend(map(len, sites))
                    record["capacity"].extend([width] * len(rows))
                    record["fallback"].extend(fallback)
                    record["selection_sha256"].extend(
                        hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest() for ids in sites)
            tracker.end_step(step, len(rows))
            if step % 25 == 0:
                print(f"LookThere {step+1}/{steps}", flush=True)
    synchronize(ctx.device)
    if selected_only:
        tracker.stop()
    return out, time.perf_counter()-start, tracker, capture


@torch.no_grad()
def reference_predictions(path, dataset, indices, ctx):
    """Independent validation on a separate pass, outside the reported timings."""
    if fingerprint(path) != REFERENCE:
        raise ValueError("Unexpected torchvision reference")
    net = resnet18(weights=None)
    net.load_state_dict(load_state_dict_cpu(path), strict=True)
    net.eval().requires_grad_(False).to(ctx.device)
    dataset.transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    result = []
    for images, _, _ in DataLoader(dataset, sampler=indices, batch_size=BATCH, num_workers=4):
        logits = net(images.to(ctx.device)).cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite reference logits")
        result.extend(logits.argmax(1).tolist())
    return result


def combine(shards, methods, count=IMAGES, *, reference=True):
    """Strip only known sampler padding and check rank-order ownership."""
    merged = new_rows(methods)
    for rank, part in enumerate(shards):
        order = shard_indices(count, BATCH, rank, len(shards))
        if part["row_ids"] != order:
            raise ValueError("Image order or rank ownership changed")
        size = max(0, min(len(order), count-len(merged["row_ids"])))
        def append(dest, source, fields):
            for key in fields:
                if len(source[key]) != len(order):
                    raise ValueError("Incomplete rank output")
                dest[key].extend(source[key][:size])
        append(merged, part, ("row_ids", "labels", "reference") if reference else ("row_ids", "labels"))
        for name in methods:
            append(merged["policies"][name], part["policies"][name], merged["policies"][name])
    if merged["row_ids"] != list(range(count)):
        raise ValueError("Extra or missing HR records")
    if not reference:
        del merged['reference']
    return merged


def write(path, obj):
    with path.open("x") as fp:
        json.dump(obj, fp, allow_nan=False, sort_keys=True)
        fp.write("\n")


def save(output, cfg, timing, run):
    shards = [json.loads((output / f"rank-{i}.json").read_bytes()) for i in range(4)]
    data = combine([s["data"] for s in shards], cfg["methods"])
    hits = sum(p in y for p, y in zip(data["reference"], data["labels"], strict=True))
    timing["reference_top1_pct"] = 100 * hits / IMAGES
    if timing["reference_top1_pct"] <= 20:
        raise ValueError("Independent HR label sanity check failed")
    results = {m: summary(row, data["labels"]) for m, row in data["policies"].items()}
    rows, metrics = output / "per_image.json", output / "metrics.json"
    write(rows, data)
    active = is_wandb_active(run)
    write(metrics, dict(config=cfg, results=results, timing=timing, per_image_sha256=fingerprint(rows),
                        wandb_url=run.url if active else None, parity={"ranks": [s["parity"] for s in shards]}))
    if active:
        run.log({f"eval/{m}/{k}": v for m, row in results.items() for k, v in row.items()})
        run.log({f"timing/{k}": v for k, v in timing.items()})
        for path in (metrics, rows):
            run.save(str(path), base_path=str(output), policy="now")


def evaluate(args, ctx):
    if ctx.backend != "tpu_dist" or ctx.world_size != 4 or ctx.device.type != "tpu":
        raise ValueError("Use four TPU ranks")
    if get_amp_dtype(ctx.device) != torch.bfloat16:
        raise ValueError("LookThere requires BF16 autocast")
    torch.set_float32_matmul_precision("medium")
    seed_all(42, ctx.device)
    if fingerprint(args.audit) != AUDIT or fingerprint(args.reference) != REFERENCE:
        raise ValueError("Unexpected HR audit or reference SHA-256")
    report = json.loads(args.audit.read_bytes())
    dataset = ReviewedDataset("hr", None, args.audit, report)
    dataset.transform = transform()
    indices = shard_indices(IMAGES, BATCH, ctx.rank, ctx.world_size)
    loader = DataLoader(dataset, sampler=indices, batch_size=BATCH, num_workers=4, persistent_workers=True)
    model = load_model(args.checkpoint).to(ctx.device)
    images, _, rows = next(iter(loader))
    parity = parity_probe(model, images, rows[:, 0], ctx)
    if args.smoke:
        smoke(model, images, ctx)
        for role, methods in METHODS.items():
            extract(model, loader, methods, ctx, role, warm=True)
        del loader
        if len(reference_predictions(args.reference, dataset, indices[:BATCH], ctx)) != BATCH:
            raise ValueError("Missing reference predictions")
        print("LookThere smoke passed", parity, flush=True)
        return
    methods = METHODS[args.role]
    cfg = dict(role=args.role, device="tpu", world_size=ctx.world_size, images=IMAGES, methods=methods,
               seeds=[0, 1, 2], architecture="LookThere DINOv2-B/14 reg4", resolution=518, batch_per_chip=BATCH,
               workers=4, checkpoint_sha256=CHECKPOINT_SHA256, manifest_sha256=MANIFEST,
               labels_sha256=LABELS["hr"], reference_sha256=REFERENCE, profile_after_scoring=True)
    name = "lookthere-" + args.role
    if ctx.is_main:
        args.output.mkdir(exist_ok=False)
    dist.barrier()
    with init_wandb_run(name=name, job_type="lookthere", device=ctx.device, enabled=ctx.is_main,
                        config=cfg, tags=["lookthere", args.role, "hr"]) as run:
        _, warm, timer, _ = extract(model, loader, methods, ctx, name, warm=True)
        data, elapsed, tracker, _ = extract(model, loader, methods, ctx, name)
        timing = slowest(ctx, wall_seconds=elapsed, warmup_seconds=warm, first_batch_seconds=timer.step_ms[0]/1000)
        timing["images_per_second"] = IMAGES / timing["wall_seconds"]
        _, _, _, capture = extract(model, loader, methods, ctx, name, replay=True)
        del loader
        data["reference"] = reference_predictions(args.reference, dataset, indices, ctx)
        write(args.output / f"rank-{ctx.rank}.json", dict(data=data, parity=parity))
        dist.barrier()
        if ctx.is_main:
            save(args.output, cfg, timing, run)
            capture.log_to_wandb(run, perf_tracker=tracker, title=name)
    finish_distributed_run(ctx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--role", choices=METHODS)
    for source in ("checkpoint", "audit", "reference"):
        parser.add_argument("--" + source, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.smoke and not (args.role and args.output):
        parser.error("Full replay requires --role and --output")
    context = init_distributed()
    defer = False
    try:
        evaluate(args, context)
        torch.compiler.reset()
        gc.collect()
        synchronize(context.device)
        dist.barrier()
        synchronize(context.device)
        print(f"Completed LookThere cleanup rank={context.rank}", flush=True)
        defer = True
    finally:
        if not defer:
            cleanup_distributed()
