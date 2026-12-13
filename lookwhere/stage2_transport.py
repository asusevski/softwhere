"""Benchmark host image transport using the frozen Stage 2 paired replay."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from device_utils import all_reduce_sum, cleanup_distributed, init_distributed, synchronize
from image_transport import ImageTransport, bf16_transform, byte_transform
from softwhere_experiment_utils import DEFAULT_HIGH_RES
from stage2_probe import paired_forward
from stage2_transition import (
    check_replay, measure, pad_images, parse_args as parse_replay, prepare_replay, replay_parser, save_replay,
)
from stage2_transition_stats import summarize
from wandb_xprof import (
    StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run, is_wandb_active,
)

WARMUP = 3
PROFILE_STEPS = 5


def align(ctx):
    synchronize(ctx.device)
    if ctx.enabled:
        dist.barrier()
        synchronize(ctx.device)


@torch.no_grad()
def warmup(model, loader, ctx, transport, classify):
    """Include iterator creation in first-batch time. Restart the loader for full timing."""
    align(ctx)
    start = time.perf_counter()
    iterator = iter(loader)
    for step in range(WARMUP):
        images = pad_images(next(iterator)[0], loader.batch_size)
        paired_forward(model, transport.normalize(transport.copy(images)), classify=classify)
        if step == 0:
            synchronize(ctx.device)
            cold = time.perf_counter() - start
            batch_bytes = images.nbytes
    return cold, batch_bytes


def gather_evidence(ctx, cold, elapsed, digest):
    # One writer per rank. FP32 represents every byte exactly on all three backends.
    data = torch.zeros(ctx.world_size, 34, dtype=torch.float32)
    data[ctx.rank] = torch.tensor([cold, elapsed, *digest.digest()], dtype=torch.float32)
    gathered = all_reduce_sum(data.to(ctx.device)).cpu()
    seconds = gathered[:, :2]
    if not torch.isfinite(seconds).all() or not (seconds > 0).all():
        raise ValueError("Missing or invalid rank timing")
    fingerprint = hashlib.sha256(gathered[:, 2:].byte().numpy().tobytes()).hexdigest()
    return float(seconds[:, 0].max()), seconds[:, 1].tolist(), fingerprint


def benchmark(model, val, masks, ctx, transport, batch_bytes):
    timing, rank_seconds, digests, datasets, evidence = {}, {}, {}, {}, {}
    for name, loader in (("imagenette", val), ("ade", masks)):
        classify = name == "imagenette"
        cold, size = warmup(model, loader, ctx, transport, classify)
        if size != batch_bytes:
            raise ValueError("Unexpected image payload size")
        align(ctx)
        digest = hashlib.sha256()
        evidence[name] = {}
        datasets[name], elapsed = measure(model, loader, ctx, classify=classify, transport=transport,
                                          digest=digest, evidence=evidence[name])
        first, ranks, digests[name] = gather_evidence(ctx, cold, elapsed, digest)
        rank_seconds[name] = ranks
        timing[f"{name}_first_batch_seconds"] = first
        timing[f"{name}_seconds"] = max(ranks)
        timing[f"{name}_images_per_second"] = len(loader.dataset) / max(ranks)
    timing["combined_images_per_second"] = (
        (len(val.dataset) + len(masks.dataset)) / (timing["imagenette_seconds"] + timing["ade_seconds"])
    )
    return dict(**datasets, timing=timing, rank_seconds=rank_seconds, digests=digests, evidence=evidence)


@torch.no_grad()
def diagnose(model, val, ctx, transport, name):
    """Synchronization is deliberate here. Never use this pass for the speed ratio."""
    steps = WARMUP + PROFILE_STEPS
    profile = XProfCapture(device=ctx.device, run_name=name, start_step=WARMUP,
                           total_steps=steps, active_steps=PROFILE_STEPS,
                           enabled=None if ctx.is_main else False)

    @contextmanager
    def scope(label):
        synchronize(ctx.device)
        with profile.record_scope(label):
            yield
            synchronize(ctx.device)

    align(ctx)
    tracker = StepPerfTracker(device=ctx.device, warmup_steps=WARMUP)
    with profile:
        iterator = iter(val)
        for step in range(steps):
            tracker.start_step()
            with profile.step_context(step, label="transport"):
                with scope("transport_loader"):
                    images = pad_images(next(iterator)[0], val.batch_size)
                with scope("transport_copy"):
                    images = transport.copy(images)
                with scope("transport_normalize"):
                    images = transport.normalize(images)
                paired_forward(model, images, classify=True, scope=scope)
            tracker.end_step(step, len(images) * ctx.world_size, force_sync=True)
    return profile, tracker


def check_measurements(source, ref, result, *, transport):
    """The original transition has correctness, not predicted classes or ordered IDs.

    Compare its rows directly. New trials also save predictions and per-row
    ordered ID hashes for exact comparison against a concurrent FP32 trial.
    """
    if transport not in ("fp32", "uint8", "bf16"):
        raise ValueError("Unknown transport mode")
    if transport != "bf16":
        check_replay(source, result["imagenette"], result["ade"])
    if result["ade"]["totals"] != ref["ade"]["totals"]:
        raise ValueError("ADE component totals differ from the original replay")
    changes = {}
    for split in ("imagenette", "ade"):
        actual, old = result[split], ref[split]
        if transport != "bf16" and actual != old:
            raise ValueError(f"{split} per-image measurements differ from the original replay")
        count = ref["config"]["val_count" if split == "imagenette" else "ade_count"]
        if actual.keys() != old.keys() or any(len(col) != count for col in (*actual.values(), *old.values())):
            raise ValueError(f"Incomplete {split} replay rows")
        changes[split] = {}
        for key, values in actual.items():
            deltas = [a - b for a, b in zip(values, old[key], strict=True)]
            changes[split][key] = dict(changed=sum(x != 0 for x in deltas), sum_delta=sum(deltas),
                                      max_abs_delta=max(map(abs, deltas)))
    return changes


def configure_transport(mode, ctx, val, masks):
    transport = ImageTransport(mode, ctx.device)
    transport.verify()
    if mode != "fp32":
        transform = byte_transform if mode == "uint8" else bf16_transform
        val.dataset.transform = transform()
        masks.dataset.transform = transform()
        masks.dataset.padding_dtype = transport.dtype
    return transport


def evaluate(args, ctx):
    source, config, model, val, masks = prepare_replay(args, ctx)
    ref = json.loads(args.reference.read_text())
    if config != ref["config"] or source["history"][:2] != ref["history"]:
        raise ValueError("Reference must match the source, device and batch settings")
    check_replay(source, ref["imagenette"], ref["ade"])
    if len(val) < WARMUP + PROFILE_STEPS or len(masks) < WARMUP:
        raise ValueError("Insufficient data for warmup and profiling")

    model.native_nms = args.native_nms
    transport = configure_transport(args.transport, ctx, val, masks)
    batch_bytes = args.batch_size * 3 * DEFAULT_HIGH_RES**2 * transport.dtype.itemsize
    config.update(transport=args.transport, repeat=args.repeat, batch_bytes=batch_bytes, warmup_steps=WARMUP)
    # Preserve the original FP32 and byte protocol configuration by default.
    if args.native_nms:
        config["native_nms"] = True
    suffix = "-native" if args.native_nms else ""
    name = f"transport-{args.transport}{suffix}-{args.repeat}"
    with init_wandb_run(name=name, job_type="transport", device=ctx.device, config=config,
                        tags=["imagenette", "ade20k", args.transport], enabled=ctx.is_main) as run:
        result = benchmark(model, val, masks, ctx, transport, batch_bytes)
        result["reference_drift"] = check_measurements(source, ref, result, transport=args.transport)
        profile, tracker = diagnose(model, val, ctx, transport, name)
        if ctx.is_main:
            summary = summarize(result["imagenette"], result["ade"], seed=config["seed"], k=model.k)
            result.update(config=config, history=source["history"][:2], summary=summary,
                          wandb_url=run.url if is_wandb_active(run) else None)
            save_replay(args.output, result, run, profile, tracker, name)
            print(json.dumps(result["timing"]), flush=True)


def parse_args(argv=None):
    parser = replay_parser(__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Original replay metrics.json")
    parser.add_argument("--transport", choices=("fp32", "uint8", "bf16"), required=True)
    parser.add_argument("--native-nms", action="store_true", help="Select ordered patches directly on device")
    parser.add_argument("--repeat", type=int, choices=(1, 2), required=True)
    return parse_replay(argv, parser=parser)


def main():
    args = parse_args()
    ctx = init_distributed()
    try:
        evaluate(args, ctx)
        finish_distributed_run(ctx)
    except BaseException:
        cleanup_distributed()
        raise
    if ctx.backend != "tpu_dist":
        cleanup_distributed()


if __name__ == "__main__":
    main()
