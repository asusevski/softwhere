"""Replay two selector grids on the same held-out images with fixed epoch-two weights."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist

from device_utils import (
    all_reduce_sum, cleanup_distributed, init_distributed, load_state_dict_cpu, seed_all, synchronize,
)
from softwhere_experiment_utils import default_ade_root
from stage2_data import make_loaders
from stage2_model import Stage2Model
from stage2_probe import paired_forward
from stage2_recall import validation_loader
from stage2_train import PARTS, resolution_at
from stage2_transition_data import classification_rows, component_rows
from stage2_transition_stats import summarize
from transfer_eval import fingerprint
from wandb_xprof import (
    StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run, is_wandb_active,
    log_bar_comparison,
)

HERE = Path(__file__).resolve().parent


def replay_parser(description, *, nms=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", required=True, type=Path, help="Completed three-epoch arm directory")
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory")
    parser.add_argument("--root", type=Path, default=HERE.parent / "Open-TokenLearner/data/imagenette2-320")
    parser.add_argument("--ade-root", type=Path, default=default_ade_root())
    parser.add_argument("--checkpoint", type=Path, default=HERE / "lookwhere_dinov2.pt")
    parser.add_argument("--head", type=Path, default=HERE / "softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    if nms:
        parser.add_argument("--native-nms", action="store_true", help="Select ordered patches directly on device")
        parser.add_argument("--compile", action="store_true", help="Compile only the --native-nms selector")
    return parser


def parse_args(argv=None, *, parser=None):
    parser = parser or replay_parser(__doc__, nms=True)
    args = parser.parse_args(argv)
    if getattr(args, "compile", False) and not args.native_nms:
        parser.error("--compile requires --native-nms")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Need positive batch size and nonnegative workers")
    return args


def configure_nms(args, model, config):
    """Apply replay-only options after validating the original checkpoint and reference."""
    model.native_nms = args.native_nms
    model.compile_nms = args.compile
    if args.native_nms:
        config["native_nms"] = True
    if args.compile:
        config["compile"] = True
        return "-native-compiled"
    return "-native" if args.native_nms else ""


def load_weights(path, source, expected):
    """Use the saved boundary, never the final classifier or optimizer on device."""
    config = source["config"]
    required = dict(expected, epochs=3, grid=37, foveas=4, k=72, nms_distance=2)
    if config["arm"] not in ("fixed", "progressive") or any(config.get(k) != v for k, v in required.items()):
        raise ValueError("Incompatible Stage 2 schedule, data or initialization")
    state = load_state_dict_cpu(path)
    history = state["history"]
    if (state["config"] != config or len(history) != 2 or len(source["history"]) != 3
            or history != source["history"][:2] or set(state["weights"]) != set(PARTS)
            or any(row["epoch"] != i + 1 or row["resolution"] != resolution_at(config["arm"], i, 3)
                   for i, row in enumerate(history))):
        raise ValueError("Expected the matching epoch-two resume checkpoint")
    return state["weights"]


def check_replay(source, imagenette, ade):
    """Require the saved aggregate scores and identical per-image control counts."""
    for key in ("totals", "nms_hits"):
        if ade[key] != source["ade"][key]:
            raise ValueError(f"ADE control mismatch for {key}")
    count = sum(ade["totals"])
    right = imagenette["right37"]
    if not count or len(right) != source["config"]["val_count"]:
        raise ValueError("Incomplete replay")
    replay = dict(val_top1_pct=100 * sum(right) / len(right),
                  ade_small_recall_pct=100 * sum(ade["hits37"]) / count,
                  nms_small_recall_pct=100 * sum(ade["nms_hits"]) / count)
    for key, value in replay.items():
        saved = source["history"][1][key]
        if not math.isclose(saved, value, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"37x37 replay failed for {key}: expected {saved}, got {value}")


def pad_images(images, size):
    """Keep a static batch shape for the model, leaving row indices unpadded."""
    if len(images) == size:
        return images
    pad = images[-1:].expand(size - len(images), *images.shape[1:])
    return torch.cat((images, pad))


def _row_evidence(pending, ctx, n, classify):
    """Gather real rows after timing. A single rank contributes each image.

    IDs are small exact integers. Row hashes use little-endian int64 in
    selection order. Imagenette KL already lives in the main measurement.
    """
    keys = ("ids18", "ids37", "nms")
    extra = ("pred18", "pred37") if classify else ("kl18", "kl37")
    k = pending[0][1]["ids18"].shape[1]
    local = torch.zeros((n, 3 * k + 2), dtype=torch.float32)
    for rows, batch in pending:
        ids = [batch[key] for key in keys]
        values = torch.cat([*ids, *(batch[key][:, None] for key in extra)], dim=1)
        local[rows] = values[:len(rows)].float()
    gathered = all_reduce_sum(local.to(ctx.device)).cpu()
    if not ctx.is_main:
        return {}
    result = {}
    for key, column in zip(keys, gathered[:, :3 * k].split(k, dim=1), strict=True):
        ordered = column.numpy().astype("<i8")
        result[key + "_sha256"] = [hashlib.sha256(row.tobytes()).hexdigest() for row in ordered]
    for key, column in zip(extra, gathered[:, -2:].T, strict=True):
        result[key] = (column.long() if classify else column).tolist()
    return result


@torch.no_grad()
def measure(model, loader, ctx, *, classify, profile=None, tracker=None, transport=None, digest=None,
            evidence=None):
    """Return one row per true image in split order, with paired measurements."""
    n = len(loader.dataset)
    size = loader.batch_size
    stride = size * ctx.world_size
    local = None
    pending = []
    scope = profile.record_scope if profile else lambda name: nullcontext()
    synchronize(ctx.device)
    started = time.perf_counter()
    iterator = iter(loader)
    for step in range(len(loader)):
        if tracker:
            tracker.start_step()
        with profile.step_context(step, label="transition") if profile else nullcontext():
            with scope("transition_loader"):
                images, second, third = next(iterator)
                indices, targets = (third, second) if classify else (second, third)
                # Imagenette wraps at the distributed tail. ADE pads with blank rows.
                rows = step * stride + ctx.rank + torch.arange(len(indices)) * ctx.world_size
                rows = rows[rows < n]
                if not torch.equal(rows, torch.as_tensor(indices)[:len(rows)]):
                    raise ValueError("Expected unshuffled distributed validation order")
                images = pad_images(images, size)
            with scope("transition_transfer"):
                if transport is None:
                    images = images.to(ctx.device)
                else:
                    images = transport.normalize(transport.copy(images))
            with scope("transition_paired_forward"):
                batch = paired_forward(model, images, classify=classify)
            with scope("transition_rows"):
                if evidence is not None:
                    pending.append((rows, batch))
                if digest is not None:
                    # Only real rows participate. Hash ordered IDs, KL and predictions
                    # before reducing to hit counts, which can hide selection changes.
                    digest.update(rows.numpy().tobytes())
                    for key in sorted(batch):
                        digest.update(batch[key][:len(rows)].numpy().tobytes())
                if classify:
                    values = classification_rows({k: v[:len(indices)] for k, v in batch.items()}, targets)
                else:
                    values = component_rows(batch, targets)
                if local is None:
                    keys = tuple(sorted(values))
                    local = torch.zeros((n, 1 + len(keys)), dtype=torch.float32)
                local[rows, 0] += 1
                local[rows, 1:] = torch.tensor([values[k] for k in keys], dtype=torch.float32).T[:len(rows)]
        if tracker:
            tracker.end_step(step, min(stride, n - step * stride), force_sync=step + 1 == len(loader))

    if local is None:
        raise ValueError("Empty validation loader")
    gathered = all_reduce_sum(local.to(ctx.device)).cpu()
    seconds = time.perf_counter() - started
    if not (gathered[:, 0] == 1).all():
        raise ValueError("Incomplete or duplicated validation split")
    if evidence is not None:
        evidence.update(_row_evidence(pending, ctx, n, classify))
    return {key: (col if key in ("kl18", "kl37") else col.long()).tolist()
            for key, col in zip(keys, gathered[:, 1:].T, strict=True)}, seconds


def prepare_replay(args, ctx):
    source = json.loads((args.source / "metrics.json").read_text())
    previous = source["config"]
    seed, arm = previous["seed"], previous["arm"]
    seed_all(seed, ctx.device)
    _, val, info = make_loaders(args.root, rank=ctx.rank, world_size=ctx.world_size,
                                batch_size=args.batch_size, workers=args.workers, seed=seed,
                                pin_memory=ctx.device.type == "cuda")
    masks = validation_loader(ctx, args.ade_root, args.batch_size, args.workers)
    if masks.dataset.sha256 != source["ade"]["sha256"]:
        raise ValueError("ADE validation IDs differ from training-time evaluation")
    resume = args.source / "resume.pt"
    expected = dict(**info, checkpoint_sha256=fingerprint(args.checkpoint), head_sha256=fingerprint(args.head))
    weights = load_weights(resume, source, expected)
    model = Stage2Model(args.checkpoint, args.head, ctx.device, len(info["classes"]), k=previous["k"])
    for name in PARTS:
        getattr(model, name).load_state_dict(weights[name])
    del weights
    model.eval()
    config = dict(expected, seed=seed, arm=arm, epoch=2, grids=[18, 37], k=model.k,
                  foveas=previous["foveas"], nms_distance=previous["nms_distance"],
                  source_wandb_url=source.get("wandb_url"), resume_sha256=fingerprint(resume),
                  ade_sha256=masks.dataset.sha256, ade_count=len(masks.dataset),
                  batch_size=args.batch_size, workers=args.workers,
                  world_size=ctx.world_size, device=ctx.device.type)
    if ctx.is_main:
        args.output.mkdir(parents=True, exist_ok=False)
    if ctx.enabled:
        dist.barrier()
    return source, config, model, val, masks


def evaluate(args, ctx):
    source, config, model, val, masks = prepare_replay(args, ctx)
    seed, arm = config["seed"], config["arm"]
    suffix = configure_nms(args, model, config)
    name = f"transition-{arm}-seed{seed}{suffix}"
    with init_wandb_run(name=name, job_type="transition", device=ctx.device, config=config,
                        tags=["imagenette", "ade20k", arm], enabled=ctx.is_main) as run:
        tracker = StepPerfTracker(device=ctx.device, warmup_steps=3, sync_every=25)
        profile = XProfCapture(device=ctx.device, run_name=name, start_step=3, total_steps=len(val),
                               enabled=None if ctx.is_main and len(val) > 3 else False)
        if ctx.enabled:
            dist.barrier()
        with profile:
            imagenette, t1 = measure(model, val, ctx, classify=True, profile=profile, tracker=tracker)
        ade, t2 = measure(model, masks, ctx, classify=False)
        check_replay(source, imagenette, ade)
        if not ctx.is_main:
            return
        summary = summarize(imagenette, ade, seed=seed, k=model.k)
        timing = dict(imagenette_seconds=t1, ade_seconds=t2,
                      imagenette_images_per_second=len(val.dataset) / t1,
                      ade_images_per_second=len(masks.dataset) / t2)
        result = dict(config=config, history=source["history"][:2], timing=timing, summary=summary,
                      imagenette=imagenette, ade=ade, wandb_url=run.url if is_wandb_active(run) else None)
        if args.compile:
            result["nms_counters"] = model.compiled_nms.counters()
        save_replay(args.output, result, run, profile, tracker, name)


def save_replay(output, result, run, profile, tracker, name):
    summary, timing = result["summary"], result["timing"]
    path = output / "metrics.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path} {summary}", flush=True)
    flat = {f"timing/{key}": value for key, value in timing.items()}
    for key, value in summary.items():
        if isinstance(value, dict):
            flat.update({f"probe/{key}_{k}": v for k, v in value.items()})
        else:
            flat[f"probe/{key}"] = value
    profile.log_to_wandb(run, perf_tracker=tracker, title=name, extra_metrics=flat)
    if is_wandb_active(run):
        run.summary.update(flat)
        run.save(str(path), base_path=str(output), policy="now")
        for key, title, unit in (("kl", "Imagenette teacher KL", "Nats per image"),
                                 ("recall", "ADE small-component recall", "Recall (%)")):
            log_bar_comparison(run, chart_key=f"comparison/{key}", table_key=f"comparison/{key}_values",
                               title=title, ylabel=unit, labels=["18×18", "37×37"],
                               values=[summary[key]["at18"], summary[key]["at37"]],
                               out_path=output / f"{key}.png")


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
