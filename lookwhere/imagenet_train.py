"""Single-host four-chip ImageNet training, recovery and disposable diagnostics."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from lookwhere.device_utils import (all_reduce_sum, cleanup_distributed, get_amp_dtype,
                                    init_distributed, seed_all, synchronize)
from lookwhere.imagenet_data import ImageNetDataset, validation_overlap
from lookwhere.imagenet_eval import evaluate
from lookwhere.imagenet_objective import DINO_SHA256, build_model, make_optimizers, schedule, update
from lookwhere.imagenet_recovery import restore, save
from lookwhere.imagenet_telemetry import Tracker
from tools.imagenet_schedule import workload
from tools.stage_imagenet import REVISION

PLAN = workload()
STEPS = PLAN["per_epoch"]["updates"]
WARM = PLAN["warm"]["updates"]
END = PLAN["total"]["updates"]
STARTS = [0] + [WARM + stage["start_update"] for stage in PLAN["rl"]["stages"]]
SEED = 42
SOURCE = "eb8ea48b8106fbf3c853af4ae18f85c0b936f21d4caf717b207b684d3d61029c"


class Padded(Dataset):
    def __init__(self, source):
        self.source = source

    def __getitem__(self, row):
        # The copied row is never scored. Every rank still sends a full tensor.
        return (*self.source[max(0, row)], row >= 0)

    def __len__(self):
        return len(self.source)


class Batches:
    """Slice the global order only after padding. Restart directly at the next update."""

    def __init__(self, source, ctx, batch, shuffle):
        self.source, self.ctx, self.batch, self.shuffle = source, ctx, batch, shuffle
        self.width = ctx.world_size * batch
        self.start = 0

    def __len__(self):
        return math.ceil(len(self.source) / self.width) - self.start

    def __iter__(self):
        n = len(self.source)
        if not 0 <= self.start < math.ceil(n / self.width):
            raise ValueError("Invalid first update")
        order = torch.full((math.ceil(n / self.width) * self.width,), -1, dtype=torch.long)
        if self.shuffle:
            rng = torch.Generator(device="cpu").manual_seed(SEED + self.source.epoch)
            torch.randperm(n, generator=rng, out=order[:n])
        else:
            torch.arange(n, out=order[:n])
        rows = order.view(-1, self.ctx.world_size, self.batch)[self.start:, self.ctx.rank]
        for batch in rows:
            yield batch.tolist()


def make_loader(root, split, ctx, workers):
    source = ImageNetDataset(root, split, seed=SEED)
    sampler = Batches(source, ctx, 16 if split == "train" else 8, split == "train")
    kwargs = dict(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2) if workers else {}
    return DataLoader(Padded(source), batch_sampler=sampler, num_workers=workers,
                      generator=torch.Generator().manual_seed(SEED), **kwargs)


def config(root, mode):
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (manifest["revision"] != REVISION or manifest["source_sha256"] != SOURCE
            or manifest["splits"]["train"]["sha256"] !=
            "fed3dbff016200c4d6a9a1f76469dfc90ea44322b8bb12136f9902a61738a245"
            or manifest["splits"]["val"]["sha256"] !=
            "d17756897a44bca8034bd6ddac3e03243698cfd5a187841683206a979bb3582e"):
        raise ValueError("Expected the verified ILSVRC snapshot")
    files = [ROOT / "lookwhere" / name for name in (
        "imagenet_train.py", "imagenet_data.py", "imagenet_objective.py", "imagenet_eval.py",
        "imagenet_recovery.py", "lookthere_model.py", "lookthere_grpo.py", "data/augment.py",
        "device_utils.py")]
    files.extend(ROOT / name for name in ("uv.lock", "tools/imagenet_schedule.py", "tools/pack_imagenet.py"))
    code = hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files)).hexdigest()
    return dict(mode=mode, device="tpu", world_size=4, seed=SEED, batch_per_rank=16, eval_per_rank=8,
                optimizer="AdamW", warmup_epochs=15, grpo_epochs=20, group_size=8,
                train_images=PLAN["train_images"], val_images=PLAN["val_images"],
                resolution=518, input_dtype="fp32", autocast="bf16", grids=[6, 18, 37],
                lambda_sparse=0.2, target_keep=0.1, lr_selector=2e-5, lr_extractor=5e-5,
                source_sha256=SOURCE, weights_sha256=DINO_SHA256, code_sha256=code,
                train_digest=manifest["splits"]["train"]["sha256"],
                val_digest=manifest["splits"]["val"]["sha256"])


def run_batch(model, opts, batch, ctx, step):
    images, labels, _, valid = batch
    stats = update(model, opts, images.to(ctx.device), labels.to(ctx.device),
                   valid.to(ctx.device), ctx, step, SEED)
    # A single collective also makes every rank observe any nonfinite result.
    names = sorted(stats)
    values = torch.stack([stats[key].float().reshape(()) for key in names])
    totals = all_reduce_sum(values).cpu()
    if not torch.isfinite(totals).all():
        raise FloatingPointError(f"Nonfinite training statistics at step {step}")
    return dict(zip(names, totals.tolist(), strict=True))


def phase(step):
    grid = schedule(step)["grid"]
    return f"grpo{grid}" if grid else "dense"


def print_main(ctx, message):
    if ctx.is_main:
        print(message, flush=True)


def diagnostics(mode, model, opts, train, val, ctx, tracker, out, cfg):
    """Start diagnostics with scratch optimizer state and never reuse it in the fit."""
    if mode == "smoke":
        # One full dense batch, four actual epoch tails and both evaluation paths.
        todo = [0, STEPS - 1, *[(step // STEPS + 1) * STEPS - 1 for step in STARTS[1:]]]
        for step in todo:
            train.batch_sampler.source.set_epoch(step // STEPS)
            train.batch_sampler.start = step % STEPS
            stats = run_batch(model, opts, next(iter(train)), ctx, step)
            print_main(ctx, dict(smoke=phase(step), step=step, **stats))
            if step in (0, todo[-1]):
                val.batch_sampler.start = 0 if step == 0 else math.ceil(len(val.dataset) / 32) - 1
                print_main(ctx, evaluate(model, val, ctx, dense=(step == 0), smoke=True))
        save(out, model, opts, step + 1, cfg, ctx)
        if restore(out, model, opts, cfg, ctx) != step + 1:
            raise RuntimeError("Smoke checkpoint did not restore")
    else:
        for start in STARTS:
            label = phase(start)
            print_main(ctx, f"Disposable XProf {label}")
            iterator = iter(train)
            tracker.profile(label, lambda i: run_batch(model, opts, next(iterator), ctx, start + i))
            dist.barrier()


def validation(model, val, ctx, completed, tracker, overlap):
    metric = evaluate(model, val, ctx, dense=completed <= WARM, seed=SEED, overlap=overlap)
    print_main(ctx, dict(validation_at=completed, **metric))
    tracker.log(completed, {"val/" + k: v for k, v in metric.items()})


def collectively(ctx, fn):
    """Surface host read or setup errors to all peers before accelerator work."""
    try:
        result = fn()
    except Exception as exc:
        failure = exc
    else:
        failure = None
    status = torch.tensor([int(failure is not None)], dtype=torch.float32, device=ctx.device)
    if all_reduce_sum(status).cpu().item():
        raise RuntimeError("ImageNet host operation failed on at least one rank") from failure
    return result


def train_fit(model, opts, train, val, ctx, tracker, out, cfg):
    overlap = collectively(ctx, lambda: validation_overlap(val.batch_sampler.source.root))
    if int(overlap.sum()) != 799:
        raise ValueError("Expected the verified 799 overlapping validation images")
    completed = restore(out, model, opts, cfg, ctx)
    print_main(ctx, f"Starting at {completed}/{END} updates")
    tracker.log(completed, {"train/starting_update": completed})
    if completed == 0:
        validation(model, val, ctx, 0, tracker, overlap)
    if completed in (WARM, END):
        tracker.log(completed, {"checkpoint/milestone": True})
    while completed < END:
        epoch, start = divmod(completed, STEPS)
        train.batch_sampler.source.set_epoch(epoch)
        train.batch_sampler.start = start
        dist.barrier()
        epoch_start = window = time.monotonic()
        count, sums = 0, {}
        iterator = collectively(ctx, lambda: iter(train))
        for _ in range(start, STEPS):
            batch = collectively(ctx, lambda: next(iterator))
            components = run_batch(model, opts, batch, ctx, completed)
            settings = schedule(completed)
            completed += 1
            epoch_end = completed % STEPS == 0
            count += PLAN["per_epoch"]["last_batch_valid"] if epoch_end else PLAN["global_batch"]
            for k, v in components.items():
                sums[k] = sums.get(k, 0.0) + v
            checkpoint = epoch_end or completed in STARTS or completed == 100 or completed % 2000 == 0
            if checkpoint or completed % 100 == 0 or completed in (1, 10):
                elapsed = time.monotonic() - window
                metrics = dict(settings, **{k: v / count for k, v in sums.items()},
                               phase=phase(completed - 1), epoch=epoch + 1,
                               images_per_second=count / elapsed, window_images=count)
                tracker.log(completed, {"train/" + k: v for k, v in metrics.items()})
                print_main(ctx, dict(completed=completed, **metrics))
                if epoch_end:
                    key = "partial_epoch_seconds" if start else "epoch_seconds"
                    tracker.log(completed, {"timing/" + key: time.monotonic() - epoch_start})
                    validation(model, val, ctx, completed, tracker, overlap)
                if checkpoint:
                    t = time.monotonic()
                    save(out, model, opts, completed, cfg, ctx)
                    receipt = {"checkpoint/seconds": time.monotonic() - t}
                    if completed in (WARM, END):
                        receipt["checkpoint/milestone"] = True
                    tracker.log(completed, receipt)
                    print_main(ctx, f"Committed checkpoint {completed}")
                count, sums = 0, {}
                window = time.monotonic()
        if completed != (epoch + 1) * STEPS:
            raise RuntimeError("Incomplete training epoch")


def execute(args, ctx):
    if (ctx.backend != "tpu_dist" or ctx.world_size != 4 or ctx.device.type != "tpu"
            or get_amp_dtype(ctx.device) != torch.bfloat16):
        raise RuntimeError("Expected a four-rank TPU job with BF16 autocast")
    seed_all(SEED, ctx.device)
    out = args.output
    cfg = collectively(ctx, lambda: config(args.data, args.mode))

    def prepare():
        if not ctx.is_main:
            return
        out.mkdir(parents=True, exist_ok=True)
        stamp = out / "config.json"
        if stamp.exists():
            if json.loads(stamp.read_bytes()) != cfg or args.mode != "train":
                raise ValueError("Output belongs to another study")
        else:
            stamp.write_text(json.dumps(cfg, sort_keys=True) + "\n")

    collectively(ctx, prepare)
    model = build_model(args.weights).to(ctx.device)
    opts = make_optimizers(model)
    train = make_loader(args.data, "train", ctx, 6 if args.mode == "train" else 0)
    val = make_loader(args.data, "val", ctx, 3 if args.mode == "train" else 0)
    tracker = Tracker(out, cfg, ctx, enabled=args.mode != "smoke")
    ok = False
    try:
        if args.mode == "train":
            train_fit(model, opts, train, val, ctx, tracker, out, cfg)
        else:
            diagnostics(args.mode, model, opts, train, val, ctx, tracker, out, cfg)
        ok = True
    finally:
        tracker.finish(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "profile", "train"), required=True)
    args = parser.parse_args()
    ctx = init_distributed()
    try:
        execute(args, ctx)
        torch.compiler.reset()
        gc.collect()
        synchronize(ctx.device)
        dist.barrier()
        synchronize(ctx.device)
        print(f"Completed ImageNet {args.mode} rank={ctx.rank}", flush=True)
    except BaseException:
        cleanup_distributed()
        raise


if __name__ == "__main__":
    main()
