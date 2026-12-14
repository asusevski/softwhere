"""Disposable four-rank ImageNet trials. Run one JSON spec per torchrun invocation."""

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookwhere import imagenet_objective as objective, lookthere_grpo as grpo
from lookwhere.device_utils import (all_reduce_sum, amp_autocast, cleanup_distributed, cpu_state_dict,
                                    get_amp_dtype, init_distributed, maybe_compile, seed_all, synchronize)
from lookwhere.imagenet_data import ImageNetDataset, _transform
from lookwhere.imagenet_partitions import rows_for
from lookwhere.imagenet_perf_log import Tracker41
from lookwhere.imagenet_recovery import _collective, restore
from lookwhere.imagenet_train import PLAN, STARTS, collectively, config
from tpu.rank_checkpoint import state_digest

_WORLD = 4
_FLUSH = 32
_START = dict(zip(("dense", "grpo6", "grpo18", "grpo37"), STARTS, strict=True))
_START_GRID = {name: objective.schedule(start)["grid"] for name, start in _START.items()}
_FEATURES = {"scheduled", "prefetch", "compile", "compile-step", "bf16", "defer", "pack"}
_HELD_OUT = {"tune": "tune", "verify": "confirm"}


def _features(spec):
    variant = spec["variant"]
    if variant == "reference":
        return frozenset()
    flags = frozenset(spec["features"] if variant == "combined" else [variant])
    if (not flags or flags - _FEATURES or {"compile", "compile-step"} <= flags
            or ("pack" in flags and spec["phase"] == "dense")):
        raise ValueError("Unsupported performance features")
    return flags


def _validate(spec):
    if (spec["phase"] not in _START or spec["seed"] != 42
            or spec["mode"] not in ("smoke", "screen", "confirm", "profile", "tune", "verify", "restore")
            or any(type(spec[k]) is not int or spec[k] < 0 for k in ("images", "batch", "offset", "warmup"))
            or not spec["batch"] or not spec["images"]):
        raise ValueError("Invalid ImageNet trial")
    for key in ("data", "weights", "output", "manifest"):
        if not Path(spec[key]).is_absolute():
            raise ValueError("Expected absolute trial paths")
    if spec["mode"] == "restore":
        recovery = Path(spec["recovery"])
        if (not recovery.is_absolute() or Path(spec["output"]).resolve().is_relative_to(recovery.resolve())
                or spec["batch"] != 16 or spec["phase"] != "dense"):
            raise ValueError("Expected a separate PR40 recovery copy and original dense batch")
    if spec["mode"] in _HELD_OUT and (
            spec["phase"] != "dense" or not math.isfinite(spec["lr"]) or spec["lr"] <= 0
            or not math.isfinite(spec["weight_decay"]) or spec["weight_decay"] < 0):
        raise ValueError("Expected dense trials with a finite learning rate and weight decay")
    if spec["mode"] == "profile" and (spec["warmup"] != 3 or spec["images"] != 5 * _WORLD * spec["batch"]):
        raise ValueError("Expected three warmup and five profile batches")
    return _features(spec)


def _plan(spec, i, start):
    plan = objective.schedule(start + i)
    if plan["grid"] != _START_GRID[spec["phase"]]:
        raise ValueError("Trial crosses a phase boundary")
    if spec["mode"] in _HELD_OUT:
        steps = math.ceil(spec["images"] / (_WORLD * spec["batch"]))
        plan.update(lr_extractor=objective._lr(i, steps, spec["lr"]), weight_decay=spec["weight_decay"])
    return plan


def _rows(spec, split):
    rows = rows_for(Path(spec["manifest"]), split)
    if spec.get("mode") == "restore" and split == "train":
        # Rehearse exactly the next original batch, never save this disposable update.
        state = json.loads((Path(spec["recovery"]) / "recovery/latest.json").read_bytes())
        n = PLAN["train_images"]
        begin = state["completed"] * PLAN["global_batch"]
        stop = begin + spec["images"]
        if not 0 < begin < stop <= min(n, 1_031_424):
            raise ValueError("Restore outside protected PR40 prefix")
        generator = torch.Generator(device="cpu").manual_seed(spec["seed"])
        rows = torch.randperm(n, generator=generator, device="cpu")[begin:stop].numpy()
    elif split == "train":
        begin = spec["offset"]
        rows = rows[begin:begin + spec["images"]]
        if len(rows) != spec["images"]:
            raise ValueError("Training window exceeds the available rows")
    if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu"
            or rows.min() < 0 or rows.max() >= PLAN["train_images"] or len(np.unique(rows)) != len(rows)):
        raise ValueError("Invalid partition rows")
    return np.ascontiguousarray(rows, dtype=np.int64)


def _slots(size, batch, rank):
    width = batch * _WORLD
    slots = np.arange(math.ceil(size / width) * width, dtype=np.int64)
    slots[size:] = -1
    return slots.reshape(-1, _WORLD, batch)[:, rank]


class _Subset(Dataset):
    def __init__(self, source, rows, bf16):
        self.source, self.rows, self.bf16 = source, rows, bf16

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, pos):
        image, label, row = self.source[int(self.rows[max(0, pos)])]
        return (image.bfloat16() if self.bf16 else image), label, row, pos >= 0


def _loader(spec, split, ctx, features):
    train = split == "train"
    # All three partitions index the training pack, including both held-out sets.
    source = ImageNetDataset(Path(spec["data"]), "train", seed=spec["seed"])
    if not train:
        source.transform = _transform("val")
    dataset = _Subset(source, _rows(spec, split), train and "bf16" in features)
    slots = _slots(len(dataset), spec["batch"] if train else 8, ctx.rank)
    workers = 0 if spec["mode"] in ("smoke", "restore") else (6 if train else 3)
    kwargs = dict(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2) if workers else {}
    loader = DataLoader(dataset, batch_sampler=slots.tolist(), num_workers=workers,
                        pin_memory=train and "prefetch" in features,
                        generator=torch.Generator().manual_seed(spec["seed"]), **kwargs)
    return loader, slots


def _fetch(iterator, rows, positions):
    images, labels, ids, valid = next(iterator)
    expected = positions >= 0
    if (not torch.equal(valid, torch.from_numpy(expected))
            or not torch.equal(ids[valid], torch.from_numpy(rows[positions[expected]]))
            or ((labels[valid] < 0) | (labels[valid] >= 1000)).any()):
        raise ValueError("ImageNet batch does not match scheduled rows")
    return images, labels, ids, valid


def _device_pack(keep, valid, ctx):
    """Only the eight maxima and valid count per rank cross to the host."""
    masks = (keep & valid[:, None, None]).transpose(0, 1)
    counts = masks.float().sum(-1)
    stats = torch.cat((counts[0].ne(0).float().sum().reshape(1), counts.amax(1)))
    owner = (torch.arange(ctx.world_size, device=keep.device) == ctx.rank).float()
    gathered = all_reduce_sum(owner[:, None] * stats[None, :]).cpu()
    total = int(gathered[:, 0].sum())
    if not total:
        raise ValueError("Empty global GRPO batch")
    peaks = gathered[:, 1:].amax(0).tolist()
    caps = [next(k for k in (256, 512, 1369) if k >= peak) for peak in peaks]
    sites = torch.arange(1369, device=keep.device, dtype=torch.float32)
    masks = masks | ((counts == 0).unsqueeze(-1) & (sites == 0))
    # Distinct exact FP32 keys put kept patches in ascending ID order.
    keys = torch.where(masks, 1369 - sites, -1 - sites)
    best = keys.topk(max(caps), dim=-1, sorted=True).values
    real = best > 0
    return (1369 - best).masked_fill(~real, 0).long(), real, caps, total


def _scheduled_dense(model, opts, images, labels, valid, ctx, total):
    """PR40 dense math with the globally scheduled denominator verified by _fetch."""
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    count = valid.float().sum()
    with amp_autocast(ctx.device):
        prefix = model.selector_prefix(images)
        cls = model.dense_cls(images, prefix)
        scores = model.extractor.head(cls).float()
    ce = F.cross_entropy(scores, labels.masked_fill(~valid, 0), reduction="none")
    norm = grpo._step_extractor(model.extractor, opts[1], ce, valid, total)
    return dict(loss=(ce.detach() * valid).sum(), keep=1369 * count,
                extractor_norm=norm * count, selector_norm=count.new_zeros(()))


@contextmanager
def _kernels(model, features, ctx, compiled):
    """Keep the original eight-draw objective and optimizer ordering in all variants."""
    original_pack = grpo._pack
    forwards = {}
    try:
        if "pack" in features:
            # Private to this single-trial torchrun worker, restored before eval.
            grpo._pack = _device_pack
        if "compile" in features:
            for name in ("selector_prefix", "dense_cls", "select_with_grad", "extract_cls"):
                forwards[name] = getattr(model, name)
                if name not in compiled:
                    compiled[name] = maybe_compile(forwards[name], ctx.device, True,
                                                   fullgraph=True, dynamic=False)
                setattr(model, name, compiled[name])
        yield
    finally:
        grpo._pack = original_pack
        for name, fn in forwards.items():
            setattr(model, name, fn)


def _runner(model, opts, spec, features, ctx, start):
    if not features and spec["mode"] not in _HELD_OUT:
        return lambda batch, i, count: objective.update(model, opts, *batch, ctx, start + i, spec["seed"])
    dense = spec["phase"] == "dense"
    levels = tuple(g for g in grpo._LEVELS if g <= _START_GRID[spec["phase"]])
    count = sum(g * g for g in levels)
    kernel = (_scheduled_dense if "scheduled" in features else objective._dense) if dense else grpo.step
    # Step compilation permits graph breaks around collective, backward and host packing.
    kernel = maybe_compile(kernel, ctx.device, "compile-step" in features, dynamic=False)

    def run(batch, i, valid_count):
        plan = _plan(spec, i, start)
        objective._configure(model, opts, plan)
        if dense:
            extra = (valid_count,) if "scheduled" in features else ()
            return kernel(model, opts, *batch, ctx, *extra)
        seed = (spec["seed"] * PLAN["total"]["updates"] + start + i) * ctx.world_size + ctx.rank
        rng = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.rand(spec["batch"], grpo._GROUP, count, generator=rng, device="cpu")
        return kernel(model, opts, *batch, noise, 0.2, ctx, levels=levels,
                      entropy_coeff=plan["entropy_coeff"])
    return run


def _stream(ctx):
    """Require pinned input, an independent stream and explicit lifetime tracking."""
    stream = None
    try:
        current = torch.accelerator.current_stream(ctx.device)
        stream = torch.Stream(device=ctx.device)
        if stream == current:
            raise RuntimeError("No separate stream")
        with stream:
            host = torch.zeros(1, pin_memory=True)
            if not host.is_pinned():
                raise RuntimeError("Unpinned input")
            x = host.to(ctx.device, non_blocking=True)
        current.wait_stream(stream)
        x.record_stream(current)
        synchronize(ctx.device)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        stream = None
    count = all_reduce_sum(torch.tensor([float(stream is not None)], device=ctx.device)).cpu().item()
    return stream if count == ctx.world_size else None


def _ship(host, device, stream):
    images, labels, _, valid = host
    if stream is None:
        return images.to(device).float(), labels.to(device), valid.to(device)
    with stream:
        return (images.to(device, non_blocking=True).float(), labels.to(device, non_blocking=True),
                valid.to(device, non_blocking=True))


def _batches(loader, slots, ctx, stream, timings, iterator):
    rows = loader.dataset.rows

    def enqueue(i):
        start = time.perf_counter()
        host = collectively(ctx, lambda: _fetch(iterator, rows, slots[i]))
        ready = time.perf_counter()
        batch = _ship(host, ctx.device, stream)
        timings["loader"] += ready - start
        timings["transfer"] += time.perf_counter() - ready
        return batch

    if stream is None:
        for i in range(len(slots)):
            yield enqueue(i)
    else:
        pending = enqueue(0)
        current = torch.accelerator.current_stream(ctx.device)
        for i in range(len(slots)):
            batch = pending
            current.wait_stream(stream)
            for tensor in batch:
                tensor.record_stream(current)
            if i + 1 < len(slots):
                pending = enqueue(i + 1)
            yield batch


def _digest(model, opts, ctx):
    def snapshot():
        state = cpu_state_dict({"model": model.state_dict(), "optimizers": tuple(o.state_dict() for o in opts)})
        return None, state_digest(state)
    return _collective(ctx, snapshot)[1]


def _totals(values):
    result = all_reduce_sum(values).cpu()
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite training statistics")
    return result


def _timing(ctx, timings, local_images, images):
    keys = list(timings)
    slots = torch.zeros(ctx.world_size, len(keys) + 1, dtype=torch.float32)
    slots[ctx.rank] = torch.tensor([*timings.values(), local_images])
    rows = all_reduce_sum(slots.to(ctx.device)).cpu().tolist()
    seconds = [row[keys.index("seconds")] for row in rows]
    counts = [int(row[-1]) for row in rows]
    if min(seconds) <= 0 or sum(counts) != images:
        raise ValueError("Invalid time or image count")
    wall = max(seconds)
    breakdown = dict(zip(keys, rows[seconds.index(wall)][:-1], strict=True))
    for rank, (n, t) in enumerate(zip(counts, seconds, strict=True)):
        breakdown[f"rank{rank}_images"] = n
        breakdown[f"rank{rank}_seconds"] = t
        breakdown[f"rank{rank}_ips"] = n / t
    return dict(seconds=wall, ips=images / wall, timings=breakdown)


def _measure(spec, loader, slots, run, ctx, stream, features, tracker):
    """Synchronized wall time. Subintervals measure host wait/dispatch, not chip utilization."""
    times = dict(loader=0., transfer=0., update=0., metrics=0.)
    width = spec["batch"] * ctx.world_size
    names, history, pending = None, [], []
    synchronize(ctx.device)
    dist.barrier()
    synchronize(ctx.device)
    started_unix = time.time()
    start = time.perf_counter()
    # Include iterator reset and initial worker prefetch even for ten-step screens.
    iterator = collectively(ctx, lambda: iter(loader))
    batches = _batches(loader, slots, ctx, stream, times, iterator)
    times["loader"] += time.perf_counter() - start
    for i in range(len(slots)):
        with tracker.step(i):
            batch = next(batches)
            ready = time.perf_counter()
            count = min(width, spec["images"] - i * width)
            stats = run(batch, i, count)
            end = time.perf_counter()
            times["update"] += end - ready
            if names is None:
                names = sorted(stats)
            values = torch.stack([stats[k].float().reshape(()) for k in names])
            if "defer" in features:
                pending.append(values)
                if len(pending) == _FLUSH or i + 1 == len(slots):
                    history.extend(_totals(torch.stack(pending)).unbind())
                    pending.clear()
            else:
                history.append(_totals(values))
            times["metrics"] += time.perf_counter() - end
    end = time.perf_counter()
    synchronize(ctx.device)
    times["sync"] = time.perf_counter() - end
    times["seconds"] = time.perf_counter() - start
    result = _timing(ctx, times, int((slots >= 0).sum()), spec["images"])
    result["started_unix"] = started_unix
    totals = torch.zeros(len(names), dtype=torch.double)
    for i, values in enumerate(history):
        count = min(width, spec["images"] - i * width)
        totals += values.double()
        metrics = {"train/" + k: v / count for k, v in zip(names, values.tolist(), strict=True)}
        tracker.log(i + 1, dict(metrics, valid=count))
    result.update(zip(names, (totals / spec["images"]).tolist(), strict=True))
    return result


def _outside_timer(spec, loader, slots, run, ctx, stream, steps):
    """Warmup, parity replay or the separate allocator probe, never a timed update."""
    width = spec["batch"] * ctx.world_size
    for step in range(steps):
        i = step % len(slots)
        if i == 0:
            iterator = collectively(ctx, lambda: iter(loader))
            batches = _batches(loader, slots, ctx, stream, dict(loader=0., transfer=0.), iterator)
        stats = run(next(batches), i, min(width, spec["images"] - i * width))
        _totals(torch.stack([stats[k].float().reshape(()) for k in sorted(stats)]))
    synchronize(ctx.device)


@torch.no_grad()
def _evaluate(spec, model, train_rows, ctx):
    """Dense held-out scoring in sealed row order with ordinary FP32 input transport."""
    loader, slots = collectively(ctx, lambda: _loader(spec, _HELD_OUT[spec["mode"]], ctx, ()))
    rows = loader.dataset.rows
    if np.intersect1d(train_rows, rows).size:
        raise ValueError("Held-out rows overlap trial inputs")
    records = torch.zeros(len(rows), 4, dtype=torch.float32)
    model.eval()
    iterator = collectively(ctx, lambda: iter(loader))
    for positions in slots:
        images, labels, _, valid = collectively(ctx, lambda: _fetch(iterator, rows, positions))
        images = images.to(ctx.device)
        with amp_autocast(ctx.device):
            prefix = model.selector_prefix(images)
            scores = model.extractor.head(model.dense_cls(images, prefix)).float()
        scores, target = scores.cpu()[valid], labels[valid]
        top = scores.argsort(dim=1, descending=True, stable=True)[:, :5]
        hits = top.eq(target[:, None])
        ce = F.cross_entropy(scores, target, reduction="none")
        values = torch.stack((torch.ones_like(ce), hits[:, 0], hits.any(1), ce), dim=1)
        records.index_add_(0, torch.from_numpy(positions[positions >= 0]), values)
    records = all_reduce_sum(records.to(ctx.device)).cpu()
    if not torch.isfinite(records).all() or not records[:, 0].eq(1).all():
        raise ValueError("Invalid or incomplete held-out predictions")

    def save():
        if ctx.is_main:
            path = Path(spec["output"]) / "predictions.npz"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, rows=rows, correct=records[:, 1].bool().numpy(),
                                    ce=records[:, 3].numpy())

    collectively(ctx, save)
    _, top1, top5, ce = records.double().mean(0).tolist()
    return dict(top1_pct=100 * top1, top5_pct=100 * top5, ce=ce)


def _prepare(spec, ctx):
    cfg = config(Path(spec["data"]), "train")
    if spec["mode"] == "restore":
        saved = Path(spec["recovery"]) / "config.json"
        # restore() also verifies the complete PR40 config against the committed protocol.
        if saved.exists() and json.loads(saved.read_bytes()) != cfg:
            raise ValueError("PR40 recovery configuration mismatch")
    if ctx.is_main:
        output = Path(spec["output"])
        output.mkdir(parents=True, exist_ok=True)
        if any((output / name).exists() for name in ("result.json", "predictions.npz")):
            raise FileExistsError("Trial output already contains evidence")
    return cfg


def execute(spec, ctx):
    if (ctx.backend != "tpu_dist" or ctx.world_size != _WORLD or ctx.device.type != "tpu"
            or get_amp_dtype(ctx.device) != torch.bfloat16):
        raise RuntimeError("Expected a four-rank TPU job with BF16 autocast")
    features = _validate(spec)
    cfg = collectively(ctx, lambda: _prepare(spec, ctx))
    seed_all(spec["seed"], ctx.device)
    tracker = Tracker41(spec, ctx)
    result = {k: spec[k] for k in ("phase", "variant", "batch", "pair", "arm", "mode", "images")}
    stream = _stream(ctx) if "prefetch" in features else None
    if "prefetch" in features and stream is None:
        return tracker.finish(dict(result, status="skipped_prefetch"))

    loader, slots = collectively(ctx, lambda: _loader(spec, "train", ctx, features))
    model = collectively(ctx, lambda: objective.build_model(Path(spec["weights"])))
    initial = cpu_state_dict(model)
    model.to(ctx.device)
    opts = objective.make_optimizers(model)
    recovery = Path(spec["recovery"]) if spec["mode"] == "restore" else None

    def reset():
        # Retain module identities for compiled callables, discard all warmup moments.
        seed_all(spec["seed"], ctx.device)
        model.zero_grad(set_to_none=True)
        for opt in opts:
            opt.state.clear()
        if recovery:
            completed = restore(recovery, model, opts, cfg, ctx)
            if completed == 0:
                raise ValueError("Missing committed PR40 recovery")
            return completed
        model.load_state_dict(initial, strict=True)
        return _START[spec["phase"]]

    start = reset() if recovery else _START[spec["phase"]]
    _plan(spec, len(slots) - 1, start)
    run = _runner(model, opts, spec, features, ctx, start)
    compiled = {}
    with _kernels(model, features, ctx, compiled):
        warmup = time.perf_counter()
        if spec["warmup"]:
            _outside_timer(spec, loader, slots, run, ctx, stream, spec["warmup"])
            if reset() != start:
                raise ValueError("Recovery changed during warmup")
        synchronize(ctx.device)
        warmup = time.perf_counter() - warmup
        tracker.start()
        result.update(_measure(spec, loader, slots, run, ctx, stream, features, tracker))

    result["timings"]["warmup"] = warmup
    result.update(digest=_digest(model, opts, ctx), updates=len(slots), start_update=start)
    if spec["mode"] in ("smoke", "restore"):
        if reset() != start:
            raise ValueError("Recovery changed during replay")
        reference = _runner(model, opts, spec, frozenset(), ctx, start)
        _outside_timer(spec, loader, slots, reference, ctx, None, len(slots))
        if _digest(model, opts, ctx) != result["digest"]:
            raise ValueError("PR40 model or optimizer replay mismatch")
        result["replay_verified"] = 1
    if spec["mode"] in _HELD_OUT:
        validation = time.perf_counter()
        result.update(_evaluate(spec, model, loader.dataset.rows, ctx))
        result["timings"]["validation"] = time.perf_counter() - validation

    # Tracker requests one additional disposable update only when counters are
    # unavailable. The measured digest, scores and private predictions are sealed.
    def probe(_):
        with _kernels(model, features, ctx, compiled):
            _outside_timer(spec, loader, slots, run, ctx, stream, 1)

    tracker.probe(probe)
    return tracker.finish(dict(result, status="ok"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    spec = json.loads(parser.parse_args().spec.read_bytes())
    ctx = init_distributed()
    try:
        execute(spec, ctx)
        torch.compiler.reset()
        gc.collect()
        synchronize(ctx.device)
        dist.barrier()
        synchronize(ctx.device)
        print(f"Completed ImageNet trial rank={ctx.rank}", flush=True)
    except BaseException:
        cleanup_distributed()
        raise


if __name__ == "__main__":
    main()
