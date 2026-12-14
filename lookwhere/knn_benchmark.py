"""Paired CPU and accelerator kNN on exactly the same frozen transfer banks."""

import hashlib
import json
import math
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist

from device_utils import synchronize
from native_knn import NATIVE_BANK_CHUNK_SIZE as BANK_CHUNK
from native_knn import NATIVE_QUERY_CHUNK_SIZE as QUERY_CHUNK
from transfer_scores import score_transfer
from transfer_stats import paired_gain
from wandb_xprof import StepPerfTracker, XProfCapture


ORDER = ("cpu", "native", "native", "cpu")


def _diagnostic(device, name, queries):
    tracker = StepPerfTracker(device=device, warmup_steps=3)
    profile = XProfCapture(device, name, math.ceil(queries / QUERY_CHUNK),
                           start_step=3, active_steps=5)

    @contextmanager
    def step(i):
        tracker.start_step()
        with profile.step_context(i, label="knn"):
            with profile.record_scope("knn_search"):
                yield
        tracker.end_step(i, min(QUERY_CHUNK, queries - i * QUERY_CHUNK), force_sync=True)

    return profile, tracker, step


def _compare(key, features, labels, config, ctx, *, profile_name=None):
    """Time validated end-to-end scoring, including input and output copies."""
    task, split = config["task"], config["train_count"]
    records, rows, predictions = {}, {}, {}
    seconds = {mode: [] for mode in ("cpu", "native")}

    def score(mode, step=None):
        native = mode == "native"
        kwargs = (dict(device=ctx.device, query_chunk_size=QUERY_CHUNK,
                       bank_chunk_size=BANK_CHUNK, step_context=step) if native else {})
        counts, pred = {}, {}
        result = score_transfer(task, features, labels, split, per_image=counts,
                                predictions=pred, **kwargs)
        return result, counts, pred["labels"]

    # Warm both paths on the full bank. Every timing includes the same valid
    # queries and validation. Host comparisons and barriers are outside timing.
    for mode in seconds:
        records[mode], rows[mode], predictions[mode] = score(mode)
    queries = records["cpu"]["queries"]
    if any(p.shape != (queries,) for p in predictions.values()):
        raise ValueError("Mismatched kNN prediction lengths")
    for mode in ORDER:
        synchronize(ctx.device)
        if ctx.enabled:
            dist.barrier()
            synchronize(ctx.device)
        start = time.perf_counter()
        _, _, values = score(mode)
        synchronize(ctx.device)
        seconds[mode].append(time.perf_counter() - start)
        if not torch.equal(predictions[mode], values):
            raise RuntimeError(f"Repeated {mode} predictions differ on {key}")

    changed = predictions["cpu"] != predictions["native"]
    by_image = changed
    if task == "ade":
        valid = labels[split:] != -1
        placed = torch.zeros_like(valid)
        placed[valid] = changed
        by_image = placed.sum(1)
    records.update(cpu_seconds=seconds["cpu"], native_seconds=seconds["native"],
                   changed=int(changed.sum()), rank=ctx.rank,
                   speedup=sum(seconds["cpu"]) / sum(seconds["native"]),
                   **paired_gain(rows["cpu"], rows["native"], seed=config["seed"]))
    arrays = {"queries": rows["cpu"]["queries"].tolist(), "changed": by_image.long().tolist()}
    for mode in seconds:
        records[mode + "_sha256"] = hashlib.sha256(predictions[mode].long().numpy().tobytes()).hexdigest()
        arrays[mode] = rows[mode]["correct"].tolist()
    profile = tracker = None
    if profile_name is not None:
        profile, tracker, step = _diagnostic(ctx.device, profile_name, queries)
        with profile:
            _, _, observed = score("native", step)
        if not torch.equal(predictions["native"], observed):
            raise RuntimeError("kNN profiling changed predictions")
    return records, arrays, profile, tracker


def compare_banks(paths, features, config, ctx, name):
    """Assign complete policy banks to ranks. Never search independent image shards."""
    budget, = config["budgets"]
    keys = [f"{method}_k{budget}" for method in config["methods"]]
    # Place the learned head on rank zero for XProf.
    keys = keys[-1:] + keys[:-1]
    if len(keys) % ctx.world_size:
        raise ValueError("kNN comparison requires equal policy counts per rank")
    parts = ([torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in paths]
             if ctx.enabled else [features])

    def combine(field):
        return torch.cat([p[field] for p in parts])[:config["images"]]

    labels = combine("labels")
    scores, counts = {}, {}
    profile = tracker = None
    for key in keys[ctx.rank::ctx.world_size]:
        timed = _compare(key, combine(key), labels, config, ctx,
                         profile_name=name if key == keys[0] else None)
        scores[key], counts[key], capture, perf = timed
        if capture is not None:
            profile, tracker = capture, perf

    if ctx.enabled:
        outputs = [p.with_suffix(".json") for p in paths]
        outputs[ctx.rank].write_text(json.dumps([scores, counts], allow_nan=False))
        dist.barrier()
        if not ctx.is_main:
            return None, None, None, None
        scores, counts = {}, {}
        for rank, path in enumerate(outputs):
            result, rows = json.loads(path.read_bytes())
            if set(result) != set(keys[rank::ctx.world_size]) or result.keys() != rows.keys():
                raise ValueError(f"Invalid kNN comparison for rank {rank}")
            scores.update(result)
            counts.update(rows)
            path.unlink()
    return scores, counts, profile, tracker


def summary(scores):
    metrics = {}
    for key, record in scores.items():
        for field in ("speedup", "changed", "gain_pp", "ci_low_pp", "ci_high_pp"):
            metrics[f"knn/{key}/{field}"] = record[field]
        for mode in ("cpu", "native"):
            for field, value in record[mode].items():
                metrics[f"knn/{key}/{mode}_{field}"] = value
            times = record[mode + "_seconds"]
            metrics[f"knn/{key}/{mode}_seconds"] = sum(times) / len(times)
    return metrics
