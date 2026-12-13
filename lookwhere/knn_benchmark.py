"""Paired CPU and accelerator kNN on exactly the same frozen transfer banks."""

import hashlib
import json
import math
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn.functional as F

from device_utils import synchronize
from native_knn import NATIVE_BANK_CHUNK_SIZE as BANK_CHUNK
from native_knn import NATIVE_QUERY_CHUNK_SIZE as QUERY_CHUNK
from transfer_scores import score_transfer
from transfer_stats import paired_gain, paired_miou
from wandb_xprof import StepPerfTracker, XProfCapture


ORDER = ("cpu", "native", "native", "cpu")


def _diagnostic(device, name, queries, chunk):
    steps = math.ceil(queries / chunk)
    # The full warmup and timed ABBA passes already ran. At 1024 queries
    # per chunk HR has exactly five chunks, so trace all five.
    start = min(3, max(0, steps - 5))
    tracker = StepPerfTracker(device=device, warmup_steps=start)
    profile = XProfCapture(device, name, steps, start_step=start, active_steps=5)

    @contextmanager
    def step(i):
        tracker.start_step()
        with profile.step_context(i, label="knn"):
            with profile.record_scope("knn_search"):
                yield
        tracker.end_step(i, min(chunk, queries - i * chunk), force_sync=True)

    return profile, tracker, step


def _oracle(features, labels, split, changed):
    """Resolve only disputed queries on the host in FP64, outside timed scoring."""
    hr = labels.ndim == 2 and labels.dtype == torch.bool
    if hr:
        bank = queries = features
    else:
        bank = features[:split].flatten(0, 1)
        queries = features[split:][labels[split:] != -1]
    bank = F.normalize(bank.double(), dim=1)
    evidence = []
    for indices in changed.split(16):
        scores = F.normalize(queries[indices].double(), dim=1) @ bank.T
        if hr:
            scores[torch.arange(len(indices)), indices] = -torch.inf
        else:
            scores[:, labels[:split].flatten() == -1] = -torch.inf
        k = 3 if hr else 20
        ids = scores.argsort(dim=1, descending=True, stable=True)[:, :k]
        if hr:
            votes = labels[ids].sum(dim=1)
        else:
            votes = F.one_hot(labels[:split].flatten()[ids], 150).sum(dim=1)
        evidence.extend(votes.argmax(1).tolist())
    return evidence


def _compare(key, features, labels, config, ctx, *, profile_name=None):
    """Time validated end-to-end scoring, including input and output copies."""
    task, split = config["task"], config["train_count"]
    deterministic = config.get("deterministic_knn", False)
    chunk = config.get("query_chunk_size", QUERY_CHUNK)
    records, rows, predictions = {}, {}, {}
    seconds = {mode: [] for mode in ("cpu", "native")}

    def score(mode, step=None, diagnostics=None):
        native = mode == "native"
        kwargs = {}
        if native or deterministic:
            kwargs.update(device=ctx.device if native else "cpu", query_chunk_size=chunk,
                          bank_chunk_size=config.get("bank_chunk_size", BANK_CHUNK), step_context=step)
        if deterministic:
            kwargs.update(deterministic=True, diagnostics=diagnostics)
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
                   **paired_gain(rows["cpu"], rows["native"], seed=config["seed"],
                                 draws=config.get("bootstrap_draws")))
    arrays = {"queries": rows["cpu"]["queries"].tolist(), "changed": by_image.long().tolist()}
    for mode in seconds:
        records[mode + "_sha256"] = hashlib.sha256(predictions[mode].long().numpy().tobytes()).hexdigest()
        arrays[mode] = rows[mode]["correct"].tolist()
    profile = tracker = None
    if profile_name is not None:
        profile, tracker, step = _diagnostic(ctx.device, profile_name, queries, chunk)
        with profile:
            _, _, observed = score("native", step)
        if not torch.equal(predictions["native"], observed):
            raise RuntimeError("kNN profiling changed predictions")
    if deterministic:
        # Store query-level evidence as well as hit counts. Different labels
        # can both be correct on HR, or both wrong on either split.
        records["bank_sha256"] = hashlib.sha256(features.contiguous().numpy()).hexdigest()
        records["labels_sha256"] = hashlib.sha256(labels.contiguous().numpy()).hexdigest()
        for mode in seconds:
            arrays[mode + "_labels"] = predictions[mode].tolist()
        if task == "ade":
            arrays["targets"] = labels[split:].tolist()
            records["miou"] = paired_miou(predictions["cpu"], predictions["native"], labels[split:],
                                          seed=config["seed"], draws=config["bootstrap_draws"])
        disputed = changed.nonzero().flatten()
        if len(disputed):
            evidence = {"queries": disputed.tolist(),
                        "fp64_labels": _oracle(features, labels, split, disputed)}
            for mode in seconds:
                neighbors = {}
                _, _, replay = score(mode, diagnostics=neighbors)
                if not torch.equal(replay, predictions[mode]):
                    raise RuntimeError(f"Neighbor diagnostics changed {mode} predictions")
                evidence[mode] = {field: value[disputed].tolist() for field, value in neighbors.items()}
            arrays["disputes"] = evidence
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
        for field, value in record.get("miou", {}).items():
            metrics[f"knn/{key}/miou_{field}"] = value
        for field in ("speedup", "changed", "gain_pp", "ci_low_pp", "ci_high_pp"):
            metrics[f"knn/{key}/{field}"] = record[field]
        for mode in ("cpu", "native"):
            for field, value in record[mode].items():
                metrics[f"knn/{key}/{mode}_{field}"] = value
            times = record[mode + "_seconds"]
            metrics[f"knn/{key}/{mode}_seconds"] = sum(times) / len(times)
    return metrics
