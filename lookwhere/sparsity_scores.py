"""Single-host full-bank scoring and timing for the paired sparsity study."""

import hashlib
import json
import time

import torch
import torch.distributed as dist

from device_utils import all_reduce_sum, synchronize
from transfer_scores import score_transfer


SPARSITY_SOURCES = ("f42", "b42", "b43", "f43")
COVERAGE_SOURCES = ("f42", "c42", "c43", "f43")
TASK_GRADIENT_SOURCES = ("f42", "t42", "t43", "f43")
QUOTA_SOURCES = COVERAGE_SOURCES + ("q42", "s42", "s43", "q43")


def study_sources(*, coverage=False, quota=False, task_gradient=False):
    if sum((coverage, quota, task_gradient)) > 1:
        raise ValueError("Choose a single transfer study")
    if task_gradient:
        return TASK_GRADIENT_SOURCES
    if quota:
        return QUOTA_SOURCES
    return COVERAGE_SOURCES if coverage else SPARSITY_SOURCES


def validate_split(task, images, train_count):
    expected = {"hr": (5000, 0), "ade": (22210, 20210)}
    if expected.get(task) != (images, train_count):
        raise ValueError(f"Incomplete sparsity split for {task}: {images} images including {train_count} train")


def validate_sources(sources, *, coverage=False, quota=False, task_gradient=False):
    """Keep coverage-trained heads and changes of transport out of control arms."""
    expected = study_sources(coverage=coverage, quota=quota, task_gradient=task_gradient)
    if set(sources) != set(expected):
        raise ValueError(f"Expected Stage 2 sources: {expected}")
    for name, provenance in sources.items():
        assignment = {"q": "rank", "s": "spatial"}.get(name[0])
        weight = 0.1 if name.startswith("c") or assignment else 0.0
        if (provenance["arm"] != "fixed" or provenance["seed"] != int(name[1:])
                or "lambda_cls" in provenance or "lambda_pat" in provenance
                or provenance["foveas"] != 4 or provenance["nms_distance"] != 2
                or provenance.get("stop_task_gradient", False) is not name.startswith("t")
                or provenance["map_weight"] != 1
                or provenance.get("coverage_assignment") != assignment
                or provenance.get("coverage_weight", 0) != weight
                or provenance.get("coverage_temperature") != (0.25 if weight else None)
                or provenance.get("transport") != ("bf16" if name.startswith("b") else "fp32")):
            raise ValueError(f"Unexpected training provenance for {name}")


def slowest(ctx, **measurements):
    """Close all timed windows before reducing one row of seconds per rank."""
    times = torch.zeros(ctx.world_size, len(measurements))
    times[ctx.rank] = torch.tensor(list(measurements.values()))
    times = all_reduce_sum(times.to(ctx.device)).cpu()
    if not torch.isfinite(times).all() or not (times > 0).all():
        raise ValueError("Missing or invalid transfer timing")
    return dict(zip(measurements, times.amax(0).tolist(), strict=True))


def _score(features, labels, config, device):
    counts, predicted = {}, {}
    split = config["train_count"]
    synchronize(device)
    start = time.perf_counter()
    scores = score_transfer(
        config["task"], features, labels, split, per_image=counts, predictions=predicted,
        device=device, deterministic=True, query_chunk_size=config["query_chunk_size"],
        bank_chunk_size=config["bank_chunk_size"],
    )
    synchronize(device)
    scores["knn_seconds"] = time.perf_counter() - start
    rows = {k: v.tolist() for k, v in counts.items()}
    rows["labels"] = predicted["labels"].tolist()
    if config["task"] == "ade":
        rows["targets"] = labels[split:].tolist()
    rows["bank_sha256"] = hashlib.sha256(features.contiguous().numpy()).hexdigest()
    rows["labels_sha256"] = hashlib.sha256(labels.contiguous().numpy()).hexdigest()
    return scores, rows


def _reference(features, labels, config, scores, rows):
    """Assess numerical sensitivity on the same bank after all accelerator timing."""
    counts, predicted = {}, {}
    control = score_transfer(
        config["task"], features, labels, config["train_count"], per_image=counts,
        predictions=predicted, device="cpu", deterministic=True,
        query_chunk_size=config["query_chunk_size"], bank_chunk_size=config["bank_chunk_size"],
    )
    if counts["queries"].tolist() != rows["queries"]:
        raise ValueError("CPU and accelerator query sets differ")
    rows.update(cpu_labels=predicted["labels"].tolist(), cpu_correct=counts["correct"].tolist())
    scores.update(cpu_top1_pct=control["top1_pct"], cpu_correct=control["correct"],
                  cpu_changed=sum(x != y for x, y in zip(rows["cpu_labels"], rows["labels"], strict=True)))
    if config["task"] == "ade":
        scores["cpu_sample_miou_pct"] = control["sample_miou_pct"]


def score_policies(paths, features, config, ctx):
    """Assign whole policies to chips. Drop global sampler padding before forming banks."""
    keys = [f"{name}_k{budget}" for budget in config["budgets"] for name in config["methods"]]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected distinct nonempty scoring policies")
    parts = ([torch.load(p, weights_only=True, mmap=True, map_location="cpu") for p in paths]
             if ctx.enabled else [features])

    def combine(key):
        return torch.cat([p[key] for p in parts])[:config["images"]]

    labels = combine("labels")
    scores, rows = {}, {}
    started = time.perf_counter()
    for key in keys[ctx.rank::ctx.world_size]:
        scores[key], rows[key] = _score(combine(key), labels, config, ctx.device)
    # This collective ensures that no CPU control overlaps any timed TPU scoring.
    elapsed = slowest(ctx, scoring_seconds=time.perf_counter() - started)
    for key in scores:
        _reference(combine(key), labels, config, scores[key], rows[key])
    if not ctx.enabled:
        return scores, rows, elapsed
    outputs = [p.with_suffix(".json") for p in paths]
    with outputs[ctx.rank].open("x") as f:
        json.dump((scores, rows), f, allow_nan=False)
    dist.barrier()
    if not ctx.is_main:
        return None, None, elapsed
    merged, images = {}, {}
    for rank, path in enumerate(outputs):
        result, counts = json.loads(path.read_bytes())
        if set(result) != set(keys[rank::ctx.world_size]) or result.keys() != counts.keys():
            raise ValueError(f"Invalid policies for rank {rank}")
        merged.update(result)
        images.update(counts)
        path.unlink()
    if len({item["labels_sha256"] for item in images.values()}) != 1:
        raise ValueError("Inconsistent target order across chips")
    return {k: merged[k] for k in keys}, {k: images[k] for k in keys}, elapsed


def merge_spatial(scores, rows, spatial):
    """Pool statistics separately. Transfer samples and component masks need not share row order."""
    measures, observations = spatial
    if not scores.keys() == rows.keys() == measures.keys() == observations.keys():
        raise ValueError("Spatial and transfer policies differ")
    for key in scores:
        if (len(rows[key]["queries"]) != measures[key]["spatial_images"]
                or len(rows[key]["queries"]) != len(observations[key]["spatial_hits"])):
            raise ValueError("Spatial and transfer split sizes differ")
        scores[key].update(measures[key])
        rows[key].update(observations[key])
