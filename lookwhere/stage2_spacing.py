"""Frozen final Stage 2 checkpoints at matched student and teacher NMS distances."""

from contextlib import contextmanager, nullcontext
import hashlib
import json
import time

import torch

from device_utils import (
    all_reduce_sum, amp_autocast, cleanup_distributed, init_distributed, load_state_dict_cpu,
    seed_all, synchronize,
)
from patch_selection import select_per_map_nms_batched
from stage2_data import make_loaders
from stage2_model import Stage2Model, _GRID, _keep_gate
from stage2_recall import validation_loader
from stage2_train import PARTS
from stage2_transition import pad_images, parse_args as parse_replay, replay_parser
from stage2_transport import align
from transfer_eval import fingerprint
from wandb_xprof import (
    StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run, is_wandb_active,
)

DISTANCES = (1, 2, 3)
POLICIES = ("student", "teacher")
BUDGET = 72
CROWDED = 6
WARMUP = 3
PROFILE_STEPS = 5


def parse_args(argv=None):
    return parse_replay(argv, parser=replay_parser(__doc__))


@torch.no_grad()
def spacing_forward(model, images, *, classify, scope=nullcontext):
    """Share one FP32 token pass across six selections.

    Teacher top-1 is conditional on this arm's trained extractor and classifier.
    Both policies use the same prefix and the original all-ones forward gate.
    """
    if model.training or not len(images) or model.k != BUDGET:
        raise ValueError("Expected an eval model, nonempty batch and 72 patches")
    device = images.device
    with scope("spacing_selector"), torch.autocast(device.type, enabled=False):
        teacher = model.selector(images.float(), fp32_resize=True)
        mlp = teacher["selector_map"]
        maps = model.maps(teacher["patch_tokens"], _GRID)
        if (mlp.shape != (len(images), _GRID**2) or maps.shape != (len(images), 4, _GRID**2)
                or mlp.dtype != torch.float32 or maps.dtype != torch.float32):
            raise ValueError("Expected one teacher map and four FP32 student maps on the 37 grid")
        host = torch.cat((maps, mlp[:, None]), dim=1).cpu()
        if not torch.isfinite(host).all():
            raise ValueError("Nonfinite spacing scores")
        scores = maps.amax(1) if classify else None

    ids, predictions = {}, {}
    with scope("spacing_nms"):
        for policy, ranks in zip(POLICIES, (host[:, :4], host[:, 4:]), strict=True):
            for distance in DISTANCES:
                ids[f"{policy}_d{distance}"] = select_per_map_nms_batched(
                    ranks, model.k, _GRID, min_dist=distance,
                )
    if classify:
        for policy, values in (("student", scores), ("teacher", mlp)):
            for distance in DISTANCES:
                key = f"{policy}_d{distance}"
                with scope(f"spacing_extractor_{key}"):
                    selected = ids[key].to(device)
                    gate = _keep_gate(values, selected)
                    with amp_autocast(device):
                        cls = model.extractor(images, teacher["prefix_tokens"], selected,
                                              return_only_cls=True, keep_gate=gate)
                        logits = model.classifier(cls).float().cpu()
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite spacing logits")
                    predictions[key] = logits.argmax(-1)
    return ids, predictions


def fallback_counts(ids, distance):
    """Count violating picks, not pairs. After full suppression all later picks are fills."""
    if distance == 1:
        return torch.zeros(len(ids), dtype=torch.long)
    y, x = ids // _GRID, ids % _GRID
    near = ((y[:, :, None] - y[:, None, :]).abs() < distance)
    near &= (x[:, :, None] - x[:, None, :]).abs() < distance
    return near.tril(-1).any(-1).sum(-1)


def batch_rows(ids, predictions, targets, *, classify):
    """Targets contain only real rows. Trim sampler repeats, shape fills and blank ADE rows."""
    n = len(targets)
    result = {} if classify else {"totals": torch.tensor([len(c) for c in targets], dtype=torch.long)}
    for policy in POLICIES:
        base = ids[f"{policy}_d2"][:n]
        reference = torch.zeros((n, _GRID**2), dtype=torch.bool).scatter_(1, base, True)
        for distance in DISTANCES:
            key = f"{policy}_d{distance}"
            picks = ids[key][:n]
            if picks.shape != (n, BUDGET) or (picks.sort(1).values.diff(dim=1) == 0).any():
                raise ValueError("Expected a full budget of unique patch IDs")
            result[key + "_overlap"] = reference.gather(1, picks).sum(1)
            result[key + "_fallback"] = fallback_counts(picks, distance)
            if classify:
                result[key + "_right"] = predictions[key][:n].eq(targets).long()
            else:
                hits = []
                for row, regions in zip(picks.tolist(), targets, strict=True):
                    chosen = set(row)
                    hits.append(sum(not region.isdisjoint(chosen) for region in regions))
                result[key + "_hits"] = torch.tensor(hits, dtype=torch.long)
    return result


@torch.no_grad()
def measure(model, loader, ctx, *, classify):
    """Warm up separately, then count each original index exactly once across all ranks."""
    size, n = loader.batch_size, len(loader.dataset)
    if not n:
        raise ValueError("Empty validation loader")
    iterator = iter(loader)
    for _ in range(min(WARMUP, len(loader))):
        images = pad_images(next(iterator)[0], size)
        spacing_forward(model, images.to(ctx.device), classify=classify)
    del iterator
    align(ctx)
    start = time.perf_counter()
    local = None
    for step, (images, second, third) in enumerate(loader):
        indices, targets = (third, second) if classify else (second, third)
        positions = (step * size + torch.arange(len(indices))) * ctx.world_size + ctx.rank
        rows = positions[positions < n]
        if not torch.equal(torch.as_tensor(indices)[:len(rows)], rows):
            raise ValueError("Expected unshuffled distributed validation order")
        ids, predictions = spacing_forward(model, pad_images(images, size).to(ctx.device), classify=classify)
        values = batch_rows(ids, predictions, targets[:len(rows)], classify=classify)
        if local is None:
            keys = tuple(sorted(values))
            local = torch.zeros((n, 1 + len(keys)), dtype=torch.int32)
        local[rows, 0] += 1
        local[rows, 1:] = torch.stack([values[key] for key in keys], dim=1).int()
    if local is None:
        raise ValueError("Empty validation loader")
    merged = all_reduce_sum(local.to(ctx.device)).cpu()
    synchronize(ctx.device)
    times = torch.zeros(ctx.world_size)
    times[ctx.rank] = time.perf_counter() - start
    seconds = all_reduce_sum(times.to(ctx.device)).cpu()
    if not torch.isfinite(seconds).all() or (seconds <= 0).any():
        raise ValueError("Missing rank timing")
    if not (merged[:, 0] == 1).all():
        raise ValueError("Incomplete or duplicated validation rows")
    return dict(zip(keys, merged[:, 1:].T.tolist(), strict=True)), seconds.max().item()


def check_parity(source, imagenette, ade):
    """The final checkpoint must reproduce every original d2 outcome, including empty images."""
    if imagenette["student_d2_right"] != source["val_hits"]:
        raise ValueError("Distance 2 Imagenette correctness mismatch")
    for key, old in (("totals", "totals"), ("student_d2_hits", "hits"), ("teacher_d2_hits", "nms_hits")):
        if ade[key] != source["ade"][old]:
            raise ValueError(f"Distance 2 ADE mismatch for {key}")


def summarize(imagenette, ade):
    counts = ade["totals"]
    crowded = [i for i, n in enumerate(counts) if n >= CROWDED]
    total, dense = sum(counts), sum(counts[i] for i in crowded)
    if not total or not dense:
        raise ValueError("Missing eligible or crowded ADE components")
    stats = dict(teacher_top1_conditional=True, components=total, eligible_images=sum(n > 0 for n in counts),
                 crowded_min_components=CROWDED, crowded_images=len(crowded), crowded_components=dense)
    for policy in POLICIES:
        for distance in DISTANCES:
            key = f"{policy}_d{distance}"
            hits = ade[key + "_hits"]
            stats.setdefault("recall_pct", {})[key] = 100 * sum(hits) / total
            stats.setdefault("crowded_recall_pct", {})[key] = 100 * sum(hits[i] for i in crowded) / dense
            right = imagenette[key + "_right"]
            stats.setdefault("top1_pct", {})[key] = 100 * sum(right) / len(right)
            for split, rows in (("imagenette", imagenette), ("ade", ade)):
                fills = rows[key + "_fallback"]
                affected = sum(v > 0 for v in fills)
                sites = len(fills) * BUDGET
                for metric, value in (
                    ("overlap_pct", 100 * sum(rows[key + "_overlap"]) / sites),
                    ("fallback_images", affected), ("fallback_image_pct", 100 * affected / len(fills)),
                    ("fallback_picks", sum(fills)), ("fallback_pick_pct", 100 * sum(fills) / sites),
                ):
                    stats.setdefault(f"{split}_{metric}", {})[key] = value
    return stats


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def prepare(args, ctx):
    report = args.source / "metrics.json"
    source = json.loads(report.read_bytes())
    previous = source["config"]
    arm, seed = previous["arm"], previous["seed"]
    if arm not in ("fixed", "progressive") or seed not in (42, 43):
        raise ValueError("Expected a Stage 2 pilot arm and seed")
    seed_all(seed, ctx.device)
    _, val, info = make_loaders(args.root, rank=ctx.rank, world_size=ctx.world_size,
                                batch_size=args.batch_size, workers=args.workers, seed=seed,
                                pin_memory=ctx.device.type == "cuda")
    masks = validation_loader(ctx, args.ade_root, args.batch_size, args.workers)
    if (len(val.dataset) != 3925 or len(masks.dataset) != 2000 or info["train_count"] != 9469
            or len(info["classes"]) != 10 or masks.dataset.sha256 != source["ade"]["sha256"]):
        raise ValueError("Expected full matching Imagenette and ADE splits")
    expected = dict(**info, checkpoint_sha256=fingerprint(args.checkpoint), head_sha256=fingerprint(args.head),
                    k=BUDGET, grid=_GRID, foveas=4, nms_distance=2, epochs=3)
    if any(previous.get(key) != value for key, value in expected.items()):
        raise ValueError("Mismatched data, initialization or training configuration")
    path = args.source / "weights.pt"
    digest = fingerprint(path)
    if digest != source["checkpoint_sha256"]:
        raise ValueError("Final weights SHA-256 mismatch")
    weights = load_state_dict_cpu(path)
    if set(weights) != set(PARTS):
        raise ValueError("Expected final head, extractor and classifier weights")
    model = Stage2Model(args.checkpoint, args.head, ctx.device, len(info["classes"]), k=BUDGET)
    for part in PARTS:
        getattr(model, part).load_state_dict(weights[part])
    model.requires_grad_(False).eval()
    config = dict(expected, seed=seed, arm=arm, epoch=3, distances=list(DISTANCES), teacher_top1_conditional=True,
                  ade_sha256=masks.dataset.sha256, ade_count=len(masks.dataset), weights_sha256=digest,
                  source_config_sha256=config_digest(previous), source_metrics_sha256=fingerprint(report),
                  batch_size=args.batch_size, world_size=ctx.world_size, workers=args.workers,
                  device=ctx.device.type, warmup_steps=WARMUP)
    return source, config, model, val, masks


@torch.no_grad()
def diagnose(model, loader, ctx, name):
    """Exercise identical batches on every rank with a separate rank-zero trace."""
    steps = WARMUP + PROFILE_STEPS
    if len(loader) < steps:
        raise ValueError("Need eight validation batches for profiling")
    tracker = StepPerfTracker(device=ctx.device, warmup_steps=WARMUP)
    profile = XProfCapture(device=ctx.device, run_name=name, start_step=WARMUP, total_steps=steps,
                           active_steps=PROFILE_STEPS, enabled=None if ctx.is_main else False)
    @contextmanager
    def scope(label):
        synchronize(ctx.device)
        with profile.record_scope(label):
            yield
            synchronize(ctx.device)

    align(ctx)
    with profile:
        iterator = iter(loader)
        for step in range(steps):
            tracker.start_step()
            with profile.step_context(step, label="spacing"):
                with scope("spacing_loader"):
                    images = pad_images(next(iterator)[0], loader.batch_size)
                with scope("spacing_copy"):
                    images = images.to(ctx.device)
                spacing_forward(model, images, classify=True, scope=scope)
            tracker.end_step(step, len(images) * ctx.world_size, force_sync=True)
    return profile, tracker


def evaluate(args, ctx):
    if ctx.is_main:
        args.output.mkdir(parents=True, exist_ok=False)
    align(ctx)
    source, config, model, val, masks = prepare(args, ctx)
    name = f"spacing-{config['arm']}-seed{config['seed']}"
    with init_wandb_run(name=name, job_type="spacing", device=ctx.device, config=config,
                        tags=["imagenette", "ade", "spacing", config["arm"]], enabled=ctx.is_main) as run:
        imagenette, t1 = measure(model, val, ctx, classify=True)
        ade, t2 = measure(model, masks, ctx, classify=False)
        check_parity(source, imagenette, ade)
        profile, tracker = diagnose(model, val, ctx, name)
        if not ctx.is_main:
            return
        summary = summarize(imagenette, ade)
        n, m = len(val.dataset), len(masks.dataset)
        timing = dict(imagenette_seconds=t1, ade_seconds=t2, imagenette_images_per_second=n/t1,
                      ade_images_per_second=m/t2, combined_images_per_second=(n+m)/(t1+t2))
        result = dict(config=config, config_sha256=config_digest(config), imagenette=imagenette,
                      ade=ade, summary=summary, timing=timing, d2_parity=True,
                      wandb_url=run.url if is_wandb_active(run) else None)
        path = args.output / "metrics.json"
        path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        print(json.dumps(dict(summary=summary, timing=timing)), flush=True)
        flat = {f"timing/{k}": v for k, v in timing.items()}
        for metric, value in summary.items():
            if isinstance(value, dict):
                flat.update({f"spacing/{metric}_{k}": v for k, v in value.items()})
            else:
                flat[f"spacing/{metric}"] = value
        profile.log_to_wandb(run, perf_tracker=tracker, title=name, extra_metrics=flat)
        if is_wandb_active(run):
            run.log(flat)
            run.summary.update(flat)
            run.save(str(path), base_path=str(args.output), policy="now")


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
