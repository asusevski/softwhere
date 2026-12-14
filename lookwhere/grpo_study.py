"""One locked GRPO continuation or a matched evaluation of its saved weights."""

import argparse
import gc
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, default_collate

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from device_utils import (all_reduce_sum, cleanup_distributed, cpu_state_dict, get_amp_dtype,
                          init_distributed, load_state_dict_cpu, save_checkpoint_cpu, seed_all, synchronize)
from grpo_data import epoch_indices, epoch_order, imagenette
from lookthere_eval import AUDIT, BATCH, ReviewedDataset, combine, extract, fingerprint, shard_indices, transform, write
from lookthere_model import CHECKPOINT_SHA256, load_model
from sparsity_scores import slowest
from wandb_xprof import (StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run, is_wandb_active)


TRAIN = Path("Open-TokenLearner/data/imagenette2-320")
PRETRAINED = Path("personal/lookthere90.pt")
INVENTORY = Path("personal/vits-a3fa659/audit.json")
WEIGHTS = {"02": 0.2, "05": 0.5, "20": 2.0, "50": 5.0}
CONTROL_ROLES = tuple(f"{kind}{arm}{seed}" for seed, arms in ((42, "abcde"), (43, "edcba"))
                      for arm in arms for kind in ("e" if arm == "a" else "te"))
UPDATED = {"b": {"selector"}, "c": {"selector", "trunk"},
           "d": {"trunk", "head"}, "e": {"selector", "trunk", "head"}}
METHODS = ("native0", "native1", "native2", "k128", "k136")
TRAIN_BATCH = 16
UPDATES = 148
FIELDS = ("loss", "reward", "gate", "keep", "entropy", "ties", "floored",
          "adv_abs", "selector_norm", "extractor_norm", "fallback", "capacity")


def role_settings(role):
    if role in CONTROL_ROLES:
        arm = role[1]
        return dict(arm=arm, seed=int(role[2:]), weight=0.2, updates=0 if arm == "a" else UPDATES)
    return dict(seed=42, weight=WEIGHTS[role[1:]], updates=UPDATES)


def order_digest(seed):
    return hashlib.sha256(epoch_order(seed).numpy().tobytes()).hexdigest()


def uniforms(rows, seed=42):
    """Common random numbers for all arms, independent of rank, workers and padding."""
    return torch.stack([torch.rand((8, 1729), generator=torch.Generator().manual_seed(seed * 1_000_000 + int(row)))
                        for row in rows])


def training_summary(steps):
    if (len(steps) != UPDATES or [s["step"] for s in steps] != list(range(1, UPDATES + 1))
            or [s["valid"] for s in steps] != [64] * (UPDATES - 1) + [61]):
        raise ValueError("Unexpected sampling or optimizer budget")
    return {key: math.fsum(s[key] * s["valid"] for s in steps) / 9469 for key in FIELDS}


def reduce_step(values, valid, number, ctx):
    counts = torch.stack([valid.float().sum()] + [values[k].float().reshape(()) for k in FIELDS])
    totals = all_reduce_sum(counts).detach().cpu()
    count = int(totals[0])
    if count != (61 if number == UPDATES else 64) or not torch.isfinite(totals).all():
        raise ValueError(f"Nonfinite global statistics or wrong valid count at update {number}")
    return dict(step=number, valid=count, **dict(zip(FIELDS, (totals[1:] / count).tolist(), strict=True)))


def validate_weights(state):
    if not state or not all(t.is_floating_point() and torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Invalid trained tensors")
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        h.update(key.encode())
        h.update(tensor.contiguous().view(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def component_hashes(state):
    """Hash full state keys, including selector head and betas in the selector."""
    groups = {"selector": {}, "trunk": {}, "head": {}}
    for key, tensor in state.items():
        if key.startswith("selector."):
            name = "selector"
        elif key.startswith("extractor.head."):
            name = "head"
        elif key.startswith("extractor."):
            name = "trunk"
        else:
            raise ValueError(f"Unassigned model tensor {key}")
        groups[name][key] = tensor
    return {name: validate_weights(tensors) for name, tensors in groups.items()}


def check_components(arm, before, after):
    changed = {name for name in before if before[name] != after[name]}
    if changed != UPDATED[arm]:
        raise ValueError(f"Unexpected component changes in arm {arm}: {sorted(changed)}")


def checkpoint(model, output, ctx, *, arm=None, evidence=None):
    """Reject a divergent replica before committing the inference snapshot."""
    start = time.perf_counter()
    state = cpu_state_dict(model)
    digest = validate_weights(state)
    if arm:
        after = component_hashes(state)
        check_components(arm, evidence["components_before"], after)
        evidence["components_after"] = after
    payload = torch.zeros((ctx.world_size, 32))
    payload[ctx.rank] = torch.tensor(list(bytes.fromhex(digest)))
    hashes = all_reduce_sum(payload.to(ctx.device)).cpu()
    if not (hashes == hashes[0]).all():
        raise ValueError("Inconsistent model replicas after fitting")
    if ctx.is_main:
        path = output / "model.pt"
        save_checkpoint_cpu(state, path)
        if arm and validate_weights(load_state_dict_cpu(path, weights_only=True)) != digest:
            raise ValueError("Saved model differs from fitted state")
    dist.barrier()
    return time.perf_counter() - start


def train(model, dataset, cfg, ctx, output, run, *, smoke=False):
    from lookthere_grpo import optimizers, step

    seed = cfg.get("seed", 42)
    arm = cfg.get("arm")
    options = {"arm": arm} if arm else {}
    indices, valid = epoch_indices(ctx.rank, seed)
    loader = DataLoader(dataset, batch_size=TRAIN_BATCH, sampler=indices, num_workers=4, persistent_workers=True)
    steps = []
    evidence = {"steps": steps}
    if arm:
        evidence.update(components_before=component_hashes(cpu_state_dict(model)), order_sha256=order_digest(seed))
    else:
        model.requires_grad_(True).train()
    opts = optimizers(model, **options)
    tracker = StepPerfTracker(ctx.device)

    def update(batch, i):
        images, labels, rows = batch
        begin = i * TRAIN_BATCH
        if rows.tolist() != indices[begin:begin+TRAIN_BATCH]:
            raise ValueError("Unexpected training order")
        mask = torch.tensor(valid[begin:begin+TRAIN_BATCH], dtype=torch.bool).to(ctx.device)
        values = step(model, opts, images.to(ctx.device), labels.to(ctx.device), mask,
                      uniforms(rows, seed), cfg["weight"], ctx, **options)
        return reduce_step(values, mask, i + 1, ctx)

    dist.barrier()
    synchronize(ctx.device)
    start = time.perf_counter()
    if smoke:
        # Include the masked tail as well as a regular optimizer step.
        for i in (0, UPDATES - 1):
            ids = indices[i*TRAIN_BATCH:(i+1)*TRAIN_BATCH]
            row = update(default_collate([dataset[j] for j in ids]), i)
            for name, key in (("selector", "selector_norm"), ("trunk", "extractor_norm")):
                if name in UPDATED[arm or "e"] and row[key] <= 0:
                    raise ValueError(f"Missing {name} gradient in the smoke test")
            if arm in ("d", "e"):
                # The recorded extractor norm covers the clipped trunk only.
                grads = [p.grad.cpu() if p.grad is not None else None for p in model.extractor.head.parameters()]
                if (any(g is None or not torch.isfinite(g).all() for g in grads)
                        or not any(g.any() for g in grads)):
                    raise ValueError("Missing or invalid head gradient in the smoke test")
            if ctx.is_main:
                print("GRPO smoke", row, flush=True)
        if arm:
            check_components(arm, evidence["components_before"], component_hashes(cpu_state_dict(model)))
        return
    for i, batch in enumerate(loader):
        tracker.start_step()
        row = update(batch, i)
        tracker.end_step(i, TRAIN_BATCH)
        steps.append(row)
        if i == 2:
            synchronize(ctx.device)
            boundary = time.perf_counter()
        if ctx.is_main and (i % 20 == 0 or i == UPDATES - 1):
            print(f"Update {i+1}/{UPDATES}: reward={row['reward']:.4f} K={row['keep']:.2f}", flush=True)
    synchronize(ctx.device)
    end = time.perf_counter()
    tracker.stop()
    results = training_summary(steps)
    saved = checkpoint(model, output, ctx, arm=arm, evidence=evidence)
    timing = slowest(ctx, wall_seconds=end-start, warm_seconds=end-boundary,
                     first_batch_seconds=tracker.step_ms[0]/1000, checkpoint_seconds=saved)
    timing.update(images_per_second=9469/timing["wall_seconds"],
                  warm_images_per_second=(9469-192)/timing["warm_seconds"])

    # Profile real forward, reward, backward, collectives and enabled optimizer steps
    # on the in-memory model. These extra updates never enter the checkpoint.
    capture = XProfCapture(ctx.device, "grpo-" + cfg["role"], 8, start_step=3, active_steps=5,
                           enabled=None if ctx.is_main else False)
    with capture:
        for i, batch in enumerate(islice(loader, 8)):
            with capture.step_context(i, label="grpo_train"):
                update(batch, i)
    if ctx.is_main:
        save_results(output, cfg, run, evidence, results, timing, tracker, capture)


def validation_batch(batch):
    images, labels, ids = default_collate(batch)
    return images, torch.nn.functional.one_hot(labels, num_classes=1000).bool(), ids[:, None]


def timing_order(role):
    order = ("native0", "k128", "k136")
    if role in CONTROL_ROLES:
        normal = (role[1] in "ace") == (role[2:] == "42")
        return order if normal else order[::-1]
    return order if role[1:] in ("02", "20") else order[::-1]


def verify_pass(reference, independent, method):
    if any(reference[k] != independent[k] for k in ("row_ids", "labels")) or (
            reference["policies"][method] != independent["policies"][method]):
        raise ValueError(f"Standalone {method} differs from joint inference")


def trained_path(output, role):
    if role in ("ea42", "ea43"):
        return PRETRAINED
    return output.parent / ("t" + role[1:]) / "model.pt"


def restore(model, cfg, output):
    path = trained_path(output, cfg["role"])
    report = json.loads(path.with_name("metrics.json").read_bytes())
    prior = {**cfg, "role": path.parent.name}
    if report["config"] != prior or fingerprint(path) != report["model_sha256"]:
        raise ValueError("Checkpoint inputs, training arm or digest changed")
    state = load_state_dict_cpu(path, weights_only=True)
    if "arm" in cfg:
        evidence = path.with_name("evidence.json")
        if fingerprint(evidence) != report["evidence_sha256"]:
            raise ValueError("Training evidence digest changed")
        proof = json.loads(evidence.read_bytes())
        if proof["order_sha256"] != order_digest(cfg["seed"]):
            raise ValueError("Checkpoint training order differs from the paired seed")
        before, after = component_hashes(model.state_dict()), component_hashes(state)
        if before != proof["components_before"] or after != proof["components_after"]:
            raise ValueError("Checkpoint component hashes differ from training evidence")
        check_components(cfg["arm"], before, after)
    else:
        validate_weights(state)
    model.load_state_dict(state, strict=True)
    # The frozen adapter caches host scalars. Refresh them from this trained arm.
    model.refresh_betas()
    return model.eval().requires_grad_(False)


def evaluate(model, validation, cfg, ctx, output, run, *, smoke=False):
    from grpo_stats import summarize

    def forward(loader, methods=METHODS, **kwargs):
        return extract(model, loader, methods, ctx, "grpo-" + cfg["role"],
                       profile_label="grpo_eval", selected_only=True, **kwargs)

    if fingerprint(INVENTORY) != AUDIT:
        raise ValueError("Unexpected HR inventory")
    hr = ReviewedDataset("hr", None, INVENTORY, json.loads(INVENTORY.read_bytes()))
    hr.transform = transform()
    shards = {}
    for split, dataset in (("hr", hr), ("val", validation)):
        indices = shard_indices(len(dataset), BATCH, ctx.rank, ctx.world_size)
        loader = DataLoader(dataset, sampler=indices, batch_size=BATCH, num_workers=4,
                            persistent_workers=True, collate_fn=validation_batch if split == "val" else None)
        if split == "hr":
            _, warm, tracker, _ = forward(loader, warm=True)
            data, elapsed, scorer, _ = forward(loader, warm=smoke)
            timing = slowest(ctx, hr_seconds=elapsed, warmup_seconds=warm,
                             first_batch_seconds=tracker.step_ms[0]/1000)
            timing["images_per_second"] = len(dataset) / timing["hr_seconds"]
            for method in timing_order(cfg["role"]):
                # Warm the standalone policy path before opening its timer.
                forward(loader, (method,), warm=True)
                only, duration, _, _ = forward(loader, (method,), warm=smoke)
                verify_pass(data, only, method)
                seconds = slowest(ctx, seconds=duration)["seconds"]
                timing[method + "_seconds"] = seconds
                timing[method + "_images_per_second"] = len(dataset) / seconds
            hr_loader = loader
        else:
            data, duration, _, _ = forward(loader, warm=smoke)
            timing.update(slowest(ctx, val_seconds=duration))
        shards[split] = data
    if smoke:
        return
    _, _, _, capture = forward(hr_loader, replay=True)
    write(output / f"rank-{ctx.rank}.json", shards)
    dist.barrier()
    if ctx.is_main:
        parts = [json.loads((output / f"rank-{i}.json").read_bytes()) for i in range(ctx.world_size)]
        evidence = {split: combine([p[split] for p in parts], METHODS, len(dataset), reference=False)
                    for split, dataset in (("hr", hr), ("val", validation))}
        results = {k: summarize(v) for k, v in evidence.items()}
        save_results(output, cfg, run, evidence, results, timing, scorer, capture)


def save_results(output, cfg, run, evidence, results, timing, tracker, capture):
    role = cfg["role"]
    weights = trained_path(output, role)
    path = output / "evidence.json"
    metrics = output / "metrics.json"
    write(path, evidence)
    active = is_wandb_active(run)
    write(metrics, dict(config=cfg, timing=timing, results=results,
                        model_sha256=fingerprint(weights), evidence_sha256=fingerprint(path),
                        wandb_url=run.url if active else None))
    if active:
        files = [metrics, path]
        if role.startswith("t"):
            files.append(weights)
            for row in evidence["steps"]:
                run.log({"train/" + k: v for k, v in row.items()})
            run.log({"final/" + k: v for k, v in results.items()})
        else:
            run.log({f"eval/{split}/{method}/{key}": value
                     for split, scores in results.items()
                     for method, row in scores.items() for key, value in row.items()})
        run.log({"timing/" + k: v for k, v in timing.items()})
        for file in files:
            run.save(str(file), base_path=str(output), policy="now")
        capture.log_to_wandb(run, perf_tracker=tracker, title="grpo-" + role)


def execute(args, ctx):
    if (ctx.backend != "tpu_dist" or ctx.world_size != 4 or ctx.device.type != "tpu"
            or get_amp_dtype(ctx.device) != torch.bfloat16):
        raise ValueError("Use four TPU ranks and BF16 autocast")
    role, output = args.role, args.output
    settings = role_settings(role)
    seed_all(settings["seed"], ctx.device)
    torch.set_float32_matmul_precision("medium")
    train_set, validation = (imagenette(TRAIN, name) for name in ("train", "val"))
    cfg = dict(role=role, **settings, world_size=ctx.world_size,
               device="tpu", checkpoint_sha256=CHECKPOINT_SHA256,
               training_digest=train_set.digest, val_digest=validation.digest,
               sampling_seeds=[0, 1, 2], train_images=9469, val_images=3925, hr_images=5000,
               resolution=518, group_size=8, target_keep=0.1, temperature=0.300007, entropy_coeff=0.2,
               advantage_clip=5.0, min_group_std=0.01, selector_lr=2e-5, extractor_lr=5e-5,
               weight_decay=0.02, optimizer="AdamW", global_batch=64,
               eval_batch_per_rank=BATCH, grid_stages=[6, 18, 37], logit_offset=3.0)
    model = load_model(PRETRAINED)
    frozen = settings.get("arm") == "a"
    if frozen:
        model.eval().requires_grad_(False)
    if args.smoke:
        model.to(ctx.device)
        if not frozen:
            train(model, train_set, cfg, ctx, None, None, smoke=True)
            model.refresh_betas()
        evaluate(model.eval().requires_grad_(False), validation, cfg, ctx, None, None, smoke=True)
        return
    if role.startswith("e") and not frozen:
        model = restore(model, cfg, output)
    model.to(ctx.device)
    if ctx.is_main:
        output.mkdir(exist_ok=False)
    dist.barrier()
    with init_wandb_run(name="grpo-" + role, job_type="grpo", device=ctx.device, enabled=ctx.is_main,
                        config=cfg, tags=["lookthere", "grpo", role]) as run:
        if role.startswith("t"):
            train(model, train_set, cfg, ctx, output, run)
        else:
            evaluate(model, validation, cfg, ctx, output, run)
    finish_distributed_run(ctx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    legacy = tuple(kind + arm for arm in WEIGHTS for kind in "te")
    parser.add_argument("--role", required=True, choices=legacy + CONTROL_ROLES)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.name != args.role:
        parser.error("Use a new role-specific output directory")
    ctx = init_distributed()
    try:
        execute(args, ctx)
        torch.compiler.reset()
        gc.collect()
        synchronize(ctx.device)
        dist.barrier()
        synchronize(ctx.device)
        print(f"Completed GRPO cleanup rank={ctx.rank}", flush=True)
    except BaseException:
        cleanup_distributed()
        raise


if __name__ == "__main__":
    main()
