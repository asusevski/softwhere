"""Deterministic distributed restart probe. Synthetic data only, no research checkpoints."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lookwhere"))

from device_utils import (all_reduce_sum, cleanup_distributed, cpu_state_dict, init_distributed,
                          synchronize)
from tpu import rank_checkpoint as ckpt
from tpu.ownership import batch_ids, check_epoch, check_layout
from wandb_xprof import (StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run,
                         is_wandb_active)


SETTINGS = dict(seed=42, examples=509, batch_size=64, precision="fp32", lr=0.001,
                weight_decay=0.01, inputs=128, classes=16)
BOUNDARY = 8


def fixture(device):
    # Materialize identical input and initialization on all hosts. Avoid device RNG.
    torch.manual_seed(SETTINGS["seed"])
    x = torch.randn(509, 128)
    y = (x @ torch.randn(128, 16)).argmax(1)
    model = torch.nn.Linear(128, 16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"],
                            weight_decay=SETTINGS["weight_decay"], foreach=False, fused=False)
    return x, y, model, opt


def update(model, opt, features, targets, mask, reduce):
    opt.zero_grad(set_to_none=True)
    losses = F.cross_entropy(model(features), targets, reduction="none")
    total = (losses * mask).sum()
    stats = reduce(torch.stack([total.detach(), mask.sum()]))
    total.backward()
    for parameter in model.parameters():
        parameter.grad = reduce(parameter.grad) / stats[1]
    opt.step()
    return stats


def cpu_reference(final):
    """Unpadded, unsharded, no distributed reductions, independent global ordering."""
    x, y, model, opt = fixture("cpu")
    for epoch in range(2):
        order = torch.randperm(509, generator=torch.Generator().manual_seed(42 + epoch))
        for ids in order.split(64):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[ids]), y[ids]).backward()
            opt.step()
    return max((final[key] - cpu).abs().max().item() for key, cpu in model.state_dict().items())


def snapshot(model, opt):
    return cpu_state_dict({"model": model.state_dict(), "optimizer": opt.state_dict()})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def check_replay(config, ranks, baseline=None):
    """Validate every worker, including masked slots and optimizer state, before reporting."""
    first = 0 if config["role"] == "full" else BOUNDARY
    world = config["world_size"]
    require(len(ranks) == world, "missing ranks")
    for rank, record in enumerate(ranks):
        require(record["rank"] == rank and record["world_size"] == world
                and record["hosts"] == config["hosts"]
                and record["host"] * record["local_world_size"] + record["local_rank"] == rank
                and record["local_world_size"] * record["hosts"] == world, "rank mismatch")
        steps = record["steps"]
        require(len(steps) == 16 - first, "wrong number of steps")
        for key in ("initial_sha256", "profile_sha256", "manifest_sha256"):
            require(record[key] == ranks[0][key], f"inconsistent {key}")
        require(record["profile_sha256"] == steps[-1]["state_sha256"], "profile modified state")
        if first:
            require(baseline and baseline["config"] == dict(config, role="full", updates=16),
                    "missing or incompatible baseline")
            prior = baseline["ranks"][rank]
            require(prior["manifest_sha256"] == record["manifest_sha256"]
                    and prior["steps"][first - 1]["state_sha256"] == record["initial_sha256"],
                    "checkpoint boundary mismatch")
        for i, row in enumerate(steps):
            require(row["update"] == first + i + 1 and row["valid"] == (61 if (i + 1) % 8 == 0 else 64),
                    "update or valid count changed")
            require(math.isfinite(row["loss"]) and 0 < row["ms"] < math.inf, "invalid step")
            for key in ("loss", "model_sha256", "optimizer_sha256", "state_sha256"):
                require(row[key] == ranks[0]["steps"][i][key], f"rank disagreement on {key}")
                if first:
                    require(row[key] == prior["steps"][first + i][key], f"restart changed {key}")
            if first:
                require(row["ids"] == prior["steps"][first + i]["ids"], "replay ownership changed")

    epochs = []
    for offset in range(0, 16 - first, BOUNDARY):
        shards = {r["rank"]: [s["ids"] for s in r["steps"][offset:offset+BOUNDARY]] for r in ranks}
        epochs.append(check_epoch(shards, (first + offset) // BOUNDARY))
    ms = [max(step["ms"] for step in group) for group in zip(*(r["steps"] for r in ranks))]
    valid = sum(row["valid"] for row in ranks[0]["steps"])
    return dict(epochs=epochs, first_step_ms=ms[0], elapsed_seconds=sum(ms)/1000,
                samples_per_second=1000 * valid / sum(ms),
                warm_samples_per_second=1000 * (valid-64) / sum(ms[1:]),
                checkpoint_seconds=max(r["checkpoint_seconds"] for r in ranks),
                **{k: ranks[0][k] for k in ("initial_sha256", "manifest_sha256", "profile_sha256")})


def train(ctx, role, root, identity, tracker):
    x, y, model, opt = fixture(ctx.device)
    resume = role == "resume"
    read_write = 0.0
    if resume:
        start = time.perf_counter()
        saved = ckpt.load_rank(root, ctx.rank, ctx.world_size, BOUNDARY, identity)
        model.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        synchronize(ctx.device)
        read_write = time.perf_counter() - start
    initial = ckpt.state_digest(snapshot(model, opt))
    records = []
    for i, step in enumerate(range(BOUNDARY if resume else 0, 16)):
        ids = batch_ids(step, ctx.rank, ctx.world_size)
        ix = torch.tensor(ids)
        valid = ix.ge(0).float()
        ix = ix.clamp_min(0)
        dist.barrier()
        synchronize(ctx.device)
        tracker.start_step()
        stats = update(model, opt, x[ix].to(ctx.device), y[ix].to(ctx.device),
                       valid.to(ctx.device), all_reduce_sum)
        tracker.end_step(i, 61 if step % 8 == 7 else 64, force_sync=True)
        loss, count = stats.cpu().tolist()
        require(count in (61, 64), "all-reduced valid count failed")
        state = snapshot(model, opt)
        records.append(dict(update=step+1, ids=ids, valid=int(count), loss=loss/count,
                            ms=tracker.step_ms[-1], state_sha256=ckpt.state_digest(state),
                            model_sha256=ckpt.state_digest(state["model"]),
                            optimizer_sha256=ckpt.state_digest(state["optimizer"])))
        if step+1 == BOUNDARY:
            dist.barrier()
            start = time.perf_counter()
            ckpt.write_rank(root, ctx.rank, ctx.world_size, BOUNDARY, state)
            dist.barrier()
            if ctx.is_main:
                ckpt.commit(root, ctx.world_size, BOUNDARY, identity)
            dist.barrier()
            read_write = time.perf_counter() - start

    peak = None
    if ctx.device.type == "tpu":
        try:
            peak = int(torch.accelerator.memory.max_memory_allocated()) or None
        except (AttributeError, NotImplementedError, RuntimeError):
            pass
    capture = XProfCapture(ctx.device, "restart-" + role, 8, enabled=None if ctx.is_main else False,
                           start_step=3, active_steps=5)
    inputs = x[:64//ctx.world_size].to(ctx.device)
    dist.barrier()
    with torch.no_grad(), capture:
        for i in range(8):
            with capture.step_context(i, label="readiness_forward"):
                logits = model(inputs)
                synchronize(ctx.device)
    require(torch.isfinite(logits.cpu()).all(), "nonfinite profile replay")
    final = snapshot(model, opt)
    receipt = dict(initial_sha256=initial, steps=records, checkpoint_seconds=read_write,
                   profile_sha256=ckpt.state_digest(final), peak_bytes=peak,
                   manifest_sha256=digest(root / "manifest.json"))
    return receipt, capture, final["model"]


def run(ctx, role, output):
    world = ctx.world_size
    require(ctx.enabled and world > 1 and 64 % world == 0, "use torchrun with 2 to 64 ranks dividing 64")
    layout = check_layout(os.environ, ctx.rank, world)
    if os.environ.get("SOFTWHERE_REQUIRE_4T") == "1":
        require(ctx.device.type == "tpu" and ctx.backend == "tpu_dist"
                and world == 4 and layout["local_world_size"] == 4,
                "The registered test requires four TPU chips on one host")
    root = output.parent / "checkpoint"
    if ctx.is_main:
        output.mkdir(exist_ok=False)
        if role == "full":
            root.mkdir(exist_ok=False)
    dist.barrier()
    require(output.is_dir() and root.is_dir(), "all ranks require the same POSIX output root")
    membership = torch.eye(world)[ctx.rank].to(ctx.device)
    require(torch.equal(all_reduce_sum(membership).cpu(), torch.ones(world)), "bad rank collective")
    common = dict(**SETTINGS, device=ctx.device.type, backend=ctx.backend, hosts=layout["hosts"],
                  world_size=world)
    config = dict(**common, role=role, updates=16 if role == "full" else 8)
    identity = dict(**common, torch=str(torch.__version__), sources={
        name: digest(ROOT/name) for name in ("tpu/readiness.py", "tpu/ownership.py",
                                              "tpu/rank_checkpoint.py", "uv.lock")
    })
    with init_wandb_run(name="restart-" + role, job_type="restart", device=ctx.device,
                        config=config, enabled=ctx.is_main) as run:
        tracker = StepPerfTracker(ctx.device)
        receipt, profile, final = train(ctx, role, root, identity, tracker)
        write_json(output / f"rank-{ctx.rank}.json", {**layout, **receipt})
        dist.barrier()
        if ctx.is_main:
            ranks = [json.loads((output / f"rank-{i}.json").read_bytes()) for i in range(world)]
            baseline = None
            if role == "resume":
                baseline = json.loads((output.parent / "full/metrics.json").read_bytes())
            summary = check_replay(config, ranks, baseline)
            summary["cpu_max_abs"] = cpu_reference(final)
            active = is_wandb_active(run)
            write_json(output / "metrics.json", dict(config=config, ranks=ranks, **summary,
                                                    wandb_url=run.url if active else None))
            if active:
                for row in ranks[0]["steps"]:
                    run.log({"train/step": row["update"], "train/loss": row["loss"],
                             "train/valid": row["valid"]})
                run.log({f"final/{k}": v for k, v in summary.items() if isinstance(v, float)})
                run.save(str(output / "metrics.json"), base_path=str(output), policy="now")
                profile.log_to_wandb(run, perf_tracker=tracker, title="Restart " + role)
            print(f"Validated {role} on {world} ranks, state {summary['profile_sha256']}", flush=True)
    finish_distributed_run(ctx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("full", "resume"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    context = init_distributed()
    defer = False
    try:
        run(context, args.role, args.output)
        if context.backend == "tpu_dist":
            torch.compiler.reset()
            gc.collect()
            synchronize(context.device)
            dist.barrier()
            synchronize(context.device)
            defer = True
        print(f"Completed restart cleanup rank={context.rank}", flush=True)
    finally:
        if not defer:
            cleanup_distributed()
