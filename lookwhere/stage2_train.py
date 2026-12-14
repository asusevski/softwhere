"""Stage 2 pilot on Imagenette. Compare three equal curriculum phases to fixed 37."""

import argparse
from copy import copy, deepcopy
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from device_utils import (
    all_reduce_sum, amp_autocast, cleanup_distributed, init_distributed, load_state_dict_cpu,
    make_grad_scaler, seed_all, synchronize,
)
from image_transport import ImageTransport
from softwhere_experiment_utils import default_ade_root
from stage2_data import make_loaders, training_batch_bytes
from stage2_model import COVERAGE_TEMPERATURE, Stage2Model
from stage2_recall import DIAGNOSTIC_FIELDS, evaluate_recall
from tokenlearner.checkpoint import capture_rng, restore_rng
from tokenlearner.device import save_checkpoint_cpu  # Atomic replacement of the last complete epoch.
from transfer_eval import fingerprint
from wandb_xprof import (
    StepPerfTracker, XProfCapture, finish_distributed_run, init_wandb_run,
    is_wandb_active, log_checkpoint_artifact,
)

HERE = Path(__file__).resolve().parent
PARTS = ("head", "extractor", "classifier")
FEATURE_FIELDS = ("cls_loss", "pat_loss", "weighted_cls_loss", "weighted_pat_loss")


def _valid_feature_weights(cls, pat):
    return (all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in (cls, pat))
            and not (cls and pat))


def _fixed_pilot(args):
    return (args.arm == "fixed" and args.epochs == 3 and not args.fresh_head and args.foveas == 4
            and not args.native_nms and args.transport != "bf16" and args.map_weight == 1.0
            and args.final_grid is None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=["fixed", "progressive"])
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory")
    parser.add_argument("--root", type=Path, default=HERE.parent / "Open-TokenLearner/data/imagenette2-320")
    parser.add_argument("--ade-root", type=Path, default=default_ade_root())
    parser.add_argument("--checkpoint", type=Path, default=HERE / "lookwhere_dinov2.pt")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--head", type=Path, default=HERE / "softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
    init.add_argument("--fresh-head", action="store_true", help="Seed a new v10 conv head, including at S=4")
    parser.add_argument("--foveas", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--nms-distance", type=int, choices=(1, 2, 3), default=2,
                        help="Student Chebyshev spacing during training and validation (LookWhere stays at 2)")
    parser.add_argument("--native-nms", action="store_true",
                        help="Select patches on the score device during training and evaluation")
    parser.add_argument("--compile", action="store_true", help="Compile only the --native-nms selector")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16, help="Per replica")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--transport", choices=("fp32", "bf16"),
                        help="Training image payload after CPU normalization (default fp32, evaluation stays fp32)")
    parser.add_argument("--profile-after-training", action="store_true",
                        help="Time unprofiled epochs, then trace a disposable replay after saving weights")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--map-weight", type=float, default=1.0,
                        help="Weight on spatial KL in CE + weight * KL (0 trains with CE alone)")
    parser.add_argument("--stop-task-gradient", action="store_true",
                        help="Train the selector head from map KL alone while CE trains the extractor and classifier")
    parser.add_argument("--lambda-cls", type=float, default=0.0,
                        help="Weight on frozen LookWhere CLS cosine distance")
    parser.add_argument("--lambda-pat", type=float, default=0.0,
                        help="Weight on dense interpolated LookWhere patch MSE")
    parser.add_argument("--coverage-weight", type=float, choices=(0.0, 0.1), default=0.0,
                        help="Add teacher-peak coverage KL to the fixed, warm FP32 training objective")
    parser.add_argument("--coverage-assignment", choices=("rank", "spatial"),
                        help="Assign 18 peaks per map by cyclic rank or Morton order (default: mixture KL)")
    parser.add_argument("--epochs", type=int, default=3, help="Positive multiple of three")
    parser.add_argument("--resume", type=Path, help="Resume an epoch boundary in a new output directory")
    parser.add_argument("--resume-output", type=Path,
                        help="Fresh intermediate checkpoint file (default OUTPUT/resume.pt)")
    parser.add_argument("--final-grid", type=int, choices=(18, 37),
                        help="Branch from progressive epoch two. Validation always uses grid 37.")
    args = parser.parse_args(argv)
    if args.nms_distance != 2 and (not _fixed_pilot(args) or args.stop_task_gradient
                                   or args.coverage_weight or args.lambda_cls or args.lambda_pat):
        parser.error("--nms-distance 1 or 3 requires three fixed warm S4 epochs, FP32 transport, "
                     "host NMS, active task gradients, unit map KL and no auxiliary loss")
    if not _valid_feature_weights(args.lambda_cls, args.lambda_pat):
        parser.error("Use finite nonnegative --lambda-cls and --lambda-pat with at most one positive weight")
    if (args.lambda_cls or args.lambda_pat) and (
            not _fixed_pilot(args) or args.stop_task_gradient or args.coverage_weight):
        parser.error("Feature distillation requires three fixed warm S4 epochs, FP32 transport, host NMS, "
                     "active task gradients, unit map KL and no coverage")
    if args.compile and not args.native_nms:
        parser.error("--compile requires --native-nms")
    if args.coverage_assignment is not None and not args.coverage_weight:
        parser.error("--coverage-assignment requires --coverage-weight 0.1")
    if args.stop_task_gradient and args.coverage_weight:
        parser.error("--stop-task-gradient cannot be combined with teacher-peak coverage")
    if (args.coverage_weight or args.stop_task_gradient) and not _fixed_pilot(args):
        option = "--stop-task-gradient" if args.stop_task_gradient else "--coverage-weight 0.1"
        parser.error(f"{option} requires three fixed epochs, a warm four-map head, "
                     "FP32 transport, host NMS and --map-weight 1")
    if args.final_grid is not None:
        if args.resume is None or args.arm != "progressive" or args.epochs != 3:
            parser.error("--final-grid requires --resume, --arm progressive and --epochs 3")
        if args.fresh_head or args.foveas != 4 or args.map_weight != 1.0:
            parser.error("--final-grid requires the original warm four-map head and unit KL weight")
    if args.fresh_head:
        args.head = None
    elif args.foveas != 4:
        parser.error("--foveas 2 or 8 requires --fresh-head")
    if not math.isfinite(args.map_weight) or args.map_weight < 0:
        parser.error("--map-weight must be finite and nonnegative")
    if args.epochs <= 0 or args.epochs % 3:
        parser.error("Specify complete, equal thirds with --epochs 3, 6, ...")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must fit an unsigned 32-bit integer")
    if args.workers < 0 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Need positive batch size and learning rate, and nonnegative workers")
    return args


def resolution_at(arm, epoch, epochs):
    return 37 if arm == "fixed" else (6, 18, 37)[epoch // (epochs // 3)]


@torch.no_grad()
def validate(model, loader, ctx):
    """Remove distributed padding by position, then verify each example occurs once."""
    model.eval()
    n = len(loader.dataset)
    local = torch.zeros((2, n), dtype=torch.int32)
    offset = 0
    for images, labels, indices in loader:
        if len(indices) < loader.batch_size:
            padding = images[-1:].expand(loader.batch_size - len(indices), *images.shape[1:])
            images = torch.cat((images, padding))
        with amp_autocast(ctx.device):
            logits, _ = model(images.to(ctx.device), 37)
        predictions = logits.float().cpu()[:len(indices)]
        if not torch.isfinite(predictions).all():
            raise ValueError("Non-finite validation logits")
        right = predictions.argmax(-1).eq(labels)
        rows = (offset + torch.arange(len(indices))) * ctx.world_size + ctx.rank
        valid = rows < n
        if not torch.equal(indices[valid], rows[valid]):
            raise ValueError("Expected unshuffled distributed validation order")
        local[0, indices[valid]] = 1
        local[1, indices[valid]] = right[valid].int()
        offset += len(indices)
    counts, hits = all_reduce_sum(local.to(ctx.device)).cpu()
    if not torch.all(counts == 1):
        raise ValueError("Incomplete or duplicated validation split")
    return hits.tolist()


def _resume_config(config):
    """Treat a pre-transport checkpoint as FP32 only when both new fields are absent."""
    distance = config.get("nms_distance", 2)
    if type(distance) is not int or distance not in (1, 2, 3):
        raise ValueError("Invalid Stage 2 nms_distance")
    if "lambda_cls" in config or "lambda_pat" in config:
        cls, pat = config.get("lambda_cls"), config.get("lambda_pat")
        if not _valid_feature_weights(cls, pat) or not (cls or pat):
            raise ValueError("Invalid Stage 2 feature weights")
    if "stop_task_gradient" in config and config["stop_task_gradient"] is not True:
        raise ValueError("Invalid Stage 2 stop_task_gradient")
    if "transport" not in config and "batch_bytes" not in config and "batch_size" in config:
        return dict(config, transport="fp32", batch_bytes=training_batch_bytes("fp32", config["batch_size"]))
    return config


def _check_branch(state, config, model, optimizer, scaler, ctx):
    """Check a complete epoch-two save before changing any live training state."""
    required = {"config", "history", "weights", "optimizer", "scaler", "rng"}
    if not isinstance(state, dict) or set(state) != required:
        raise ValueError("Expected a complete Stage 2 resume checkpoint")
    source = {k: v for k, v in config.items() if k not in ("final_grid", "resume_sha256")}
    # Only a final-epoch branch may opt into native or compiled NMS from
    # a parent without that flag. Keep both flags in the new run config.
    if source.get("native_nms") is True:
        for flag in ("native_nms", "compile"):
            if source.get(flag) is True and flag not in state["config"]:
                del source[flag]
    # JSON also distinguishes False from 0 and 1.0 from 1 in these scalar configs.
    if (type(config["final_grid"]) is not int or config["final_grid"] not in (18, 37)
            or source["arm"] != "progressive" or source["epochs"] != 3
            or json.dumps(_resume_config(state["config"]), sort_keys=True)
            != json.dumps(_resume_config(source), sort_keys=True)):
        raise ValueError("Branch requires the identical original progressive config")
    history = state["history"]
    if (not isinstance(history, list) or len(history) != 2
            or any(not isinstance(row, dict) or type(row.get("epoch")) is not int
                   or type(row.get("resolution")) is not int or row["epoch"] != i
                   or row["resolution"] != grid for i, (row, grid) in enumerate(zip(history, (6, 18)), 1))):
        raise ValueError("Expected progressive epoch-two history at grids 6 and 18")

    weights = state["weights"]
    if not isinstance(weights, dict) or set(weights) != set(PARTS):
        raise ValueError("Expected head, extractor and classifier weights")
    for name in PARTS:
        expected = getattr(model, name).state_dict()
        saved = weights[name]
        if (not isinstance(saved, dict) or saved.keys() != expected.keys()
                or any(not isinstance(saved[k], torch.Tensor) or saved[k].shape != t.shape
                       or saved[k].dtype != t.dtype for k, t in expected.items())):
            raise ValueError(f"Incompatible branch weights for {name}")

    # History alone cannot establish that the optimizer also finished epoch two.
    opt = state["optimizer"]
    groups = optimizer.state_dict()["param_groups"]
    if (not isinstance(opt, dict) or opt.get("param_groups") != groups
            or not isinstance(opt.get("state"), dict) or opt["state"].keys() != set(groups[0]["params"])):
        raise ValueError("Incompatible branch AdamW state")
    for idx, param in zip(groups[0]["params"], optimizer.param_groups[0]["params"], strict=True):
        saved = opt["state"][idx]
        if (not isinstance(saved, dict) or not isinstance(saved.get("step"), torch.Tensor)
                or saved["step"].numel() != 1 or saved["step"].item() != 2 * source["steps_per_epoch"]
                or any(not isinstance(saved.get(k), torch.Tensor) or saved[k].shape != param.shape
                       for k in ("exp_avg", "exp_avg_sq"))):
            raise ValueError("Expected AdamW moments and steps from epoch two")
    if not isinstance(state["scaler"], dict) or state["scaler"].keys() != scaler.state_dict().keys():
        raise ValueError("Incompatible branch scaler state")
    rng = state["rng"]
    if not isinstance(rng, list) or len(rng) != ctx.world_size:
        raise ValueError("Missing branch rank RNG states")
    probe = torch.Generator(device="cpu")
    for rank in rng:
        if (not isinstance(rank, dict) or "cpu" not in rank
                or any(not isinstance(t, torch.Tensor) or t.dtype != torch.uint8 or t.ndim != 1
                       or not t.numel() for t in rank.values())):
            raise ValueError("Invalid branch rank RNG states")
        try:
            probe.set_state(rank["cpu"])
        except RuntimeError as exc:
            raise ValueError("Invalid branch CPU RNG state") from exc


def restore(path, config, model, optimizer, scaler, ctx):
    branch = "final_grid" in config
    if branch and (path is None or fingerprint(path) != config.get("resume_sha256")):
        raise ValueError("Missing or mismatched branch resume SHA-256")
    if path is None:
        return []
    state = load_state_dict_cpu(path)
    if branch:
        _check_branch(state, config, model, optimizer, scaler, ctx)
    elif _resume_config(state["config"]) != _resume_config(config):
        raise ValueError("Resume requires identical training data, initialization and schedule")
    history = state["history"]
    if not 0 < len(history) < config["epochs"] or len(state["rng"]) != ctx.world_size:
        raise ValueError("Invalid epoch boundary or missing RNG state")
    if "coverage_weight" in config and any(
            type(row.get("coverage_kl")) not in (int, float) or not math.isfinite(row["coverage_kl"])
            for row in history):
        raise ValueError("Coverage resume requires finite coverage_kl history")
    if "lambda_cls" in config and any(
            type(row.get(key)) not in (float, int) or not math.isfinite(row[key])
            for row in history for key in (*FEATURE_FIELDS, "head_grad_norm")):
        raise ValueError("Feature distillation resume requires finite loss and head norm history")
    for name in PARTS:
        getattr(model, name).load_state_dict(state["weights"][name])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    restore_rng(ctx, state["rng"])
    return history


def train_epoch(net, loader, epoch, resolution, optimizer, scaler, ctx, run, tracker, profile, *,
                map_weight=1.0, coverage_weight=0.0, coverage_assignment=None, diagnostic_steps=None,
                benchmark=False, transport=None, grad_head=None, feature_teacher=None,
                lambda_cls=0.0, lambda_pat=0.0):
    if (not _valid_feature_weights(lambda_cls, lambda_pat)
            or bool(lambda_cls or lambda_pat) != (feature_teacher is not None)
            or (feature_teacher is not None and (coverage_weight or map_weight != 1))):
        raise ValueError("Expected one active feature loss per frozen teacher with unit map KL")
    if coverage_assignment is not None and coverage_weight != 0.1:
        raise ValueError("Quota assignment requires coverage weight 0.1")
    net.train()
    loader.sampler.set_epoch(epoch)
    batch = loader.batch_size * ctx.world_size
    if transport is not None:
        batch_bytes = training_batch_bytes(transport.mode, loader.batch_size)
    steps = diagnostic_steps or len(loader)
    if benchmark and ctx.enabled:
        dist.barrier()
    synchronize(ctx.device)
    start = time.perf_counter()
    iterator = iter(loader)
    fields = []
    if coverage_weight:
        fields.append("coverage_kl")
    if grad_head is not None:
        fields.append("head_grad_norm")
    if feature_teacher is not None:
        fields.extend(FEATURE_FIELDS)
    totals = torch.zeros(3 + len(fields), device=ctx.device)
    for i in range(steps):
        if benchmark and i == 3:
            synchronize(ctx.device)
            warm_start = time.perf_counter()
        step = epoch * len(loader) + i
        tracker.start_step()
        with profile.step_context(len(tracker.step_indices), label="stage2_step"):
            with profile.record_scope("stage2_input"):
                images, labels = next(iterator)
                if transport is None:
                    images = images.to(ctx.device)
                else:
                    if images.nbytes != batch_bytes:
                        raise ValueError("Unexpected training image payload size")
                    images = transport.normalize(transport.copy(images))
                labels = labels.to(ctx.device)
            optimizer.zero_grad(set_to_none=True)
            with profile.record_scope("stage2_forward"), amp_autocast(ctx.device):
                if coverage_weight:
                    logits, kl, peak_kl = net(images, resolution, coverage=True,
                                              coverage_assignment=coverage_assignment)
                elif feature_teacher is not None:
                    logits, kl, feature_loss = net(images, resolution, feature_teacher=feature_teacher,
                                                   distill_patches=bool(lambda_pat), profile=profile)
                else:
                    logits, kl = net(images, resolution)
                ce = F.cross_entropy(logits.float(), labels)
                # Keep KL unweighted for reporting and the original graph at unit weight.
                if map_weight == 0:
                    loss = ce  # The straight-through gate still trains the selector.
                elif map_weight == 1:
                    loss = ce + kl
                else:
                    loss = ce + map_weight * kl
                if coverage_weight:
                    loss = loss + coverage_weight * peak_kl
                if feature_teacher is not None:
                    weighted = (lambda_cls or lambda_pat) * feature_loss
                    loss = loss + weighted
            with profile.record_scope("stage2_backward"):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if i == 0:
                    unused = [name for name, p in net.named_parameters()
                              if p.requires_grad and p.grad is None]
                    if unused:
                        raise RuntimeError(f"Missing Stage 2 gradients: {unused}")
                if grad_head is not None:
                    # DDP has reduced gradients. Measure without rescaling the head
                    # separately or changing the single global clipping operation.
                    head_norm = torch.nn.utils.get_total_norm(
                        [p.grad for p in grad_head.parameters() if p.grad is not None])
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            metrics = (ce.detach(), kl.detach(), norm.detach())
            if coverage_weight:
                metrics += (peak_kl.detach(),)
            if grad_head is not None:
                metrics += (head_norm.detach(),)
            if feature_teacher is not None:
                raw, scaled = feature_loss.detach(), weighted.detach()
                zero = torch.zeros_like(raw)
                metrics += (raw, zero, scaled, zero) if lambda_cls else (zero, raw, zero, scaled)
            scores = torch.stack(metrics).float()
            totals += scores
        report = i % 25 == 0 or i + 1 == steps
        perf = tracker.end_step(step, batch, force_sync=report)
        if benchmark and i == 0:
            cold = time.perf_counter() - start
        if report and diagnostic_steps is None:
            values = (all_reduce_sum(scores) / ctx.world_size).cpu().tolist()
            if not all(math.isfinite(x) for x in values):
                raise ValueError(f"Non-finite training metrics at update {step + 1}")
            if ctx.is_main:
                ce_v, kl_v, norm_v = values[:3]
                logged = dict(zip(fields, values[3:], strict=True))
                extra_log = "".join(f" {key}={value:.5f}" for key, value in logged.items())
                print(f"update={step + 1} grid={resolution} ce={ce_v:.5f} kl={kl_v:.5f} "
                      f"norm={norm_v:.4f}{extra_log}", flush=True)
                if is_wandb_active(run):
                    perf.update({f"train/{key}": value for key, value in logged.items()})
                    # W&B uses train/step as the shared x-axis for train/* and step timings.
                    run.log({"updates": step + 1, "train/step": step + 1,
                             "train/grid": resolution, "train/ce": ce_v,
                             "train/kl": kl_v, "train/grad_norm": norm_v, **perf})
    averages = (all_reduce_sum(totals) / (steps * ctx.world_size)).cpu().tolist()
    if not all(math.isfinite(x) for x in averages):
        raise ValueError("Non-finite epoch metrics")
    end = time.perf_counter()
    seconds = end - start
    extra = {}
    if benchmark:
        # A slow worker sets the pace. Reduce only after closing the timed window.
        times = torch.zeros(ctx.world_size, 3)
        times[ctx.rank] = torch.tensor([seconds, cold, end - warm_start])
        times = all_reduce_sum(times.to(ctx.device)).cpu()
        if not torch.isfinite(times).all() or not (times > 0).all():
            raise ValueError("Incomplete training timing on one or more ranks")
        seconds, cold, warm = times.amax(0).tolist()
        extra = dict(first_batch_seconds=cold, warm_seconds=warm,
                     warm_draws_per_second=(steps - 3) * batch / warm)
    extra.update(zip(fields, averages[3:], strict=True))
    return dict(epoch=epoch + 1, resolution=resolution, train_seconds=seconds,
                draws_per_second=batch * steps / seconds, ce=averages[0],
                kl=averages[1], grad_norm=averages[2], **extra)


def _resume_path(args):
    path = args.resume_output or args.output / "resume.pt"
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Resume output already exists: {path}")
    if any(path.resolve().is_relative_to((args.output / name).resolve())
           for name in ("weights.pt", "metrics.json")):
        raise ValueError("Resume output conflicts with a final run artifact")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _version(path):
    stat = path.lstat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _publish_checkpoint(state, path, *, previous=None):
    """Stage beside the destination. Only a previous epoch from this fit may be replaced."""
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        save_checkpoint_cpu(state, staged)
        version = _version(staged)
        if previous is None:
            # Claim the name atomically even if another job started during training.
            path.hardlink_to(staged)
        else:
            if _version(path) != previous:
                raise FileExistsError(f"Resume output changed during training: {path}")
            staged.replace(path)
        return version


def _pairing(model, sampler, epochs):
    """Fingerprint DDP's initial trainable state and the exact planned padded index order."""
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            data = parameter.detach().cpu().contiguous()
            digest.update(f"{name}\t{data.dtype}\t{tuple(data.shape)}\n".encode())
            digest.update(data.reshape(-1).view(torch.uint8).numpy())
    # DistributedSampler shuffles with its own epoch generator. Reconstruct each
    # rank's schedule without touching the loader, the live sampler or the RNG.
    schedule = copy(sampler)
    orders = []
    for epoch in epochs:
        order = hashlib.sha256()
        schedule.set_epoch(epoch)
        for rank in range(schedule.num_replicas):
            schedule.rank = rank
            order.update(json.dumps(list(schedule), separators=(",", ":")).encode())
        orders.append(order.hexdigest())
    return dict(initial_trainable_sha256=digest.hexdigest(), epoch_order_sha256=orders)


def fit(args, ctx, model, train, val, config, run, name):
    if ctx.is_main:
        resume_path = _resume_path(args)
        resume_version = None
    transport = None
    if "transport" in config:
        transport = ImageTransport(config["transport"], ctx.device)
        transport.verify()
    model.stop_task_gradient = config.get("stop_task_gradient", False)
    # Copy the original pretrained extractor before restoring any student state.
    # Keep the eval-only copy outside the DDP module, optimizer and checkpoints.
    feature_teacher = None
    if "lambda_cls" in config:
        feature_teacher = deepcopy(model.extractor).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=config["weight_decay"])
    scaler = make_grad_scaler(ctx.device)
    net = model
    if ctx.enabled:
        ids = [ctx.local_rank] if ctx.device.type == "cuda" else None
        net = DistributedDataParallel(model, device_ids=ids, broadcast_buffers=False)
    if args.final_grid != config.get("final_grid"):
        raise ValueError("Final grid must match the recorded branch config")
    history = restore(args.resume, config, model, optimizer, scaler, ctx)
    first = len(history)
    pairing = None
    if transport is not None and ctx.is_main:
        pairing = _pairing(model, train.sampler, range(first, args.epochs))
    separate = args.profile_after_training
    objective = dict(map_weight=config.get("map_weight", 1.0),
                     coverage_weight=config.get("coverage_weight", 0.0),
                     coverage_assignment=config.get("coverage_assignment"))
    # Instrument both matched FP32 arms, keeping legacy and coverage rows unchanged.
    if transport is not None and _fixed_pilot(args) and not args.coverage_weight:
        objective["grad_head"] = model.head
    if feature_teacher is not None:
        objective.update(feature_teacher=feature_teacher, lambda_cls=config["lambda_cls"],
                         lambda_pat=config["lambda_pat"])
    if separate and len(train) < 8:
        raise ValueError("Separate profiling needs three warmup and five active training batches")
    tracker = StepPerfTracker(device=ctx.device, warmup_steps=3, sync_every=25)
    profile = XProfCapture(device=ctx.device, run_name=name, start_step=3,
                           total_steps=(args.epochs - first) * len(train),
                           enabled=None if ctx.is_main and len(train) > 3 and not separate else False)
    with profile:
        for epoch in range(first, args.epochs):
            resolution = args.final_grid or resolution_at(args.arm, epoch, args.epochs)
            row = train_epoch(net, train, epoch, resolution, optimizer, scaler, ctx, run, tracker, profile,
                              benchmark=separate, transport=transport, **objective)
            started = time.perf_counter()
            val_hits = validate(model, val, ctx)
            ade = evaluate_recall(model, ctx, args.ade_root, args.batch_size, args.workers, k=config["k"])
            rng = capture_rng(ctx) if epoch + 1 < args.epochs else None
            if ctx.is_main:
                if not sum(ade["totals"]):
                    raise ValueError("No eligible ADE validation components")
                row.update(eval_seconds=time.perf_counter() - started,
                           val_top1_pct=100 * sum(val_hits) / len(val_hits),
                           ade_small_recall_pct=100 * sum(ade["hits"]) / sum(ade["totals"]),
                           nms_small_recall_pct=100 * sum(ade["nms_hits"]) / sum(ade["totals"]))
                if args.fresh_head:
                    row.update({f"ade_{key}": ade[key] for key in DIAGNOSTIC_FIELDS})
                history.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
                if is_wandb_active(run):
                    run.log({f"epoch/{k}": v for k, v in row.items()})
                weights = {part: getattr(model, part).state_dict() for part in PARTS}
                if rng is not None:
                    state = dict(config=config, history=history, weights=weights, rng=rng,
                                 optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
                    resume_version = _publish_checkpoint(state, resume_path, previous=resume_version)
                else:
                    _publish_checkpoint(weights, args.output / "weights.pt")
            if ctx.enabled:
                dist.barrier()

    nms_counters = model.compiled_nms.counters() if args.compile and ctx.is_main else None
    if separate:
        # Trace the same optimizer and collective path on every rank. None of these
        # eight diagnostic steps contribute to the checkpoint, epoch log or rates.
        profile = XProfCapture(device=ctx.device, run_name=name, start_step=3, active_steps=5,
                               total_steps=8, enabled=None if ctx.is_main else False)
        diagnostic = StepPerfTracker(device=ctx.device, warmup_steps=3)
        with profile:
            train_epoch(net, train, epoch, resolution, optimizer, scaler, ctx, None, diagnostic, profile,
                        diagnostic_steps=8, transport=transport, **objective)
        saved = load_state_dict_cpu(args.output / "weights.pt")
        for part in PARTS:
            getattr(model, part).load_state_dict(saved[part])
        model.eval()
    if not ctx.is_main:
        return
    timed = history[first:] if args.final_grid is not None else history
    seconds = sum(r["train_seconds"] for r in timed)
    final = {
        "final/val_top1_pct": row["val_top1_pct"],
        "final/ade_small_recall_pct": row["ade_small_recall_pct"],
        "final/nms_small_recall_pct": row["nms_small_recall_pct"],
        "final/train_seconds": seconds,
        "final/draws_per_second": len(timed) * config["draws_per_epoch"] / seconds,
    }
    if args.final_grid is not None:
        crowded = [i for i, total in enumerate(ade["totals"]) if total >= 6]
        hits = sum(ade["hits"][i] for i in crowded)
        total = sum(ade["totals"][i] for i in crowded)
        final.update({"final/ade_crowded_images": len(crowded), "final/ade_crowded_hits": hits,
                      "final/ade_crowded_components": total,
                      "final/ade_crowded_recall_pct": 100 * hits / total if total else 0.0})
    if args.fresh_head:
        final.update({f"final/ade_{key}": ade[key] for key in DIAGNOSTIC_FIELDS})
    weights_path = args.output / "weights.pt"
    metrics = dict(config=config, history=history, val_hits=val_hits, ade=ade, final=final,
                   checkpoint_sha256=fingerprint(weights_path), first_epoch=first,
                   wandb_url=run.url if is_wandb_active(run) else None)
    if pairing is not None:
        metrics["pairing"] = pairing
    if nms_counters is not None:
        metrics["nms_counters"] = nms_counters
    if separate:
        metrics["profile_after_training"] = True
    path = args.output / "metrics.json"
    encoded = json.dumps(metrics, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(f"Saved {path} {final}", flush=True)
    profile.log_to_wandb(run, perf_tracker=tracker, title=name, extra_metrics=final)
    if is_wandb_active(run):
        run.summary.update(final)
        run.save(str(path), base_path=str(args.output), policy="now")
        log_checkpoint_artifact(run, weights_path, artifact_prefix="stage2",
                                metadata={"sha256": metrics["checkpoint_sha256"], "arm": args.arm})


def train_stage2(args, ctx):
    if ctx.is_main:
        args.output.mkdir(parents=True, exist_ok=False)
    if ctx.enabled:
        dist.barrier()
    seed_all(args.seed, ctx.device)
    mode = args.transport or "fp32"
    train, val, info = make_loaders(args.root, rank=ctx.rank, world_size=ctx.world_size,
                                    batch_size=args.batch_size, workers=args.workers, seed=args.seed,
                                    pin_memory=ctx.device.type == "cuda", transport=mode)
    config = dict(**info, arm=args.arm, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                  world_size=ctx.world_size, k=72, lr=args.lr, weight_decay=0.01, map_weight=args.map_weight,
                  workers=args.workers, device=ctx.device.type, grid=37, nms_distance=args.nms_distance,
                  foveas=args.foveas,
                  steps_per_epoch=len(train), draws_per_epoch=len(train) * args.batch_size * ctx.world_size,
                  checkpoint_sha256=fingerprint(args.checkpoint))
    name = f"stage2-{args.arm}-seed{args.seed}-lambda{args.map_weight:g}"
    # Preserve legacy config and inputs unless explicitly selecting a new training mode.
    if (args.transport is not None or args.resume_output is not None or args.nms_distance != 2
            or args.coverage_weight or args.stop_task_gradient or args.lambda_cls or args.lambda_pat):
        config.update(transport=mode, batch_bytes=training_batch_bytes(mode, args.batch_size))
        name += f"-{mode}"
    if args.nms_distance != 2:
        name += f"-d{args.nms_distance}"
    if args.lambda_cls or args.lambda_pat:
        config.update(lambda_cls=args.lambda_cls, lambda_pat=args.lambda_pat)
        name += f"-cls{args.lambda_cls:g}-pat{args.lambda_pat:g}"
    if args.stop_task_gradient:
        config["stop_task_gradient"] = True
        name += "-stop-task-gradient"
    if args.coverage_weight:
        config.update(coverage_weight=args.coverage_weight, coverage_temperature=COVERAGE_TEMPERATURE)
        name += f"-coverage{args.coverage_weight:g}"
        if args.coverage_assignment is not None:
            config["coverage_assignment"] = args.coverage_assignment
            name += f"-{args.coverage_assignment}"
    if args.fresh_head:
        # Record the actual initialized tensors before logging or restoring a resume.
        model = Stage2Model(args.checkpoint, None, ctx.device, len(info["classes"]), k=config["k"],
                            foveas=args.foveas, fresh_head=True, seed=args.seed)
        config.update(head_init="fresh_v10_conv", initial_head_sha256=model.initial_head_sha256,
                      head_sha256=model.initial_head_sha256)
        name += f"-fresh-s{args.foveas}"
    else:
        config["head_sha256"] = fingerprint(args.head)
    if args.final_grid is not None:
        config.update(final_grid=args.final_grid, resume_sha256=fingerprint(args.resume))
        name += f"-g{args.final_grid}r{args.seed}"
    if args.native_nms:
        config["native_nms"] = True
        name += "-native-nms"
    if args.compile:
        config["compile"] = True
        name += "-compiled"
    with init_wandb_run(name=name, job_type="stage2", device=ctx.device, config=config,
                        tags=["imagenette", "curriculum", args.arm], enabled=ctx.is_main) as run:
        if args.fresh_head:
            seed_all(args.seed, ctx.device)  # Match training RNG across widths and ranks.
        else:
            model = Stage2Model(args.checkpoint, args.head, ctx.device, len(info["classes"]), k=config["k"],
                                nms_distance=config["nms_distance"])
        if args.native_nms:
            model.native_nms = True
            model.compile_nms = args.compile
        fit(args, ctx, model, train, val, config, run, name)


def main():
    args = parse_args()
    ctx = init_distributed()
    try:
        train_stage2(args, ctx)
        finish_distributed_run(ctx)
    except BaseException:
        cleanup_distributed()
        raise
    if ctx.backend != "tpu_dist":
        cleanup_distributed()


if __name__ == "__main__":
    main()
