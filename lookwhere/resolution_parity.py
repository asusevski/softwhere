"""SoftWhere experiment 1: TokenLearner resolution parity.

This runner compares the original low-resolution TokenLearner selector against
`tl_sr_mode=conv`, which gives the foveal maps the same pre-interpolation
super-resolution opportunity as LookWhere's MLP selector head.

Example:
  .venv/bin/python resolution_parity.py --tl-sr-mode conv --stage both --eval-ade20k
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from PIL import Image

from device_utils import (
    amp_autocast,
    cpu_state_dict,
    load_state_dict_cpu,
    maybe_compile,
    resolve_device,
    save_checkpoint_cpu,
    seed_all,
)
from modeling import LookWhereDownstream
from softwhere_experiment_utils import (
    DEFAULT_HIGH_RES,
    collect_image_paths,
    connected_components,
    default_ade_root,
    diversity_loss_from_head,
    foveal_maps_at_grid,
    image_transform,
    load_batch,
    mask_to_patch_labels,
    object_recall,
    select_per_map_topk,
    topk_mask,
    topk_set,
)
from wandb_xprof import (
    StepPerfTracker,
    XProfCapture,
    init_wandb_run,
    is_wandb_active,
    log_bar_comparison,
    log_checkpoint_artifact,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["distill", "eval", "both"], default="both")
    parser.add_argument("--checkpoint", default="lookwhere_dinov2.pt")
    parser.add_argument("--variant", choices=["v10", "v11"], default="v10")
    parser.add_argument("--num-tokens", type=int, default=4)
    parser.add_argument("--tl-agg", choices=["max", "mean", "logsumexp"], default="max")
    parser.add_argument("--tl-sr-mode", choices=["none", "conv"], default="conv")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--diversity", type=float, default=1.0)
    parser.add_argument("--n-images", type=int, default=64)
    parser.add_argument("--eval-images", type=int, default=200)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-glob", default=None)
    parser.add_argument("--distilled", default=None,
                        help="existing head checkpoint for --stage eval")
    parser.add_argument("--out", help="distilled checkpoint destination")
    parser.add_argument("--tag", default="")
    parser.add_argument("--eval-ade20k", action="store_true")
    parser.add_argument("--ade-root", default=str(default_ade_root()))
    parser.add_argument("--ade-images", type=int, default=500)
    parser.add_argument("--min-obj-patches", type=int, default=3)
    parser.add_argument("--max-obj-patches", type=int, default=25)
    parser.add_argument("--min-objects", type=int, default=3)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--compile", action="store_true",
                        help="compile student selector with torch.compile (backend='tpu' on TPU)")
    parser.add_argument("--xprof", dest="xprof", action="store_true", default=None,
                        help="enable XProf / PyTorch profiling capture")
    parser.add_argument("--no-xprof", dest="xprof", action="store_false",
                        help="disable XProf profiling capture")
    parser.add_argument("--wandb-name", default=None, help="optional explicit W&B run name")
    return parser.parse_args()


def make_model(args, device, k):
    return LookWhereDownstream(
        pretrained_params_path=args.checkpoint,
        high_res_size=DEFAULT_HIGH_RES,
        num_classes=0,
        k=k,
        is_cls=True,
        device=device,
        head_type="tokenlearner",
        num_tokens=args.num_tokens,
        tl_variant=args.variant,
        tl_agg=args.tl_agg,
        tl_sr_mode=args.tl_sr_mode,
    )


def output_name(args):
    sr = "sr" if args.tl_sr_mode == "conv" else "lowres"
    tag = f"_{args.tag}" if args.tag else ""
    return f"softwhere_head_{args.variant}_{sr}_div{args.diversity:g}{tag}.pt"


def default_run_name(args):
    if args.wandb_name:
        return args.wandb_name
    sr = "sr" if args.tl_sr_mode == "conv" else "lowres"
    tag = f"_{args.tag}" if args.tag else ""
    if args.stage == "eval" and args.distilled:
        return f"eval_{Path(args.distilled).stem}"
    return f"res_parity_{args.stage}_{args.variant}_{sr}_S{args.num_tokens}_div{args.diversity:g}{tag}"


def distill(args, device, grid, k, run, run_name):
    transform = image_transform(DEFAULT_HIGH_RES)
    paths = collect_image_paths(args.image_glob, args.n_images, include_ice_cream=args.image_glob is None)
    images = load_batch(paths, transform, device)
    print(f"distilling {args.variant}/{args.tl_sr_mode} on {len(paths)} images, k={k}")

    teacher = LookWhereDownstream(args.checkpoint, DEFAULT_HIGH_RES, 0, k, True, device, head_type="mlp")
    teacher.eval()
    with torch.no_grad():
        t_maps = []
        for i in range(0, len(images), args.batch_size):
            t_maps.append(teacher.selector(images[i:i + args.batch_size])["selector_map"])
        t_maps = torch.cat(t_maps)
    t_dist = F.softmax(t_maps / args.temp, dim=-1).detach()
    del teacher

    student = make_model(args, device, k)
    head = student.selector.head
    for p in student.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(True)
    student.selector.train()
    if args.compile:
        student.selector = maybe_compile(student.selector, device, enable=True)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)

    tracker = StepPerfTracker(device=device, warmup_steps=3, sync_every=max(1, args.log_every))
    final_loss = 0.0
    final_kl = 0.0
    final_div = 0.0

    with XProfCapture(device=device, run_name=f"{run_name}_distill", total_steps=args.steps, enabled=args.xprof) as xprof:
        for step in range(args.steps):
            tracker.start_step(measure_from=xprof.end_step_exclusive)
            with xprof.step_context(step, label="distill_step"):
                idx = torch.randint(0, len(images), (args.batch_size,), device=device)
                with amp_autocast(device, dtype=torch.bfloat16):
                    s_map = student.selector(images[idx])["selector_map"]
                    kl_loss = F.kl_div(
                        F.log_softmax(s_map / args.temp, dim=-1),
                        t_dist[idx],
                        reduction="batchmean",
                    )
                    div_loss = diversity_loss_from_head(head) if args.diversity > 0 else kl_loss.new_tensor(0.0)
                    loss = kl_loss + args.diversity * div_loss
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            is_log_step = (args.log_every > 0 and step % args.log_every == 0) or step == args.steps - 1
            step_perf = tracker.end_step(step, args.batch_size, force_sync=is_log_step)

            if is_log_step:
                final_loss = float(loss.detach().float().item())
                final_kl = float(kl_loss.detach().float().item())
                final_div = float(div_loss.detach().float().item())
                gn = float(grad_norm.detach().float().item())
                if step % 50 == 0 or step == args.steps - 1:
                    print(f"  step {step:4d}  loss={final_loss:.5f}  ({step_perf['perf/step_ms']:.1f} ms)")
                if is_wandb_active(run):
                    wandb.log({
                        "train/step": step,
                        "train/loss": final_loss,
                        "train/kl_loss": final_kl,
                        "train/div_loss": final_div,
                        "train/grad_norm": gn,
                        "train/lr": opt.param_groups[0]["lr"],
                        **step_perf,
                    })

        xprof.log_to_wandb(run, perf_tracker=tracker, title=f"{run_name} (distill)")

    out = args.out or output_name(args)
    save_checkpoint_cpu(cpu_state_dict(head), out)
    print(f"saved {out}")

    if is_wandb_active(run):
        final_metrics = {
            "final/train_loss": final_loss,
            "final/kl_loss": final_kl,
            "final/div_loss": final_div,
            "final/distill_images": len(paths),
        }
        wandb.log(final_metrics)
        run.summary.update(final_metrics)
        log_checkpoint_artifact(
            run,
            out,
            artifact_prefix="softwhere-head",
            metadata={
                "variant": args.variant,
                "num_tokens": args.num_tokens,
                "tl_sr_mode": args.tl_sr_mode,
                "diversity": args.diversity,
                "steps": args.steps,
                "final_loss": final_loss,
            },
        )
    return out


def evaluate_teacher_agreement(args, device, k, distilled, run):
    transform = image_transform(DEFAULT_HIGH_RES)
    paths = collect_image_paths(args.image_glob, args.eval_images, include_ice_cream=False)
    print(f"teacher-agreement eval on {len(paths)} images")

    teacher = LookWhereDownstream(args.checkpoint, DEFAULT_HIGH_RES, 0, k, True, device, head_type="mlp")
    student = make_model(args, device, k)
    student.selector.head.load_state_dict(load_state_dict_cpu(distilled))
    teacher.eval()
    student.eval()

    recalls, ious, rand_recalls, overlaps = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(paths), args.batch_size):
            batch = load_batch(paths[i:i + args.batch_size], transform, device)
            t_map = teacher.selector(batch)["selector_map"]
            s_map = student.selector(batch)["selector_map"]
            t_mask = topk_mask(t_map, k)
            s_mask = topk_mask(s_map, k)
            r_mask = topk_mask(torch.rand_like(s_map), k)
            inter = (s_mask & t_mask).sum(-1).float()
            union = (s_mask | t_mask).sum(-1).float()
            recalls.append((inter / k).cpu())
            ious.append((inter / union).cpu())
            rand_recalls.append(((r_mask & t_mask).sum(-1).float() / k).cpu())
            overlaps.append(float(diversity_loss_from_head(student.selector.head).detach().cpu()))

    mean_recall = float(torch.cat(recalls).mean().item())
    mean_iou = float(torch.cat(ious).mean().item())
    mean_rand = float(torch.cat(rand_recalls).mean().item())
    mean_overlap = float(np.mean(overlaps))

    print("\n--- teacher agreement ---")
    print(f"SoftWhere recall: {mean_recall:.3f}")
    print(f"SoftWhere IoU:    {mean_iou:.3f}")
    print(f"random recall:    {mean_rand:.3f}")
    print(f"map overlap:      {mean_overlap:.3f}  (lower is more diverse)")

    if is_wandb_active(run):
        metrics = {
            "eval/teacher_recall": mean_recall,
            "eval/teacher_iou": mean_iou,
            "eval/random_recall": mean_rand,
            "eval/map_overlap": mean_overlap,
            "eval/agreement_images": len(paths),
        }
        wandb.log(metrics)
        run.summary.update(metrics)
        log_bar_comparison(
            run,
            chart_key="eval/teacher_agreement_chart",
            table_key="eval/teacher_agreement_table",
            title=f"Teacher Agreement — {Path(distilled).stem}",
            ylabel="Score",
            labels=["SoftWhere recall", "SoftWhere IoU", "Random recall", "Map overlap"],
            values=[mean_recall, mean_iou, mean_rand, mean_overlap],
        )


def evaluate_ade20k(args, device, grid, k, distilled, run, run_name, capture_xprof=False):
    ade_root = Path(args.ade_root)
    img_paths = sorted(glob.glob(str(ade_root / "images/validation/*.jpg")))[:args.ade_images]
    if not img_paths:
        raise SystemExit(f"no ADE20K validation images found under {ade_root}")
    transform = image_transform(DEFAULT_HIGH_RES)
    teacher = LookWhereDownstream(args.checkpoint, DEFAULT_HIGH_RES, 0, k, True, device, head_type="mlp")
    student = make_model(args, device, k)
    student.selector.head.load_state_dict(load_state_dict_cpu(distilled))
    teacher.eval()
    student.eval()

    acc = {"lookwhere": [], "softwhere_agg": [], "softwhere_multifoveal": [], "random": []}
    n_multi = 0
    rng = torch.Generator().manual_seed(0)
    tracker = StepPerfTracker(device=device, warmup_steps=3, sync_every=50)
    xprof_enabled = args.xprof if capture_xprof else False

    with XProfCapture(
        device=device,
        run_name=f"{run_name}_ade20k",
        total_steps=max(1, min(len(img_paths), 60)),
        enabled=xprof_enabled,
        start_step=5,
        active_steps=10,
    ) as xprof:
        with torch.no_grad():
            for path in img_paths:
                mask_path = ade_root / "annotations/validation" / Path(path).with_suffix(".png").name
                labels = mask_to_patch_labels(Image.open(mask_path), DEFAULT_HIGH_RES)
                comps = connected_components(labels, args.min_obj_patches, args.max_obj_patches)
                if len(comps) < args.min_objects:
                    continue
                step_idx = n_multi
                n_multi += 1
                tracker.start_step()
                with xprof.step_context(step_idx, label="ade20k_eval_step"):
                    x = load_batch([path], transform, device)
                    single = teacher.selector(x)["selector_map"][0]
                    agg = student.selector(x)["selector_map"][0]
                    maps_s = foveal_maps_at_grid(student.selector.head, grid)[0]
                tracker.end_step(step_idx, 1)
                random_scores = torch.rand(grid * grid, generator=rng)

                acc["lookwhere"].append(object_recall(comps, topk_set(single, k)))
                acc["softwhere_agg"].append(object_recall(comps, topk_set(agg, k)))
                acc["softwhere_multifoveal"].append(object_recall(comps, select_per_map_topk(maps_s, k)))
                acc["random"].append(object_recall(comps, topk_set(random_scores, k)))

        if capture_xprof:
            xprof.log_to_wandb(run, perf_tracker=tracker, title=f"{run_name} (ADE20K eval)")

    print(f"\nADE20K multi-object images: {n_multi}/{len(img_paths)}")
    print("--- object-level coverage recall ---")
    means = {key: float(np.mean(values)) if values else float("nan") for key, values in acc.items()}
    for key, val in means.items():
        print(f"{key:24s} {val:.3f}")

    if is_wandb_active(run):
        metrics = {
            "eval/ade20k_n_multi": n_multi,
            "eval/ade20k_n_total": len(img_paths),
            "eval/ade20k_lookwhere": means["lookwhere"],
            "eval/ade20k_softwhere_agg": means["softwhere_agg"],
            "eval/ade20k_softwhere_multifoveal": means["softwhere_multifoveal"],
            "eval/ade20k_random": means["random"],
            "eval/ade20k_margin_vs_lookwhere": means["softwhere_multifoveal"] - means["lookwhere"],
        }
        wandb.log(metrics)
        run.summary.update(metrics)
        log_bar_comparison(
            run,
            chart_key="eval/ade20k_coverage_chart",
            table_key="eval/ade20k_coverage_table",
            title=f"ADE20K Multi-Object Coverage Recall — {Path(distilled).stem}",
            ylabel="Object-Level Coverage Recall",
            labels=list(means.keys()),
            values=list(means.values()),
            baseline_value=means["lookwhere"],
            baseline_label="LookWhere baseline",
        )


def main():
    args = parse_args()
    device = resolve_device()
    if args.seed is not None:
        seed_all(args.seed, device)
    grid = DEFAULT_HIGH_RES // 14
    k = int(0.10 * grid * grid)
    distilled = args.distilled
    run_name = default_run_name(args)

    cfg = {
        **{key: val for key, val in vars(args).items() if key != "image_glob"},
        "checkpoint": Path(args.checkpoint).name if args.checkpoint else None,
        "distilled": Path(args.distilled).name if args.distilled else None,
        "grid": grid,
        "k": k,
        "high_res": DEFAULT_HIGH_RES,
    }
    job_type = f"resolution-parity-{args.stage}"
    tags = [f"variant:{args.variant}", f"sr:{args.tl_sr_mode}", f"S:{args.num_tokens}", f"div:{args.diversity:g}"]

    with init_wandb_run(name=run_name, job_type=job_type, device=device, config=cfg, tags=tags) as run:
        if args.stage in ("distill", "both"):
            distilled = distill(args, device, grid, k, run, run_name)
        if args.stage in ("eval", "both"):
            if not distilled:
                raise SystemExit("--distilled is required for --stage eval")
            evaluate_teacher_agreement(args, device, k, distilled, run)
            if args.eval_ade20k:
                evaluate_ade20k(
                    args,
                    device,
                    grid,
                    k,
                    distilled,
                    run,
                    run_name,
                    capture_xprof=(args.stage == "eval"),
                )


if __name__ == "__main__":
    main()
