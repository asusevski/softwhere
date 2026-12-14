"""SoftWhere experiment 2: selection-policy ablation on ADE20K coverage.

This script keeps the selector weights fixed and changes only how the foveal
maps are converted into k selected high-resolution patches.

Example:
  .venv/bin/python selection_policy_ablation.py \
    --distilled softwhere_head_v10_sr_div1.pt --tl-sr-mode conv
"""
import argparse
import glob
import math
from pathlib import Path

import numpy as np
import torch
import wandb

from device_utils import load_state_dict_cpu, resolve_device
from modeling import LookWhereDownstream
from softwhere_experiment_utils import (
    DEFAULT_HIGH_RES,
    add_eval_batch_size,
    ade_examples,
    ade_predictions,
    default_ade_root,
    object_recall,
    select_distance_penalty,
    select_per_map_nms,
    select_per_map_topk,
    topk_set,
)
from wandb_xprof import (
    StepPerfTracker,
    XProfCapture,
    init_wandb_run,
    is_wandb_active,
    log_bar_comparison,
)


def parse_args():
    parser = argparse.ArgumentParser()
    add_eval_batch_size(parser)
    parser.add_argument("--checkpoint", default="lookwhere_dinov2.pt")
    parser.add_argument("--distilled", required=True)
    parser.add_argument("--variant", choices=["v10", "v11"], default="v10")
    parser.add_argument("--num-tokens", type=int, default=4)
    parser.add_argument("--tl-agg", choices=["max", "mean", "logsumexp"], default="max")
    parser.add_argument("--tl-sr-mode", choices=["none", "conv"], default="none")
    parser.add_argument("--ade-root", default=str(default_ade_root()))
    parser.add_argument("--n-images", type=int, default=500)
    parser.add_argument("--k-ratio", type=float, default=0.10)
    parser.add_argument("--min-obj-patches", type=int, default=3)
    parser.add_argument("--max-obj-patches", type=int, default=25)
    parser.add_argument("--min-objects", type=int, default=3)
    parser.add_argument("--nms-dist", type=int, default=2)
    parser.add_argument("--distance-penalty", type=float, default=0.25)
    parser.add_argument("--distance-radius", type=int, default=3)
    parser.add_argument("--policies", nargs="+", default=[
        "lookwhere_single",
        "softwhere_agg",
        "per_map_topk",
        "per_map_nms",
        "distance_penalty",
        "random",
    ])
    parser.add_argument("--xprof", dest="xprof", action="store_true", default=None)
    parser.add_argument("--no-xprof", dest="xprof", action="store_false")
    parser.add_argument("--wandb-name", default=None)
    return parser.parse_args()


def make_student(args, device, k):
    model = LookWhereDownstream(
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
    model.selector.head.load_state_dict(load_state_dict_cpu(args.distilled))
    model.eval()
    return model


def main():
    args = parse_args()
    device = resolve_device()
    grid = DEFAULT_HIGH_RES // 14
    num_patches = grid * grid
    k = int(args.k_ratio * num_patches)

    ade_root = Path(args.ade_root)
    img_paths = sorted(glob.glob(str(ade_root / "images/validation/*.jpg")))[:args.n_images]
    if not img_paths:
        raise SystemExit(f"no ADE20K validation images found under {ade_root}")

    run_name = args.wandb_name or f"policy_ablation_{Path(args.distilled).stem}"
    cfg = {
        **vars(args),
        "checkpoint": Path(args.checkpoint).name,
        "distilled": Path(args.distilled).name,
        "grid": grid,
        "k": k,
        "num_patches": num_patches,
    }

    with init_wandb_run(
        name=run_name,
        job_type="selection-policy-ablation",
        device=device,
        config=cfg,
        tags=[f"variant:{args.variant}", f"sr:{args.tl_sr_mode}", f"S:{args.num_tokens}"],
    ) as run:
        lookwhere = LookWhereDownstream(args.checkpoint, DEFAULT_HIGH_RES, 0, k, True, device, head_type="mlp")
        softwhere = make_student(args, device, k)
        lookwhere.eval()

        scores = {policy: [] for policy in args.policies}
        rng = torch.Generator().manual_seed(0)
        tracker = StepPerfTracker(device=device, warmup_steps=3, sync_every=50)

        examples = ade_examples(img_paths, args)
        n_multi = len(examples)
        with XProfCapture(
            device=device,
            run_name=run_name,
            total_steps=math.ceil(n_multi / args.eval_batch_size),
            enabled=args.xprof,
            start_step=5,
            active_steps=10,
        ) as xprof:
            predictions = ade_predictions(
                examples, args.eval_batch_size, device, lookwhere, {"student": softwhere},
                tracker, xprof, "policy_ablation_step",
            )
            for comps, lw_scores, students in predictions:
                sw_scores, maps_s = students["student"]
                random_scores = torch.rand(num_patches, generator=rng)

                selections = {
                    "lookwhere_single": topk_set(lw_scores, k),
                    "softwhere_agg": topk_set(sw_scores, k),
                    "per_map_topk": select_per_map_topk(maps_s, k),
                    "per_map_nms": select_per_map_nms(maps_s, k, grid, args.nms_dist),
                    "distance_penalty": select_distance_penalty(
                        sw_scores, k, grid, args.distance_penalty, args.distance_radius),
                    "random": topk_set(random_scores, k),
                }
                for policy in args.policies:
                    scores[policy].append(object_recall(comps, selections[policy]))

            xprof.log_to_wandb(run, perf_tracker=tracker, title=run_name)

        print(f"ADE20K multi-object images evaluated: {n_multi}/{len(img_paths)}")
        print(f"k={k}/{num_patches}, S={args.num_tokens}, tl_sr_mode={args.tl_sr_mode}")
        print("\npolicy,object_recall")
        means = {}
        for policy in args.policies:
            val = float(np.mean(scores[policy])) if scores[policy] else float("nan")
            means[policy] = val
            print(f"{policy},{val:.4f}")

        if is_wandb_active(run):
            lw_base = means.get("lookwhere_single")
            best_policy = max(means, key=lambda p: means[p])
            metrics = {
                "eval/n_multi": n_multi,
                "eval/n_total": len(img_paths),
                "eval/best_policy": best_policy,
                "eval/best_recall": means[best_policy],
            }
            for policy, val in means.items():
                metrics[f"eval/policy/{policy}"] = val
                if lw_base is not None:
                    metrics[f"eval/delta_vs_lookwhere/{policy}"] = val - lw_base
            if lw_base is not None:
                metrics["eval/best_margin_vs_lookwhere"] = means[best_policy] - lw_base
            wandb.log(metrics)
            run.summary.update(metrics)
            log_bar_comparison(
                run,
                chart_key="eval/policy_ablation_chart",
                table_key="eval/policy_ablation_table",
                title=f"Selection-Policy Ablation (ADE20K) — {Path(args.distilled).stem}",
                ylabel="Object-Level Coverage Recall",
                labels=list(means.keys()),
                values=list(means.values()),
                baseline_value=lw_base,
                baseline_label="LookWhere single-map",
            )


if __name__ == "__main__":
    main()
