"""Phase 2. Run isolated processes so compilation and profiler state never cross cases."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FIELDS = [
    "case", "status", "device", "run_id", "perf/window_imgs_per_sec",
    "perf/overall_imgs_per_sec", "perf/total_wall_s", "perf/p50_step_ms",
    "perf/p95_step_ms", "xprof/duty_cycle_pct", "xprof/peak_hbm_gib",
    "xprof/roofline_efficiency_pct", "input/cache_gib", "input/setup_s",
    "input/setup_and_loop_s", "input/setup_and_loop_imgs_per_sec",
]


def cases(args, output):
    for task in args.tasks:
        if task in ("distill", "e2e"):
            for batch in args.batches:
                for mode in args.modes:
                    name = f"{task}-{mode}-b{batch}"
                    flags = ["--steps", str(args.steps), "--seed", str(args.seed),
                             "--batch-size", str(batch)]
                    if mode == "compiled":
                        flags.append("--compile")
                    if task == "distill":
                        yield name, ["resolution_parity.py", "--stage", "distill",
                                     "--out", str(output / f"{name}.pt"), *flags]
                    else:
                        for inputs in args.input_modes:
                            case = name if inputs == "auto" else f"e2e-{mode}-{inputs}-b{batch}"
                            yield case, ["mini_end_to_end.py", "--lambda-div", "0",
                                         "--init-head", "softwhere_head_v10_sr_div0.pt",
                                         "--input-mode", inputs,
                                         "--out", str(output / f"{case}.pt"), *flags]
        else:
            for batch in args.eval_batches:
                name = f"{task}-b{batch}"
                flags = ["--eval-batch-size", str(batch), "--n-images", str(args.images)]
                head = "softwhere_head_v10_sr_div1.pt"
                if task == "policy":
                    yield name, ["selection_policy_ablation.py", "--distilled", head,
                                 "--tl-sr-mode", "conv", *flags]
                else:
                    yield name, ["nms_robustness_sweep.py", "--head", f"div1,{head},4,v10,conv",
                                 "--out-csv", str(output / f"{name}.csv"), *flags]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = ["distill", "e2e", "policy", "nms"]
    parser.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
    parser.add_argument("--modes", nargs="+", choices=["eager", "compiled"], default=["eager", "compiled"])
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 32, 64])
    parser.add_argument("--input-modes", nargs="+", choices=["auto", "device", "stream"],
                        default=["auto"], help="mini E2E image loading strategies")
    parser.add_argument("--eval-batches", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--steps", type=int, default=75)
    parser.add_argument("--images", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(*args.batches, *args.eval_batches, args.images) < 1 or args.steps < 26:
        parser.error("positive sizes and at least 26 training steps required")
    stamp = datetime.now(timezone.utc).strftime("phase2-%Y%m%dT%H%M%S%fZ")
    output = HERE.parent / "personal" / "benchmarks" / stamp
    plan = list(cases(args, output))
    if len({name for name, _ in plan}) != len(plan):
        parser.error("duplicate benchmark case")
    if not args.dry_run:
        output.mkdir(parents=True)
        print(f"Results: {output}", flush=True)
    failures = []
    for name, flags in plan:
        command = [sys.executable, *flags, "--wandb-name", name]
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        result = output / f"{name}.json"
        env = dict(os.environ, WANDB_GROUP=os.getenv("WANDB_GROUP") or stamp, WANDB_NAME=name,
                   SOFTWHERE_BENCHMARK_RESULT=str(result), SOFTWHERE_XPROF_DIR=str(output / "profiles"))
        proc = subprocess.run(command, cwd=HERE, env=env)
        data = json.loads(result.read_text()) if result.exists() else {}
        metric = "perf/window_imgs_per_sec" if "--steps" in flags else "perf/overall_imgs_per_sec"
        ok = proc.returncode == 0 and data.get(metric, 0) > 0
        if not ok:
            failures.append(name)
        row = dict(data, case=name, status="ok" if ok else "failed")
        with (output / "summary.csv").open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(f"{name}: {row['status']} {metric}={row.get(metric)}", flush=True)
    if failures:
        raise SystemExit("Failed or missing measurements: " + ", ".join(failures))


if __name__ == "__main__":
    main()
