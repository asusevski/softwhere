"""Publish paired measurements and charts from one benchmark directory."""
import argparse
import csv
import os
import re
from pathlib import Path

import wandb

from wandb_xprof import init_wandb_run, is_wandb_active

CHARTS = ["xprof_dashboard", "xprof_roofline", "perf_step_latency"]


def paired_cases(rows):
    """Match by task and batch for training, or compare to batch 1 for evaluation."""
    for name, case in rows.items():
        task, batch = name.rsplit("-b", 1)
        if task.startswith(("lookwhere-w", "otl-w")):
            model, workers, mode = task.split("-")
            # Compare against the smoke batch, then isolate workers and transfer format.
            comparisons = [f"{model}-w0-host-b4"]
            if mode == "device":
                comparisons.append(f"{model}-{workers}-host-b{batch}")
            elif workers != "w0":
                comparisons.append(f"{model}-w0-host-b{batch}")
            for other in dict.fromkeys(comparisons):
                if other != name and other in rows:
                    yield rows[other], case, "perf/window_imgs_per_sec"
            continue
        if task.endswith("-device"):
            baseline = f"{task.removesuffix('-device')}-stream-b{batch}"
            metric = "perf/window_imgs_per_sec"
        elif task.endswith("-compiled"):
            baseline = f"{task.removesuffix('-compiled')}-eager-b{batch}"
            metric = "perf/window_imgs_per_sec"
        elif task in ("nms", "policy") and batch != "1":
            baseline = f"{task}-b1"
            metric = "perf/overall_imgs_per_sec"
        else:
            continue
        if baseline in rows:
            yield rows[baseline], case, metric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    with (directory / "summary.csv").open() as stream:
        rows = {row["case"]: row for row in csv.DictReader(stream) if row["status"] == "ok"}
    if any(not re.fullmatch(r"[a-z0-9-]+", name) for name in rows):
        parser.error("invalid case name")
    pairs = list(paired_cases(rows))
    if not pairs:
        parser.error("no completed pairs found in summary.csv")
    group = os.environ.get("WANDB_GROUP") or directory.name
    classifier = any(name.startswith(("lookwhere-w", "otl-w")) for name in rows)
    name = "classifier-comparison" if classifier else "phase2-comparison"
    with init_wandb_run(name=name, job_type="benchmark-report", device="cpu",
                        group=group, config={"source_runs": [row["run_id"] for row in rows.values()]}) as run:
        if not is_wandb_active(run):
            raise SystemExit("Enable W&B to publish the comparison")
        columns = ["baseline", "candidate", "metric", "baseline_img_s", "candidate_img_s",
                   "throughput_ratio", "baseline_wall_s", "candidate_wall_s"]
        columns.extend(["baseline_setup_and_loop_s", "candidate_setup_and_loop_s"])
        table = wandb.Table(columns=columns)
        charts = {key: wandb.Table(columns=["baseline", "candidate", "baseline_chart", "candidate_chart"])
                  for key in CHARTS}
        for base, case, metric in pairs:
            names = [base["case"], case["case"]]
            before, after = float(base[metric]), float(case[metric])
            totals = [float(row["input/setup_and_loop_s"]) if row.get("input/setup_and_loop_s") else None
                      for row in (base, case)]
            table.add_data(*names, metric, before, after, after / before,
                           float(base["perf/total_wall_s"]), float(case["perf/total_wall_s"]), *totals)
            for key, chart in charts.items():
                paths = [next((directory / "profiles").glob(f"{name}_*/{key}.png"),
                              directory / name / "xprof" / f"{key}.png") for name in names]
                if all(path.is_file() for path in paths):
                    chart.add_data(*names, *(wandb.Image(str(path)) for path in paths))
        run.log({"compare/throughput": table, **{f"compare/{k}": v for k, v in charts.items() if v.data}})
        run.save(str(directory / "summary.csv"), base_path=str(directory), policy="now")


if __name__ == "__main__":
    main()
