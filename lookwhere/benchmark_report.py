"""Publish paired measurements and charts from completed benchmarks."""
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
                if workers != "w4":
                    comparisons.append(f"{model}-w4-device-b{batch}")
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


def completed_cases(directories):
    rows, sources = {}, {}
    for directory in directories:
        with (directory / "summary.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["status"] != "ok":
                    continue
                name = row["case"]
                if not re.fullmatch(r"[a-z0-9-]+", name):
                    raise ValueError("invalid case name")
                if name in rows:
                    raise ValueError(f"ambiguous comparison, two successful runs for {name}")
                rows[name] = row
                sources[name] = directory
    return rows, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="original sweep followed by retries or extra cases")
    args = parser.parse_args()
    directories = [path.resolve() for path in args.directories]
    directory = directories[0]
    rows, sources = completed_cases(directories)
    pairs = list(paired_cases(rows))
    if not pairs:
        parser.error("no completed pairs found in summary.csv")
    group = os.environ.get("WANDB_GROUP") or directory.name
    classifier = any(name.startswith(("lookwhere-w", "otl-w")) for name in rows)
    csv_path = directory / "summary.csv"
    if len(directories) > 1 or classifier:
        csv_path = directory / "comparison.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
            writer.writeheader()
            writer.writerows(rows.values())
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
                paths = [next((sources[name] / "profiles").glob(f"{name}_*/{key}.png"),
                              sources[name] / name / "xprof" / f"{key}.png") for name in names]
                if all(path.is_file() for path in paths):
                    chart.add_data(*names, *(wandb.Image(str(path)) for path in paths))
        run.log({"compare/throughput": table, **{f"compare/{k}": v for k, v in charts.items() if v.data}})
        if classifier:
            for field, title in [("perf/window_imgs_per_sec", "Global images/s"),
                                 ("xprof/duty_cycle_pct", "Rank-zero TPU duty (%)")]:
                data = [[name, float(row[field])] for name, row in rows.items() if row.get(field)]
                if data:
                    values = wandb.Table(columns=["case", "value"], data=data)
                    run.log({f"compare/{field.split('/')[-1]}": wandb.plot.bar(values, "case", "value", title=title)})
        run.save(str(csv_path), base_path=str(directory), policy="now")


if __name__ == "__main__":
    main()
