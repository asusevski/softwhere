"""Benchmark Imagenette training on a single four-chip TPU VM."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess

import yaml

from benchmark import FIELDS

ROOT = Path(__file__).resolve().parents[1]
OTL = ROOT / "Open-TokenLearner"
TRACE_START = 4
TRACE_STEPS = 6
CHIPS = 4


def case_spec(value):
    """A case specifies per-chip batch, loader workers per rank and normalization."""
    try:
        batch, workers, mode = value.split(":")
        batch, workers = int(batch), int(workers)
        if batch < 1 or workers < 0 or mode not in ("host", "device"):
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected BATCH:WORKERS:host or BATCH:WORKERS:device") from exc
    return batch, workers, mode


def validation_subset(source, target):
    """Use the entire train split and the same 8 validation images per class as PR #4."""
    classes = sorted(p for p in (source / "train").iterdir() if p.is_dir())
    if len(classes) != 10:
        raise ValueError("Expected the ten Imagenette training classes")
    target.mkdir()
    (target / "train").symlink_to(source / "train", target_is_directory=True)
    for folder in classes:
        images = sorted((source / "val" / folder.name).glob("*.JPEG"))[:8]
        if len(images) != 8:
            raise ValueError(f"Missing validation images for {folder.name}")
        dest = target / "val" / folder.name
        dest.mkdir(parents=True)
        for image in images:
            (dest / image.name).symlink_to(image)


def command(task, case, output, steps, dry_run):
    batch, workers, mode = case
    name = f"{task}-w{workers}-{mode}-b{batch}"
    dataset = output / "images"
    launcher = str(ROOT / "tpu/run_tpu_dist.sh")
    if task == "lookwhere":
        flags = ["lookwhere/finetune_imagenet.py", "--image-folder", str(dataset),
                 "--checkpoint", "lookwhere/lookwhere_dinov2.pt", "--num-classes", "10",
                 "--epochs", "1", "--steps-per-epoch", str(steps), "--batch-size", str(batch),
                 "--num-workers", str(workers), "--log-every", "10", "--wandb-name", name,
                 "--log-file", str(output / f"{name}.txt")]
        if mode == "device":
            flags.append("--device-normalize")
    else:
        path = output / f"{name}.yaml"
        if not dry_run:
            cfg = yaml.safe_load((OTL / "configs/vit_b16_imagenette.yaml").read_text())
            cfg["data"].update(root=str(dataset), num_workers=workers, device_normalize=mode == "device")
            cfg["train"].update(epochs=1, warmup_epochs=0, batch_size=batch, steps_per_epoch=steps)
            cfg["eval"]["batch_size"] = batch
            cfg["wandb"].update(project="softwhere", log_freq=10)
            path.write_text(yaml.safe_dump(cfg))
        flags = ["Open-TokenLearner/train.py", "--config", str(path), "--run-name", name,
                 "--output", str(output / name)]
    return name, [launcher, *flags, "--xprof"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = ["lookwhere", "otl"]
    parser.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
    parser.add_argument("--data", type=Path, default=OTL / "data/imagenette2-320")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--cases", nargs="+", type=case_spec, metavar="BATCH:WORKERS:MODE",
                        default=[(4, 0, "host"), (32, 0, "host"), (32, 4, "host"),
                                 (32, 4, "device"), (64, 4, "host"), (64, 4, "device")])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.steps <= TRACE_START + TRACE_STEPS:
        parser.error("need at least one update after the trace")
    if len(set(args.cases)) != len(args.cases) or len(set(args.tasks)) != len(args.tasks):
        parser.error("duplicate benchmark case")

    stamp = datetime.now(timezone.utc).strftime("phase4-%Y%m%dT%H%M%S%fZ")
    output = ROOT / "personal/benchmarks" / stamp
    if not args.dry_run:
        output.mkdir(parents=True)
        print(f"Results: {output}", flush=True)
        validation_subset(args.data.resolve(), output / "images")
    failures = []
    for case in args.cases:
        for task in args.tasks:
            name, cmd = command(task, case, output, args.steps, args.dry_run)
            print(name, shlex.join(cmd), flush=True)
            if args.dry_run:
                continue
            result = output / f"{name}.json"
            env = dict(os.environ, SOFTWHERE_BACKEND="tpu", WANDB_NAME=name,
                       WANDB_GROUP=os.environ.get("WANDB_GROUP") or stamp,
                       SOFTWHERE_BENCHMARK_RESULT=str(result), SOFTWHERE_XPROF_DIR=str(output / "profiles"),
                       SOFTWHERE_XPROF_START_STEP=str(TRACE_START), SOFTWHERE_XPROF_STEPS=str(TRACE_STEPS))
            env.setdefault("OMP_NUM_THREADS", "2")
            with (output / f"{name}.log").open("w") as log:
                proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            data = json.loads(result.read_text()) if result.is_file() else {}
            expected = (args.steps - TRACE_START - TRACE_STEPS) * case[0] * CHIPS
            ok = (proc.returncode == 0 and data.get("perf/window_images") == expected
                  and data.get("perf/window_imgs_per_sec", 0) > 0)
            if not ok:
                failures.append(name)
            row = dict(data, case=name, status="ok" if ok else "failed")
            with (output / "summary.csv").open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS + ["perf/window_images", "perf/window_wall_s"],
                                        extrasaction="ignore")
                if stream.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            print(f"{name}: {row['status']} images/s={data.get('perf/window_imgs_per_sec')}", flush=True)
    if failures:
        raise SystemExit("Failed or incomplete cases: " + ", ".join(failures))


if __name__ == "__main__":
    main()
