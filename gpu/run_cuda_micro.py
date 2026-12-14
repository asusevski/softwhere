"""Two independent single-GPU diagnostic arms; --dry-run needs only Python."""
import argparse
import glob
import json
import os
import random
from pathlib import Path
import shlex
import subprocess
import sys
from datetime import datetime, timezone


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-glob", default=str(root / "Open-TokenLearner/data/imagenette2-320/train/*/*.JPEG"),
                        help="quoted training glob (default: Imagenette from make prepare-cuda)")
    parser.add_argument("--checkpoint", type=Path, default=root / "lookwhere/lookwhere_dinov2.pt")
    parser.add_argument("--ade-root", type=Path, default=root / "lookwhere/ade_data/ADEChallengeData2016")
    parser.add_argument("--gpus", nargs=2, default=["0", "1"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-images", type=int, default=128)
    parser.add_argument("--eval-images", type=int, default=100)
    parser.add_argument("--distill-steps", type=int, default=100)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=root / "personal/cuda_micro" /
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in ("n_images", "eval_images", "distill_steps", "steps", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.gpus[0] == args.gpus[1]:
        parser.error("choose two distinct GPUs")
    out = args.out.resolve()
    checkpoint = args.checkpoint.resolve()
    ade = args.ade_root.resolve()
    train_glob = os.path.abspath(os.path.expanduser(args.train_glob))
    initial = out / "softwhere_head_v10_sr_div0.pt"
    commands = []

    def command(label, gpu, script, options):
        cmd = [sys.executable, str(root / "lookwhere" / script), *map(str, options)]
        commands.append({"label": label, "gpu": gpu, "argv": cmd})
        return commands[-1]

    common = ["--checkpoint", checkpoint, "--seed", args.seed, "--image-glob", str(out / "train_images/*"),
              "--n-images", args.n_images, "--batch-size", args.batch_size, "--no-xprof"]
    distill = command("initial_distill", args.gpus[0], "resolution_parity.py",
                      [*common, "--stage", "distill", "--out", initial, "--diversity", 0, "--steps", args.distill_steps])
    arms = [command(label, gpu, "mini_end_to_end.py",
                    [*common, "--init-head", initial, "--steps", args.steps,
                     "--lambda-cls", weight, "--lambda-map", 1, "--lambda-div", 0,
                     "--out", out / f"{label}.pt"])
            for label, gpu, weight in [("map_only", args.gpus[0], 0),
                                       ("map_plus_cls", args.gpus[1], 1)]]
    eval_options = ["--checkpoint", checkpoint, "--ade-root", ade,
                    "--n-images", args.eval_images, "--k-values", 16, 72, 128, 136,
                    "--nms-dists", 2, "--no-xprof", "--out-csv", out / "coverage.csv"]
    for label, path in [("initial", initial), ("map_only", out / "map_only.pt"),
                        ("map_plus_cls", out / "map_plus_cls.pt")]:
        eval_options += ["--head", f"{label},{path},4,v10,conv"]
    evaluate = command("coverage", args.gpus[0], "nms_robustness_sweep.py", eval_options)
    for entry in commands:
        print(f"[{entry['label']}] CUDA_VISIBLE_DEVICES={entry['gpu']} "
              f"SOFTWHERE_BACKEND=cuda {shlex.join(entry['argv'])}", flush=True)
    if args.dry_run:
        print(f"Working/output directory: {out}\nNo files created; no GPU work launched.")
        return

    if "," in str(out):
        parser.error("output path cannot contain commas (head-spec delimiter)")
    candidates = sorted({str(Path(p).resolve()) for p in glob.glob(train_glob) if Path(p).is_file()})
    paths = random.Random(args.seed).sample(candidates, min(args.n_images, len(candidates)))
    val_paths = sorted((ade / "images/validation").glob("*.jpg"))[:args.eval_images]
    if not checkpoint.is_file() or len(paths) < args.n_images or len(val_paths) < args.eval_images:
        parser.error("missing checkpoint or insufficient training/ADE20K images; prepare data first")
    if {Path(p).resolve() for p in paths} & {p.resolve() for p in val_paths}:
        parser.error("training and evaluation files overlap")
    if any(not (ade / "annotations/validation" / p.with_suffix(".png").name).is_file()
           for p in val_paths):
        parser.error("missing ADE20K validation annotations")

    def environment(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, SOFTWHERE_BACKEND="cuda",
                   SOFTWHERE_DEVICE="cuda:0", BACKEND="cuda", WANDB_MODE="offline",
                   WANDB_LOG_ARTIFACT="false", SOFTWHERE_XPROF="0",
                   OTL_PATH=str(root / "Open-TokenLearner"), PYTHONUNBUFFERED="1")
        return env

    # The existing training loops explicitly use bf16; reject incompatible devices.
    probe = "import torch; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)"
    for gpu in args.gpus:
        subprocess.run([sys.executable, "-c", probe], env=environment(gpu), check=True)
    out.mkdir(parents=True, exist_ok=False)
    (out / "train_images").mkdir()
    for index, path in enumerate(paths):
        (out / "train_images" / f"{index:06d}{Path(path).suffix}").symlink_to(path)
    manifest = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "commands": commands, "training_images": paths,
                "evaluation_images": list(map(str, val_paths)),
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                "git_diff": subprocess.check_output(["git", "diff"], cwd=root, text=True)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def launch(entry, log):
        return subprocess.Popen(entry["argv"], cwd=out, env=environment(entry["gpu"]),
                                stdout=log, stderr=subprocess.STDOUT)

    def run(entry):
        with (out / f"{entry['label']}.log").open("w") as log:
            process = launch(entry, log)
            try:
                code = process.wait()
                if code:
                    raise RuntimeError(f"{entry['label']} failed ({code}); inspect {log.name}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()

    run(distill)
    processes, logs = [], []
    try:
        for entry in arms:
            log = (out / f"{entry['label']}.log").open("w")
            logs.append(log)
            processes.append(launch(entry, log))
        codes = [process.wait() for process in processes]
        if any(codes):
            raise RuntimeError(f"training arms failed with exit codes {codes}; inspect {out}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
        for log in logs:
            log.close()
    run(evaluate)
    print(f"Complete: {out / 'coverage.csv'}")


if __name__ == "__main__":
    main()
