"""Manifest-bound ViT-S/14 controls and conditional stop-gradient benchmark."""

import argparse
import gc
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import DataLoader

# Support both torchrun lookwhere/vits_eval.py and the preflight module command.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from device_utils import cleanup_distributed, init_distributed, seed_all, synchronize
from softwhere_experiment_utils import default_ade_root
from sparsity_scores import score_policies, slowest, validate_split
from stage2_transfer import grid_ids
from transfer_data import IMAGENET_REVISION, TransferDataset, _patch_modes, _sample_patches
from transfer_eval import _study_replay, extract, fingerprint, log_transfer_scores, shard_indices
from utils import upsample_grid_nn
from wandb_xprof import (StepPerfTracker, XProfCapture, finish_distributed_run,
                         init_wandb_run, is_wandb_active)
from tools import vits_preflight as audit


CONTROL = "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d"
MANIFEST = "498073c22538a6e529adbd143dcfa7b51f0ba37970f1b178b06dc6c5c11a2aaa"
LABELS = {
    "hr": "67d84b2be5f10b0de2ff904ca57a45945ba75d0f6e4059456b2e3db0c6349b92",
    "ade": "500cf95ccda0d7ccdf61878c106656205d4d0a2ce5f758b0969ba20aeabfcf4b",
}
BUDGETS = (16, 72, 128)
SEED = 42
BATCH = 16
WIDTH = 384


def model_identity(args):
    if args.mode == "controls":
        if args.parity or args.provenance or fingerprint(args.checkpoint) != CONTROL:
            raise ValueError("Controls require the pinned DINOv2-S register checkpoint alone")
        return dict(checkpoint_sha256=CONTROL, origin="timm")
    if not args.parity or not args.provenance:
        raise ValueError("The stop-gradient arm requires a provenance file and source parity fixture")
    pair = audit.audit_checkpoint(args.checkpoint, args.provenance)
    return dict(checkpoint_sha256=pair["sha256"], origin=pair["declared_origin"],
                provenance_sha256=pair["provenance_sha256"], parity_sha256=fingerprint(args.parity))


def load_model(args, identity):
    from vits_model import load_control, load_matched

    if args.mode == "controls":
        return load_control(args.checkpoint, identity["checkpoint_sha256"])
    return load_matched(args.checkpoint, args.provenance, args.parity)


def check_manifest(report, identity, mode):
    manifest = report["manifest"]
    if (report["manifest_sha256"] != MANIFEST or audit.digest(manifest) != MANIFEST
            or manifest["labels_sha256"] != LABELS or report["ade_cross_split_duplicates"] != 9
            or report["verified_data_pins"] != ["hr_labels", "ade_labels", "manifest"]
            or report["mode"] != mode or any(report[k] != v for k, v in identity.items())):
        raise ValueError("ViT-S inputs changed since review")


def preflight(args):
    """Audit raw bytes once. Bind every loader item to that inventory at extraction."""
    identity = model_identity(args)
    load_model(args, identity)  # Check strict load and, if applicable, source parity before TPU launch.
    hr = TransferDataset("hr", args.ade_root, seed=SEED)
    report = audit.audit(SimpleNamespace(
        hr_shards=[Path(p["filename"]) for p in hr.hr.cache_files], hr_revision=IMAGENET_REVISION,
        ade_root=args.ade_root, seed=SEED, include_rows=True, expect_manifest_sha256=MANIFEST,
        expect_hr_labels_sha256=LABELS["hr"], expect_ade_labels_sha256=LABELS["ade"],
        checkpoint=args.checkpoint if args.mode == "matched" else None, provenance=args.provenance,
    ))
    reviewed = {"ade_overlap"}
    if args.mode == "controls":
        reviewed.add("checkpoint")
    if set(report["input_errors"]) != reviewed:
        raise ValueError(f"Unexpected input audit findings: {report['input_errors']}")
    report.update(mode=args.mode, **identity, evaluator="ViT-S/14", benchmark_ready=False)
    check_manifest(report, identity, args.mode)
    rows = report.pop("rows")
    with args.audit.with_suffix(".rows.json").open("x") as f:
        json.dump(rows, f)
    with args.audit.open("x") as f:
        json.dump(report, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


class ReviewedDataset(TransferDataset):
    """Return global row ID with sample positions. Neither labels nor positions guide selection."""

    def __init__(self, task, ade_root, path, report):
        super().__init__(task, ade_root, seed=SEED)
        validate_split(task, len(self), self.train_count)
        groups = json.loads(path.with_suffix(".rows.json").read_bytes())
        names = ("hr_test",) if task == "hr" else ("ade_training", "ade_validation")
        self.rows = []
        for name in names:
            if audit.summarize(groups[name], task == "hr") != report["manifest"]["splits"][name]:
                raise ValueError(f"Changed reviewed inventory for {name}")
            self.rows.extend(groups[name])
        if task == "hr":
            from datasets import Image as DatasetImage
            self.hr = self.hr.cast_column("image", DatasetImage(decode=False))

    def __getitem__(self, i):
        item, expected = self.items[i], self.rows[i]
        if self.task == "hr":
            record = self.hr[item]
            raw = record["image"]["bytes"]
            ids = sorted(record["labels"])
            labels = torch.zeros(1000, dtype=torch.bool)
            labels[ids] = True
            positions = torch.empty(0, dtype=torch.long)
            actual = dict(id=item, labels=ids)
        else:
            relative = item.relative_to(self.root / "images")
            raw = item.read_bytes()
            mask = (self.root / "annotations" / relative.with_suffix(".png")).read_bytes()
            with Image.open(io.BytesIO(mask)) as annotation:
                labels, positions = _sample_patches(_patch_modes(annotation), self.seed, relative.as_posix())
            actual = dict(id=relative.as_posix(), mask_sha256=hashlib.sha256(mask).hexdigest(),
                          labels=labels.tolist(), positions=positions.tolist())
        actual["image_sha256"] = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Unreviewed {self.task} input at row {i}")
        with Image.open(io.BytesIO(raw)) as image:
            return self.transform(image.convert("RGB")), labels, torch.cat((torch.tensor([i]), positions))


def random_sites(task, row):
    """One permutation per source image, independent of rank, worker and global RNG."""
    key = f"vits:{SEED}:{task}:{row}".encode()
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    return torch.randperm(37**2, generator=torch.Generator().manual_seed(seed))[:max(BUDGETS)]


class Probe(torch.nn.Module):
    def __init__(self, model, mode, task):
        super().__init__()
        self.model = model
        self.mode = mode
        self.task = task
        self.grids = {k: grid_ids(k) for k in BUDGETS}

    def forward(self, images, samples, budgets):
        rows, positions = samples[:, 0], samples[:, 1:]
        prefix = None
        if self.mode == "matched":
            prefix, scores = self.model.select(images)
            scores = scores.float().cpu()
            if scores.shape != (len(rows), 37**2) or not torch.isfinite(scores).all():
                raise ValueError("Invalid selector maps")
            order = scores.argsort(dim=1, descending=True, stable=True)
        else:
            order = torch.stack([random_sites(self.task, i) for i in rows.tolist()])
        result = {}
        for k in budgets:
            top = order[:, :k].contiguous()
            policies = ({"lookwhere": top} if self.mode == "matched" else
                        {"grid": self.grids[k].expand(len(images), -1).contiguous(), "random": top})
            for method, ids in policies.items():
                cls, sparse = self.model(images, ids.to(images.device), prefix)
                if positions.shape[1]:
                    values = upsample_grid_nn(ids, sparse.float().cpu(), 37, query_ids=positions,
                                              canonical_ties=True)
                else:
                    values = cls.float().cpu()
                if values.shape[-1] != WIDTH:
                    raise ValueError("Expected ViT-S/14 width")
                result[f"{method}_k{k}"] = values
        return result


def configuration(args, identity, ctx, dataset):
    return dict(
        task=args.task, mode=args.mode, device=ctx.device.type, vits_study=True,
        architecture="DINOv2 ViT-S/14 reg4", width=WIDTH, seed=SEED, resolution=518, grid=37,
        world_size=ctx.world_size, batch_per_chip=BATCH, batch_size=BATCH, workers=4, score_threads=8,
        native_knn=True, deterministic_knn=True, query_chunk_size=1024, bank_chunk_size=8192,
        profile_after_scoring=True, budgets=list(BUDGETS),
        methods=["grid", "random"] if args.mode == "controls" else ["lookwhere"],
        images=len(dataset), train_count=dataset.train_count, manifest_sha256=MANIFEST, **identity,
        labels_sha256=LABELS[args.task], audit_sha256=fingerprint(args.audit),
        bootstrap_draws=20_000, bootstrap_unit="image", neighbors=3 if args.task == "hr" else 20,
        neighbor_ties="lowest global bank ID", vote="uniform cosine, lowest class on ties",
        dataset_revision=IMAGENET_REVISION if args.task == "hr" else "ADEChallengeData2016",
    )


def save_results(output, config, timing, results, rows, run):
    if any(row["labels_sha256"] != config["labels_sha256"] for row in rows.values()):
        raise ValueError("Scored labels differ from reviewed targets")
    per_image = output / "per_image.json"
    per_image.write_text(json.dumps(rows, sort_keys=True, allow_nan=False) + "\n")
    active = is_wandb_active(run)
    report = dict(config=config, results=results, **timing, per_image_sha256=fingerprint(per_image),
                  wandb_url=run.url if active else None)
    metrics = output / "metrics.json"
    metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if active:
        run.log({f"transfer/{k}": v for k, v in timing.items()})
        for p in metrics, per_image:
            run.save(str(p), base_path=str(output), policy="now")
        log_transfer_scores(run, results, config["task"], BUDGETS, output, architecture="ViT-S/14",
                            reference="random" if config["mode"] == "controls" else None)


def evaluate(args, ctx):
    if ctx.device.type != "tpu" or not ctx.enabled or ctx.world_size != 4:
        raise ValueError("This registered evaluation requires four TPU ranks on one host")
    seed_all(SEED, ctx.device)
    identity = model_identity(args)
    report = json.loads(args.audit.read_bytes())
    check_manifest(report, identity, args.mode)
    dataset = ReviewedDataset(args.task, args.ade_root, args.audit, report)
    cfg = configuration(args, identity, ctx, dataset)
    indices = shard_indices(len(dataset), BATCH, ctx.rank, ctx.world_size)
    loader = DataLoader(dataset, batch_size=BATCH, sampler=indices, num_workers=cfg["workers"],
                        pin_memory=ctx.device.type == "cuda", persistent_workers=True)
    if ctx.is_main:
        args.output.mkdir(exist_ok=False)
        args.shard_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    needed = (len(indices) * ctx.world_size * len(cfg["methods"]) * len(BUDGETS)
              * WIDTH * 4 * (10 if args.task == "ade" else 1))
    if shutil.disk_usage(args.shard_dir).free < needed + 2 * 1024**3:
        raise RuntimeError("Insufficient storage for feature shards and reserve")
    probe = Probe(load_model(args, identity), args.mode, args.task).eval().requires_grad_(False).to(ctx.device)
    name = f"vits-{args.mode}-{args.task}"
    paths = [args.shard_dir / f"rank-{rank}.pt" for rank in range(ctx.world_size)]
    with init_wandb_run(name=name, job_type="frozen-transfer", config=cfg, device=ctx.device,
                        enabled=ctx.is_main, tags=[args.task, "vit-s", args.mode]) as run:
        tracker = StepPerfTracker(device=ctx.device)
        no_capture = XProfCapture(ctx.device, name, len(loader), enabled=False, start_step=3)
        _, warmup, first = _study_replay(probe, loader, BUDGETS, ctx, name, profile=False)
        dist.barrier()
        synchronize(ctx.device)
        start = time.perf_counter()
        features = extract(probe, loader, BUDGETS, ctx.device, tracker, no_capture)
        synchronize(ctx.device)
        timing = slowest(ctx, extraction_seconds=time.perf_counter() - start,
                         warmup_seconds=warmup, first_batch_seconds=first)
        timing["images_per_second"] = len(dataset) / timing["extraction_seconds"]
        torch.save(features, paths[ctx.rank])
        del features
        dist.barrier()
        torch.set_num_threads(cfg["score_threads"])
        results, rows, elapsed = score_policies(paths, None, cfg, ctx)
        timing.update(elapsed)
        capture, _, _ = _study_replay(probe, loader, BUDGETS, ctx, name, profile=True)
        if ctx.is_main:
            save_results(args.output, cfg, timing, results, rows, run)
            for path in paths:
                path.unlink()
            args.shard_dir.rmdir()
            capture.log_to_wandb(run, perf_tracker=tracker, title=name)
    finish_distributed_run(ctx)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--mode", choices=("controls", "matched"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--parity", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--ade-root", type=Path, default=default_ade_root())
    parser.add_argument("--task", choices=("hr", "ade"))
    parser.add_argument("--shard-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.preflight and not (args.task and args.shard_dir and args.output):
        parser.error("Evaluation requires --task, --shard-dir and --output")
    if args.mode == "matched" and not (args.provenance and args.parity):
        parser.error("Matched mode requires --provenance and --parity")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.preflight:
        preflight(args)
    else:
        context = init_distributed()
        defer_cleanup = False
        try:
            evaluate(args, context)
            if context.backend == "tpu_dist":
                torch.compiler.reset()
                gc.collect()
                synchronize(context.device)
                dist.barrier()
                synchronize(context.device)
                print(f"Completed ViT-S cleanup rank={context.rank}", flush=True)
                defer_cleanup = True
        finally:
            if not defer_cleanup:
                cleanup_distributed()
