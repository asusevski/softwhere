"""PR31 and shared serial Stage 2 queue. Invoked with the study lock held."""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from types import ModuleType

sys.path.insert(0, str(Path("lookwhere").resolve()))
import distillation_protocol

BASE = Path("lookwhere/lookwhere_dinov2.pt")
HEAD = Path("lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt")
ENVIRONMENT = ("commit", "lock.sha256", "packages.txt", "inputs.sha256")


@dataclass(frozen=True)
class Study:
    name: str
    protocol: ModuleType
    distances: tuple[int, ...]
    fit_options: Callable[[str], dict]
    input_hashes: tuple[str, ...] = ()
    scratch_kib: int = 0
    check_fit: Callable | None = None
    check_transfer: Callable | None = None

    @property
    def queue(self):
        return self.protocol.TRAIN_ROLES + self.protocol.TRANSFER_ROLES


def feature_options(name):
    cls, pat = distillation_protocol.weights(name)
    return dict(lambda_cls=cls, lambda_pat=pat) if cls or pat else {}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def digest(path):
    require(path.is_file() and path.stat().st_size and (path in (BASE, HEAD) or not path.is_symlink()),
            f"Missing or invalid file {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root, paths):
    return "".join(f"{digest(root / p)}  {p}\n" for p in paths)


def publish(path, text):
    # Make each receipt visible atomically, with no replacement of an existing file.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent) as pending:
        pending.write(text)
        pending.flush()
        os.link(pending.name, path)


def verify(path, expected):
    require(not path.is_symlink() and path.is_file() and path.read_text() == expected,
            f"Missing or changed receipt {path}")


def arguments(out, scratch, name, plan):
    seed = int(name[-2:])
    if name in plan.protocol.TRAIN_ROLES:
        extra = []
        for key, value in plan.fit_options(name).items():
            extra.extend(["--" + key.replace("_", "-"), str(value)])
        return ["lookwhere/stage2_train.py", "--checkpoint", str(BASE), "--head", str(HEAD),
                "--arm", "fixed", "--profile-after-training", "--epochs", "3", "--lr", "3e-5",
                "--map-weight", "1", "--batch-size", "16", "--workers", "4", "--seed", str(seed),
                "--transport", "fp32", "--resume-output", str(out / f"{name}-resume.pt"), *extra]
    sources = []
    for role in plan.protocol.roles(seed):
        sources.extend(["--stage2-source", f"{role}={out / role}"])
    return ["lookwhere/transfer_eval.py", "--task", name[:-2], *sources, "--distances", *map(str, plan.distances),
            "--budgets", "72", "--seed", "42", "--native-nms", "--compile", "--native-knn",
            "--deterministic-knn", "--query-chunk-size", "1024", "--bank-chunk-size", "8192",
            "--score-threads", "8", "--batch-size", "16", "--workers", "4",
            "--shard-dir", str(scratch / f"{name}-shards"), f"--{plan.name}-study"]


def validate_fit(name, report, fits, inputs, plan):
    seed = int(name[-2:])
    cfg = report["config"]
    base, head = (line.split()[0] for line in inputs.splitlines())
    first = plan.protocol.TRAIN_ROLES[0]
    fixed = dict(arm="fixed", seed=42, device="tpu", transport="fp32", epochs=3, grid=37, k=72,
                 nms_distance=plan.fit_options(first).get("nms_distance", 2),
                 foveas=4, batch_size=16, workers=4, world_size=4, lr=3e-5, weight_decay=.01,
                 map_weight=1, batch_bytes=16 * 3 * 518**2 * 4, checkpoint_sha256=base, head_sha256=head,
                 train_count=9469, val_count=3925, steps_per_epoch=148, draws_per_epoch=9472)
    baseline = fits.get(first, report)["config"]
    require(all(baseline.get(k) == v for k, v in fixed.items())
            and baseline.keys() <= fixed.keys() | {"classes", "train_sha256", "val_sha256"},
            "Expected fixed FP32 training with host NMS and active task gradients")
    cls, pat = distillation_protocol.feature_weights(cfg)
    require(type(cfg["nms_distance"]) is int and cfg == dict(baseline, seed=seed, **plan.fit_options(name)),
            f"Unexpected training config for {name}")
    history = report["history"]
    require(report["first_epoch"] == 0 and report["profile_after_training"] is True
            and [(row["epoch"], row["resolution"]) for row in history] == [(1, 37), (2, 37), (3, 37)],
            f"Expected three fresh epochs and separate profiling for {name}")
    for row in history:
        for kind, coefficient in (("cls", cls), ("pat", pat)):
            raw, scaled = f"{kind}_loss", f"weighted_{kind}_loss"
            if cls or pat:
                # Independent FP32 reductions of the raw and weighted terms.
                expected = coefficient * row[raw]
                require(math.isfinite(row[raw]) and row[raw] >= -1e-6 and (coefficient or row[raw] == 0)
                        and abs(row[scaled] - expected) <= 1e-5 * abs(expected) + 1e-8,
                        f"Invalid {kind} loss in {name}")
            else:
                require(raw not in row and scaled not in row, f"Unexpected feature history in {name}")
    pairing = report["pairing"]
    orders = pairing["epoch_order_sha256"]
    hashes = (cfg["train_sha256"], cfg["val_sha256"], pairing["initial_trainable_sha256"], *orders)
    require(isinstance(orders, list) and len(orders) == 3 and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes),
            f"Invalid pairing digests for {name}")
    anchor = next(role for role in plan.protocol.TRAIN_ROLES if role[-2:] == name[-2:])
    require(pairing == fits.get(anchor, report)["pairing"], f"Initialization or epoch order differs for {name}")
    if plan.check_fit:
        plan.check_fit(name, report, fits)
    fits[name] = report


def validate_transfer(out, name, report, fits, plan):
    task = name[:-2]
    sources = plan.protocol.roles(int(name[-2:]))
    methods = ["lookwhere", "lookwhere_nms", "grid"]
    if 3 in plan.distances:
        methods.append("lookwhere_d3")
    methods.extend(f"{role}_d{d}" for role in sources for d in plan.distances)
    keys = {f"{method}_k72" for method in methods}
    images, train = (5000, 0) if task == "hr" else (22210, 20210)
    expected = dict(task=task, sparsity_study=True, methods=methods, world_size=4,
                    images=images, train_count=train, batch_per_chip=16, workers=4, score_threads=8,
                    device="tpu", selector_dtype="float32", extractor="shared frozen LookWhere",
                    neighbors=3 if task == "hr" else 20, bootstrap_draws=20_000, bootstrap_analysis="offline",
                    budgets=[72], distances=list(plan.distances), seed=42, native_nms=True, compile=True, native_knn=True,
                    deterministic_knn=True, query_chunk_size=1024, bank_chunk_size=8192, profile_after_scoring=True,
                    checkpoint_sha256=fits[plan.protocol.TRAIN_ROLES[0]]["config"]["checkpoint_sha256"])
    expected[f"{plan.name}_study"] = True
    cfg = report["config"]
    other = {"merge_replay", "score_merge"} | {k for k in cfg if k.endswith("_study") and k not in expected}
    require(all(cfg.get(k) == v for k, v in expected.items()) and cfg.get("limit") is None
            and not other.intersection(cfg) and tuple(cfg["stage2"]) == sources and set(report["results"]) == keys,
            f"Unexpected transfer config or policies for {name}")
    for role in sources:
        fit = fits[role]
        fields = ("seed", "foveas", "arm", "map_weight", "nms_distance", "transport", "batch_bytes",
                  "lambda_cls", "lambda_pat")
        info = {k: fit["config"][k] for k in fields if k in fit["config"]}
        require(cfg["stage2"][role] == dict(info, weights_sha256=fit["checkpoint_sha256"]),
                f"Wrong {name} source for {role}")
    data = out / name / "per_image.json"
    counts = json.loads(data.read_bytes())
    require(digest(data) == report["per_image_sha256"] and set(counts) == keys, f"Invalid per-image evidence for {name}")
    if plan.check_transfer:
        plan.check_transfer(name, report, counts)
    log = (out / f"{name}.log").read_bytes()
    require(set(re.findall(rb"Completed sparsity cleanup rank=(\d+)", log)) == {b"0", b"1", b"2", b"3"},
            f"Missing four-rank cleanup for {name}")


def check_space(out, pending, scratch, plan):
    # PR30: ~331 MiB final + ~991 MiB AdamW recovery file. The 2 GiB
    # reserve covers simultaneous old/new recovery files at epoch two.
    needed = (2048 + 1344 * pending) * 1024
    free = int(subprocess.check_output(["df", "-Pk", "--", out]).splitlines()[-1].split()[3])
    require(free > needed, f"Need >{needed / 2**20:.3f} GiB free at {out} for {pending} remaining fits")
    if plan.scratch_kib:
        free = int(subprocess.check_output(["df", "-Pk", "--", scratch]).splitlines()[-1].split()[3])
        require(free > plan.scratch_kib, f"Need >{plan.scratch_kib / 2**20:.3f} GiB free at {scratch}")


def artifacts(out, scratch, name, plan):
    files = [out / f"{name}{ext}" for ext in ("", ".log", ".wall", ".status")]
    files.append(out / f"{name}-resume.pt" if name in plan.protocol.TRAIN_ROLES else scratch / f"{name}-shards")
    files.append(out / f"{name}.command")
    return files


def present(path):
    require(not path.is_symlink(), f"Refusing symlink {path}")
    return path.exists()


def preflight(out, scratch, existing, mode, plan):
    # Only a contiguous prefix may be reused. At most its immediate successor
    # can be an interrupted attempt. A successful trial is never moved.
    nfits = len(plan.protocol.TRAIN_ROLES)
    done = 0
    interrupted = None
    for i, name in enumerate(plan.queue):
        files = artifacts(out, scratch, name, plan)
        found = [path for path in files if present(path)]
        sealed = present(out / f"{name}.sha256")
        if not found and not sealed:
            continue
        require(existing and i == done, f"Unexpected artifacts for {name}")
        command = out / f"{name}.command"
        expected = ["./tpu/run_tpu_dist.sh", *arguments(out, scratch, name, plan), "--output", str(out / name)]
        require(command.is_file() and shlex.split(command.read_text()) == expected, f"Wrong command for {name}")
        status = out / f"{name}.status"
        if status.is_file() and status.read_text() == "0\n":
            require(sealed or not any((out / f"{later}.command").exists() for later in plan.queue[i + 1:]),
                    f"Missing completion receipt for {name}")
            done += 1
        else:
            require(not sealed, f"Changed completion status for {name}")
            interrupted = name
    outputs = present(out / "outputs.sha256")
    if mode == "transfer-only" or outputs or done > nfits or interrupted in plan.protocol.TRANSFER_ROLES:
        require(done >= nfits and outputs, f"Require all {nfits} verified fits")
    check_space(out, max(0, nfits - done), scratch, plan)
    return done, interrupted


def archive(out, scratch, name, plan):
    paths = [path for path in artifacts(out, scratch, name, plan) if present(path)]
    if not paths:
        return
    saved = Path(tempfile.mkdtemp(dir=out, prefix=f"interrupted-{name}-"))
    for path in paths:
        # Keep orphaned shards on boot, never copy them onto the data disk.
        target = scratch / saved.name if path.parent == scratch else saved / path.name
        require(not present(target), f"Refusing to overwrite {target}")
        path.rename(target)
    print(f"Preserved interrupted {name} in {saved}", flush=True)


def study(command, *args):
    # Only the fixed snippets below are shell code. Paths and flags are positional.
    return subprocess.run(["bash", "-c", "source tpu/study.sh\n" + command, "study", *args],
                          pass_fds=(9,)).returncode


def main(out, scratch, mode, existing, plan):
    nfits = len(plan.protocol.TRAIN_ROLES)
    final = tuple(Path(r) / f for r in plan.protocol.TRAIN_ROLES for f in ("weights.pt", "metrics.json"))
    inputs = manifest(Path("."), (BASE, HEAD))
    if plan.input_hashes:
        require(tuple(line.split()[0] for line in inputs.splitlines()) == plan.input_hashes,
                "Wrong base or mini-E2E head checkpoint")
    if existing:
        verify(out / "inputs.sha256", inputs)
    else:
        publish(out / "inputs.sha256", inputs)
    environment = manifest(Path("."), [out / f for f in ENVIRONMENT])
    if existing:
        verify(out / f"{plan.name}.sha256", environment)
    else:
        publish(out / f"{plan.name}.sha256", environment)

    def verify_sources():
        verify(out / f"{plan.name}.sha256", environment)
        require(manifest(Path("."), [out / f for f in ENVIRONMENT]) == environment, "Changed environment")
        require(manifest(Path("."), (BASE, HEAD)) == inputs, "Changed training inputs")
        if outputs is not None:
            verify(out / "outputs.sha256", outputs)
            require(manifest(out, final) == outputs, "Changed transfer inputs")

    done, interrupted = preflight(out, scratch, existing, mode, plan)
    outputs = None
    fits = {}
    finals = []
    for i, name in enumerate(plan.queue):
        training = name in plan.protocol.TRAIN_ROLES
        if i == nfits:
            outputs = "".join(finals)
            require(manifest(out, final) == outputs, "Changed training outputs")
            if not present(out / "outputs.sha256"):
                publish(out / "outputs.sha256", outputs)
            verify(out / "outputs.sha256", outputs)
            if mode == "training-only":
                break

        log, metrics = out / f"{name}.log", out / name / "metrics.json"
        receipt = out / f"{name}.sha256"
        if i < done:
            require(study('study_check_result "$@"', log, metrics) == 0, f"Invalid saved trial {name}")
        else:
            if plan.scratch_kib:
                check_space(out, max(0, nfits - i), scratch, plan)
            if name == interrupted:
                archive(out, scratch, name, plan)
            for path in artifacts(out, scratch, name, plan):
                require(not present(path), f"Refusing to overwrite {path}")
            verify_sources()
            args = arguments(out, scratch, name, plan)
            status = study('out=$1; scratch=$2; shift 2; trial "$@"', out, scratch, name, *args)
            verify_sources()
            if status:
                raise SystemExit(status)

        verify(out / f"{name}.status", "0\n")
        report = json.loads(metrics.read_bytes())
        records = [f"{name}.{ext}" for ext in ("command", "log", "status", "wall")]
        if training:
            validate_fit(name, report, fits, inputs, plan)
            require(digest(out / name / "weights.pt") == report["checkpoint_sha256"], f"Bad checkpoint {name}")
            finals.append(f"{report['checkpoint_sha256']}  {name}/weights.pt\n{digest(metrics)}  {name}/metrics.json\n")
            proof = finals[-1] + manifest(out, [*records, f"{name}-resume.pt"])
        else:
            require(not present(scratch / f"{name}-shards"), f"Unreleased shards for {name}")
            validate_transfer(out, name, report, fits, plan)
            proof = manifest(out, [*records, f"{name}/metrics.json", f"{name}/per_image.json"])
        # A kill between trial's zero status and this publication is recoverable
        # only after replaying every validation above.
        if present(receipt):
            verify(receipt, proof)
        else:
            publish(receipt, proof)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4] == "1",
         Study("distillation", distillation_protocol, (2,), feature_options))
