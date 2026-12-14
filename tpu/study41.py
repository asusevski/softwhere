"""Locked four-chip throughput comparisons. Only the distributed worker imports torch."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time


REPO = Path(__file__).resolve().parents[1]
PHASES = ("dense", "grpo6", "grpo18", "grpo37")
BATCHES = (16, 24, 32, 40, 48)
VARIANTS = ("reference", "scheduled", "prefetch", "compile", "compile-step", "bf16", "defer", "pack")
WINDOW = 7680
SCREEN = 1920  # Common multiple of every global batch in the ladder.
MODES = ("smoke", "batch", "sync", "prefetch", "compile", "all", "profile", "trial")


class Stop(RuntimeError):
    """An unsafe or incomplete trial must not be promoted."""


def require(condition, reason):
    if not condition:
        raise Stop(reason)


def read(path):
    require(path.is_file() and not path.is_symlink(), "Missing or linked receipt")
    return json.loads(path.read_bytes())


def write(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def absolute(key):
    path = Path(os.environ.get(key, ""))
    require(path.is_absolute() and path.resolve() == path, f"Expected absolute unlinked {key}")
    return path


def private(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
            "Expected a private study directory")


@contextmanager
def locked(path, root, inherited=None):
    """Retain the original slice lock, including across exec and sweep subprocesses."""
    lock = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(lock)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "Invalid physical lock")
        fd = lock
        if inherited is not None:
            fd = int(inherited)
            require(fd >= 3 and os.path.samestat(info, os.fstat(fd)), "Wrong inherited lock")
            # Re-locking an unlocked inherited descriptor would hide a caller error.
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise Stop("Sweep parent does not hold the lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        private(root)
        # Children inheriting the same open file description share its flock.
        # A second exclusive lock serializes even those invocations.
        local = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(local, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield fd, local
        finally:
            os.close(local)
    finally:
        os.close(lock)  # Never LOCK_UN the sweep parent's shared descriptor.


def idle():
    for args in (("-x", "torchrun|pt_elastic"),
                 ("-f", r"(^|[ /])(run_imagenet_study\.sh|imagenet_(train|perf)\.py)([[:space:]]|$)"
                        r"| -m (torch\.distributed\.run|lookwhere\.imagenet_(train|perf))([[:space:]]|$)")):
        rc = subprocess.run(["pgrep", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        require(rc == 1, "Another worker is active or idle check failed")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def headroom(result):
    """A utilization sample or a rank-zero trace is not a high-water mark."""
    peaks, capacities = (result.get(key) for key in ("peak_gib", "capacity_gib"))
    if not all(isinstance(v, list) and len(v) == 4 and all(map(positive, v)) for v in (peaks, capacities)):
        return None
    return all(peak <= 0.9 * total for peak, total in zip(peaks, capacities, strict=True))


def environment(spec, scratch):
    env = os.environ.copy()
    for key in ("RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT",
                "LOCK41_FD", "TORCH_TPU_XPROF_SESSION_ID", "TORCH_DEVICE_BACKEND_AUTOLOAD"):
        env.pop(key, None)
    if spec["mode"] != "tune":
        for key in ("WANDB_SWEEP_ID", "WANDB_SWEEP_PARAM_PATH", "WANDB_RUN_ID", "WANDB_RESUME", "WANDB_NAME"):
            env.pop(key, None)
    output = Path(spec["output"])
    for key, directory in (("TMPDIR", scratch), ("WANDB_CACHE_DIR", scratch / "cache"),
                           ("WANDB_DATA_DIR", scratch / "data"), ("WANDB_DIR", output / "wandb"),
                           ("SOFTWHERE_XPROF_DIR", output / "xprof")):
        private(directory)
        env[key] = str(directory)
    env.update(SOFTWHERE_BACKEND="tpu", SOFTWHERE_DEVICE="tpu", SOFTWHERE_AMP_DTYPE="bfloat16",
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               SOFTWHERE_XPROF=str(int(spec["mode"] == "profile")), SOFTWHERE_XPROF_STEPS="5",
               WANDB_CONSOLE="off", WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true")
    return env


def terminate(process):
    """Only signal the process group created for this attempt."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def execute(spec, fds, root, deadline):
    output = Path(spec["output"])
    cmd = ["./tpu/run_tpu_dist.sh", "lookwhere/imagenet_perf.py", "--spec", str(output / "spec.json")]
    with tempfile.TemporaryDirectory(dir=root, prefix=".w-") as tmp, (output / "launch.log").open("xb") as log:
        env = environment(spec, Path(tmp))
        require(time.monotonic() < deadline, "Elapsed-time cap")
        process = subprocess.Popen(cmd, cwd=REPO, env=env, pass_fds=fds, start_new_session=True,
                                   stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            return process.wait(timeout=deadline - time.monotonic())
        except BaseException:
            terminate(process)
            raise


def check_log(output):
    banner = 0
    ranks = []
    failure = None
    with (output / "launch.log").open("rb") as log:
        for line in log:
            if re.search(rb"SLICE_FAILURE|SIGABRT|SIGSEGV|Segmentation fault|core dumped|Fatal Python", line, re.I):
                raise Stop("Fatal worker failure")
            if re.search(rb"out of memory|RESOURCE_EXHAUSTED|OutOfMemoryError", line, re.I):
                failure = "oom"
            elif b"Traceback" in line and not failure:
                failure = "worker_failed"
            if re.match(rb"==> Launching torchrun --nproc_per_node=4(\s|$)", line):
                banner += 1
            ranks.extend(re.findall(rb"Completed ImageNet trial rank=(\d+)", line))
    if banner != 1 or sorted(ranks) != [b"0", b"1", b"2", b"3"]:
        return failure or "missing_cleanup"
    return failure


def valid(result, spec):
    fields = ("mode", "phase", "variant", "batch", "pair", "arm", "images", "features", "seed",
              "warmup", "name", "lr", "weight_decay")
    if (result.get("status") != "ok" or any(result.get(key) != spec[key] for key in fields)
            or not re.fullmatch("[a-f0-9]{64}", result.get("digest", ""))
            or not isinstance(result.get("timings"), dict)
            or type(result.get("loss")) not in (int, float) or not math.isfinite(result["loss"])):
        return False
    if not positive(result.get("ips")) or not positive(result.get("seconds")):
        return False
    if spec["mode"] in ("smoke", "restore") and result.get("replay_verified") != 1:
        return False
    if spec["mode"] == "restore":
        step = read(Path(spec["recovery"]) / "recovery/latest.json")["completed"]
        if step <= 0 or result.get("start_update") != step:
            return False
    times = result["timings"]
    durations = [times.get(f"rank{i}_seconds") for i in range(4)]
    counts = [times.get(f"rank{i}_images") for i in range(4)]
    batch = spec["batch"]
    full, tail = divmod(spec["images"], 4 * batch)
    expected = [full * batch + min(batch, max(0, tail - i * batch)) for i in range(4)]
    if (counts != expected or result.get("updates") != full + bool(tail)
            or not all(map(positive, durations))
            or not math.isclose(max(durations), result["seconds"], rel_tol=1e-5)):
        return False
    return math.isclose(result["ips"] * result["seconds"], spec["images"], rel_tol=1e-5)


def spec_for(name, mode, phase, *, variant="reference", batch=16, features=(),
             images=SCREEN, offset=0, pair=0, arm="trial", warmup=3):
    return dict(name=name, mode=mode, phase=phase, batch=batch, seed=42, images=images,
                warmup=warmup, offset=offset, variant=variant, features=list(features),
                lr=5e-5, weight_decay=.01 if phase == "dense" else .02, pair=pair, arm=arm)


def settings(row):
    return {key: row[key] for key in ("batch", "variant", "features")}


def pairs(label, phase, challenger):
    """Six disjoint windows for each comparison, with each arm going first three times."""
    block = 0 if label == "sync" else PHASES.index(phase) + 1
    for pair in range(1, 7):
        offset = WINDOW * (block * 6 + pair)
        for arm in ("AB" if pair % 2 else "BA"):
            yield spec_for(f"{label}-{phase}-{pair}-{arm}", "confirm", phase, images=WINDOW,
                           offset=offset, pair=pair, arm=arm, **(settings(challenger) if arm == "B" else {}))


def safety(result):
    scopes = result.get("peak_scope")
    if scopes is not None and (not isinstance(scopes, list) or len(scopes) != 4 or not all(
            s in ("runtime_process", "xprof_probe", "xprof_lifetime") for s in scopes)):
        return "missing_peak"
    return {True: "ok", False: "headroom", None: "missing_peak"}[headroom(result)]


def checked_spec(spec, inputs, root):
    require(all(spec.get(k) == v for k, v in inputs.items()), "Trial inputs changed")
    require(re.fullmatch(r"[\w.-]{1,128}", spec["name"]) and spec["phase"] in PHASES
            and spec["variant"] in (*VARIANTS, "combined") and spec["seed"] == 42
            and spec["batch"] in BATCHES and spec["arm"] in ("A", "B", "trial")
            and all(type(spec[k]) is int and spec[k] >= 0 for k in ("offset", "images", "warmup", "pair"))
            and spec["images"] and spec["pair"] <= 6, "Invalid trial spec")
    output = Path(spec["output"])
    require(output.is_absolute() and root in output.parents and output.resolve() == output,
            "Trial output must be inside the private study")
    for key in ("data", "manifest", "recovery"):
        if key in spec:
            require(not output.is_relative_to(spec[key]), "Trial output overlaps an input")
    return output


class Study:
    def __init__(self, root, fds, seconds):
        self.root, self.fds = root, fds
        self.start = time.monotonic()
        self.deadline = self.start + seconds
        self.inputs = dict(data=str(absolute("IMAGENET_PACK")), weights=str(absolute("DINO_WEIGHTS")),
                           manifest=str(absolute("MANIFEST41")))
        self.scratch = Path(self.inputs["data"]).parent
        for path in (Path(self.inputs["weights"]), Path(self.inputs["data"]) / "manifest.json",
                     Path(self.inputs["manifest"]) / "manifest.json"):
            require(path.is_file() and not path.is_symlink() and path.stat().st_size, "Missing trial input")
        self.index_path = root / "index.json"
        self.index = read(self.index_path) if self.index_path.exists() else {"trials": [], "comparisons": {}}
        manifest = hashlib.sha256((Path(self.inputs["manifest"]) / "manifest.json").read_bytes()).hexdigest()
        require(self.index.setdefault("manifest_sha256", manifest) == manifest, "Changed partition manifest")
        self.limit = seconds
        self.scope = "trial"

    def guard(self, spec):
        idle()
        require(time.monotonic() < self.deadline, "Elapsed-time cap")
        # Account for 6 training and 3 scoring workers per rank, prefetch factor 2.
        queued = 0 if spec["mode"] in ("smoke", "restore") else 4 * 6 * 2 * spec["batch"]
        if spec["mode"] in ("tune", "verify"):
            queued += 4 * 3 * 2 * 8
        for directory in {self.root, self.scratch, REPO}:
            reserve = queued * 3 * 518**2 * 4 if directory == self.scratch else 0
            require(shutil.disk_usage(directory).free >= 10 * 2**30 + reserve, "Insufficient scratch or disk")

    def trial(self, spec):
        self.guard(spec)
        if "output" not in spec:
            directory = self.root / "trials"
            private(directory)
            output = tempfile.mkdtemp(dir=directory, prefix=spec["name"] + "-")
            spec = {**self.inputs, **spec, "output": output}
        out = checked_spec(spec, self.inputs, self.root)
        private(out)
        require(all(p.name == "spec.json" for p in out.iterdir()), "Refusing reused trial output")
        path = out / "spec.json"
        if path.exists():
            require(read(path) == spec, "Trial spec collision")
        else:
            write(path, spec)
        receipt = {k: spec[k] for k in ("name", "mode", "phase", "variant", "batch", "pair", "arm",
                                         "features", "offset", "warmup", "images")}
        receipt.update(output=str(out.relative_to(self.root)), started=time.time(), status="running", scope=self.scope,
                       spec_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        self.index["trials"].append(receipt)
        write(self.index_path, self.index)
        start = time.monotonic()
        try:
            rc = execute(spec, self.fds, self.scratch, self.deadline)
            receipt["exit_code"] = rc
            idle()
            failure = check_log(out)
            if rc or failure:
                receipt["status"] = failure if failure == "oom" or not rc else "worker_failed"
                return None
            result_file = out / "result.json"
            try:
                result = read(result_file)
                # Invalid telemetry must not poison either JSON receipt.
                json.dumps(result, allow_nan=False)
            except ValueError:
                receipt["status"] = "invalid_result"
                return None
            receipt["result_sha256"] = hashlib.sha256(result_file.read_bytes()).hexdigest()
            require(receipt["spec_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), "Changed spec")
            if result.get("status") == "skipped_prefetch":
                receipt["status"] = "skipped_prefetch"
                return None
            if not valid(result, spec):
                receipt["status"] = "invalid_result"
                return None
            receipt["status"] = safety(result)
            scopes = result.get("peak_scope")
            if not isinstance(scopes, list) or (any(s in scopes for s in ("xprof_probe", "xprof_lifetime"))
                                                and not positive(result.get("probe_seconds"))):
                receipt["status"] = "missing_peak"
            for key in ("seconds", "ips", "peak_gib", "capacity_gib", "peak_scope", "probe_seconds",
                        "rank_step_seconds", "run_url", "profile_url", "timings", "updates", "start_update"):
                if key in result:
                    receipt[key] = result[key]
            if spec["mode"] == "profile" and not result.get("profile_complete"):
                receipt["status"] = "partial_profile"
            if receipt["status"] == "ok":
                return {**settings(spec), "ips": result["ips"], "digest": result["digest"]}
            return None
        except subprocess.TimeoutExpired:
            receipt["status"] = "timeout"
            raise Stop("Elapsed-time cap") from None
        finally:
            if receipt["status"] == "running":
                receipt["status"] = "aborted"
            receipt.update(wall_seconds=time.monotonic() - start, elapsed_seconds=time.monotonic() - self.start,
                           cap_seconds=self.limit)
            write(out / "receipt.json", receipt)
            write(self.index_path, self.index)
            print(spec["name"], receipt["status"], f"{receipt['wall_seconds']:.1f}s", flush=True)

    def smoke(self):
        copy = absolute("RECOVERY41")
        require((copy / "recovery/latest.json").is_file(), "Missing private recovery copy")
        restore = spec_for("restore", "restore", "dense", images=64, warmup=0)
        require(self.trial(dict(restore, recovery=str(copy))), "Restore failed")
        for phase in PHASES:
            variant = "scheduled" if phase == "dense" else "reference"
            require(self.trial(spec_for("smoke-" + phase, "smoke", phase, variant=variant,
                                        images=79, warmup=0)), "Smoke failed")

    def window(self, spec):
        """A completed sync command or interrupted queue must not duplicate successful pairs."""
        done = [r for r in self.index["trials"] if r["name"] == spec["name"] and r["status"] == "ok"]
        if not done:
            return self.trial(spec)
        require(len(done) == 1, "Duplicate confirmation")
        receipt = done[0]
        out = self.root / receipt["output"]
        expected = dict(spec, **self.inputs, output=str(out))
        checked_spec(expected, self.inputs, self.root)
        for key in ("spec", "result"):
            digest = hashlib.sha256((out / (key + ".json")).read_bytes()).hexdigest()
            require(receipt[key + "_sha256"] == digest, "Changed confirmation evidence")
        require(read(out / "receipt.json") == receipt and read(out / "spec.json") == expected,
                "Mismatched confirmation")
        result = read(out / "result.json")
        require(valid(result, expected) and safety(result) == "ok", "Invalid confirmation")
        return {**settings(spec), "ips": result["ips"], "digest": result["digest"]}

    def confirm(self, label, phase, challenger):
        results = {"A": [], "B": []}
        key = label + "-" + phase
        for spec in pairs(label, phase, challenger):
            row = self.window(spec)
            require(row, "Incomplete confirmation")
            results[spec["arm"]].append(row)
        matched = list(zip(results["A"], results["B"], strict=True))
        if label == "sync":
            require(all(a["digest"] == b["digest"] for a, b in matched), "Scheduled state differs from reference")
        ratios = [b["ips"] / a["ips"] for a, b in matched]
        arm = "B" if min(ratios) > 1.05 else "A"
        # For six independent pairs, the extremes bracket the median with 96.875% coverage.
        self.index["comparisons"][key] = dict(ratios=ratios, selected=arm, challenger=challenger,
                                               median_interval=[min(ratios), max(ratios)])
        write(self.index_path, self.index)
        chosen = results[arm]
        return {**settings(chosen[0]), "ips": len(chosen) / math.fsum(1 / t["ips"] for t in chosen)}

    def screen(self, phase, mode):
        rows = []
        for batch in BATCHES if mode in ("all", "batch") else (16,):
            candidate = self.trial(spec_for(f"batch-{phase}-{batch}", "screen", phase, batch=batch))
            if not candidate:
                require(rows, "Unsafe reference")
                break
            rows.append(candidate)
        if mode == "batch":
            return rows
        best = max(rows, key=lambda r: r["ips"])
        batch = best["batch"]
        variants = {"prefetch": ("prefetch",), "compile": ("compile", "compile-step")}.get(mode, VARIANTS[1:])
        variants = tuple(v for v in variants if v != ("pack" if phase == "dense" else "scheduled"))
        singles = []
        for variant in variants:
            row = self.trial(spec_for(f"{variant}-{phase}-{batch}", "screen", phase,
                                      variant=variant, batch=batch))
            if row:
                singles.append(row)
        rows.extend(singles)
        if mode == "all":
            # Never enable two mutually exclusive compilation routes.
            features = {}
            for row in sorted(singles, key=lambda r: -r["ips"]):
                v = row["variant"]
                if len(features) < 2 or row["ips"] > best["ips"]:
                    features.setdefault("compile" if v.startswith("compile") else v, v)
            if len(features) > 1:
                combo = self.trial(spec_for("combined-" + phase, "screen", phase, variant="combined",
                                            batch=batch, features=sorted(features.values())))
                if combo:
                    rows.append(combo)
        return rows

    def profile(self):
        winners = read(self.root / "winner.json")
        for phase in PHASES:
            for arm in ("A", "B"):
                options = settings(winners[phase]) if arm == "B" else {}
                images = 5 * 4 * options.get("batch", 16)
                job = spec_for(f"profile-{phase}-{arm}", "profile", phase, arm=arm, images=images, **options)
                require(self.trial(job), "Incomplete standalone profile")

    def run(self, mode, external=None):
        self.scope = mode
        if mode == "trial":
            require(external["mode"] in ("tune", "verify") and external["phase"] == "dense",
                    "Only dense optimizer trials are accepted")
            winner = read(self.root / "winner.json")["dense"]
            require(settings(external) == settings(winner) and external["offset"] == 0
                    and external["images"] == (61440 if external["mode"] == "tune" else 245760)
                    and external["lr"] in (2.5e-5, 5e-5, 1e-4) and external["weight_decay"] in (.01, .02),
                    "Sweep changed the fixed recipe or example budget")
            require(self.trial(external), "Failed sweep trial")
            return
        if mode == "all":
            require(not (self.root / "winner.json").exists(), "Winner already frozen")
        if mode in ("smoke", "all"):
            self.smoke()
        if mode in ("sync", "all"):
            self.confirm("sync", "dense", dict(batch=16, variant="scheduled", features=[]))
        if mode == "profile":
            self.profile()
        if mode not in ("batch", "prefetch", "compile", "all"):
            return
        winners = {}
        for phase in PHASES:
            if mode != "all":
                self.screen(phase, mode)
                continue
            frozen = self.index.setdefault("challengers", {})
            if phase not in frozen:
                rows = self.screen(phase, mode)
                require(len(rows) > 1, "No safe challenger")
                frozen[phase] = settings(max(rows[1:], key=lambda row: row["ips"]))
                write(self.index_path, self.index)
            winners[phase] = self.confirm("primary", phase, frozen[phase])
        if mode == "all":
            write(self.root / "winner.json", winners)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--max-seconds", type=int, default=14400, help="Elapsed limit for the entire command")
    args = parser.parse_args(argv)
    if (args.mode == "trial") != bool(args.spec) or args.max_seconds <= 0:
        parser.error("Use --spec only and always for trial, with a positive elapsed limit")
    os.umask(0o077)

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        root = absolute("STUDY41_ROOT")
        inherited = os.environ.get("LOCK41_FD")
        require(inherited is None or args.mode == "trial", "Lock inheritance is for sweep trials only")
        lock = absolute("LOCK41")
        shared = REPO / "personal/tpu-study.lock"
        require(not shared.exists() or shared.samefile(lock), "Expected the shared study lock")
        with locked(lock, root, inherited) as fds:
            study = Study(root, fds, args.max_seconds)
            study.run(args.mode, read(args.spec) if args.spec else None)
    except (OSError, ValueError, KeyError, TypeError, Stop, KeyboardInterrupt) as exc:
        print(str(exc) if isinstance(exc, Stop) else type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
