"""One serialized W&B grid and an independent two-fit ImageNet confirmation."""

import argparse
from copy import deepcopy
from contextlib import contextmanager
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

import numpy as np
import yaml

from lookwhere import imagenet_partitions as partitions
from tpu import study41


_DINO = "c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006"
_LR = (2.5e-5, 5e-5, 1e-4)
_WD = (0.01, 0.02)
_GRID = {f"H{i}": v for i, v in enumerate(itertools.product(_LR, _WD), 1)}
_IMAGES = {"tune": 61_440, "verify": 245_760}
_BUDGET = 4 * 3600
_AGENT_KEYS = ("WANDB_RUN_ID", "WANDB_SWEEP_ID", "WANDB_SWEEP_PARAM_PATH")
_RESUME_KEYS = ("WANDB_RESUME", "WANDB_RESUME_FROM", "WANDB_FORK_FROM")
_CONFIG = dict(name="softwhere-pr41-imagenet-optimization", method="grid", metric=dict(name="tuning/cross_entropy", goal="minimize"),
               parameters=dict(lr=dict(values=list(_LR)), weight_decay=dict(values=list(_WD))))


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path):
    return json.loads(path.read_bytes())


def _save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete_on_close=False) as tmp:
        json.dump(data, tmp, sort_keys=True, allow_nan=False, indent=2)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        Path(tmp.name).replace(path)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _assignment(sweep, env):
    """The Python sweep agent places the assigned config and fresh ID in its callback environment."""
    rid, sid, path = (env.get(k) for k in _AGENT_KEYS)
    _check(sid == sweep and rid and re.fullmatch("[A-Za-z0-9_-]+", rid) and path
           and not any(env.get(k) for k in _RESUME_KEYS),
           "Missing or stale W&B assignment")
    params = yaml.safe_load(Path(path).read_bytes())
    _check(isinstance(params, dict) and params.pop("wandb_version", 1) == 1
           and params.keys() == {"lr", "weight_decay"}, "Unexpected sweep parameters")
    values = params["lr"]["value"], params["weight_decay"]["value"]
    _check(values in _GRID.values(), "Assignment outside the frozen grid")
    return next(name for name, pair in _GRID.items() if pair == values), rid


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _receipt(spec, run_id, expected_rows, sweep, source):
    """Read only aggregate fields into the public report. Align paired rows by global ID."""
    folder = Path(spec["output"])
    launch = study41.read(folder / "receipt.json")
    result = study41.read(folder / "result.json")
    _check(launch["name"] == spec["name"] and launch["scope"] == "trial"
           and launch.get("source_sha256") == source and launch["exit_code"] == 0 and launch["status"] == "ok"
           and launch["spec_sha256"] == _sha(folder / "spec.json")
           and launch["result_sha256"] == _sha(folder / "result.json"), "Unverified launcher receipt")
    _check(study41.valid(result, spec) and result["start_update"] == 0
           and result["updates"] * spec["batch"] * 4 == spec["images"], "Mismatched trial")
    _check(result["sweep_id"] == (sweep if run_id else None)
           and (run_id is None or result["run_id"] == run_id), "Wrong model or agent identity")
    _check(all(_finite(result[k]) for k in ("ce", "top1_pct", "top5_pct"))
           and min(result["loss"], result["ce"]) >= 0
           and 0 <= result["top1_pct"] <= result["top5_pct"] <= 100, "Invalid trial metrics")
    safety = study41.safety(result)
    _check(safety == "ok" and result.get("peak_scope") is not None, "Missing or unsafe four-rank HBM evidence")
    history = (folder / "history.ndjson").read_bytes().splitlines()
    _check(len(history) == result["updates"], "Incomplete training history")
    loss = 0.
    for step, line in enumerate(history, 1):
        row = json.loads(line)
        _check(row["train/step"] == step and row["valid"] == 4 * spec["batch"]
               and all(map(_finite, row.values())) and row["train/loss"] >= 0, "Invalid training step")
        loss += row["train/loss"]
    _check(math.isclose(loss / len(history), result["loss"], rel_tol=1e-6), "Inconsistent training loss")
    url = urlsplit(result["run_url"])
    _check(re.fullmatch("[A-Za-z0-9_-]+", result["run_id"]) and url.scheme == "https" and url.hostname
           and not url.query and not url.fragment and not url.username
           and url.path.rstrip("/").endswith("/runs/" + result["run_id"]),
           "Missing or mismatched W&B run")
    with np.load(folder / "predictions.npz", allow_pickle=False) as data:
        rows, correct, ce = (data[k] for k in ("rows", "correct", "ce"))
    _check(rows.shape == correct.shape == ce.shape == expected_rows.shape and rows.dtype.kind in "iu"
           and np.array_equal(np.sort(rows), np.sort(expected_rows)), "Mismatched evaluation IDs")
    _check(np.isin(correct, (0, 1)).all() and np.isfinite(ce).all() and (ce >= 0).all()
           and abs(100 * correct.mean(dtype=np.float64) - result["top1_pct"]) < 1e-5
           and abs(ce.mean(dtype=np.float64) - result["ce"]) < 1e-5, "Inconsistent evaluation scores")
    keys = ("images", "updates", "loss", "seconds", "ips", "top1_pct", "top5_pct", "ce", "peak_gib", "capacity_gib",
            "peak_scope", "run_url", "run_id", "digest")
    record = {k: result[k] for k in keys}
    record.update(lr=spec["lr"], weight_decay=spec["weight_decay"], eligible=safety == "ok",
                  predictions_sha256=_sha(folder / "predictions.npz"), result_sha256=launch["result_sha256"],
                  history_sha256=_sha(folder / "history.ndjson"))
    return record, np.column_stack((correct, ce)).astype(np.float64)[rows.argsort()]


def _rank(row):
    return row["ce"], -row["top1_pct"], -row["ips"]


def _challenger(trials):
    _check(trials.keys() == _GRID.keys() and trials["H3"]["eligible"], "Incomplete grid or unsafe H3")
    eligible = [h for h in _GRID if h != "H3" and trials[h]["eligible"]]
    _check(eligible, "No eligible challenger")
    return min(eligible, key=lambda h: _rank(trials[h]))


def _bootstrap(candidate, reference):
    """Paired percentile intervals. Both metrics use the same 20k whole-image draws."""
    delta = candidate - reference
    delta[:, 0] *= 100
    rng = np.random.default_rng(42)
    n = len(delta)
    samples = np.empty((20_000, 2))
    for start in range(0, len(samples), 100):
        ids = rng.integers(n, size=(100, n))
        samples[start:start + 100] = delta[ids].mean(axis=1)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    report = dict(images=n, draws=len(samples), seed=42, method="paired image percentile",
                  rng="PCG64", confidence_pct=95, direction="challenger minus H3")
    for i, key in enumerate(("top1_pp", "ce")):
        report[key] = dict(delta=float(delta[:, i].mean()), low=float(bounds[0, i]), high=float(bounds[1, i]))
    return report


def _decision(trials, confirms, challenger, ci):
    a, b = confirms["H3"], confirms[challenger]
    gates = dict(lower_tuning_ce=trials[challenger]["ce"] < trials["H3"]["ce"],
                 top1_floor=ci["top1_pp"]["low"] >= -.5, headroom=a["eligible"] and b["eligible"],
                 throughput=b["ips"] >= .95 * a["ips"], confirmation_preferred=_rank(b) < _rank(a))
    return dict(gates=gates, recommendation=challenger if all(gates.values()) else "H3")


@contextmanager
def _locked(path):
    """Pass the physical lock itself to the trial. The launcher also locks its root."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def _remaining(deadline):
    seconds = deadline - time.time()
    if seconds <= 0:
        raise TimeoutError("Four-hour sweep budget exhausted")
    return seconds


class _Deadline(BaseException):
    """Do not let SDK transport retries consume a one-shot TimeoutError."""


def _alarm(*_):
    raise _Deadline


@contextmanager
def _budget(deadline):
    """Bound admission, agent wait, launches, scoring and confirmation together."""
    seconds = _remaining(deadline)
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    except _Deadline:
        raise TimeoutError("Sweep deadline") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _launch(path, fd, deadline, tune):
    env = dict(os.environ, LOCK41_FD=str(fd))
    # Child ranks own a fresh SDK service. Only the six grid runs inherit the assignment.
    for key in (*_RESUME_KEYS, "WANDB_NAME", "WANDB_SERVICE"):
        env.pop(key, None)
    if tune:
        env["WANDB_SWEEP_PARAM_PATH"] = str(Path(env["WANDB_SWEEP_PARAM_PATH"]).resolve(strict=True))
    else:
        for key in _AGENT_KEYS:
            env.pop(key, None)
    # Reserve a full minute inside the original cap for torchrun shutdown.
    seconds = int(_remaining(deadline)) - max(60, study41.SHUTDOWN_MARGIN)
    if seconds < 1:
        raise TimeoutError("Insufficient time to launch")
    cmd = ["tpu/throughput41.sh", "trial", "--spec", str(path), "--max-seconds", str(seconds)]
    process = subprocess.Popen(cmd, env=env, pass_fds=(fd,), stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        _check(process.wait(timeout=seconds + 5) == 0, "Trial failed")
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=study41.SHUTDOWN_GRACE + 5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise


def _admit(path, identity):
    """Persist the start before contacting W&B. Never replace an ambiguous creation."""
    if not path.exists():
        _check(not (path.parent / "sweep").exists() and not (path.parent / "sweep.json").exists(),
               "Existing trials without sweep state")
        start = time.time()
        state = dict(identity=identity, start=start, deadline=start + _BUDGET,
                     sweep_id=None, creation_pending=False, jobs={})
        _save(path, state)
        return state
    state = _read(path)
    _check(state["identity"] == identity and state["deadline"] == state["start"] + _BUDGET
           and state["start"] <= time.time(), "Changed sweep inputs or deadline")
    _remaining(state["deadline"])
    _check((state["sweep_id"] or (state.get("creation_pending") is False and not state["jobs"]))
           and all("receipt" in job for job in state["jobs"].values()),
           "Unresolved sweep creation or trial, refusing to fork")
    return state


def _spec(paths, dense, mode, name):
    lr, wd = _GRID[name]
    tag = f"{mode}-{name}"
    output = paths["root"] / "sweep" / tag
    return dict(data=str(paths["data"]), weights=str(paths["weights"]), manifest=str(paths["manifest"]),
                output=str(output), mode=mode, phase="dense", seed=42, images=_IMAGES[mode], warmup=3,
                offset=0, pair=0, arm="trial", name=tag, lr=lr, weight_decay=wd, **dense)


def _source(paths):
    """Pin the same executable bundle and manifests as the launcher."""
    index = study41.read(paths["root"] / "index.json")
    current = study41.source_sha256(paths)
    _check(index.get("source_sha256") == current, "Changed or unsealed launcher source")
    return current


def _run(paths, fd, wb, project, entity):
    root = paths["root"]
    state_path, summary = root / "sweep-state.json", root / "sweep.json"
    winner = root / "winner.json"
    settings = _read(winner)["dense"]
    dense = {k: settings[k] for k in ("variant", "batch", "features")}
    _check(dense["batch"] in study41.BATCHES and dense["variant"] in (*study41.VARIANTS, "combined")
           and isinstance(dense["features"], list) and set(dense["features"]) <= set(study41.VARIANTS)
           and study41.positive(settings["ips"]), "Invalid dense winner")
    identity = dict(winner_sha256=_sha(winner), manifest_sha256=_sha(paths["manifest"] / "manifest.json"),
                    project=project, entity=entity, dense=dense, grid=_CONFIG, source_sha256=_source(paths))
    state = _admit(state_path, identity)
    jobs, deadline = state["jobs"], state["deadline"]
    trials, confirms, predictions = {}, {}, {}
    report = dict(status="inconclusive", start=state["start"], deadline=deadline, dense=dense,
                  trials=trials, confirmations=confirms, recommendation=None)
    with _budget(deadline):
        try:
            _check(_sha(paths["weights"]) == _DINO, "Expected pinned DINOv2-B initialization")
            meta = partitions.metadata(paths["manifest"])
            partitions.build(paths["data"], paths["manifest"], meta["exclude_first"])
            _check(meta["splits"]["train"]["count"] >= _IMAGES["verify"], "Insufficient training rows")
            report.update(manifest_sha256=identity["manifest_sha256"], winner_sha256=identity["winner_sha256"],
                          source_sha256=identity["source_sha256"],
                          exclude_first=meta["exclude_first"], partitions=meta["splits"])
            expected = {m: partitions.rows_for(paths["manifest"], split)
                        for m, split in (("tune", "tune"), ("verify", "confirm"))}
            if wb is None:
                import wandb as wb
            if not state["sweep_id"]:
                _remaining(deadline)
                state["creation_pending"] = True
                _save(state_path, state)
                state["sweep_id"] = wb.sweep(deepcopy(_CONFIG), entity=entity, project=project)
                _check(state["sweep_id"], "No W&B sweep ID")
                state["creation_pending"] = False
                _save(state_path, state)
            sweep = report["sweep_id"] = state["sweep_id"]
            _check(isinstance(sweep, str) and re.fullmatch("[A-Za-z0-9_-]+", sweep), "Invalid sweep ID")

            def trial(mode, name, run_id=None, *, replay=False):
                _check(_sha(paths["manifest"] / "manifest.json") == identity["manifest_sha256"]
                       and _sha(winner) == identity["winner_sha256"], "Changed partitions or systems winner")
                _check(_source(paths) == identity["source_sha256"], "Changed launcher source")
                spec = _spec(paths, dense, mode, name)
                tag, output = spec["name"], Path(spec["output"])
                if not replay:
                    _check(tag not in jobs and (not run_id or all(run_id != j["run_id"] for j in jobs.values())),
                           "Repeated assignment or run ID")
                    _remaining(deadline)
                    output.mkdir(mode=0o700, parents=True)
                    _save(output / "spec.json", spec)
                    jobs[tag] = dict(run_id=run_id)
                    _save(state_path, state)
                    started = time.monotonic()
                    _launch(output / "spec.json", fd, deadline, mode == "tune")
                    jobs[tag]["wall_seconds"] = time.monotonic() - started
                _check(_read(output / "spec.json") == spec, "Changed trial spec")
                receipt, arrays = _receipt(spec, run_id, expected[mode], sweep, identity["source_sha256"])
                if replay:
                    _check(jobs[tag]["receipt"] == receipt, "Changed trial evidence")
                else:
                    _remaining(deadline)
                    jobs[tag]["receipt"] = receipt
                    _save(state_path, state)
                (trials if mode == "tune" else confirms)[name] = receipt
                # Include setup and validation on every launch, with 10% rate margin.
                if mode == "tune":
                    remaining = _remaining(deadline)
                    cost = max(max(jobs["tune-"+key]["wall_seconds"], item["seconds"])
                               for key, item in trials.items())
                    future = len(_GRID) - len(trials) + 2 * (_IMAGES["verify"] / _IMAGES["tune"])
                    required = 1.1 * cost * future + max(60, study41.SHUTDOWN_MARGIN)
                    report["projected_remaining_seconds"] = required
                    if required > remaining and not replay:
                        report["reason"] = "Incomplete grid would leave insufficient confirmation time"
                        raise TimeoutError(report["reason"])
                if mode == "verify":
                    predictions[name] = arrays

            def assigned():
                name, run_id = _assignment(sweep, os.environ)
                trial("tune", name, run_id)

            for tag, job in jobs.items():
                if tag.startswith("tune-"):
                    trial("tune", tag.removeprefix("tune-"), job["run_id"], replay=True)
            if len(trials) < len(_GRID):
                _remaining(deadline)
                wb.agent(sweep, function=assigned, entity=entity, project=project,
                         count=len(_GRID) - len(trials), max_consecutive_failed_runs=1)
            challenger = report["challenger"] = _challenger(trials)
            for name in ("H3", challenger):
                trial("verify", name, replay=f"verify-{name}" in jobs)
            _check(len({item["run_id"] for item in (*trials.values(), *confirms.values())}) == 8,
                   "Duplicated sweep or confirmation run")
            ci = report["bootstrap"] = _bootstrap(predictions[challenger], predictions["H3"])
            _remaining(deadline)
            report.update(status="complete", **_decision(trials, confirms, challenger, ci))
            state.setdefault("finished", time.time())
            _save(state_path, state)
        finally:
            report["elapsed_seconds"] = state.get("finished", time.time()) - state["start"]
            _save(summary, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["create"])
    parser.parse_args()
    os.umask(0o077)
    paths = {k: study41.absolute(var) for k, var in
             (("root", "STUDY41_ROOT"), ("manifest", "MANIFEST41"), ("data", "IMAGENET_PACK"),
              ("weights", "DINO_WEIGHTS"), ("lock", "LOCK41"))}
    study41.private(paths["root"])
    _check(not any(os.getenv(k) for k in (*_AGENT_KEYS, *_RESUME_KEYS, "LOCK41_FD")),
           "Start without previous run or agent identity")
    _check(os.getenv("WANDB_MODE", "online") == "online", "An online W&B sweep is required")
    os.environ.update(WANDB_MODE="online", WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true")
    os.environ["WANDB_DIR"] = str(paths["root"])
    with _locked(paths["lock"]) as fd:
        _run(paths, fd, None, os.getenv("WANDB_PROJECT") or "softwhere", os.getenv("WANDB_ENTITY") or None)


if __name__ == "__main__":
    main()
