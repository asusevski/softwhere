"""Read back ImageNet pilot runs without modifying the study or W&B.

Run with python -m tools.verify_imagenet41 --root STUDY41_ROOT [--output audit.json].
The inventory covers the attempts present, not future jobs. A successful audit
attests publication integrity, not eligibility for the systems or optimizer gate.
"""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile

from tools.imagenet_trace41 import parser_warnings


_CONFIG = ("name", "mode", "phase", "variant", "features", "seed", "warmup", "images",
           "batch", "pair", "arm", "lr", "weight_decay")
_CHARTS = {"perf/step_latency": "perf_step_latency.png", "xprof/dashboard": "xprof_dashboard.png",
           "xprof/roofline": "xprof_roofline.png"}
_LINK = r"https://(?:forge\.coreweave\.com/wandb|(?:app\.)?wandb\.ai)"
_ID = r"[A-Za-z0-9_-]{1,128}"
_PROJECT = r"[A-Za-z0-9_-][A-Za-z0-9_.-]*/[A-Za-z0-9_-][A-Za-z0-9_.-]*"
_STATUSES = {"running", "aborted", "timeout", "worker_failed", "missing_cleanup", "invalid_result",
             "headroom", "missing_peak", "partial_profile", "oom", "skipped_prefetch", "ok"}
_SCHEMA = "imagenet41-readback-v1"


class Mismatch(Exception):
    """Only fixed error codes, never exception messages from the SDK or private files."""


def _check(condition, code):
    if not condition:
        raise Mismatch(code)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    _check(not path.is_symlink(), "linked_evidence")
    if not path.exists():
        return {}
    _check(path.is_file(), "invalid_file")
    data = json.loads(path.read_bytes())
    _check(isinstance(data, dict), "invalid_json")
    return data


def _download(run, name, tmp):
    file = run.file(name)
    _check(file.name == name and file.size > 0, "missing_run_file")
    with file.download(root=str(tmp), replace=True) as stream:
        path = Path(stream.name)
        _check(path.resolve() == tmp / name and path.stat().st_size == file.size, "invalid_download")
        return path.read_bytes()


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _matches(actual, expected):
    if _number(expected):
        return _number(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
    return type(actual) is type(expected) and actual == expected


def _compare(index, expected, code):
    _check(all(_matches(index[k], v) for k, v in expected.items() if k in index), code)


def _metrics(run, result, folder, tmp, row):
    """Match the scalar namespaces emitted by Tracker41._publish, including the tail."""
    config = {k: result[k] for k in _CONFIG}
    live = run.config or {}
    _compare(live, config, "config_mismatch")
    if not config.keys() <= live.keys():
        import yaml

        raw = _download(run, "config.yaml", tmp)
        saved = {k: v["value"] for k, v in yaml.safe_load(raw).items() if isinstance(v, dict) and "value" in v}
        _check(config.keys() <= saved.keys(), "incomplete_config")
        # YAML 1.1 treats the SDK's unquoted 5e-05 notation as a string.
        for key in ("lr", "weight_decay"):
            if isinstance(saved[key], str) and re.fullmatch(r"\d+(?:\.\d+)?[eE][+-]?\d+", saved[key]):
                saved[key] = float(saved[key])
        _compare(saved, config, "config_mismatch")
        row["config_file_sha256"] = hashlib.sha256(raw).hexdigest()

    if result["status"] == "ok":
        fields = ("loss", "ips", "seconds", "updates")
        if result["mode"] in ("tune", "verify"):
            fields += ("ce", "top1_pct", "top5_pct")
        _check(all(_number(result.get(k)) for k in fields)
               and re.fullmatch("[a-f0-9]{64}", result.get("digest", ""))
               and math.isclose(result["ips"] * result["seconds"], result["images"], rel_tol=1e-5),
               "invalid_result_metrics")
    expected = {"trial/" + k: v for k, v in result.items() if _number(v) or isinstance(v, bool)}
    expected.update({"timing/" + k: v for k, v in result["timings"].items()})
    for key in ("peak_gib", "capacity_gib", "rank_step_seconds"):
        _check(len(result[key]) == 4, "rank_count")
        expected.update({f"rank{i}/{key}": v for i, v in enumerate(result[key]) if v is not None})
    if result["mode"] == "tune" and result["status"] == "ok":
        expected["tuning/cross_entropy"] = result["ce"]
    expected.update(result.get("xprof", {}))
    history = folder / "history.ndjson"
    if history.is_file():
        _check(not history.is_symlink(), "linked_history")
        records = [json.loads(line) for line in history.read_bytes().splitlines()]
        _check(len(records) == result["updates"] > 0, "history_length")
        count = loss = 0
        for i, record in enumerate(records, 1):
            _check(record["train/step"] == i and record["valid"] == min(4 * result["batch"], result["images"] - count)
                   and all((k == "valid" or k.startswith("train/")) and _number(v) for k, v in record.items()),
                   "history_step")
            count += record["valid"]
            loss += record["train/loss"] * record["valid"]
        _check(count == result["images"] and _matches(loss / count, result["loss"]), "history_loss")
        expected.update(records[-1])
        row["history_steps"] = len(records)

    live = run.summary_metrics or {}
    _compare(live, expected, "indexed_metric_mismatch")
    required = expected.keys() | (_CHARTS.keys() if result["mode"] == "profile" else set())
    row["summary_source"] = "index"
    if not required <= live.keys():
        raw = _download(run, "wandb-summary.json", tmp)
        saved = json.loads(raw)
        _check(required <= saved.keys(), "incomplete_summary")
        _compare(saved, expected, "saved_metric_mismatch")
        for key in _CHARTS.keys() & live.keys():
            _check(live[key]["sha256"] == saved[key]["sha256"], "indexed_chart_mismatch")
        row.update(summary_source="wandb-summary.json", summary_file_sha256=hashlib.sha256(raw).hexdigest())
    else:
        saved = live
    row["metrics_verified"] = len(expected)
    return saved


def _profile(run, result, folder, tmp, row, cached):
    """Use the immutable artifact logged by this run, never an alias or an arbitrary URL."""
    profiles = [a for a in run.logged_artifacts() if a.type == "xprof-profile"]
    _check(len(profiles) == 1, "profile_count")
    art = profiles[0]
    slug = f"xprof-{run.id}"
    url = art.url
    match = re.fullmatch(rf"{_LINK}/({_PROJECT})/artifacts/xprof-profile/{slug}/(v[0-9]+)/?", url)
    _check(match and match[1] == row["project"] and art.name == f"{slug}:{match[2]}"
           and art.id and art.id == result.get("profile_id") and str(art.state).upper().split(".")[-1] == "COMMITTED"
           and url.rstrip("/") == result["profile_url"].rstrip("/"), "profile_identity")
    row["profile_url"] = url
    digest = art.digest  # The SDK recomputes this property once the manifest has loaded.
    manifest = art.manifest
    _check(re.fullmatch(r"[0-9a-f]{32,64}", digest) and manifest.digest() == digest, "manifest_digest")
    entries = manifest.entries
    _check(entries and art.size == sum(e.size for e in entries.values()) > 0, "artifact_size")
    for name, entry in entries.items():
        path = Path(name)
        _check(name and str(entry.path) == name == path.as_posix() and not path.is_absolute()
               and ".." not in path.parts and "\\" not in name and entry.ref is None, "unsafe_artifact")
    local = folder / "profile"
    _check(local.is_dir() and not local.is_symlink(), "missing_local_profile")
    for path in local.rglob("*"):
        if path.name.endswith((".pb", ".pt.trace.json", ".png", "xprof_summary.json")):
            _check(path.relative_to(local).as_posix() in entries, "missing_profile_entry")
    hashes = {}
    for name, entry in entries.items():
        path = local / name
        _check(path.resolve().is_relative_to(local.resolve()) and path.is_file()
               and path.stat().st_size == entry.size, "local_profile_file")
        hashes[name] = _sha(path)
    tree = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    row.update(artifact_digest=digest, profile_sha256=tree, profile_bytes=art.size)
    # Reuse only a prior actual download of exactly these bytes. Recheck the
    # current remote manifest and local files, including every raw trace.
    if cached and all(row[k] == cached.get(k) for k in
                      ("run_url", "result_sha256", "profile_url", "artifact_digest", "profile_sha256")):
        art.verify(root=str(local))
        row["profile_source"] = "verified_cache"
    else:
        target = tmp / "artifact"
        art.download(root=str(target), skip_cache=True)
        art.verify(root=str(target))
        for name, sha in hashes.items():
            path = target / name
            _check(path.resolve().is_relative_to(target) and _sha(path) == sha, "profile_sha256")
        row["profile_source"] = "download"
    row["profile_files_verified"] = len(hashes)

    planes = {(local / n).resolve() for n in entries if n.endswith(".xplane.pb")}
    traces = [n for n in entries if n.endswith(".pt.trace.json")]
    _check(planes and len(planes) == result.get("trace_count") and len(traces) == 1
           and all(p.stat().st_size > 0 for p in planes) and "xprof_summary.json" in entries
           and set(_CHARTS.values()) <= entries.keys(), "incomplete_profile")
    summary = _read(local / "xprof_summary.json")
    _check(summary.get("run_name") == run.name and summary.get("summary"), "profile_summary")
    xprof = {k: v for k, v in result["xprof"].items() if k.startswith("xprof/")}
    _check(xprof and xprof.keys() <= summary["summary"].keys(), "profile_summary_fields")
    _compare(summary["summary"], xprof, "profile_summary_metrics")
    events = _read(local / traces[0])["traceEvents"]
    prefix = result["phase"] + "#"
    spans = sorted((e for e in events if e.get("ph") == "X" and str(e.get("name")).startswith(prefix)),
                   key=lambda e: e["ts"])
    row.update(xplanes=len(planes), recorded_steps=len(spans))
    _check(result.get("profile_complete") is True and result["warmup"] == 3 and result["updates"] == 5
           and result["xprof"]["perf/total_steps"] == 5 and result["images"] == 20 * result["batch"]
           and [s["name"] for s in spans] == [prefix + str(i) for i in range(5)]
           and all(_number(s["ts"]) and _number(s["dur"]) and s["dur"] >= 0 for s in spans),
           "partial_trace")
    row["partial_trace"] = False
    return hashes


def _charts(run, summary, hashes, tmp, row):
    for key, filename in _CHARTS.items():
        image = summary[key]
        name = image["path"]
        _check(re.fullmatch(r"media/images/[\w./-]+\.png", name) and ".." not in Path(name).parts
               and image["sha256"] == hashes[filename], "chart_identity")
        _check(hashlib.sha256(_download(run, name, tmp)).hexdigest() == hashes[filename], "chart_bytes")
    row["charts_verified"] = len(_CHARTS)


def _inventory(root):
    """Include attempts interrupted before receipt commit, even in a partial mirror."""
    index = _read(root / "index.json")
    paths = {}
    for item in index.get("trials", []):
        rel = item["output"]
        _check(re.fullmatch(r"(trials|sweep)/[\w.-]+", rel) and rel.split("/")[1] not in (".", "..")
               and rel not in paths, "invalid_index")
        paths[rel] = item
    for group in ("trials", "sweep"):
        parent = root / group
        _check(not parent.is_symlink(), "linked_trial_root")
        if parent.is_dir():
            for p in sorted(parent.iterdir()):
                if p.is_dir() or p.is_symlink():
                    paths.setdefault(f"{group}/{p.name}", {})
    state = _read(root / "sweep-state.json")
    summary = _read(root / "sweep.json")
    jobs = state.get("jobs", {})
    for key, mode in (("trials", "tune"), ("confirmations", "verify")):
        for label, rec in summary.get(key, {}).items():
            job = jobs.setdefault(f"{mode}-{label}", {})
            _check(job.setdefault("receipt", rec) == rec, "sweep_receipt_mismatch")
    for name in jobs:
        _check(re.fullmatch(r"(tune|verify)-H[1-6]", name), "invalid_assignment")
        paths.setdefault("sweep/" + name, {})
    return index, paths, jobs, state, summary


def _trial(folder, item, source, job, context, api, tmp, row, cache):
    _check(not folder.is_symlink(), "linked_trial")

    def local(key):
        try:
            return _read(folder / (key + ".json"))
        except (ValueError, OSError):
            row["issues"].append("invalid_" + key)
            return {}

    spec, receipt, result = local("spec"), local("receipt"), local("result")
    launch = receipt or item
    saved = job.get("receipt", {})
    name = spec.get("name") or launch.get("name") or result.get("name") or (folder.name if job else row["name"])
    if re.fullmatch(r"[A-Za-z0-9_-]{1,100}", name):
        row["name"] = name
    status = launch.get("status")
    row["launch"] = status if status in _STATUSES else "missing"
    row["missing_result"] = not result
    row["partial_trace"] = spec.get("mode", launch.get("mode", result.get("mode"))) == "profile"
    issues = row["issues"]
    if receipt and item and receipt != item:
        issues.append("index_mismatch")
    if launch and source and launch.get("source_sha256") != source:
        issues.append("source_mismatch")
    if launch.get("spec_sha256") and (not spec or _sha(folder / "spec.json") != launch["spec_sha256"]):
        issues.append("spec_sha256")
    if status == "ok" and (not receipt or launch.get("exit_code") != 0 or not launch.get("spec_sha256")
                           or not launch.get("result_sha256") or result.get("status") != "ok"):
        issues.append("unsealed_success")
    if result and result.get("status") == "ok" and not receipt:
        issues.append("missing_receipt")
    if launch.get("name", name) != name or launch.get("mode", spec.get("mode")) != spec.get("mode"):
        issues.append("launcher_mismatch")

    url = result.get("run_url") or launch.get("run_url") or saved.get("run_url")
    rid = result.get("run_id") or job.get("run_id") or saved.get("run_id")
    if not (url or rid):
        if status == "ok" or result.get("status") == "ok" or result.get("profile_url") or launch.get("profile_url"):
            issues.append("missing_publication")
        return
    if url:
        match = re.fullmatch(rf"{_LINK}/({_PROJECT})/runs/({_ID})/?", url)
        _check(match and (not rid or rid == match[2]), "invalid_run_link")
        rid = match[2]
        context.setdefault("project", match[1])
        _check(context["project"] == match[1], "wrong_project")
    project = context.get("project")
    _check(project and re.fullmatch(_PROJECT, project) and re.fullmatch(_ID, rid), "invalid_run_id")
    row.update(project=project, run_id=rid, stage="run_lookup")
    run = api.run(f"{project}/{rid}")
    _check(run.id == rid and re.fullmatch(rf"{_LINK}/{re.escape(project)}/runs/{rid}/?", run.url),
           "wrong_run")
    row.update(run_url=run.url, stage="result_download")
    raw = _download(run, "result.json", tmp)
    sha = hashlib.sha256(raw).hexdigest()
    row["result_sha256"] = sha
    if result and _sha(folder / "result.json") != sha:
        issues.append("result_sha256")
    for seal in (launch, saved):
        if seal.get("result_sha256") and seal["result_sha256"] != sha:
            issues.append("result_seal")
        if seal.get("run_url") and seal["run_url"] != url:
            issues.append("run_link_mismatch")
    row["result_matched"] = bool(result) and not {"result_sha256", "result_seal"}.intersection(issues)
    if not result:
        issues.append("missing_result")
    actual = json.loads(raw)
    _check(actual["run_id"] == rid and actual["run_url"] == url and run.name == actual["name"] == name
           and run.job_type == "imagenet-perf", "run_identity")
    if run.state != "finished":
        issues.append("unfinished_run")
    if not spec or any(actual.get(k) != spec.get(k) for k in _CONFIG):
        issues.append("spec_mismatch")
    if launch.get("profile_url") and launch["profile_url"] != actual.get("profile_url"):
        issues.append("profile_link_mismatch")
    if (job.get("run_id") and job["run_id"] != rid) or (saved and saved.get("run_id") != rid):
        issues.append("assignment_mismatch")
    if saved.get("history_sha256"):
        history = folder / "history.ndjson"
        if history.is_file() and not history.is_symlink() and _sha(history) != saved["history_sha256"]:
            issues.append("history_sha256")
    tune = actual["mode"] == "tune"
    if tune and actual.get("sweep_id") and re.fullmatch(_ID, actual["sweep_id"]):
        context.setdefault("sweep_id", actual["sweep_id"])
    expected = context.get("sweep_id") if tune else None
    if (tune and not expected) or actual.get("sweep_id") != expected or run.sweep_name != expected:
        issues.append("sweep_membership")
    else:
        row["sweep_id"] = expected

    hashes = None
    if actual["mode"] == "profile":
        row.update(stage="profile_readback", partial_trace=True)
        try:
            hashes = _profile(run, actual, folder, tmp, row, cache.get(run.url))
        except Mismatch as exc:
            issues.append(str(exc))
        except Exception:
            issues.append("profile_readback")
    row["stage"] = "metrics_readback"
    metrics = _metrics(run, actual, folder, tmp, row)
    if hashes:
        row["stage"] = "chart_readback"
        _charts(run, metrics, hashes, tmp, row)
    row["verified"] = not issues


def audit(root, api, *, project=None, sweep_id=None, previous=None):
    """Audit independent trials even when another run is missing or corrupt."""
    root = Path(root).resolve(strict=True)
    _check(root.is_dir(), "invalid_study")
    index, paths, jobs, state, summary = _inventory(root)
    context = {}
    identity = state.get("identity", {})
    if identity.get("entity") and identity.get("project"):
        assigned = f"{identity['entity']}/{identity['project']}"
        _check(not project or project == assigned, "wrong_sweep_project")
        project = assigned
    if project:
        _check(re.fullmatch(_PROJECT, project), "invalid_project")
        context["project"] = project
    for sid in (sweep_id, state.get("sweep_id"), summary.get("sweep_id")):
        if sid:
            _check(re.fullmatch(_ID, sid) and context.setdefault("sweep_id", sid) == sid, "sweep_identity")
    cache = {}
    if previous:
        _check(previous.get("schema") == _SCHEMA, "invalid_cache")
        cache = {r["run_url"]: r for r in previous["runs"] if r.get("verified") and r.get("profile_sha256")}
    rows, seen = [], {}
    for rel, item in paths.items():
        folder = root / rel
        row = dict(name=f"attempt-{len(rows)+1}", launch="missing", verified=False, issues=[],
                   missing_result=True, partial_trace=False, stage="local_evidence")
        rows.append(row)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                _trial(folder, item, index.get("source_sha256"), jobs.get(folder.name, {}),
                       context, api, Path(tmp).resolve(), row, cache)
        except Mismatch as exc:
            row["issues"].append(str(exc))
        except Exception:
            row["issues"].append(row["stage"])
        row.pop("stage")
        if row.get("profile_url"):
            row["trace_limit_warnings"] = parser_warnings(root, folder)
            if row["trace_limit_warnings"]:
                row["partial_trace"] = True
            row["trace_status"] = ("partial" if row["partial_trace"] else
                                   "unknown" if row["trace_limit_warnings"] is None else "complete")
        if rid := row.get("run_id"):
            if rid in seen:
                for duplicate in (row, seen[rid]):
                    duplicate["verified"] = False
                    duplicate["issues"].append("duplicate_run")
            seen[rid] = row
    failed = [r["name"] for r in rows if r["issues"]]
    verified = sum(r["verified"] for r in rows)
    sha_matches = dict(results=sum(bool(r.get("result_matched")) for r in rows),
                       profile_files=sum(r.get("profile_files_verified", 0) for r in rows),
                       chart_files=sum(r.get("charts_verified", 0) for r in rows))
    return dict(schema=_SCHEMA, **context, ok=bool(verified) and not failed, attempts=len(rows),
                verified=verified, failed=failed, sha256_matches=sha_matches,
                missing_results=[r["name"] for r in rows if r["missing_result"]],
                unsuccessful=[r["name"] for r in rows if r["launch"] != "ok"],
                partial_traces=[r["name"] for r in rows if r["partial_trace"]], runs=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--project", help="Pin ENTITY/PROJECT (otherwise inferred from the first run URL)")
    parser.add_argument("--sweep-id", help="Pin the sweep when only a subset of trials is available")
    parser.add_argument("--output", type=Path, help="New private JSON file (default stdout)")
    parser.add_argument("--reuse", type=Path, help="Trusted previous audit for unchanged profile downloads only")
    parser.add_argument("--require", action="store_true", help="Also reject missing or unsuccessful attempts")
    args = parser.parse_args(argv)
    # SDK diagnostics can contain signed storage URLs or private machine paths.
    level = logging.root.manager.disable
    quiet = dict(WANDB_SILENT="true", WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true")
    before = {k: os.environ.get(k) for k in quiet}
    try:
        if args.output and (args.output.exists() or args.output.is_symlink()):
            raise Mismatch("output_exists")
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            os.environ.update(quiet)
            import wandb

            report = audit(args.root, wandb.Api(timeout=60), project=args.project, sweep_id=args.sweep_id,
                           previous=_read(args.reuse) if args.reuse else None)
        if args.require and (report["unsuccessful"] or report["partial_traces"]):
            report["ok"] = False
        text = json.dumps(report, allow_nan=False, indent=2) + "\n"
        if args.output:
            fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as stream:
                stream.write(text)
        else:
            print(text, end="")
        return 0 if report["ok"] else 1
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc) if isinstance(exc, Mismatch) else "audit_unavailable"}))
        return 2
    finally:
        logging.disable(level)
        for key, old in before.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


if __name__ == "__main__":
    raise SystemExit(main())
