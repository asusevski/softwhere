"""All readbacks use mock W&B objects. No service, credentials, training or git."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import verify_imagenet41 as audit
from tpu.study41 import spec_for


BASE = "https://forge.coreweave.com/wandb/lab/softwhere"
PLANE = "plugins/profile/test/host-private.xplane.pb"


def _encode(data):
    return json.dumps(data, sort_keys=True).encode()


def _put(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def _artifact(folder, run, steps):
    events = [dict(ph="X", name=f"dense#{i}", ts=i, dur=.5) for i in range(steps)]
    files = {PLANE: b"raw profile", "private-host.pt.trace.json": _encode({"traceEvents": events}),
             "xprof_summary.json": _encode(dict(run_name=run.name, summary={"xprof/duty_cycle_pct": 91.2}))}
    for key, name in audit._CHARTS.items():
        files[name] = b"image " + name.encode()
        path = f"media/images/{key}_xyz.png"
        run.data[path] = files[name]
        run.summary_metrics[key] = dict(path=path, sha256=sha256(files[name]).hexdigest())
    entries = {}
    for name, payload in files.items():
        digest = _put(folder / "profile" / name, payload)
        entries[name] = SimpleNamespace(path=name, size=len(payload), digest=digest, ref=None)

    def download(root, skip_cache):
        assert skip_cache
        for k, raw in files.items():
            _put(Path(root) / k, raw)

    def verify(root):
        for name, entry in entries.items():
            if sha256((Path(root) / name).read_bytes()).hexdigest() != entry.digest:
                raise ValueError("secret in W&B exception")

    art = SimpleNamespace(type="xprof-profile", name=f"xprof-{run.id}:v0", state="COMMITTED",
                          url=f"{BASE}/artifacts/xprof-profile/xprof-{run.id}/v0", id="artifact-id",
                          digest="c"*32, size=sum(map(len, files.values())), data=files,
                          manifest=SimpleNamespace(entries=entries, digest=lambda: "c"*32),
                          download=Mock(side_effect=download), verify=Mock(side_effect=verify))
    run.logged_artifacts = Mock(return_value=[art])
    return art


def _trial(root, mode="screen", rid="abc", *, status="ok", steps=5):
    name = f"{mode}-H3" if mode in ("tune", "verify") else f"{mode}-dense-A"
    out = root / ("sweep" if mode in ("tune", "verify") else "trials") / (name if "H3" in name else name+"-"+rid)
    config = spec_for(name, mode, "dense", images=320, arm="A")
    config.pop("offset")
    spec = dict(config, offset=0, output="/private/remote/trial", data="/private/dataset")
    run = SimpleNamespace(id=rid, name=name, job_type="imagenet-perf", state="finished", config=config.copy(),
                          url=f"{BASE}/runs/{rid}", sweep_name="grid1" if mode == "tune" else None,
                          summary_metrics={}, data={})

    def fetch(name):
        raw = run.data[name]

        def download(root, replace):
            path = Path(root) / name
            _put(path, raw)
            return path.open()

        return SimpleNamespace(name=name, size=len(raw), download=download)

    run.file = Mock(side_effect=fetch)
    result = dict(config, run_id=rid, run_url=run.url, sweep_id=run.sweep_name, status="ok",
                  loss=1., updates=5, seconds=10., ips=32., digest="d"*64, profile_url=None,
                  peak_reliable=True, peak_gib=[8.]*4, capacity_gib=[32.]*4, rank_step_seconds=[9.]*4,
                  timings={"loader": 2., "update": 8.})
    if mode in ("tune", "verify"):
        result.update(ce=1.2, top1_pct=10., top5_pct=45.)
    if mode == "tune":
        run.summary_metrics["tuning/cross_entropy"] = result["ce"]
    if mode == "profile":
        art = _artifact(out, run, steps)
        result.update(profile_complete=True, profile_id=art.id, profile_url=art.url, trace_count=1,
                      xprof={"perf/total_steps": 5., "xprof/duty_cycle_pct": 91.2})
        run.summary_metrics.update(result["xprof"])
    run.summary_metrics.update({"trial/"+k: v for k, v in result.items() if isinstance(v, (int, float))})
    run.summary_metrics.update({"timing/loader": 2., "timing/update": 8.})
    for i in range(4):
        for k in ("peak_gib", "capacity_gib", "rank_step_seconds"):
            run.summary_metrics[f"rank{i}/{k}"] = result[k][i]
    history = [{"train/step": i, "train/loss": 1., "valid": 64} for i in range(1, 6)]
    run.summary_metrics.update(history[-1])
    run.data.update({"result.json": _encode(result), "wandb-summary.json": _encode(run.summary_metrics),
                     "config.yaml": _encode({k: {"value": v} for k, v in config.items()})})
    spec_sha = _put(out / "spec.json", _encode(spec))
    result_sha = _put(out / "result.json", run.data["result.json"])
    _put(out / "history.ndjson", b"\n".join(map(_encode, history)))
    receipt = dict(name=name, mode=mode, output=out.relative_to(root).as_posix(), exit_code=0, status=status,
                   source_sha256="a"*64, run_url=run.url, spec_sha256=spec_sha, result_sha256=result_sha)
    _put(out / "receipt.json", _encode(receipt))
    return out, run


def _api(*runs):
    lookup = {f"lab/softwhere/{run.id}": run for run in runs}
    return SimpleNamespace(run=Mock(side_effect=lookup.__getitem__))


def test_receipts_and_real_profile_bytes_with_optional_repeat(tmp_path):
    out, run = _trial(tmp_path, "profile")
    receipt = json.loads((out / "receipt.json").read_text())
    _put(tmp_path / "index.json", _encode(dict(trials=[receipt], source_sha256="a"*64)))
    art, = run.logged_artifacts()
    api = _api(run)
    result = audit.audit(tmp_path, api)
    assert result["ok"] and result["verified"] == 1 and not result["partial_traces"]
    row, = result["runs"]
    assert row["profile_url"] == art.url and row["recorded_steps"] == 5
    assert row["profile_source"] == "download" and row["history_steps"] == 5
    assert row["trace_status"] == "unknown"
    _put(out / "launch.log", b"Hit maximum event limit of 1000000, truncating trace parsing to avoid OOM.\n")
    assert result["sha256_matches"] == dict(results=1, profile_files=6, chart_files=3)
    assert "private" not in json.dumps(result)
    cached = audit.audit(tmp_path, api, previous=result)
    assert cached["ok"] and cached["runs"][0]["profile_source"] == "verified_cache"
    assert cached["partial_traces"] == [run.name]
    assert cached["runs"][0]["trace_status"] == "partial"
    assert art.download.call_count == 1 and art.verify.call_count == 2 and api.run.call_count == 2
    _put(out / "profile" / PLANE, b"bad profile")
    assert not audit.audit(tmp_path, api, previous=cached)["ok"]
    assert art.download.call_count == 2


@pytest.mark.parametrize("bad", ["manifest", "payload", "ref", "trace", "chart", "id", "local", "scope"])
def test_profile_fails_closed(tmp_path, bad):
    out, run = _trial(tmp_path, "profile", steps=4 if bad == "trace" else 5)
    art, = run.logged_artifacts()
    if bad == "manifest":
        art.digest = "b"*32
    if bad == "payload":
        art.data[PLANE] = b"bad profile"
    if bad == "ref":
        art.manifest.entries[PLANE].ref = "https://invalid.example/secret"
    if bad == "chart":
        run.data[run.summary_metrics["xprof/dashboard"]["path"]] = b"bad"
    if bad == "id":
        art.id = "different"
    if bad == "local":
        (out / "profile" / PLANE).unlink()
    if bad == "scope":
        run.summary_metrics["perf/total_steps"] = 3
    result = audit.audit(tmp_path, _api(run))
    assert not result["ok"] and result["failed"] == [run.name]
    assert "secret" not in json.dumps(result)
    if bad == "trace":
        assert result["partial_traces"] == [run.name] and result["runs"][0]["recorded_steps"] == 4
    if bad in ("manifest", "id", "ref"):
        art.download.assert_not_called()


@pytest.mark.parametrize("field", ["trial/loss", "timing/update", "rank3/peak_gib", "train/step", "tuning/cross_entropy"])
def test_index_fallback_and_conflicts(tmp_path, field):
    _, run = _trial(tmp_path, "tune")
    run.config, run.summary_metrics = {}, {}
    report = audit.audit(tmp_path, _api(run), sweep_id="grid1")
    row, = report["runs"]
    assert report["ok"] and row["summary_source"] == "wandb-summary.json"
    assert len(row["summary_file_sha256"]) == len(row["config_file_sha256"]) == 64
    run.summary_metrics[field] = -1
    bad = audit.audit(tmp_path, _api(run))
    assert bad["runs"][0]["issues"] == ["indexed_metric_mismatch"]
    run.summary_metrics = {}
    run.data["wandb-summary.json"] = b"{}"
    assert not audit.audit(tmp_path, _api(run))["ok"]


@pytest.mark.parametrize("bad", ["tune", "verify", "assignment", "config", "run", "saved", "duplicate"])
def test_membership_and_identity(tmp_path, bad):
    out, tune = _trial(tmp_path, "tune", "ab")
    _, verify = _trial(tmp_path, "verify", "cd")
    state = {"sweep_id": "grid1", "jobs": {"tune-H3": {"run_id": tune.id}, "verify-H3": {"run_id": None}}}
    _put(tmp_path / "sweep-state.json", _encode(state))
    api = _api(tune, verify)
    report = audit.audit(tmp_path, api)
    assert report["verified"] == 2 and report["sweep_id"] == "grid1"
    if bad == "tune":
        tune.sweep_name = "other"
    if bad == "verify":
        verify.sweep_name = "grid1"
    if bad == "assignment":
        state["jobs"]["tune-H3"]["run_id"] = "other"
        _put(tmp_path / "sweep-state.json", _encode(state))
    if bad == "config":
        tune.config["batch"] = 32
    if bad == "run":
        tune.state = "crashed"
    if bad == "saved":
        tune.data["result.json"] += b" "
    if bad == "duplicate":
        shutil.copytree(out, tmp_path / "trials" / "duplicate")
    assert not audit.audit(tmp_path, api)["ok"]


def test_partial_with_failed_published_and_unpublished_attempts(tmp_path):
    out, run = _trial(tmp_path, status="headroom")
    failed = dict(name="oom-test", status="oom", output="trials/oom-test")
    pending = dict(name="in-flight", status="running", output="trials/pending")
    _put(tmp_path / "index.json", _encode(dict(trials=[failed, pending])))
    api = _api(run)
    report = audit.audit(tmp_path, api)
    api.run.assert_called_once_with("lab/softwhere/abc")
    assert report["ok"] and report["verified"] == 1 and report["attempts"] == 3
    assert report["missing_results"] == ["oom-test", "in-flight"]
    assert report["unsuccessful"] == ["oom-test", "in-flight", run.name]
    (out / "result.json").unlink()
    missing = audit.audit(tmp_path, api)
    assert not missing["ok"] and api.run.call_count == 2 and missing["failed"] == [run.name]


def test_hostile_url_and_unsealed_success(tmp_path):
    out, run = _trial(tmp_path)
    (out / "receipt.json").unlink()
    api = _api(run)
    assert audit.audit(tmp_path, api)["runs"][0]["issues"] == ["missing_receipt"]
    raw = json.loads(run.data["result.json"])
    raw["run_url"] += "?signed=private"
    _put(out / "result.json", _encode(raw))
    report = audit.audit(tmp_path, api)
    assert api.run.call_count == 1 and not report["ok"] and "private" not in json.dumps(report)


def test_cli_private_output_and_no_exception_leak(tmp_path, monkeypatch, capsys):
    _, run = _trial(tmp_path)
    api = _api(run)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda timeout: api))
    args = ["--root", str(tmp_path)]
    output = tmp_path / "audit.json"
    assert audit.main([*args, "--output", str(output)]) == 0
    assert output.stat().st_mode & 0o777 == 0o600 and json.loads(output.read_text())["ok"]
    assert audit.main([*args, "--output", str(output)]) == 2
    capsys.readouterr()

    def fail(_):
        print("secret passphrase", file=sys.stderr)
        raise RuntimeError("authorization=secret")

    api.run.side_effect = fail
    assert audit.main(args) == 1
    captured = capsys.readouterr()
    assert not captured.err and "secret" not in captured.out
    assert json.loads(captured.out)["runs"][0]["issues"] == ["run_lookup"]


def test_bad_attempt_does_not_block_following_trials(tmp_path):
    out, first = _trial(tmp_path, rid="a")
    _, second = _trial(tmp_path, "profile", rid="b")
    (out / "result.json").write_bytes(b'{"private":')
    api = _api(first, second)
    report = audit.audit(tmp_path, api)
    assert not report["ok"] and report["verified"] == 1 and api.run.call_count == 2
    assert report["missing_results"] == [first.name] and "private" not in json.dumps(report)


def test_sweep_summary_assignment_and_history_tamper(tmp_path):
    out, run = _trial(tmp_path, "tune")
    record = dict(run_id=run.id, run_url=run.url, result_sha256=sha256(run.data["result.json"]).hexdigest(),
                  history_sha256=sha256((out / "history.ndjson").read_bytes()).hexdigest())
    _put(tmp_path / "sweep.json", _encode(dict(sweep_id="grid1", trials={"H3": record})))
    assert audit.audit(tmp_path, _api(run))["ok"]
    history = out / "history.ndjson"
    history.write_bytes(history.read_bytes().replace(b'"valid": 64', b'"valid": 15', 1))
    row, = audit.audit(tmp_path, _api(run))["runs"]
    assert "history_sha256" in row["issues"] and "history_step" in row["issues"]


def test_cli_strict_and_traversal(tmp_path, monkeypatch, capsys):
    _, run = _trial(tmp_path)
    api = _api(run)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda timeout: api))
    args = ["--root", str(tmp_path), "--project", "lab/softwhere"]
    _put(tmp_path / "index.json", _encode({"trials": [{"output": "trials/queued", "status": "running"}]}))
    assert audit.main(args) == 0
    assert audit.main([*args, "--require"]) == 1
    capsys.readouterr()
    _put(tmp_path / "index.json", _encode({"trials": [{"output": "trials/../private"}]}))
    assert audit.main(args) == 2
    assert "private" not in capsys.readouterr().out and api.run.call_count == 2


def test_smoke_history_has_partial_final_batch(tmp_path):
    out, run = _trial(tmp_path, "smoke")
    config = run.config
    config.update(images=79, warmup=0)
    first = {"train/step": 1, "train/loss": 1., "valid": 64}
    last = {"train/step": 2, "train/loss": 2., "valid": 15}
    _put(out / "history.ndjson", _encode(first) + b"\n" + _encode(last))
    updates = dict(images=79, updates=2, warmup=0, loss=94/79, ips=7.9)
    run.summary_metrics.update(last)
    run.summary_metrics.update({"trial/"+k: v for k, v in updates.items()})
    run.data["result.json"] = _encode(dict(json.loads(run.data["result.json"]), **updates))
    rec = json.loads((out / "receipt.json").read_text())
    rec.update(result_sha256=_put(out / "result.json", run.data["result.json"]),
               spec_sha256=_put(out / "spec.json", _encode(config)))
    _put(out / "receipt.json", _encode(rec))
    assert audit.audit(tmp_path, _api(run))["ok"]
