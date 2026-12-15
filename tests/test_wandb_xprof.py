"""Unit & integration tests for W&B + XProf telemetry, parsing, and chart rendering."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import wandb_xprof
from tokenlearner import xprof_wandb as otl_xprof_wandb


def _sample_tpu_v6e_payloads():
    """Realistic XProf JSON schemas modeled directly on TPU v6e `.xplane.pb` output."""
    overview = [
        {
            "p": {
                "device_duty_cycle_percent": "6.6%",
                "device_duty_cycle_high_confidence_percent": "6.4%",
                "device_idle_time_percent": "93.4%",
                "device_tf_op_percent": "43.7%",
                "host_tf_op_percent": "56.3%",
                "host_idle_time_percent": "100.0%",
                "mxu_utilization_percent": "4.2%",
                "hbm_utilization_percent": "1.8%",
                "flop_rate_utilization_relative_to_roofline": "0.18%",
                "memory_bw_utilization_relative_to_hw_limit": "0.18%",
            },
            "cols": [],
            "rows": [],
        },
        {
            "p": {
                "steptime_ms_average": "12.50",
                "tc_compute_ms_average": "0.82",
                "tc_idle_ms_average": "11.68",
                "infeed_percent_average": "2.1",
                "host_transfer_ms_average": "0.35",
            },
            "cols": [],
            "rows": [],
        },
        {
            "p": {
                "device_type": "TPU v6 Lite",
                "device_core_count": "1",
            },
            "cols": [],
            "rows": [],
        },
    ]

    roofline = [
        {
            "p": {
                "peak_flop_rate": "946700",
                "peak_hbm_bw": "1525.5",
                "hbm_ridge_point": "577.963",
                "peak_vmem_read_bw": "21696.1",
                "peak_vmem_write_bw": "15020.4",
            },
            "cols": [
                {"id": "step", "type": "string"},
                {"id": "rank", "type": "number"},
                {"id": "category", "type": "string"},
                {"id": "operation", "type": "string"},
                {"id": "occurrences", "type": "number"},
                {"id": "total_time", "type": "number"},
                {"id": "total_self_time", "type": "number"},
                {"id": "total_self_time_percent", "type": "number"},
                {"id": "dma_stall_percent", "type": "number"},
                {"id": "measured_flop_rate", "type": "number"},
                {"id": "hbm_bw", "type": "number"},
                {"id": "operational_intensity", "type": "number"},
                {"id": "bound_by", "type": "string"},
                {"id": "roofline_efficiency", "type": "number"},
                {"id": "compute_efficiency", "type": "number"},
                {"id": "max_mem_bw_utilization", "type": "number"},
            ],
            "rows": [
                {
                    "c": [
                        {"v": "Total"}, {"v": 0.0}, {"v": "Program"}, {"v": "Program"},
                        {"v": 1.0}, {"v": 47754.7}, {"v": 0.0}, {"v": 0.0}, {"v": 0.0},
                        {"v": 8.69}, {"v": 2.74}, {"v": 2.96}, {"v": "HBM"},
                        {"v": 0.0018}, {"v": 0.00001}, {"v": 0.0018},
                    ]
                },
                {
                    "c": [
                        {"v": "Total"}, {"v": 1.0}, {"v": "convolution"}, {"v": "convolution.4"},
                        {"v": 30.0}, {"v": 240.0}, {"v": 240.0}, {"v": 0.005}, {"v": 0.04},
                        {"v": 858.3}, {"v": 37.6}, {"v": 21.3}, {"v": "HBM"},
                        {"v": 0.025}, {"v": 0.0009}, {"v": 0.025},
                    ]
                },
                {
                    "c": [
                        {"v": "Total"}, {"v": 2.0}, {"v": "dot"}, {"v": "dot.7"},
                        {"v": 20.0}, {"v": 180.0}, {"v": 180.0}, {"v": 0.0038}, {"v": 0.01},
                        {"v": 120000.0}, {"v": 180.0}, {"v": 660.0}, {"v": "Compute"},
                        {"v": 0.127}, {"v": 0.127}, {"v": 0.118},
                    ]
                },
            ],
        }
    ]

    hlo_stats = {
        "cols": [
            {"id": "rank", "type": "number"},
            {"id": "category", "type": "string"},
            {"id": "hlo_op_name", "type": "string"},
            {"id": "tf_op_name", "type": "string"},
            {"id": "occurrences", "type": "number"},
            {"id": "total_self_time", "type": "number"},
            {"id": "avg_self_time", "type": "number"},
            {"id": "total_self_time_percent", "type": "number"},
            {"id": "dma_stall_percent", "type": "number"},
            {"id": "model_flop_rate", "type": "number"},
            {"id": "hbm_bw", "type": "number"},
            {"id": "operational_intensity", "type": "number"},
            {"id": "bound_by", "type": "string"},
        ],
        "rows": [
            {
                "c": [
                    {"v": 1}, {"v": "data formatting"}, {"v": "copy.10"}, {"v": "to_copy:"},
                    {"v": 10}, {"v": 86.75}, {"v": 8.675}, {"v": 0.1816}, {"v": 0.0},
                    {"v": 0.0}, {"v": 26.6}, {"v": 0.0}, {"v": "HBM"},
                ]
            },
            {
                "c": [
                    {"v": 2}, {"v": "loop fusion"}, {"v": "fusion.4"}, {"v": "softplus/softplus:"},
                    {"v": 10}, {"v": 85.29}, {"v": 8.529}, {"v": 0.1786}, {"v": 12.0},
                    {"v": 43.58}, {"v": 27.06}, {"v": 1.5}, {"v": "HBM"},
                ]
            },
            {
                "c": [
                    {"v": 3}, {"v": "convolution"}, {"v": "convolution.4"}, {"v": "conv2d:"},
                    {"v": 30}, {"v": 240.0}, {"v": 8.0}, {"v": 0.5026}, {"v": 4.0},
                    {"v": 858.3}, {"v": 37.6}, {"v": 21.3}, {"v": "HBM"},
                ]
            },
        ],
    }

    framework_ops = [
        {"cols": [], "rows": []},
        {
            "cols": [
                {"id": "rank", "type": "number"},
                {"id": "host_or_device", "type": "string"},
                {"id": "type", "type": "string"},
                {"id": "operation", "type": "string"},
                {"id": "occurrences", "type": "number"},
                {"id": "total_self_time", "type": "number"},
                {"id": "device_total_self_time_percent", "type": "number"},
                {"id": "measured_flop_rate", "type": "number"},
                {"id": "measured_memory_bw", "type": "number"},
                {"id": "bound_by", "type": "string"},
            ],
            "rows": [
                {
                    "c": [
                        {"v": 1}, {"v": "Device"}, {"v": "IDLE"}, {"v": "IDLE"},
                        {"v": 0}, {"v": 44608.0}, {"v": 0.934}, {"v": 0.0}, {"v": 0.0}, {"v": "Unknown"},
                    ]
                },
                {
                    "c": [
                        {"v": 2}, {"v": "Device"}, {"v": "to_copy"}, {"v": "to_copy/to_copy"},
                        {"v": 50}, {"v": 218.8}, {"v": 0.0046}, {"v": 9.48}, {"v": 63.85}, {"v": "HBM"},
                    ]
                },
            ],
        },
    ]

    memory_profile = {
        "memoryIds": ["0"],
        "memoryProfilePerAllocator": {
            "0": {
                "profileSummary": {
                    "peakBytesUsageLifetime": "16833024",
                    "peakStats": {
                        "stackReservedBytes": "6455296",
                        "heapAllocatedBytes": "15441408",
                        "freeMemoryBytes": "33524146176",
                        "fragmentation": 1.68304e-05,
                        "peakBytesInUse": "21896704",
                    },
                    "memoryCapacity": "33546042880",
                    "numAllocations": "1050",
                },
                "memoryProfileSnapshots": [
                    {
                        "timeOffsetPs": "1000000000",
                        "aggregationStats": {
                            "heapAllocatedBytes": "10485760",
                            "stackReservedBytes": "6455296",
                            "peakBytesInUse": "16941056",
                        },
                    },
                    {
                        "timeOffsetPs": "25000000000",
                        "aggregationStats": {
                            "heapAllocatedBytes": "15441408",
                            "stackReservedBytes": "6455296",
                            "peakBytesInUse": "21896704",
                        },
                    },
                ],
            }
        },
    }
    return overview, roofline, hlo_stats, framework_ops, memory_profile


def test_resolve_wandb_mode_env_and_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(wandb_xprof, "has_wandb_credentials", lambda: False)
    assert wandb_xprof.resolve_wandb_mode() == "offline"
    assert wandb_xprof.resolve_wandb_mode("disabled") == "disabled"

    monkeypatch.setattr(wandb_xprof, "has_wandb_credentials", lambda: True)
    assert wandb_xprof.resolve_wandb_mode() == "online"

    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert wandb_xprof.resolve_wandb_mode() == "disabled"


def test_study_make_target_reaches_worker(monkeypatch):
    # A study can add targets in a second makefile. Stub out the actual TPU job.
    recipe = 'imagenet-h5-train:\n\t@printf "%s" "$$SOFTWHERE_MAKE_TARGET"\n'
    target = subprocess.run(
        ["make", "--no-print-directory", "-f", "Makefile", "-f", "-", "imagenet-h5-train"],
        cwd=Path(__file__).resolve().parents[1], input=recipe, text=True, capture_output=True, check=True,
    ).stdout
    monkeypatch.setenv("SOFTWHERE_MAKE_TARGET", target)
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_imagenet_study.sh")
    monkeypatch.setattr(sys, "argv", ["lookwhere/imagenet_train.py"])
    assert wandb_xprof._launch_metadata()["launch_command"] == "make imagenet-h5-train"


def test_launch_metadata(monkeypatch):
    for var in ("SOFTWHERE_LAUNCHER", "SOFTWHERE_MAKE_TARGET", "SOFTWHERE_DISTRIBUTED_LAUNCH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sys, "argv", [
        "/private/checkout/lookwhere/mini_end_to_end.py", "--seed=43", "--batch-size", "8",
        "--output", "/private/results", "--api-key=secret", "--token", "12345",
        "--steps=private", "--", "--seed", "99",
    ])
    worker = "lookwhere/mini_end_to_end.py --seed 43 --batch-size 8"
    assert wandb_xprof._launch_metadata() == {
        "launch_command": "python " + worker, "script_command": "python " + worker,
    }
    monkeypatch.setenv("SOFTWHERE_DISTRIBUTED_LAUNCH", "1")
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_grpo_study.sh --token=secret")
    assert wandb_xprof._launch_metadata()["launch_command"] == "./tpu/run_tpu_dist.sh " + worker
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "run_exp6_mini_e2e_cls.sh")
    assert wandb_xprof._launch_metadata()["launch_command"] == "./run_exp6_mini_e2e_cls.sh"
    monkeypatch.setenv("SOFTWHERE_MAKE_TARGET", "exp6")
    assert wandb_xprof._launch_metadata()["launch_command"] == "make exp6"


def test_init_wandb_run_disabled_and_non_main():
    with wandb_xprof.init_wandb_run(
        name="noop", job_type="test", device="cpu", enabled=False
    ) as run:
        assert run is None
        assert not wandb_xprof.is_wandb_active(run)

    with wandb_xprof.init_wandb_run(
        name="disabled-run", job_type="test", device="cpu", mode="disabled"
    ) as run:
        assert not wandb_xprof.is_wandb_active(run)


def test_step_perf_tracker_summary_and_chart(tmp_path):
    tracker = wandb_xprof.StepPerfTracker(device="cpu", warmup_steps=2, sync_every=5)
    for step in range(8):
        tracker.start_step()
        _ = torch.randn(16, 16) @ torch.randn(16, 16)
        rec = tracker.end_step(step, batch_size=4)
        assert rec["perf/step_ms"] > 0
        assert rec["perf/imgs_per_sec"] > 0

    summ = tracker.summary()
    assert summ["perf/total_steps"] == 8.0
    assert summ["perf/compile_warmup_ms"] > 0
    assert summ["perf/p95_step_ms"] >= summ["perf/p50_step_ms"]
    assert summ["perf/steady_imgs_per_sec"] > 0

    png = tracker.render_chart(tmp_path / "latency.png", title="Unit Test Latency")
    assert png is not None and png.is_file() and png.stat().st_size > 1000


def test_parse_xprof_payloads_and_render_charts(tmp_path):
    overview, roofline, hlo_stats, framework_ops, memory_profile = _sample_tpu_v6e_payloads()
    parsed = wandb_xprof.parse_xprof_payloads(
        overview=overview,
        roofline=roofline,
        hlo_stats=hlo_stats,
        framework_ops=framework_ops,
        memory_profile=memory_profile,
    )
    summ = parsed["summary"]
    assert summ["xprof/device_type"] == "TPU v6 Lite"
    assert summ["xprof/device_core_count"] == 1
    assert summ["xprof/duty_cycle_pct"] == pytest.approx(6.6)
    assert summ["xprof/idle_time_pct"] == pytest.approx(93.4)
    assert summ["xprof/peak_gflops"] == pytest.approx(946700.0)
    assert summ["xprof/peak_hbm_bw_gibs"] == pytest.approx(1525.5)
    assert summ["xprof/hbm_ridge_point"] == pytest.approx(577.963)
    assert summ["xprof/measured_gflops"] == pytest.approx(8.69)
    assert summ["xprof/roofline_efficiency_pct"] == pytest.approx(0.18)
    assert summ["xprof/bound_by"] == "HBM"
    assert summ["xprof/peak_hbm_gib"] == pytest.approx(21896704 / (1024.0**3))
    assert summ["xprof/hbm_capacity_gib"] == pytest.approx(33546042880 / (1024.0**3))
    assert summ["xprof/steptime_ms_avg"] == pytest.approx(12.5)
    assert len(parsed["hlo_ops"]) == 3
    assert len(parsed["roofline_ops"]) == 2
    assert len(parsed["framework_ops"]) == 1  # IDLE filtered out
    assert len(parsed["memory_timeline"]) == 2
    assert parsed["memory_timeline"][0]["time_ms"] == pytest.approx(0.0)
    assert parsed["memory_timeline"][1]["time_ms"] == pytest.approx(24.0)

    recs = wandb_xprof.generate_optimization_recommendations(parsed)
    assert any(r["priority"] == "P0" and "idle" in r["bottleneck"].lower() for r in recs)
    assert any("hbm" in r["bottleneck"].lower() for r in recs)
    assert any("layout" in r["bottleneck"].lower() for r in recs)
    assert any("sync" in r["bottleneck"].lower() for r in recs)

    dash = wandb_xprof.render_xprof_dashboard(parsed, tmp_path / "dash.png", run_title="Unit TPU v6e")
    roof = wandb_xprof.render_xprof_roofline_chart(parsed, tmp_path / "roof.png", run_title="Unit TPU v6e")
    assert dash is not None and dash.is_file() and dash.stat().st_size > 5000
    assert roof is not None and roof.is_file() and roof.stat().st_size > 5000


def test_xprof_capture_and_experiment_charts_offline_wandb(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))
    monkeypatch.setenv("WANDB_LOG_ARTIFACT", "0")

    # ImageNet masks sys.argv before calling W&B, even on a distributed worker.
    monkeypatch.setattr(sys, "argv", ["lookwhere/imagenet_train.py"])
    monkeypatch.delenv("SOFTWHERE_MAKE_TARGET", raising=False)
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_imagenet_study.sh")
    monkeypatch.setenv("SOFTWHERE_LAUNCH_MODE", "train")
    monkeypatch.setenv("SOFTWHERE_DISTRIBUTED_LAUNCH", "1")
    profile_dir = tmp_path / "xprof_run"
    tracker = wandb_xprof.StepPerfTracker(device="cpu", warmup_steps=1, sync_every=2)
    linear = torch.nn.Linear(32, 32)
    x = torch.randn(4, 32)

    with wandb_xprof.init_wandb_run(
        name="unit-offline-test",
        job_type="unit-test",
        device="cpu",
        config={"steps": 6},
        mode="offline",
    ) as run:
        assert wandb_xprof.is_wandb_active(run)
        for fields in (run.config, run.summary):
            assert fields["launch_command"] == "./tpu/run_imagenet_study.sh train"
            assert fields["script_command"] == "python lookwhere/imagenet_train.py"
        with wandb_xprof.XProfCapture(
            device="cpu",
            run_name="unit-offline",
            total_steps=6,
            enabled=True,
            start_step=1,
            active_steps=3,
            profile_dir=profile_dir,
        ) as xprof:
            for step in range(6):
                tracker.start_step()
                with xprof.step_context(step, label="unit_step"):
                    y = linear(x).sum()
                    y.backward()
                    linear.zero_grad()
                tracker.end_step(step, batch_size=4)
            metrics = xprof.log_to_wandb(run, perf_tracker=tracker, title="Unit CPU Run")

        assert metrics["perf/total_steps"] == 6.0
        assert (profile_dir / "perf_step_latency.png").is_file()
        assert (profile_dir / "torch_profiler_ops.png").is_file()

        # Test bar comparison helper
        wandb_xprof.log_bar_comparison(
            run,
            chart_key="eval/test_bars",
            table_key="eval/test_table",
            title="Test Policy Comparison",
            ylabel="Recall",
            labels=["lookwhere_single", "per_map_nms", "random"],
            values=[0.70, 0.78, 0.10],
            baseline_value=0.70,
            out_path=tmp_path / "bars.png",
        )
        assert (tmp_path / "bars.png").is_file()

        # Test NMS sweep logging helper
        out_csv = tmp_path / "sweep.csv"
        rows = [
            {
                "head": "div0", "path": "head.pt", "variant": "v10", "num_tokens": 4,
                "tl_sr_mode": "conv", "k": 16, "k_ratio": 0.01, "nms_dist": 2,
                "n_multi": 10, "lookwhere_single": 0.26, "softwhere_agg": 0.25,
                "per_map_topk": 0.27, "per_map_nms": 0.29, "random": 0.05,
            },
            {
                "head": "div0", "path": "head.pt", "variant": "v10", "num_tokens": 4,
                "tl_sr_mode": "conv", "k": 136, "k_ratio": 0.10, "nms_dist": 2,
                "n_multi": 10, "lookwhere_single": 0.70, "softwhere_agg": 0.71,
                "per_map_topk": 0.72, "per_map_nms": 0.78, "random": 0.10,
            },
        ]
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        wandb_xprof.log_nms_sweep_results(run, rows, out_csv)
        assert run.summary["eval/best_margin_vs_lookwhere"] == pytest.approx(0.08)

    # Ensure offline wandb run directory was created inside tmp_path/wandb
    offline_runs = list((tmp_path / "wandb").rglob("offline-run-*"))
    assert len(offline_runs) >= 1


def test_parse_xprof_memory_timeline_sorted_by_timestamp(tmp_path):
    _, _, _, _, memory_profile = _sample_tpu_v6e_payloads()
    # Real XProf TPU v6e memory_profile snapshots arrive out of chronological order
    # (often ordered by allocation size); ensure timeline is sorted and anchored at 0 ms.
    memory_profile["memoryProfilePerAllocator"]["0"]["memoryProfileSnapshots"] = [
        {
            "timeOffsetPs": "31500000000",
            "aggregationStats": {
                "heapAllocatedBytes": "20971520",
                "stackReservedBytes": "6455296",
                "peakBytesInUse": "27426816",
            },
        },
        {
            "timeOffsetPs": "34500000000",
            "aggregationStats": {
                "heapAllocatedBytes": "31457280",
                "stackReservedBytes": "6455296",
                "peakBytesInUse": "37912576",
            },
        },
        {
            "timeOffsetPs": "24500000000",
            "aggregationStats": {
                "heapAllocatedBytes": "10485760",
                "stackReservedBytes": "6455296",
                "peakBytesInUse": "16941056",
            },
        },
    ]
    parsed = wandb_xprof.parse_xprof_payloads(memory_profile=memory_profile)
    tl = parsed["memory_timeline"]
    assert [p["time_ms"] for p in tl] == pytest.approx([0.0, 7.0, 10.0])
    assert [p["heap_gib"] for p in tl] == pytest.approx(
        [10485760 / (1024.0**3), 20971520 / (1024.0**3), 31457280 / (1024.0**3)]
    )
    # Also confirm render_xprof_dashboard handles unsorted memory_timeline defensively
    parsed_unsorted = dict(parsed)
    parsed_unsorted["memory_timeline"] = list(reversed(tl))
    dash = wandb_xprof.render_xprof_dashboard(parsed_unsorted, tmp_path / "dash_sorted.png", run_title="Sorted HBM")
    assert dash is not None and dash.is_file() and dash.stat().st_size > 5000


def test_load_dotenv_normalizes_lowercase_wandb_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("wandb_api_key", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('wandb_api_key="dummy-test-token-123"\nwandb_entity=my-team\n', encoding="utf-8")

    loaded = wandb_xprof.load_dotenv_files([env_file])
    assert env_file in loaded
    assert os.environ.get("WANDB_API_KEY") == "dummy-test-token-123"
    assert os.environ.get("WANDB_ENTITY") == "my-team"
    assert wandb_xprof.resolve_wandb_mode() == "online"


def test_open_tokenlearner_xprof_bridge(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert otl_xprof_wandb.resolve_wandb_mode() == "disabled"
    tracker = otl_xprof_wandb.make_step_tracker("cpu")
    tracker.start_step()
    rec = tracker.end_step(0, 4)
    assert rec["perf/step_ms"] > 0


def test_explicit_online_mode_loads_dotenv(monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(wandb_xprof, "load_dotenv_files",
                        lambda: monkeypatch.setenv("WANDB_API_KEY", "test-only"))
    assert wandb_xprof.resolve_wandb_mode("online") == "online"
    assert os.environ["WANDB_API_KEY"] == "test-only"


def test_finish_distributed_run_waits_for_logging_before_exit(monkeypatch):
    from types import SimpleNamespace

    events = []
    monkeypatch.setattr(wandb_xprof.wandb, "teardown", lambda: events.append("teardown"))
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(wandb_xprof, "synchronize", lambda device: events.append("sync"))
    ctx = SimpleNamespace(enabled=True, is_main=True, device="cpu")
    wandb_xprof.finish_distributed_run(ctx)
    assert events == ["teardown", "barrier", "sync"]
    events.clear()
    ctx.is_main = False
    otl_xprof_wandb.finish_distributed_run(ctx)
    assert events == ["barrier", "sync"]
    events.clear()
    ctx.enabled = False
    wandb_xprof.finish_distributed_run(ctx)
    assert events == []


@pytest.mark.parametrize("ridge", [0.0, 577.963])
def test_roofline_bandwidth_units(ridge):
    """The memory slope, compute plateau and ridge agree in physical units."""
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    meta = {"peak_flop_rate": 946700.0, "peak_hbm_bw": 1525.5, "hbm_ridge_point": ridge}
    wandb_xprof._draw_roofline_axes(ax, {"roofline_meta": meta})
    line, marker = ax.lines[:2]
    x, y = line.get_data()
    assert y[0] / x[0] == pytest.approx(1525.5 * (2**30 / 1e9))
    assert y[-1] == pytest.approx(946700.0)
    knee = marker.get_xdata()[0]
    assert knee == pytest.approx(577.963, abs=0.001)
    assert y[list(x).index(knee)] == pytest.approx(y[-1], rel=1e-6)
    assert any("1525.5 GiB/s" in t.get_text() for t in ax.texts)
