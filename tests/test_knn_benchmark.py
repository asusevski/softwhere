"""Integration coverage for native transfer and paired timing reports."""

import json

import pytest
import torch
from torch.utils.data import TensorDataset

import knn_benchmark
import transfer_eval
from device_utils import init_distributed
from test_ablation_features import weights  # noqa: F401
from test_stage2_transfer import source


@pytest.mark.parametrize("task", ["hr", "ade"])
def test_paired_full_pass(tmp_path, monkeypatch, task, weights):
    checkpoint, _, _ = weights
    head = tmp_path / "fixed"
    source(head, checkpoint)
    n = 7
    x = torch.randn(n, 3, 518, 518, generator=torch.Generator().manual_seed(3))
    if task == "hr":
        labels = torch.zeros(n, 1000, dtype=torch.bool)
        labels[:, 10] = True
        positions = torch.empty(n, 0, dtype=torch.long)
    else:
        labels = torch.zeros(n, 10, dtype=torch.long)
        labels[-1] = -1
        positions = torch.arange(10).expand_as(labels)
    data = TensorDataset(x, labels, positions)
    data.train_count = 3 if task == "ade" else 0
    monkeypatch.setattr(transfer_eval, "TransferDataset", lambda *a, **kw: data)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF_DIR", str(tmp_path / "trace"))
    common = ["--checkpoint", str(checkpoint), "--stage2-source", f"f42={head}",
              "--task", task, "--budgets", "72", "--workers", "0", "--batch-size", "4"]
    ctx = init_distributed("cpu")
    out = tmp_path / "compare"
    args = transfer_eval.parse_args(common + ["--output", str(out), "--native-nms", "--compare-knn"])
    transfer_eval.run_eval(args, ctx)
    results = json.loads((out / "metrics.json").read_text())
    evidence = json.loads((out / "per_image.json").read_text())
    assert results["config"]["native_nms"] and results["config"]["compare_knn"]
    assert results["config"]["order"] == ["cpu", "native", "native", "cpu"]
    assert len(evidence) == 4
    for key, record in results["results"].items():
        assert len(record["cpu_seconds"]) == len(record["native_seconds"]) == 2
        assert record["speedup"] > 0
        assert record["changed"] == record["gain_pp"] == 0
        assert record["cpu_sha256"] == record["native_sha256"]
        assert evidence[key]["queries"] == ([1] * 7 if task == "hr" else [10, 10, 10, 0])
        assert results["summary"][f"knn/{key}/changed"] == 0
    out = tmp_path / "native"
    args = transfer_eval.parse_args(common + ["--output", str(out), "--native-knn"])
    transfer_eval.run_eval(args, ctx)
    single = json.loads((out / "metrics.json").read_text())
    for key, record in results["results"].items():
        assert single["results"][key]["correct"] == record["native"]["correct"]


@pytest.mark.parametrize("flags", [
    ["--native-nms"], ["--compare-knn"], ["--compare-knn", "--stage2-source", "f=data"],
    ["--compare-knn", "--native-knn", "--stage2-source", "f=data", "--budgets", "72"],
])
def test_invalid_combinations(flags):
    with pytest.raises(SystemExit):
        transfer_eval.parse_args(["--task", "hr", "--output", "out"] + flags)


def test_reject_unstable_labels(monkeypatch):
    labels = torch.ones(5, 1000, dtype=torch.bool)
    original = knn_benchmark.score_transfer
    steps = iter([0, 0, 1])

    def unstable(*args, **kwargs):
        result = original(*args, **kwargs)
        kwargs["predictions"]["labels"][0] = next(steps)
        return result

    monkeypatch.setattr(knn_benchmark, "score_transfer", unstable)
    with pytest.raises(RuntimeError, match="Repeated cpu predictions"):
        knn_benchmark._compare("test", torch.eye(5), labels, dict(task="hr", train_count=0),
                               init_distributed("cpu"))
