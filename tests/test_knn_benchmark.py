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
@pytest.mark.parametrize("deterministic", [False, True])
def test_paired_full_pass(tmp_path, monkeypatch, task, weights, deterministic):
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
    if deterministic:
        common.extend(["--deterministic-knn", "--query-chunk-size", "3", "--bank-chunk-size", "7"])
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
        if deterministic:
            assert results["config"]["bootstrap_draws"] == 20_000
            assert results["config"]["query_chunk_size"] == 3
            assert results["config"]["bank_chunk_size"] == 7
            assert evidence[key]["cpu_labels"] == evidence[key]["native_labels"]
            if task == "ade":
                assert evidence[key]["targets"] == labels[3:].tolist()
                assert set(record["miou"].values()) == {0.}
                assert results["summary"][f"knn/{key}/miou_ci_low_pp"] == 0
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
    ["--deterministic-knn"], ["--native-knn", "--query-chunk-size", "64"],
    ["--native-knn", "--deterministic-knn", "--bank-chunk-size", "0"],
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


def test_diagnostic_identity_and_void_masks():
    # Identical features force the FP64 control to use the first eligible IDs.
    y = torch.zeros(5, 1000, dtype=torch.bool)
    y[0:2, 9], y[2:, 7] = True, True
    assert knn_benchmark._oracle(torch.ones(5, 3), y, 0, torch.tensor([0, 4])) == [7, 9]
    mask = torch.full((4, 10), 12)
    mask[0] = -1
    mask[1] = 9
    mask[-1, 0] = -1
    assert knn_benchmark._oracle(torch.ones(4, 10, 3), mask, 3, torch.tensor([0, 8])) == [9, 9]
