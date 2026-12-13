import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import TensorDataset

from device_utils import init_distributed
import transfer_eval as te


def test_separate_transient_shards_never_reuse_a_directory(tmp_path):
    output = tmp_path / "persistent"
    scratch = tmp_path / "scratch"
    main = SimpleNamespace(enabled=True, is_main=True)
    assert te._shard_directory(output, None, main) == output
    with pytest.raises(ValueError, match="distributed"):
        te._shard_directory(output, scratch, SimpleNamespace(enabled=False))
    assert te._shard_directory(output, scratch, main) == scratch
    assert scratch.is_dir()
    assert te._shard_directory(output, scratch, SimpleNamespace(enabled=True, is_main=False)) == scratch
    with pytest.raises(FileExistsError):
        te._shard_directory(output, scratch, main)


def test_stage2_sources_and_distances():
    cli = ["--task", "hr", "--output", "out"]
    sources = ["--stage2-source", "f42=a", "--stage2-source", "f43=b"]
    opts = te.parse_args(cli + sources)
    assert opts.stage2_source == {"f42": Path("a"), "f43": Path("b")}
    assert opts.spacing_control and opts.distances == [2]
    for bad in (["--distances", "1"], sources + ["--distances", "1", "1"],
                sources + ["--budgets", "64"], sources + ["--baseline", "x"],
                sources + ["--stage2-source", "f42=c"], ["--stage2-source", "lookwhere=a"]):
        with pytest.raises(SystemExit):
            te.parse_args(cli + bad)


def test_stage2_compares_against_matching_distance_and_grid(monkeypatch):
    methods = ["lookwhere", "lookwhere_nms", "grid", "lookwhere_d3", "f42_d1", "f42_d2", "f42_d3"]

    def score(task, features, labels, train_count, *, per_image):
        per_image.update(correct=features[:, 0], queries=torch.full((3,), 10))
        return {}

    monkeypatch.setattr(te, "score_transfer", score)
    features = {f"{method}_k72": torch.full((4, 1), i) for i, method in enumerate(methods)}
    config = dict(images=3, task="ade", train_count=1, budgets=[72], seed=42, spacing_control=True,
                  stage2={"f42": {}}, methods=methods)
    report = te.evaluate([dict(features, labels=torch.zeros(4))], config)
    for i, ref in enumerate([0, 1, 3]):
        result = report[f"f42_d{i+1}_k72"]
        assert result["vs_nms_gain_pp"] == (i+4-ref)*10
        assert result["vs_grid_gain_pp"] == (i+2)*10


@pytest.mark.parametrize("n,batch,world", [(9, 4, 4), (3, 1, 4), (32, 4, 4), (5, 4, 1)])
def test_padding_only_at_end(n, batch, world):
    shards = [te.shard_indices(n, batch, rank, world) for rank in range(world)]
    assert len(set(map(len, shards))) == 1
    assert len(shards[0]) % batch == 0
    joined = sum(shards, [])
    assert joined[:n] == list(range(n))
    assert joined[n:] == [n - 1] * (len(joined) - n)


def test_evaluate_global_bank_excludes_padding():
    # Two shards split within the training bank. Padding deliberately has NaN values.
    features = torch.ones(6, 10, 2)
    features[-1] = float("nan")
    labels = torch.zeros(6, 10, dtype=torch.long)
    shards = [dict(labels=y, softwhere_k16=x, lookwhere_k16=x)
              for x, y in zip(features.chunk(2), labels.chunk(2))]
    config = dict(images=5, task="ade", train_count=4, budgets=[16], seed=42, spacing_control=False)
    rows = te.evaluate(shards, config)
    for row in rows.values():
        assert row["keys"] == 40 and row["queries"] == 10
        assert row["top1_pct"] == pytest.approx(100.)
    shards[0]["lookwhere_k16"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        te.evaluate(shards, config)


@pytest.mark.parametrize("control", [False, True])
def test_single_cpu_eval_writes_results_once(monkeypatch, tmp_path, control):
    labels = torch.zeros(7, 1000, dtype=torch.bool)
    labels[:, 1] = True
    dataset = TensorDataset(torch.eye(7), labels, torch.empty(7, 0, dtype=torch.long))
    dataset.train_count = 0

    class FakeModel(torch.nn.Module):
        def forward(self, images, positions, budgets):
            assert not torch.is_grad_enabled()
            assert positions.shape == (4, 0)
            methods = ["lookwhere", "softwhere"] + (["lookwhere_nms"] if control else [])
            return {f"{m}_k{k}": images for k in budgets for m in methods}

    monkeypatch.setattr(te, "TransferDataset", lambda *a, **kw: dataset)
    monkeypatch.setattr(te, "TransferFeatures", lambda *a, **kw: FakeModel())
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF_DIR", str(tmp_path / "trace"))
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"example")
    args = SimpleNamespace(output=tmp_path / "eval", task="hr", seed=1, batch_size=4, workers=0,
                           limit=7, budgets=[16, 72], head=checkpoint, checkpoint=checkpoint,
                           ade_root=None, spacing_control=control)
    ctx = init_distributed("cpu")
    te.run_eval(args, ctx)
    report = json.loads((args.output / "metrics.json").read_text())
    assert report["config"]["images"] == 7 and report["config"]["limit"] == 7
    assert report["wandb_url"] is None
    assert len(report["results"]) == (6 if control else 4)
    if control:
        assert report["results"]["softwhere_k16"]["vs_nms_gain_pp"] == 0.
    for row in report["results"].values():
        assert row["correct"] == row["queries"] == 7
    with pytest.raises(FileExistsError):
        te.run_eval(args, ctx)


@pytest.mark.parametrize("backend, fails, cleanup_calls", [
    ("tpu_dist", False, 0),
    ("tpu_dist", True, 1),
    ("gloo", False, 1),
    ("gloo", True, 1),
    (None, False, 1),
])
def test_cli_defers_cleanup_only_after_tpu_success(monkeypatch, backend, fails, cleanup_calls):
    ctx = SimpleNamespace(backend=backend)
    args = object()
    evaluate = Mock(side_effect=RuntimeError("evaluation failed") if fails else None)
    cleanup = Mock()
    monkeypatch.setattr(te, "init_distributed", lambda: ctx)
    monkeypatch.setattr(te, "parse_args", lambda: args)
    monkeypatch.setattr(te, "run_eval", evaluate)
    monkeypatch.setattr(te, "cleanup_distributed", cleanup)

    if fails:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            te._run_cli()
    else:
        te._run_cli()

    evaluate.assert_called_once_with(args, ctx)
    assert cleanup.call_count == cleanup_calls
