"""Check the joint study with tiny banks, deliberate padding and mocked rank boundaries."""

from types import SimpleNamespace

import pytest
import torch

import sparsity_scores as scoring
import transfer_eval
from transfer_eval import _study_replay, parse_args


HEADS = ("f42", "b42", "b43", "f43")
METHODS = ["lookwhere", "lookwhere_nms", "grid", *(f"{name}_d2" for name in HEADS)]
CPU = torch.device("cpu")


@pytest.mark.parametrize("study", ["sparsity_study", "coverage_study", "quota_study"])
def test_study_releases_graphs_before_tpu_runtime_exit(monkeypatch, study):
    events = []
    ctx = SimpleNamespace(backend="tpu_dist", rank=0, device=CPU)
    monkeypatch.setattr(transfer_eval, "init_distributed", lambda: ctx)
    monkeypatch.setattr(transfer_eval, "parse_args", lambda: SimpleNamespace(**{study: True}))
    monkeypatch.setattr(transfer_eval, "run_eval", lambda *args: events.append("evaluation"))
    monkeypatch.setattr(transfer_eval, "cleanup_distributed", lambda: events.append("destroy"))
    monkeypatch.setattr(torch.compiler, "reset", lambda: events.append("reset"))
    monkeypatch.setattr(transfer_eval.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(transfer_eval, "synchronize", lambda device: events.append("sync"))
    monkeypatch.setattr(transfer_eval.dist, "barrier", lambda: events.append("barrier"))
    transfer_eval._run_cli()
    assert events == ["evaluation", "reset", "gc", "sync", "barrier", "sync"]


def context(rank=0, size=1):
    return SimpleNamespace(rank=rank, is_main=rank == 0, enabled=size > 1, world_size=size, device=CPU)


@pytest.mark.parametrize("task,n,train", [("hr", 5000, 0), ("ade", 22210, 20210)])
def test_require_full_sparsity_splits(task, n, train):
    scoring.validate_split(task, n, train)
    for size, boundary in [(n-1, train), (n+1, train), (n, train+1)]:
        with pytest.raises(ValueError, match="Incomplete"):
            scoring.validate_split(task, size, boundary)


def test_study_arguments_and_provenance():
    args = ["--sparsity-study", "--task", "hr", "--output", "out", "--native-nms", "--compile",
            "--native-knn", "--deterministic-knn", "--budgets", "16"]
    for key in HEADS:
        args.extend(["--stage2-source", f"{key}=input"])
    assert parse_args(args).distances == [2]
    for invalid in (args[:-2], args + ["--limit", "100"], args + ["--distances", "1"],
                    args + ["--budgets", "16", "72"], [a for a in args if a != "--compile"]):
        with pytest.raises(SystemExit):
            parse_args(invalid)
    info = {k: dict(arm="fixed", seed=int(k[1:]), map_weight=1, nms_distance=2, foveas=4,
                    transport="bf16" if k.startswith("b") else "fp32") for k in HEADS}
    scoring.validate_sources(info)
    info["b43"]["transport"] = "fp32"
    with pytest.raises(ValueError):
        scoring.validate_sources(info)


@pytest.mark.parametrize("task", ["hr", "ade"])
def test_whole_banks_drop_padding_and_match_single_rank(tmp_path, monkeypatch, task):
    config = dict(budgets=[72], images=7, train_count=4 if task == "ade" else 0,
                  task=task, methods=METHODS, query_chunk_size=4, bank_chunk_size=24)
    if task == "ade":
        labels = torch.arange(80).reshape(8, 10) % 4
        x = torch.eye(4)[labels]
        labels[::2, 0] = -1
    else:
        labels = torch.zeros(8, 1000, dtype=torch.bool)
        labels[:, 0] = True
        x = torch.ones(8, 4)
    x[-1] = float("nan")
    fields = {f"{m}_k72": x for m in METHODS}
    features = dict(fields, labels=labels)
    full, rows, timing = scoring.score_policies([], features, config, context())
    assert timing["scoring_seconds"] > 0
    assert full.keys() == rows.keys() == fields.keys()
    assert all(r["cpu_changed"] == 0 for r in full.values())
    assert all(len(r["labels"]) == sum(r["queries"]) == (28 if task == "ade" else 7)
               for r in rows.values())
    if task == "ade":
        assert all(r["targets"] == labels[4:7].tolist() for r in rows.values())
    paths = [tmp_path / f"rank-{i}.pt" for i in range(4)]
    for rank, path in enumerate(paths):
        torch.save({k: v[2*rank:2*rank+2] for k, v in features.items()}, path)
    monkeypatch.setattr(scoring.dist, "barrier", lambda: None)
    monkeypatch.setattr(scoring, "slowest", lambda ctx, **kw: kw)
    for rank in (3, 2, 1, 0):
        scores, multi, _ = scoring.score_policies(paths, None, config, context(rank, 4))
        if rank:
            assert scores is multi is None
    assert list(scores) == list(full)
    assert multi == rows
    for key in full:
        assert scores[key].pop("knn_seconds") > 0 and full[key].pop("knn_seconds") > 0
        assert scores[key] == full[key]
    assert not list(tmp_path.glob("*.json"))


def test_missing_rank_and_inconsistent_spatial_rows_fail():
    with pytest.raises(ValueError):
        scoring.slowest(context(0, 4), extraction_seconds=1.)
    data = {"grid": {"queries": [1, 1]}}
    spatial = ({"grid": {"spatial_images": 2}}, {"grid": {"spatial_hits": [1]}})
    with pytest.raises(ValueError):
        scoring.merge_spatial({"grid": {}}, data, spatial)
    spatial[1]["grid"]["spatial_hits"].append(0)
    scoring.merge_spatial({"grid": {}}, data, spatial)
    assert data["grid"]["spatial_hits"] == [1, 0]


@pytest.mark.parametrize("profile,expected", [(False, 3), (True, 8)])
def test_separate_warmup_and_capture(profile, expected, monkeypatch):
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    called = []

    def model(x, positions, budgets):
        called.append(len(x))
        return {"grid_k16": x}

    batch = torch.ones(2, 4), torch.zeros(2), torch.zeros(2, 0, dtype=torch.long)
    _, elapsed, first = _study_replay(model, [batch] * 10, (16,), context(), "test", profile=profile)
    assert called == [2] * expected and elapsed >= first > 0
