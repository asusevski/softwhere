"""Five-way transfer scoring against unpadded CPU references at all three budgets."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import transfer_eval as te
from transfer_stats import paired_gain


_METHODS = ("lookwhere", "lookwhere_nms", "softwhere", "baseline", "regularized")
_BUDGETS = [16, 72, 128]
_CLI = ["--task", "ade", "--output", "eval"]
_BOTH = ["--baseline", "b.pt", "--regularized", "c.pt"]


@pytest.mark.parametrize("flags", [
    ["--spacing-control", "--baseline", "b.pt"],
    ["--spacing-control", "--regularized", "c.pt"],
    _BOTH,
])
def test_extra_heads_require_each_other_and_spacing_control(flags):
    with pytest.raises(SystemExit) as exc:
        te.parse_args([*_CLI, *flags])
    assert exc.value.code == 2


def test_transfer_cli_keeps_original_defaults_and_accepts_both_heads():
    default = te.parse_args(_CLI)
    assert not default.spacing_control
    assert default.baseline is default.regularized is None
    original = te.parse_args([*_CLI, "--spacing-control"])
    assert original.spacing_control and original.baseline is original.regularized is None
    both = te.parse_args([*_CLI, *_BOTH, "--spacing-control"])
    assert both.spacing_control and (both.baseline, both.regularized) == (Path("b.pt"), Path("c.pt"))
    for args in (default, original, both):
        assert args.budgets == _BUDGETS and args.seed == 42 and args.limit is None


def _hr(rng):
    labels = F.one_hot(torch.arange(17) % 4, num_classes=1000).bool()
    labels[::3, 999] = True
    features = torch.randn(17, 12, generator=rng)
    # Explicitly mask self before taking three neighbors from the entire dataset.
    unit = F.normalize(features)
    neighbors = (unit @ unit.T).fill_diagonal_(-torch.inf).topk(3).indices
    predicted = labels[neighbors].sum(1).argmax(1)
    hits = labels[torch.arange(17), predicted].long()
    return features, labels, dict(correct=hits, queries=torch.ones_like(hits)), {}


def _ade(rng):
    # Twenty exact cosine matches per class, one void bank image, and a
    # variable number of valid queries including one entirely void image.
    labels = torch.full((17, 10), -1, dtype=torch.long)
    labels[:8] = torch.arange(4).repeat_interleave(2)[:, None]
    queries = torch.tensor([1, 0, 2, 7, 10, 4, 8, 9])
    valid = torch.arange(10) < queries[:, None]
    targets = labels[9:]
    targets[valid] = torch.arange(int(queries.sum())) % 4
    predicted = torch.randint(4, targets.shape, generator=rng)
    features = F.one_hot(torch.cat((labels[:9].clamp_min(0), predicted)), num_classes=4).float()
    features[labels < 0] = torch.nan
    hits = (predicted == targets).sum(1)
    ious = []
    for cls in range(4):
        truth, vote = targets == cls, (predicted == cls) & valid
        ious.append(int((truth & vote).sum()) / int((truth | vote).sum()))
    return features, labels, dict(correct=hits, queries=queries), dict(keys=80, sample_miou_pct=25 * sum(ious))


def _joint_case(task):
    config = dict(task=task, images=17, train_count=9 if task == "ade" else 0,
                  budgets=_BUDGETS, seed=17, spacing_control=True)
    rng = torch.Generator().manual_seed(131)
    source, counts, expected = {}, {}, {}
    for k in _BUDGETS:
        for method in _METHODS:
            key = f"{method}_k{k}"
            features, labels, row, metrics = (_hr if task == "hr" else _ade)(rng)
            source[key] = features
            source["labels"] = labels
            counts[key] = row
            hits, total = int(row["correct"].sum()), int(row["queries"].sum())
            metrics.update(correct=hits, queries=total, top1_pct=100 * hits / total)
            if method != "lookwhere":
                metrics.update(paired_gain(counts[f"lookwhere_k{k}"], row, seed=17))
            if method in ("softwhere", "baseline", "regularized"):
                nms = paired_gain(counts[f"lookwhere_nms_k{k}"], row, seed=17)
                metrics.update({f"vs_nms_{field}": value for field, value in nms.items()})
            expected[key] = metrics

    return config, source, counts, expected


def _padded_shards(source, batch):
    n = len(source["labels"])
    shards = []
    for rank in range(4):
        ids = te.shard_indices(n, batch, rank, 4)
        part = {key: tensor[ids] for key, tensor in source.items()}
        # Poison every padded feature so using it as a real observation fails.
        take = max(0, n - rank * len(ids))
        for key, value in part.items():
            if key != "labels":
                value[take:] = torch.nan
        shards.append(part)
    return shards


@pytest.mark.parametrize("task", ["hr", "ade"])
def test_joint_scores_counts_and_both_references_with_padding(task):
    config, source, counts, expected = _joint_case(task)
    # Eight rows per shard. The last two contain one and zero real images.
    shards = _padded_shards(source, batch=4)
    saved = {}
    results = te.evaluate(shards, dict(config, baseline="b.pt", regularized="c.pt"), per_image=saved)
    assert set(results) == set(saved) == set(expected)
    assert all(type(n) is int for row in saved.values() for vector in row.values() for n in vector)
    assert json.loads(json.dumps(saved, allow_nan=False)) == {
        key: {field: tensor.tolist() for field, tensor in row.items()} for key, row in counts.items()
    }
    for key, metrics in expected.items():
        assert set(results[key]) == set(metrics)
        assert results[key] == pytest.approx(metrics)

    # Prior three-arm callers omit the new config keys and per-image output.
    legacy = {f"{method}_k{k}" for k in _BUDGETS for method in _METHODS[:3]}
    original = [{key: part[key] for key in legacy | {"labels"}} for part in shards]
    assert te.evaluate(original, config) == {key: results[key] for key in legacy}


@pytest.mark.parametrize("task", ["hr", "ade"])
def test_distributed_budgets_merge_like_single_process(task, tmp_path, monkeypatch):
    config, source, _, _ = _joint_case(task)
    config.update(baseline="b.pt", regularized="c.pt")
    reference = te.score_budgets([], source, config, SimpleNamespace(enabled=False))
    # Rank 3 has no scoring budget but contributes the last two real images.
    shards = _padded_shards(source, batch=5)
    paths = [tmp_path / f"rank-{rank}.pt" for rank in range(4)]
    for path, shard in zip(paths, shards, strict=True):
        torch.save(shard, path)

    # Inspect each rank's contribution at the barrier before rank zero merges it.
    contributions = {}

    def barrier():
        scores, counts = json.loads(paths[rank].with_suffix(".json").read_text())
        assert scores.keys() == counts.keys()
        contributions[rank] = set(scores)

    monkeypatch.setattr(te.dist, "barrier", barrier)
    for rank in (1, 2, 3, 0):
        ctx = SimpleNamespace(enabled=True, rank=rank, world_size=4, is_main=rank == 0)
        result = te.score_budgets(paths, None, config, ctx)
        if rank:
            assert result == (None, None)
        else:
            assert result == reference

    for rank, budget in enumerate(_BUDGETS):
        assert contributions[rank] == {f"{method}_k{budget}" for method in _METHODS}
    assert contributions[3] == set()
    assert not list(tmp_path.glob("*.json"))
