"""Check that distributing policies preserves one global ADE bank and holdout."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F

from lookwhere import ablation_scoring as scoring
from lookwhere.transfer_scores import score_transfer


ARMS = ("L1", "L2", "A1", "A2", "F1", "F2", "U1_11", "U2_11",
        "U1_23", "U2_23", "U1_47", "U2_47")


def _write(tmp_path, data, world_size):
    paths = []
    for rank in range(world_size):
        # Vary insertion order and reverse filename order. The path list
        # determines the split and lexical feature names determine ownership.
        path = tmp_path / f"part-{world_size - rank}.pt"
        names = list(data) if rank % 2 else list(reversed(data))
        torch.save({key: data[key].chunk(world_size)[rank].clone() for key in names}, path)
        paths.append(path)
    return paths


def _dense(x, y, train):
    # Independent dense reference: remove void slots, sort all neighbors and
    # tally integer class votes. Use random doubles to avoid similarity ties.
    keys, valid = y[:train] >= 0, y[train:] >= 0
    bank, queries = x[:train][keys], x[train:][valid]
    similarities = F.normalize(queries) @ F.normalize(bank).T
    nearest = similarities.argsort(dim=1, descending=True)[:, :20]
    pred = F.one_hot(y[:train][keys][nearest], num_classes=150).sum(1).argmax(1)
    targets = y[train:][valid]
    correct = torch.zeros_like(valid)
    correct[valid] = pred == targets
    ious = []
    for cls in torch.cat((pred, targets)).unique():
        p, t = pred == cls, targets == cls
        ious.append((p & t).sum().item() / (p | t).sum().item())
    metrics = {"correct": correct.sum().item(), "queries": len(targets), "keys": len(bank),
               "sample_miou_pct": 100 * sum(ious) / len(ious),
               "top1_pct": 100 * correct.sum().item() / len(targets)}
    return metrics, correct.sum(1).tolist(), valid.sum(1).tolist()


def test_four_ranks_match_dense_for_all_policies(tmp_path):
    rng = torch.Generator().manual_seed(42)
    names = [f"{mode}/{arm}" for mode in ("fp32", "bf16") for arm in ARMS]
    # Four shards of four. The split is inside shard 2 and the last shard is
    # all padding. Corrupt padded rows would invalidate an untrimmed run.
    images, train = 11, 5
    labels = torch.randint(0, 6, (16, 10), generator=rng)
    labels[0, 4:] = -1
    labels[4, 3:] = -1
    labels[6] = -1
    labels[9, 1:] = -1
    labels[images:] = 999
    data = {"labels": labels}
    for name in names:
        features = torch.randn(16, 10, 8, generator=rng, dtype=torch.float64)
        features[labels == -1] = torch.nan
        features[images:] = torch.nan
        data[name] = features
    paths = _write(tmp_path, data, 4)

    def score_rank(rank):
        return scoring.score_shards(paths, rank=rank, world_size=4, images=images, train_count=train)

    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(score_rank, range(4)))
    merged = {}
    for rank, scores in enumerate(parts):
        assert list(scores) == sorted(names)[rank::4]
        assert not merged.keys() & scores.keys()
        merged.update(scores)
    assert set(merged) == set(names)
    json.dumps(merged, allow_nan=False)
    for name, row in merged.items():
        metrics, correct, queries = _dense(data[name][:images], labels[:images], train)
        assert row["metrics"] == pytest.approx(metrics)
        assert row["correct"] == correct
        assert row["queries"] == queries == [10, 0, 10, 10, 1, 10]


def test_mmaps_once_per_file_and_only_scores_assigned_features(tmp_path, monkeypatch):
    labels = torch.zeros(6, 10, dtype=torch.long)
    data = {"labels": labels}
    for i, name in enumerate(("fp32/A1", "fp32/A2", "fp32/F1", "fp32/F2", "fp32/L1")):
        data[name] = torch.full((6, 10, 3), float(i) if i % 2 else torch.nan)
    paths = _write(tmp_path, data, 2)
    load = torch.load
    loaded, scored = [], []

    def check_load(path, **kwargs):
        assert kwargs["mmap"] and kwargs["weights_only"] and kwargs["map_location"] == "cpu"
        loaded.append(path)
        return load(path, **kwargs)

    def check_score(task, features, target, count, *, per_image):
        assert task == "ade" and count == 4 and features.shape == (5, 10, 3)
        scored.append((features[0, 0, 0].item(), features.data_ptr(), target.data_ptr()))
        return score_transfer(task, features, target, count, per_image=per_image)

    monkeypatch.setattr(scoring.torch, "load", check_load)
    monkeypatch.setattr(scoring, "score_transfer", check_score)
    rows = scoring.score_shards(paths, rank=1, world_size=2, images=5, train_count=4)
    assert loaded == paths
    assert list(rows) == ["fp32/A2", "fp32/F2"]
    assert [item[0] for item in scored] == [1, 3]
    assert scored[0][1:] == scored[1][1:]  # one feature buffer and one label tensor


def test_single_shard_and_idle_ranks(tmp_path):
    labels = torch.arange(8).view(8, 1).expand(-1, 10)
    x = torch.ones(8, 10, 2)
    # All real rows fit on the first shard. Two groups of ten tie on votes.
    labels = labels.clone()
    labels[2] = 0
    data = {"fp32/L1": x, "labels": labels}
    paths = _write(tmp_path, data, 2)
    row = scoring.score_shards(paths, rank=0, world_size=2, images=3, train_count=2)["fp32/L1"]
    assert row["metrics"] == score_transfer("ade", x[:3], labels[:3], 2)
    assert row["correct"] == row["queries"] == [10]
    assert scoring.score_shards(paths, rank=1, world_size=2, images=3, train_count=2) == {}


def test_bad_layout_and_upstream_bank_errors(tmp_path):
    labels = torch.zeros(6, 10, dtype=torch.long)
    labels[0, 0] = -1
    data = {"labels": labels, "fp32/L1": torch.ones(6, 10, 2)}
    paths = _write(tmp_path, data, 2)
    with pytest.raises(ValueError, match="rank"):
        scoring.score_shards(paths, rank=2, world_size=2, images=6, train_count=4)
    with pytest.raises(ValueError, match="one shard"):
        scoring.score_shards(paths[:1], rank=0, world_size=2, images=6, train_count=4)
    with pytest.raises(ValueError, match="images"):
        scoring.score_shards(paths, rank=0, world_size=2, images=7, train_count=4)
    with pytest.raises(ValueError, match="20.*19"):
        scoring.score_shards(paths, rank=0, world_size=2, images=6, train_count=2)
    torch.save({"labels": labels[3:]}, paths[1])
    with pytest.raises(ValueError, match="same nonempty set"):
        scoring.score_shards(paths, rank=0, world_size=2, images=6, train_count=4)


@pytest.mark.parametrize("bad_feature", [
    torch.ones(2, 10, 2),  # Missing image.
    torch.ones(3, 9, 2),   # Missing patch.
    torch.ones(3, 10, 3),  # Inconsistent channel count.
    torch.ones(3, 10, 2, dtype=torch.bfloat16),
])
def test_reject_inconsistent_feature_shards(tmp_path, bad_feature):
    labels = torch.zeros(6, 10, dtype=torch.long)
    paths = _write(tmp_path, {"labels": labels, "fp32/F2": torch.ones(6, 10, 2)}, 2)
    torch.save({"labels": labels[3:], "fp32/F2": bad_feature}, paths[1])
    with pytest.raises(ValueError, match="fp32/F2"):
        scoring.score_shards(paths, rank=0, world_size=2, images=5, train_count=3)


def test_policy_with_different_dtype_preserves_original_precision(tmp_path):
    rng = torch.Generator().manual_seed(11)
    labels = torch.randint(0, 4, (8, 10), generator=rng)
    data = {"labels": labels, "bf16/L1": torch.randn(8, 10, 6, generator=rng).bfloat16(),
            "bf16/L2": torch.zeros(8, 10, 6), "fp32/L1": torch.randn(8, 10, 6, generator=rng)}
    paths = _write(tmp_path, data, 2)
    rows = scoring.score_shards(paths, rank=0, world_size=2, images=8, train_count=4)
    for name in ("bf16/L1", "fp32/L1"):
        assert rows[name]["metrics"] == score_transfer("ade", data[name], labels, 4)
