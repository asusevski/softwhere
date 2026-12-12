"""Compare swapped feature shards with direct scoring in original image order."""

import pytest
import torch

from lookwhere import ablation_scoring as scoring
from lookwhere.transfer_scores import score_transfer


# Six bank images, then eight queries. Neither interleave is its own inverse.
ORDER = [0, 3, 1, 4, 2, 5, 6, 10, 7, 11, 8, 12, 9, 13]
ARMS = ["GG", "OO", "OS", "SO", "SS"]


def _data():
    rng = torch.Generator().manual_seed(42)
    labels = torch.randint(0, 5, (14, 10), generator=rng)
    labels[2, 4:] = -1
    for i in range(8):
        labels[6 + i, i:] = -1
    raw = {name: torch.randn(14, 10, 8, generator=rng) for name in "OSG"}
    for x in raw.values():
        x[labels == -1] = torch.nan
    return {"labels": labels, **raw}


@pytest.mark.parametrize("world,width", [(1, 16), (4, 4), (6, 4)])
def test_swap_matches_direct_manifest_scoring(tmp_path, monkeypatch, world, width):
    data = _data()
    paths = []
    # The second four-row shard straddles the split. Poison every padded
    # image, including entire shards, so no padded row can enter scoring.
    for rank in range(world):
        ids = ORDER[rank * width:(rank + 1) * width]
        shard = {}
        for name, tensor in data.items():
            fill = 999 if name == "labels" else torch.nan
            shard[name] = tensor.new_full((width, *tensor.shape[1:]), fill)
            shard[name][:len(ids)] = tensor[ids]
        path = tmp_path / f"{rank}.pt"
        torch.save(shard, path)
        paths.append(path)

    # Check the actual bank order too. Reordering keys and labels together
    # can leave accuracy unchanged until there is a similarity tie.
    seen = []

    def record(task, features, labels, train_count, *, per_image):
        seen.append((features.clone(), features.data_ptr()))
        torch.testing.assert_close(labels, data["labels"])
        return score_transfer(task, features, labels, train_count, per_image=per_image)

    monkeypatch.setattr(scoring, "score_transfer", record)
    for rank in range(world):
        seen.clear()
        scores = scoring.score_shards(paths, rank=rank, world_size=world, images=14,
                                      train_count=6, swap_order=ORDER)
        assert list(scores) == ARMS[rank::world]
        assert len({ptr for _, ptr in seen}) <= 1
        for arm, (actual, _) in zip(scores, seen, strict=True):
            direct = torch.cat([data[arm[0]][:6], data[arm[1]][6:]])
            torch.testing.assert_close(actual, direct, equal_nan=True)
            counts = {}
            metrics = score_transfer("ade", direct, data["labels"], 6, per_image=counts)
            assert scores[arm] == {
                "metrics": metrics,
                "correct": counts["correct"].tolist(),
                "queries": counts["queries"].tolist(),
            }
            assert scores[arm]["queries"] == list(range(8))


@pytest.mark.parametrize("order", [
    ORDER[:-1], ORDER + [13], [-1, *ORDER[1:]], [14, *ORDER[1:]], [3, *ORDER[1:]],
    [False, *ORDER[1:]], [0.0, *ORDER[1:]], list(range(14)), ORDER[6:] + ORDER[:6],
])
def test_reject_invalid_swap_order(tmp_path, order):
    path = tmp_path / "one.pt"
    torch.save(_data(), path)
    with pytest.raises(ValueError, match="swap_order"):
        scoring.score_shards([path], rank=0, world_size=1, images=14, train_count=6, swap_order=order)


@pytest.mark.parametrize("fault", ["extra", "missing", "dimension", "dtype"])
def test_reject_bad_raw_features(tmp_path, fault):
    data = _data()
    if fault == "extra":
        data["OO"] = data["O"]
    elif fault == "missing":
        del data["G"]
    elif fault == "dimension":
        data["S"] = data["S"][:, :, :-1]
    else:
        data["S"] = data["S"].double()
    path = tmp_path / "one.pt"
    torch.save(data, path)
    with pytest.raises(ValueError, match="features|dtype"):
        scoring.score_shards([path], rank=0, world_size=1, images=14, train_count=6, swap_order=ORDER)
