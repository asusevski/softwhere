"""Transfer protocol checks on synthetic CPU features."""

import pytest
import torch
import torch.nn.functional as F

from lookwhere import transfer_scores as scoring


def _check_vectors(per_image, scores, correct, queries):
    for key, values in (("correct", correct), ("queries", queries)):
        torch.testing.assert_close(per_image[key], torch.tensor(values, dtype=torch.long))
        assert per_image[key].sum().item() == scores[key]


def test_hr_multihot_and_any_true_class():
    features = torch.ones(4, 2)
    labels = F.one_hot(torch.tensor([4, 6, 5, 8]), num_classes=1000).bool()
    labels[:3, 999] = True
    per_image = {}
    scores = scoring.score_transfer("hr", features, labels, 0, per_image=per_image)
    assert scores == {"correct": 3, "queries": 4, "top1_pct": 75.0}
    _check_vectors(per_image, scores, [1, 1, 1, 0], [1] * 4)


def test_hr_identical_features_cannot_vote_for_self():
    labels = F.one_hot(torch.tensor([0, 0, 1, 1]), num_classes=1000).bool()
    scores = scoring.score_transfer("hr", torch.ones(4, 3), labels, 0)
    assert scores == {"correct": 0, "queries": 4, "top1_pct": 0.0}


def test_hr_preserves_order_when_self_is_absent_or_tied(monkeypatch):
    # All rows see the same four candidates. The last row must use 0,1,2,
    # not 1,2,3. A three-way vote tie is won by class 2.
    ids = torch.tensor([2, 4, 3, 4, 2])
    labels = F.one_hot(ids, num_classes=1000).bool()
    candidates = torch.arange(4).expand(5, 4)

    def tied(queries, bank, *, k):
        assert k == 4 and queries is bank
        return torch.ones(5, 4), candidates

    monkeypatch.setattr(scoring, "cosine_knn", tied)
    per_image = {}
    scores = scoring.score_transfer("hr", torch.zeros(5, 3), labels, 0, per_image=per_image)
    _check_vectors(per_image, scores, [0, 0, 0, 0, 1], [1] * 5)


def test_ade_equal_votes_ignore_padding_and_keep_empty_images(monkeypatch):
    # Ten close class-149 keys and ten distant class-0 keys tie. All queries
    # predict 0, including those from the last image. Void keys cannot vote.
    features = torch.ones(6, 10, 2)
    features[1].neg_()
    labels = torch.full((6, 10), -1, dtype=torch.long)
    labels[0], labels[1] = 149, 0
    labels[3, :2] = 0
    labels[5, 0] = 149
    features[labels == -1] = torch.nan
    original = scoring.weighted_knn
    calls = []

    def count_calls(*args, **kwargs):
        calls.append(len(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(scoring, "weighted_knn", count_calls)
    per_image = {}
    scores = scoring.score_transfer("ade", features, labels, 3, per_image=per_image)
    assert calls == [3]
    assert scores == {"keys": 20, "correct": 2, "queries": 3, "top1_pct": 200 / 3,
                      "sample_miou_pct": pytest.approx(100 / 3)}
    _check_vectors(per_image, scores, [2, 0, 0], [2, 0, 1])


def test_ade_matches_filtered_dense_reference_across_bank_boundary():
    rng = torch.Generator().manual_seed(121)
    x = torch.randn(843, 10, 12, generator=rng, dtype=torch.float64)
    y = torch.randint(0, 5, (843, 10), generator=rng)
    y.view(-1)[::49] = -1
    train = 840
    keys = y[:train] >= 0
    valid = y[train:] >= 0
    dense = F.normalize(x[train:][valid]) @ F.normalize(x[:train][keys]).T
    chosen = y[:train][keys][dense.argsort(descending=True)[:, :20]]
    predicted = F.one_hot(chosen, num_classes=5).sum(1).argmax(1)
    targets = y[train:][valid]
    overlaps = []
    for cls in range(5):
        hit, truth = predicted == cls, targets == cls
        if (hit | truth).any():
            overlaps.append((hit & truth).sum().item() / (hit | truth).sum().item())
    scores = scoring.score_transfer("ade", x, y, train)
    assert scores["keys"] == keys.sum().item() > 8192
    assert scores["queries"] == len(targets)
    assert scores["correct"] == (predicted == targets).sum().item()
    assert scores["sample_miou_pct"] == pytest.approx(100 * sum(overlaps) / len(overlaps))


@pytest.mark.parametrize("task,train,message", [
    ("other", 0, "task"), ("hr", 1, "train_count"), ("ade", 0, "train_count"),
    ("ade", 4, "train_count"), ("ade", 2.5, "integer"),
])
def test_invalid_split(task, train, message):
    with pytest.raises(ValueError, match=message):
        scoring.score_transfer(task, torch.ones(4, 10, 2), torch.zeros(4, 10, dtype=torch.long), train)


def test_ade_insufficient_eligible_keys_and_no_queries():
    x = torch.ones(3, 10, 2)
    y = torch.zeros(3, 10, dtype=torch.long)
    y[0, 1] = -1
    with pytest.raises(ValueError, match="20.*19"):
        scoring.score_transfer("ade", x, y, 2)
    y[0, 1] = 0
    y[2] = -1
    with pytest.raises(ValueError, match="validation query"):
        scoring.score_transfer("ade", x, y, 2)


def test_bad_shapes_values_and_dtypes():
    with pytest.raises(ValueError, match="at least 4"):
        scoring.score_transfer("hr", torch.ones(3, 2), torch.ones(3, 1000, dtype=torch.bool), 0)
    with pytest.raises(ValueError, match="boolean"):
        scoring.score_transfer("hr", torch.ones(4, 2), torch.ones(4, 1000), 0)
    x = torch.ones(3, 10, 2)
    y = torch.zeros(3, 10, dtype=torch.long)
    with pytest.raises(ValueError, match="features"):
        scoring.score_transfer("ade", x[:, :9], y[:, :9], 2)
    with pytest.raises(ValueError, match="long"):
        scoring.score_transfer("ade", x, y.float(), 2)
    for invalid in (-2, 150):
        with pytest.raises(ValueError, match="149"):
            scoring.score_transfer("ade", x, y + invalid, 2)
    x[0, 2, 1] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        scoring.score_transfer("ade", x, y, 2)
