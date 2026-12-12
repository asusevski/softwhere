"""CPU references and edge cases for transfer evaluation."""

import pytest
import torch
import torch.nn.functional as F

from lookwhere.knn import confusion_matrix, cosine_knn, mean_iou, weighted_knn


def features():
    rng = torch.Generator().manual_seed(19)
    queries = torch.randn(11, 7, generator=rng)
    bank = torch.randn(17, 7, generator=rng)
    return queries, bank


@pytest.mark.parametrize("q_chunk,b_chunk,k", [(1, 1, 1), (4, 3, 7), (5, 8, 4), (11, 17, 17), (30, 30, 6)])
def test_neighbors_match_dense(q_chunk, b_chunk, k):
    queries, bank = features()
    dense = F.cosine_similarity(queries[:, None], bank[None], dim=-1)
    expected, expected_indices = dense.topk(k)
    scores, indices = cosine_knn(queries.requires_grad_(), bank, k=k,
                                 query_chunk_size=q_chunk, bank_chunk_size=b_chunk)
    assert not scores.requires_grad
    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(indices, expected_indices)


@pytest.mark.parametrize("temperature", [0.00001, 0.3, 5.0])
@pytest.mark.parametrize("ignore_index", [None, 255, -1, 0])
def test_votes_match_dense(temperature, ignore_index):
    queries, bank = features()
    labels = torch.arange(len(bank)) % 4
    if ignore_index is not None:
        labels[::3] = ignore_index
    eligible = labels != ignore_index if ignore_index is not None else torch.ones_like(labels, dtype=torch.bool)
    dense = F.normalize(queries) @ F.normalize(bank[eligible]).T
    values, indices = dense.topk(7)
    classes = F.one_hot(labels[eligible][indices], num_classes=5)
    expected = (classes * (values / temperature).softmax(dim=1).unsqueeze(-1)).sum(dim=1)
    options = dict(k=7, num_classes=5, temperature=temperature, ignore_index=ignore_index,
                   query_chunk_size=4, bank_chunk_size=3)
    scores = weighted_knn(queries, bank, labels.int(), return_scores=True, **options)
    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(weighted_knn(queries, bank, labels, **options), expected.argmax(1))


def test_ignored_neighbors_are_replaced_and_missing_slots_have_zero_weight():
    queries = torch.tensor([[1., 0.]])
    bank = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])
    labels = torch.tensor([255, 0, 1], dtype=torch.uint8)
    options = dict(num_classes=2, temperature=1., ignore_index=255, bank_chunk_size=1)
    assert weighted_knn(queries, bank, labels, k=1, **options).item() == 0
    expected = torch.tensor([[0., -1.]]).softmax(1)
    for k in (2, 3):
        scores = weighted_knn(queries, bank, labels, k=k, return_scores=True, **options)
        torch.testing.assert_close(scores, expected)
    labels.fill_(255)
    assert weighted_knn(queries, bank, labels, k=2, **options).item() == 255
    scores = weighted_knn(queries, bank, labels, k=2, return_scores=True, **options)
    torch.testing.assert_close(scores, torch.zeros_like(expected))


def test_zero_vectors_ties_and_reduced_precision():
    queries = torch.zeros(2, 3, dtype=torch.bfloat16)
    bank = torch.eye(3, dtype=torch.bfloat16)
    scores, indices = cosine_knn(queries, bank, k=3, bank_chunk_size=2)
    torch.testing.assert_close(scores, torch.zeros(2, 3))
    torch.testing.assert_close(indices.sort(1).values, torch.arange(3).expand(2, 3))
    votes = weighted_knn(queries, bank, torch.tensor([0, 1, 1]), k=3,
                         num_classes=2, temperature=0.01, return_scores=True)
    torch.testing.assert_close(votes, torch.tensor([[1 / 3, 2 / 3]]).expand(2, 2))


def test_empty_queries():
    queries, bank = features()
    scores, indices = cosine_knn(queries[:0], bank, k=3)
    assert scores.shape == indices.shape == (0, 3)
    predictions = weighted_knn(queries[:0], bank, torch.arange(17), k=3, temperature=1., num_classes=17)
    assert predictions.shape == (0,)


@pytest.mark.parametrize("options", [dict(k=0), dict(k=18), dict(k=1, query_chunk_size=0),
                                     dict(k=1, bank_chunk_size=-1)])
def test_invalid_search(options):
    with pytest.raises(ValueError):
        cosine_knn(*features(), **options)


@pytest.mark.parametrize("temperature", [0., -1., float("inf"), float("nan")])
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        weighted_knn(*features(), torch.arange(17), k=2, temperature=temperature, num_classes=17)


def test_invalid_shapes_and_types():
    queries, bank = features()
    with pytest.raises(ValueError, match="dimension"):
        cosine_knn(queries, bank[:, :-1], k=1)
    with pytest.raises(ValueError, match="bank_labels"):
        weighted_knn(queries, bank, torch.arange(12), k=1, temperature=1., num_classes=17)
    with pytest.raises(TypeError, match="integers"):
        confusion_matrix(torch.zeros(2), torch.arange(2), num_classes=2)
    with pytest.raises(ValueError, match="shape"):
        confusion_matrix(torch.arange(2), torch.arange(2)[None], num_classes=2)
    with pytest.raises(ValueError, match="square"):
        mean_iou(torch.ones(2, 3, dtype=torch.long))
    with pytest.raises(TypeError, match="integers"):
        mean_iou(torch.eye(2))


def test_segmentation_counts_and_global_iou():
    targets = torch.tensor([[[0, 1], [1, 255]], [[0, 0], [1, 1]]], dtype=torch.uint8)
    predictions = torch.tensor([[[0, 2], [1, -1]], [[0, 1], [1, 2]]])
    options = dict(num_classes=4, ignore_index=255)
    total = confusion_matrix(predictions, targets, **options)
    expected = torch.tensor([[2, 1, 0, 0], [0, 2, 2, 0], [0] * 4, [0] * 4])
    torch.testing.assert_close(total, expected)
    parts = [confusion_matrix(p, t, **options) for p, t in zip(predictions, targets)]
    torch.testing.assert_close(sum(parts), total)
    # Class 2 is only predicted, class 3 is absent from both.
    torch.testing.assert_close(mean_iou(total), torch.tensor((2 / 3 + 2 / 5 + 0) / 3))
    torch.testing.assert_close(mean_iou(total * 2**32), mean_iou(total))


def test_no_evaluated_positions():
    ids = torch.zeros(2, 3, dtype=torch.long)
    counts = confusion_matrix(ids, ids, num_classes=3, ignore_index=0)
    assert counts.sum() == 0
    assert mean_iou(counts).isnan()


def test_search_respects_both_chunk_limits(monkeypatch):
    queries, bank = features()
    sizes = []
    matmul = torch.Tensor.__matmul__

    def record(left, right):
        sizes.append((left.size(0), right.size(1)))
        return matmul(left, right)

    monkeypatch.setattr(torch.Tensor, "__matmul__", record)
    weighted_knn(queries, bank, torch.arange(17), k=6, temperature=1., num_classes=17,
                 query_chunk_size=4, bank_chunk_size=5)
    assert sizes == [(q, b) for q in (4, 4, 3) for b in (5, 5, 5, 2)]


def test_invalid_prediction_cannot_alias_next_row():
    with pytest.raises(RuntimeError, match="out of bounds"):
        confusion_matrix(torch.tensor([2]), torch.tensor([0]), num_classes=2)


def test_empty_bank_is_invalid():
    queries, bank = features()
    with pytest.raises(ValueError, match="bank rows"):
        cosine_knn(queries, bank[:0], k=1)


def test_negative_ignore_id_does_not_wrap_to_unsigned_class():
    queries = torch.eye(2)
    labels = torch.tensor([255, 0], dtype=torch.uint8)
    predictions = weighted_knn(queries, queries, labels, k=1, temperature=1.,
                               num_classes=256, ignore_index=-1, bank_chunk_size=1)
    torch.testing.assert_close(predictions, labels.long())
