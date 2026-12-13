"""Offline checks for paired transition rows, including padding and changed coverage."""

import json

import pytest
import torch

from lookwhere.stage2_transition_data import classification_rows, component_rows


@pytest.fixture
def batch():
    return {
        "ids18": torch.tensor([[1368, 100, 2, 0], [0, 4, 8, 12], [0, 4, 8, 12]]),
        "ids37": torch.tensor([[1366, 300, 30, 32], [12, 8, 4, 0], [12, 18, 20, 0]]),
        "nms": torch.tensor([[0, 30, 400, 1368], [0, 4, 8, 12], [0, 4, 8, 12]]),
        "kl18": torch.tensor([0., .25, .5]), "kl37": torch.tensor([.5, .25, .125]),
        "pred18": torch.tensor([9, 3, 0]), "pred37": torch.tensor([0, 3, 9]),
    }


def test_classification_exact_ties_order_and_repeated_padding(batch):
    # Duplicate the last row as in a padded final batch. Only the driver drops it.
    padded = {name: value[[0, 1, 2, 2]] for name, value in batch.items()}
    result = classification_rows(padded, torch.tensor([9, 3, 9, 9]))
    assert result == {
        "right18": [1, 1, 0, 0], "right37": [0, 1, 1, 1],
        "kl18": [0., .25, .5, .5], "kl37": [.5, .25, .125, .125],
        "overlap": [0, 4, 2, 2],
    }
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for name, values in result.items():
        assert all(type(x) is (float if name.startswith("kl") else int) for x in values)


def test_component_identity_multiple_hits_ineligible_and_padding(batch):
    # 18 hits the first region twice, 37 the second twice. Both hit the third
    # at different locations. Equal totals must retain both a gain and a loss.
    regions = [{0, 1, 2}, {30, 31, 32}, {1366, 1367, 1368}, {400, 401, 402}]
    batch.pop("pred18")
    batch.pop("pred37")
    result = component_rows(batch, (regions, [], []))
    assert result == {
        "totals": [4, 0, 0], "hits18": [2, 0, 0], "hits37": [2, 0, 0],
        "nms_hits": [4, 0, 0], "gained": [1, 0, 0], "lost": [1, 0, 0],
        "overlap": [0, 4, 2],
    }
    assert all(type(x) is int for values in result.values() for x in values)


def test_full_budget_against_per_region_reference():
    rng = torch.Generator(device="cpu").manual_seed(42)
    batch = {name: torch.stack([torch.randperm(1369, generator=rng)[:72] for _ in range(16)])
             for name in ("ids18", "ids37", "nms")}
    batch.update(kl18=torch.zeros(16), kl37=torch.ones(16))
    regions = [set(range(i, i + 7)) for i in range(0, 700, 7)]
    result = component_rows(batch, [regions] * 16)
    for i in range(16):
        a, b, nms = (batch[name][i].tolist() for name in ("ids18", "ids37", "nms"))
        flags = [(any(x in r for x in a), any(x in r for x in b)) for r in regions]
        assert result["hits18"][i] == sum(u for u, _ in flags)
        assert result["hits37"][i] == sum(v for _, v in flags)
        assert result["nms_hits"][i] == sum(any(x in r for x in nms) for r in regions)
        assert result["gained"][i] == flags.count((False, True))
        assert result["lost"][i] == flags.count((True, False))
        assert result["overlap"][i] == sum(x in b for x in a)
    assert sum(result["gained"]) != sum(result["lost"])


@pytest.mark.parametrize("key", ["ids18", "ids37", "nms"])
@pytest.mark.parametrize("bad_id", [-1, 1369, 0])
def test_reject_out_of_range_or_repeated_ids(batch, key, bad_id):
    batch[key][1, 1] = bad_id
    with pytest.raises(ValueError, match=key):
        component_rows(batch, [[], [], []])


@pytest.mark.parametrize("key", ["kl18", "kl37"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_reject_nonfinite_even_on_empty_components(batch, key, bad):
    batch[key][-1] = bad
    with pytest.raises(ValueError, match=key):
        component_rows(batch, [[], [], []])
    with pytest.raises(ValueError, match=key):
        classification_rows(batch, torch.zeros(3, dtype=torch.long))


@pytest.mark.parametrize("key,value", [
    ("ids18", torch.empty(3, 0, dtype=torch.long)),
    ("ids18", torch.arange(4)), ("ids37", torch.arange(9).view(3, 3)),
    ("nms", torch.arange(12).view(3, 4).float()), ("kl18", torch.zeros(3, 1)),
    ("kl37", torch.ones(3, dtype=torch.float64)), ("pred18", torch.tensor([0, 1, 10])),
    ("pred37", torch.tensor([-1, 0, 1])), ("pred37", torch.ones(3, device="meta")),
    ("labels", torch.tensor([0, 1])), ("labels", torch.ones(3)),
    ("labels", torch.tensor([-1, 0, 1])),
])
def test_reject_malformed_classification(batch, key, value):
    labels = torch.arange(3)
    if key == "labels":
        labels = value
    else:
        batch[key] = value
    with pytest.raises(ValueError):
        classification_rows(batch, labels)


@pytest.mark.parametrize("components", [
    [[], []], [[set()], [], []], [[{-1}], [], []], [[{1369}], [], []],
    [[{True}], [], []], [[{0, 1}, {1, 2}], [], []],
])
def test_reject_invalid_components(batch, components):
    with pytest.raises(ValueError, match="component"):
        component_rows(batch, components)
