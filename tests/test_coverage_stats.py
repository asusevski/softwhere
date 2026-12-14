"""Independent whole-image bootstrap and Euclidean distance checks."""

import json

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt
import torch

from coverage_stats import analyze, geometry


CONTROLS = ("O", "G", "J11", "J23", "J47", "R11", "R23", "R47")
HEADS = ("O", "G", "B", "C")


def _scores(arms, queries):
    rng = np.random.default_rng(15)
    return {a: {"queries": queries.copy(), "metrics": {"ignored": True},
                "correct": rng.integers(0, np.array(queries) + 1).tolist()} for a in arms}


@pytest.mark.parametrize("arms,keys", [(CONTROLS, ("J-G", "R-G")), (HEADS, ("C-B", "C-G"))])
def test_paired_image_bootstrap(arms, keys):
    # Odd image count rules out reciprocal-pair sampling. Valid counts differ
    # across images, so averaging per-image accuracies gives the wrong gains.
    q = [10, 9, 1, 0, 2, 9, 1, 4, 3, 7, 10, 1, 5, 6, 9, 2, 8]
    scores = _scores(arms, q)
    before = torch.random.get_rng_state()
    result = analyze(scores, seed=17)
    assert torch.equal(before, torch.random.get_rng_state())
    assert analyze(dict(reversed(scores.items())), seed=17) == result
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert set(result) == {"accuracy_pct", "contrasts"}

    rng = torch.Generator(device="cpu").manual_seed(17)
    ids = torch.randint(len(q), (20_000, len(q)), generator=rng, device="cpu").numpy()
    ids = np.vstack((np.arange(len(q)), ids))
    n = np.array(q)[ids].sum(1)
    acc = {a: 100 * np.array(row["correct"])[ids].sum(1) / n for a, row in scores.items()}
    if arms == CONTROLS:
        for a in ("J", "R"):
            acc[a] = np.mean([acc[f"{a}{s}"] for s in (11, 23, 47)], axis=0)
    assert result["accuracy_pct"] == pytest.approx({a: x[0] for a, x in acc.items()})
    assert all(type(x) is float for x in result["accuracy_pct"].values())
    assert set(result["contrasts"]) == set(keys)
    for key in keys:
        left, right = key.split("-")
        gains = acc[left] - acc[right]
        low, high = np.percentile(gains[1:], [0.625, 99.375])
        row = result["contrasts"][key]
        assert set(row) == {"gain_pp", "low_pp", "high_pp", "decision"}
        actual = tuple(row[name] for name in ("gain_pp", "low_pp", "high_pp"))
        assert all(type(v) is float for v in actual)
        assert actual == pytest.approx((gains[0], low, high), abs=1e-10)


def test_void_redraws_and_strict_margin():
    # Only one image has valid queries. Every retained draw has the same ratios.
    hits = {"G": 100, "J11": 98, "J23": 102, "J47": 103, "R11": 105, "R23": 105,
            "R47": 108, "C": 99, "B": 110}
    for arms in (CONTROLS, HEADS):
        scores = _scores(arms, [0, 200, 0])
        for name in arms:
            scores[name]["correct"] = [0, hits.get(name, 0), 0]
        result = analyze(scores)["contrasts"]
        expected = {"J-G": (0.5, "inconclusive"), "R-G": (3.0, "gain"),
                    "C-G": (-0.5, "inconclusive"), "C-B": (-5.5, "loss")}
        for key, row in result.items():
            gain, decision = expected[key]
            assert row == dict(gain_pp=gain, low_pp=gain, high_pp=gain, decision=decision)


def test_identical_draws_for_control_seeds():
    scores = _scores(CONTROLS, [10] * 13)
    scores["G"]["correct"] = scores["J47"]["correct"] = [5] * 13
    scores["J23"]["correct"] = [10 - x for x in scores["J11"]["correct"]]
    assert analyze(scores)["contrasts"]["J-G"] == dict(
        gain_pp=0.0, low_pp=0.0, high_pp=0.0, decision="equivalent"
    )


def test_invalid_counts_and_arm_sets():
    scores = _scores(HEADS, [1, 2])
    with pytest.raises(ValueError, match="seed"):
        analyze(scores, seed=True)
    for arms in (CONTROLS[:-1], HEADS + ("J11",), ("O", "G", "J", "R")):
        with pytest.raises(ValueError, match="arms"):
            analyze(_scores(arms, [1, 2]))
    with pytest.raises(ValueError, match="valid query"):
        analyze(_scores(CONTROLS, [0, 0]))
    scores["C"] = {"queries": [2, 1], "correct": [0, 0]}
    with pytest.raises(ValueError, match="same order"):
        analyze(scores)


def _grid():
    r, c = [(2 * torch.arange(n) + 1) * 37 // (2 * n) for n in (8, 9)]
    return (r[:, None] * 37 + c).reshape(1, 72)


def test_geometry_against_distance_transform():
    rng = torch.Generator(device="cpu").manual_seed(42)
    offsets = torch.randint(-1, 2, (2, 39, 72), generator=rng)
    ids = (_grid() + 37 * offsets[0] + offsets[1]).sort(1).values
    positions = torch.randint(1369, (10, len(ids)), generator=rng).T
    positions[:, ::3] = -1
    positions[0] = -1
    result = geometry(ids, positions)
    assert result.device.type == "cpu" and result.dtype == torch.float64
    expected = []
    for selected, q in zip(ids.numpy(), positions.numpy()):
        mask = np.ones(37**2, dtype=bool)
        mask[selected] = False
        distance = distance_transform_edt(mask.reshape(37, 37)).ravel()
        sampled = distance[q[q >= 0]]
        expected.append([distance.mean(), (distance <= 2).mean(),
                         sampled.sum(), (sampled <= 2).sum()])
    np.testing.assert_allclose(result.numpy(), expected, rtol=0, atol=1e-12)


def test_geometry_inclusive_radius_and_padding():
    ids = _grid()
    # Top-left grid patch is at (2, 2). Distances here are 0, 2 and sqrt(5).
    q = torch.tensor([[76, 2, 1] + [-1] * 7])
    assert geometry(ids, q)[0, 2:].tolist() == pytest.approx([2 + np.sqrt(5), 2])
    assert geometry(ids[:0], q[:0]).shape == (0, 4)


@pytest.mark.parametrize("bad", [-1, 1369, 76, 77, 114])
def test_geometry_rejects_invalid_or_neighbor_ids(bad):
    ids = _grid()
    ids[0, 1] = bad
    with pytest.raises(ValueError):
        geometry(ids.sort(1).values, torch.zeros(1, 10, dtype=torch.long))


def test_geometry_rejects_bad_shapes_types_order_and_positions():
    ids = _grid()
    q = torch.zeros(1, 10, dtype=torch.long)
    for picks, positions in ((ids.flip(1), q), (ids.int(), q), (ids[:, :-1], q),
                             (ids, q.float()), (ids, q[:, :9]), (ids, q.repeat(2, 1)),
                             (ids, q - 2), (ids, q + 1369)):
        with pytest.raises(ValueError):
            geometry(picks, positions)
