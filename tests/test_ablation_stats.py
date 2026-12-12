"""Independent pooled-ratio checks for the selector ablation bootstrap."""

import json

import numpy as np
import pytest
import torch

import ablation_stats as stats


ARMS = "L1 L2 A1 A2 F1 F2 U1_11 U2_11 U1_23 U2_23 U1_47 U2_47".split()


def _counts(q):
    rng = np.random.default_rng(19)
    return {arm: {"queries": q.copy(), "correct": rng.integers(0, np.array(q) + 1).tolist(),
                  "metrics": {"ignored": True}} for arm in ARMS}


def test_eight_contrasts_against_direct_resampling():
    # Pool each arm separately by gathering the images, then subtract accuracy
    # percentages. Compare all quantiles, including the difference of differences.
    q = [0, 1, 10, 4, 3, 9, 8, 7, 1, 1, 7, 5, 4, 10, 9, 4, 8]
    counts = _counts(q)
    before = torch.random.get_rng_state()
    result = stats.analyze(counts, seed=17)
    assert torch.equal(before, torch.random.get_rng_state())
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert set(result) == {"accuracy_pct", "contrasts"}
    rng = torch.Generator(device="cpu").manual_seed(17)
    ids = torch.randint(len(q), (20_000, len(q)), generator=rng).numpy()
    ids = np.vstack((np.arange(len(q)), ids))
    denominators = np.array(q)[ids].sum(axis=1)
    assert (denominators > 0).all()
    scores = {arm: 100.0 * np.array(row["correct"])[ids].sum(axis=1) / denominators
              for arm, row in counts.items()}
    for name in ("U1", "U2"):
        scores[name] = np.mean([scores[f"{name}_{s}"] for s in (11, 23, 47)], axis=0)
    assert result["accuracy_pct"] == pytest.approx({key: v[0] for key, v in scores.items()})
    assert all(type(v) is float for v in result["accuracy_pct"].values())

    expected = {}
    for name in ("F2-L1", "L2-L1", "F2-L2", "F2-U2", "A2-L2", "F2-A2", "F1-L1"):
        left, right = name.split("-")
        expected[name] = scores[left] - scores[right]
    expected["interaction"] = expected["F2-L2"] - expected["F1-L1"]
    assert result["contrasts"].keys() == expected.keys()
    for name, draws in expected.items():
        low, high = np.percentile(draws[1:], [0.3125, 99.6875])
        got = result["contrasts"][name]
        assert set(got) == {"gain_pp", "low_pp", "high_pp", "decision"}
        actual = tuple(got[key] for key in ("gain_pp", "low_pp", "high_pp"))
        assert all(type(x) is float for x in actual)
        assert actual == pytest.approx((draws[0], low, high), abs=1e-10)
    gains = {name: item["gain_pp"] for name, item in result["contrasts"].items()}
    assert gains["F2-L1"] == pytest.approx(gains["L2-L1"] + gains["A2-L2"] + gains["F2-A2"])


def test_shared_draws_across_seeds_and_chunk_sizes(monkeypatch):
    counts = _counts([10] * 31)
    counts["F2"]["correct"] = [5] * 31
    counts["U2_23"]["correct"] = [10 - c for c in counts["U2_11"]["correct"]]
    counts["U2_47"]["correct"] = [5] * 31
    result = stats.analyze(counts)
    # The seed average is exactly F2 on every image, even though individual
    # untrained heads have nonconstant accuracies.
    assert result["contrasts"]["F2-U2"] == {
        "gain_pp": 0.0, "low_pp": 0.0, "high_pp": 0.0, "decision": "equivalent"
    }
    monkeypatch.setattr(stats, "_MAX_INDICES", 31 * 123)
    assert stats.analyze(dict(reversed(counts.items())), seed=42) == result


def test_zero_query_images_and_strict_margin():
    counts = _counts([0, 0, 0, 200])
    for name, hits in {"F2": 100, "L1": 90, "L2": 110, "A2": 99, "F1": 89,
                       "U2_11": 85, "U2_23": 103, "U2_47": 109}.items():
        counts[name]["correct"] = [0, 0, 0, hits]
    result = stats.analyze(counts)["contrasts"]
    for key, (gain, decision) in {
        "F2-L1": (5, "gain"), "L2-L1": (10, "gain"), "F2-L2": (-5, "loss"),
        "F2-U2": (0.5, "inconclusive"), "A2-L2": (-5.5, "loss"),
        "F2-A2": (0.5, "inconclusive"), "F1-L1": (-0.5, "inconclusive"),
        "interaction": (-4.5, "loss"),
    }.items():
        assert result[key] == dict(gain_pp=gain, low_pp=gain, high_pp=gain, decision=decision)


@pytest.mark.parametrize("low,high,label", [
    (-0.49, 0.49, "equivalent"), (0.1, 0.4, "equivalent"), (-1, 1, "inconclusive"),
    (-0.5, 0.2, "inconclusive"), (-0.2, 0.5, "inconclusive"), (0.5, 1, "inconclusive"),
    (-2, -0.5, "inconclusive"), (0.51, 2, "gain"), (-2, -0.51, "loss"),
])
def test_decision(low, high, label):
    assert stats._decision(low, high) == label


@pytest.mark.parametrize("bad_row", [
    None, {}, {"correct": [1, 0]}, {"queries": [1, 2]},
    {"queries": [2, 1], "correct": [1, 1]},  # same total, wrong pairing
    {"queries": [1, 2], "correct": [1]}, {"queries": [1], "correct": [1]},
    {"queries": [1, 2], "correct": [-1, 0]}, {"queries": [1, 2], "correct": [1, 3]},
    {"queries": [-1, 2], "correct": [0, 1]}, {"queries": [1, 2], "correct": [1.0, 2]},
    {"queries": [True, 2], "correct": [1, 2]}, {"queries": [1, 2], "correct": [False, 2]},
    {"queries": [1, 2], "correct": [[0], [1]]},
])
def test_invalid_arm_counts(bad_row):
    counts = _counts([1, 2])
    counts["U1_47"] = bad_row
    with pytest.raises(ValueError):
        stats.analyze(counts)


def test_arm_set_seed_and_empty_data():
    counts = _counts([1, 2])
    with pytest.raises(ValueError, match="seed"):
        stats.analyze(counts, seed=True)
    with pytest.raises(ValueError, match="arms"):
        stats.analyze(dict(counts, unknown=counts["A1"]))
    del counts["A1"]
    with pytest.raises(ValueError, match="arms"):
        stats.analyze(counts)
    for q in ([], [0, 0]):
        with pytest.raises(ValueError, match="valid query"):
            stats.analyze({arm: {"correct": q, "queries": q} for arm in ARMS})


def test_full_holdout_uses_one_bounded_stream(monkeypatch):
    # One 2,000-image draw for all arms, including images with no valid query.
    q = [0, 1, 4, 7, 10] * 400
    counts = _counts(q)
    counts["F2"]["correct"] = q.copy()
    counts["L2"]["correct"] = [max(n - 1, 0) for n in q]
    randint = torch.randint
    samples = 0

    def bounded_randint(n, shape, **kwargs):
        nonlocal samples
        assert shape[1] == n == 2000
        assert shape[0] * n <= stats._MAX_INDICES
        samples += shape[0]
        return randint(n, shape, **kwargs)

    monkeypatch.setattr(torch, "randint", bounded_randint)
    result = stats.analyze(counts)
    assert samples == 20_000
    assert result["accuracy_pct"]["F2"] == 100.0
    contrast = result["contrasts"]["F2-L2"]
    assert contrast["gain_pp"] == pytest.approx(100 * 1600 / sum(q))
    assert 0.5 < contrast["low_pp"] < contrast["gain_pp"] < contrast["high_pp"]
    assert contrast["decision"] == "gain"
