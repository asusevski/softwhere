"""Independent checks of the reciprocal-pair bootstrap and primary decision."""

import json

import numpy as np
import pytest
import torch

from swap_stats import analyze


ARMS = ("OO", "OS", "SO", "SS", "GG")


def _scores(q):
    rng = np.random.default_rng(19)
    return {arm: {"queries": q.copy(), "correct": rng.integers(0, np.array(q) + 1).tolist(),
                  "metrics": {"ignored": True}} for arm in ARMS}


def test_against_direct_manifest_pair_draws():
    # Two empty pairs and one half-empty pair. Draw partners explicitly,
    # reject all-void draws and gather images before computing any ratios.
    q = [0, 1, 0, 7, 9, 0, 10, 0, 0, 5]
    scores = _scores(q)
    before = torch.random.get_rng_state()
    result = analyze(scores, seed=17)
    assert torch.equal(before, torch.random.get_rng_state())
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert set(result) == {"accuracy_pct", "contrasts"}
    rng = torch.Generator(device="cpu").manual_seed(17)
    picks = torch.randint(5, (24_000, 5), generator=rng, device="cpu").numpy()
    ids = np.hstack((picks, picks + 5))
    keep = np.array(q)[ids].sum(axis=1) > 0
    assert 20_000 < keep.sum() < len(ids)
    ids = np.vstack((np.arange(len(q)), ids[keep][:20_000]))
    valid = np.array(q)[ids].sum(axis=1)
    acc = {arm: 100.0 * np.array(row["correct"])[ids].sum(axis=1) / valid
           for arm, row in scores.items()}
    assert result["accuracy_pct"] == pytest.approx({arm: a[0] for arm, a in acc.items()})
    assert all(type(v) is float for v in result["accuracy_pct"].values())
    expected = {f"OO-{arm}": acc["OO"] - acc[arm] for arm in ("SS", "GG", "OS", "SO")}
    expected["interaction"] = expected["OO-OS"] - (acc["SO"] - acc["SS"])
    assert set(result["contrasts"]) == set(expected)
    for name, gains in expected.items():
        lo, hi = np.percentile(gains[1:], [2.5, 97.5])
        row = result["contrasts"][name]
        assert set(row) == {"gain_pp", "low_pp", "high_pp", "decision"}
        got = tuple(row[key] for key in ("gain_pp", "low_pp", "high_pp"))
        assert all(type(v) is float for v in got)
        assert got == pytest.approx((gains[0], lo, hi), abs=1e-10)
        assert row["decision"] == ("inconclusive" if name == "OO-SS" else "descriptive")


def test_partners_cancel_at_full_holdout_size(monkeypatch):
    scores = _scores([10] * 2000)
    scores["OO"]["correct"] = [10] * 1000 + [0] * 1000
    scores["SS"]["correct"] = [0] * 1000 + [10] * 1000
    randint = torch.randint
    draws = 0

    def checked_randint(n, shape, **kwargs):
        nonlocal draws
        assert shape[1] == n == 1000
        draws += shape[0]
        return randint(n, shape, **kwargs)

    monkeypatch.setattr(torch, "randint", checked_randint)
    result = analyze(scores)
    assert draws == 20_000
    assert result["contrasts"]["OO-SS"] == dict(
        gain_pp=0.0, low_pp=0.0, high_pp=0.0, decision="equivalent"
    )


@pytest.mark.parametrize("delta,decision", [
    (-2, "loss"), (-1, "inconclusive"), (0, "equivalent"), (1, "inconclusive"), (2, "gain"),
])
def test_strict_primary_margin_and_descriptive_controls(delta, decision):
    scores = _scores([100, 100])
    scores["OO"]["correct"] = [51 + delta, 50]
    scores["SS"]["correct"] = [51, 50]
    scores["GG"]["correct"] = [0, 0]
    result = analyze(dict(reversed(scores.items())))["contrasts"]
    gain = delta / 2
    assert result["OO-SS"] == dict(gain_pp=gain, low_pp=gain, high_pp=gain, decision=decision)
    assert result["OO-GG"]["decision"] == "descriptive"


@pytest.mark.parametrize("row", [
    None, {}, {"correct": [0, 1]}, {"queries": [1, 2]}, {"queries": [1, 2], "correct": [1]},
    {"queries": [2, 1], "correct": [1, 0]},  # Same total, opposite image order.
    {"queries": [1, 2], "correct": [-1, 1]}, {"queries": [1, 2], "correct": [2, 1]},
    {"queries": [1, 2], "correct": [0.0, 1]}, {"queries": [True, 2], "correct": [1, 1]},
    {"queries": [1, 2], "correct": [True, 1]}, {"queries": (1, 2), "correct": [1, 1]},
])
def test_invalid_counts(row):
    with pytest.raises(ValueError):
        analyze(dict(_scores([1, 2]), SO=row))


def test_bad_seed_arms_and_pair_population():
    scores = _scores([1, 2])
    for seed in (True, 1.0, 2**64, -(2**63) - 1):
        with pytest.raises(ValueError, match="seed"):
            analyze(scores, seed=seed)
    with pytest.raises(ValueError, match="arms"):
        analyze(dict(scores, extra=scores["OO"]))
    del scores["OS"]
    with pytest.raises(ValueError, match="arms"):
        analyze(scores)
    with pytest.raises(ValueError, match="even"):
        analyze(_scores([1, 2, 3]))
    for q in ([], [0, 0]):
        with pytest.raises(ValueError, match="valid query"):
            analyze(_scores(q))


def test_seeded_intervals_ignore_arm_order():
    scores = _scores([1, 0, 5, 10, 3, 7, 2] * 6)
    result = analyze(scores)
    assert analyze(dict(reversed(scores.items())), seed=42) == result
    other = analyze(scores, seed=43)
    assert result["accuracy_pct"] == other["accuracy_pct"]
    assert result["contrasts"] != other["contrasts"]
