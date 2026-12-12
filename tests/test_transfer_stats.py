"""CPU checks for the paired, image-level accuracy bootstrap."""

import numpy as np
import pytest
import torch

import transfer_stats as stats


def counts(correct, queries):
    return {key: torch.tensor(values, dtype=torch.long)
            for key, values in (("correct", correct), ("queries", queries))}


def test_pooled_gain_and_independent_percentile_calculation(monkeypatch):
    # Independent scalar calculation pools each classifier separately. Force
    # several small batches in the implementation and replay one draw at a time.
    q = [0, 1, 2, 9, 4, 3, 7]
    ref = [0, 1, 0, 2, 1, 3, 4]
    cand = [0, 0, 2, 6, 3, 2, 4]
    rng = torch.Generator(device="cpu").manual_seed(17)
    samples = []
    while len(samples) < 2000:
        ids = torch.randint(len(q), (len(q),), generator=rng).tolist()
        total = sum(q[i] for i in ids)
        if total:
            samples.append(100 * (sum(cand[i] for i in ids) / total
                                  - sum(ref[i] for i in ids) / total))
    low, high = np.percentile(samples, [2.5, 97.5])
    args = counts(ref, q), counts(cand, q)
    result = stats.paired_gain(*args, seed=17)
    assert result == pytest.approx({"gain_pp": 100 * 6 / 26, "ci_low_pp": low, "ci_high_pp": high})
    assert all(type(value) is float for value in result.values())
    monkeypatch.setattr(stats, "_INDEX_BUDGET", 91)
    assert stats.paired_gain(*args, seed=17) == result


def test_pairing_direction_and_local_seed():
    q = [1] * 51
    ref = counts([1, 0, 0] * 17, q)
    cand = counts([0, 1, 1] * 17, q)
    before = torch.random.get_rng_state()
    gain = stats.paired_gain(ref, cand)
    assert stats.paired_gain(ref, cand, seed=42) == gain
    assert torch.equal(torch.random.get_rng_state(), before)
    reverse = stats.paired_gain(cand, ref)
    assert reverse["gain_pp"] == pytest.approx(-gain["gain_pp"])
    assert reverse["ci_low_pp"] == pytest.approx(-gain["ci_high_pp"])
    assert reverse["ci_high_pp"] == pytest.approx(-gain["ci_low_pp"])
    assert set(stats.paired_gain(ref, ref).values()) == {0.0}


def test_redraw_empty_samples():
    q = [0, 0, 0, 2]
    ref = counts([0, 0, 0, 1], q)
    cand = counts([0, 0, 0, 2], q)
    assert set(stats.paired_gain(ref, cand).values()) == {50.0}


@pytest.mark.parametrize("bad", [
    counts([0], [0]), counts([], []), counts([-1], [1]), counts([2], [1]),
    counts([0], [-1]), counts([0, 1], [1]), counts([[1]], [[1]]),
    {"correct": torch.ones(1), "queries": torch.ones(1, dtype=torch.long)},
])
def test_invalid_counts(bad):
    with pytest.raises(ValueError):
        stats.paired_gain(bad, bad)


@pytest.mark.parametrize("q", [[2, 1], [3]])
def test_matching_totals_are_insufficient(q):
    with pytest.raises(ValueError, match="per-image"):
        stats.paired_gain(counts([0, 0], [1, 2]), counts([0] * len(q), q))
