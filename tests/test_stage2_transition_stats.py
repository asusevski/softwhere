"""Independent whole-image resampling checks for one transition checkpoint."""

import json

import numpy as np
import pytest
import torch

import stage2_transition_stats as stats


def _rows():
    imagenette = {
        "right18": [1, 0, 1, 0, 1, 1, 0, 1], "right37": [1, 1, 1, 0, 0, 1, 1, 1],
        "kl18": [0.05, 0.17, 0.11, 0.07, 0.12, 0.15, 0.01, 0.25],
        "kl37": [0.15, 0.21, 0.41, 0.02, 0.24, 0.35, 0.51, 0.25],
        "overlap": [8, 0, 1, 2, 3, 4, 5, 6],
    }
    ade = {
        "totals": [0, 3, 9, 6, 4, 0, 3, 7, 5], "hits18": [0, 1, 7, 4, 2, 0, 2, 6, 2],
        "hits37": [0, 2, 4, 3, 4, 0, 1, 6, 3], "nms_hits": [0, 3, 8, 3, 2, 0, 1, 7, 1],
        "gained": [0, 1, 1, 0, 2, 0, 0, 1, 2], "lost": [0, 0, 4, 1, 0, 0, 1, 1, 1],
        "overlap": [8, 7, 4, 6, 3, 0, 1, 5, 6],
    }
    return imagenette, ade


def _direct(a, b, totals, scale):
    # Gather images, calculate each arm's ratio separately, then subtract.
    n = len(totals)
    rng = torch.Generator(device="cpu").manual_seed(43)
    ids = torch.randint(n, (21_000, n), generator=rng).numpy()
    ids = ids[np.array(totals)[ids].sum(1) > 0][:20_000]
    assert len(ids) == 20_000
    ids = np.vstack((np.arange(n), ids))
    denom = np.array(totals)[ids].sum(1)
    left, right = (scale * np.array(v)[ids].sum(1) / denom for v in (a, b))
    low, high = np.percentile((right - left)[1:], [1.25, 98.75])
    return dict(at18=left[0], at37=right[0], delta=right[0] - left[0], low=low, high=high)


def test_endpoints_and_diagnostics(monkeypatch):
    im, ade = _rows()
    before = torch.random.get_rng_state()
    result = stats.summarize(im, ade, seed=43, k=8)
    assert torch.equal(before, torch.random.get_rng_state())
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["bootstrap_draws"] == 20_000 and result["interval_pct"] == 97.5
    assert result["kl"] == pytest.approx(_direct(im["kl18"], im["kl37"], [1] * 8, 1), abs=1e-12)
    assert result["recall"] == pytest.approx(_direct(ade["hits18"], ade["hits37"], ade["totals"], 100))
    assert result["top1"] == dict(at18=62.5, at37=75.0, delta=12.5)
    assert result["nms_pct"] == pytest.approx(100 * 25 / 37)
    assert result["imagenette_overlap_pct"] == 100 * 29 / 64
    assert result["ade_overlap_pct"] == pytest.approx(100 * 40 / 72)
    assert (result["components"], result["eligible_images"], result["gained"], result["lost"]) == (37, 7, 7, 8)
    assert result["crowded_min_components"] == 6
    assert (result["crowded_images"], result["crowded_components"]) == (3, 22)
    assert (result["crowded_gained"], result["crowded_lost"]) == (2, 6)
    monkeypatch.setattr(stats.ablation_stats, "_MAX_INDICES", 2048)
    assert stats.summarize(im, ade, seed=43, k=8) == result


def test_single_image_kl_and_redraw_all_empty_ade_samples():
    im = dict(right18=[1], right37=[1], kl18=[0.5], kl37=[0.25], overlap=[4])
    ade = dict(totals=[0, 0, 0, 4], hits18=[0, 0, 0, 2], hits37=[0, 0, 0, 3],
               gained=[0, 0, 0, 1], lost=[0] * 4, nms_hits=[0] * 4, overlap=[0, 0, 0, 3])
    result = stats.summarize(im, ade, seed=42, k=4)
    assert result["kl"] == dict(at18=0.5, at37=0.25, delta=-0.25, low=-0.25, high=-0.25)
    assert result["recall"] == dict(at18=50, at37=75, delta=25, low=25, high=25)
    assert result["crowded_images"] == result["crowded_gained"] == 0
    assert result["ade_overlap_pct"] == 18.75


@pytest.mark.parametrize("field,value", [
    ("right18", 2), ("right37", True), ("kl18", -0.1), ("kl37", float("nan")),
    ("kl37", float("inf")), ("kl18", False), ("overlap", -1), ("overlap", 9),
])
def test_rejects_invalid_imagenette(field, value):
    im, ade = _rows()
    im[field][0] = value
    with pytest.raises(ValueError):
        stats.summarize(im, ade, seed=42, k=8)


@pytest.mark.parametrize("field,index,value", [
    ("totals", 1, -1), ("totals", 2, 9.0), ("hits37", 1, 4), ("hits18", 2, -1),
    ("nms_hits", 0, 1), ("nms_hits", 2, 9), ("gained", 1, -1), ("lost", 2, 3),
    ("overlap", 1, 8), ("overlap", 2, 4.0), ("overlap", 0, 9),
])
def test_rejects_invalid_ade(field, index, value):
    im, ade = _rows()
    ade[field][index] = value
    with pytest.raises(ValueError):
        stats.summarize(im, ade, seed=42, k=8)


@pytest.mark.parametrize("exclusive", [2, 7])
def test_correct_net_change_but_impossible_shared_hits(exclusive):
    im, ade = _rows()
    # Row 7 has six hits in each arm. Two exclusive hits imply eight regions
    # in a seven-region image. Seven exclusive hits imply negative shared hits.
    ade["overlap"][7] = 0
    ade["gained"][7] = ade["lost"][7] = exclusive
    with pytest.raises(ValueError, match="shared"):
        stats.summarize(im, ade, seed=42, k=8)


@pytest.mark.parametrize("seed,k", [(True, 8), (-1, 8), (2**32, 8), (0, 0), (42, True), (0, 1370)])
def test_invalid_seed_or_budget(seed, k):
    with pytest.raises(ValueError):
        stats.summarize(*_rows(), seed=seed, k=k)


def test_empty_or_misaligned_inputs():
    im, ade = _rows()
    for bad in ({}, dict(im, kl18=[]), dict(im, right37=[1]), {key: [] for key in im}):
        with pytest.raises(ValueError):
            stats.summarize(bad, ade, seed=42, k=8)
    for bad in ({}, dict(ade, totals=[0]), {key: [0] for key in ade}):
        with pytest.raises(ValueError):
            stats.summarize(im, bad, seed=42, k=8)
