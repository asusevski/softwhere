"""Small offline ABCD/DCBA fixtures and an independent bootstrap check."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest
import torch

import native_stats as stats
from test_transport_stats import _timings, evidence  # noqa: F401


@pytest.fixture
def runs(evidence):
    ref = evidence[1]
    ref["config"]["seed"] = 42
    ref["summary"] = stats.summarize(ref["imagenette"], ref["ade"], seed=42, k=72)
    roles = ("a1", "b1", "c1", "d1", "d2", "c2", "b2", "a2")
    times = [(12, 8), (8, 6), (9, 7), (9, 6), (8, 8), (7, 6), (9, 4), (10, 8)]
    out = {}
    for i, (role, seconds) in enumerate(zip(roles, times, strict=True)):
        mode, width = {"a": ("fp32", 4), "b": ("uint8", 1), "c": ("bf16", 2), "d": ("fp32", 4)}[role[0]]
        run = out[role] = deepcopy(ref)
        run["config"].update(transport=mode, repeat=int(role[1]), batch_bytes=16*3*518**2*width, warmup_steps=3)
        if role.startswith("d"):
            run["config"]["native_nms"] = True
        run["created_at"] = f"2026-01-01T00:0{i}:00Z"
        run["digests"] = dict(imagenette="a"*64, ade="b"*64)
        run["evidence"] = {}
        for split, n in (("imagenette", 5), ("ade", 4)):
            run["evidence"][split] = {
                key + "_sha256": [hashlib.sha256(f"{key}-{j}".encode()).hexdigest() for j in range(n)]
                for key in ("ids18", "ids37", "nms")
            }
        run["evidence"]["imagenette"].update(pred18=[0, 1, 2, 3, 4], pred37=[0, 1, 2, 4, 0])
        run["evidence"]["ade"].update(kl18=[.25]*4, kl37=[.5]*4)
        _timings(run, *seconds)
    return out


def _direct(a, b, totals):
    # Independently gather all sampled images. All-void ADE draws are redrawn.
    ix = torch.randint(len(a), (21000, len(a)), generator=torch.Generator().manual_seed(42)).numpy()
    denom = np.asarray(totals)[ix].sum(1)
    delta = np.subtract(b, a)
    valid = denom > 0
    means = 100 * delta[ix[valid]].sum(1) / denom[valid]
    return [100 * delta.sum() / sum(totals), *np.percentile(means[:20000], [2.5, 97.5])]


def test_rates_drift_and_paired_intervals(runs):
    c = runs["c1"]
    c["imagenette"]["right18"][1] = 0
    c["imagenette"]["kl37"][1] += .125
    c["ade"].update(hits18=[0, 2, 3, 0], gained=[0, 0, 1, 1], lost=[0, 0, 1, 0])
    c["evidence"]["imagenette"]["pred18"][1] = 3
    c["evidence"]["ade"]["ids18_sha256"][1] = "f"*64
    c["evidence"]["ade"]["kl18"][0] -= .25
    c["digests"] = {"ade": "c"*64, "imagenette": "e"*64}
    c["summary"] = stats.summarize(c["imagenette"], c["ade"], seed=42, k=72)
    state = torch.random.get_rng_state()
    result = stats.summarize_replays(runs)
    assert torch.equal(state, torch.random.get_rng_state())
    assert result["parity"] and result["chronology_verified"] and all(result["summary_verified"].values())
    assert result["rates"]["d2"] == pytest.approx(dict(imagenette=5/8, ade=4/8, combined=9/16))
    comp = result["comparisons"]
    assert comp["b1"]["speedup_pct"]["imagenette"] == 50
    assert comp["b2"]["speedup_pct"]["ade"] == 100
    assert comp["d2"]["speedup_pct"]["combined"] == pytest.approx(100 * (18 / 16 - 1))
    assert comp["d2"]["reference"] == "a2"
    trial = comp["c1"]
    assert not trial["parity"] and not result["repeat_checks"]["c"]["parity"]
    assert trial["changed_predictions"] == dict(pred18=1, pred37=0, any=1)
    assert trial["changed_selections"]["ade"] == dict(ids18=1, ids37=0, nms=0, any=1)
    assert trial["changed_rows"]["ade"]["hits18"] == 2
    assert trial["kl"]["ade"]["kl18"] == dict(reference_mean=.25, candidate_mean=.1875, changed=1,
                                              mean_delta=-.0625, mean_abs=.0625, max_abs=.25)
    assert result["batch_bytes"]["a1"] == 2 * result["batch_bytes"]["c1"] == 4 * result["batch_bytes"]["b1"]
    assert trial["kl"]["imagenette"]["kl37"]["max_abs"] == pytest.approx(.125)
    for split, field, endpoint, denom in (("imagenette", "right18", "top1", [1]*5),
                                          ("ade", "hits18", "recall", c["ade"]["totals"])):
        expected = _direct(runs["a1"][split][field], c[split][field], denom)
        row = trial[endpoint]["18"]
        assert [row[k] for k in ("gain_pp", "low_pp", "high_pp")] == pytest.approx(expected)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_lossless_failures_are_reported_even_with_identical_scores(runs):
    runs["b1"]["evidence"]["imagenette"]["pred18"][3] = 8  # Still wrong.
    for key in ("ids18_sha256", "nms_sha256"):
        runs["d2"]["evidence"]["ade"][key][0] = "f"*64
    runs["d1"]["digests"]["ade"] = "9"*64
    for r in runs.values():
        del r["created_at"]
    result = stats.summarize_replays(runs)
    assert not result["chronology_verified"] and not result["parity"]
    assert set(result["parity_failures"]) == {"b1", "d1", "d2"}
    assert result["comparisons"]["d2"]["changed_selections"]["ade"]["any"] == 1
    assert result["comparisons"]["d1"]["unequal_fields"] == ["digests"]
    assert result["comparisons"]["b1"]["changed_predictions"]["any"] == 1
    assert result["comparisons"]["b1"]["top1"]["18"]["gain_pp"] == 0


@pytest.mark.parametrize("path,value", [
    (("config", "seed"), 43), (("config", "resume_sha256"), "c"*64), (("config", "repeat"), 2),
    (("config", "native_nms"), True), (("config", "transport"), "fp32"), (("config", "batch_bytes"), 0),
    (("history", 0, "resolution"), 37), (("ade", "totals"), [0, 4, 6, 3]),
    (("evidence", "ade", "kl18", 0), float("nan")), (("evidence", "imagenette", "pred37", 1), 10),
    (("evidence", "ade", "nms_sha256", 0), "x"*64), (("evidence", "ade", "ids18_sha256"), []),
    (("timing", "combined_images_per_second"), 1), (("rank_seconds", "ade"), [0, 0, 0, 0]),
    (("created_at",), "2026-01-01T00:00:00Z"),
])
def test_bad_evidence(runs, path, value):
    item = runs["c1"]
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = value
    with pytest.raises(ValueError):
        stats.summarize_replays(runs)


def test_missing_repeated_or_misordered_runs(runs):
    with pytest.raises(ValueError, match="order"):
        stats.summarize_replays(dict(sorted(runs.items())))
    del runs["a2"]["created_at"]
    with pytest.raises(ValueError, match="created_at"):
        stats.summarize_replays(runs)
    del runs["a2"]
    with pytest.raises(ValueError, match="order"):
        stats.summarize_replays(runs)


def test_fp32_repeat_drift_blocks_parity_and_is_not_pooled(runs):
    for role in ("a2", "b2", "d2"):
        runs[role]["evidence"]["imagenette"]["pred37"][4] = 7
    result = stats.summarize_replays(runs)
    assert result["parity_failures"] == ["a2"]
    assert result["repeat_checks"]["a"]["changed_predictions"]["pred37"] == 1
    assert result["comparisons"]["d2"]["parity"]
