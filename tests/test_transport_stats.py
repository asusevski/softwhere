"""Offline transport gates and timing arithmetic with synthetic paired runs."""

from copy import deepcopy
import json
import sys

import pytest

import transport_stats as stats


def _timings(run, im, ade):
    timing = {}
    # Different bottleneck ranks. Both cold times exceed the measured splits.
    ranks = {"imagenette": [im, im / 2, im / 2, im / 2], "ade": [ade / 2, ade, ade / 2, ade / 2]}
    for split, seconds in (("imagenette", im), ("ade", ade)):
        timing[split + "_first_batch_seconds"] = 50
        timing[split + "_seconds"] = seconds
        timing[split + "_images_per_second"] = stats._SIZES[split] / seconds
    timing["combined_images_per_second"] = sum(stats._SIZES.values()) / (im + ade)
    run.update(rank_seconds=ranks, timing=timing)


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.setattr(stats, "_SIZES", {"imagenette": 5, "ade": 4})
    cfg = dict(arm="progressive", seed=17, epoch=2, grids=[18, 37], foveas=4, nms_distance=2,
               k=72, train_count=9469, val_count=5, ade_count=4, batch_size=16, world_size=4,
               workers=4, device="tpu", classes=[str(i) for i in range(10)])
    for i, name in enumerate(("train", "val", "ade", "resume", "checkpoint", "head")):
        cfg[name + "_sha256"] = str(i) * 64
    im = dict(right18=[1, 1, 1, 0, 1], right37=[1, 1, 1, 1, 0], overlap=[10, 20, 30, 40, 50],
              kl18=[0.1] * 5, kl37=[0.1, 0.2, 0.3, 0.4, 0.5])
    ade = dict(totals=[0, 3, 6, 4], hits18=[0, 1, 3, 2], hits37=[0, 2, 3, 1], nms_hits=[0, 2, 4, 3],
               gained=[0, 1, 1, 0], lost=[0, 0, 1, 1], overlap=[0, 3, 15, 20])
    history = [dict(epoch=1, resolution=6), dict(epoch=2, resolution=18, val_top1_pct=80,
               ade_small_recall_pct=600 / 13, nms_small_recall_pct=900 / 13)]
    ref = dict(config=cfg, history=history, imagenette=im, ade=ade,
               summary=stats.summarize(im, ade, seed=17, k=72))
    runs = {}
    for key, seconds in (("b2", (9, 4)), ("a2", (10, 8)), ("a1", (12, 8)), ("b1", (8, 6))):
        run = runs[key] = deepcopy(ref)
        fp32 = key[0] == "a"
        run["config"].update(transport="fp32" if fp32 else "uint8", repeat=int(key[1]),
                             warmup_steps=3, batch_bytes=16 * 3 * 518**2 * (4 if fp32 else 1))
        run["digests"] = dict(imagenette="e" * 64, ade="f" * 64)
        _timings(run, *seconds)
    return runs, ref


def test_rates_from_split_maxima_and_reversed_order(evidence):
    result = stats.compare(*evidence)
    assert result["status"] == "pass" and result["parity"]
    assert result["planned_order"] == ["a1", "b1", "b2", "a2"]
    assert result["primary"] == "combined"
    assert result["first_batch_seconds"]["b1"]["ade"] == 50
    ab, ba = result["pairs"]["ab"], result["pairs"]["ba"]
    assert ab["combined"] == pytest.approx(dict(
        images_per_transport=9, fp32_seconds=20, uint8_seconds=14,
        fp32_images_per_second=9 / 20, uint8_images_per_second=9 / 14,
        delta_images_per_second=9 / 14 - 9 / 20,
        speedup_pct=100 * (20 / 14 - 1), time_saved_pct=30))
    assert ab["imagenette"]["speedup_pct"] == 50
    assert ba["ade"]["speedup_pct"] == 100
    assert ba["combined"]["speedup_pct"] == pytest.approx(100 * (18 / 13 - 1))
    totals = result["totals"]["combined"]
    assert totals["images_per_transport"] == 18
    assert totals["uint8_images_per_second"] == pytest.approx(18 / 27)
    assert totals["speedup_pct"] == pytest.approx(100 * (38 / 27 - 1))
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_ratio_of_totals_can_reverse_the_mean_of_ratios(evidence):
    runs, ref = evidence
    for key, seconds in (("a1", 2), ("b1", 1), ("a2", 9), ("b2", 12)):
        _timings(runs[key], seconds, seconds)
    result = stats.compare(runs, ref)
    assert result["status"] == "inconsistent_speedup"
    assert result["spread"]["combined"] == dict(
        min_speedup_pct=-25, max_speedup_pct=100, range_pp=125, mean_paired_speedup_pct=37.5)
    assert result["totals"]["combined"]["speedup_pct"] == pytest.approx(100 * (22 / 26 - 1))


@pytest.mark.parametrize("seconds", [8, 9])
def test_positive_combined_does_not_override_split_tie_or_loss(evidence, seconds):
    runs, ref = evidence
    _timings(runs["b2"], 8, seconds)
    result = stats.compare(runs, ref)
    assert result["status"] == "inconsistent_speedup"
    assert result["nonpositive"] == ["ba.ade"]
    assert all(p["combined"]["speedup_pct"] > 0 for p in result["pairs"].values())


def test_exact_parity_covers_all_runs_arrays_and_digests(evidence):
    runs, ref = evidence
    runs["a1"]["history"][0]["epoch"] = True
    runs["b1"]["imagenette"]["right37"].reverse()  # Overall accuracy is unchanged.
    runs["b2"]["ade"]["overlap"][0] = 0.0
    runs["a2"]["summary"]["kl"]["delta"] += 1e-12
    runs["b2"]["digests"]["ade"] = "9" * 64
    result = stats.compare(runs, ref)
    assert result["status"] == "parity_failed" and not result["parity"]
    assert set(result["parity_failures"]) == {
        "a1.history", "b1.imagenette", "b2.ade", "a2.summary", "b2.digests.ade",
    }


@pytest.mark.parametrize("field,value", [
    ("repeat", 1), ("transport", "fp32"), ("batch_bytes", 0), ("warmup_steps", 4),
    ("seed", 18), ("resume_sha256", "c" * 64), ("workers", 2), ("world_size", 1),
])
def test_config_must_match_reference_and_run_slot(evidence, field, value):
    runs, ref = evidence
    runs["b2"]["config"][field] = value
    with pytest.raises(ValueError, match="config"):
        stats.compare(runs, ref)


@pytest.mark.parametrize("group,key,value", [
    ("digests", "ade", "g" * 64), ("digests", "imagenette", None),
    ("rank_seconds", "ade", [1, 1, 1]), ("rank_seconds", "imagenette", [12, 0, 1, 1]),
    ("rank_seconds", "ade", [1, 8, float("nan"), 1]), ("rank_seconds", "ade", [1, 8, True, 1]),
    ("timing", "ade_seconds", 7), ("timing", "imagenette_images_per_second", 8 / 12),
    ("timing", "combined_images_per_second", 9 / 16), ("timing", "ade_first_batch_seconds", -1),
    ("timing", "imagenette_first_batch_seconds", float("inf")),
])
def test_malformed_evidence(evidence, group, key, value):
    runs, ref = evidence
    runs["a1"][group][key] = value
    with pytest.raises(ValueError):
        stats.compare(runs, ref)


def test_rejects_missing_runs_and_shared_corruption(evidence):
    runs, ref = evidence
    with pytest.raises(ValueError, match="original transition"):
        stats.compare(runs, runs["a1"])
    with pytest.raises(ValueError):
        stats.compare(dict(runs, extra=runs["a1"]), ref)
    with pytest.raises(ValueError):
        stats.compare({"a1": runs["a1"]}, ref)
    for record in [ref, *runs.values()]:
        record["summary"]["kl"]["delta"] = 1.0
    with pytest.raises(ValueError, match="reference summary"):
        stats.compare(runs, ref)
    ref["ade"]["hits37"].pop()
    with pytest.raises(ValueError, match="full ade"):
        stats.compare(runs, ref)


def test_cli_prints_json_and_blocks_failed_parity(evidence, tmp_path, monkeypatch, capsys):
    runs, ref = evidence
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(ref))
    for key, run in runs.items():
        (tmp_path / key).mkdir()
        (tmp_path / key / "metrics.json").write_text(json.dumps(run))
    monkeypatch.setattr(sys, "argv", ["transport_stats.py", str(tmp_path), "--reference", str(path)])
    stats.main()
    assert json.loads(capsys.readouterr().out)["status"] == "pass"
    runs["a2"]["digests"]["imagenette"] = "0" * 64
    (tmp_path / "a2" / "metrics.json").write_text(json.dumps(runs["a2"]))
    with pytest.raises(SystemExit) as exc:
        stats.main()
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "parity_failed"


def test_baab_follows_repeat_labels_without_inverting_gain(evidence):
    default = stats.compare(*evidence)
    assert stats.compare(*evidence, order="abba") == default
    reverse = stats.compare(*evidence, order="baab")
    assert reverse["planned_order"] == ["b1", "a1", "a2", "b2"]
    assert list(reverse["pairs"]) == ["ba", "ab"]
    assert reverse["pairs"] == {"ba": default["pairs"]["ab"], "ab": default["pairs"]["ba"]}
    for key in ("status", "totals", "spread"):
        assert reverse[key] == default[key]
    _timings(evidence[0]["b1"], 10, 8)
    assert stats.compare(*evidence, order="baab")["nonpositive"] == ["ba.ade"]
    with pytest.raises(ValueError, match="order"):
        stats.compare(*evidence, order="aabb")


_QUEUE = """Sat Dec 12 23:59:00 UTC 2026
b1
Sun Dec 13 00:00:00 UTC 2026
a1
Sun Dec 13 00:01:00 UTC 2026
a2
Sun Dec 13 00:02:00 UTC 2026
b2
Sun Dec 13 00:03:00 UTC 2026
"""


def test_baab_cli_requires_matching_queue(evidence, tmp_path, monkeypatch, capsys):
    runs, ref = evidence
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(ref))
    for key, run in runs.items():
        (tmp_path / key).mkdir()
        (tmp_path / key / "metrics.json").write_text(json.dumps(run))
    args = ["transport_stats.py", str(tmp_path), "--reference", str(path), "--order", "baab"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        stats.main()
    assert exc.value.code == 2 and "--queue-log" in capsys.readouterr().err
    log = tmp_path / "queue.log"
    args.extend(["--queue-log", str(log)])
    with pytest.raises(SystemExit) as exc:
        stats.main()
    assert exc.value.code == 2
    log.write_text(_QUEUE)
    stats.main()
    assert json.loads(capsys.readouterr().out) == stats.compare(runs, ref, order="baab")
    with pytest.raises(ValueError, match="order"):
        stats._check_queue(log, "abba")
    lines = _QUEUE.splitlines()
    lines[1::2] = ["a1", "b1", "b2", "a2"]
    log.write_text("\n".join(lines))
    stats._check_queue(log, "abba")


@pytest.mark.parametrize("bad", [
    _QUEUE.replace("b1", "a1"), _QUEUE.replace("a2", "b2"), _QUEUE + "extra\n",
    "\n".join(_QUEUE.splitlines()[:-1]), _QUEUE.replace("00:03:00", "00:01:55"),
    _QUEUE.replace("00:02:00", "00:01:00"), _QUEUE.replace("UTC", "PST"),
    _QUEUE.replace("Sun Dec 13", "Mon Dec 13"), _QUEUE.replace("Dec 13", "Feb 31"),
    _QUEUE.replace("00:01:00", "25:19:23"),
])
def test_bad_queue_rejected(tmp_path, bad):
    log = tmp_path / "queue.log"
    log.write_text(bad)
    with pytest.raises(ValueError, match="queue"):
        stats._check_queue(log, "baab")
