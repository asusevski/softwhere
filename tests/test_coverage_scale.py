"""Check matched data-size and duration comparisons with void query images."""

import hashlib
import json

import pytest
import torch

from coverage_scale import compare, compare_duration


def _run(root, b, c, *, grid=80, digest="split", position=0, queries=100):
    root.mkdir()
    config = dict(study="heads", manifest_sha256=digest, checkpoint_sha256="weights",
                  head_sha256="initial", seed=42, train_count=3, images=5, budget=72,
                  extractor_batch_per_chip=64, extractor_autocast="torch.bfloat16")
    scores = {k: {"queries": [0, queries], "correct": [0, v]}
              for k, v in dict(G=grid, O=65, B=b, C=c).items()}
    (root / "metrics.json").write_text(json.dumps({"config": config}))
    (root / "per_image.json").write_text(json.dumps(scores))
    torch.save(dict(O=torch.tensor([2]), G=torch.tensor([1]), positions=torch.tensor([position])),
               root / "selections.pt")
    return root


def test_same_draws_for_both_sizes_and_methods(tmp_path):
    small = _run(tmp_path / "small", 71, 70)
    full = _run(tmp_path / "full", 70, 73)
    result = compare(small, full)
    assert result["queries"] == 100 and result["interval_pct"] == 98.75
    expected = {"B_full-B_small": -1, "C_full-C_small": 3, "C_full-B_full": 3, "C_full-G": -7}
    assert result["contrasts"].keys() == expected.keys()
    for key, effect in expected.items():
        assert result["contrasts"][key] == dict(
            gain_pp=effect, low_pp=effect, high_pp=effect, decision="gain" if effect > 0 else "loss"
        )


@pytest.mark.parametrize("mismatch", [
    dict(digest="other"), dict(grid=81), dict(position=1), dict(queries=101),
])
def test_refuse_unmatched_pairs(tmp_path, mismatch):
    small = _run(tmp_path / "small", 71, 70)
    full = _run(tmp_path / "full", 70, 73, **mismatch)
    with pytest.raises(ValueError):
        compare(small, full)


def test_duration_checks_every_head_and_tests_only_endpoints(tmp_path):
    for n, hits in [(250, 70), (1000, 79), (2000, 76), (4624, 74)]:
        run = _run(tmp_path / f"heads-{n}", hits, hits + 1)
        report = json.loads((run / "metrics.json").read_text())
        suffix = "" if n == 4624 else f"-step-{n}"
        for name in ("baseline", "regularized"):
            weights = f"{name}:{n}".encode()
            (tmp_path / f"{name}{suffix}.pt").write_bytes(weights)
            report["config"][name + "_sha256"] = hashlib.sha256(weights).hexdigest()
        (run / "metrics.json").write_text(json.dumps(report))
    result = compare_duration(tmp_path)
    assert result["accuracy_pct"]["C_1000"] == 80
    assert {k: r["gain_pp"] for k, r in result["contrasts"].items()} == {
        "B_4624-B_250": 4, "C_4624-C_250": 4, "C_4624-B_4624": 1, "C_4624-G": -5,
    }
    (tmp_path / "baseline-step-2000.pt").write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="baseline-step-2000"):
        compare_duration(tmp_path)
