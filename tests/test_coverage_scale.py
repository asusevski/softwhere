"""Check matched data-size comparisons with void query images."""

import json

import pytest
import torch

from coverage_scale import compare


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
