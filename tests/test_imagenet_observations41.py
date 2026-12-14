import hashlib
import json

import numpy as np
import pytest

from tools.imagenet_observations41 import Samples, effects, register_diagnostics, summary


def test_monitor_clips_intervals_by_rank_zero_clock_and_keeps_all_chips():
    data = np.zeros((6, 3, 4))
    data[:2] = 99
    data[2:5, 2] = [75, 80, 81, 88]
    window = Samples(np.arange(6), data)
    trial = dict(phase="dense", arm="A", started_unix=1, timings=dict(rank0_seconds=4))
    result = summary(window, [trial])
    assert set(result) == {"dense-A"}
    assert result["dense-A"]["samples"] == 3
    assert result["dense-A"]["median_spread_pp"] == 13
    assert result["dense-A"]["medians_pooled"]["duty_pct"] == 80.5


def test_balanced_grid_variance_shares():
    assert effects([[0, 0], [1, 1], [2, 2]]) == pytest.approx([1, 0, 0])
    assert effects([[1, 3], [1, 3], [1, 3]]) == pytest.approx([0, 1, 0])
    assert effects(np.ones((3, 2))) is None
    with pytest.raises(ValueError):
        effects([[1, 0]])


def test_public_inventory_keeps_base_figures_and_omits_stale_diagnostics(tmp_path):
    inventory = tmp_path / "figures.json"
    inventory.write_text(json.dumps(dict(panels=["base"], diagnostics=["stale"])))
    (tmp_path / "decision.png").write_bytes(b"decision")
    register_diagnostics(tmp_path, {"decision.png": "Decision"})
    assert json.loads(inventory.read_bytes()) == dict(
        panels=["base"], diagnostics=[dict(path="decision.png", alt="Decision",
                                           sha256=hashlib.sha256(b"decision").hexdigest())])
    register_diagnostics(tmp_path, {})
    assert json.loads(inventory.read_bytes())["diagnostics"] == []
