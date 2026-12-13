"""Integration contracts for the GRPO training and scoring runner."""

import copy
from types import SimpleNamespace

import pytest
import torch

from lookwhere import grpo_study as study
from lookwhere.wandb_xprof import StepPerfTracker


def test_row_randomness_independent_of_rank_padding_and_order():
    first = study.uniforms([103, 74, 62, 74])
    assert first.shape == (4, 8, 1729)
    assert torch.equal(first[[2, 0, 1]], study.uniforms([62, 103, 74]))
    assert torch.equal(first[1], first[3])
    assert not torch.equal(first[0, 0], first[0, 1])
    assert first.min() >= 0 and first.max() < 1


def test_checkpoint_hash_rejects_bad_floats_and_distinguishes_values():
    x = torch.tensor([1., 2.])
    a = {"x": x, "b": torch.tensor(0.)}
    assert study.validate_weights(a) == study.validate_weights({"b": a["b"], "x": x})
    assert study.validate_weights(a) != study.validate_weights({**a, "x": x + 1})
    with pytest.raises(ValueError):
        study.validate_weights({"x": torch.tensor(float("nan"))})


def test_valid_weighting_and_tail_gate():
    steps = [dict(step=i+1, valid=64, **dict.fromkeys(study.FIELDS, 0.)) for i in range(148)]
    steps[-1].update(valid=61, loss=7.)
    assert study.training_summary(steps)["loss"] == pytest.approx(7 * 61 / 9469)
    steps[-1]["valid"] = 64
    with pytest.raises(ValueError):
        study.training_summary(steps)


def test_nonfinite_or_incomplete_update_rejected():
    ctx = SimpleNamespace(device=torch.device("cpu"))
    values = dict.fromkeys(study.FIELDS, torch.tensor(61.))
    mask = torch.arange(64) < 61
    out = study.reduce_step(values, mask, 148, ctx)
    assert out["valid"] == 61 and out["reward"] == 1.
    with pytest.raises(ValueError):
        study.reduce_step(values, mask, 147, ctx)
    with pytest.raises(ValueError):
        study.reduce_step(dict(values, loss=torch.tensor(float("nan"))), mask, 148, ctx)


def test_global_labels_preserve_original_class_space():
    x = torch.zeros(3, 4, 4)
    _, labels, rows = study.validation_batch([(x, 217, 3), (x, 701, 9)])
    assert rows.tolist() == [[3], [9]]
    assert labels.shape == (2, 1000)
    assert labels.nonzero().tolist() == [[0, 217], [1, 701]]


def test_standalone_timing_matches_every_selection_field():
    assert study.timing_order("e02") == study.timing_order("e20")
    assert study.timing_order("e05") == study.timing_order("e50") == study.timing_order("e02")[::-1]
    a = dict(row_ids=[0], labels=[[7]], policies={"k128": dict(predictions=[3], selection_sha256=["abc"])})
    b = copy.deepcopy(a)
    study.verify_pass(a, b, "k128")
    b["policies"]["k128"]["selection_sha256"] = ["changed"]
    with pytest.raises(ValueError):
        study.verify_pass(a, b, "k128")


def test_replay_excluded_from_tracker():
    tracker = StepPerfTracker(torch.device("cpu"))
    tracker.start_step()
    tracker.end_step(0, 8)
    tracker.stop()
    first = tracker.summary()
    tracker.stop()
    assert tracker.summary() == first


def test_mismatched_checkpoint_config_and_digest(tmp_path):
    folder = tmp_path / "t02"
    folder.mkdir()
    cfg = dict(role="e02", weight=.2)
    study.write(folder / "metrics.json", dict(config=dict(role="t02", weight=.2), model_sha256="0"*64))
    (folder / "model.pt").write_bytes(b"corrupt")
    for weight in (.2, .5):
        with pytest.raises(ValueError, match="Checkpoint"):
            study.restore(None, dict(cfg, weight=weight), tmp_path / "e02")
