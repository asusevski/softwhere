"""Offline checks of coverage arm identity, precision and PR8 anchor parity."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from coverage_features import CoverageFeatures
from device_utils import load_state_dict_cpu, save_checkpoint_cpu
from swap_features import SwapFeatures, _GRID_IDS
from test_ablation_features import weights  # noqa: F401
from utils import upsample_grid_nn


@pytest.fixture
def inputs():
    rng = torch.Generator().manual_seed(19)
    images = torch.randn(2, 3, 518, 518, generator=rng)
    positions = torch.randint(1369, (2, 10), generator=rng)
    positions[0, -1] = -1
    return images, positions, torch.tensor([401, 3])


def _check_pass(model, inputs, weights, groups):
    images, positions, rows = inputs
    assert all(not m.training for m in model.modules())
    assert all(not p.requires_grad for p in model.parameters())
    reference = SwapFeatures(*weights)
    with torch.no_grad():
        expected, patches = reference(images, positions)
        prefix = reference.model.selector(images, fp32_resize=True)["prefix_tokens"]

    selected, calls = [], []
    model.model.selector.register_forward_hook(lambda _, args, out: selected.append(out))
    model.model.extractor.register_forward_pre_hook(lambda _, args: calls.append(args))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        features, ids = model(images.requires_grad_(), positions, rows)
    assert len(selected) == 1
    assert selected[0]["patch_tokens"].dtype == torch.float32
    assert set(features) == set(ids) == {k for group in groups for k in group}
    for arm in ("O", "G"):
        assert torch.equal(ids[arm], patches[arm])
        assert torch.equal(features[arm], expected[arm])
    for (pixels, prefixes, indices), group in zip(calls, groups, strict=True):
        assert torch.equal(pixels, images.repeat(4, 1, 1, 1))
        assert prefixes.dtype == torch.float32
        assert torch.equal(prefixes, prefix.repeat(4, 1, 1))
        assert torch.equal(indices, torch.cat([ids[k] for k in group]))
    for arm in features:
        assert ids[arm].shape == (2, 72) and ids[arm].dtype == torch.long
        assert ids[arm].device.type == "cpu" and (ids[arm].diff() > 0).all()
        assert features[arm].shape == (2, 10, 16) and features[arm].dtype == torch.float32
        assert features[arm].device.type == "cpu" and not features[arm].requires_grad
    return features, ids


def test_layouts_receive_only_manifest_rows_and_map_to_correct_arms(weights, inputs, monkeypatch):
    names = ("J11", "J23", "J47", "R11", "R23", "R47")
    images, positions, rows = inputs
    # Six distinguishable layouts per row. The layout generator has its own geometry tests.
    layouts = {k: _GRID_IDS + rows[:, None] % 3 - 1 + offset
               for k, offset in zip(names, (-38, -37, -36, 36, 37, 38), strict=True)}
    generate = Mock(return_value=dict(reversed(layouts.items())))
    monkeypatch.setitem(sys.modules, "coverage_layouts", SimpleNamespace(CoverageLayouts=lambda: generate))
    model = CoverageFeatures(*weights)
    groups = (("J11", "O", "R11", "G"), ("J23", "J47", "R23", "R47"))
    features, ids = _check_pass(model, inputs, weights, groups)
    generate.assert_called_once_with(rows)
    assert tuple(features) == tuple(ids) == ("O", "G", *names)
    with torch.no_grad():
        prefix = model.model.selector(images, fp32_resize=True)["prefix_tokens"]
        for arm in names:
            assert torch.equal(ids[arm], layouts[arm])
            sparse = model.model.extractor(images, prefix, layouts[arm], return_sparse=True)
            dense = upsample_grid_nn(layouts[arm], sparse, 37, canonical_ties=True).flatten(1, 2)
            target = dense[torch.arange(len(rows))[:, None], positions.clamp_min(0)]
            torch.testing.assert_close(features[arm], target)


def test_heads_match_individually_loaded_checkpoints(weights, inputs, tmp_path):
    checkpoint, head, device = weights
    paths = {"B": tmp_path / "baseline.pt", "C": tmp_path / "regularized.pt"}
    for arm, peak in (("B", 3), ("C", 12)):
        state = load_state_dict_cpu(head)
        state["sr_refine.2.bias"].view(4, 16)[:, peak] += 8
        save_checkpoint_cpu(state, paths[arm])
    model = CoverageFeatures(*weights, baseline=paths["B"], regularized=paths["C"])
    features, ids = _check_pass(model, inputs, weights, (("B", "O", "C", "G"),))
    assert not torch.equal(ids["B"], ids["C"])
    for arm, path in paths.items():
        with torch.no_grad():
            expected, patches = SwapFeatures(checkpoint, path, device)(*inputs[:2])
        assert not torch.equal(ids[arm], ids["O"])
        assert torch.equal(ids[arm], patches["O"])
        assert torch.equal(features[arm], expected["O"])


@pytest.mark.parametrize("supplied", ["baseline", "regularized"])
def test_reject_partial_head_pair(weights, supplied):
    with pytest.raises(ValueError, match="both"):
        CoverageFeatures(*weights, **{supplied: weights[1]})


def test_reject_misaligned_manifest_rows(weights, inputs):
    model = CoverageFeatures(*weights, baseline=weights[1], regularized=weights[1])
    images, positions, rows = inputs
    for invalid in (rows[:, None], rows[:1], rows.float()):
        with pytest.raises(ValueError, match="manifest rows"):
            model(images, positions, invalid)
