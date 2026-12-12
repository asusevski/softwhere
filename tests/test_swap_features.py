"""Check the patch-location swap with the seeded offline PR7 backbone fixture."""

import pytest
import torch

from ablation_features import AblationFeatures
from swap_features import SwapFeatures
from test_ablation_features import weights  # noqa: F401
from utils import upsample_grid_nn


@torch.no_grad()
def test_swap_matches_f2_and_keeps_recipient_inputs(weights):
    model = SwapFeatures(*weights)
    rng = torch.Generator().manual_seed(42)
    images = torch.randn(4, 3, 518, 518, generator=rng)
    positions = torch.randint(1369, (4, 10), generator=rng)
    positions[1, -1] = -1  # Ignored padding must not change the other recipient.
    reference = AblationFeatures(*weights)
    expected, selections, _ = reference(images, positions, 72, replay=False)
    prefix = reference.model.selector(images, fp32_resize=True)["prefix_tokens"]

    calls = []
    model.model.extractor.register_forward_pre_hook(lambda _, args: calls.append(args))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        features, ids = model(images, positions)

    assert list(features) == list(ids) == ["O", "S", "G"]
    assert torch.equal(ids["O"], selections["fp32/F2"])
    torch.testing.assert_close(features["O"], expected["fp32/F2"])
    assert torch.equal(ids["S"], ids["O"][[1, 0, 3, 2]])
    assert (ids["S"] != ids["O"]).any(dim=1).all()
    rows = [2, 6, 11, 16, 20, 25, 30, 34]
    cols = [2, 6, 10, 14, 18, 22, 26, 30, 34]
    grid = torch.tensor([37 * y + x for y in rows for x in cols])
    assert torch.equal(ids["G"], grid.repeat(4, 1))

    (pixels, prefixes, patches), = calls
    assert torch.equal(pixels, images.repeat(4, 1, 1, 1))
    assert prefixes.dtype == torch.float32
    assert torch.equal(prefixes, prefix.repeat(4, 1, 1))
    assert torch.equal(patches, torch.cat([ids["O"], ids["O"], ids["S"], ids["G"]]))
    for arm in ids:
        assert ids[arm].shape == (4, 72) and ids[arm].dtype == torch.long
        assert ids[arm].device.type == "cpu" and (ids[arm].diff() > 0).all()
        assert features[arm].shape == (4, 10, 16) and features[arm].dtype == torch.float32
        assert features[arm].device.type == "cpu"
        # Reconstruct each arm separately with the original images and positions.
        sparse = reference.model.extractor(images, prefix, ids[arm], return_sparse=True)
        dense = upsample_grid_nn(ids[arm], sparse, 37, canonical_ties=True).flatten(1, 2)
        target = dense[torch.arange(4)[:, None], positions.clamp_min(0)]
        torch.testing.assert_close(features[arm], target)


def test_swap_rejects_incomplete_pairs(weights):
    model = SwapFeatures(*weights)
    with pytest.raises(ValueError, match="even"):
        model(torch.empty(3, 3, 518, 518), torch.empty(3, 10, dtype=torch.long))


@torch.no_grad()
def test_partner_pixels_and_queries_cannot_leak_when_donated_ids_match(weights):
    model = SwapFeatures(*weights)
    # A constant map makes both partners donate the same locations.
    model.head.sr_refine[-1].weight.zero_()
    model.head.sr_refine[-1].bias.zero_()
    rng = torch.Generator().manual_seed(8)
    images = torch.randn(3, 3, 518, 518, generator=rng)
    positions = torch.randint(1369, (3, 10), generator=rng)
    pairs = [0, 1, 0, 2]
    features, ids = model(images[pairs], positions[pairs])
    assert torch.equal(ids["O"], ids["S"])
    assert torch.equal(features["O"], features["S"])
    assert torch.equal(features["S"][0], features["S"][2])
    assert not torch.equal(features["S"][1], features["S"][3])
