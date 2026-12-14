"""Offline CPU checks of selection, precision replay and frozen controls."""

import pytest
import torch
from timm.models.vision_transformer import VisionTransformer

import modeling
from ablation_features import AblationFeatures, _select
from device_utils import save_checkpoint_cpu
from modeling import SelectorHead, TokenLearnerSelectorHead
from patch_selection import select_per_map_nms_batched
from softwhere_experiment_utils import foveal_maps_at_grid
from utils import upsample_grid_nn


ARMS = ("L1", "L2", "A1", "A2", "F1", "F2", "U1_11", "U2_11",
        "U1_23", "U2_23", "U1_47", "U2_47")


def _reference(maps, budget, distance):
    """Scan ranked IDs in Python, testing eligibility before each pick."""
    blocked, picked, ties = set(), [], 0
    quota = (budget + 3) // 4
    for row in maps.tolist():
        order = sorted(range(len(row)), key=row.__getitem__, reverse=True)
        for _ in range(min(quota, budget - len(picked))):
            eligible = (idx for idx in order if idx not in blocked)
            idx, second = next(eligible), next(eligible)
            ties += row[idx] == row[second]
            picked.append(idx)
            y, x = divmod(idx, 37)
            radius = distance - 1
            blocked.update(r * 37 + c
                           for r in range(max(y - radius, 0), min(y + distance, 37))
                           for c in range(max(x - radius, 0), min(x + distance, 37)))
    return sorted(picked), ties


@pytest.mark.parametrize("budget", [16, 72, 128])
def test_batched_selection_matches_scalar_with_ties(budget):
    rng = torch.Generator().manual_seed(17)
    maps = torch.randint(0, 500, (4, 4, 1369), generator=rng).float()
    maps[0].zero_()
    maps[1] = torch.arange(1369).float()
    maps[2, 0, :2] = 1000  # Adjacent tied winners count before suppression.
    ids, ties = _select(maps, budget)
    assert ties[0, 0] == ties[1, 0] == budget
    assert ties[0, 1] == ties[1, 1] == 0
    for i, distance in enumerate((1, 2)):
        for b, scores in enumerate(maps):
            expected, count = _reference(scores, budget, distance)
            assert ids[i, b].tolist() == expected
            assert ties[i, b] == count


@pytest.fixture
def weights(tmp_path, monkeypatch):
    def tiny(name, *, img_size, **kwargs):
        return VisionTransformer(img_size=img_size, patch_size=14, embed_dim=16, num_heads=2,
                                 depth=1, reg_tokens=4, no_embed_class=True, num_classes=0)

    monkeypatch.setattr(modeling.timm, "create_model", tiny)
    checkpoint, head = tmp_path / "lookwhere_dinov2.pt", tmp_path / "head.pt"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        save_checkpoint_cpu({
            "selector": {"backbone": tiny("", img_size=154).state_dict(),
                         "head": SelectorHead(16, 16).state_dict()},
            "extractor": tiny("", img_size=518).state_dict(),
        }, checkpoint)
        save_checkpoint_cpu(TokenLearnerSelectorHead(16, sr_mode="conv", sr_ratio=4).state_dict(), head)
    return checkpoint, head, torch.device("cpu")


def test_untrained_heads_are_seeded_without_changing_cpu_rng(weights):
    with torch.random.fork_rng(devices=[]):
        for rank in (0, 1):
            torch.random.default_generator.manual_seed(42 + rank)
            before = torch.get_rng_state()
            model = AblationFeatures(*weights)
            assert torch.equal(torch.get_rng_state(), before)
            assert all(not m.training for m in model.modules())
            for seed, control in zip((11, 23, 47), model.untrained, strict=True):
                torch.random.default_generator.manual_seed(seed)
                expected = TokenLearnerSelectorHead(16, sr_mode="conv", sr_ratio=4)
                torch.testing.assert_close(control.state_dict(), expected.state_dict(), rtol=0, atol=0)


@torch.no_grad()
def test_all_arms_replay_with_primary_prefix_and_sorted_ids(weights):
    model = AblationFeatures(*weights)
    rng = torch.Generator().manual_seed(4)
    images = torch.randn(2, 3, 518, 518, generator=rng)
    positions = torch.randint(1369, (2, 10), generator=rng)
    selector_calls, extractor_calls = [], []
    model.model.selector.register_forward_hook(
        lambda _, args, output: selector_calls.append((torch.is_autocast_enabled("cpu"), output))
    )
    hook = model.model.extractor.register_forward_pre_hook(
        lambda _, args: extractor_calls.append((torch.is_autocast_enabled("cpu"), args))
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        features, ids, ties = model(images, positions, 16)
    hook.remove()
    assert [enabled for enabled, _ in selector_calls] == [False, True]
    expected_keys = [f"{precision}/{arm}" for precision in ("fp32", "bf16") for arm in ARMS]
    assert list(features) == list(ids) == list(ties) == expected_keys
    prefix = selector_calls[0][1]["prefix_tokens"]
    assert prefix.dtype == torch.float32
    assert not torch.equal(prefix, selector_calls[1][1]["prefix_tokens"])
    assert all(not enabled for enabled, _ in extractor_calls)
    assert torch.equal(torch.cat([args[1] for _, args in extractor_calls]), prefix.repeat(24, 1, 1))
    assert torch.equal(torch.cat([args[2] for _, args in extractor_calls]), torch.cat(list(ids.values())))
    for key in expected_keys:
        assert features[key].shape == (2, 10, 16) and features[key].dtype == torch.float32
        assert ids[key].shape == (2, 16) and ids[key].dtype == torch.long
        assert ties[key].shape == (2,) and ties[key].dtype == torch.long
        assert (ids[key].diff() > 0).all()
        assert all(t[key].device.type == "cpu" for t in (features, ids, ties))

    primary = model(images, positions, 16, replay=False)
    assert len(selector_calls) == 3 and not selector_calls[-1][0]
    for single, both in zip(primary, (features, ids, ties), strict=True):
        assert list(single) == expected_keys[:12]
        for key in single:
            assert torch.equal(single[key], both[key])

    # Independently recreate every primary policy using the original NMS routine.
    mlp = selector_calls[0][1]["selector_map"]
    trained = foveal_maps_at_grid(model.head, 37)
    maps = [mlp[:, None], trained.amax(1, keepdim=True), trained]
    maps.extend(foveal_maps_at_grid(h, 37) for h in model.untrained)
    for arm, scores in zip(ARMS, [m for m in maps for _ in (1, 2)], strict=True):
        expected_ids = select_per_map_nms_batched(scores, 16, 37, int(arm[1])).sort(1).values
        assert torch.equal(ids[f"fp32/{arm}"], expected_ids)
    sparse = model.model.extractor(images, prefix, ids["bf16/U2_47"], return_sparse=True)
    expected = upsample_grid_nn(ids["bf16/U2_47"], sparse, 37, query_ids=positions, canonical_ties=True)
    torch.testing.assert_close(features["bf16/U2_47"], expected)
