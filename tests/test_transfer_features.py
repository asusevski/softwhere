"""Run paired feature extraction offline with small, seeded DINO-shaped weights."""

import pytest
import torch
from timm.models.vision_transformer import VisionTransformer

import modeling
from device_utils import save_checkpoint_cpu
from modeling import SelectorHead, TokenLearnerSelectorHead
from softwhere_experiment_utils import foveal_maps_at_grid
from transfer_features import TransferFeatures
from utils import upsample_grid_nn


BUDGETS = (16, 72, 128, 136, 219)


def _tiny_transformer(img_size):
    return VisionTransformer(
        img_size=img_size, patch_size=14, embed_dim=16, num_heads=2, depth=1,
        reg_tokens=4, no_embed_class=True, num_classes=0,
    )


@pytest.fixture
def paired(monkeypatch, tmp_path):
    # Replace only the large timm backbones. Exercise real checkpoint loading,
    # both selector heads, prefix sharing, sparse extraction and interpolation.
    def create_model(name, *, img_size, pretrained, **kwargs):
        assert "dinov2" in name and not pretrained
        return _tiny_transformer(img_size)

    monkeypatch.setattr(modeling.timm, "create_model", create_model)
    checkpoint = tmp_path / "lookwhere_dinov2.pt"
    head = tmp_path / "head.pt"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        save_checkpoint_cpu({
            "selector": {
                "backbone": _tiny_transformer(154).state_dict(),
                "head": SelectorHead(16, 16).state_dict(),
            },
            "extractor": _tiny_transformer(518).state_dict(),
        }, checkpoint)
        reference_head = TokenLearnerSelectorHead(16, sr_mode="conv", sr_ratio=4).eval()
        save_checkpoint_cpu(reference_head.state_dict(), head)
        baseline = TransferFeatures(checkpoint, head, torch.device("cpu"))
        images = torch.randn(2, 3, 518, 518)
        model = TransferFeatures(checkpoint, head, torch.device("cpu"), spacing_control=True)
    return baseline, model, reference_head, images


def _descending(scores):
    values = scores.tolist()
    return sorted(range(len(values)), key=values.__getitem__, reverse=True)


def _reference_nms(maps, k):
    """Scalar greedy reference with a set of excluded grid coordinates."""
    quota = (k + len(maps) - 1) // len(maps)
    picked, blocked = [], set()
    for i, scores in enumerate(maps):
        for idx in _descending(scores):
            if len(picked) >= min(k, (i + 1) * quota):
                break
            y, x = divmod(idx, 37)
            if (y, x) not in blocked:
                picked.append(idx)
                blocked.update((y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    if len(picked) < k:
        used = set(picked)
        picked.extend(idx for idx in _descending(maps.amax(0)) if idx not in used)
    return picked[:k]


@pytest.mark.parametrize("task", ["hr", "ade"])
@torch.inference_mode()
def test_paired_features_against_independent_selection_and_dense_extraction(paired, task):
    baseline, model, reference_head, images = paired
    assert all(not module.training for module in model.modules())
    if task == "hr":
        positions = torch.empty(2, 0, dtype=torch.long)
        # Force a tie at every budget boundary for the LookWhere policy.
        for net in (baseline, model):
            net.model.selector.head.w2.weight.zero_()
            net.model.selector.head.w2.bias.zero_()
    else:
        positions = torch.tensor([
            [0, 36, 37, 73, 74, 615, 684, 1332, 1368, 0],
            [137, 459, 1, 35, 1367, 200, 684, 999, 44, 2],
        ])

    selected = model.model.selector(images, fp32_resize=True)
    reference_head(selected["patch_tokens"])
    maps = foveal_maps_at_grid(reference_head, 37)
    look_order = torch.tensor([_descending(row) for row in selected["selector_map"]])

    calls, ids = [], []
    model.model.selector.register_forward_hook(lambda *_: calls.append("selector"))
    model.head.register_forward_hook(lambda *_: calls.append("head"))
    hook = model.model.extractor.register_forward_pre_hook(lambda _, args: ids.append(args[2]))
    actual = model(images, positions, BUDGETS)
    hook.remove()
    assert calls == ["selector", "head"]
    assert len(ids) == len(actual) == 3 * len(BUDGETS)

    original = baseline(images, positions, BUDGETS)
    assert set(original) == {f"{name}_k{k}" for k in BUDGETS for name in ("lookwhere", "softwhere")}
    for key, features in original.items():
        assert torch.equal(actual[key], features)

    for i, k in enumerate(BUDGETS):
        policies = (
            ("lookwhere", look_order[:, :k]),
            ("softwhere", torch.tensor([_reference_nms(row, k) for row in maps])),
            ("lookwhere_nms", torch.tensor([_reference_nms(row[None], k)
                                             for row in selected["selector_map"]])),
        )
        for j, (method, expected_ids) in enumerate(policies):
            assert torch.equal(ids[3 * i + j], expected_ids)
            expected = model.model.extractor(
                images, selected["prefix_tokens"], expected_ids,
                return_only_cls=task == "hr", return_sparse=task == "ade",
            )
            if task == "ade":
                # Preserve policy order inside the extractor. Canonicalize the
                # resulting ID–feature pairs independently for the dense reference.
                sorted_ids, order = expected_ids.sort(dim=1)
                sorted_values = expected[torch.arange(len(images))[:, None], order]
                dense = upsample_grid_nn(sorted_ids, sorted_values.float(), 37, canonical_ties=True)
                expected = dense.flatten(1, 2)[torch.arange(len(images))[:, None], positions]
            output = actual[f"{method}_k{k}"]
            assert output.dtype == torch.float32 and output.device.type == "cpu"
            torch.testing.assert_close(output, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_transfer_promotes_bf16_scores_before_resize_only(paired):
    _, model, _, images = paired
    selector = model.model.selector
    logits, outputs = [], []
    selector.head.register_forward_hook(lambda _, args, result: logits.append(result))
    selector.register_forward_hook(lambda _, args, result: outputs.append(result))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        default = selector(images)
        model(images, torch.empty(len(images), 0, dtype=torch.long), (16,))
    transfer = outputs[-1]

    assert logits[0].dtype == logits[1].dtype == torch.bfloat16
    assert torch.equal(logits[0], logits[1])
    for key in ("prefix_tokens", "patch_tokens"):
        torch.testing.assert_close(transfer[key], default[key], rtol=0, atol=0)

    # Reassemble the MLP's 4x4 subpatches and resize the raw BF16 scores
    # independently. Casting the result of a BF16 resize would lose precision.
    raw = logits[0].reshape(len(images), 11, 11, 4, 4).permute(0, 1, 3, 2, 4)
    raw = raw.reshape(len(images), 1, 44, 44)
    resize = dict(size=(37, 37), mode="bilinear", align_corners=False)
    legacy = torch.nn.functional.interpolate(raw, **resize).flatten(1)
    expected = torch.nn.functional.interpolate(raw.float(), **resize).flatten(1)
    assert not torch.equal(legacy.float(), expected)
    torch.testing.assert_close(default["selector_map"], legacy, rtol=0, atol=0)
    torch.testing.assert_close(transfer["selector_map"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("k", BUDGETS)
def test_sampled_interpolation_matches_dense(k):
    rng = torch.Generator().manual_seed(k)
    ids = torch.stack([torch.randperm(37**2, generator=rng)[:k] for _ in range(3)])
    values = torch.randn(3, k, 16, generator=rng)
    queries = torch.randint(37**2, (3, 10), generator=rng)
    queries[:, :2] = ids[:, :2]
    dense = upsample_grid_nn(ids, values, 37, canonical_ties=True).flatten(1, 2)
    sampled = upsample_grid_nn(ids, values, 37, query_ids=queries, canonical_ties=True)
    assert torch.equal(sampled, dense[torch.arange(3)[:, None], queries])


@pytest.mark.parametrize("task", ["hr", "ade"])
@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "bf16"])
@torch.inference_mode()
def test_joint_transfer_matches_individual_heads(paired, tmp_path, task, amp):
    _, original, reference_head, images = paired
    checkpoint, head = tmp_path / "lookwhere_dinov2.pt", tmp_path / "head.pt"
    budgets = (16, 72, 128)
    methods = ("lookwhere", "softwhere", "lookwhere_nms", "baseline", "regularized")
    if task == "hr":
        images = images[:1]
        positions = torch.empty(1, 0, dtype=torch.long)
    else:
        positions = torch.tensor([[0, 36, 37, 74, 615, 684, 1332, 1368, 0, 0],
                                  [137, 459, 1, 35, 1367, 200, 684, 999, 44, 2]])

    paths, separate = {}, {}
    with torch.random.fork_rng(devices=[]):
        for name, peak in (("baseline", 3), ("regularized", 12)):
            # Distinct peaks make swapping or ignoring the two checkpoints visible.
            state = reference_head.state_dict()
            state["sr_refine.2.bias"] = state["sr_refine.2.bias"].clone()
            state["sr_refine.2.bias"].view(4, 16)[:, peak] += 8
            paths[name] = tmp_path / f"{name}.pt"
            save_checkpoint_cpu(state, paths[name])
            separate[name] = TransferFeatures(checkpoint, paths[name], images.device)
        joint = TransferFeatures(checkpoint, head, images.device, spacing_control=True, **paths)

    assert all(not module.training for module in joint.modules())
    selected, tokens, extraction = [], [], []
    joint.model.selector.register_forward_hook(lambda _, args, out: selected.append(out))
    for module in joint.modules():
        if isinstance(module, TokenLearnerSelectorHead):
            module.register_forward_pre_hook(lambda _, args: tokens.append(args[0]))
    joint.model.extractor.register_forward_pre_hook(lambda _, args: extraction.append(args))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        actual = joint(images, positions, budgets)
        expected = original(images, positions, budgets)
        for name, model in separate.items():
            standalone = model(images, positions, budgets)
            for k in budgets:
                expected[f"{name}_k{k}"] = standalone[f"softwhere_k{k}"]

    assert len(selected) == 1 and len(tokens) == 3
    assert all(t is selected[0]["patch_tokens"] for t in tokens)
    keys = {f"{name}_k{k}": k for k in budgets for name in methods}
    assert list(actual) == list(keys)
    for (key, k), (pixels, prefix, ids) in zip(keys.items(), extraction, strict=True):
        value = actual[key]
        assert pixels is images and prefix is selected[0]["prefix_tokens"]
        assert ids.shape == (len(images), k)
        assert value.device.type == "cpu" and value.dtype == torch.float32
        torch.testing.assert_close(value, expected[key], atol=0, rtol=0)
    assert not torch.equal(actual["baseline_k72"], actual["regularized_k72"])


@pytest.mark.parametrize("kwargs,reason", [
    ({"spacing_control": True, "baseline": "b.pt"}, "both"),
    ({"spacing_control": True, "regularized": "c.pt"}, "both"),
    ({"baseline": "b.pt", "regularized": "c.pt"}, "spacing_control"),
])
def test_joint_transfer_requires_matched_pair_with_spacing_control(tmp_path, kwargs, reason):
    with pytest.raises(ValueError, match=reason):
        TransferFeatures(tmp_path / "weights.pt", tmp_path / "head.pt", torch.device("cpu"), **kwargs)
