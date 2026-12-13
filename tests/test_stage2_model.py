"""Offline Stage 2 checks using real selector and extractor paths with a tiny ViT."""

import pytest
import torch
import torch.nn.functional as F

from modeling import TokenLearnerSelectorHead
from patch_selection import select_per_map_nms_batched
from stage2_model import Stage2Model, _keep_gate
from test_ablation_features import weights  # noqa: F401


@pytest.fixture
def model(weights):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        return Stage2Model(*weights, num_classes=10)


def test_raw_logits_preserve_head_default_and_cache(model):
    tokens = torch.randn(2, 121, 16, generator=torch.Generator().manual_seed(5))
    head = model.head
    _, low = head.tl(tokens, return_attn=True)
    raw = F.pixel_shuffle(head.sr_refine(low), 4)
    expected = F.softplus(raw) + 1e-6
    assert torch.equal(head(tokens), expected.amax(1, keepdim=True))
    assert torch.equal(head._last_attn_sr, expected)
    assert torch.equal(head(tokens, return_sr_logits=True), raw)
    assert head._last_attn_sr is None
    with pytest.raises(ValueError, match="SR"):
        TokenLearnerSelectorHead(16)(tokens, return_sr_logits=True)


@pytest.mark.parametrize("resolution", [6, 18, 37])
def test_logit_pooling_matches_forward_and_backward(model, resolution):
    rng = torch.Generator().manual_seed(67)
    tokens = torch.randn(2, 121, 16, generator=rng, requires_grad=True)
    raw = model.head(tokens, return_sr_logits=True)
    assert raw.shape == (2, 4, 44, 44)
    resize = dict(size=(37, 37), mode="bilinear", align_corners=False)
    logits = F.interpolate(raw, **resize)
    if resolution != 37:
        logits = F.interpolate(F.adaptive_avg_pool2d(logits, resolution), **resize)
    expected = (F.softplus(logits) + 1e-6).flatten(2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model.maps(tokens, resolution)
    assert actual.shape == (2, 4, 1369) and actual.dtype == torch.float32
    if resolution == 37:
        assert torch.equal(actual, expected)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    direction = torch.randn(actual.shape, generator=rng)
    reference, = torch.autograd.grad(expected, tokens, direction)
    gradient, = torch.autograd.grad(actual, tokens, direction)
    assert gradient.abs().sum() > 0
    torch.testing.assert_close(gradient, reference, rtol=1e-4, atol=1e-6)


def test_gate_uses_detached_weakest_score_and_only_gathered_sites():
    scores = torch.tensor([[0.1, 0.5, 0.9, 0.2]], requires_grad=True)
    ids = torch.tensor([[3, 0, 2]])  # Weakest is in the middle, strongest last.
    for order in (ids, ids.flip(1), ids.roll(1, 1)):
        gate = _keep_gate(scores, order)
        assert gate.shape == (1, 3, 1) and torch.equal(gate, torch.ones_like(gate))
        grad, = torch.autograd.grad(gate.sum(), scores)
        soft = torch.sigmoid((scores.detach() - 0.1) / 0.25)
        expected = 4 * soft * (1 - soft)
        expected[:, 1] = 0
        torch.testing.assert_close(grad, expected)


@pytest.mark.parametrize("resolution", [6, 18, 37])
def test_classification_alone_updates_head_and_extractor(model, resolution):
    model.eval().train()
    assert all(not m.training for m in model.selector.modules())
    assert all(not p.requires_grad for p in model.selector.parameters())
    assert model.head.training and model.extractor.training and model.classifier.training
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(13))
    selected, extracted, precision = [], [], []
    for part in (model.selector.head, model.head.sr_refine, model.extractor, model.classifier):
        part.register_forward_pre_hook(lambda *_: precision.append(torch.is_autocast_enabled("cpu")))
    model.selector.register_forward_hook(lambda _, args, out: selected.append(out))
    model.extractor.register_forward_pre_hook(
        lambda _, args, kw: extracted.append((args, kw)), with_kwargs=True,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, kl = model(images, resolution)
        assert extracted[0][1]["return_only_cls"] is True
        assert logits.shape == (2, 10)
        ce = F.cross_entropy(logits, torch.tensor([1, 7]))
    assert precision == [False, False, True, True]
    assert kl.ndim == 0 and kl.dtype == torch.float32
    assert kl.requires_grad and torch.isfinite(kl)
    ce.backward()  # KL would mask a broken straight-through path.
    assert all(p.grad is None for p in model.selector.parameters())
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for module in (model.head.tl, model.head.sr_refine, model.extractor, model.classifier):
        assert sum(p.grad.abs().sum() for p in module.parameters() if p.requires_grad) > 0
    assert len(selected) == len(extracted) == 1
    (_, prefix, ids), kwargs = extracted[0]
    assert prefix is selected[0]["prefix_tokens"] and ids.shape == (2, 72)
    assert torch.equal(kwargs["keep_gate"], torch.ones(2, 72, 1))
    with torch.no_grad():
        maps = model.maps(selected[0]["patch_tokens"], resolution)
        assert torch.equal(ids, select_per_map_nms_batched(maps, 72, 37, min_dist=2))
        target = selected[0]["selector_map"].softmax(-1)
        expected = (target * (target.log() - maps.amax(1).log_softmax(-1))).sum(1).mean()
        torch.testing.assert_close(kl, expected)


@torch.no_grad()
def test_tied_scores_select_unique_spaced_ids_on_final_grid(model):
    model.eval()
    model.head.sr_refine[-1].weight.zero_()
    model.head.sr_refine[-1].bias.zero_()
    picked = []
    model.extractor.register_forward_pre_hook(lambda _, args: picked.append(args[2]))
    for resolution in (6, 18, 37):
        model(torch.zeros(1, 3, 518, 518), resolution)
    # All sites tied. Greedy row-major picks start every other column and row.
    expected = [y * 37 + x for y in range(0, 37, 2) for x in range(0, 37, 2)][:72]
    assert len(picked) == 3 and all(ids.tolist() == [expected] for ids in picked)


def test_invalid_resolution_budget_and_nonfinite_scores(model, weights):
    with pytest.raises(ValueError, match="resolution"):
        model.maps(torch.zeros(1, 121, 16), 12)
    for k in (0, 1370):
        with pytest.raises(ValueError, match="k"):
            Stage2Model(*weights, num_classes=10, k=k)
    with torch.no_grad():
        model.head.sr_refine[-1].bias.fill_(torch.nan)
        with pytest.raises(ValueError, match="finite"):
            model(torch.zeros(1, 3, 518, 518), 37)
