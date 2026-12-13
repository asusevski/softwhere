"""Offline epoch-two replay parity with PR12's classifier and ADE paths."""

from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

import stage2_probe as probe
from stage2_recall import _selections
from test_ablation_features import weights  # noqa: F401
from test_stage2_model import model  # noqa: F401


@pytest.mark.parametrize("batch,amp", [(1, False), (3, True)])
def test_paired_matches_two_original_forwards(model, monkeypatch, batch, amp):
    model.eval()
    images = torch.randn(batch, 3, 518, 518, generator=torch.Generator().manual_seed(91))
    if amp:
        images[-1] = images[0]  # Padded validation row.
        monkeypatch.setattr(probe, "amp_autocast", lambda d: torch.autocast(d.type, dtype=torch.bfloat16))

    # Independent Stage2Model passes provide the original IDs, gates and class logits.
    calls = []
    model.extractor.register_forward_pre_hook(
        lambda _, args, kw: calls.append((args, kw, torch.is_autocast_enabled("cpu"))), with_kwargs=True,
    )
    with torch.no_grad():
        with probe.amp_autocast(images.device):
            reference = [model(images, r) for r in (18, 37)]
        ade_ids, control = _selections(model, images, model.k)

    selected, tokens, logits = [], [], []
    model.selector.register_forward_hook(lambda _, args, out: selected.append(out))
    model.head.register_forward_pre_hook(lambda _, args: tokens.append(args[0]))
    model.classifier.register_forward_hook(lambda _, args, out: logits.append(out.float()))
    result = probe.paired_forward(model, images, classify=True)
    assert len(selected) == 1 and len(tokens) == 2 and len(calls) == 4
    assert all(t is selected[0]["patch_tokens"] for t in tokens)
    assert set(result) == {"ids18", "ids37", "kl18", "kl37", "pred18", "pred37", "nms"}
    assert result["nms"].tolist() == control and result["ids37"].tolist() == ade_ids
    for key, tensor in result.items():
        assert tensor.device.type == "cpu" and not tensor.requires_grad
        assert tensor.dtype == (torch.float32 if key.startswith("kl") else torch.long)
        assert tensor.shape == ((batch, 72) if key.startswith("ids") or key == "nms" else (batch,))
        # Results must not retain a view into any token, map or full-logit storage.
        assert tensor.untyped_storage().nbytes() == tensor.nbytes

    for i, r in enumerate((18, 37)):
        original, kwargs, _ = calls[i]
        (pixels, prefix, ids), options, autocast = calls[i + 2]
        assert autocast == amp and options["return_only_cls"]
        assert pixels is images and prefix is selected[0]["prefix_tokens"]
        assert torch.equal(original[1], prefix) and torch.equal(original[2], ids)
        assert torch.equal(result[f"ids{r}"], ids)
        assert torch.equal(options["keep_gate"], kwargs["keep_gate"])
        expected_logits, batch_kl = reference[i]
        assert torch.equal(logits[i], expected_logits)
        assert torch.equal(result[f"pred{r}"], expected_logits.argmax(-1))
        torch.testing.assert_close(result[f"kl{r}"].mean(), batch_kl)
        with torch.no_grad():
            target = selected[0]["selector_map"].softmax(-1)
            scores = model.maps(selected[0]["patch_tokens"], r).amax(1).log_softmax(-1)
            expected = torch.stack([F.kl_div(s, p, reduction="sum") for s, p in zip(scores, target)])
        torch.testing.assert_close(result[f"kl{r}"], expected, rtol=0, atol=0)


@torch.no_grad()
def test_ade_skips_extractor_and_resolves_ties(model):
    model.eval()
    model.k = 16
    for layer in (model.selector.head.w2, model.head.sr_refine[-1]):
        layer.weight.zero_()
        layer.bias.zero_()
    model.extractor.register_forward_pre_hook(lambda *_: pytest.fail("ADE ran extractor"))
    model.classifier.register_forward_pre_hook(lambda *_: pytest.fail("ADE ran classifier"))
    result = probe.paired_forward(model, torch.zeros(1, 3, 518, 518), classify=False)
    assert set(result) == {"ids18", "ids37", "kl18", "kl37", "nms"}
    for key in ("ids18", "ids37", "nms"):
        assert result[key].tolist() == [list(range(0, 32, 2))]
    for key in ("kl18", "kl37"):
        torch.testing.assert_close(result[key], torch.zeros(1))


@pytest.mark.parametrize("source", ["teacher", "student", "classifier"])
@torch.no_grad()
def test_reject_nonfinite_even_if_hidden_by_max(model, source, monkeypatch):
    model.eval()
    if source == "teacher":
        model.selector.head.w2.bias[0] = torch.inf
    elif source == "student":
        original = model.maps

        def bad_map(tokens, resolution):
            maps = original(tokens, resolution)
            if resolution == 37:
                maps[:, 0, 0] = -torch.inf
            return maps

        monkeypatch.setattr(model, "maps", bad_map)
    else:
        model.classifier.bias[0] = -torch.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        probe.paired_forward(model, torch.zeros(1, 3, 518, 518), classify=source == "classifier")


def test_reject_training_or_empty_batch(model):
    images = torch.zeros(1, 3, 518, 518)
    with pytest.raises(ValueError, match="eval"):
        probe.paired_forward(model.train(), images, classify=True)
    with pytest.raises(ValueError, match="batch"):
        probe.paired_forward(model.eval(), images[:0], classify=False)


@pytest.mark.parametrize("classify", [False, True], ids=["ade", "imagenette"])
def test_transport_scopes_preserve_exact_replay(model, monkeypatch, classify):
    model.eval()
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(43))
    monkeypatch.setattr(probe, "amp_autocast", lambda d: torch.autocast(d.type, dtype=torch.bfloat16))
    expected = probe.paired_forward(model, images, classify=classify)
    events = []

    @contextmanager
    def scope(name):
        events.append(name)
        try:
            yield
        finally:
            events.append("end")

    for name in ("selector", "head", "extractor", "classifier"):
        getattr(model, name).register_forward_pre_hook(lambda _, args, name=name: events.append(name))
    actual = probe.paired_forward(model, images, classify=classify, scope=scope)
    sequence = ["transport_selector", "selector", "head", "head", "end", "transport_nms", "end"]
    if classify:
        for resolution in (18, 37):
            sequence.extend([f"transport_extractor{resolution}", "extractor", "classifier", "end"])
    assert events == sequence
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
