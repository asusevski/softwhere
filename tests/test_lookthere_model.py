"""Offline LookThere policy tests and an optional pinned-weight CPU parity check."""

from pathlib import Path
from types import SimpleNamespace

from einops import rearrange
import pytest
import torch
import torch.nn.functional as F

from lookwhere import lookthere_model as lt


WEIGHTS = Path(__file__).resolve().parents[1] / "personal/proposal/lt36/model.pt"
PARAMS = SimpleNamespace(temperature=0.300007, betas=(0.209487184882164, 0.26333606243133545))


def _oracle(logits, model, seed):
    """Single-row distribution draws, with a local copy of the default CPU RNG."""
    grid = logits.reshape(1, 1, 37, 37)
    with torch.random.fork_rng(devices=[]):
        if seed is not None:
            torch.random.default_generator.manual_seed(seed)
        prev = None
        for i, size in enumerate((6, 18, 37)):
            scores = F.adaptive_avg_pool2d(grid, size).flatten()
            if prev is not None:
                parent = F.interpolate(prev, size=size, mode="nearest").flatten()
                scores -= (1 - parent) * model.betas[i - 1]
            if seed is None:
                keep = scores.gt(0).float()
            else:
                keep = torch.distributions.Bernoulli(logits=scores / model.temperature).sample()
            prev = keep.view(1, 1, size, size)
    fallback = not bool(keep.any())
    if fallback:
        keep[scores.argmax()] = 1
    return (torch.where(keep)[0].tolist(), fallback), scores


def test_policies_match_distribution_draws_and_ignore_batch_order():
    logits = torch.randn(3, 1369, generator=torch.Generator().manual_seed(7))
    rows = [4999, 0, 253]
    rng = torch.get_rng_state()
    outputs = lt.policies(logits, torch.tensor(rows), PARAMS)
    assert tuple(outputs) == ("native0", "native1", "native2", "threshold",
                              "k16", "k72", "k128", "k136", "k219")
    assert torch.equal(rng, torch.get_rng_state())
    for i, row in enumerate(rows):
        solo = lt.policies(logits[i:i + 1], [row], PARAMS)
        assert all(solo[key][0] == values[i] for key, values in outputs.items())
        for seed in range(3):
            expected, _ = _oracle(logits[i], PARAMS, seed * 5000 + row)
            assert outputs[f"native{seed}"][i] == expected
        expected, scores = _oracle(logits[i], PARAMS, None)
        assert outputs["threshold"][i] == expected
        order = sorted(range(1369), key=lambda j: (-float(scores[j]), j))
        for k in (16, 72, 128, 136, 219):
            assert outputs[f"k{k}"][i] == (sorted(order[:k]), False)


def test_threshold_strict_zero_nonempty_fallback_and_ties():
    logits = torch.full((3, 1369), -1000.)
    logits[0, [45, 78]] = -900
    logits[1] = 1000
    logits[2] = 0
    outputs = lt.policies(logits, [3, 4, 5], PARAMS)
    for name in ("native0", "native1", "native2", "threshold"):
        assert outputs[name][0] == ([45], True)
        assert outputs[name][1] == (list(range(1369)), False)
    assert outputs["k16"][0] == ([*range(14), 45, 78], False)
    assert outputs["k219"][1] == (list(range(219)), False)
    zero_beta = SimpleNamespace(temperature=0.3, betas=(0., 0.))
    assert lt.policies(logits[2:], [5], zero_beta)["threshold"][0] == ([0], True)


def test_fixed_k_uses_threshold_parent_penalty_without_hard_exclusion():
    scores = torch.full((37, 37), -5.)
    scores[:14, :14] = 1
    scores[36, 36] = 1.1  # Strongest raw score has a dropped parent.
    _, fine = _oracle(scores, PARAMS, None)
    # Border cells pool across the boundary. Only the 13x13 interior outranks it.
    assert (fine > fine[-1]).sum() == 169
    out = lt.policies(scores.reshape(1, -1), [0], PARAMS)
    assert 1368 in out["threshold"][0][0]
    assert 1368 not in out["k136"][0][0]
    assert 1368 in out["k219"][0][0]


@pytest.mark.parametrize("rows", [[-1], [5000], [False], [0, 1]])
def test_bad_rows(rows):
    with pytest.raises(ValueError, match="row IDs"):
        lt.policies(torch.zeros(1, 1369), rows, PARAMS)


def test_nonfinite_scores():
    with pytest.raises(ValueError, match="Nonfinite"):
        lt.policies(torch.full((1, 1369), torch.nan), [0], PARAMS)


@pytest.mark.parametrize("ids,mask", [
    ([0, 0], [False, False]), ([1, 1], [True, True]), ([6, 3], [True, True]),
    ([0, 2], [False, True]), ([4, 2], [True, False]), ([0, 1369], [True, True]),
])
def test_rejects_invalid_packing(ids, mask):
    with pytest.raises(ValueError, match="ascending"):
        lt._check_packing(torch.empty(1, 3, 518, 518), torch.empty(1, 5, 768),
                          torch.tensor([ids]), torch.tensor([mask]))


def test_unverified_file_never_deserialized(tmp_path, monkeypatch):
    path = tmp_path / "wrong.pt"
    path.write_bytes(b"wrong")
    monkeypatch.setattr(lt, "load_state_dict_cpu", lambda *a, **k: pytest.fail("unverified input"))
    with pytest.raises(ValueError, match="byte count"):
        lt.load_model(path)
    monkeypatch.setattr(lt, "CHECKPOINT_BYTES", 5)
    with pytest.raises(ValueError, match="SHA-256"):
        lt.load_model(path)


def test_strict_state_rejects_missing_wrong_shape_dtype_and_nonfinite():
    net = torch.nn.Linear(2, 3)
    state = net.state_dict()
    with pytest.raises(ValueError, match="state keys"):
        lt._restore(net, {"weight": state["weight"]})
    for bad in (torch.ones(2), torch.ones(3, dtype=torch.float16), torch.full((3,), torch.inf)):
        with pytest.raises(ValueError, match="weight bias"):
            lt._restore(net, state | {"bias": bad})


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="Optional public ImageNet LookThere export absent")
@torch.no_grad()
def test_real_weights_selector_and_unpadded_extractor():
    rng = torch.get_rng_state()
    model = lt.load_model(WEIGHTS)
    assert torch.equal(torch.get_rng_state(), rng)
    assert not model.training and all(p.device.type == "cpu" and not p.requires_grad for p in model.parameters())
    assert model.temperature == PARAMS.temperature and model.betas == PARAMS.betas
    assert model.logit_offset == 3.0
    s, e = model.selector, model.extractor
    assert len(s.model.blocks) == 3 and len(e.model.blocks) == 12
    assert sum(p.numel() for p in model.parameters()) == 112_172_027
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(42))
    observed = {}
    def capture(name):
        def record(module, args, output):
            observed[name] = output
        return record

    hook = s.head.w2.register_forward_hook(capture("tiles"))
    prefix, scores = model.select(images)
    hook.remove()
    assert prefix.shape == (2, 5, 768) and scores.shape == (2, 1369)
    assert prefix.dtype == scores.dtype == torch.float32

    # Independent source-order selector, including the pre-resize subpatch layout.
    low = F.interpolate(images, (154, 154), mode="bilinear", align_corners=False)
    patches = s.model.patch_embed(low) + s.model.pos_embed
    native = torch.cat([s.model.cls_token, s.model.reg_token], 1).repeat(2, 1, 1)
    tokens = s.model.norm(s.model.blocks(torch.cat([native, patches], 1)))
    cells = s.head.w2(F.gelu(s.head.w1(tokens[:, 5:])))
    torch.testing.assert_close(observed["tiles"], cells, rtol=0, atol=0)
    grid = rearrange(cells, "b (h w) (i j) -> b 1 (h i) (w j)", h=11, w=11, i=4, j=4)
    expected = F.interpolate(grid, (37, 37), mode="bilinear", align_corners=False)
    torch.testing.assert_close(prefix, tokens[:, :5], rtol=0, atol=0)
    torch.testing.assert_close(scores, expected.flatten(1) + 3, rtol=0, atol=0)

    selections = lt.policies(scores, [0, 1], model)["native0"]
    assert selections == [_oracle(scores[i], model, i)[0] for i in range(2)]
    capacity = min(1369, max(len(ids) for ids, _ in selections) + 17)
    ids = torch.zeros(2, capacity, dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (kept, _) in enumerate(selections):
        ids[i, :len(kept)] = torch.tensor(kept)
        mask[i, :len(kept)] = True

    def check_attention(block, args, kwargs):
        observed.setdefault("inputs", args[0])
        expected = F.pad(mask, (5, 0), value=True)
        bias = kwargs["attn_mask"]
        assert bias.shape == (2, 1, 1, capacity + 5)
        assert (bias[:, 0, 0][expected] == 0).all()
        assert bias[:, 0, 0][~expected].isneginf().all()

    hooks = [b.register_forward_pre_hook(check_attention, with_kwargs=True) for b in e.model.blocks]
    hooks.append(e.model.norm.register_forward_hook(capture("features")))
    logits = model.classify(images, prefix, ids, mask)
    for hook in hooks:
        hook.remove()
    assert logits.shape == (2, 1000) and torch.isfinite(logits).all()
    # Direct single-image reference with no padding or attention mask.
    spatial = e.model.patch_embed(images) + e.model.pos_embed
    own = torch.cat((e.model.cls_token, e.model.reg_token), 1)
    for i, (kept, _) in enumerate(selections):
        fused = F.linear(tokens[i:i + 1, :5], e.fusion_proj.weight) * e.ls.gamma
        mixed = e.mix_lambda * own + (1 - e.mix_lambda) * fused
        x = torch.cat((mixed, spatial[i:i + 1, kept]), dim=1)
        torch.testing.assert_close(observed["inputs"][i, :len(kept) + 5], x[0])
        assert not observed["inputs"][i, len(kept) + 5:].any()
        reference = e.model.norm(e.model.blocks(x))
        torch.testing.assert_close(observed["features"][i, :len(kept) + 5], reference[0], atol=5e-5, rtol=1e-4)
        expected = F.linear(reference[0, 0], e.head.weight, e.head.bias)
        torch.testing.assert_close(logits[i], expected, atol=5e-5, rtol=1e-4)
        assert logits[i].argmax() == expected.argmax()
