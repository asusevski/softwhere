"""ImageNet-1K warm start, progressive sampling and masked optimizer updates."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from lookwhere import imagenet_objective as objective
from lookwhere import lookthere_grpo as grpo


WEIGHTS = Path(__file__).resolve().parents[1] / "personal/proposal/imagenet40/model.safetensors"
CPU = SimpleNamespace(device=torch.device("cpu"), rank=0, world_size=1)


def test_absolute_schedule_boundaries_and_independent_warmups():
    schedule = objective.schedule
    assert [schedule(i)["grid"] for i in (0, 300284, 300285, 433744, 433745, 567204, 567205, 700664)] == [
        0, 0, 6, 6, 18, 18, 37, 37]
    assert schedule(0)["lr_extractor"] == pytest.approx(5e-5 / 70067, abs=1e-15)
    assert schedule(70066)["lr_extractor"] == 5e-5
    assert schedule(300284)["lr_selector"] == 0
    first, last = schedule(300285), schedule(700664)
    assert first["lr_extractor"] < schedule(300284)["lr_extractor"] < 5e-5
    assert first["lr_selector"] == pytest.approx(2e-5 / 40038, abs=1e-15)
    assert schedule(300285 + 40037)["lr_selector"] == 2e-5
    assert (first["temperature"], first["entropy_coeff"]) == (1., 0.5)
    assert (last["temperature"], last["entropy_coeff"]) == (0.3, 0.1)
    assert last["lr_extractor"] == last["lr_selector"] == 1e-6
    for bad in (-1, 700665, 1.5, True):
        with pytest.raises(ValueError):
            schedule(bad)


@pytest.mark.parametrize("levels", [(6,), (6, 18)])
def test_coarse_log_likelihood_entropy_and_nonempty_expansion(levels):
    scores = torch.linspace(-1.2, 0.8, 1369).view(1, 1369).requires_grad_()
    beta = torch.tensor(0.25, requires_grad=True)
    count = sum(g * g for g in levels)
    noise = torch.rand(1, 8, count, generator=torch.Generator().manual_seed(27))
    noise[0, 0, -levels[-1]**2:] = 0.99999
    keep, fallback, logp, entropy = grpo._sample(scores, [beta], 0.7, noise, levels=levels)
    assert fallback[0, 0] and keep.shape == (1, 8, 1369) and keep.any(-1).all()
    expected_logp = expected_entropy = 0
    for g, u in zip(levels, noise.split([g * g for g in levels], -1), strict=True):
        logits = F.adaptive_avg_pool2d(scores.view(1, 1, 37, 37), g).expand(-1, 8, -1, -1)
        if g == 18:
            logits = logits - beta * (1 - F.interpolate(actions, size=18, mode="nearest"))
        dist = torch.distributions.Bernoulli(logits=logits / 0.7)
        actions = (u.view_as(logits) < dist.probs).float()
        if g == levels[-1]:
            empty = ~actions.bool().flatten(2).any(-1)
            assert torch.equal(fallback, empty)
            for b, draw in empty.nonzero().tolist():
                actions[b, draw].view(-1)[logits[b, draw].argmax()] = 1
        expected_logp = expected_logp + dist.log_prob(actions).sum((-1, -2))
        expected_entropy = expected_entropy + dist.entropy()[:, 0].sum((-1, -2))
    idx = torch.arange(37) * levels[-1] // 37
    assert torch.equal(keep, actions[:, :, idx[:, None], idx].flatten(2).bool())
    torch.testing.assert_close(logp, expected_logp)
    torch.testing.assert_close(entropy, expected_entropy / count)
    params = (scores,) if len(levels) == 1 else (scores, beta)
    actual = torch.autograd.grad(logp.sum() + entropy.sum(), params)
    ref = torch.autograd.grad(expected_logp.sum() + expected_entropy.sum() / count, params)
    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.selector = nn.Module()
        self.selector.scores = nn.Parameter(torch.linspace(-2., 0., 1369))
        self.selector.betas = nn.ParameterList([torch.tensor(0.25), torch.tensor(0.25)])
        self.extractor = nn.Module()
        self.extractor.scale = nn.Parameter(torch.tensor(0.1))
        self.extractor.head = nn.Linear(2, 2, bias=False)
        self.extractor.head.weight = nn.Parameter(torch.tensor([[0.2, 1.], [0.1, -1.]]))
        self.draws = 0

    def selector_prefix(self, images):
        assert not self.selector.training and not any(p.requires_grad for p in self.selector.parameters())
        return self.selector.scores[:1].expand_as(images)

    def select_with_grad(self, images):
        assert self.selector.training
        return self.selector.scores[:1].expand_as(images), self.selector.scores.expand(len(images), -1)

    def dense_cls(self, images, prefix):
        assert not prefix.requires_grad
        return torch.stack((images, self.extractor.scale.expand_as(images) * 20), 1)

    def extract_cls(self, images, prefix, ids, mask):
        assert not prefix.requires_grad
        self.draws += 1
        return torch.stack((images, self.extractor.scale * mask.sum(1) / 30), 1)


def _step(model, opts, index, ctx=CPU, n=15, seed=42):
    valid = torch.arange(16) < n
    labels = torch.where(valid, 1, -1)
    return objective.update(model, opts, torch.ones(16), labels, valid, ctx, index, seed)


def test_phase_transition_optimizer_continuity_and_inactive_betas():
    model = _Toy()
    opts = sel, ext = objective.make_optimizers(model)
    initial = deepcopy(model.selector.state_dict())
    stats = _step(model, opts, 300284)
    assert stats.keys() == {"loss", "keep", "selector_norm", "extractor_norm"}
    assert stats["selector_norm"] == 0 and stats["keep"] == 1369 * 15 and not model.draws
    assert not sel.state and ext.param_groups[0]["weight_decay"] == 0.01
    torch.testing.assert_close(initial, model.selector.state_dict(), rtol=0, atol=0)
    scale = model.extractor.scale
    assert scale.grad.item() == pytest.approx(1.)
    assert model.extractor.head.weight.grad.abs().max() > 1
    for i, index in enumerate((300285, 433745, 567205)):
        stats = _step(model, opts, index)
        assert len(stats) == 12 and model.draws == 8 * (i + 1)
        assert all(not v.requires_grad and v.shape == () and torch.isfinite(v) for v in stats.values())
        assert stats["selector_norm"] > 0 and stats["extractor_norm"] > 0
        assert ext.state[scale]["step"] == i + 2
        assert sel.state[model.selector.scores]["step"] == i + 1
        assert all(opt.param_groups[0]["weight_decay"] == 0.02 for opt in opts)
        for j, beta in enumerate(model.selector.betas):
            if j < i:
                assert sel.state[beta]["step"] == i - j and beta.grad.abs() > 0
            else:
                assert beta.grad is None and beta not in sel.state and beta.item() == 0.25


def test_resumed_update_replays_exactly_at_grid_change():
    model = _Toy()
    opts = objective.make_optimizers(model)
    for step in (300284, 300285, 433744):
        _step(model, opts, step)
    restored = _Toy()
    resumed_opts = objective.make_optimizers(restored)
    restored.load_state_dict(model.state_dict())
    for new, old in zip(resumed_opts, opts, strict=True):
        new.load_state_dict(deepcopy(old.state_dict()))
    restored.eval()
    expected = _step(model, opts, 433745)
    actual = _step(restored, resumed_opts, 433745)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    for new, old in zip(resumed_opts, opts, strict=True):
        torch.testing.assert_close(new.state_dict(), old.state_dict(), rtol=0, atol=0)


def test_sampling_streams_vary_by_seed_rank_and_step_without_global_rng(monkeypatch):
    model = _Toy()
    opts = objective.make_optimizers(model)

    def capture(model, opts, images, labels, valid, uniforms, weight, ctx, *, levels, entropy_coeff):
        assert weight == 0.2 and levels == (6,) and uniforms.shape == (16, 8, 36)
        assert uniforms.device.type == "cpu" and uniforms.dtype == torch.float32
        assert 0.1 < entropy_coeff <= 0.5
        return uniforms

    monkeypatch.setattr(grpo, "step", capture)
    ctx = SimpleNamespace(device=CPU.device, rank=0, world_size=4)
    before = torch.random.get_rng_state()
    u = _step(model, opts, 300285, ctx)
    assert torch.equal(u, _step(model, opts, 300285, ctx))
    assert not torch.equal(u, _step(model, opts, 300286, ctx))
    assert not torch.equal(u, _step(model, opts, 300285, ctx, seed=43))
    ctx.rank = 1
    assert not torch.equal(u, _step(model, opts, 300285, ctx))
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("index", [300284, 300285, 433745, 567205])
def test_fully_masked_rank_participates_and_matches_valid_rank(monkeypatch, index):
    # Only rank 0 has valid rows in the last global batch. Replay its collective
    # sums on a rank with no local examples, including metadata and packed grads.
    model, other = _Toy(), _Toy()
    totals = []

    def collect(tensor):
        totals.append(tensor.clone())
        return tensor

    def replay(tensor):
        assert not tensor.any()
        return totals.pop(0)

    for module in (objective, grpo):
        monkeypatch.setattr(module, "all_reduce_sum", collect)
    owner = SimpleNamespace(device=CPU.device, rank=0, world_size=4)
    _step(model, objective.make_optimizers(model), index, owner)
    for module in (objective, grpo):
        monkeypatch.setattr(module, "all_reduce_sum", replay)
    ctx = SimpleNamespace(device=CPU.device, rank=3, world_size=4)
    stats = _step(other, objective.make_optimizers(other), index, ctx, n=0)
    assert not totals and all(value.item() == 0 for value in stats.values())
    torch.testing.assert_close(model.state_dict(), other.state_dict(), atol=0, rtol=0)


def test_rejects_unpinned_file_before_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "base.safetensors"
    with pytest.raises(ValueError, match="Missing"):
        objective.build_model(path)
    path.write_bytes(b"not the verified base")
    monkeypatch.setattr(objective, "load_safetensors", lambda data: pytest.fail("read unverified input"))
    with pytest.raises(ValueError, match="SHA-256"):
        objective.build_model(path)


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="Optional pinned DINOv2-B export absent")
@torch.no_grad()
def test_real_dino_initialization_and_unmasked_dense_equivalence():
    rng = torch.random.get_rng_state()
    model = objective.build_model(WEIGHTS).eval()
    assert torch.equal(torch.random.get_rng_state(), rng)
    s, e = model.selector, model.extractor
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
    assert len(s.model.blocks) == 3 and len(e.model.blocks) == 12
    assert model.betas == (0.25, 0.25) and model.logit_offset == 3.
    assert e.mix_lambda.item() == pytest.approx(0.99)
    assert torch.equal(e.fusion_proj.weight, torch.eye(768))
    assert torch.equal(e.ls.gamma, torch.full((768,), 1e-4))
    assert e.head.weight.shape == (1000, 768) and s.head.w2.weight.shape == (16, 3072)
    with safe_open(WEIGHTS, framework="pt", device="cpu") as source:
        assert set(source.keys()) == set(e.model.state_dict())
        for key, tensor in e.model.state_dict().items():
            assert torch.equal(tensor, source.get_tensor(key)), key
        for key, tensor in s.model.state_dict().items():
            base = source.get_tensor(key)
            if key == "pos_embed":
                grid = base.transpose(1, 2).reshape(1, 768, 37, 37)
                base = F.interpolate(grid, size=11, mode="bicubic", align_corners=False,
                                     antialias=True).flatten(2).transpose(1, 2)
            assert torch.equal(tensor, base), key
    assert s.model.cls_token.data_ptr() != e.model.cls_token.data_ptr()
    images = torch.randn(1, 3, 518, 518, generator=torch.Generator().manual_seed(42))
    prefix = model.selector_prefix(images)
    torch.testing.assert_close(prefix, model.select(images)[0], rtol=0, atol=0)
    dense = model.dense_cls(images, prefix)
    ids = torch.arange(1369).view(1, -1)
    sparse = model.extract_cls(images, prefix, ids, torch.ones_like(ids, dtype=torch.bool))
    torch.testing.assert_close(dense, sparse, atol=5e-5, rtol=1e-4)
