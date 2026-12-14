"""Small CPU reference for the LookThere continuation, including update order."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from lookwhere import lookthere_grpo as grpo, lookthere_model as lt


CPU = SimpleNamespace(rank=0, world_size=1, device=torch.device("cpu"))
WEIGHTS = Path(__file__).resolve().parents[1] / "personal/proposal/lt36/model.pt"


def _random(batch):
    return torch.rand(batch, 8, 1729, generator=torch.Generator().manual_seed(42))


def _reference(logits, betas, uniforms):
    """One draw at a time using native pooling and Bernoulli distributions."""
    grid = logits.view(-1, 1, 37, 37)
    choices, forced, logps = [], [], []
    for draw, noise in enumerate(uniforms.unbind(1)):
        logp = entropy = 0
        for level, (size, u) in enumerate(zip((6, 18, 37), noise.split((36, 324, 1369), 1))):
            scores = F.adaptive_avg_pool2d(grid, size).flatten(1)
            if level:
                parent = F.interpolate(mask, size=size, mode="nearest").flatten(1)
                scores = scores - betas[level - 1].clamp(0, 5) * (1 - parent)
            dist = torch.distributions.Bernoulli(logits=scores / 0.300007)
            actions = (u < dist.probs).float()
            if size == 37:
                empty = actions.sum(1) == 0
                actions[empty, scores[empty].argmax(1)] = 1
                choices.append(actions.bool())
                forced.append(empty)
            mask = actions.view(-1, 1, size, size)
            logp = logp + dist.log_prob(actions).sum(1)
            if draw == 0:
                entropy = entropy + dist.entropy().sum(1)
        logps.append(logp)
        if draw == 0:
            first_entropy = entropy / 1729
    return torch.stack(choices, 1), torch.stack(forced, 1), torch.stack(logps, 1), first_entropy


def test_joint_likelihood_and_entropy_gradients_include_betas_and_forced_action():
    logits = torch.randn(2, 1369, generator=torch.Generator().manual_seed(9)).clamp(-2, 2).requires_grad_()
    betas = [torch.tensor(v, requires_grad=True) for v in (0.23, 0.41)]
    uniforms = _random(2)
    uniforms[0, 0].fill_(0.99999)
    actual = grpo._sample(logits, betas, 0.300007, uniforms)
    expected = _reference(logits, betas, uniforms)
    assert actual[1][0, 0] and actual[0][0, 0].sum() == 1
    torch.testing.assert_close(actual, expected)
    for result, reference in zip(actual[2:], expected[2:]):
        grads = torch.autograd.grad(result.sum(), (logits, *betas), retain_graph=True)
        target = torch.autograd.grad(reference.sum(), (logits, *betas), retain_graph=True)
        assert all(g.abs().sum() > 0 for g in target)
        torch.testing.assert_close(grads, target, atol=1e-5, rtol=1e-5)


def test_group_sample_std_ties_and_floor():
    rewards = torch.arange(8) * torch.tensor([[0.], [0.001], [1.]]) + 0.7
    advantages, std = grpo._advantages(rewards)
    assert std[0] == 0 and 0 < std[1] < 0.01 < std[2]
    torch.testing.assert_close(std, rewards.std(1, correction=1))
    expected = (rewards.double() - rewards.double().mean(1, keepdim=True)) / std[:, None].clamp_min(0.01)
    torch.testing.assert_close(advantages, expected.float())


def test_global_tail_packing_and_gradient_mean_before_clipping(monkeypatch):
    ctx = SimpleNamespace(rank=3, world_size=4, device=CPU.device)
    lengths = torch.tensor([1, 256, 257, 512, 513, 1369, 10, 5])
    keep = (torch.arange(1369) >= 1369 - lengths[:, None]).repeat(16, 1, 1)
    keep[13:] = True  # Padding must have no effect on bucket sizes or gradients.
    remote = torch.zeros(4, 9)
    remote[:3, 0] = 16
    remote[1, -1] = 300
    monkeypatch.setattr(grpo, "all_reduce_sum", lambda x: x + remote)
    ids, real, caps, total = grpo._pack(keep, torch.arange(16) < 13, ctx)
    assert total == 61 and caps == [256, 256, 512, 512, 1369, 1369, 256, 512]
    for i, n in enumerate(lengths.tolist()):
        assert real[i, :13, :n].all() and not real[i, :13, n:].any()
        assert torch.equal(ids[i, 0, :n], torch.arange(1369 - n, 1369))
    assert not ids[~real].any() and (real[:, 13:].sum(-1) == 1).all()

    p, q = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(()))
    p.grad, q.grad = torch.tensor([39.]), torch.tensor(52.)
    monkeypatch.setattr(grpo, "all_reduce_sum", lambda x: x + torch.tensor([144., 192.]))
    assert grpo._reduce([p, q], total, 0.5) == 5
    torch.testing.assert_close(p.grad, torch.tensor([0.3]))
    torch.testing.assert_close(q.grad, torch.tensor(0.4))


class _Toy(nn.Module):
    """A head that switches from wrong to right on the first AdamW step."""
    temperature = 0.300007

    def __init__(self):
        super().__init__()
        self.selector = nn.Module()
        self.selector.scores = nn.Parameter(torch.linspace(-1.3, -0.1, 1369))
        self.selector.betas = nn.ParameterList([torch.tensor(0.2), torch.tensor(0.3)])
        self.extractor = nn.Module()
        self.extractor.scale = nn.Parameter(torch.zeros(()))
        self.extractor.head = nn.Linear(2, 2)
        self.extractor.head.weight = nn.Parameter(torch.tensor([[0., 1.], [0., -1.]]))
        self.extractor.head.bias = nn.Parameter(torch.tensor([-1e-5, 0.]))
        self.forwards = []

    def select_with_grad(self, images):
        logits = self.selector.scores.expand(len(images), -1)
        return logits[:, :1], logits

    def extract_cls(self, images, prefix, ids, mask):
        assert not prefix.requires_grad
        self.forwards.append(torch.is_grad_enabled())
        return torch.stack((images, self.extractor.scale * mask.sum(1)), 1)


def test_joint_step_uses_old_ce_updated_gate_and_detached_rewards():
    model = _Toy()
    reference = deepcopy(model.selector)
    opts = grpo.optimizers(model)
    assert [(g["lr"], g["weight_decay"]) for opt in opts for g in opt.param_groups] == [
        (2e-5, 0.02), (5e-5, 0.02)]
    noise = _random(3)
    lengths = torch.stack([torch.arange(1, 9) * 16, torch.full((8,), 16), torch.full((8,), 1369)])
    noise[:, :, 360:] = (torch.arange(1369) >= lengths[:, :, None]).float() * 0.99999
    seen = []
    head = model.extractor.head
    head.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach().clone()))
    stats = grpo.step(model, opts, torch.full((3,), 10.), torch.tensor([0, 0, -1]),
                      torch.tensor([True, True, False]), noise, 0.5, CPU)
    assert model.forwards == [True] + [False] * 7
    assert torch.equal(seen[0], seen[1]) and not seen[1][:, 1].any()
    assert seen[2][:, 1].min() > 0
    assert model.extractor.scale.grad.item() == pytest.approx(-1.)
    assert head.weight.grad[0, 0].item() == pytest.approx(-5.000025)  # Head isn't clipped.

    # Reconstruct the reward from the old CE and the seven updated predictions.
    k = lengths[:2].float()
    with torch.no_grad():
        features = torch.stack((torch.full_like(k, 10.), k * model.extractor.scale), -1)
        losses = -F.linear(features, head.weight, head.bias).log_softmax(-1)[:, :, 0]
        losses[:, 0] = F.softplus(torch.tensor(1e-5))
        rewards = -losses + 0.5 * (1 - (k / 1369 - 0.1).abs() / 0.9)
        std = rewards.std(1, correction=1)
        adv = (rewards.double() - rewards.double().mean(1, keepdim=True)).float() / std[:, None].clamp_min(0.01)

    _, _, logp, entropy = _reference(reference.scores.expand(2, -1), reference.betas, noise[:2])
    (-(logp * adv).mean() - 0.2 * entropy.mean()).backward()
    norm = nn.utils.clip_grad_norm_(reference.parameters(), 0.5)
    assert norm > 0.5
    for param, target in zip(model.selector.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, target.grad)

    expected = dict(loss=losses[:, 0].mean(), reward=rewards.mean(), gate=1., keep=k.mean(),
                    entropy=entropy.mean(), ties=0., floored=0.5, adv_abs=adv.abs().mean(),
                    selector_norm=norm, extractor_norm=32 * torch.sigmoid(torch.tensor(1e-5)),
                    fallback=0., capacity=256.)
    assert stats.keys() == expected.keys()
    for key, value in stats.items():
        assert value.shape == () and not value.requires_grad and value.device == CPU.device
        torch.testing.assert_close(value, 2 * torch.as_tensor(expected[key]))


def test_standalone_policies_match_joint_draws_and_refresh_trained_betas(monkeypatch):
    model = SimpleNamespace(temperature=0.300007, selector=SimpleNamespace(betas=torch.tensor([0.3, 0.5])))
    lt._LookThere.refresh_betas(model)
    scores = torch.randn(2, 1369, generator=torch.Generator().manual_seed(13))
    rows = [4999, 0]
    all_policies = lt.policies(scores, rows, model)
    cascade, calls = lt._cascade, []

    def record(levels, model, generator, **kwargs):
        calls.append(generator is not None)
        return cascade(levels, model, generator, **kwargs)

    monkeypatch.setattr(lt, "_cascade", record)
    for name in ("native0", "native1", "native2", "k128", "k136"):
        calls.clear()
        assert lt.policies(scores, rows, model, (name,)) == {name: all_policies[name]}
        assert calls == [name.startswith("native")] * len(rows)
    model.selector.betas = torch.tensor([-1., 6.])
    lt._LookThere.refresh_betas(model)
    assert model.betas == (0., 5.)


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="Optional public LookThere export absent")
def test_real_online_update_changes_both_networks():
    model = lt.load_model(WEIGHTS).requires_grad_(True).train()
    opts = grpo.optimizers(model)
    params = [model.selector.head.w2.weight, model.selector.model.patch_embed.proj.bias,
              *model.selector.betas, model.extractor.model.patch_embed.proj.bias,
              model.extractor.mix_lambda, model.extractor.head.bias]
    before = [p.detach().clone() for p in params]
    images = torch.randn(1, 3, 518, 518, generator=torch.Generator().manual_seed(7))
    stats = grpo.step(model, opts, images, torch.tensor([42]), torch.tensor([True]), _random(1), 0.2, CPU)
    assert all(torch.isfinite(v) for v in stats.values())
    assert all(not torch.equal(p, old) for p, old in zip(params, before, strict=True))
    assert stats["selector_norm"] > 0 and stats["extractor_norm"] > 0
    model.refresh_betas()
    assert model.betas == tuple(p.detach().item() for p in model.selector.betas)
