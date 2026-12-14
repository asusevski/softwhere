"""Training controls for the LookThere continuation, including the frozen groups."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from lookwhere import lookthere_grpo as grpo, lookthere_model as lt


CPU = SimpleNamespace(rank=0, world_size=1, device=torch.device("cpu"))
WEIGHTS = Path(__file__).resolve().parents[1] / "personal/proposal/lt36/model.pt"
ACTIVE = {"b": {"selector"}, "c": {"selector", "trunk"}, "d": {"trunk", "head"},
          "e": {"selector", "trunk", "head"}}


def _component(name):
    if name.startswith("selector."):
        return "selector"
    return "head" if name.startswith("extractor.head.") else "trunk"


def _digests(model):
    hashes = {part: hashlib.sha256() for part in ACTIVE["e"]}
    for name, tensor in model.state_dict().items():
        hashes[_component(name)].update(tensor.contiguous().numpy())
    return {part: h.digest() for part, h in hashes.items()}


def _noise(batch):
    return torch.rand(batch, 8, 1729, generator=torch.Generator().manual_seed(42))


class _Toy(nn.Module):
    """Both trunk and head updates can individually flip the first image's gate."""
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
        self.forwards.append(torch.is_grad_enabled())
        scores = self.selector.scores.expand(len(images), -1)
        return scores[:, :1], scores

    def extract_cls(self, images, prefix, ids, mask):
        assert not prefix.requires_grad
        self.forwards.append(torch.is_grad_enabled())
        return torch.stack((torch.full_like(images, 10.), images + self.extractor.scale * mask.sum(1)), 1)


def _update(model, opts, **kwargs):
    # Two valid images, 16 to 128 sites across draws. Mask the largest row.
    noise = _noise(3)
    lengths = 16 * torch.arange(1, 9)
    noise[:2, :, 360:] = (torch.arange(1369) >= lengths[:, None]).float() * 0.99999
    noise[2, :, 360:] = 0
    return grpo.step(model, opts, torch.tensor([0., 0.5, -10.]), torch.tensor([0, 0, -1]),
                     torch.tensor([True, True, False]), noise, 0.2, CPU, **kwargs)


@pytest.mark.parametrize("arm", ACTIVE)
def test_control_updates_and_eight_draw_rewards(arm, monkeypatch):
    model = _Toy().requires_grad_(False).eval()
    before = _digests(model)
    opts = grpo.optimizers(model, arm=arm)
    active = ACTIVE[arm]
    selector, trunk, head = ("selector" in active, "trunk" in active, "head" in active)
    assert model.training and model.selector.training == selector
    assert model.extractor.training == trunk and model.extractor.head.training == head
    assert (opts[0] is not None, opts[1] is not None) == (selector, trunk)
    optimized = {p for opt in opts if opt for group in opt.param_groups for p in group["params"]}
    parts = {p: _component(name) for name, p in model.named_parameters()}
    for p, part in parts.items():
        assert (p in optimized) == p.requires_grad == (part in active)

    reductions = []
    reduce = grpo._reduce

    def record(params, total, clip=None):
        params = list(params)
        assert total == 2
        reductions.append(({parts[p] for p in params}, clip))
        return reduce(params, total, clip)

    monkeypatch.setattr(grpo, "_reduce", record)
    stats = _update(model, opts, arm=arm)
    expected = [("trunk", 1.0), ("head", None), ("selector", 0.5)]
    assert reductions == [({part}, clip) for part, clip in expected if part in active]
    assert model.forwards == [selector, trunk] + [False] * 7
    after = _digests(model)
    assert {part for part in after if before[part] != after[part]} == active
    assert all((p.grad is not None) == (part in active) for p, part in parts.items())
    assert (stats["selector_norm"] > 0) if selector else (stats["selector_norm"] == 0)
    ext = model.extractor
    if trunk:
        # dCE/dscale through the original classifier, even when its weights are frozen.
        norm = 2 * 16 * torch.sigmoid(torch.tensor([1e-5, -1 + 1e-5])).mean()
        torch.testing.assert_close(stats["extractor_norm"], 2 * norm)
        assert ext.scale.grad.item() == pytest.approx(-1.)
    else:
        assert stats["extractor_norm"] == 0

    # Draw 0 uses the original CE and CLS. Later draws see the updated trunk.
    # The first gate flips only if the classifier itself was updated.
    k = torch.arange(1, 9) * 16
    with torch.no_grad():
        z = torch.tensor([[0.], [0.5]]) + ext.scale * k
        z[:, 0] = torch.tensor([0., 0.5])
        cls = torch.stack((torch.full_like(z, 10.), z), -1)
        scores = F.linear(cls, ext.head.weight, ext.head.bias)
        ce = -scores.log_softmax(-1)[:, :, 0]
        ce[:, 0] = F.softplus(torch.tensor([1e-5, -1 + 1e-5]))
        gate = scores.argmax(-1).eq(0)
        reward = -ce + 0.2 * gate * (1 - (k / 1369 - 0.1).abs() / 0.9)
    assert stats["gate"] == {"b": 1., "c": 1.875, "d": 2., "e": 2.}[arm]
    assert stats["keep"] == 144 and stats["capacity"] == 512
    torch.testing.assert_close(stats["loss"], ce[:, 0].sum())
    torch.testing.assert_close(stats["reward"], reward.mean(1).sum())
    assert all(not v.requires_grad and v.shape == () and torch.isfinite(v) for v in stats.values())


def test_default_is_exactly_joint_and_mismatched_arms_fail_before_update():
    default, joint = _Toy(), _Toy()
    left, right = grpo.optimizers(default), grpo.optimizers(joint, "e")
    torch.testing.assert_close(_update(default, left), _update(joint, right, arm="e"), rtol=0, atol=0)
    torch.testing.assert_close(default.state_dict(), joint.state_dict(), rtol=0, atol=0)
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="arm"):
        grpo.optimizers(default, "a")
    with pytest.raises(ValueError, match="arm"):
        _update(default, left, arm="c")
    assert len(default.forwards) == 9


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="Optional public LookThere export absent")
@pytest.mark.parametrize("arm", ["b", "c", "d"])
def test_checkpoint_control_changes_only_active_components(arm):
    model = lt.load_model(WEIGHTS)
    before = _digests(model)
    opts = grpo.optimizers(model, arm)
    images = torch.randn(1, 3, 518, 518, generator=torch.Generator().manual_seed(7))
    stats = grpo.step(model, opts, images, torch.tensor([42]), torch.tensor([True]),
                      _noise(1), 0.2, CPU, arm)
    after = _digests(model)
    assert {part for part in after if before[part] != after[part]} == ACTIVE[arm]
    assert all(torch.isfinite(v) for v in stats.values())
    assert (stats["selector_norm"] > 0) == ("selector" in ACTIVE[arm])
    assert (stats["extractor_norm"] > 0) == ("trunk" in ACTIVE[arm])
    probes = {"selector": model.selector.head.w2.weight, "head": model.extractor.head.weight,
              "trunk": model.extractor.model.patch_embed.proj.weight}
    for part, p in probes.items():
        if part in ACTIVE[arm]:
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        else:
            assert p.grad is None
