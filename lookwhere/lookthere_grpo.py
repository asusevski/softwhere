"""Online LookThere continuation, adapted from Rammohan et al. (Apache-2.0).

https://github.com/SreehariRamMohan/lookthere/blob/b42aa768ade481065ded3a2eb6e22e8024aa6174/train.py#L269-L325
Use supplied uniforms, masked global means, fixed TPU buckets and reset AdamW.
"""

from functools import cache

import torch
import torch.nn.functional as F

if __package__:
    from .device_utils import all_reduce_sum, amp_autocast
else:
    from device_utils import all_reduce_sum, amp_autocast


_GROUP = 8
_LEVELS = (6, 18, 37)


def _trainable(arm):
    """Selector, extractor trunk, classifier. Arm A is evaluation only."""
    if arm not in ("b", "c", "d", "e"):
        raise ValueError("Expected training arm b, c, d or e")
    return arm != "d", arm != "b", arm in ("d", "e")


def optimizers(model, arm="e"):
    """Set train/eval modes and return fresh AdamW optimizers for active groups."""
    selector, trunk, head = _trainable(arm)
    model.train()
    model.zero_grad(set_to_none=True)
    model.selector.requires_grad_(selector).train(selector)
    model.extractor.requires_grad_(trunk).train(trunk)
    model.extractor.head.requires_grad_(head).train(head)

    def adam(module, lr):
        params = [p for p in module.parameters() if p.requires_grad]
        if not params:
            return None
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.02,
                                 foreach=False, fused=False)
    return adam(model.selector, 2e-5), adam(model.extractor, 5e-5)


@cache
def _pool(size, device):
    # Adaptive bins overlap on a 37-wide axis. Apply their exact linear map
    # along both axes so the device backward only needs matrix products.
    basis = torch.eye(37, dtype=torch.float32, device="cpu")
    return F.adaptive_avg_pool1d(basis, size).T.contiguous().to(device)


def _sample(logits, betas, temperature, uniforms, *, levels=_LEVELS):
    """Eight conditional draws per row, retaining the joint log likelihood."""
    b = len(logits)
    if not levels or levels != _LEVELS[:len(levels)]:
        raise ValueError("Expected a nonempty prefix of the 6/18/37 levels")
    count = sum(g * g for g in levels)
    if (uniforms.shape != (b, _GROUP, count) or uniforms.device.type != "cpu"
            or uniforms.dtype != torch.float32):
        raise ValueError(f"Expected CPU FP32 uniforms [B,8,{count}]")
    random = uniforms.to(logits.device)
    grid = logits.float().reshape(b, 37, 37)
    scores, actions = [], []
    start = 0
    for i, size in enumerate(levels):
        base = grid
        if size != 37:
            pool = _pool(size, logits.device)
            base = pool @ grid @ pool.T
        adjusted = base[:, None]
        if i:
            parent = F.interpolate(draw, size=size, mode="nearest")
            adjusted = adjusted - betas[i - 1].clamp(0, 5) * (1 - parent)
        z = (adjusted / temperature).expand(-1, _GROUP, -1, -1).flatten(2)
        stop = start + size * size
        choice = random[:, :, start:stop] < z.detach().sigmoid()
        if size == levels[-1]:
            fallback = ~choice.any(dim=-1)
            best = adjusted.detach().flatten(2).argmax(dim=-1, keepdim=True)
            forced = torch.arange(size * size, device=logits.device) == best
            choice = torch.where(fallback.unsqueeze(-1), forced, choice)
        # Include the forced action in log_prob, as in the released sampler.
        scores.append(z)
        actions.append(choice.float())
        draw = actions[-1].reshape(b, _GROUP, size, size)
        start = stop

    z = torch.cat(scores, dim=-1)
    logp = -F.binary_cross_entropy_with_logits(z, torch.cat(actions, -1), reduction="none").sum(-1)
    first = z[:, 0]
    entropy = F.binary_cross_entropy_with_logits(first, first.sigmoid(), reduction="none").mean(-1)
    # Only the final sampled actions expand to patch IDs. Each action contributes
    # once to log probability and entropy regardless of its spatial coverage.
    if levels[-1] != 37:
        choice = F.interpolate(draw, size=37, mode="nearest").flatten(2).bool()
    return choice, fallback, logp, entropy


def _pack(keep, valid, ctx):
    """Agree on one capacity per draw across ranks. Ignore tail rows in every maximum."""
    masks = (keep & valid[:, None, None]).transpose(0, 1).cpu()
    counts = masks.sum(-1)
    stats = torch.zeros(ctx.world_size, _GROUP + 1, device="cpu")
    stats[ctx.rank, 0] = counts[0].ne(0).sum()
    stats[ctx.rank, 1:] = counts.amax(dim=1)
    stats = all_reduce_sum(stats.to(ctx.device)).cpu()
    total = int(stats[:, 0].sum())
    if not total:
        raise ValueError("Empty global GRPO batch")
    peaks = stats[:, 1:].amax(dim=0).tolist()
    capacities = [next(c for c in (256, 512, 1369) if c >= n) for n in peaks]

    # Supply a harmless nonempty row to the extractor for each invalid slot.
    masks[:, :, 0] |= counts.eq(0)
    ids = torch.where(masks, torch.arange(1369, device="cpu"), 1369).sort(dim=-1).values
    ids = ids[:, :, :max(capacities)]
    real = ids != 1369
    return ids.masked_fill(~real, 0).to(ctx.device), real.to(ctx.device), capacities, total


@torch.no_grad()
def _reduce(params, total, clip=None):
    """One summed collective per parameter group, then one global mean and norm."""
    params = list(params)
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    flat = all_reduce_sum(flat).div_(total)
    norm = None
    if clip is not None:
        norm = torch.linalg.vector_norm(flat)
        flat.mul_((clip / (norm + 1e-6)).clamp(max=1.0))
    offset = 0
    for p in params:
        p.grad = flat.narrow(0, offset, p.numel()).view_as(p)
        offset += p.numel()
    return norm


def _advantages(rewards):
    # Sample standard deviation, with exact zero for identical rewards.
    delta = rewards - rewards[:, :1]
    centered = delta - delta.mean(1, keepdim=True)
    std = (centered.square().sum(1) / (_GROUP - 1)).sqrt()
    return (centered / std.clamp_min(0.01)[:, None]).clamp(-5, 5), std


def _step_extractor(ext, optimizer, ce, valid, total, train_head=True):
    """Global valid-image mean, clipping only the extractor trunk."""
    (ce * valid).sum().backward()
    trunk = [p for name, p in ext.named_parameters() if not name.startswith("head.")]
    norm = _reduce(trunk, total, 1.0)
    if train_head:
        _reduce(ext.head.parameters(), total)
    optimizer.step()
    return norm


def step(model, opts, images, labels, valid, uniforms, weight, ctx, arm="e", *,
         levels=_LEVELS, entropy_coeff=0.2):
    """One eight-draw update. Return detached local valid-image sums on device."""
    opt_sel, opt_ext = opts
    ext = model.extractor
    active = _trainable(arm)
    if ((model.selector.training, ext.training, ext.head.training) != active
            or (opt_sel is not None, opt_ext is not None) != active[:2]):
        raise ValueError("GRPO model modes and optimizers must match the training arm")
    train_sel, train_ext, train_head = active
    for opt in opts:
        if opt is not None:
            opt.zero_grad(set_to_none=True)
    labels = labels.masked_fill(~valid, 0)
    with torch.set_grad_enabled(train_sel), amp_autocast(ctx.device):
        prefix, logits = model.select_with_grad(images)
    prefix = prefix.detach()
    keep, fallback, logp, entropy = _sample(logits, model.selector.betas, model.temperature, uniforms,
                                           levels=levels)
    ids, real, capacities, total = _pack(keep, valid, ctx)

    def forward(draw):
        cap = capacities[draw]
        with amp_autocast(ctx.device):
            cls = model.extract_cls(images, prefix, ids[draw, :, :cap], real[draw, :, :cap])
            scores = ext.head(cls).float()
        return cls, F.cross_entropy(scores, labels, reduction="none")

    # In C, propagate CE through the fixed head to the trainable trunk.
    with torch.set_grad_enabled(train_ext):
        cls, first_ce = forward(0)
    ext_norm = 0.0
    if train_ext:
        ext_norm = _step_extractor(ext, opt_ext, first_ce, valid, total, train_head)

    # Keep the first CE and CLS. Use the current FP32 head for all gates,
    # including after an update in D/E. Measure all eight rewards in every arm.
    with torch.no_grad():
        losses, gates = [], []
        features, ce = cls.detach(), first_ce.detach()
        for draw in range(_GROUP):
            if draw:
                features, ce = forward(draw)
            losses.append(ce)
            gates.append(ext.head(features.float()).argmax(1).eq(labels).float())
        gate = torch.stack(gates, 1)
        lengths = keep.float().sum(-1)
        bonus = 1 - (lengths / 1369 - 0.1).abs() / 0.9
        rewards = -torch.stack(losses, 1) + weight * (bonus * gate)
        advantage, std = _advantages(rewards)

    sel_norm = 0.0
    if train_sel:
        objective = -(logp * advantage).mean(1) - entropy_coeff * entropy
        (objective * valid).sum().backward()
        # Inactive betas retain grad=None, so AdamW skips decay and moments too.
        inactive = set(tuple(model.selector.betas)[len(levels) - 1:])
        sel_norm = _reduce((p for p in model.selector.parameters() if p not in inactive), total, 0.5)
        opt_sel.step()

    with torch.no_grad():
        metrics = dict(loss=first_ce, reward=rewards.mean(1), gate=gate.mean(1),
                       keep=lengths.mean(1), entropy=entropy, ties=std.eq(0).float(),
                       floored=std.lt(0.01).float(), adv_abs=advantage.abs().mean(1),
                       selector_norm=sel_norm, extractor_norm=ext_norm,
                       fallback=fallback.float().mean(1), capacity=sum(capacities) / _GROUP)
        return {name: (value * valid.float()).sum() for name, value in metrics.items()}
