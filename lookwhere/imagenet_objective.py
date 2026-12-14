"""ImageNet-1K LookThere training from base DINOv2-B, then progressive GRPO."""

import hashlib
import math
from pathlib import Path
import sys

from safetensors import SafetensorError
from safetensors.torch import load as load_safetensors
from timm.layers import resample_abs_pos_embed
import torch
import torch.nn.functional as F

if __package__:
    from . import lookthere_grpo as grpo, lookthere_model as lt
    from .device_utils import all_reduce_sum, amp_autocast
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import lookthere_grpo as grpo
    import lookthere_model as lt
    from device_utils import all_reduce_sum, amp_autocast

from tools.imagenet_schedule import workload


DINO_SHA256 = "c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006"
_PLAN = workload()
_WARM = _PLAN["warm"]["updates"]
_RL = _PLAN["rl"]["updates"]
_TOTAL = _WARM + _RL


def build_model(path: Path):
    """Initialize both CPU backbones from the pinned timm reg4 safetensors only."""
    path = Path(path)
    if not path.is_file():
        raise ValueError("Missing DINOv2-B reg4 safetensors")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DINO_SHA256:
        raise ValueError("DINOv2-B reg4 SHA-256 mismatch")
    try:
        state = load_safetensors(data)
    except SafetensorError as exc:
        raise ValueError("Invalid DINOv2-B reg4 safetensors") from exc
    del data
    # Fresh heads are identical across ranks, independent of prior loader RNG use.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(42)
        model = lt._LookThere()
        lt._restore(model.extractor.model, state)
        small = {key: state[key] for key in model.selector.model.state_dict()}
        # The four register tokens and CLS have no position entries in timm reg4.
        small["pos_embed"] = resample_abs_pos_embed(
            state["pos_embed"], new_size=[11, 11], old_size=[37, 37], num_prefix_tokens=0)
        lt._restore(model.selector.model, small)
    return model


def _lr(index, duration, peak):
    """Linear ramp for the first 10% of updates, reaching the floor on the last."""
    warmup = math.ceil(duration / 10)
    if index < warmup:
        return peak * ((index + 1) / warmup)
    progress = (index + 1 - warmup) / (duration - warmup)
    return 1e-6 + 0.5 * (peak - 1e-6) * (1 + math.cos(math.pi * progress))


def schedule(step: int) -> dict:
    """Absolute zero-based update. The extractor schedule spans both phases."""
    if type(step) is not int or not 0 <= step < _TOTAL:
        raise ValueError(f"Expected update index in [0, {_TOTAL})")
    lr = _lr(step, _TOTAL, 5e-5)
    if step < _WARM:
        return dict(grid=0, lr_selector=0.0, lr_extractor=lr, weight_decay=0.01,
                    temperature=1.0, entropy_coeff=0.0)
    index = step - _WARM
    grid = next(stage["grid"] for stage in _PLAN["rl"]["stages"] if index < stage["stop_update"])
    remaining = (_RL - 1 - index) / (_RL - 1)
    return dict(grid=grid, lr_selector=_lr(index, _RL, 2e-5), lr_extractor=lr,
                weight_decay=0.02, temperature=0.3 + 0.7 * remaining,
                entropy_coeff=0.1 + 0.4 * remaining)


def _configure(model, opts, plan):
    if not model.training:
        model.train()
    active = bool(plan["grid"])
    selector = model.selector
    if selector.training != active or next(selector.parameters()).requires_grad != active:
        selector.requires_grad_(active).train(active)
    model.temperature = plan["temperature"]
    for opt, key in zip(opts, ("lr_selector", "lr_extractor"), strict=True):
        for group in opt.param_groups:
            group.update(lr=plan[key], weight_decay=plan["weight_decay"])


def make_optimizers(model):
    """Keep both AdamW instances across phases, including extractor moments."""
    opts = grpo.optimizers(model)
    _configure(model, opts, schedule(0))
    return opts


def _dense(model, opts, images, labels, valid, ctx):
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    count = valid.float().sum()
    total = int(all_reduce_sum(count.reshape(1).clone()).cpu().item())
    if not total:
        raise ValueError("Empty global dense batch")
    with amp_autocast(ctx.device):
        prefix = model.selector_prefix(images)
        cls = model.dense_cls(images, prefix)
        scores = model.extractor.head(cls).float()
    ce = F.cross_entropy(scores, labels.masked_fill(~valid, 0), reduction="none")
    norm = grpo._step_extractor(model.extractor, opts[1], ce, valid, total)
    return dict(loss=(ce.detach() * valid).sum(), keep=1369 * count,
                extractor_norm=norm * count, selector_norm=count.new_zeros(()))


def update(model, opts, images, labels, valid, ctx, step: int, seed: int) -> dict:
    """One update with detached local sums. All ranks participate, including empty tails."""
    plan = schedule(step)
    _configure(model, opts, plan)
    if not plan["grid"]:
        return _dense(model, opts, images, labels, valid, ctx)
    levels = tuple(g for g in grpo._LEVELS if g <= plan["grid"])
    generator = torch.Generator(device="cpu").manual_seed((seed * _TOTAL + step) * ctx.world_size + ctx.rank)
    uniforms = torch.rand(len(images), grpo._GROUP, sum(g * g for g in levels),
                          device="cpu", dtype=torch.float32, generator=generator)
    return grpo.step(model, opts, images, labels, valid, uniforms, 0.2, ctx,
                     levels=levels, entropy_coeff=plan["entropy_coeff"])
