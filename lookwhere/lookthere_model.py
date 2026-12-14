"""ImageNet LookThere adapter, adapted from Rammohan et al. (Apache-2.0).

https://github.com/SreehariRamMohan/lookthere/blob/b42aa768ade481065ded3a2eb6e22e8024aa6174/modeling.py
Local changes include row-seeded CPU policies, fixed budgets and static padding.
"""

import hashlib
import io
from pathlib import Path

import timm
from timm.layers import LayerScale
import torch
from torch import nn
import torch.nn.functional as F

if __package__:
    from .device_utils import load_state_dict_cpu
else:
    from device_utils import load_state_dict_cpu


CHECKPOINT_SHA256 = "588fd2cdc4d21450ab7f9e08ba17b350e8e8286e5d4ebcfcade0e36b5610a75b"
CHECKPOINT_BYTES = 448_780_906
_BUDGETS = (16, 72, 128, 136, 219)
POLICIES = ("native0", "native1", "native2", "threshold", *(f"k{k}" for k in _BUDGETS))


def _backbone(size, depth):
    return timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=False,
                             num_classes=0, img_size=size, depth=depth, weight_init="skip")


def _restore(module, state):
    expected = module.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Unexpected LookThere state keys")
    for key, template in expected.items():
        t = state[key]
        if (not isinstance(t, torch.Tensor) or t.shape != template.shape or t.dtype != torch.float32
                or t.layout != torch.strided or t.device.type != "cpu" or not torch.isfinite(t).all()):
            raise ValueError(f"Invalid LookThere weight {key}")
    module.load_state_dict(state, strict=True)


def _check_images(images):
    if images.ndim != 4 or not len(images) or images.shape[1:] != (3, 518, 518):
        raise ValueError("Expected [B,3,518,518] images")


def _check_packing(images, prefix, ids, mask):
    _check_images(images)
    b = len(images)
    if (prefix.shape != (b, 5, 768) or prefix.dtype != torch.float32
            or ids.ndim != 2 or ids.size(0) != b or not 0 < ids.size(1) <= 1369
            or ids.dtype not in (torch.int32, torch.int64)
            or mask.dtype != torch.bool or mask.shape != ids.shape
            or not images.device == prefix.device == ids.device == mask.device):
        raise ValueError("Invalid LookThere prefix, spatial IDs or padding mask")
    # Validate values on the host without synchronizing accelerator forwards.
    if ids.device.type == "cpu":
        if (not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any()
                or (ids < 0).any() or (ids >= 1369).any() or (ids[~mask] != 0).any()
                or ((ids[:, 1:] <= ids[:, :-1]) & mask[:, 1:]).any()):
            raise ValueError("Expected nonempty ascending IDs followed by zero padding")


class _LookThere(nn.Module):
    def __init__(self, checkpoint=None):
        super().__init__()
        self.temperature = 1.0 if checkpoint is None else checkpoint["temperature"]
        self.logit_offset = 3.0 if checkpoint is None else checkpoint["logit_offset"]
        self.selector = s = nn.Module()
        s.model = _backbone(154, 3)
        s.head = nn.ModuleDict({"w1": nn.Linear(768, 3072), "w2": nn.Linear(3072, 16)})
        s.betas = nn.ParameterList([nn.Parameter(torch.tensor(0.25)) for _ in range(2)])

        self.extractor = e = nn.Module()
        e.model = _backbone(518, 12)
        e.mix_lambda = nn.Parameter(torch.tensor(0.99))
        e.fusion_proj = nn.Linear(768, 768, bias=False)
        e.ls = LayerScale(768, init_values=1e-4)
        e.head = nn.Linear(768, 1000)
        if checkpoint is None:
            nn.init.eye_(e.fusion_proj.weight)
        else:
            _restore(s, checkpoint["selector"])
            _restore(e, checkpoint["extractor"])
        self.refresh_betas()

    @torch.no_grad()
    def refresh_betas(self):
        """Refresh the host sampler once after training or restoring trained weights."""
        self.betas = tuple(torch.stack(tuple(self.selector.betas)).cpu().clamp(0, 5).tolist())

    @torch.no_grad()
    def select(self, images):
        """Return FP32 prefix [B,5,768] and offset logits [B,1369]."""
        return self.select_with_grad(images)

    def _selector_tokens(self, images):
        _check_images(images)
        low = F.interpolate(images, size=154, mode="bilinear", align_corners=False)
        return self.selector.model.forward_features(low)

    @torch.no_grad()
    def selector_prefix(self, images):
        """Frozen prefix only. Dense training needs no sampling logits."""
        return self._selector_tokens(images)[:, :5].float()

    def select_with_grad(self, images):
        tokens = self._selector_tokens(images)
        head = self.selector.head
        cells = head.w2(F.gelu(head.w1(tokens[:, 5:])))
        # Each of the 11x11 cells emits a row-major 4x4 tile.
        tiles = cells.reshape(len(images), 11, 11, 4, 4).permute(0, 1, 3, 2, 4)
        grid = tiles.reshape(len(images), 1, 44, 44)
        scores = F.interpolate(grid, size=37, mode="bilinear", align_corners=False)
        return tokens[:, :5].float(), (scores.flatten(1) + self.logit_offset).float()

    @torch.no_grad()
    def classify(self, images, prefix, ids, mask):
        """Apply the trained classifier to a valid-first, zero-padded sparse batch."""
        return self.extractor.head(self.extract_cls(images, prefix, ids, mask)).float()

    def _mixed_prefix(self, prefix):
        e = self.extractor
        native = torch.cat((e.model.cls_token, e.model.reg_token), dim=1).expand(len(prefix), -1, -1)
        return e.mix_lambda * native + (1 - e.mix_lambda) * e.ls(e.fusion_proj(prefix))

    def dense_cls(self, images, prefix):
        """All 1,369 sites with ordinary unmasked timm attention."""
        net = self.extractor.model
        patches = net.patch_embed(images) + net.pos_embed
        x = torch.cat((self._mixed_prefix(prefix), patches), dim=1)
        return net.norm(net.blocks(x))[:, 0]

    def extract_cls(self, images, prefix, ids, mask):
        """Return the final normalized CLS feature, retaining extractor gradients."""
        _check_packing(images, prefix, ids, mask)
        net = self.extractor.model
        patches = net.patch_embed(images) + net.pos_embed
        kept = patches[torch.arange(len(images), device=images.device)[:, None], ids]
        x = torch.cat((self._mixed_prefix(prefix), kept * mask.unsqueeze(-1).float()), dim=1)
        # All five prefix keys stay visible. Padded queries never become valid keys.
        valid = torch.cat((mask.new_ones((len(images), 5)), mask), dim=1)
        bias = x.new_zeros((len(images), 1, 1, x.size(1))).masked_fill(~valid[:, None, None], -torch.inf)
        for block in net.blocks:
            x = block(x, attn_mask=bias)
        return net.norm(x)[:, 0]


def load_model(path):
    """Require the exact public imagenet/sparsity90 export before restricted CPU loading."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size != CHECKPOINT_BYTES:
        raise ValueError("Missing LookThere checkpoint or wrong byte count")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("LookThere checkpoint SHA-256 mismatch")
    checkpoint = load_state_dict_cpu(io.BytesIO(data), weights_only=True)
    del data
    settings = dict(phase="rl", step=225000, rl_step=100000, temperature=0.300007, logit_offset=3.0)
    config = dict(dataset="imagenet", img_size=518, loss="classification",
                  grid_stages=[6, 18, 37], steps_per_stage=[0, 0, 100000])
    if (any(checkpoint.get(k) != v for k, v in settings.items())
            or any(checkpoint.get("config", {}).get(k) != v for k, v in config.items())):
        raise ValueError("Unexpected LookThere ImageNet evaluation settings")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        return _LookThere(checkpoint).requires_grad_(False).eval()


def _cascade(levels, model, generator, *, scores_only=False):
    for i, base in enumerate(levels):
        adjusted = base
        if i:
            parent = F.interpolate(actions, size=base.shape[-2:], mode="nearest")
            adjusted = base - model.betas[i - 1] * (1 - parent)
        if scores_only and i == len(levels) - 1:
            return None, adjusted.flatten()
        if generator is None:
            actions = (adjusted > 0).float()
        else:
            actions = torch.bernoulli((adjusted / model.temperature).sigmoid(), generator=generator)
    fine = adjusted.flatten()
    chosen = actions.flatten().nonzero().flatten().tolist()
    return (chosen or [int(fine.argmax())], not chosen), fine


@torch.no_grad()
def policies(logits, row_ids, model, methods=POLICIES):
    """Return ordered (ascending spatial IDs, forced-nonempty flag) per global HR row."""
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or not set(methods).issubset(POLICIES):
        raise ValueError("Expected distinct LookThere policy names")
    rows = row_ids.tolist() if isinstance(row_ids, torch.Tensor) else list(row_ids)
    if (not isinstance(rows, list) or not rows or logits.shape != (len(rows), 1369)
            or any(type(row) is not int or not 0 <= row < 5000 for row in rows)):
        raise ValueError("Expected [B,1369] logits and global HR row IDs in [0,5000)")
    scores = logits.float().cpu().reshape(-1, 1, 37, 37)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite LookThere logits")
    grids = [F.adaptive_avg_pool2d(scores, g) for g in (6, 18, 37)]
    result = {name: [] for name in methods}
    seeds = [i for i in range(3) if f"native{i}" in result]
    budgets = [k for k in _BUDGETS if f"k{k}" in result]
    for i, row in enumerate(rows):
        levels = [grid[i:i + 1] for grid in grids]
        for seed in seeds:
            rng = torch.Generator(device="cpu").manual_seed(seed * 5000 + row)
            selection, _ = _cascade(levels, model, rng)
            result[f"native{seed}"].append(selection)
        if budgets or "threshold" in result:
            threshold, fine = _cascade(levels, model, None, scores_only="threshold" not in result)
            if "threshold" in result:
                result["threshold"].append(threshold)
            if budgets:
                order = fine.argsort(descending=True, stable=True)[:max(budgets)].tolist()
                for k in budgets:
                    result[f"k{k}"].append((sorted(order[:k]), False))
    return result
