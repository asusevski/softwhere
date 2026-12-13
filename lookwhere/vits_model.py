"""Frozen ViT-S/14 controls and source-checked joint LookWhere inference."""

from functools import partial
import hashlib
import io
import json
from pathlib import Path

from safetensors import SafetensorError
from safetensors.torch import load as load_safetensors
import timm
import torch
from torch import nn
import torch.nn.functional as F

if __package__:
    from .device_utils import load_state_dict_cpu
    from .feature_losses import teacher_topk
else:
    from device_utils import load_state_dict_cpu
    from feature_losses import teacher_topk


_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"
_BUDGETS = (16, 72, 128)


def deterministic_topk(scores, k):
    """Plain LookWhere, descending FP32 score then ascending row-major ID."""
    if scores.dtype != torch.float32:
        raise ValueError("Expected FP32 selector scores")
    return teacher_topk(scores.detach().cpu(), k).to(scores.device)


def _backbone(state, size, depth, *, matched):
    # The archived Flax encoders differ from native timm in both defaults.
    options = {}
    if matched:
        options = dict(norm_layer=partial(nn.LayerNorm, eps=1e-5),
                       act_layer=partial(nn.GELU, approximate="tanh"))
    net = timm.create_model(_NAME, pretrained=False, num_classes=0, img_size=size,
                            depth=depth, weight_init="skip", **options)
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError("Incompatible ViT-S/14 reg4 backbone state") from exc
    return net


def _resize_weights(src, dst):
    """Separable antialiased bilinear downsampling as in jax.image.resize."""
    scale = src / dst
    centers = (torch.arange(dst, dtype=torch.float32) + 0.5) * scale - 0.5
    weights = (1 - (torch.arange(src) - centers[:, None]).abs() / scale).clamp_min(0)
    return weights / weights.sum(dim=1, keepdim=True)


class _Selector(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.backbone = _backbone(state["backbone"], 98, 6, matched=True)
        self.head = nn.ModuleDict({"w1": nn.Linear(384, 1536), "w2": nn.Linear(1536, 36)})
        self.head.load_state_dict(state["head"], strict=True)
        # Fixed matrices avoid relying on an accelerator-specific antialias op.
        self.register_buffer("down", _resize_weights(518, 98), persistent=False)
        self.register_buffer("zoom", _resize_weights(42, 37), persistent=False)

    def forward(self, images):
        x = self.down @ images.float() @ self.down.T
        tokens = self.backbone.forward_features(x)
        hidden = F.gelu(self.head.w1(tokens[:, 5:]), approximate="tanh")
        logits = self.head.w2(hidden).reshape(len(images), 7, 7, 6, 6)
        # Flax rearrangement (h w) (i j) -> (h i) (w j).
        dense = logits.permute(0, 1, 3, 2, 4).reshape(len(images), 42, 42)
        return tokens[:, :5], (self.zoom @ dense @ self.zoom.T).flatten(1)


def _check_images(images):
    if images.ndim != 4 or images.shape[1:] != (3, 518, 518) or not len(images):
        raise ValueError("Expected [B, 3, 518, 518] images")


class _ViTS(nn.Module):
    def __init__(self, extractor, selector=None):
        super().__init__()
        self.extractor = extractor
        self.selector = selector

    @torch.no_grad()
    def select(self, images):
        """Return selector CLS/registers [B,5,384] and raw scores [B,1369]."""
        if self.selector is None:
            raise ValueError("Native-prefix controls have no selector")
        _check_images(images)
        with torch.autocast(images.device.type, enabled=False):
            return self.selector(images)

    @torch.no_grad()
    def forward(self, images, ids, prefix=None):
        """Return CLS and K patch features in exactly the supplied spatial order."""
        _check_images(images)
        b = len(images)
        if (ids.ndim != 2 or ids.shape[0] != b or not 0 < ids.shape[1] <= 1369
                or ids.dtype not in (torch.int32, torch.int64) or ids.device != images.device):
            raise ValueError("Expected integer [B,K] spatial IDs on the image device")
        if ids.device.type == "cpu":
            ordered = ids.sort(dim=1).values
            if ((ids < 0).any() or (ids >= 1369).any()
                    or (ordered[:, 1:] == ordered[:, :-1]).any()):
                raise ValueError("Expected unique spatial IDs in [0,1369)")
        net = self.extractor
        if self.selector is None:
            if prefix is not None:
                raise ValueError("Control prefix must come from the native extractor")
            prefix = torch.cat((net.cls_token, net.reg_token), dim=1).expand(b, -1, -1)
        elif (prefix is None or prefix.shape != (b, 5, 384)
              or prefix.dtype != torch.float32 or prefix.device != images.device):
            raise ValueError("Matched extraction requires the FP32 selector prefix")

        # reg4 uses patch-only positional embeddings. Gather before attention.
        patches = net.patch_embed(images) + net.pos_embed
        kept = patches[torch.arange(b, device=ids.device)[:, None], ids]
        tokens = net.norm(net.blocks(torch.cat((prefix, kept), dim=1)))
        return tokens[:, 0], tokens[:, 5:]


def _pinned_bytes(path, expected, name):
    if path is None or not Path(path).is_file():
        raise ValueError(f"Supply a local {name} file")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{name} SHA-256 mismatch")
    return data


def load_control(path, sha256):
    """Load a caller-pinned native timm reg4 safetensors file on CPU."""
    data = _pinned_bytes(path, sha256, "control")
    try:
        state = load_safetensors(data)
    except SafetensorError as exc:
        raise ValueError("Invalid control safetensors file") from exc
    for key, value in state.items():
        if (value.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid control weight {key}")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        net = _backbone(state, 518, 12, matched=False)
        return _ViTS(net).requires_grad_(False).eval()


def _reference(ref, key, shape, dtype=torch.float32):
    value = ref.get(key)
    if (not isinstance(value, torch.Tensor) or value.dtype != dtype
            or value.layout != torch.strided or value.device.type != "cpu"
            or value.shape != shape or not torch.isfinite(value).all()):
        raise ValueError(f"Invalid source parity tensor {key}")
    return value


def _compare(ref, key, actual):
    expected = _reference(ref, key, actual.shape)
    if not torch.allclose(actual, expected, atol=1e-4, rtol=1e-4):
        raise ValueError(f"Source parity mismatch for {key}")
    return expected


@torch.no_grad()
def verify_parity(model, reference, checkpoint_sha256):
    """Check independently exported FP32 source tensors before device transfer."""
    if not isinstance(reference, dict) or reference.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Source parity must identify the joint checkpoint")
    images = reference.get("images")
    if not isinstance(images, torch.Tensor):
        raise ValueError("Missing source parity images")
    _check_images(images)
    _reference(reference, "images", images.shape)
    with torch.autocast("cpu", enabled=False):
        prefix, scores = model.select(images)
        _compare(reference, "prefix", prefix)
        expected = _compare(reference, "scores", scores)
        for k in _BUDGETS:
            ids = deterministic_topk(scores, k)
            saved = _reference(reference, f"ids_k{k}", ids.shape, torch.long)
            if not torch.equal(ids, saved) or not torch.equal(deterministic_topk(expected, k), saved):
                raise ValueError(f"Source parity mismatch for ids_k{k}")
            cls, patches = model(images, ids, prefix)
            _compare(reference, f"cls_k{k}", cls)
            _compare(reference, f"patches_k{k}", patches)


def load_matched(path, provenance, parity_path):
    """Require preflight, an independent parity_sha256 pin and source parity."""
    from tools.vits_preflight import audit_checkpoint, digest

    if path is None or provenance is None:
        raise ValueError("Supply the joint checkpoint and independent provenance")
    audited = audit_checkpoint(Path(path), Path(provenance))
    metadata = json.loads(Path(provenance).read_text(encoding="utf-8"))
    if digest(metadata) != audited["provenance_sha256"]:
        raise ValueError("Provenance changed during checkpoint validation")
    parity = _pinned_bytes(parity_path, metadata.get("parity_sha256"), "source parity")
    # Bind the second read to the exact bytes checked by preflight.
    checkpoint = _pinned_bytes(path, audited["sha256"], "joint checkpoint")
    pair = load_state_dict_cpu(io.BytesIO(checkpoint))
    try:
        reference = load_state_dict_cpu(io.BytesIO(parity))
    except Exception as exc:
        raise ValueError("Cannot load weights-only source parity tensors") from exc
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        net = _backbone(pair["extractor"], 518, 12, matched=True)
        model = _ViTS(net, _Selector(pair["selector"])).requires_grad_(False).eval()
    verify_parity(model, reference, audited["sha256"])
    return model
