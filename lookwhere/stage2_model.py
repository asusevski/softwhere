"""Stage 2 pilot: joint v10 selection and extraction with a frozen LookWhere teacher."""

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from device_utils import load_state_dict_cpu
from modeling import LookWhereDownstream, TokenLearnerSelectorHead
from patch_selection import select_per_map_nms_batched
from softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE


_GRID = DEFAULT_HIGH_RES // PATCH_SIZE


def _pool_matrix(resolution):
    """Apply adaptive averaging and linear resize to a basis, once on CPU.

    Both operations are separable. The resulting 37x37 matrix acts on either
    spatial axis with ordinary matmul and has a static-shape backward on TPU.
    """
    basis = torch.eye(_GRID, device="cpu", dtype=torch.float32)[None]
    pooled = F.adaptive_avg_pool1d(basis, resolution)
    restored = F.interpolate(pooled, size=_GRID, mode="linear", align_corners=False)
    return restored[0].T.contiguous()


def _keep_gate(scores, indices):
    """Hard ones forward, sigmoid surrogate on the selected sites backward."""
    kept = scores.gather(1, indices)
    # NMS returns map order, so the final pick need not be the weakest.
    threshold = kept.detach().amin(dim=1, keepdim=True)
    soft = torch.sigmoid((kept - threshold) / 0.25)
    return (1.0 + (soft - soft.detach())).unsqueeze(-1)


class Stage2Model(nn.Module):
    """Train the selector head, extractor and classifier on shared frozen tokens."""

    def __init__(self, checkpoint: Path, head: Path, device: torch.device, num_classes: int, k: int = 72):
        super().__init__()
        if type(k) is not int or not 1 <= k <= _GRID**2:
            raise ValueError("k must be a positive patch count within the grid")
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.k = k
        model = LookWhereDownstream(str(checkpoint), DEFAULT_HIGH_RES, num_classes, k, True, device)
        self.selector = model.selector.requires_grad_(False).eval()
        self.extractor = model.extractor
        self.classifier = model.head
        # Extractor.forward uses the selector's prefix instead of its own tokens.
        for token in (self.extractor.model.cls_token, self.extractor.model.reg_token):
            if token is not None:
                token.requires_grad_(False)
        self.head = TokenLearnerSelectorHead(
            dim=self.selector.model.embed_dim, num_tokens=4, variant="v10",
            sr_mode="conv", sr_ratio=self.selector.resolution_multiplier,
        )
        self.head.load_state_dict(load_state_dict_cpu(head))
        self.head.to(device)
        for r in (6, 18):
            self.register_buffer(f"pool_{r}", _pool_matrix(r).to(device), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.selector.eval()
        return self

    def maps(self, patch_tokens, resolution):
        """Return FP32 [B, 4, 1369] scores after the training logit curriculum."""
        if type(resolution) is not int or resolution not in (6, 18, _GRID):
            raise ValueError("resolution must be 6, 18 or 37")
        with torch.autocast(patch_tokens.device.type, enabled=False):
            raw = self.head(patch_tokens.float(), return_sr_logits=True)
            logits = F.interpolate(raw, size=(_GRID, _GRID), mode="bilinear", align_corners=False)
            if resolution != _GRID:
                pool = getattr(self, f"pool_{resolution}")
                logits = pool @ logits @ pool.T
            return (F.softplus(logits) + 1e-6).flatten(2)

    def forward(self, images, resolution):
        """Return class logits and the batch-mean spatial KL(teacher || student)."""
        with torch.autocast(images.device.type, enabled=False):
            with torch.no_grad():
                teacher = self.selector(images.float(), fp32_resize=True)
            maps = self.maps(teacher["patch_tokens"], resolution)
            scores = maps.amax(dim=1)
            map_kl = F.kl_div(
                F.log_softmax(scores, dim=-1), F.softmax(teacher["selector_map"], dim=-1),
                reduction="batchmean",
            )
            # Only the discrete selection detaches. Keep the gate on device.
            cpu_maps = maps.detach().cpu()
            if not torch.isfinite(cpu_maps).all():
                raise ValueError("Nonfinite Stage 2 selection scores")
            ids = select_per_map_nms_batched(cpu_maps, self.k, _GRID, min_dist=2).to(images.device)
            gate = _keep_gate(scores, ids)
        cls = self.extractor(
            images, teacher["prefix_tokens"], ids, return_only_cls=True, keep_gate=gate,
        )
        return self.classifier(cls).float(), map_kl
