"""Stage 2 pilot: joint v10 selection and extraction with a frozen LookWhere teacher."""

from contextlib import nullcontext
from functools import cache
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from device_utils import load_state_dict_cpu
from feature_losses import cls_loss, pat_loss, teacher_topk
from modeling import LookWhereDownstream, TokenLearnerSelectorHead
from patch_selection import CompiledNMS, native_selector, select_per_map_nms_batched
from softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE


_GRID = DEFAULT_HIGH_RES // PATCH_SIZE
COVERAGE_TEMPERATURE = 0.25


def coverage_kl(maps, teacher_ids):
    """Batch mean KL from uniform teacher peaks to the equal mixture of spatial maps."""
    # Normalize each map over the entire lattice before gathering the K targets.
    # Only the target sites contribute to KL, but all sites receive gradients.
    with torch.autocast(maps.device.type, enabled=False):
        log_p = F.log_softmax(maps.float() / COVERAGE_TEMPERATURE, dim=-1)
        peaks = log_p.gather(2, teacher_ids[:, None].expand(-1, maps.size(1), -1))
        log_mix = torch.logsumexp(peaks, dim=1) - math.log(maps.size(1))
        return -log_mix.mean() - math.log(teacher_ids.size(1))


@cache
def _morton_codes():
    """CPU lookup for row-major patch IDs. Interleave x (even bits), y (odd bits)."""
    ids = torch.arange(_GRID**2, device="cpu")
    x, y = ids % _GRID, ids // _GRID
    code = torch.zeros_like(ids)
    for bit in range((_GRID - 1).bit_length()):
        code |= ((x >> bit) & 1) << (2 * bit)
        code |= ((y >> bit) & 1) << (2 * bit + 1)
    return code


def quota_teacher_ids(teacher_ids, assignment):
    """Assign the 72 host D2 peaks to four maps by cyclic rank or Morton order."""
    if (teacher_ids.device.type != "cpu" or teacher_ids.dtype != torch.long
            or teacher_ids.ndim != 2 or teacher_ids.size(1) != 72):
        raise ValueError("Expected CPU long teacher IDs [B, 72]")
    if assignment == "spatial":
        order = _morton_codes()[teacher_ids].argsort(dim=1, stable=True)
        teacher_ids = teacher_ids.gather(1, order)
    elif assignment != "rank":
        raise ValueError("Expected rank or spatial coverage assignment")
    return teacher_ids.unflatten(1, (18, 4)).transpose(1, 2).contiguous()


def quota_kl(maps, assigned_ids):
    """Mean over images and maps of KL(uniform on 18 assigned sites || spatial softmax)."""
    if maps.shape[1:] != (4, _GRID**2) or assigned_ids.shape != (len(maps), 4, 18):
        raise ValueError("Expected four 37x37 maps and 18 assigned sites per map")
    with torch.autocast(maps.device.type, enabled=False):
        log_p = F.log_softmax(maps.float() / COVERAGE_TEMPERATURE, dim=-1)
        return -log_p.gather(2, assigned_ids).mean() - math.log(assigned_ids.size(2))


def _head_digest(head):
    """Hash sorted initial CPU state by name, dtype, shape and contiguous bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(head.state_dict().items()):
        digest.update(f"{name}\t{tensor.dtype}\t{tuple(tensor.shape)}\n".encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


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

    def __init__(self, checkpoint: Path, head: Path | None, device: torch.device, num_classes: int,
                 k: int = 72, *, foveas: int = 4, fresh_head: bool = False, seed: int = 42,
                 native_nms: bool = False, compile_nms: bool = False, nms_distance: int = 2):
        super().__init__()
        if type(k) is not int or not 1 <= k <= _GRID**2:
            raise ValueError("k must be a positive patch count within the grid")
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        if type(foveas) is not int or foveas not in (2, 4, 8):
            raise ValueError("foveas must be 2, 4 or 8")
        if not fresh_head and (head is None or foveas != 4):
            raise ValueError("Warm start requires a four-map head")
        if compile_nms and not native_nms:
            raise ValueError("compile_nms requires native_nms")
        if type(nms_distance) is not int or nms_distance not in (1, 2, 3):
            raise ValueError("nms_distance must be 1, 2 or 3")
        if nms_distance != 2 and (fresh_head or foveas != 4 or k != 72 or native_nms):
            raise ValueError("Distance ablation requires warm S4, k=72 and host NMS")
        self.nms_distance = nms_distance
        self.k = k
        self.foveas = foveas
        self.fresh_head = fresh_head
        self.stop_task_gradient = False
        self.native_nms = native_nms
        self.compile_nms = compile_nms
        self.compiled_nms = CompiledNMS()
        model = LookWhereDownstream(str(checkpoint), DEFAULT_HIGH_RES, num_classes, k, True, device)
        self.selector = model.selector.requires_grad_(False).eval()
        self.extractor = model.extractor
        self.classifier = model.head
        # Extractor.forward uses the selector's prefix instead of its own tokens.
        for token in (self.extractor.model.cls_token, self.extractor.model.reg_token):
            if token is not None:
                token.requires_grad_(False)
        options = dict(dim=self.selector.model.embed_dim, num_tokens=foveas, variant="v10",
                       sr_mode="conv", sr_ratio=self.selector.resolution_multiplier)
        if fresh_head:
            # CPU-only initialization leaves the training RNG independent of width.
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.random.default_generator.manual_seed(seed)
                self.head = TokenLearnerSelectorHead(**options)
            self.initial_head_sha256 = _head_digest(self.head)
        else:
            self.head = TokenLearnerSelectorHead(**options)
            self.head.load_state_dict(load_state_dict_cpu(head))
        self.head.to(device)
        for r in (6, 18):
            self.register_buffer(f"pool_{r}", _pool_matrix(r).to(device), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.selector.eval()
        return self

    def maps(self, patch_tokens, resolution):
        """Return FP32 [B, S, 1369] scores after the training logit curriculum."""
        if type(resolution) is not int or resolution not in (6, 18, _GRID):
            raise ValueError("resolution must be 6, 18 or 37")
        with torch.autocast(patch_tokens.device.type, enabled=False):
            raw = self.head(patch_tokens.float(), return_sr_logits=True)
            logits = F.interpolate(raw, size=(_GRID, _GRID), mode="bilinear", align_corners=False)
            if resolution != _GRID:
                pool = getattr(self, f"pool_{resolution}")
                logits = pool @ logits @ pool.T
            return (F.softplus(logits) + 1e-6).flatten(2)

    def forward(self, images, resolution, *, coverage=False, coverage_assignment=None,
                feature_teacher=None, distill_patches=False, profile=None):
        """Return logits and spatial KL, plus the active auxiliary loss during training."""
        if self.nms_distance != 2 and (resolution != _GRID or self.stop_task_gradient or coverage
                                       or feature_teacher is not None or self.native_nms):
            raise ValueError("Distance ablation requires fixed grid 37, host NMS and standard CE + KL")
        if distill_patches and feature_teacher is None:
            raise ValueError("Patch distillation requires a frozen teacher")
        if feature_teacher is not None and (
                not self.training or feature_teacher.training or self.stop_task_gradient or coverage
                or self.native_nms or self.fresh_head or self.foveas != 4 or self.k != 72 or resolution != _GRID):
            raise ValueError("Feature distillation requires a frozen eval teacher and warm fixed S4 host NMS")
        if coverage_assignment is not None and not coverage:
            raise ValueError("Quota assignment requires coverage training")
        if coverage and (not self.training or self.native_nms or self.fresh_head
                         or self.foveas != 4 or self.k != 72 or resolution != _GRID):
            raise ValueError("Coverage requires warm four-map training at grid 37, k=72 with host NMS")
        with torch.autocast(images.device.type, enabled=False):
            with torch.no_grad():
                teacher = self.selector(images.float(), fp32_resize=True)
            maps = self.maps(teacher["patch_tokens"], resolution)
            scores = maps.amax(dim=1)
            map_kl = F.kl_div(
                F.log_softmax(scores, dim=-1), F.softmax(teacher["selector_map"], dim=-1),
                reduction="batchmean",
            )
            # The discrete selection always detaches. Map KL stays differentiable.
            if self.native_nms:
                valid = torch.isfinite(maps).all() & torch.isfinite(teacher["selector_map"]).all()
                select = native_selector(self)
                ids = select(maps.detach(), self.k, _GRID, min_dist=2)
                # The trainer always checks KL, including with zero KL weight.
                map_kl = map_kl.masked_fill(~valid, torch.nan)
            else:
                if coverage or feature_teacher is not None:
                    # Share the host transfer, but select the teacher independently.
                    host = torch.cat((maps.detach(), teacher["selector_map"][:, None]), dim=1).cpu()
                    cpu_maps, cpu_teacher = host.split((self.foveas, 1), dim=1)
                else:
                    cpu_maps = maps.detach().cpu()
                if coverage:
                    if not torch.isfinite(cpu_teacher).all():
                        raise ValueError("Nonfinite coverage teacher scores")
                    peaks = select_per_map_nms_batched(cpu_teacher, self.k, _GRID, min_dist=2)
                    if coverage_assignment is None:
                        peak_kl = coverage_kl(maps, peaks.to(images.device))
                    else:
                        assigned = quota_teacher_ids(peaks, coverage_assignment)
                        peak_kl = quota_kl(maps, assigned.to(images.device))
                if not torch.isfinite(cpu_maps).all():
                    raise ValueError("Nonfinite Stage 2 selection scores")
                ids = select_per_map_nms_batched(
                    cpu_maps, self.k, _GRID, min_dist=self.nms_distance,
                ).to(images.device)
            gate = _keep_gate(scores, ids)
            if self.training and self.stop_task_gradient:
                # Cut only the CE path into the head. Keep the identical forward
                # multiplier and the extractor's gradients through its embeddings.
                gate = gate.detach()
        if feature_teacher is not None:
            with torch.no_grad(), (profile.record_scope("stage2_teacher") if profile else nullcontext()):
                teacher_ids = teacher_topk(cpu_teacher[:, 0], self.k).to(images.device)
                target = feature_teacher(images, teacher["prefix_tokens"], teacher_ids,
                                         return_only_cls=not distill_patches, return_sparse=distill_patches)
        if distill_patches:
            cls, patches = self.extractor(images, teacher["prefix_tokens"], ids, keep_gate=gate,
                                          return_cls_and_sparse=True)
        else:
            cls = self.extractor(
                images, teacher["prefix_tokens"], ids, return_only_cls=True, keep_gate=gate,
            )
        logits = self.classifier(cls).float()
        if feature_teacher is not None:
            if distill_patches:
                with profile.record_scope("stage2_interpolation") if profile else nullcontext():
                    feature_loss = pat_loss(patches, ids, target, teacher_ids)
            else:
                feature_loss = cls_loss(cls, target)
            return logits, map_kl, feature_loss
        if self.native_nms and not self.training:
            # Validation checks logits instead of the training KL.
            logits = logits.masked_fill(~valid, torch.nan)
        if coverage:
            return logits, map_kl, peak_kl
        return logits, map_kl
