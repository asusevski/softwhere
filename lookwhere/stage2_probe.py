"""Paired epoch-two replay of the Stage 2 resolution change, without updates."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from device_utils import amp_autocast
from patch_selection import select_per_map_nms_batched, select_per_map_nms_native
from stage2_model import _GRID, _keep_gate


@torch.no_grad()
def paired_forward(model, images, *, classify, scope=None):
    """Return CPU selections and spatial KL per image, plus optional class IDs.

    Both grids share frozen tokens. Keep the original batch size, NMS order
    and gate on each independent classifier call for parity with Stage2Model.
    An optional scope(name) context manager controls diagnostic timing and sync.
    """
    batch = len(images)
    if model.training or not batch or type(model.k) is not int or not 1 <= model.k <= _GRID**2:
        raise ValueError("Expected an eval model, nonempty batch and valid patch budget")

    if scope is None:
        scope = nullcontext
    with torch.autocast(images.device.type, enabled=False):
        with scope("transport_selector"):
            teacher = model.selector(images.float(), fp32_resize=True)
            mlp = teacher["selector_map"]
            maps = [model.maps(teacher["patch_tokens"], r) for r in (18, 37)]
        if (mlp.shape != (batch, _GRID**2) or mlp.dtype != torch.float32 or
                any(m.shape != (batch, 4, _GRID**2) or m.dtype != torch.float32 for m in maps)):
            raise ValueError("Expected one FP32 teacher map and four FP32 student maps per grid")

        native = getattr(model, "native_nms", False)
        with scope("transport_nms"):
            groups = (mlp[:, None], *maps)
            if native:
                # Check every channel before taking maxima, including hidden nonfinite scores.
                valid = torch.stack([torch.isfinite(group).all() for group in groups]).all()
                select = select_per_map_nms_native
            else:
                host = torch.cat(groups, dim=1).cpu()
                valid = torch.isfinite(host).all()
                groups = host.split((1, 4, 4), dim=1)
                select = select_per_map_nms_batched
            picks = [select(group, model.k, _GRID, min_dist=2) for group in groups]
            # Keep the original device IDs for extraction. Only the IDs and
            # one validity bit need to leave the device on the native path.
            result = {key: ids.cpu() for key, ids in zip(("nms", "ids18", "ids37"), picks, strict=True)}
            if not valid:
                raise ValueError("Nonfinite Stage 2 selection scores")

        target = F.softmax(mlp, dim=-1)
        for r, student, ids in zip((18, 37), maps, picks[1:], strict=True):
            scores = student.amax(dim=1)
            kl = F.kl_div(F.log_softmax(scores, dim=-1), target, reduction="none").sum(-1).cpu()
            if not torch.isfinite(kl).all():
                raise ValueError(f"Nonfinite KL at resolution {r}")
            result[f"kl{r}"] = kl
            if classify:
                indices = ids if native else ids.to(images.device)
                gate = _keep_gate(scores, indices)
                with scope(f"transport_extractor{r}"), amp_autocast(images.device):
                    cls = model.extractor(
                        images, teacher["prefix_tokens"], indices, return_only_cls=True, keep_gate=gate,
                    )
                    logits = model.classifier(cls).float().cpu()
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite classifier logits at resolution {r}")
                result[f"pred{r}"] = logits.argmax(-1)
        return result
