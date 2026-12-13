"""Stage 2 feature objectives on frozen LookWhere and gated student outputs."""

import torch
import torch.nn.functional as F


def teacher_topk(scores, k):
    """Plain LookWhere on the host. Stable ties favor smaller row-major IDs."""
    if scores.device.type != "cpu" or scores.ndim != 2 or not 0 < k <= scores.size(1):
        raise ValueError("Expected host [B, N] scores and a valid teacher budget")
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite feature teacher scores")
    return scores.argsort(dim=1, descending=True, stable=True)[:, :k].contiguous()


def cls_loss(student, teacher):
    """Mean cosine distance between pre-classifier extractor CLS vectors."""
    with torch.autocast(student.device.type, enabled=False):
        s = F.normalize(student.float(), dim=-1)
        t = F.normalize(teacher.detach().float(), dim=-1)
        return 1.0 - (s * t).sum(-1).mean()


def dense_features(ids, values, grid=37):
    """Canonical five-neighbor interpolation to flat [B, grid**2, D] in FP32.

    Both selectors supply unique IDs. Choose neighbors by squared distance,
    then flat ID. A dense weight matrix avoids a [B, 1369, 5, D] gather.
    """
    if (ids.ndim != 2 or values.ndim != 3 or ids.shape != values.shape[:2]
            or ids.size(1) < 5 or grid != 37):
        raise ValueError("Expected aligned [B, K] IDs and [B, K, D] features on grid 37 with K >= 5")
    with torch.autocast(values.device.type, enabled=False):
        # Keep the reduction order independent of the original selection order.
        neg_ids, order = (-ids.float()).topk(ids.size(1), dim=1)
        sites = -neg_ids.to(torch.int32)[:, None, :]
        coords = torch.arange(grid**2, dtype=torch.int32, device=ids.device)[None, :, None]
        dy = coords // grid - sites // grid
        dx = coords % grid - sites % grid
        squared = dy * dy + dx * dx
        # Every integer key is unique per query and fits exactly in FP32.
        priority = -(squared * (grid**2) + sites).float()
        cutoff = priority.topk(5, dim=2).values[:, :, -1:]
        inverse = 1.0 / (squared.float().sqrt() + 1e-8)
        weights = torch.where(priority >= cutoff, inverse, 0.0)
        weights = weights / weights.sum(dim=2, keepdim=True)
        batch = torch.arange(ids.size(0), device=ids.device)[:, None]
        return torch.bmm(weights, values.float()[batch, order])


def pat_loss(student, student_ids, teacher, teacher_ids):
    """Mean squared error at matching spatial coordinates, including unselected sites."""
    with torch.autocast(student.device.type, enabled=False):
        target = dense_features(teacher_ids, teacher.detach())
        return F.mse_loss(dense_features(student_ids, student), target)
