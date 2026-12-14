"""ADE20K validation small semantic-component recall for the Stage 2 pilot."""

import hashlib
import math
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from device_utils import all_reduce_sum
from patch_selection import native_selector, select_per_map_nms_batched
from softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE, connected_components, image_transform
from transfer_data import _patch_modes


_GRID = DEFAULT_HIGH_RES // PATCH_SIZE
_VAL_IMAGES = 2000
DIAGNOSTIC_FIELDS = (
    "diagnostic_images", "mean_pairwise_jaccard", "peak_collision_fraction",
    "mean_normalized_entropy", "crowded_images", "crowded_components",
    "crowded_hits", "crowded_recall_pct",
)


class _Validation(Dataset):
    padding_dtype = torch.float32

    def __init__(self, root):
        folder = Path(root) / "images" / "validation"
        masks = Path(root) / "annotations" / "validation"
        self.images = sorted(folder.glob("*.jpg"))
        self.masks = [masks / p.with_suffix(".png").name for p in self.images]
        if len(self.images) != _VAL_IMAGES or self.masks != sorted(masks.glob("*.png")):
            raise ValueError(f"Expected {_VAL_IMAGES} paired ADE validation images and masks")
        ids = "\n".join(f"validation/{p.name}" for p in self.images)
        self.sha256 = hashlib.sha256(ids.encode()).hexdigest()
        self.transform = image_transform()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, row):
        if row >= len(self):  # Static padding without reading or counting a real row twice.
            return torch.zeros(3, DEFAULT_HIGH_RES, DEFAULT_HIGH_RES, dtype=self.padding_dtype), row, []
        with Image.open(self.images[row]) as rgb, Image.open(self.masks[row]) as mask:
            if rgb.size != mask.size:
                raise ValueError(f"Image and mask sizes differ for {self.images[row].name}")
            image = self.transform(rgb.convert("RGB"))
            comps = connected_components(_patch_modes(mask), 3, 25)
        return image, row, comps if len(comps) >= 3 else []


def _collate(batch):
    images, rows, components = zip(*batch)
    return torch.stack(images), rows, components


def validation_loader(ctx, root, batch_size, workers):
    """Shard unshuffled validation rows, padding the last global batch with blanks."""
    data = _Validation(root)
    step = batch_size * ctx.world_size
    rows = range(ctx.rank, math.ceil(len(data) / step) * step, ctx.world_size)
    return DataLoader(data, sampler=rows, batch_size=batch_size, num_workers=workers,
                      prefetch_factor=1 if workers else None,
                      pin_memory=ctx.device.type == "cuda", collate_fn=_collate,
                      generator=torch.Generator(device="cpu").manual_seed(42))


def _map_diagnostics(scores, k):
    """Per-image redundancy before NMS on the same finite CPU scores.

    Each map independently ranks k/S sites, lower flat ID first on ties.
    Average Jaccard over unordered map pairs. A collision means any pair
    shares its peak. Entropy uses the spatial softmax as in the KL loss.
    """
    _, width, sites = scores.shape
    if k % width or not 1 <= k <= sites:
        raise ValueError("Diagnostics require an equal positive quota per map")
    quota = k // width
    ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :quota]
    left, right = torch.triu_indices(width, width, offset=1)
    masks = torch.zeros_like(scores, dtype=torch.float64).scatter_(2, ids, 1)
    common = (masks @ masks.transpose(1, 2))[:, left, right]
    jaccard = (common / (2 * quota - common)).mean(1)
    collision = (ids[:, left, 0] == ids[:, right, 0]).any(1)
    log_p = scores.double().log_softmax(-1)
    entropy = -(log_p.exp() * log_p).sum(-1).mean(1) / math.log(sites)
    return torch.stack((jaccard, collision, entropy), 1).float()


def _selections(model, images, k, *, diagnostics=False):
    with torch.autocast(images.device.type, enabled=False):
        selected = model.selector(images, fp32_resize=True)
        maps = model.maps(selected["patch_tokens"], _GRID)
        mlp = selected["selector_map"]
    # Follow the trained student policy. The reference stays fixed at D2.
    distance = getattr(model, "nms_distance", 2)
    width = getattr(model, "foveas", 4)
    if (maps.dtype != torch.float32 or mlp.dtype != torch.float32
            or maps.shape != (len(images), width, _GRID**2) or mlp.shape != (len(images), _GRID**2)):
        raise ValueError(f"Expected {width} FP32 foveal maps and one FP32 LookWhere map per image")
    if getattr(model, "native_nms", False):
        valid = torch.isfinite(maps).all((1, 2)) & torch.isfinite(mlp).all(1)
        select = native_selector(model)
        student = select(maps, k, _GRID, min_dist=distance)
        control = select(mlp[:, None], k, _GRID, min_dist=2)
        # Merge validity with the IDs already needed by the host component scorer.
        rows = torch.cat((student, control, valid[:, None].long()), dim=1).cpu()
        if not rows[:, -1].all():
            raise ValueError("Nonfinite ADE selection scores")
        picks = [rows[:, :k].tolist(), rows[:, k:2*k].tolist()]
        if diagnostics:
            picks.append(_map_diagnostics(maps.cpu(), k))
        return picks
    scores = torch.cat((maps, mlp[:, None]), dim=1).cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite ADE selection scores")
    student = scores[:, :width]
    picks = [select_per_map_nms_batched(student, k, _GRID, min_dist=distance).tolist(),
             select_per_map_nms_batched(scores[:, width:], k, _GRID, min_dist=2).tolist()]
    if diagnostics:
        picks.append(_map_diagnostics(student, k))
    return picks


@torch.no_grad()
def evaluate_recall(model, ctx, root, batch_size, workers, k=72):
    """Run on all ranks with the bare eval model. Return ordered counts on rank zero.

    A hit covers one or more patches of a nonvoid 4-connected same-class region
    of 3–25 patches. Images with fewer than three such regions have zero counts.
    The historical macro average gives each eligible image equal weight.
    Fresh heads report map statistics on all real images, even those with
    no regions, and pooled recall for images with at least six components.
    SHA-256 covers sorted validation/<filename>.jpg IDs joined with LF.
    """
    if model.training or batch_size < 1 or workers < 0 or type(k) is not int or not 1 <= k <= _GRID**2:
        raise ValueError("Expected an eval model, positive batch size and budget, and nonnegative workers")
    loader = validation_loader(ctx, root, batch_size, workers)
    data = loader.dataset
    # Small integer counts are exact in FP32, including the ownership sentinel.
    diagnostics = getattr(model, "fresh_head", False)
    counts = torch.zeros(len(data), 7 if diagnostics else 4, dtype=torch.float32)
    for images, indices, components in loader:
        batch = _selections(model, images.to(ctx.device), k, diagnostics=diagnostics)
        ours, control = batch[:2]
        for row, (i, comps, a, b) in enumerate(zip(indices, components, ours, control, strict=True)):
            if i < len(data):
                a, b = set(a), set(b)
                hits = sum(not comp.isdisjoint(a) for comp in comps)
                nms_hits = sum(not comp.isdisjoint(b) for comp in comps)
                counts[i, :4] += counts.new_tensor([hits, len(comps), nms_hits, 1])
                if diagnostics:
                    counts[i, 4:] = batch[2][row]

    counts = all_reduce_sum(counts.to(ctx.device)).cpu()
    if not (counts[:, 3] == 1).all():
        raise RuntimeError("ADE validation rows must be counted exactly once")
    if not ctx.is_main:
        return None
    hits, totals, nms_hits = counts[:, :3].T.long().tolist()
    eligible = counts[counts[:, 1] > 0, :3].double()
    macro = [None, None]
    if len(eligible):
        macro = (100 * eligible[:, (0, 2)] / eligible[:, 1:2]).mean(0).tolist()
    result = dict(sha256=data.sha256, hits=hits, totals=totals, nms_hits=nms_hits,
                  eligible_images=len(eligible), macro_recall_pct=macro[0], nms_macro_recall_pct=macro[1])
    if diagnostics:
        jaccard, collisions, entropy = counts[:, 4:].double().mean(0).tolist()
        crowded = counts[counts[:, 1] >= 6, :2]
        covered, total = crowded.long().sum(0).tolist()
        result.update(diagnostic_images=len(data), mean_pairwise_jaccard=jaccard,
                      peak_collision_fraction=collisions, mean_normalized_entropy=entropy,
                      crowded_images=len(crowded), crowded_components=total, crowded_hits=covered,
                      crowded_recall_pct=100 * covered / total if total else 0.0)
    return result
