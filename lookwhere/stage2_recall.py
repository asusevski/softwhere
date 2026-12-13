"""ADE20K validation small semantic-component recall for the Stage 2 pilot."""

import hashlib
import math
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from device_utils import all_reduce_sum
from patch_selection import select_per_map_nms_batched
from softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE, connected_components, image_transform
from transfer_data import _patch_modes


_GRID = DEFAULT_HIGH_RES // PATCH_SIZE
_VAL_IMAGES = 2000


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


def _selections(model, images, k):
    with torch.autocast(images.device.type, enabled=False):
        selected = model.selector(images, fp32_resize=True)
        maps = model.maps(selected["patch_tokens"], _GRID)
        mlp = selected["selector_map"]
    if (maps.dtype != torch.float32 or mlp.dtype != torch.float32
            or maps.shape != (len(images), 4, _GRID**2) or mlp.shape != (len(images), _GRID**2)):
        raise ValueError("Expected four FP32 foveal maps and one FP32 LookWhere map per image")
    scores = torch.cat((maps, mlp[:, None]), dim=1).cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite ADE selection scores")
    return [select_per_map_nms_batched(policy, k, _GRID, min_dist=2).tolist()
            for policy in (scores[:, :4], scores[:, 4:])]


@torch.no_grad()
def evaluate_recall(model, ctx, root, batch_size, workers, k=72):
    """Run on all ranks with the bare eval model. Return ordered counts on rank zero.

    A hit covers one or more patches of a nonvoid 4-connected same-class region
    of 3–25 patches. Images with fewer than three such regions have zero counts.
    The historical macro average gives each eligible image equal weight.
    SHA-256 covers sorted validation/<filename>.jpg IDs joined with LF.
    """
    if model.training or batch_size < 1 or workers < 0 or type(k) is not int or not 1 <= k <= _GRID**2:
        raise ValueError("Expected an eval model, positive batch size and budget, and nonnegative workers")
    loader = validation_loader(ctx, root, batch_size, workers)
    data = loader.dataset
    # Small integer counts are exact in FP32, including the ownership sentinel.
    counts = torch.zeros(len(data), 4, dtype=torch.float32)
    for images, indices, components in loader:
        ours, control = _selections(model, images.to(ctx.device), k)
        for i, comps, a, b in zip(indices, components, ours, control, strict=True):
            if i < len(data):
                a, b = set(a), set(b)
                hits = sum(not comp.isdisjoint(a) for comp in comps)
                nms_hits = sum(not comp.isdisjoint(b) for comp in comps)
                counts[i] += counts.new_tensor([hits, len(comps), nms_hits, 1])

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
    return dict(sha256=data.sha256, hits=hits, totals=totals, nms_hits=nms_hits,
                eligible_images=len(eligible), macro_recall_pct=macro[0], nms_macro_recall_pct=macro[1])
