"""Frozen ADE selector ablation with a shared extractor and paired precision replay."""

from itertools import batched
from pathlib import Path

import torch

from ablation_stats import ARMS, SEEDS
from device_utils import amp_autocast
from modeling import TokenLearnerSelectorHead
from softwhere_experiment_utils import foveal_maps_at_grid
from transfer_features import TransferFeatures, _GRID
from utils import upsample_grid_nn


_ARMS_PER_CALL = 4


def _neighborhoods(grid):
    """Flat IDs of the 3x3 neighborhood, repeating edge IDs at boundaries."""
    axis = torch.arange(grid)
    near = (axis[:, None] + torch.arange(-1, 2)).clamp(0, grid - 1)
    return (near[:, None, :, None] * grid + near[None, :, None, :]).reshape(grid * grid, 9)


_NEIGHBORS = _neighborhoods(_GRID)


def _select(maps: torch.Tensor, budget: int):
    """Pick from CPU [rows, 4, 1369] maps for both distances in one greedy loop.

    Rows combine precision, head family and image. Distance 1 removes only
    the winner. Distance 2 additionally blocks its eight neighbors. Each
    map inherits the previous map's exclusions. No aggregate fill is allowed.
    """
    rows, channels, n = maps.shape
    if not 5 <= budget <= n:
        raise ValueError("budget must allow five interpolation neighbors and fit the grid")
    if not torch.isfinite(maps).all():
        raise ValueError("Nonfinite ranking scores")
    quota = (budget + channels - 1) // channels
    blocked = torch.zeros(2, rows, n, dtype=torch.bool)
    ties = torch.zeros(2, rows, 1, dtype=torch.long)
    picks = []
    for scores in maps.unbind(1):
        eligible = scores.expand(2, -1, -1).masked_fill(blocked, -torch.inf)
        for _ in range(min(quota, budget - len(picks))):
            # max returns the first flat ID on ties. Check the runner-up
            # before suppressing neighbors, including ties at quota boundaries.
            best, pick = eligible.max(-1, keepdim=True)
            eligible.scatter_(-1, pick, -torch.inf)
            ties += eligible.amax(-1, keepdim=True) == best
            eligible[1].scatter_(1, _NEIGHBORS[pick[1, :, 0]], -torch.inf)
            picks.append(pick)
        blocked = eligible.isneginf()
    # Exhaustion persists across maps. At k <= 128 even 9*k < 1369.
    if best.isneginf().any():
        raise ValueError("NMS exhausted the grid before reaching the requested budget")
    return torch.cat(picks, -1).sort(dim=-1).values, ties.squeeze(-1)


class AblationFeatures(TransferFeatures):
    """Return (features, selections, ties) keyed by precision/arm for one budget.

    The caller supplies no_grad, device images and CPU flat ADE positions.
    Each output is on CPU with shape [B,10,D], [B,k] or [B], respectively.
    """

    def __init__(self, checkpoint: Path, head: Path, device: torch.device):
        # Include the pretrained components' temporary initialization in the
        # fork so constructing the probe leaves the caller's CPU RNG intact.
        with torch.random.fork_rng(devices=[]):
            super().__init__(checkpoint, head, device)
            self.untrained = torch.nn.ModuleList()
            for seed in SEEDS:
                torch.random.default_generator.manual_seed(seed)
                with torch.device("cpu"):
                    control = TokenLearnerSelectorHead(
                        dim=self.model.selector.model.embed_dim, num_tokens=4,
                        variant="v10", sr_mode="conv",
                        sr_ratio=self.model.selector.resolution_multiplier,
                    )
                self.untrained.append(control.to(device))
        self.eval()

    def _maps(self, images):
        selected = self.model.selector(images, fp32_resize=True)
        foveal = []
        for head in (self.head, *self.untrained):
            head(selected["patch_tokens"])
            foveal.append(foveal_maps_at_grid(head, _GRID))
        mlp = selected["selector_map"]
        assert mlp.dtype == torch.float32 and all(m.dtype == torch.float32 for m in foveal)
        # Compute the aggregate only after resizing all four trained maps.
        aggregate = foveal[0].amax(1, keepdim=True)
        families = [mlp[:, None].expand_as(foveal[0]), aggregate.expand_as(foveal[0]), *foveal]
        return torch.cat(families).cpu(), selected["prefix_tokens"]

    def forward(self, images, positions, budget, *, replay=True):
        device = images.device
        with torch.autocast(device.type, enabled=False):
            primary, prefix = self._maps(images)
            assert prefix.dtype == torch.float32
            maps = {"fp32": primary}
            if replay:
                # The shared AMP helper deliberately leaves CPU training in FP32.
                autocast = (torch.autocast("cpu", dtype=torch.bfloat16) if device.type == "cpu"
                            else amp_autocast(device, dtype=torch.bfloat16))
                with autocast:
                    maps["bf16"], _ = self._maps(images)

            ids, counts = _select(torch.cat(list(maps.values())), budget)
            selections, ties = {}, {}
            # Each family (L, A, F and each U seed) contributes one image
            # batch per distance, in the paired order defined by ARMS.
            row = 0
            for precision in maps:
                for pair in batched(ARMS, 2):
                    rows = slice(row, row + len(images))
                    for index, arm in enumerate(pair):
                        key = f"{precision}/{arm}"
                        selections[key] = ids[index, rows]
                        ties[key] = counts[index, rows]
                    row += len(images)

            # Keep a fixed extractor batch size across all arms and both passes.
            batch_images = images.repeat(_ARMS_PER_CALL, 1, 1, 1)
            batch_prefix = prefix.repeat(_ARMS_PER_CALL, 1, 1)
            queries = positions.clamp_min(0).repeat(_ARMS_PER_CALL, 1)
            features = {}
            with amp_autocast(device):
                for group in batched(selections, _ARMS_PER_CALL):
                    patches = torch.cat([selections[key] for key in group])
                    sparse = self.model.extractor(
                        batch_images, batch_prefix, patches.to(device), return_sparse=True
                    )
                    values = upsample_grid_nn(
                        patches, sparse.float().cpu(), _GRID, query_ids=queries, canonical_ties=True
                    )
                    features.update(zip(group, values.split(len(images)), strict=True))
        return features, selections, ties
