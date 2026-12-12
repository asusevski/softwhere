"""Own, partner and fixed-grid patch locations for paired ADE images."""

import torch

from ablation_features import _select
from device_utils import amp_autocast
from softwhere_experiment_utils import foveal_maps_at_grid
from transfer_features import TransferFeatures, _GRID
from utils import upsample_grid_nn


def _centers(n):
    """Integer form of floor((i + 0.5) * grid / n)."""
    return (2 * torch.arange(n, device="cpu") + 1) * _GRID // (2 * n)


_GRID_IDS = (_centers(8)[:, None] * _GRID + _centers(9)).flatten()


class SwapFeatures(TransferFeatures):
    """Extract O/S/G features for adjacent reciprocal pairs in recipient order.

    The caller supplies no_grad, device images and CPU positions [B, 10].
    Return CPU float32 features [B, 10, D] and sorted long patch IDs [B, 72].
    """

    def forward(self, images, positions):
        batch = len(images)
        if not batch or batch % 2:
            raise ValueError("Expected an even, nonempty batch of adjacent image pairs")
        if positions.shape != (batch, 10) or positions.device.type != "cpu":
            raise ValueError("Expected CPU positions of shape [B, 10]")

        with torch.autocast(images.device.type, enabled=False):
            selected = self.model.selector(images, fp32_resize=True)
            prefix = selected["prefix_tokens"]
            self.head(selected["patch_tokens"])
            maps = foveal_maps_at_grid(self.head, _GRID).cpu()
            assert maps.dtype == prefix.dtype == torch.float32
            ids, _ = _select(maps, _GRID_IDS.numel())
            own = ids[1]  # F2, with shared distance-2 suppression across four maps.
            swapped = own.reshape(batch // 2, 2, -1).flip(1).flatten(0, 1)
            selections = {"O": own, "S": swapped, "G": _GRID_IDS.repeat(batch, 1)}

            # Only the IDs move between paired images. All three arms use the
            # recipient's pixels, FP32 prefix and sampled query locations.
            # Changing the extractor batch from 4B to 3B perturbs BF16 embeddings
            # on v6e. Match the original ablation's F2 slot (second group of
            # four). The first group is padding and never enters scoring.
            patches = torch.cat([own, own, swapped, selections["G"]])
            with amp_autocast(images.device):
                sparse = self.model.extractor(
                    images.repeat(4, 1, 1, 1), prefix.repeat(4, 1, 1),
                    patches.to(images.device), return_sparse=True,
                )
            values = upsample_grid_nn(
                patches, sparse.float().cpu(), _GRID,
                query_ids=positions.clamp_min(0).repeat(4, 1), canonical_ties=True,
            )
        return dict(zip(selections, values[batch:].split(batch), strict=True)), selections
