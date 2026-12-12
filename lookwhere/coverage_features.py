"""Frozen ADE coverage controls with the same O and G extractor slots as patch swaps."""

import torch

from ablation_features import _select
from coverage_stats import CONTROL_ARMS
from device_utils import amp_autocast, load_state_dict_cpu
from modeling import TokenLearnerSelectorHead
from softwhere_experiment_utils import foveal_maps_at_grid
from swap_features import _GRID_IDS
from transfer_features import TransferFeatures, _GRID
from utils import upsample_grid_nn


class CoverageFeatures(TransferFeatures):
    """Use row-keyed layouts or two additional raw v10 selector head checkpoints.

    Pass device images, CPU patch positions [B, 10] and original CPU long
    manifest rows [B]. Return arm-keyed CPU float features [B, 10, D] and
    sorted CPU long patch IDs [B, 72]. All arms share the recipient's prefix.
    """

    def __init__(self, checkpoint, head, device, *, baseline=None, regularized=None):
        if (baseline is None) != (regularized is None):
            raise ValueError("Supply both baseline and regularized checkpoints or neither")
        super().__init__(checkpoint, head, device)
        self.extra_heads = torch.nn.ModuleDict()
        if baseline is None:
            from coverage_layouts import CoverageLayouts

            self.layouts = CoverageLayouts()
            self.groups = (("J11", "O", "R11", "G"), ("J23", "J47", "R23", "R47"))
        else:
            self.layouts = None
            self.groups = (("B", "O", "C", "G"),)
            for arm, path in (("B", baseline), ("C", regularized)):
                extra = TokenLearnerSelectorHead(
                    dim=self.model.selector.model.embed_dim, num_tokens=4, variant="v10",
                    sr_mode="conv", sr_ratio=self.model.selector.resolution_multiplier,
                )
                extra.load_state_dict(load_state_dict_cpu(path))
                self.extra_heads[arm] = extra.to(device)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, images, positions, rows):
        batch = len(images)
        if not batch or positions.shape != (batch, 10) or positions.device.type != "cpu":
            raise ValueError("Expected nonempty CPU positions of shape [B, 10]")
        if rows.shape != (batch,) or rows.device.type != "cpu" or rows.dtype != torch.long:
            raise ValueError("Expected CPU long manifest rows of shape [B]")

        with torch.autocast(images.device.type, enabled=False):
            selected = self.model.selector(images, fp32_resize=True)
            prefix = selected["prefix_tokens"]
            maps = []
            for head in (self.head, *self.extra_heads.values()):
                head(selected["patch_tokens"])
                maps.append(foveal_maps_at_grid(head, _GRID))
            assert prefix.dtype == torch.float32 and all(m.dtype == torch.float32 for m in maps)
            ids, _ = _select(torch.cat(maps).cpu(), _GRID_IDS.numel())
            own, *continued = ids[1].split(batch)  # F2, shared distance-2 suppression.
            selections = {"O": own, "G": _GRID_IDS.repeat(batch, 1)}
            if self.layouts is not None:
                layouts = self.layouts(rows)
                selections.update((key, layouts[key]) for key in CONTROL_ARMS[2:])
            else:
                selections.update(zip(self.extra_heads, continued, strict=True))

            # The v6e BF16 result is batch-shape sensitive. Always extract four
            # arms together, with O second and G fourth in the first call.
            pixels = images.repeat(4, 1, 1, 1)
            prefixes = prefix.repeat(4, 1, 1)
            queries = positions.clamp_min(0).repeat(4, 1)
            features = {}
            for group in self.groups:
                patches = torch.cat([selections[k] for k in group])
                with amp_autocast(images.device):
                    sparse = self.model.extractor(
                        pixels, prefixes, patches.to(images.device), return_sparse=True,
                    )
                values = upsample_grid_nn(
                    patches, sparse.float().cpu(), _GRID, query_ids=queries, canonical_ties=True,
                )
                features.update(zip(group, values.split(batch), strict=True))
        return {arm: features[arm] for arm in selections}, selections
