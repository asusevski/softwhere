"""Paired LookWhere and SoftWhere feature extraction at 518 px."""

from pathlib import Path

import torch

from device_utils import load_state_dict_cpu
from modeling import LookWhereDownstream, TokenLearnerSelectorHead
from patch_selection import select_per_map_nms_batched
from softwhere_experiment_utils import DEFAULT_HIGH_RES, PATCH_SIZE, foveal_maps_at_grid
from utils import upsample_grid_nn


_GRID = DEFAULT_HIGH_RES // PATCH_SIZE


class TransferFeatures(torch.nn.Module):
    """Share one DINOv2 selector backbone and extractor across all policies.

    Supply lookwhere_dinov2.pt and a raw v10 S=4 convolutional head state
    dict. Set spacing_control=True to also return lookwhere_nms_k{k}
    features using distance-2 NMS on the same single LookWhere MLP map.
    The caller controls inference mode and autocast.
    """

    def __init__(
        self, checkpoint: Path, head: Path, device: torch.device, *, spacing_control: bool = False
    ):
        super().__init__()
        self.spacing_control = spacing_control
        self.model = LookWhereDownstream(
            pretrained_params_path=str(checkpoint),
            high_res_size=DEFAULT_HIGH_RES,
            num_classes=0,
            k=16,  # The wrapper's default is unused. Each call supplies its budgets.
            is_cls=True,
            device=device,
            head_type="mlp",
        )
        self.head = TokenLearnerSelectorHead(
            dim=self.model.selector.model.embed_dim,
            num_tokens=4,
            variant="v10",
            sr_mode="conv",
            sr_ratio=self.model.selector.resolution_multiplier,
        )
        self.head.load_state_dict(load_state_dict_cpu(head))
        self.head.to(device)
        self.eval()

    def forward(
        self, images: torch.Tensor, positions: torch.Tensor, budgets: tuple[int, ...]
    ) -> dict[str, torch.Tensor]:
        """Return CPU float32 features keyed by method and budget, e.g. lookwhere_k16.

        Images are already on the model device. CPU positions [B, 0] request
        [B, D] CLS features. Flat grid positions [B, 10] request [B, 10, D]
        interpolated features, using at least five selected patches.
        """
        selected = self.model.selector(images, fp32_resize=True)
        self.head(selected["patch_tokens"])
        maps = foveal_maps_at_grid(self.head, _GRID).cpu()
        mlp_scores = selected["selector_map"].cpu()
        assert mlp_scores.dtype == maps.dtype == torch.float32, (
            f"Expected FP32 ranking maps, got MLP {mlp_scores.dtype} and foveal {maps.dtype}"
        )
        # Stable sorting gives lower flat indices priority on equal scores.
        order = mlp_scores.argsort(dim=-1, descending=True, stable=True)
        prefix = selected["prefix_tokens"]
        features = {}
        for k in budgets:
            policies = [
                ("lookwhere", order[:, :k].contiguous()),
                ("softwhere", select_per_map_nms_batched(maps, k, _GRID, min_dist=2)),
            ]
            if self.spacing_control:
                spaced = select_per_map_nms_batched(mlp_scores[:, None], k, _GRID, min_dist=2)
                policies.append(("lookwhere_nms", spaced))
            for name, ids in policies:
                indices = ids.to(images.device)
                if positions.shape[1] == 0:
                    cls = self.model.extractor(images, prefix, indices, return_only_cls=True)
                    values = cls.float().cpu()
                else:
                    sparse = self.model.extractor(images, prefix, indices, return_sparse=True)
                    # Break spatial ties by patch ID only after extraction.
                    values = upsample_grid_nn(
                        ids, sparse.float().cpu(), _GRID, query_ids=positions, canonical_ties=True
                    )
                features[f"{name}_k{k}"] = values
        return features
