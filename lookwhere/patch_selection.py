"""Device-local, fixed-budget patch selection for batched foveal maps."""

import torch


def _selection_shape(maps, k, grid, min_dist):
    if maps.ndim != 3 or maps.shape[1] == 0:
        raise ValueError("maps must have shape [B, S, N] with S >= 1")
    batch, num_maps, n = maps.shape
    if not isinstance(grid, int) or grid < 1 or grid * grid != n:
        raise ValueError("grid must be a positive integer with grid * grid == N")
    if not isinstance(k, int) or not 0 <= k <= n:
        raise ValueError("k must be an integer in [0, N]")
    if not isinstance(min_dist, int) or min_dist < 1:
        raise ValueError("min_dist must be a positive integer")
    return batch, num_maps, n


def _priorities(scores: torch.Tensor) -> torch.Tensor:
    """Rank each row from N (best) to 1, reserving 0 for used patches."""
    n = scores.shape[-1]
    order = scores.argsort(dim=-1, descending=True, stable=True)
    ranks = torch.arange(n, 0, -1, device=scores.device, dtype=torch.int32)
    return torch.empty_like(order, dtype=ranks.dtype).scatter_(-1, order, ranks.expand_as(order))


@torch.no_grad()
def select_per_map_nms_batched(
    maps: torch.Tensor, k: int, grid: int, min_dist: int = 2
) -> torch.Tensor:
    """Return unique flat patch indices in selection order, [B, k] long on maps.device.

    Input scores are [B, S, grid * grid] in row-major order. Each map gets
    ceil(k / S) consecutive greedy picks, truncated at k. All maps share
    Chebyshev suppression within an image (distance < min_dist). Once no
    spaced patch remains, fill from the per-patch maximum across maps,
    enforcing uniqueness only. Ties favor lower indices, which can differ
    from the diagnostic selector's unstable sort.

    Pass fixed Python integers for k, grid and min_dist. The greedy loop
    takes k sequential steps across the whole batch, so compiled graph size
    grows with k. This discrete selector does not propagate score gradients.
    """
    batch, num_maps, n = _selection_shape(maps, k, grid, min_dist)
    if k == 0:
        return maps.new_empty((batch, 0), dtype=torch.long)

    per_map = (k + num_maps - 1) // num_maps
    # Any eligible map candidate outranks every fill candidate. Integer
    # priorities also keep masked positions distinct from scores of -inf.
    priorities = _priorities(maps) + n
    fill = _priorities(maps.amax(dim=1))
    blocked = torch.zeros((batch, n), device=maps.device, dtype=torch.bool)
    axis = torch.arange(grid, device=maps.device)
    picks = []
    for step in range(k):
        scores = torch.where(blocked, fill, priorities[:, step // per_map])
        pick = scores.argmax(dim=1, keepdim=True)
        picks.append(pick)
        fill.scatter_(1, pick, 0)

        # Once a row is fully blocked it stays that way for every later map.
        near_y = (axis - pick // grid).abs() < min_dist
        near_x = (axis - pick % grid).abs() < min_dist
        blocked |= (near_y.unsqueeze(2) & near_x.unsqueeze(1)).flatten(1)
    return torch.cat(picks, dim=1)


@torch.no_grad()
def select_per_map_nms_native(
    maps: torch.Tensor, k: int, grid: int, min_dist: int = 2
) -> torch.Tensor:
    """Greedy per-map NMS with the same ordered IDs as select_per_map_nms_batched.

    Only fixed-shape reductions and masks run on the score device. Equal scores
    choose the smallest eligible flat ID. The caller checks score finiteness
    alongside its existing metrics, without synchronizing the selection loop.
    """
    batch, num_maps, n = _selection_shape(maps, k, grid, min_dist)
    if k == 0:
        return maps.new_empty((batch, 0), dtype=torch.long)

    quota = (k + num_maps - 1) // num_maps
    flat = torch.arange(n, dtype=torch.int32, device=maps.device)
    sentinel = flat.new_full((), n)
    axis = torch.arange(grid, dtype=torch.int32, device=maps.device)
    available = torch.ones((batch, n), dtype=torch.bool, device=maps.device)
    # One pick suppresses at most (2d-1)^2 sites. At grid 37, d=2 and
    # k <= 128 no row can exhaust the lattice, so omit all fill operations.
    can_exhaust = (k - 1) * (2 * min_dist - 1) ** 2 >= n
    if can_exhaust:
        unused = available
        aggregate = maps.amax(1)
    if maps.is_floating_point():
        floor = -torch.inf
    else:
        floor = False if maps.dtype == torch.bool else torch.iinfo(maps.dtype).min
    picks = []
    for step in range(k):
        scores = maps[:, step // quota]
        eligible = available
        if can_exhaust:
            spaced = available.any(1, keepdim=True)
            scores = torch.where(spaced, scores, aggregate)
            eligible = torch.where(spaced, available, unused)

        masked = scores.masked_fill(~eligible, floor)
        best = masked.amax(1, keepdim=True)
        # Include the eligibility mask even when every candidate is -inf.
        # As in descending stable argsort, NaNs come first. Keeping their
        # IDs in bounds lets the caller report invalid scores at its next sync.
        winners = eligible & ((scores == best) | masked.isnan())
        pick = torch.where(winners, flat, sentinel).amin(1, keepdim=True)
        picks.append(pick)
        if can_exhaust:
            unused = unused & (flat != pick)
        if min_dist == 1:
            available = available & (flat != pick)
        else:
            row = torch.div(pick, grid, rounding_mode="trunc")
            col = pick - row * grid
            near_y = (axis - row).abs() < min_dist
            near_x = (axis - col).abs() < min_dist
            available = available & ~(near_y.unsqueeze(2) & near_x.unsqueeze(1)).flatten(1)
    return torch.cat(picks, dim=1).long()
