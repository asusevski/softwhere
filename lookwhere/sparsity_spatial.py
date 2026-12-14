"""Untimed ADE20K validation diagnostics for the paired Stage 2 sparsity sweep."""

import hashlib
import json
from contextlib import nullcontext

import torch

from device_utils import all_reduce_sum, amp_autocast
import distance_protocol as distance
from distillation_protocol import GROUPS as DISTILLATION_GROUPS
from sparsity_scores import COVERAGE_SOURCES, QUOTA_SOURCES, SPARSITY_SOURCES, TASK_GRADIENT_SOURCES
import stage2_recall as recall
from transfer_features import _GRID


_CONTROLS = ("lookwhere", "lookwhere_nms", "grid")
_COUNTS = ("hits", "totals", "teacher_overlap", "grid_overlap", "spacing_violations")
_MAPS = ("pairwise_jaccard", "peak_collision", "normalized_entropy")
_QUOTA = ("pre_teacher_hits", "quota_teacher_hits", "quota_unique", "retained_teacher_hits")


def _study_heads(policies):
    for labels in (SPARSITY_SOURCES, COVERAGE_SOURCES, QUOTA_SOURCES, TASK_GRADIENT_SOURCES,
                   *DISTILLATION_GROUPS):
        heads = {f"{label}_d2": label for label in labels}
        if len(policies) == len(_CONTROLS) + len(heads) and set(policies) == {*_CONTROLS, *heads}:
            return heads
    for labels in distance.SOURCE_GROUPS:
        heads = {f"{label}_d{d}": label for label in labels for d in distance.DISTANCES}
        if set(policies) == {*_CONTROLS, "lookwhere_d3", *heads} and len(policies) == len(heads) + 4:
            return heads
    raise ValueError("Expected the seven, eleven or twelve distance-2 study policies or the full distance matrix")


def _quota_rows(scores, teacher, picks):
    """Count exact teacher IDs on the full mask pass before and after the quota.

    The shared greedy selector can replace suppressed sites. Track the intersection
    with the quota set separately, so replacements cannot hide lost teacher hits.
    The first two rankings are diagnostics, not intermediate NMS states.
    """
    if scores.shape[1:] != (4, _GRID**2) or picks.size(1) != 72:
        raise ValueError("Quota diagnostics require four 37x37 maps and 72 picks")
    pre = scores.amax(1).argsort(dim=-1, descending=True, stable=True)[:, :72]
    by_map = scores.argsort(dim=-1, descending=True, stable=True)[:, :, :18]
    union = torch.zeros_like(teacher).scatter_(1, by_map.flatten(1), True)
    matched = teacher & union
    return torch.stack((teacher.gather(1, pre).sum(1), matched.sum(1), union.sum(1),
                        matched.gather(1, picks).sum(1)), dim=1).float()


_REPLAY = ("quota_dropped", "replacements", *(f"map{i}_picks" for i in range(4)))


def _replay_rows(scores, picks, *, score_merge, audit, indices, name):
    """Check ordered TPU choices against host replay outside the timed evaluation.

    A suppressed site here is an *original* top-18 site missing from the final union.
    The same site proposed by multiple maps only counts once. Keep IDs for auditing.
    """
    from patch_selection import select_per_map_nms_batched, select_score_merge

    if score_merge:
        expected, owners = select_score_merge(scores, 72, _GRID, 2, return_maps=True)
    else:
        expected = select_per_map_nms_batched(scores, 72, _GRID, 2)
        owners = (torch.arange(72) // 18).expand_as(expected)
    if not torch.equal(picks, expected):
        raise ValueError(f"Ordered selection disagrees with host replay for {name}")
    allocations = (owners[:, :, None] == torch.arange(4)).sum(1)
    if not (allocations == 18).all():
        raise ValueError(f"Expected 18 picks per map for {name}")
    slots = scores.argsort(dim=-1, descending=True, stable=True)[:, :, :18].flatten(1)
    rows = []
    for index, score, initial, actual, order in zip(
            indices, scores, slots.tolist(), picks.tolist(), owners.tolist(), strict=True):
        dropped = sorted(set(initial) - set(actual))
        added = sorted(set(actual) - set(initial))
        rows.append((len(dropped), len(added)))
        audit.write(json.dumps(dict(
            image=int(index), method=name, maps_sha256=hashlib.sha256(score.contiguous().numpy()).hexdigest(),
            dropped=dropped, replacements=added, selected=actual, owners=order,
        ), separators=(",", ":")) + "\n")
    return torch.cat((torch.tensor(rows), allocations), dim=1).float()


def _batch_rows(ids, maps, components, batch_size, k, *, audit=None, indices=None, score_merge=False):
    # stage2_spacing imports the transfer CLI. Import its CPU helper only at runtime.
    from stage2_spacing import fallback_counts

    heads = _study_heads(ids)
    crossed = "lookwhere_d3" in ids
    if set(maps) != set(heads.values()):
        raise ValueError("Expected all seven, eleven or twelve spatial policies and their learned heads")
    for picks in ids.values():
        if (picks.device.type != "cpu" or picks.dtype != torch.long or picks.shape != (batch_size, k)
                or ((picks < 0) | (picks >= _GRID**2)).any()
                or (picks.sort(1).values.diff(dim=1) == 0).any()):
            raise ValueError("Expected a full budget of unique valid patch IDs")

    n = len(components)
    totals = torch.tensor([len(regions) for regions in components], dtype=torch.long)

    def mask(name):
        return torch.zeros((n, _GRID**2), dtype=torch.bool).scatter_(1, ids[name][:n], True)

    teacher, grid = mask("lookwhere_nms"), mask("grid")
    for name in ids:
        picks = ids[name][:n]
        hits = []
        for row, regions in zip(picks.tolist(), components, strict=True):
            chosen = set(row)
            hits.append(sum(not region.isdisjoint(chosen) for region in regions))
        # At D3 greedy suppression may exhaust all eligible sites. Count
        # fallback picks and still check their ordered IDs against replay.
        spacing = int(name[-1]) if crossed and name not in _CONTROLS else 2
        violations = fallback_counts(picks, spacing)
        if spacing == 2 and (name == "lookwhere_nms" or name in heads) and violations.any():
            raise ValueError(f"Unexpected distance-2 spacing violation in {name}")
        values = torch.stack((torch.tensor(hits), totals, teacher.gather(1, picks).sum(1),
                              grid.gather(1, picks).sum(1), violations), dim=1).float()
        if name in heads:
            scores = maps[heads[name]]
            if (scores.ndim != 3 or scores.shape[0] != batch_size or scores.shape[2] != _GRID**2
                    or scores.shape[1] < 2 or scores.dtype != torch.float32 or scores.device.type != "cpu"
                    or not torch.isfinite(scores).all()):
                raise ValueError("Expected finite FP32 learned maps for each spatial policy")
            values = torch.cat((values, recall._map_diagnostics(scores[:n], k)), dim=1)
            if crossed or tuple(heads.values()) in DISTILLATION_GROUPS:
                # Replay on the untimed mask pass. Each consecutive group of
                # 18 picks must match its map's greedy selection exactly.
                from patch_selection import select_per_map_nms_batched
                if (scores.size(1) != 4 or k != 72
                        or not torch.equal(picks, select_per_map_nms_batched(scores[:n], k, _GRID, spacing))):
                    raise ValueError(f"Incorrect ordered map allocation for {name}")
            if len(heads) == len(QUOTA_SOURCES):
                values = torch.cat((values, _quota_rows(scores[:n], teacher, picks)), dim=1)
                if audit is not None:
                    replay = _replay_rows(scores[:n], picks, score_merge=score_merge, audit=audit,
                                          indices=indices, name=name)
                    values = torch.cat((values, replay), dim=1)
        yield name, values


def _summarize(table, k):
    rows = table[:, :len(_COUNTS)].long().T
    hits, totals, teacher, grid, violations = rows
    crowded = totals >= 6
    covered, total = hits.sum().item(), totals.sum().item()
    dense_hits, dense_total = hits[crowded].sum().item(), totals[crowded].sum().item()
    sites = len(table) * k
    scores = dict(
        spatial_images=len(table), spatial_eligible_images=(totals > 0).sum().item(),
        spatial_hits=covered, spatial_components=total,
        spatial_recall_pct=100 * covered / total if total else 0.0,
        spatial_crowded_images=crowded.sum().item(), spatial_crowded_hits=dense_hits,
        spatial_crowded_components=dense_total,
        spatial_crowded_recall_pct=100 * dense_hits / dense_total if dense_total else 0.0,
        spatial_teacher_overlap_pct=100 * teacher.sum().item() / sites,
        spatial_grid_overlap_pct=100 * grid.sum().item() / sites,
        spatial_spacing_violation_pct=100 * violations.sum().item() / sites,
    )
    counts = {f"spatial_{key}": column.tolist() for key, column in zip(_COUNTS, rows, strict=True)}
    end = len(_COUNTS) + len(_MAPS)
    if table.size(1) > len(_COUNTS):
        diagnostics = table[:, len(_COUNTS):end].double()
        jaccard, collision, entropy = diagnostics.mean(0).tolist()
        scores.update(spatial_mean_pairwise_jaccard=jaccard, spatial_peak_collision_fraction=collision,
                      spatial_mean_normalized_entropy=entropy)
        for key, column in zip(_MAPS, diagnostics.T, strict=True):
            counts[f"spatial_{key}"] = column.long().tolist() if key == "peak_collision" else column.tolist()
    if table.size(1) > end:
        fields = _QUOTA if table.size(1) == end + len(_QUOTA) else _QUOTA + _REPLAY
        for key, column in zip(fields, table[:, end:].long().T, strict=True):
            counts[f"spatial_{key}"] = column.tolist()
            scores[f"spatial_{key.removesuffix('_hits')}_pct"] = 100 * column.sum().item() / sites
    return scores, counts


@torch.no_grad()
def evaluate_spatial(model, ctx, root, batch_size, workers, k, *, audit_dir=None):
    """Run the full, padded ADE validation pass on every rank without extraction.

    Return (scores, counts) keyed by policy_kK on rank zero and None elsewhere.
    Pool component hits over eligible images (at least three regions) and the
    crowded subset (at least six). Empty denominators have zero recall.
    Overlap is intersection size divided by k, relative to distance-2 LookWhere
    and grid. A violation is a pick closer to an earlier pick than the requested
    Chebyshev distance (D2 for the three original controls). These statistics
    and pre-NMS map diagnostics use every real image.
    """
    if (model.training or type(k) is not int or k not in (16, 72, 128)
            or type(batch_size) is not int or batch_size < 1 or type(workers) is not int or workers < 0):
        raise ValueError("Expected an eval model, positive batch size, nonnegative workers and k=16, 72 or 128")
    policies = tuple(model.methods)
    heads = _study_heads(policies)
    loader = recall.validation_loader(ctx, root, batch_size, workers)
    n = len(loader.dataset)
    if n != recall._VAL_IMAGES or not n:
        raise ValueError("Expected the full ADE validation split")

    owners = torch.zeros(n, 1, dtype=torch.float32)
    width = len(_MAPS) + (len(_QUOTA) if len(heads) == len(QUOTA_SOURCES) else 0)
    if audit_dir is not None:
        if len(heads) != len(QUOTA_SOURCES) or k != 72:
            raise ValueError("Merge replay requires the 72-patch quota study")
        width += len(_REPLAY)
    tables = {name: torch.zeros(n, len(_COUNTS) + (width if name in heads else 0),
                                dtype=torch.float32) for name in policies}
    sink = (audit_dir / f"selections-{ctx.rank}.jsonl").open("x") if audit_dir is not None else nullcontext()
    with sink as audit:
        for step, (images, indices, components) in enumerate(loader):
            start = step * batch_size * ctx.world_size + ctx.rank
            expected = start + torch.arange(batch_size) * ctx.world_size
            if (len(images) != batch_size or len(components) != batch_size
                    or not torch.equal(torch.as_tensor(indices), expected)):
                raise ValueError("Expected full, unshuffled ADE validation batches including padding")
            # Every rank selects the same static batch shape, even for an all-padding tail.
            with amp_autocast(ctx.device):
                ids, maps = model.spatial_selections(images.to(ctx.device), k)
            rows = expected[expected < n]
            if len(rows):
                owners[rows] += 1
                for name, values in _batch_rows(ids, maps, components[:len(rows)], batch_size, k,
                                                audit=audit, indices=rows,
                                                score_merge=getattr(model, 'score_merge', False)):
                    tables[name][rows] = values

    # A single rank owns each row, so all small integer counts remain exact in FP32.
    local = torch.cat((owners, *tables.values()), dim=1)
    merged = all_reduce_sum(local.to(ctx.device)).cpu()
    if not (merged[:, 0] == 1).all():
        raise RuntimeError("ADE validation rows must be counted exactly once")
    if not torch.isfinite(merged).all():
        raise ValueError("Nonfinite spatial diagnostics")
    if not ctx.is_main:
        return None
    scores, counts = {}, {}
    parts = merged[:, 1:].split([values.size(1) for values in tables.values()], dim=1)
    for name, table in zip(policies, parts, strict=True):
        key = f"{name}_k{k}"
        scores[key], counts[key] = _summarize(table, k)
    return scores, counts
