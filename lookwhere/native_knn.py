"""Device-resident exact cosine search for the two frozen transfer protocols."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F

if __package__:
    from .knn import _block_topk
else:
    from knn import _block_topk


NATIVE_QUERY_CHUNK_SIZE = 512
NATIVE_BANK_CHUNK_SIZE = 16384


def _bank_blocks(bank, labels, size):
    """Keep full blocks as views. Only the tail needs additional storage."""
    size = min(size, len(bank))
    for start in range(0, len(bank), size):
        keys = bank[start:start + size]
        ignored = labels[start:start + size] == -1 if labels.ndim == 1 else None
        pad = size - len(keys)
        if pad:
            keys = F.pad(keys, (0, 0, 0, pad))
            if ignored is None:
                ignored = torch.arange(size, device=bank.device, dtype=torch.int32) >= size - pad
            else:
                ignored = F.pad(ignored, (0, pad), value=True)
        yield start, keys, ignored


def _rank_candidates(scores, ids, k):
    """Rank at most 2k+1 candidates by decreasing score, then increasing bank ID."""
    # Count how many candidates each entry outranks. Distinct global IDs give
    # distinct integer ranks, even for zero vectors or masked placeholders.
    left, right = scores.unsqueeze(2), scores.unsqueeze(1)
    wins = (left > right) | ((left == right) & (ids.unsqueeze(2) < ids.unsqueeze(1)))
    ranks = wins.sum(2, dtype=torch.int32)
    positions = ranks.topk(min(k, scores.size(1)), dim=1).indices
    return scores.gather(1, positions), ids.gather(1, positions)


def _deterministic_topk(query, blocks, k, query_ids):
    """Exact FP32 order for fixed-width tiles and small transfer budgets (k <= 21)."""
    width = len(blocks[0][1])
    local = torch.arange(width, device=query.device, dtype=torch.int32)
    tied = width - local
    higher = tied + width
    # An HR query can remove at most one local winner. Reserve a replacement
    # before masking self on the small candidate list.
    limit = k + int(query_ids is not None)
    best = best_ids = None
    for start, block, ignored in blocks:
        scores = query @ block.T
        if ignored is not None:
            scores.masked_fill_(ignored, -torch.inf)
        if width > limit:
            # Only the cutoff value is reliable at a tie. All strictly better
            # rows fit. Award the remaining places to the earliest tied rows
            # in this contiguous tile without perturbing the cosine scores.
            cutoff = scores.topk(limit, dim=1).values[:, -1:]
            priority = torch.where(scores > cutoff, higher, tied)
            priority.masked_fill_(scores < cutoff, 0)
            positions = priority.topk(limit, dim=1, sorted=False).indices
            scores = scores.gather(1, positions)
            ids = positions.int() + start
            del priority
        else:
            ids = (local + start).expand_as(scores)
        if query_ids is not None:
            scores.masked_fill_(ids == query_ids, -torch.inf)
        if best is not None:
            scores = torch.cat((best, scores), dim=1)
            ids = torch.cat((best_ids, ids), dim=1)
        best, best_ids = _rank_candidates(scores, ids, k)
    return best, best_ids


def _vote(indices, labels, classes):
    selected = labels.index_select(0, indices.flatten().int())
    if labels.ndim == 1:
        # ADE: all 20 winners are eligible. Compare against a fixed class
        # axis instead of using a data-dependent histogram or scatter.
        selected = selected[:, None] == classes
    votes = selected.view(len(indices), indices.size(1), -1).sum(1, dtype=torch.int32)
    # Give every vote count priority over class ID, even on tied argmaxes.
    return (votes * len(classes) - classes).argmax(1)


@torch.no_grad()
def native_predictions(queries, bank, bank_labels, *, device, step_context=None,
                       query_chunk_size=NATIVE_QUERY_CHUNK_SIZE, bank_chunk_size=NATIVE_BANK_CHUNK_SIZE,
                       deterministic=False, diagnostics=None):
    """Score host-validated transfer inputs. Return one CPU long per valid query.

    A multi-hot bank denotes HR, where queries are the bank in the same order.
    ADE supplies a 1D bank with at least 20 eligible keys and prefiltered queries.
    By default ties follow torch.topk. Deterministic search breaks exact
    similarity ties by global ID. Only explicit diagnostics retain neighbors.
    """
    device = torch.device(device)
    hr = bank_labels.ndim == 2
    k = 3 if hr else 20
    keep = k
    if diagnostics is not None:
        if not deterministic:
            raise ValueError("diagnostics requires deterministic=True")
        eligible = len(bank) - 1 if hr else int((bank_labels != -1).sum())
        keep = min(k + 1, eligible)
        saved_ids, saved_scores = [], []
    size = min(query_chunk_size, len(queries))
    with torch.autocast(device.type, enabled=False):
        keys = F.normalize(bank.to(device=device, dtype=torch.float32), dim=1)
        labels = bank_labels.to(device=device, dtype=torch.int32)
        blocks = tuple(_bank_blocks(keys, labels, bank_chunk_size))
        rows = keys if hr else F.normalize(queries.to(device=device, dtype=torch.float32), dim=1)
        classes = torch.arange(1000 if hr else 150, device=device, dtype=torch.int32)
        ids = torch.arange(size, device=device, dtype=torch.int32)[:, None] if hr else None
        outputs = []
        for step, start in enumerate(range(0, len(rows), size)):
            with step_context(step) if step_context is not None else nullcontext():
                q = rows[start:start + size]
                if len(q) < size:
                    q = F.pad(q, (0, 0, 0, size - len(q)))
                query_ids = ids + start if hr else None
                if deterministic:
                    scores, indices = _deterministic_topk(q, blocks, keep, query_ids)
                    if diagnostics is not None:
                        saved_ids.append(indices)
                        saved_scores.append(scores)
                        indices = indices[:, :k]
                else:
                    _, indices = _block_topk(q, blocks, 4 if hr else 20)
                    if hr:
                        # The uniform legacy vote replaces self with the fourth candidate.
                        first = indices[:, :3]
                        indices = torch.where(first == query_ids, indices[:, 3:4], first)
                outputs.append(_vote(indices, labels, classes))
        if diagnostics is not None:
            diagnostics.update(ids=torch.cat(saved_ids)[:len(rows)].cpu().long(),
                               scores=torch.cat(saved_scores)[:len(rows)].cpu())
        return torch.cat(outputs)[:len(rows)].cpu().long()
