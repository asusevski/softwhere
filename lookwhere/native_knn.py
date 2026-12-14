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


def _vote(indices, labels, classes, query_ids):
    if query_ids is not None:
        # HR: if self is among the first three, substitute the fourth.
        # Neighbor order no longer matters for the uniform multi-hot vote.
        first = indices[:, :3]
        indices = torch.where(first == query_ids, indices[:, 3:4], first)
    selected = labels.index_select(0, indices.flatten().int())
    if query_ids is None:
        # ADE: all 20 winners are eligible. Compare against a fixed class
        # axis instead of using a data-dependent histogram or scatter.
        selected = selected[:, None] == classes
    votes = selected.view(len(indices), indices.size(1), -1).sum(1, dtype=torch.int32)
    # Give every vote count priority over class ID, even on tied argmaxes.
    return (votes * len(classes) - classes).argmax(1)


@torch.no_grad()
def native_predictions(queries, bank, bank_labels, *, device, step_context=None,
                       query_chunk_size=NATIVE_QUERY_CHUNK_SIZE, bank_chunk_size=NATIVE_BANK_CHUNK_SIZE):
    """Score host-validated transfer inputs. Return one CPU long per valid query.

    A multi-hot bank denotes HR, where queries are the bank in the same order.
    ADE supplies a 1D bank with at least 20 eligible keys and prefiltered queries.
    Only the final prediction vector returns to the host. Cosine ties at the
    neighbor cutoff follow torch.topk and can depend on device and chunk size.
    """
    device = torch.device(device)
    hr = bank_labels.ndim == 2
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
                _, indices = _block_topk(q, blocks, 4 if hr else 20)
                outputs.append(_vote(indices, labels, classes, ids + start if hr else None))
        return torch.cat(outputs)[:len(rows)].cpu().long()
