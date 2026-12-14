"""Integer training budget for the SoftWhere ImageNet-1K proposal."""

CLASSES = 1_000
TRAIN_IMAGES = 1_281_167
VAL_IMAGES = 50_000
_RANKS, _BATCH_PER_RANK = 4, 16
_BATCH = _RANKS * _BATCH_PER_RANK
_WARM, _RL, _ROLLOUTS = 15, 20, 8
_UPDATES = (TRAIN_IMAGES + _BATCH - 1) // _BATCH
_PADDING = _UPDATES * _BATCH - TRAIN_IMAGES


def _counts(start, stop, *, rl=False):
    """Count slots and valid examples over a half-open interval of global updates."""
    updates = stop - start
    # Only updates that finish an epoch have masked slots. Stages can split epochs.
    tails = stop // _UPDATES - start // _UPDATES
    slots, padding = updates * _BATCH, tails * _PADDING
    counts = dict(updates=updates, examples=slots - padding, slots=slots, padding=padding)
    if rl:
        counts.update(valid_rollouts=counts["examples"] * _ROLLOUTS, rollout_slots=slots * _ROLLOUTS)
    return counts


def workload() -> dict:
    """Return the proposed masked schedule. Count training examples once per exposure."""
    n = _RL * _UPDATES
    bounds = (0, n // 3, 2 * n // 3, n)
    stages = [
        dict(grid=grid, start_update=start, stop_update=stop, **_counts(start, stop, rl=True))
        for grid, start, stop in zip((6, 18, 37), bounds[:-1], bounds[1:], strict=True)
    ]
    full, remainder = divmod(TRAIN_IMAGES, _BATCH)
    return dict(
        scope="SoftWhere proposal, training only, masked final batch",
        classes=CLASSES, train_images=TRAIN_IMAGES, val_images=VAL_IMAGES,
        ranks=_RANKS, batch_per_rank=_BATCH_PER_RANK, global_batch=_BATCH,
        per_epoch=dict(last_batch_valid=_BATCH - _PADDING, **_counts(0, _UPDATES)),
        warm=dict(epochs=_WARM, **_counts(0, _WARM * _UPDATES)),
        rl=dict(epochs=_RL, rollouts_per_example=_ROLLOUTS, **_counts(0, n, rl=True),
                stage_indexing="zero-based RL updates, stop exclusive", stages=stages),
        total=dict(epochs=_WARM + _RL, **_counts(0, (_WARM + _RL) * _UPDATES)),
        drop_last_per_epoch=dict(updates=full, examples=full * _BATCH, dropped=remainder, padding=0),
    )
