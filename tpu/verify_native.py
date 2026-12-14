"""Check the native selection and transfer kernels on each chip before a full run."""

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lookwhere")]

from device_utils import cleanup_distributed, init_distributed, synchronize
from patch_selection import select_per_map_nms_batched, select_per_map_nms_native
from transfer_scores import score_transfer


def check_search(task, x, labels, split, device):
    reference, observed = {}, {}
    score_transfer(task, x, labels, split, predictions=reference)
    score_transfer(task, x, labels, split, predictions=observed, device=device)
    torch.testing.assert_close(observed["labels"], reference["labels"], rtol=0, atol=0)


def check_kernels(ctx):
    rng = torch.Generator().manual_seed(42 + ctx.rank)
    for grid, k in ((4, 16), (37, 72)):
        # Include a flat map and repeated scores. The small grid forces fallback.
        maps = torch.randint(16, (16, 4, grid * grid), generator=rng).float()
        maps[0].zero_()
        expected = select_per_map_nms_batched(maps, k, grid)
        scores = maps.to(ctx.device)
        actual = select_per_map_nms_native(scores, k, grid)
        assert actual.device == scores.device
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    synchronize(ctx.device)
    start = time.perf_counter()
    for _ in range(5):
        select_per_map_nms_native(scores, k, grid)
    synchronize(ctx.device)
    print(f"rank={ctx.rank} NMS warm ms={(time.perf_counter() - start)*200:.2f}", flush=True)

    # Each HR query has exactly three identical peers. Removing self breaks
    # the two-vs-two class tie. The last query chunk is deliberately short.
    ids = torch.arange(520)
    hr = torch.eye(768)[ids // 4]
    labels = torch.zeros(520, 1000, dtype=torch.bool)
    labels[ids, ids % 4 // 2] = True
    check_search("hr", hr, labels, 0, ctx.device)

    # Span a full bank block, a padded tail, ignored keys and void queries.
    classes = torch.arange(17000).view(-1, 10) % 32
    ade = torch.eye(768)[classes]
    classes[::7, 1] = -1
    check_search("ade", ade, classes, 1640, ctx.device)
    print(f"PASS rank={ctx.rank} on {ctx.device} native NMS, HR and ADE kNN", flush=True)


if __name__ == "__main__":
    context = init_distributed()
    try:
        check_kernels(context)
    finally:
        cleanup_distributed()
