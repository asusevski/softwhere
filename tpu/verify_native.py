"""Check the native selection and transfer kernels on each chip before a full run."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lookwhere")]

from device_utils import cleanup_distributed, init_distributed, synchronize
from patch_selection import CompiledNMS, select_per_map_nms_batched, select_per_map_nms_native
from transfer_scores import score_transfer


def check_search(task, x, labels, split, device, *, deterministic=False):
    reference, observed = {}, {}
    score_transfer(task, x, labels, split, predictions=reference)
    score_transfer(task, x, labels, split, predictions=observed, device=device)
    torch.testing.assert_close(observed["labels"], reference["labels"], rtol=0, atol=0)
    if deterministic:
        # The fixtures use one-hot keys with exact cosine ties. Check the
        # neighbor identities themselves, including the first excluded key.
        expected = {}
        score_transfer(task, x, labels, split, deterministic=True, diagnostics=expected)
        for q, b in ((512, 16384), (1024, 8192)):
            neighbors = {}
            score_transfer(task, x, labels, split, predictions=observed, device=device,
                           deterministic=True, query_chunk_size=q, bank_chunk_size=b, diagnostics=neighbors)
            torch.testing.assert_close(neighbors, expected, rtol=0, atol=0)
            torch.testing.assert_close(observed["labels"], reference["labels"], rtol=0, atol=0)
            # The measured path omits the diagnostic candidate and its transfer.
            score_transfer(task, x, labels, split, predictions=observed, device=device,
                           deterministic=True, query_chunk_size=q, bank_chunk_size=b)
            torch.testing.assert_close(observed["labels"], reference["labels"], rtol=0, atol=0)


def check_coverage(ctx):
    """Compare the production loss and gradient to a small dense CPU reference."""
    from stage2_model import coverage_kl

    rng = torch.Generator().manual_seed(42 + ctx.rank)
    data = torch.rand(16, 4, 37 ** 2, generator=rng)
    ids = select_per_map_nms_batched(torch.rand(16, 1, 37 ** 2, generator=rng), 72, 37, 2)
    host = data.double().requires_grad_()
    mixture = (host / 0.25).softmax(-1).mean(1)
    target = torch.zeros_like(mixture).scatter_(1, ids, 1 / 72)
    expected = torch.nn.functional.kl_div(mixture.log(), target, reduction="batchmean")
    expected.backward()
    maps = data.to(ctx.device).requires_grad_()
    actual = coverage_kl(maps, ids.to(ctx.device))
    actual.backward()
    torch.testing.assert_close(actual.detach().cpu(), expected.detach().float(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(maps.grad.cpu(), host.grad.float(), rtol=1e-4, atol=1e-7)
    print(f"Coverage value and gradients verified rank={ctx.rank}", flush=True)


def check_score_merge(ctx):
    from patch_selection import select_score_merge

    rng = torch.Generator().manual_seed(5400 + ctx.rank)
    compiled = CompiledNMS()
    for maps in (torch.randint(10, (16, 4, 1369), generator=rng).float(),
                 torch.rand(16, 4, 1369, generator=rng)):
        maps[0].zero_()
        maps[1].fill_(1.)
        maps[1, 3, -1] += torch.finfo(maps.dtype).eps
        expected, owners = select_score_merge(maps, 72, 37, return_maps=True)
        assert expected[1, 0] == 1368 and owners[1, 0] == 3
        assert ((owners[:, :, None] == torch.arange(4)).sum(1) == 18).all()
        actual = compiled(maps.to(ctx.device), 72, 37, 2, score_merge=True)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    print(f"PASS rank={ctx.rank} compiled score merge and host choices", flush=True)


def check_quota(ctx):
    """Verify both CPU assignments and the device loss and gradient against dense FP64 KL."""
    from stage2_model import quota_kl, quota_teacher_ids

    rng = torch.Generator().manual_seed(42 + ctx.rank)
    data = torch.rand(16, 4, 37**2, generator=rng)
    teacher = torch.rand(16, 1, 37**2, generator=rng)
    teacher[0].zero_()
    ids = select_per_map_nms_batched(teacher, 72, 37, 2)

    def quadrants(site):
        # Read quadrants from coarse to fine, left to right then top to bottom.
        y, x = divmod(site, 37)
        return tuple(2 * ((y >> bit) & 1) + ((x >> bit) & 1) for bit in range(5, -1, -1))

    for assignment in ("rank", "spatial"):
        rows = ids.tolist()
        if assignment == "spatial":
            rows = [sorted(row, key=quadrants) for row in rows]
        reference = torch.tensor([[row[i::4] for i in range(4)] for row in rows])
        assigned = quota_teacher_ids(ids, assignment)
        torch.testing.assert_close(assigned, reference, rtol=0, atol=0)
        host = data.double().requires_grad_()
        target = torch.zeros_like(host).scatter_(2, reference, 1 / 18)
        log_probs = (host / 0.25).log_softmax(-1)
        expected = torch.nn.functional.kl_div(log_probs, target, reduction="none").sum(-1).mean()
        expected.backward()
        maps = data.to(ctx.device).detach().requires_grad_()
        actual = quota_kl(maps, assigned.to(ctx.device))
        actual.backward()
        torch.testing.assert_close(actual.detach().cpu(), expected.detach().float(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(maps.grad.cpu(), host.grad.float(), rtol=1e-4, atol=1e-7)
    print(f"Quota value and gradients verified rank={ctx.rank}", flush=True)


def check_kernels(ctx, *, compile_nms=False, deterministic=False, sparsity_study=False, distance_study=False):
    rng = torch.Generator().manual_seed(42 + ctx.rank)
    select = CompiledNMS() if compile_nms else select_per_map_nms_native
    # At d=2 even 127 picks block at most 1143 of 1369 sites. Use a small
    # grid to exercise tied fallback, then the actual transfer signatures.
    cases = [(4, 16, 4, 2)]
    budgets = (16, 72, 128) if sparsity_study else (72,)
    for k in budgets:
        if compile_nms or sparsity_study:
            cases.extend([(37, k, 1, 1), (37, k, 1, 2)])
        # All learned heads share the student shape. Grid bypasses NMS.
        cases.append((37, k, 4, 2))
    if distance_study:
        cases.extend([(37, 72, 1, 3), (37, 72, 4, 1), (37, 72, 4, 3)])
    for grid, k, width, distance in cases:
        # Include a flat map and repeated scores. The small grid forces fallback.
        maps = torch.randint(16, (16, width, grid * grid), generator=rng).float()
        maps[0].zero_()
        if compile_nms or sparsity_study:
            # A one-ULP FP32 advantage must beat the lower flat ID even on TPU.
            maps[1].fill_(1.0)
            maps[1, 0, -1] += torch.finfo(maps.dtype).eps
        expected = select_per_map_nms_batched(maps, k, grid, distance)
        scores = maps.to(ctx.device)
        actual = select_per_map_nms_native(scores, k, grid, distance)
        assert actual.device == scores.device
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        if compile_nms:
            synchronize(ctx.device)
            start = time.perf_counter()
            actual = select(scores, k, grid, distance)
            synchronize(ctx.device)
            cold = time.perf_counter() - start
            assert actual.device == scores.device
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            # Reuse the graph with changed values, including different tied winners.
            changed = maps.flip(-1)
            actual = select(changed.to(ctx.device), k, grid, distance)
            expected = select_per_map_nms_batched(changed, k, grid, distance)
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            print(f"rank={ctx.rank} grid={grid} k={k} maps={width} d={distance} "
                  f"compiled NMS first call seconds={cold:.3f}", flush=True)
    synchronize(ctx.device)
    start = time.perf_counter()
    for _ in range(5):
        select(scores, k, grid, distance)
    synchronize(ctx.device)
    elapsed = time.perf_counter() - start
    label = "compiled NMS" if compile_nms else "NMS"
    print(f"rank={ctx.rank} {label} warm ms={elapsed*200:.2f}", flush=True)
    if compile_nms:
        print(f"rank={ctx.rank} nms_counters={json.dumps(select.counters())}", flush=True)

    # Each HR query has exactly three identical peers. Removing self breaks
    # the two-vs-two class tie. The last query chunk is deliberately short.
    ids = torch.arange(1080)
    hr = torch.eye(768)[ids // 4]
    labels = torch.zeros(len(ids), 1000, dtype=torch.bool)
    labels[ids, ids % 4 // 2] = True
    check_search("hr", hr, labels, 0, ctx.device, deterministic=deterministic)

    # Span a full bank block, a padded tail, ignored keys and void queries.
    classes = torch.arange(17500).view(-1, 10) % 32
    ade = torch.eye(768)[classes]
    classes[::7, 1] = -1
    check_search("ade", ade, classes, 1640, ctx.device, deterministic=deterministic)
    print(f"PASS rank={ctx.rank} on {ctx.device} native NMS, HR and ADE kNN", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-nms", action="store_true", help="Explicitly select the default native NMS")
    parser.add_argument("--compile", action="store_true", help="Also verify compiled --native-nms")
    parser.add_argument("--deterministic-knn", action="store_true", help="Verify both tiled search shapes")
    parser.add_argument("--coverage-study", action="store_true",
                        help="Verify the 72-patch teacher coverage loss and selector gradient")
    parser.add_argument("--score-merge", action="store_true", help="Check compiled score order and quotas")
    parser.add_argument("--quota-study", action="store_true",
                        help="Verify rank and spatial quotas, losses and selector gradients")
    parser.add_argument("--distance-study", action="store_true",
                        help="Check all compiled teacher and student distances at K72")
    parser.add_argument("--sparsity-study", action="store_true",
                        help="Check teacher d1/d2 and four-map student d2 NMS at k=16, 72 and 128")
    args = parser.parse_args()
    if args.compile and not args.native_nms:
        parser.error("--compile requires --native-nms")
    if args.distance_study and not args.compile:
        parser.error("--distance-study requires --compile")
    context = init_distributed()
    try:
        if args.coverage_study:
            check_coverage(context)
        if args.score_merge:
            check_score_merge(context)
        if args.quota_study:
            check_quota(context)
        check_kernels(context, compile_nms=args.compile, deterministic=args.deterministic_knn,
                      sparsity_study=args.sparsity_study, distance_study=args.distance_study)
    finally:
        cleanup_distributed()
