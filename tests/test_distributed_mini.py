"""Check rank-local inputs and actual two-process synchronization without a TPU."""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import mini_end_to_end as mini


def test_disjoint_interleaved_shards():
    paths = list(range(11))
    shards = [mini.shard_paths(paths, SimpleNamespace(rank=r, world_size=4)) for r in range(4)]
    assert shards == [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7]]
    with pytest.raises(ValueError, match="one input image"):
        mini.shard_paths(paths[:3], SimpleNamespace(rank=0, world_size=4))


def _gloo_worker(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        ctx = SimpleNamespace(enabled=True, world_size=2)
        head = torch.nn.Linear(1, 1, bias=False)
        model = DistributedDataParallel(head)
        local = torch.tensor([float(1 + rank * 2)])
        model(local).sum().backward()
        mini.check_replicas([head.weight.grad], "gradients")
        assert head.weight.grad.item() == 2
        total, parts = mini.distributed_losses(local.sum(), {"cls": local.square().sum()}, ctx)
        assert total.item() == 2 and parts["cls"].item() == 5
        torch.optim.SGD(head.parameters(), lr=0.1).step()
        mini.check_replicas(head.parameters(), "weights")
        with pytest.raises(RuntimeError, match="replicas differ"):
            mini.check_replicas([local], "intentionally different")
    finally:
        dist.destroy_process_group()


def test_gloo_replica_checks_and_loss_reduction(tmp_path):
    torch.multiprocessing.spawn(_gloo_worker, args=((tmp_path / "dist").as_uri(),), nprocs=2)
