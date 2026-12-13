"""Regression checks for timing boundaries, static padding and parity evidence."""

from contextlib import nullcontext
import hashlib

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from device_utils import DistributedContext
import stage2_transition
import stage2_transport as transport
from stage2_recall import validation_loader
from test_stage2_recall import split  # noqa: F401


CTX = DistributedContext(False, 0, 0, 1, None, torch.device("cpu"))


def test_timing_and_hashes_use_all_ranks(monkeypatch):
    digest = hashlib.sha256(b"first")
    peer = hashlib.sha256(b"second")
    ctx = DistributedContext(True, 0, 0, 2, "gloo", CTX.device)
    with pytest.raises(ValueError, match="timing"):
        transport.gather_evidence(ctx, 2, 4, digest)

    def combine(x):
        assert x[0, :2].tolist() == [2, 4]
        x[1] = torch.tensor([1, 5, *peer.digest()])
        return x

    monkeypatch.setattr(transport, "all_reduce_sum", combine)
    first, times, result = transport.gather_evidence(ctx, 2, 4, digest)
    assert first == 2 and times == [4, 5]
    assert result == hashlib.sha256(digest.digest() + peer.digest()).hexdigest()


def test_payload_padding_and_unprofiled_timing(split, monkeypatch):
    calls = []
    reverse = False

    def probe(model, images, *, classify):
        assert images.dtype == torch.float32 and len(images) == 2
        calls.append(classify)
        ids = torch.tensor([[0, 1], [1, 2]])
        if reverse:
            ids = ids.flip(1)
        out = dict(ids18=ids, ids37=ids, nms=ids, kl18=torch.ones(2), kl37=torch.zeros(2))
        if classify:
            out.update(pred18=torch.zeros(2, dtype=torch.long), pred37=torch.ones(2, dtype=torch.long))
        return out

    monkeypatch.setattr(transport, "paired_forward", probe)
    monkeypatch.setattr(stage2_transition, "paired_forward", probe)
    masks = validation_loader(CTX, split, batch_size=2, workers=0)
    masks.dataset.transform = transport.byte_transform()
    masks.dataset.padding_dtype = torch.uint8
    assert masks.dataset[5][0].dtype == torch.uint8
    images = torch.zeros(5, 3, 518, 518, dtype=torch.uint8)
    val = DataLoader(TensorDataset(images, torch.arange(5), torch.arange(5)), batch_size=2)

    def run():
        return transport.benchmark(None, val, masks, CTX, transport.ImageTransport("uint8", CTX.device),
                                   2 * 3 * 518**2)

    baseline = run()
    assert calls == [True] * 6 + [False] * 6
    assert baseline["ade"]["totals"] == [3, 4, 0, 0, 5]
    assert baseline["imagenette"]["right18"] == [1, 0, 0, 0, 0]
    t = baseline["timing"]
    assert t["combined_images_per_second"] == 10 / (t["imagenette_seconds"] + t["ade_seconds"])
    reverse = True
    candidate = run()
    for split_name in ("imagenette", "ade"):
        assert baseline[split_name] == candidate[split_name]
        assert baseline["digests"][split_name] != candidate["digests"][split_name]


def test_diagnostic_pass_is_separate(monkeypatch):
    spans = []

    class Profile:
        def __init__(self, **kwargs):
            assert kwargs["total_steps"] == 8 and kwargs["start_step"] == 3 and kwargs["active_steps"] == 5

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def step_context(self, step, **kwargs):
            self.step = step
            return nullcontext()

        def record_scope(self, label):
            if self.step >= 3:
                spans.append(label)
            return nullcontext()

    def probe(model, images, *, classify, scope):
        assert classify and images.dtype == torch.float32
        with scope("transport_selector"):
            pass

    monkeypatch.setattr(transport, "XProfCapture", Profile)
    monkeypatch.setattr(transport, "paired_forward", probe)
    val = DataLoader(TensorDataset(torch.zeros(18, 3, 4, 4)), batch_size=2)
    _, tracker = transport.diagnose(None, val, CTX, transport.ImageTransport("fp32", CTX.device), "cpu")
    assert tracker.step_indices == list(range(8))
    assert spans == ["transport_loader", "transport_copy", "transport_normalize", "transport_selector"] * 5
