"""Offline checks for the Stage 2 native selection and normalized BF16 replay."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import json
import pickle
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from image_transport import ImageTransport, bf16_transform
from softwhere_experiment_utils import image_transform
import stage2_probe as probe
from stage2_recall import validation_loader
import stage2_transition as transition
import stage2_transport as transport
from test_ablation_features import weights  # noqa: F401
from test_stage2_model import model  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401
from test_stage2_transition import source  # noqa: F401


def test_host_rounding_after_normalization_and_device_widening(monkeypatch):
    image = Image.frombytes("RGB", (32, 32), bytes(range(256)) * 12)
    reference = image_transform()(image).unsqueeze(0)
    payload = pickle.loads(pickle.dumps(bf16_transform()))(image).unsqueeze(0)
    path = ImageTransport("bf16", "cpu")
    assert payload.is_contiguous() and payload.dtype == path.dtype == torch.bfloat16
    assert payload.nbytes * 2 == reference.nbytes
    copied = path.copy(payload)
    assert copied.dtype == torch.bfloat16
    restored = path.normalize(copied)
    assert restored.dtype == torch.float32 and not torch.equal(restored, reference)
    assert torch.equal(restored, reference.bfloat16().float())
    for op in (path.copy, path.normalize):
        with pytest.raises(TypeError):
            op(reference)
    path.verify()
    monkeypatch.setattr(path, "normalize", lambda batch: batch.float() + .001)
    with pytest.raises(RuntimeError, match="verification"):
        path.verify()
    with pytest.raises(ValueError, match="mode"):
        ImageTransport("fp16", "cpu")


@pytest.mark.parametrize("classify", [True, False])
def test_ordered_native_matches_cpu_without_copying_maps(model, classify, monkeypatch):
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(7))
    scopes = []

    @contextmanager
    def scope(name):
        scopes.append(name)
        yield

    model.eval()
    model.native_nms = False
    expected = probe.paired_forward(model, images, classify=classify, scope=scope)
    assert scopes[:2] == ["transport_selector", "transport_nms"]
    before = scopes.copy()
    scopes.clear()
    model.native_nms = True
    original = torch.Tensor.cpu

    def guarded_cpu(tensor, *args, **kwargs):
        assert not (tensor.ndim >= 2 and tensor.shape[-1] == 37**2)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", guarded_cpu)
    monkeypatch.setattr(probe, "select_per_map_nms_batched", lambda *a, **kw: pytest.fail("host NMS"))
    actual = probe.paired_forward(model, images, classify=classify, scope=scope)
    assert scopes == before
    assert all(x.device.type == "cpu" for x in actual.values())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_native_rejects_hidden_nonfinite_score(model, monkeypatch):
    model.eval()
    model.native_nms = True
    generate = model.maps

    def maps(tokens, grid):
        scores = generate(tokens, grid)
        scores[0, 0, 0] = -torch.inf
        return scores

    monkeypatch.setattr(model, "maps", maps)
    with pytest.raises(ValueError, match="Nonfinite"):
        probe.paired_forward(model, torch.zeros(1, 3, 518, 518), classify=False)


def test_real_rows_only_and_order_sensitive_fingerprints(split, monkeypatch):
    masks = validation_loader(_ctx(), split, batch_size=2, workers=0)
    val = DataLoader(TensorDataset(torch.ones(5, 3, 518, 518, dtype=torch.bfloat16),
                                   torch.arange(5), torch.arange(5)), batch_size=2)
    path = transport.configure_transport("bf16", _ctx(), val, masks)
    assert masks.dataset[5][0].dtype == masks.dataset[0][0].dtype == torch.bfloat16
    reverse = False

    def forward(model, images, *, classify):
        assert images.dtype == torch.float32 and len(images) == 2
        ids = torch.tensor([[0, 2], [3, 5]])
        out = dict(ids18=ids.flip(1) if reverse else ids, ids37=ids, nms=ids,
                   kl18=torch.tensor([.25, .5]), kl37=torch.tensor([1., 2.]))
        if classify:
            out.update(pred18=torch.tensor([8, 9]), pred37=torch.tensor([7, 6]))
        return out

    monkeypatch.setattr(transition, "paired_forward", forward)
    monkeypatch.setattr(transport, "paired_forward", forward)

    def run():
        return transport.benchmark(None, val, masks, _ctx(), path, 2 * 3 * 518**2 * 2)

    first = run()
    reverse = True
    second = run()
    assert first["evidence"]["imagenette"]["pred18"] == [8, 9, 8, 9, 8]
    assert first["evidence"]["ade"]["kl18"] == [.25, .5, .25, .5, .25]
    for name in ("imagenette", "ade"):
        evidence = first["evidence"][name]
        assert all(len(v) == 5 for v in evidence.values())
        assert evidence["ids18_sha256"][0] == hashlib.sha256(torch.tensor([0, 2]).numpy().tobytes()).hexdigest()
        assert first[name] == second[name]
        assert first["digests"][name] != second["digests"][name]
        assert evidence["ids18_sha256"] != second["evidence"][name]["ids18_sha256"]
        assert evidence["nms_sha256"] == second["evidence"][name]["nms_sha256"]


def test_evidence_restores_interleaved_ranks_without_duplicate_tail(monkeypatch):
    # Rank 1 has one real row in the last batch. Rank 0 owns the final image.
    contributions = []

    def reduce(matrix):
        contributions.append(matrix)
        return torch.stack(contributions).sum(0)

    monkeypatch.setattr(transition, "all_reduce_sum", reduce)
    for rank in (1, 0):
        pending = []
        for offset in (0, 4):
            indices = torch.tensor([offset + rank, offset + rank + 2])
            ids = torch.stack((indices, indices + 10), dim=1)
            batch = dict(ids18=ids, ids37=ids.flip(1), nms=ids, pred18=indices, pred37=8 - indices)
            pending.append((indices[indices < 7], batch))
        result = transition._row_evidence(pending, _ctx(rank, 2), 7, classify=True)
        if rank:
            assert result == {}
    assert result["pred18"] == list(range(7))
    assert result["pred37"] == list(range(8, 1, -1))
    assert result["ids37_sha256"] == [
        hashlib.sha256(torch.tensor([i + 10, i]).numpy().astype("<i8").tobytes()).hexdigest()
        for i in range(7)
    ]


def _reference(source):
    return dict(config=dict(val_count=3, ade_count=2, seed=42, resume_sha256="a"*64),
                history=source["history"][:2], imagenette=dict(right37=[1, 1, 0], kl18=[1., 2., 3.]),
                ade=dict(**source["ade"], hits37=[2, 0]))


def test_roundoff_can_change_outputs_but_not_the_data(source):
    ref = _reference(source)
    candidate = deepcopy(ref)
    candidate["ade"]["nms_hits"] = [2, 0]
    candidate["ade"]["hits37"] = [3, 0]
    candidate["imagenette"]["right37"] = [0, 1, 1]
    candidate["imagenette"]["kl18"][0] += .125
    drift = transport.check_measurements(source, ref, candidate, transport="bf16")
    assert drift["imagenette"]["right37"] == dict(changed=2, sum_delta=0, max_abs_delta=1)
    assert drift["imagenette"]["kl18"]["max_abs_delta"] == .125
    assert drift["ade"]["nms_hits"]["sum_delta"] == -1
    for mode in ("fp32", "uint8"):
        with pytest.raises(ValueError, match="control"):
            transport.check_measurements(source, ref, candidate, transport=mode)
        with pytest.raises(ValueError, match="per-image"):
            transport.check_measurements(source, ref, dict(candidate, ade=ref["ade"]), transport=mode)
    candidate["ade"]["totals"] = [0, 4]
    with pytest.raises(ValueError, match="totals"):
        transport.check_measurements(source, ref, candidate, transport="bf16")


def test_replay_cli_and_reference_gate(tmp_path, source, monkeypatch):
    ref = _reference(source)
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(ref))
    argv = ["--source", str(tmp_path), "--output", str(tmp_path / "unused"), "--reference", str(path),
            "--transport", "bf16", "--native-nms", "--repeat"]
    args = transport.parse_args(argv + ["2"])
    assert args.transport == "bf16" and args.native_nms and args.repeat == 2
    with pytest.raises(SystemExit):
        transport.parse_args(argv + ["3"])

    model = SimpleNamespace(k=72)
    cfg = dict(ref["config"], resume_sha256="b"*64)
    prepared = (source, cfg, model, range(8), range(3))
    monkeypatch.setattr(transport, "prepare_replay", lambda *_: prepared)
    with pytest.raises(ValueError, match="Reference"):
        transport.evaluate(args, _ctx())
    cfg.update(ref["config"])
    monkeypatch.setattr(transport, "configure_transport", lambda *a: ImageTransport("bf16", "cpu"))
    monkeypatch.setattr(transport, "init_wandb_run", lambda **kw: nullcontext(None))
    monkeypatch.setattr(transport, "is_wandb_active", lambda _: False)
    monkeypatch.setattr(transport, "diagnose", lambda *a: (None, None))
    monkeypatch.setattr(transport, "summarize", lambda *a, **kw: {})
    saved = {}

    def benchmark(model, val, masks, ctx, payload, size):
        assert model.native_nms and size == 16 * 3 * 518**2 * 2
        return dict(imagenette=ref["imagenette"], ade=dict(ref["ade"], hits37=[1, 0]), timing={})

    monkeypatch.setattr(transport, "benchmark", benchmark)
    monkeypatch.setattr(transport, "save_replay", lambda out, data, *a: saved.update(data))
    transport.evaluate(args, _ctx())
    assert saved["config"]["native_nms"] is True
    assert saved["reference_drift"]["ade"]["hits37"]["changed"] == 1
