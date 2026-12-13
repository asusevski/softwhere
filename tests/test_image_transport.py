"""Exact CPU reference parity for image transport, after any declared rounding."""

import pickle

import numpy as np
from PIL import Image
import pytest
import torch

from lookwhere.image_transport import ImageTransport, byte_transform
from lookwhere.softwhere_experiment_utils import image_transform


@pytest.mark.parametrize("height,width", [
    (1, 1), (9, 61), (397, 231), (518, 518), (518, 521), (643, 901),
])
def test_same_pil_crop_and_exact_normalization(height, width):
    rgb = np.random.default_rng(42).integers(256, size=(height, width, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    reference = image_transform()
    resize, crop = reference.transforms[:2]
    expected_bytes = torch.from_numpy(np.array(crop(resize(image)))).permute(2, 0, 1)
    # Spawned loader workers need a picklable transform.
    transform = pickle.loads(pickle.dumps(byte_transform()))
    payload = transform(image)
    assert payload.dtype == torch.uint8 and payload.shape == (3, 518, 518)
    assert payload.is_contiguous() and torch.equal(payload, expected_bytes)
    transport = ImageTransport("uint8", torch.device("cpu"))
    images = transport.normalize(transport.copy(payload.unsqueeze(0)))
    assert images.dtype == torch.float32 and images.is_contiguous()
    assert torch.equal(images[0].view(torch.int32), reference(image).view(torch.int32))


def test_single_int32_lookup_distinct_channels_and_batches(monkeypatch):
    pixels = np.arange(2 * 16 * 16 * 3, dtype=np.int32).reshape(2, 16, 16, 3).astype(np.uint8)
    pixels[1] = 255 - pixels[1]
    raw = torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous()
    before = raw.clone()
    expected = torch.stack([image_transform(16)(Image.fromarray(rgb)) for rgb in pixels])
    original = torch.index_select
    calls = []

    def capture(table, dim, indices):
        assert table.shape == (768,) and table.dtype == torch.float32
        assert indices.dtype == torch.int32 and indices.shape == (raw.numel(),)
        assert indices.device == table.device == raw.device
        calls.append(indices)
        return original(table, dim, indices)

    monkeypatch.setattr(torch, "index_select", capture)
    transport = ImageTransport("uint8", "cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = transport.normalize(transport.copy(raw))
    assert len(calls) == 1 and torch.equal(before, raw)
    assert result.dtype == torch.float32 and torch.equal(result, expected)
    assert raw.nbytes * 4 == result.nbytes


def test_fp32_has_no_conversion_or_extra_copy_on_cpu():
    reference = torch.randn(2, 3, 18, 20)
    transport = ImageTransport("fp32", "cpu")
    assert transport.normalize(transport.copy(reference)) is reference


@pytest.mark.parametrize("mode", ["fp32", "uint8", "bf16"])
def test_verify_full_rgb_sample_and_fail_closed(mode, monkeypatch):
    transport = ImageTransport(mode, "cpu")
    normalize = transport.normalize
    calls = []

    def inspect(images):
        assert images.shape == (1, 3, 518, 518) and images.is_contiguous()
        if mode == "uint8":
            for plane in images[0]:
                assert torch.equal(plane.flatten()[:256].sort().values, torch.arange(256, dtype=torch.uint8))
        calls.append(mode)
        return normalize(images)

    monkeypatch.setattr(transport, "normalize", inspect)
    transport.verify()
    assert calls == [mode]
    if mode == "uint8":
        transport._table.view(torch.int32)[-1] ^= 1
    else:
        monkeypatch.setattr(transport, "normalize", lambda x: x.half())
    with pytest.raises(RuntimeError, match="verification"):
        transport.verify()


@pytest.mark.parametrize("mode", ["fp32", "uint8", "bf16"])
def test_reject_wrong_dtype_shape_stride_and_device(mode):
    transport = ImageTransport(mode, "cpu")
    dtype = transport.dtype
    x = torch.zeros((2, 3, 4, 5), dtype=dtype)
    for op in (transport.copy, transport.normalize):
        with pytest.raises(TypeError):
            op(x.half())
        with pytest.raises(TypeError):
            op(x.to(torch.uint8 if mode == "fp32" else torch.float32))
        with pytest.raises(ValueError, match="cpu"):
            op(x.to("meta"))
        for bad in (x[0], x[:0], x[:, :1].contiguous(), x.transpose(-2, -1),
                    x.contiguous(memory_format=torch.channels_last), x.permute(0, 2, 3, 1).contiguous()):
            with pytest.raises(ValueError, match="NCHW"):
                op(bad)


def test_reject_bad_mode_and_non_rgb_inputs():
    with pytest.raises(ValueError, match="mode"):
        ImageTransport("fp16", "cpu")
    for mode in ("L", "RGBA", "YCbCr"):
        with pytest.raises(ValueError, match="RGB"):
            byte_transform()(Image.new(mode, (16, 16)))
