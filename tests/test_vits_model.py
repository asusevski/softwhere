"""Offline synthetic weights exercise the full ViT-S layouts, never a benchmark."""

import hashlib
import json

import pytest
from safetensors.torch import save_file
import timm
import torch
from torch import nn
import torch.nn.functional as F

from lookwhere import vits_model as vits


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _net(size, depth):
    net = timm.create_model(
        "vit_small_patch14_reg4_dinov2.lvd142m", num_classes=0, pretrained=False,
        img_size=size, depth=depth, weight_init="skip",
    ).requires_grad_(False).eval()
    for token in (net.cls_token, net.reg_token, net.pos_embed):
        token.normal_(std=0.05)
    # Keep token interactions large enough to detect the wrong prefix.
    for block in net.blocks:
        block.ls1.gamma.fill_(0.1)
        block.ls2.gamma.fill_(0.1)
    return net


def _source_settings(net):
    for layer in net.modules():
        if isinstance(layer, nn.LayerNorm):
            layer.eps = 1e-5
        if isinstance(layer, nn.GELU):
            layer.approximate = "tanh"


def _sparse_reference(net, images, ids, prefix=None):
    tokens = net._pos_embed(net.patch_embed(images))
    if prefix is None:
        prefix = tokens[:, :5]
    sparse = tokens[:, 5:].gather(1, ids[:, :, None].expand(-1, -1, 384))
    tokens = net.norm_pre(net.patch_drop(torch.cat([prefix, sparse], dim=1)))
    for block in net.blocks:
        tokens = block(tokens)
    output = net.norm(tokens)
    return output[:, 0], output[:, 5:]


def test_native_control_uses_learned_prefix_and_sparse_order(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(203)
        native = _net(518, 12)
        images = torch.randn(2, 3, 518, 518)
        ids = torch.stack([torch.randperm(1369), torch.randperm(1369)])
    path = tmp_path / "control.safetensors"
    save_file(native.state_dict(), path)
    before = torch.get_rng_state()
    model = vits.load_control(path, _hash(path))
    assert torch.equal(before, torch.get_rng_state())
    assert not model.training and model.selector is None
    assert all(not p.requires_grad and p.device.type == "cpu" for p in model.parameters())
    lengths = []
    hook = model.extractor.blocks[0].register_forward_pre_hook(
        lambda module, args: lengths.append(args[0].shape[1])
    )
    for k in (16, 72, 128):
        visible = ids[:, :k]
        cls, patches = model(images, visible)
        assert cls.shape == (2, 384) and patches.shape == (2, k, 384)
        expected = _sparse_reference(native, images, visible)
        torch.testing.assert_close((cls, patches), expected)
    hook.remove()
    assert lengths == [21, 77, 133]
    with pytest.raises(ValueError, match="no selector"):
        model.select(images)
    with pytest.raises(ValueError, match="native extractor"):
        model(images, ids[:, :16], torch.zeros(2, 5, 384))
    for bad in (ids[:, :16].float(), ids[:1, :16], torch.zeros(2, 16, dtype=torch.long),
                torch.tensor([[-1], [1]]), torch.tensor([[0], [1369]])):
        with pytest.raises(ValueError, match="spatial IDs"):
            model(images, bad)


def test_control_checks_pin_before_loading_and_requires_full_finite_state(tmp_path, monkeypatch):
    path = tmp_path / "control.safetensors"
    path.write_bytes(b"untrusted")
    with monkeypatch.context() as local:
        local.setattr(vits, "load_safetensors", lambda data: pytest.fail("unverified bytes"))
        with pytest.raises(ValueError, match="SHA-256"):
            vits.load_control(path, "0" * 64)
    with pytest.raises(ValueError, match="safetensors"):
        vits.load_control(path, _hash(path))
    save_file({"cls_token": torch.full((1, 1, 384), torch.inf)}, path)
    with pytest.raises(ValueError, match="cls_token"):
        vits.load_control(path, _hash(path))
    save_file({"cls_token": torch.ones(1, 1, 384)}, path)
    with pytest.raises(ValueError, match="backbone"):
        vits.load_control(path, _hash(path))


def test_deterministic_topk_no_suppression_and_lower_id_wins_ties():
    scores = torch.zeros(2, 1369)
    scores[0, [42, 43, 79, 80]] = 4
    scores[1, 1368] = 1
    result = vits.deterministic_topk(scores, 16)
    assert result.dtype == torch.long and result.device == scores.device
    assert result.tolist() == [[42, 43, 79, 80, *range(12)], [1368, *range(15)]]
    for k in (0, 1370):
        with pytest.raises(ValueError):
            vits.deterministic_topk(scores, k)
    with pytest.raises(ValueError, match="FP32"):
        vits.deterministic_topk(scores.bfloat16(), 16)
    scores[0, -1] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        vits.deterministic_topk(scores, 16)


def _resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    directory = tmp_path_factory.mktemp("joint")
    path = directory / "pair.pt"
    parity = directory / "reference.pt"
    provenance = directory / "provenance.json"
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        selector, extractor = _net(98, 6), _net(518, 12)
        _source_settings(selector)
        _source_settings(extractor)
        head = nn.ModuleDict({"w1": nn.Linear(384, 1536), "w2": nn.Linear(1536, 36)})
        torch.save({"selector": {"backbone": selector.state_dict(), "head": head.state_dict()},
                    "extractor": extractor.state_dict()}, path)
        images = torch.randn(1, 3, 518, 518)
        tokens = selector.forward_features(_resize(images, 98))
        logits = head.w2(F.gelu(head.w1(tokens[:, 5:]), approximate="tanh"))
        grid = F.pixel_shuffle(logits.transpose(1, 2).reshape(1, 36, 7, 7), 6)
        scores = _resize(grid, 37).flatten(1)
        prefix = tokens[:, :5]
        reference = dict(images=images, prefix=prefix, scores=scores, checkpoint_sha256=_hash(path))
        for k in (16, 72, 128):
            ids = torch.argsort(-scores, dim=1, stable=True)[:, :k]
            cls, patches = _sparse_reference(extractor, images, ids, prefix)
            reference.update({f"ids_k{k}": ids, f"cls_k{k}": cls, f"patches_k{k}": patches})
    torch.save(reference, parity)
    metadata = dict(origin="reconstruction", method="stop-gradient", epochs=400,
                    selector_source="synthetic/step", extractor_source="synthetic/step",
                    sha256=reference["checkpoint_sha256"], parity_sha256=_hash(parity))
    provenance.write_text(json.dumps(metadata))
    return path, provenance, parity, reference


@pytest.fixture(scope="module")
def matched(source):
    return vits.load_matched(*source[:3])


def test_joint_selector_stays_fp32_and_extractor_requires_prefix(source, matched):
    ref = source[3]
    images = ref["images"]
    assert not matched.training and all(not p.requires_grad for p in matched.parameters())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        prefix, scores = matched.select(images)
    assert prefix.shape == (1, 5, 384) and scores.shape == (1, 1369)
    assert prefix.dtype == scores.dtype == torch.float32
    torch.testing.assert_close(prefix, ref["prefix"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(scores, ref["scores"], atol=1e-4, rtol=1e-4)
    for k in (16, 72, 128):
        ids = vits.deterministic_topk(scores, k)
        assert torch.equal(ids, ref[f"ids_k{k}"])
        cls, patches = matched(images, ids, prefix)
        torch.testing.assert_close(cls, ref[f"cls_k{k}"], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(patches, ref[f"patches_k{k}"], atol=1e-4, rtol=1e-4)
    for bad in (None, prefix[:, :1], prefix.bfloat16()):
        with pytest.raises(ValueError, match="selector prefix"):
            matched(images, ids, bad)
    with pytest.raises(ValueError, match="518"):
        matched.select(images[:, :, :98, :98])


@pytest.mark.parametrize("key", [
    "prefix", "scores", "ids_k16", "cls_k72", "patches_k128",
])
def test_source_parity_rejects_independent_output_drift(source, matched, key):
    ref = source[3].copy()
    ref[key] = ref[key].contiguous().clone()
    ref[key].view(-1)[0] += 1
    with pytest.raises(ValueError, match=key):
        vits.verify_parity(matched, ref, ref["checkpoint_sha256"])


def test_joint_loading_requires_provenance_pin_and_source_evidence(source, tmp_path):
    path, provenance, parity, reference = source
    altered = tmp_path / "changed.json"
    metadata = json.loads(provenance.read_text())
    altered.write_text(json.dumps(metadata | {"extractor_source": "other"}))
    with pytest.raises(ValueError, match="same source"):
        vits.load_matched(path, altered, parity)
    altered.write_text(json.dumps(metadata | {"parity_sha256": "f" * 64}))
    with pytest.raises(ValueError, match="parity SHA-256"):
        vits.load_matched(path, altered, parity)
    corrupt = tmp_path / "other.pt"
    torch.save(reference | {"checkpoint_sha256": "0" * 64}, corrupt)
    altered.write_text(json.dumps(metadata | {"parity_sha256": _hash(corrupt)}))
    with pytest.raises(ValueError, match="identify the joint checkpoint"):
        vits.load_matched(path, altered, corrupt)
