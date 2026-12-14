"""Offline frozen-transfer checks with tiny DINO-shaped weights and real v10 heads."""

import hashlib
import json

import pytest
import torch

from device_utils import save_checkpoint_cpu
from modeling import TokenLearnerSelectorHead
from patch_selection import select_per_map_nms_batched
from stage2_model import Stage2Model
from stage2_transfer import Stage2Transfer, _maps, _source, grid_ids, methods
from swap_features import _GRID_IDS
from test_ablation_features import weights  # noqa: F401
from transfer_features import TransferFeatures
from utils import upsample_grid_nn


def source(folder, checkpoint, s=4):
    folder.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42+s)
        head = TokenLearnerSelectorHead(16, num_tokens=s, sr_mode="conv", sr_ratio=4).eval()
    path = folder / "weights.pt"
    # Incompatible downstream weights must never be installed on the transfer model.
    save_checkpoint_cpu(dict(head=head.state_dict(), extractor={"bad": torch.tensor(float("nan"))},
                             classifier={"bad": torch.tensor(float("nan"))}), path)
    cfg = dict(arm="fixed", seed=42, epochs=3, grid=37, foveas=s, map_weight=0.5, nms_distance=2,
               checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    report = dict(config=cfg, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  history=[dict(epoch=i, resolution=37) for i in (1, 2, 3)])
    (folder / "metrics.json").write_text(json.dumps(report))
    return head, report


def test_grid_centers_and_method_order():
    assert torch.equal(grid_ids(72), _GRID_IDS)
    assert grid_ids(16).tolist() == [37*y+x for y in (4,13,23,32) for x in (4,13,23,32)]
    ids = grid_ids(128)
    assert ids.dtype == torch.long and ids.device.type == "cpu"
    assert len(ids) == len(set(ids.tolist())) == 128
    assert ids.min() >= 0 and ids.max() < 37**2 and (ids.diff() > 0).all()
    rows, counts = (ids//37).unique(return_counts=True)
    assert counts.tolist() == [12,11,12,12,11,12,11,12,12,11,12]
    assert rows.tolist() == [int((i+.5)*37/11) for i in range(11)]
    for r, n in zip(rows, counts.tolist()):
        assert (ids[ids//37 == r] % 37).tolist() == [int((j+.5)*37/n) for j in range(n)]
    assert methods(["z", "a"], (2, 1)) == [
        "lookwhere", "lookwhere_nms", "grid", "z_d2", "z_d1", "a_d2", "a_d1",
    ]
    assert methods(["x"], (3,)) == ["lookwhere", "lookwhere_nms", "grid", "lookwhere_d3", "x_d3"]
    with pytest.raises(ValueError):
        grid_ids(64)
    for ds in ((), (0,), (4,), (True,), (1, 1)):
        with pytest.raises(ValueError):
            methods(["x"], ds)
    for labels in (["same","same"], [""], ["lookwhere"]):
        with pytest.raises(ValueError):
            methods(labels, (1, 2, 3))


@pytest.mark.parametrize("task", ["hr", "ade"])
@torch.inference_mode()
def test_joint_transfer_and_map_parity(weights, tmp_path, task):
    checkpoint, initial, device = weights
    labels = {"s2": 2, "s4": 4, "s8": 8}
    folders = {name: tmp_path/name for name in labels}
    references = {key: source(folders[key], checkpoint, s) for key, s in labels.items()}
    model = Stage2Transfer(checkpoint, folders, device, (1, 2, 3))
    assert all(not m.training for m in model.modules())
    assert all(not p.requires_grad for p in model.parameters())
    for label, (_, meta) in references.items():
        assert model.provenance[label] == dict(weights_sha256=meta["checkpoint_sha256"],
                                               foveas=labels[label], seed=42, arm="fixed",
                                               map_weight=.5, nms_distance=2)
    json.dumps(model.provenance, allow_nan=False)
    base = Stage2Model(checkpoint, initial, device, num_classes=10).eval()
    for name, p in model.model.extractor.state_dict().items():
        assert torch.equal(p, base.extractor.state_dict()[name])
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(13))
    positions = (torch.empty(2, 0, dtype=torch.long) if task == "hr" else
                 torch.tensor([[0, 3, 37, 200, 400, 600, 755, 1311, 1368, -1],
                               [1, 6, 66, 339, 452, 661, 742, 1187, 1368, 17]]))
    selected = base.selector(images, fp32_resize=True)
    reference_maps = {}
    for module, (key, (head, _)) in zip(model.heads, references.items(), strict=True):
        base.head = head
        reference_maps[key] = base.maps(selected["patch_tokens"], 37)
        assert torch.equal(_maps(module, selected["patch_tokens"]), reference_maps[key])

    selector_calls, tokens, calls = [], [], []
    model.model.selector.register_forward_hook(lambda _, args, out: selector_calls.append(out))
    for module in model.heads:
        module.register_forward_pre_hook(lambda _, args: tokens.append(args[0]))
    model.model.extractor.register_forward_pre_hook(
        lambda _, args: calls.append((args[1], args[2], torch.is_autocast_enabled("cpu"))))
    budgets = (16, 72, 128)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        results = model(images, positions, budgets)
    assert len(selector_calls) == 1 and len(tokens) == 3
    assert all(token is selector_calls[0]["patch_tokens"] for token in tokens)
    assert torch.equal(selector_calls[0]["prefix_tokens"], selected["prefix_tokens"])
    assert list(results) == [f"{name}_k{k}" for k in budgets for name in methods(labels, (1, 2, 3))]
    assert len(calls) == len(results) == 39
    for (key, actual), (prefix, ids, amp) in zip(results.items(), calls, strict=True):
        name, budget = key.rsplit("_k", 1)
        k = int(budget)
        assert amp and prefix is selector_calls[0]["prefix_tokens"]
        if name == "grid":
            expected = grid_ids(k).repeat(2, 1)
        elif name == "lookwhere":
            expected = selected["selector_map"].argsort(descending=True, stable=True)[:, :k]
        else:
            scores = (selected["selector_map"][:, None] if name.startswith("lookwhere")
                      else reference_maps[name.split("_")[0]])
            d = 2 if name == "lookwhere_nms" else int(name[-1])
            expected = select_per_map_nms_batched(scores, k, 37, min_dist=d)
        assert torch.equal(ids, expected)
        assert actual.device.type == "cpu" and actual.dtype == torch.float32
        with torch.autocast("cpu", dtype=torch.bfloat16):
            target = base.extractor(images, selected["prefix_tokens"], expected,
                                    return_sparse=task=="ade", return_only_cls=task=="hr").float()
        if task == "ade":
            target = upsample_grid_nn(expected, target, 37, query_ids=positions.clamp_min(0),
                                      canonical_ties=True)
        assert torch.equal(actual, target)


@torch.inference_mode()
def test_teacher_ties_and_bad_maps(weights, tmp_path):
    checkpoint, initial, device = weights
    source(tmp_path/"s", checkpoint)
    model = Stage2Transfer(checkpoint, {"s": tmp_path/"s"}, device, (1,))
    base = TransferFeatures(checkpoint, initial, device, spacing_control=True)
    for m in (model, base):
        m.model.selector.head.w2.weight.zero_()
        m.model.selector.head.w2.bias.zero_()
    images, positions = torch.randn(1, 3, 518, 518), torch.empty(1, 0, dtype=torch.long)
    ids = []
    model.model.extractor.register_forward_pre_hook(lambda _, args: ids.append(args[2]))
    out = model(images, positions, (16,))
    assert torch.equal(ids[0], torch.arange(16)[None])
    original = base(images, positions, (16,))
    for key in ("lookwhere_k16", "lookwhere_nms_k16"):
        assert torch.equal(out[key], original[key])
    model.heads[0].sr_refine[-1].bias[0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        model(images, positions, (16,))
    model.heads[0].sr_refine[-1].bias.zero_()
    model.model.selector.head.w2.bias.fill_(torch.inf)
    with pytest.raises(ValueError, match="Nonfinite"):
        model(images, positions, (16,))


def test_reject_mismatched_source(weights, tmp_path):
    checkpoint, _, _ = weights
    folder = tmp_path/"source"
    _, valid = source(folder, checkpoint)
    digest = valid["config"]["checkpoint_sha256"]
    (folder/"metrics.json").write_text("{}")
    with pytest.raises(ValueError, match="config"):
        _source(folder, digest)
    for key, bad in (("grid", 18), ("map_weight", float("nan")), ("map_weight", -.1),
                     ("nms_distance", 0), ("seed", True), ("arm", "other"), ("epochs", 2),
                     ("foveas", 3), ("foveas", 4.), ("checkpoint_sha256", "wrong")):
        config = {**valid["config"], key: bad}
        (folder/"metrics.json").write_text(json.dumps(dict(valid, config=config)))
        with pytest.raises(ValueError):
            _source(folder, digest)
    invalid = json.loads(json.dumps(valid))
    invalid["history"][-1]["resolution"] = 18
    (folder/"metrics.json").write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="grid"):
        _source(folder, digest)
    (folder/"metrics.json").write_text(json.dumps(valid))
    (folder/"weights.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        _source(folder, digest)

def test_reject_invalid_head_even_when_file_digest_matches(weights, tmp_path):
    checkpoint, _, device = weights
    folder = tmp_path/"bad-head"
    head, report = source(folder, checkpoint)
    state = head.state_dict()
    state["sr_refine.2.bias"][0] = -torch.inf
    save_checkpoint_cpu({"head": state}, folder/"weights.pt")
    report["checkpoint_sha256"] = hashlib.sha256((folder/"weights.pt").read_bytes()).hexdigest()
    (folder/"metrics.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Nonfinite"):
        Stage2Transfer(checkpoint, {"s": folder}, device, (2,))
