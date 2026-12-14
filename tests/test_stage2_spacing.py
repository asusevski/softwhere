"""CPU regression tests for the final-checkpoint spacing sweep."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from device_utils import DistributedContext
from patch_selection import select_per_map_nms_batched
import stage2_recall
import stage2_spacing as spacing
from test_ablation_features import weights  # noqa: F401
from test_stage2_model import model  # noqa: F401


CPU = DistributedContext(False, 0, 0, 1, None, torch.device("cpu"))


@pytest.mark.parametrize("amp", [True, False])
@torch.no_grad()
def test_d2_matches_original_classifier_and_recall_using_one_token_pass(model, monkeypatch, amp):
    model.eval()
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(12))
    monkeypatch.setattr(spacing, "amp_autocast", lambda d: torch.autocast(d.type, torch.bfloat16, enabled=amp))
    with spacing.amp_autocast(images.device):
        logits, _ = model(images, 37)
    student, teacher = stage2_recall._selections(model, images, 72)
    passes, heads, extracts = [], [], []
    model.selector.register_forward_hook(lambda _, args, output: passes.append(output))
    model.head.register_forward_pre_hook(lambda _, args: heads.append(args[0]))
    hook = model.extractor.register_forward_pre_hook(
        lambda _, args, kw: extracts.append((args[1], args[2], kw["keep_gate"])), with_kwargs=True,
    )
    ids, preds = spacing.spacing_forward(model, images, classify=True)
    assert len(passes) == len(heads) == 1 and heads[0] is passes[0]["patch_tokens"]
    assert len(extracts) == 6
    for key, (prefix, selected, gate) in zip(ids, extracts, strict=True):
        assert prefix is passes[0]["prefix_tokens"] and torch.equal(selected, ids[key])
        assert torch.equal(gate, torch.ones_like(gate))
    assert ids["teacher_d2"].tolist() == teacher and ids["student_d2"].tolist() == student
    assert torch.equal(preds["student_d2"], logits.float().argmax(-1))
    assert set(preds) == set(ids)
    ade, empty = spacing.spacing_forward(model, images, classify=False)
    assert not empty and len(extracts) == 6 and len(ade) == 6
    hook.remove()
    for d in (1, 2, 3):
        key = f"teacher_d{d}"
        with spacing.amp_autocast(images.device):
            features = model.extractor(images, passes[0]["prefix_tokens"], ids[key],
                                       return_only_cls=True, keep_gate=torch.ones(len(images), 72, 1))
            assert torch.equal(model.classifier(features).float().argmax(-1), preds[key])
    assert all(torch.equal(ids[k], ade[k]) for k in ids)
    for d in (1, 2, 3):
        scores = passes[0]["selector_map"]
        for i, row in enumerate(scores.tolist()):
            reference = []
            for j in sorted(range(1369), key=row.__getitem__, reverse=True):
                if all(max(abs(j//37-p//37), abs(j%37-p%37)) >= d for p in reference):
                    reference.append(j)
                    if len(reference) == 72:
                        break
            assert ids[f"teacher_d{d}"][i].tolist() == reference


@pytest.mark.parametrize("channels", [1, 4])
def test_exact_fallback_after_grid_is_exhausted(channels):
    # Sixty-four Chebyshev radius-two neighborhoods cover the 37x37 lattice.
    coords = [2, 7, 12, 17, 22, 27, 32, 36]
    centers = [37*y+x for y in coords for x in coords]
    maps = torch.zeros(2, channels, 1369)
    maps[0, :, centers] = 1
    ids = select_per_map_nms_batched(maps, 72, 37, min_dist=3)
    assert ids[0, :64].tolist() == centers
    assert spacing.fallback_counts(ids, 3).tolist() == [8, 0]
    assert spacing.fallback_counts(ids, 1).tolist() == [0, 0]
    # One later point collides with two earlier points. Count it once.
    assert spacing.fallback_counts(torch.tensor([[0, 2, 1]]), 2).item() == 1


def test_reject_bad_maps_and_training(model):
    images = torch.zeros(1, 3, 518, 518)
    with pytest.raises(ValueError, match="eval"):
        spacing.spacing_forward(model.train(), images, classify=True)
    with torch.no_grad():
        model.selector.head.w2.bias[0] = torch.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        spacing.spacing_forward(model.eval(), images, classify=False)


def mock_forward(model, images, *, classify, scope=nullcontext):
    indices = images[:, 0].long()
    picks = {}
    preds = {}
    for role in ("teacher", "student"):
        for d in (1, 2, 3):
            key = f"{role}_d{d}"
            start = indices[:, None] % 7 + d
            picks[key] = start + torch.arange(72)
            if classify:
                preds[key] = (indices + (indices % d == 0) + int(role == "teacher")) % 10
    return picks, preds


@pytest.mark.parametrize("classify", [True, False])
def test_static_tail_all_padding_on_three_ranks(monkeypatch, classify):
    n = 65
    zero = torch.arange(n)
    dataset = TensorDataset(zero[:, None].float(), zero % 10, zero)
    masks = [[{j} for j in range(i % 8)] for i in range(n)]
    calls, local = [], []

    def probe(*args, **kw):
        calls.append(len(args[1]))
        return mock_forward(*args, **kw)

    def reduce(x):
        if x.ndim == 1:
            return torch.arange(1., 5.)
        local.append(x.clone())
        # Simulate the ownership sentinel here and inspect the real contributions below.
        x[:, 0] = 1
        return x

    monkeypatch.setattr(spacing, "spacing_forward", probe)
    monkeypatch.setattr(spacing, "align", lambda ctx: None)
    monkeypatch.setattr(spacing, "all_reduce_sum", reduce)
    for rank in range(4):
        ctx = DistributedContext(True, rank, rank, 4, "gloo", CPU.device)
        if classify:
            loader = DataLoader(dataset, batch_size=16, sampler=DistributedSampler(dataset, 4, rank, shuffle=False))
        else:
            data = [(torch.tensor([float(i)]), i, masks[i] if i < n else []) for i in range(128)]
            monkeypatch.setattr(stage2_recall, "_Validation", lambda _: _Blanks(data, n))
            loader = stage2_recall.validation_loader(ctx, None, 16, 0)
        rows, seconds = spacing.measure(None, loader, ctx, classify=classify)
        assert seconds == 4
        assert local[-1][:, 0].nonzero().flatten().tolist() == list(range(rank, n, 4))
    assert set(calls) == {16}
    table = torch.stack(local).sum(0)
    assert (table[:, 0] == 1).all()
    values = dict(zip(rows, table[:, 1:].T.tolist(), strict=True))
    if classify:
        assert values["student_d2_right"] == (zero % 2).tolist()
        assert all(values[f"teacher_d{d}_right"] == [0] * n for d in (1, 2, 3))
    else:
        assert values["totals"] == [i % 8 for i in range(n)]
        assert values["teacher_d3_hits"] == [max(0, i % 8 - (i % 7 + 3)) for i in range(n)]
    assert values["student_d1_overlap"] == [71] * n
    assert values["teacher_d2_overlap"] == [72] * n


class _Blanks:
    def __init__(self, data, count):
        self.data, self.count = data, count

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        return self.data[i]


def test_summary_parity_and_output(tmp_path, monkeypatch):
    val = DataLoader(TensorDataset(torch.arange(16)[:, None], torch.arange(16) % 10, torch.arange(16)),
                     batch_size=2)
    data = [(torch.tensor([i]), i, [{j} for j in range(n)]) for i, n in enumerate((0, 3, 6, 7))]
    masks = DataLoader(data, batch_size=2, collate_fn=stage2_recall._collate)
    monkeypatch.setattr(spacing, "spacing_forward", mock_forward)
    monkeypatch.setattr(spacing, "init_wandb_run", lambda **kw: nullcontext(None))
    monkeypatch.setattr(spacing.XProfCapture, "log_to_wandb", lambda *a, **kw: {})
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    source = dict(val_hits=[0, 1] * 8, ade=dict(totals=[0, 3, 6, 7], hits=[0, 0, 2, 2], nms_hits=[0, 0, 2, 2]))
    cfg = dict(arm="fixed", seed=42)
    monkeypatch.setattr(spacing, "prepare", lambda *a: (source, cfg, None, val, masks))
    args = spacing.parse_args(["--source", str(tmp_path), "--output", str(tmp_path / "out")])
    spacing.evaluate(args, CPU)
    result = json.loads((args.output / "metrics.json").read_bytes())
    summary = result["summary"]
    assert result["d2_parity"] and result["config_sha256"] == spacing.config_digest(cfg)
    assert summary["components"] == 16 and summary["crowded_components"] == 13
    assert summary["crowded_recall_pct"]["student_d2"] == pytest.approx(400/13)
    assert summary["top1_pct"]["student_d2"] == 50
    assert summary["top1_pct"]["teacher_d2"] == 0 and summary["teacher_top1_conditional"]
    assert summary["ade_overlap_pct"]["teacher_d2"] == 100
    assert summary["imagenette_fallback_picks"]["student_d1"] == 0
    assert summary["ade_fallback_images"]["teacher_d3"] == 4
    assert result["timing"]["combined_images_per_second"] > 0
    for split, key in (("imagenette", "student_d2_right"), ("ade", "totals"),
                       ("ade", "student_d2_hits"), ("ade", "teacher_d2_hits")):
        broken = json.loads(json.dumps(result))
        broken[split][key].reverse()
        with pytest.raises(ValueError, match="mismatch"):
            spacing.check_parity(source, broken["imagenette"], broken["ade"])
    with pytest.raises(FileExistsError):
        spacing.evaluate(args, CPU)


def test_restore_final_weights_and_check_hashes(tmp_path, weights, model, monkeypatch):
    checkpoint, head, _ = weights
    args = spacing.parse_args(["--source", str(tmp_path), "--output", str(tmp_path / "out"),
                               "--checkpoint", str(checkpoint), "--head", str(head)])
    info = dict(classes=list("abcdefghij"), train_count=9469, val_count=3925, train_sha256="train", val_sha256="val")
    monkeypatch.setattr(spacing, "make_loaders", lambda *a, **kw: (None, SimpleNamespace(dataset=range(3925)), info))
    monkeypatch.setattr(spacing, "validation_loader", lambda *a: SimpleNamespace(dataset=_Masks()))
    monkeypatch.setattr(spacing, "seed_all", lambda *a: None)
    config = dict(info, seed=43, arm="progressive", k=72, grid=37, foveas=4, epochs=3, nms_distance=2,
                  checkpoint_sha256=spacing.fingerprint(checkpoint), head_sha256=spacing.fingerprint(head))
    with torch.no_grad():
        model.classifier.bias.fill_(5)
    path = tmp_path / "weights.pt"
    torch.save({key: getattr(model, key).state_dict() for key in spacing.PARTS}, path)
    source = dict(config=config, ade=dict(sha256="ade"), checkpoint_sha256=spacing.fingerprint(path))
    report = tmp_path / "metrics.json"
    report.write_text(json.dumps(source))
    _, actual, restored, _, _ = spacing.prepare(args, CPU)
    assert actual["weights_sha256"] == source["checkpoint_sha256"]
    assert actual["source_config_sha256"] == spacing.config_digest(config)
    assert not restored.training and not any(p.requires_grad for p in restored.parameters())
    assert torch.equal(restored.classifier.bias, model.classifier.bias)
    source["config"]["val_sha256"] = "other"
    report.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="configuration"):
        spacing.prepare(args, CPU)
    source["config"]["val_sha256"] = "val"
    report.write_text(json.dumps(source))
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="weights SHA"):
        spacing.prepare(args, CPU)


class _Masks:
    sha256 = "ade"

    def __len__(self):
        return 2000
