"""Training-only teacher peak coverage on the fixed Stage 2 grid."""

from contextlib import nullcontext
import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import stage2_model as stage
import stage2_train as train
from test_ablation_features import weights  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_model import model  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401


def test_coverage_cli():
    base = ["--arm", "fixed", "--output", "unused"]
    assert train.parse_args(base).coverage_weight == 0
    enabled = [*base, "--coverage-weight", "0.1"]
    assert train.parse_args(enabled).coverage_weight == 0.1
    for other in (["--arm", "progressive"], ["--epochs", "6"], ["--fresh-head"],
                  ["--fresh-head", "--foveas", "2"], ["--native-nms"], ["--native-nms", "--compile"],
                  ["--transport", "bf16"], ["--map-weight", "0.5"], ["--final-grid", "37"]):
        with pytest.raises(SystemExit):
            train.parse_args([*enabled, *other])
    for weight in ("-0.1", "0.2", "inf", "nan"):
        with pytest.raises(SystemExit):
            train.parse_args([*base, "--coverage-weight", weight])


def test_mixture_matches_dense_fp64_kl_and_gradients():
    maps = torch.rand(2, 4, 37**2, generator=torch.Generator().manual_seed(26), requires_grad=True)
    ids = torch.stack((torch.arange(72) * 2, 1368 - torch.arange(72) * 2))
    # Independent dense probability-space reference, including the uniform target entropy.
    p = (maps.double() / 0.25).softmax(-1).mean(1)
    q = torch.zeros_like(p).scatter_(1, ids, 1 / 72)
    expected = F.kl_div(p.log(), q, reduction="batchmean")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = stage.coverage_kl(maps, ids)
    assert actual.ndim == 0 and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=1e-6)
    grad, = torch.autograd.grad(actual, maps)
    reference, = torch.autograd.grad(expected, maps)
    torch.testing.assert_close(grad, reference, rtol=1e-5, atol=1e-7)
    assert (grad.abs().sum(-1) > 0).all() and (grad[:, :, 700] > 0).all()
    assert stage.coverage_kl(torch.ones_like(maps), ids).item() == pytest.approx(math.log(1369 / 72))
    extreme = torch.zeros_like(maps)
    extreme[:, :, 700] = 10000
    loss = stage.coverage_kl(extreme.requires_grad_(), ids)
    assert loss > 39000 and torch.isfinite(torch.autograd.grad(loss, extreme)[0]).all()


def test_shared_teacher_and_coverage_only_backward(model, monkeypatch):
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(26))
    model.train()
    teacher, picks, kept = [], [], []
    model.selector.register_forward_hook(lambda _, args, out: teacher.append(out["selector_map"]))
    model.extractor.register_forward_pre_hook(lambda _, args: kept.append(args[2]))
    select = stage.select_per_map_nms_batched

    def observe(maps, k, grid, min_dist):
        assert maps.device.type == "cpu" and not maps.requires_grad
        assert (k, grid, min_dist) == (72, 37, 2)
        ids = select(maps, k, grid, min_dist)
        picks.append((maps, ids))
        return ids

    monkeypatch.setattr(stage, "select_per_map_nms_batched", observe)
    logits, kl, loss = model(images, 37, coverage=True)
    assert len(teacher) == 1 and len(picks) == 2
    assert torch.equal(picks[0][0], teacher[0][:, None])
    assert torch.equal(kept[0], picks[1][1])
    assert torch.equal(loss, stage.coverage_kl(picks[1][0], select(teacher[0][:, None], 72, 37, 2)))
    loss.backward()
    assert all(p.grad is None for part in (model.selector, model.extractor, model.classifier)
               for p in part.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters())
    assert sum(p.grad.abs().sum() for p in model.head.parameters()) > 0
    torch.testing.assert_close(model(images, 37), (logits, kl), rtol=0, atol=0)
    assert torch.equal(kept[0], kept[1]) and len(picks) == 3
    with pytest.raises(ValueError, match="Coverage"):
        model(images, 18, coverage=True)
    assert len(model.eval()(images, 37)) == 2 and len(picks) == 4


def test_weighted_update_and_unweighted_step_log(model):
    ctx = _ctx()
    x = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(26))
    y = torch.tensor([1, 7])
    data = TensorDataset(x, y)
    loader = DataLoader(data, batch_size=2, sampler=DistributedSampler(data, 1, 0, shuffle=False))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    logits, kl, coverage = model.train()(x, 37, coverage=True)
    ce = F.cross_entropy(logits, y)
    (ce + kl + 0.1 * coverage).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    logs = []
    with train.XProfCapture(ctx.device, "coverage", total_steps=1, enabled=False) as profile:
        row = train.train_epoch(model, loader, 0, 37, optimizer, train.make_grad_scaler(ctx.device),
                                ctx, SimpleNamespace(log=logs.append), train.StepPerfTracker(ctx.device),
                                profile, coverage_weight=0.1)
    for key, value in (("ce", ce), ("kl", kl), ("coverage_kl", coverage), ("grad_norm", norm)):
        assert logs[0]["train/" + key] == row[key] == value.item()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.grad, grads[name])


def test_coverage_profile_resume_and_legacy_schema(weights, root, split, tmp_path, monkeypatch):
    checkpoint, head, _ = weights
    logs, calls = [], []
    run = SimpleNamespace(log=logs.append, url="offline", summary={}, save=lambda *a, **kw: None)
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    monkeypatch.setattr(train, "init_wandb_run", lambda **kw: nullcontext(run))
    monkeypatch.setattr(train, "log_checkpoint_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(train.XProfCapture, "log_to_wandb", lambda *a, **kw: None)
    original = stage.coverage_kl

    def observe(maps, ids):
        calls.append(ids.shape)
        return original(maps, ids)

    monkeypatch.setattr(stage, "coverage_kl", observe)

    def fit(label, *flags):
        folder = tmp_path / label
        args = train.parse_args(["--arm", "fixed", "--checkpoint", str(checkpoint), "--head", str(head),
                                 "--root", str(root), "--ade-root", str(split), "--workers", "0",
                                 "--batch-size", "1", "--transport", "fp32", "--output", str(folder), *flags])
        train.train_stage2(args, _ctx())
        return json.loads((folder / "metrics.json").read_bytes()), train.load_state_dict_cpu(folder / "weights.pt")

    enabled = ["--coverage-weight", "0.1"]
    report, final = fit("coverage", *enabled, "--profile-after-training")
    config = report["config"]
    assert config["coverage_weight"] == 0.1 and config["coverage_temperature"] == 0.25
    assert calls == [(1, 72)] * (3 * 9 + 8)  # No auxiliary selection during validation.
    assert [r["epoch/coverage_kl"] for r in logs if "epoch/coverage_kl" in r] == [
        row["coverage_kl"] for row in report["history"]]
    assert sum("train/coverage_kl" in r for r in logs) == 6
    resume = tmp_path / "coverage" / "resume.pt"
    saved = train.load_state_dict_cpu(resume)
    assert saved["config"] == config and saved["history"] == report["history"][:2]
    resumed, restored = fit("resumed", *enabled, "--resume", str(resume))
    assert resumed["first_epoch"] == 2
    torch.testing.assert_close(restored, final, rtol=0, atol=0)
    for key in ("coverage_kl", "ce", "kl", "grad_norm"):
        assert resumed["history"][-1][key] == report["history"][-1][key]
    with pytest.raises(ValueError, match="identical"):
        fit("wrong", "--resume", str(resume))
    saved["config"]["coverage_temperature"] = 1.
    wrong = tmp_path / "temperature.pt"
    torch.save(saved, wrong)
    with pytest.raises(ValueError, match="identical"):
        fit("wrong-temp", *enabled, "--resume", str(wrong))

    calls.clear()
    logs.clear()
    baseline, reference = fit("baseline")
    zero, actual = fit("zero", "--coverage-weight", "0")
    assert not calls and not any("coverage" in key for r in logs for key in r)
    assert baseline["config"] == zero["config"] == {
        k: v for k, v in config.items() if not k.startswith("coverage_")}
    assert baseline["pairing"] == report["pairing"]
    assert all("coverage_kl" not in row for row in zero["history"])
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    with pytest.raises(ValueError, match="identical"):
        fit("wrong-arm", *enabled, "--resume", str(tmp_path / "baseline" / "resume.pt"))
