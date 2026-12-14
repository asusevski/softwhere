"""Paired fixed-grid runs that remove only the task gradient into the selector."""

from contextlib import nullcontext
import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import stage2_train as train
from stage2_transfer import Stage2Transfer, _source
from test_ablation_features import weights  # noqa: F401
from test_bf16_training import run_job  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_model import model  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401


def test_stop_task_gradient_cli():
    base = ["--arm", "fixed", "--output", "unused"]
    assert not train.parse_args(base).stop_task_gradient
    stop = [*base, "--stop-task-gradient"]
    assert train.parse_args(stop).stop_task_gradient
    assert train.parse_args([*stop, "--transport", "fp32", "--profile-after-training"]).stop_task_gradient
    for other in (["--arm", "progressive"], ["--epochs", "6"], ["--fresh-head"],
                  ["--fresh-head", "--foveas", "8"], ["--native-nms"], ["--native-nms", "--compile"],
                  ["--transport", "bf16"], ["--map-weight", "0"], ["--map-weight", "0.5"],
                  ["--coverage-weight", "0.1"], ["--coverage-weight", "0.1", "--coverage-assignment", "rank"],
                  ["--final-grid", "37"]):
        with pytest.raises(SystemExit):
            train.parse_args([*stop, *other])


@pytest.mark.parametrize("amp", [False, True])
def test_detach_only_blocks_ce_into_head(model, amp):
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(30))
    labels = torch.tensor([1, 7])
    active = {n: p for n, p in model.named_parameters() if p.requires_grad}
    kept = []

    def capture(_, args, kwargs):
        kept.append((args[2], kwargs["keep_gate"]))

    def gradients(loss):
        values = torch.autograd.grad(loss, tuple(active.values()), allow_unused=True, retain_graph=True)
        return dict(zip(active, values, strict=True))

    model.extractor.register_forward_pre_hook(capture, with_kwargs=True)
    assert not model.stop_task_gradient
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        logits, kl = model.train()(images, 37)
    ce = F.cross_entropy(logits, labels)
    baseline = gradients(ce)
    model.stop_task_gradient = True
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        new_logits, new_kl = model(images, 37)
    torch.testing.assert_close((new_logits, new_kl), (logits, kl), rtol=0, atol=0)
    assert torch.equal(kept[0][0], kept[1][0])
    assert torch.equal(kept[0][1], kept[1][1]) and (kept[1][1] == 1).all()
    assert kept[0][1].requires_grad and not kept[1][1].requires_grad
    new_ce = F.cross_entropy(new_logits, labels)
    stopped, teacher, joint = gradients(new_ce), gradients(new_kl), gradients(new_ce + new_kl)
    for name in active:
        if name.startswith("head."):
            assert stopped[name] is None
            assert torch.equal(joint[name], teacher[name])
        else:
            assert teacher[name] is None
            assert torch.equal(joint[name], stopped[name]) and torch.equal(stopped[name], baseline[name])
        assert torch.isfinite(joint[name]).all()
    for prefix in ("head.tl.", "head.sr_refine.", "extractor.", "classifier."):
        for grads in (baseline, joint):
            assert sum(g.abs().sum() for n, g in grads.items() if n.startswith(prefix)) > 0
    assert all(not p.requires_grad for p in model.selector.parameters())
    with torch.no_grad():
        model.eval()
        actual = model(images, 37)
        model.stop_task_gradient = False
        torch.testing.assert_close(actual, model(images, 37), rtol=0, atol=0)


def test_stopped_step_reports_unclipped_head_and_updates_both_modules(model):
    ctx = _ctx()
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(30))
    labels = torch.tensor([1, 7])
    data = TensorDataset(images, labels)
    loader = DataLoader(data, batch_size=2, sampler=DistributedSampler(data, 1, 0, shuffle=False))
    model.stop_task_gradient = True
    # No decay, so parameter changes require a gradient.
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0)
    logits, kl = model.train()(images, 37)
    (F.cross_entropy(logits, labels) + kl).backward()
    head_norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.head.parameters()]))
    global_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert global_norm > 1
    expected = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    before = {n: p.detach().clone() for n, p in model.head.named_parameters()}

    with train.XProfCapture(ctx.device, "test", total_steps=1, enabled=False) as profile:
        row = train.train_epoch(model, loader, 0, 37, optimizer, train.make_grad_scaler(ctx.device),
                                ctx, None, train.StepPerfTracker(ctx.device), profile, grad_head=model.head)
    assert row["grad_norm"] == global_norm.item()
    assert row["head_grad_norm"] == pytest.approx(head_norm.item(), rel=2e-5, abs=0)
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.grad, expected[name]), name
    for prefix in ("tl.", "sr_refine."):
        assert any(not torch.equal(before[n], p) for n, p in model.head.named_parameters() if n.startswith(prefix))


def test_matched_roles_replay_and_resume(run_job, weights, tmp_path, monkeypatch):
    calls, logs, forwards = [], [], []
    run = SimpleNamespace(log=logs.append, url="offline", summary={}, save=lambda *a, **kw: None)

    def capture(**options):
        calls.append(options)
        return nullcontext(run)

    forward = train.Stage2Model.forward

    def observe(self, *args, **kwargs):
        if self.training:
            forwards.append(self.stop_task_gradient)
        return forward(self, *args, **kwargs)

    monkeypatch.setattr(train.Stage2Model, "forward", observe)
    monkeypatch.setattr(train, "init_wandb_run", capture)
    monkeypatch.setattr(train, "log_checkpoint_artifact", lambda *a, **kw: None)
    common = ["--arm", "fixed", "--batch-size", "1"]
    legacy, initial = run_job("legacy", *common)
    assert {"stop_task_gradient", "transport", "batch_bytes"}.isdisjoint(legacy["config"])
    assert all("head_grad_norm" not in row for row in legacy["history"])
    flags = [*common, "--transport", "fp32", "--profile-after-training"]
    roles = ("f42", "t42", "t43", "f43")
    reports, states = {}, {}
    for role in roles:
        stopped = role.startswith("t")
        extra = ["--stop-task-gradient"] if stopped else []
        logs.clear()
        forwards.clear()
        report, state = run_job(role, *flags, "--seed", role[1:], *extra)
        reports[role], states[role] = report, state
        assert forwards == [stopped] * (3 * 9 + 8)
        config = report["config"]
        assert calls[-1]["config"] == config
        assert calls[-1]["name"].endswith("-stop-task-gradient") == stopped
        assert config.get("stop_task_gradient") is (True if stopped else None)
        assert "coverage_weight" not in config and all("coverage_kl" not in row for row in report["history"])
        assert [r["epoch/head_grad_norm"] for r in logs if "epoch/head_grad_norm" in r] == [
            row["head_grad_norm"] for row in report["history"]]
        steps = [r for r in logs if "train/head_grad_norm" in r]
        assert len(steps) == 6
        for row in steps:
            assert 0 < row["train/head_grad_norm"] <= row["train/grad_norm"] < math.inf

    assert reports["f42"]["config"] == train._resume_config(legacy["config"])
    torch.testing.assert_close(initial, states["f42"], rtol=0, atol=0)
    for seed in ("42", "43"):
        f, t = reports["f" + seed], reports["t" + seed]
        assert t["config"] == dict(f["config"], stop_task_gradient=True)
        assert t["pairing"] == f["pairing"]
        assert t["checkpoint_sha256"] != f["checkpoint_sha256"]
    checkpoint, _, device = weights
    transfer = Stage2Transfer(checkpoint, {r: tmp_path / r for r in roles}, device, (2,))
    assert transfer.labels == roles
    for role, info in transfer.provenance.items():
        assert info["seed"] == int(role[1:])
        assert info["weights_sha256"] == reports[role]["checkpoint_sha256"]
        assert info.get("stop_task_gradient") is (True if role.startswith("t") else None)

    stopped_resume = ["--resume", str(tmp_path / "t42" / "resume.pt")]
    restored, state = run_job("resumed", *flags, "--stop-task-gradient", *stopped_resume)
    assert restored["first_epoch"] == 2
    torch.testing.assert_close(state, states["t42"], rtol=0, atol=0)
    for key in ("ce", "kl", "grad_norm", "head_grad_norm"):
        assert restored["history"][-1][key] == reports["t42"]["history"][-1][key]
    with pytest.raises(ValueError, match="identical"):
        run_job("resume-f", *flags, *stopped_resume)
    with pytest.raises(ValueError, match="identical"):
        run_job("resume-t", *flags, "--stop-task-gradient", "--resume", str(tmp_path / "f42" / "resume.pt"))

    folder = tmp_path / "t42"
    report = reports["t42"]
    for override in ({"stop_task_gradient": 1}, {"stop_task_gradient": False},
                     {"coverage_weight": 0.1, "coverage_temperature": 0.25}, {"map_weight": 0.0}):
        bad = dict(report, config={**report["config"], **override})
        (folder / "metrics.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="stop_task_gradient"):
            _source(folder, report["config"]["checkpoint_sha256"])
