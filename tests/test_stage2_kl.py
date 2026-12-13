"""CPU regression checks for weighting the spatial KL in warm Stage 2 training."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import stage2_train as train
from test_ablation_features import weights  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_model import model  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401


def test_map_weight_cli():
    base = ["--arm", "fixed", "--output", "unused"]
    default = train.parse_args(base)
    assert default.map_weight == 1.0 and default.foveas == 4 and not default.fresh_head
    for invalid in ("-0.1", "nan", "inf", "-inf", "1e400"):
        with pytest.raises(SystemExit):
            train.parse_args([*base, f"--map-weight={invalid}"])


@pytest.mark.parametrize("weight", [0.0, 0.1, 0.5, 1.0, 2.0])
def test_weighted_gradients_and_unweighted_logging(model, weight):
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(13))
    labels = torch.tensor([1, 7])
    data = TensorDataset(images, labels)
    loader = DataLoader(data, batch_size=2, sampler=DistributedSampler(data, 1, 0, shuffle=False))
    ctx = _ctx()
    # Use the trainer's optimizer without decay so a changed weight needs a gradient.
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.0)

    # A direct backward pass checks the original unit-weight path and the CE-only gate.
    logits, kl = model.train()(images, 37)
    ce = F.cross_entropy(logits, labels)
    loss = ce if weight == 0 else ce + (kl if weight == 1 else weight * kl)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert norm > 1 and kl.item() > 0
    expected = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    before = model.head.sr_refine[-1].weight.detach().clone()

    logs = []
    with train.XProfCapture(ctx.device, "test", total_steps=1, enabled=False) as profile:
        row = train.train_epoch(model, loader, 0, 37, optimizer, train.make_grad_scaler(ctx.device),
                                ctx, SimpleNamespace(log=logs.append), train.StepPerfTracker(ctx.device),
                                profile, map_weight=weight)
    assert len(logs) == 1
    for key, value in (("ce", ce), ("kl", kl), ("grad_norm", norm)):
        assert row[key] == logs[0][f"train/{key}"] == value.item()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.grad, expected[name]), name
    for module in (model.head.tl, model.head.sr_refine):
        assert sum(p.grad.abs().sum() for p in module.parameters()) > 0
    assert not torch.equal(before, model.head.sr_refine[-1].weight)
    assert all(p.grad is None for p in model.selector.parameters())


def test_warm_run_weight_config_epoch_metrics_and_resume(weights, root, split, tmp_path, monkeypatch):
    checkpoint, head, _ = weights
    base = ["--arm", "fixed", "--seed", "43", "--checkpoint", str(checkpoint), "--head", str(head),
            "--root", str(root), "--ade-root", str(split), "--workers", "0", "--batch-size", "3"]
    calls, logs = [], []
    run = SimpleNamespace(url=None, log=logs.append, summary={}, save=lambda *a, **kw: None)

    def capture(**kw):
        calls.append(kw)
        return nullcontext(run)

    monkeypatch.setattr(train, "init_wandb_run", capture)
    monkeypatch.setattr(train, "log_checkpoint_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(train.XProfCapture, "log_to_wandb", lambda *a, **kw: None)
    actual = train.train_epoch
    seen = []

    def observe(*args, **kwargs):
        seen.append(kwargs["map_weight"])
        return actual(*args, **kwargs)

    monkeypatch.setattr(train, "train_epoch", observe)
    out = tmp_path / "k05r43"
    train.train_stage2(train.parse_args([*base, "--map-weight", "0.5", "--output", str(out)]), _ctx())
    result = json.loads((out / "metrics.json").read_bytes())
    cfg = result["config"]
    assert calls[0]["config"] == cfg and "lambda0.5" in calls[0]["name"]
    assert cfg["map_weight"] == 0.5 and seen == [0.5] * 3
    assert cfg["head_sha256"] == train.fingerprint(head) and "head_init" not in cfg
    assert (cfg["foveas"], cfg["grid"], cfg["nms_distance"], cfg["k"]) == (4, 37, 2, 72)
    epochs = [entry for entry in logs if "epoch/epoch" in entry]
    assert len(epochs) == 3
    for row, log in zip(result["history"], epochs, strict=True):
        for key in ("ce", "kl", "grad_norm"):
            assert row[key] == log[f"epoch/{key}"]

    resume = out / "resume.pt"
    assert train.load_state_dict_cpu(resume)["config"] == cfg
    args = train.parse_args([*base, "--output", str(tmp_path / "k1r43"), "--resume", str(resume)])
    with pytest.raises(ValueError, match="identical training"):
        train.train_stage2(args, _ctx())
    assert calls[-1]["config"] == dict(cfg, map_weight=1.0)
