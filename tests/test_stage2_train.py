"""Stage 2 boundaries, fixed validation shapes and CPU epoch recovery."""

import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from device_utils import DistributedContext, load_state_dict_cpu
import stage2_train as stage2


CTX = DistributedContext(False, 0, 0, 1, None, torch.device("cpu"))


class Pilot(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 3)
        self.extractor = nn.Linear(3, 2)
        self.classifier = nn.Linear(2, 2)

    def forward(self, images, resolution):
        assert len(images) == 4
        if not self.training:
            assert resolution == 37
        x = self.head(images) * resolution / 37
        return self.classifier(self.extractor(x)), x.square().mean()


def test_phase_boundaries_and_validation():
    for arm, expected in (("fixed", [37] * 6), ("progressive", [6, 6, 18, 18, 37, 37])):
        assert [stage2.resolution_at(arm, i, 6) for i in range(6)] == expected
    for option, value in (("--epochs", "4"), ("--lr", "nan"), ("--seed", "-1")):
        with pytest.raises(SystemExit):
            stage2.parse_args(["--arm", "fixed", "--output", "unused", option, value])


def test_val_rejects_reordered_rows():
    val = TensorDataset(torch.ones(5, 3), torch.zeros(5, dtype=torch.long), torch.arange(5).flip(0))
    with pytest.raises(ValueError, match="unshuffled"):
        stage2.validate(Pilot(), DataLoader(val, batch_size=4), CTX)


def test_joint_training_restores_all_weights_and_moments(tmp_path, monkeypatch):
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    monkeypatch.setattr(stage2.XProfCapture, "log_to_wandb", lambda *a, **kw: {})
    monkeypatch.setattr(stage2, "evaluate_recall", lambda *a, **kw: {
        "hits": [1, 0], "nms_hits": [2, 0], "totals": [3, 0],
    })
    torch.manual_seed(1)
    images = torch.randn(8, 3)
    targets = torch.arange(8) % 2
    dataset = TensorDataset(images, targets)
    train = DataLoader(dataset, batch_size=4, sampler=DistributedSampler(dataset, 1, 0))
    val = DataLoader(TensorDataset(images[:5], targets[:5], torch.arange(5)), batch_size=4)
    cfg = dict(epochs=3, weight_decay=0.01, k=72, draws_per_epoch=8, arm="progressive")

    def fit(name, resume=None):
        args = stage2.parse_args(["--arm", cfg["arm"], "--output", str(tmp_path / name),
                                  "--lr", "0.01", "--batch-size", "4"])
        args.output.mkdir()
        args.resume = resume
        model = Pilot()
        initial = {k: p.clone() for k, p in model.named_parameters()}
        stage2.fit(args, CTX, model, train, val, cfg, None, name)
        assert all(not torch.equal(p, initial[k]) for k, p in model.named_parameters())
        result = json.loads((args.output / "metrics.json").read_text())
        assert len(result["val_hits"]) == 5
        assert [row["resolution"] for row in result["history"]] == [6, 18, 37]
        assert result["final"]["final/ade_small_recall_pct"] == pytest.approx(100 / 3)
        return load_state_dict_cpu(args.output / "weights.pt")

    original = fit("complete")
    path = tmp_path / "complete" / "resume.pt"
    resumed = fit("continuation", path)
    for part in stage2.PARTS:
        for name in original[part]:
            assert torch.equal(original[part][name], resumed[part][name])
    cfg["arm"] = "fixed"
    with pytest.raises(ValueError, match="identical training"):
        fit("bad", path)


def test_separate_profile_cannot_change_checkpoint_or_training_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    monkeypatch.setattr(stage2, "evaluate_recall", lambda *a, **kw: {
        "hits": [1], "nms_hits": [1], "totals": [2],
    })
    traces = []
    monkeypatch.setattr(stage2.XProfCapture, "log_to_wandb", lambda self, run, perf_tracker, **kw:
                        traces.append((self.total_steps, len(perf_tracker.step_indices))))
    images = torch.arange(96).view(32, 3).float() / 100
    labels = torch.arange(32) % 2
    dataset = TensorDataset(images, labels)
    train = DataLoader(dataset, batch_size=4, sampler=DistributedSampler(dataset, 1, 0))
    val = DataLoader(TensorDataset(images, labels, torch.arange(32)), batch_size=4)
    config = dict(weight_decay=0.01, k=72, draws_per_epoch=32, arm="fixed")

    def run(name, *options):
        torch.manual_seed(42)
        model = Pilot()
        args = stage2.parse_args(["--output", str(tmp_path / name), "--arm", "fixed", *options])
        args.output.mkdir()
        stage2.fit(args, CTX, model, train, val, config, None, name)
        saved = load_state_dict_cpu(args.output / "weights.pt")
        for part in stage2.PARTS:
            torch.testing.assert_close(saved[part], getattr(model, part).state_dict(), rtol=0, atol=0)
        return saved, json.loads((args.output / "metrics.json").read_text())

    original, old = run("original")
    measured, new = run("separate", "--profile-after-training")
    assert traces == [(24, 24), (8, 24)]
    torch.testing.assert_close(measured, original, rtol=0, atol=0)
    assert new["profile_after_training"] and new["val_hits"] == old["val_hits"]
    for before, row in zip(old["history"], new["history"], strict=True):
        assert all(before[k] == row[k] for k in ("ce", "kl", "grad_norm"))
        assert 0 < row["first_batch_seconds"] < row["train_seconds"]
        assert row["warm_draws_per_second"] == pytest.approx(20 / row["warm_seconds"])
