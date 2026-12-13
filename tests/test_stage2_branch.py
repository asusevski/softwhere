"""Epoch-two branch integrity and matched last-epoch optimization on CPU."""

from contextlib import nullcontext
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import stage2_train as train
from test_ablation_features import weights  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_recall import _ctx, _pair, split  # noqa: F401
from test_stage2_train import Pilot


def test_branch_cli_requires_original_schedule_and_resume():
    base = ["--output", "unused", "--arm", "progressive"]
    assert train.parse_args(base).final_grid is None
    with pytest.raises(SystemExit):
        train.parse_args([*base, "--final-grid", "37"])
    for extra in (["--arm", "fixed"], ["--epochs", "6"], ["--final-grid", "6"],
                  ["--map-weight", "0.5"], ["--fresh-head"]):
        with pytest.raises(SystemExit):
            train.parse_args([*base, "--resume", "resume.pt", "--final-grid", "18", *extra])


def test_two_branches_share_state_and_validate_at_37(weights, root, split, tmp_path, monkeypatch):
    checkpoint, head, _ = weights
    labels = np.zeros((37, 37), dtype=np.uint8)
    labels[:12:2, :3] = 1
    _pair(split, 5, labels)
    argv = ["--arm", "progressive", "--root", str(root), "--ade-root", str(split),
            "--checkpoint", str(checkpoint), "--head", str(head), "--workers", "0", "--batch-size", "2"]
    snapshots, logs, names, profiles, resolutions = [], [], [], [], []
    actual = train.train_epoch

    def observe(net, loader, epoch, grid, optimizer, scaler, *args, **kwargs):
        if epoch == 2:
            snapshots.append(deepcopy((net.state_dict(), optimizer.state_dict(), scaler.state_dict(),
                                       torch.get_rng_state())))
        return actual(net, loader, epoch, grid, optimizer, scaler, *args, **kwargs)

    def capture(**kw):
        names.append(kw["name"])
        return nullcontext(SimpleNamespace(url=None, log=logs.append, summary={}, save=lambda *a, **k: None))

    def profile(self, run, perf_tracker, **kw):
        profiles.append((self.total_steps, len(perf_tracker.step_indices), self.start_step))

    def record_maps(self, tokens, grid):
        resolutions.append((self.training, grid))
        return maps(self, tokens, grid)

    maps = train.Stage2Model.maps
    monkeypatch.setattr(train.Stage2Model, "maps", record_maps)
    monkeypatch.setattr(train, "train_epoch", observe)
    monkeypatch.setattr(train, "init_wandb_run", capture)
    monkeypatch.setattr(train, "log_checkpoint_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(train.XProfCapture, "log_to_wandb", profile)
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")

    def run(name, *extra):
        logs.clear()
        resolutions.clear()
        out = tmp_path / name
        args = train.parse_args([*argv, "--output", str(out), *extra])
        train.train_stage2(args, _ctx())
        return json.loads((out / "metrics.json").read_bytes()), train.load_state_dict_cpu(out / "weights.pt")

    old, baseline = run("p42")
    resume = tmp_path / "p42" / "resume.pt"
    digest = train.fingerprint(resume)
    steps = old["config"]["steps_per_epoch"]
    assert [(row["train/step"], row["updates"]) for row in logs if "train/ce" in row] == [
        (index, index) for epoch in range(3) for index in (epoch * steps + 1, (epoch + 1) * steps)
    ]
    for grid in (37, 18):
        report, trained = run(f"g{grid}r42", "--resume", str(resume), "--final-grid", str(grid))
        assert report["config"] == dict(old["config"], final_grid=grid, resume_sha256=digest)
        assert report["history"][:2] == old["history"][:2] and report["first_epoch"] == 2
        assert [r["resolution"] for r in report["history"]] == [6, 18, grid]
        assert [g for training, g in resolutions if training] == [grid] * steps
        assert [g for training, g in resolutions if not training] == [37] * 6  # 3 batches per split
        assert profiles[-1] == (steps, steps, 3)
        assert [x["updates"] for x in logs if "updates" in x] == [2 * steps + 1, 3 * steps]
        assert [x["train/step"] for x in logs if "train/ce" in x] == [2 * steps + 1, 3 * steps]
        assert f"g{grid}r42" in names[-1]
        assert report["final"]["final/train_seconds"] == report["history"][-1]["train_seconds"]
        assert report["final"]["final/draws_per_second"] == report["history"][-1]["draws_per_second"]
        assert report["final"]["final/ade_crowded_components"] == 6
        assert report["final"]["final/ade_crowded_recall_pct"] == 100 * report["ade"]["hits"][-1] / 6
        torch.testing.assert_close(snapshots[0], snapshots[-1], rtol=0, atol=0)
        if grid == 37:
            torch.testing.assert_close(baseline, trained, rtol=0, atol=0)
            assert report["val_hits"] == old["val_hits"] and report["ade"] == old["ade"]
        else:
            assert any(not torch.equal(t, trained["head"][k]) for k, t in baseline["head"].items())
    assert len(snapshots) == 3 and train.fingerprint(resume) == digest


def test_branch_rejects_wrong_payload_before_loading_weights(tmp_path, monkeypatch):
    model = Pilot()
    optimizer = torch.optim.AdamW(model.parameters())
    ctx = _ctx()
    scaler = train.make_grad_scaler(ctx.device)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.step()
    source = dict(epochs=3, arm="progressive", steps_per_epoch=1, seed=42, map_weight=1.0)
    original = dict(config=source, history=[dict(epoch=1, resolution=6), dict(epoch=2, resolution=18)],
                    rng=train.capture_rng(ctx), weights={p: getattr(model, p).state_dict() for p in train.PARTS},
                    optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
    path = tmp_path / "resume.pt"
    monkeypatch.setattr(model.head, "load_state_dict", lambda *_: pytest.fail("premature weight load"))

    def reject(change, *, digest=None, branch=True):
        saved = deepcopy(original)
        change(saved)
        train.save_checkpoint_cpu(saved, path)
        cfg = dict(source, final_grid=18, resume_sha256=digest or train.fingerprint(path)) if branch else source
        with pytest.raises(ValueError):
            train.restore(path, cfg, model, optimizer, scaler, ctx)

    reject(lambda s: None, digest="a" * 64)
    reject(lambda s: s["config"].update(seed=43))
    reject(lambda s: s["config"].update(map_weight=True))
    reject(lambda s: s["config"].update(final_grid=37))
    reject(lambda s: s["config"].update(final_grid=37), branch=False)
    reject(lambda s: s["history"].pop())
    reject(lambda s: s["history"][0].update(resolution=37))
    reject(lambda s: s["history"][1].update(epoch=3))
    reject(lambda s: s["rng"].clear())
    reject(lambda s: s["rng"][0].update(cpu=torch.ones(3, dtype=torch.uint8)))
    reject(lambda s: s["weights"].pop("classifier"))
    reject(lambda s: s["weights"]["extractor"].clear())
    reject(lambda s: s["optimizer"]["state"][0].update(step=torch.tensor(1.0)))
    reject(lambda s: s["optimizer"]["state"][0].pop("exp_avg"))
    reject(lambda s: s.pop("scaler"))
