"""Offline checks of the two independent Stage 2 feature objectives."""

from contextlib import nullcontext
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import stage2_train as train
from feature_losses import cls_loss, dense_features, pat_loss, teacher_topk
from test_ablation_features import weights  # noqa: F401
from test_bf16_training import run_job  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_model import model  # noqa: F401
from test_stage2_recall import split  # noqa: F401
from utils import upsample_grid_nn


def test_feature_cli():
    base = ["--arm", "fixed", "--output", "unused"]
    args = train.parse_args(base)
    assert (args.lambda_cls, args.lambda_pat) == (0, 0)
    for flag in ("--lambda-cls", "--lambda-pat"):
        for value in ("0", "0.1", "0.5", "1", "2"):
            train.parse_args([*base, flag, value, "--transport", "fp32", "--profile-after-training"])
        for value in ("-1", "nan", "inf", "1e500"):
            with pytest.raises(SystemExit):
                train.parse_args([*base, flag, value])
        for extra in (["--arm", "progressive"], ["--epochs", "6"], ["--fresh-head"], ["--native-nms"],
                      ["--transport", "bf16"], ["--map-weight", "0.5"], ["--coverage-weight", "0.1"],
                      ["--stop-task-gradient"], ["--lambda-cls", "1", "--lambda-pat", "1"]):
            with pytest.raises(SystemExit):
                train.parse_args([*base, flag, "0.1", *extra])


def test_teacher_ranks_and_canonical_dense_values_and_gradients():
    scores = torch.zeros(2, 1369)
    scores[:, 77:79] = 2
    ids = teacher_topk(scores, 72)
    assert ids[0].tolist() == [77, 78, *range(70)]
    with pytest.raises(ValueError, match="Nonfinite"):
        teacher_topk(scores.fill_(torch.nan), 72)
    rng = torch.Generator().manual_seed(31)
    ids[1] = torch.randperm(1369, generator=rng)[:72]
    values = torch.randn(2, 72, 7, generator=rng, requires_grad=True)
    reference = upsample_grid_nn(ids, values, 37, canonical_ties=True).flatten(1, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = dense_features(ids, values)
        flipped = dense_features(ids.flip(1), values.flip(1))
    assert actual.dtype == torch.float32 and torch.equal(actual, flipped)
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    direction = torch.randn(actual.shape, generator=rng)
    expected, = torch.autograd.grad(reference, values, direction)
    grad, = torch.autograd.grad(actual, values, direction)
    torch.testing.assert_close(grad, expected, atol=2e-5, rtol=1e-5)
    assert pat_loss(values, ids, values.flip(1), ids.flip(1)).item() == 0


@pytest.mark.parametrize("patch", [False, True])
def test_features_one_pass_and_gradient_routes(model, patch):
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(31))
    model.train()
    teacher = deepcopy(model.extractor).requires_grad_(False).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        old = model(images, 37)
    collected = []

    def record(module, args, kwargs, output):
        collected.append((args[2], kwargs.get("keep_gate"), output))

    for extractor in (model.extractor, teacher):
        extractor.register_forward_hook(record, with_kwargs=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, kl, term = model(images, 37, feature_teacher=teacher, distill_patches=patch)
    torch.testing.assert_close((logits, kl), old, rtol=0, atol=0)
    (teacher_ids, no_gate, target), (ids, gate, result) = collected
    assert target.requires_grad is False and no_gate is None
    assert gate.requires_grad and torch.all(gate == 1)
    assert not torch.equal(ids, teacher_ids)
    assert term.dtype == torch.float32 and torch.isfinite(term) and term > 0
    if patch:
        s = upsample_grid_nn(ids, result[1].detach().float(), 37, canonical_ties=True)
        t = upsample_grid_nn(teacher_ids, target.float(), 37, canonical_ties=True)
        expected = F.mse_loss(s, t)
    else:
        expected = 1 - F.cosine_similarity(result.float(), target.float()).mean()
    torch.testing.assert_close(term, expected, atol=1e-6, rtol=1e-5)
    term.backward()
    for module in (model.head.tl, model.head.sr_refine, model.extractor):
        norm = sum(p.grad.abs().sum() for p in module.parameters() if p.requires_grad)
        assert torch.isfinite(norm) and norm > 0
    for module in (teacher, model.selector, model.classifier):
        assert all(p.grad is None for p in module.parameters())


def test_cls_target_is_detached():
    student = torch.tensor([[1., 0.], [0., 2.]], requires_grad=True)
    teacher = torch.tensor([[0., 2.], [0., 5.]], requires_grad=True)
    loss = cls_loss(student, teacher)
    assert loss.item() == 0.5
    loss.backward()
    assert teacher.grad is None and student.grad.abs().sum() > 0


def test_controls_feature_logging_replay_and_resume(run_job, tmp_path, monkeypatch):
    scopes, logs, teachers = [], [], []
    run = SimpleNamespace(log=logs.append, url="offline", summary={}, save=lambda *a, **kw: None)
    monkeypatch.setattr(train, "init_wandb_run", lambda **kw: nullcontext(run))
    monkeypatch.setattr(train, "log_checkpoint_artifact", lambda *a, **kw: None)

    def record(self, name):
        scopes.append(name)
        return nullcontext()

    def copy_extractor(extractor):
        copy = deepcopy(extractor)
        teachers.append(copy)
        return copy

    monkeypatch.setattr(train.XProfCapture, "record_scope", record)
    monkeypatch.setattr(train, "deepcopy", copy_extractor)
    common = ["--arm", "fixed", "--batch-size", "1", "--transport", "fp32", "--profile-after-training"]
    baseline, reference = run_job("f42", *common)
    repeat, state = run_job("r42", *common, "--lambda-cls", "0", "--lambda-pat", "0")
    assert baseline["config"] == repeat["config"]
    assert {"lambda_cls", "lambda_pat"}.isdisjoint(baseline["config"])
    assert not teachers and "stage2_teacher" not in scopes and "stage2_interpolation" not in scopes
    assert all(set(train.FEATURE_FIELDS).isdisjoint(row) for row in repeat["history"])
    torch.testing.assert_close(state, reference, rtol=0, atol=0)

    for role, active, other, weight in (("c0142", "cls", "pat", 0.1), ("p0542", "pat", "cls", 0.5)):
        logs.clear()
        scopes.clear()
        flags = [*common, "--lambda-" + active, str(weight)]
        report, state = run_job(role, *flags)
        assert report["pairing"] == baseline["pairing"]
        assert report["config"] == {**baseline["config"], "lambda_" + active: weight, "lambda_" + other: 0}
        assert scopes.count("stage2_teacher") == 3 * 9 + 8
        assert scopes.count("stage2_interpolation") == (3 * 9 + 8 if active == "pat" else 0)
        assert not teachers[-1].training
        assert all(not p.requires_grad and p.grad is None for p in teachers[-1].parameters())
        assert set(state) == set(train.PARTS)
        steps = [log for log in logs if "train/step" in log]
        assert len(steps) == 6
        for prefix, rows in (("", report["history"]), ("train/", steps)):
            for row in rows:
                raw = row[prefix + active + "_loss"]
                # With a single example, nearly identical CLS vectors can round
                # to unit cosine in FP32. Still require a signal in every epoch.
                if prefix and active == "cls":
                    assert math.isfinite(raw) and -1e-6 <= raw <= 2 + 1e-6
                else:
                    assert 0 < raw < math.inf
                assert 0 < row[prefix + "head_grad_norm"] <= row[prefix + "grad_norm"]
                assert row[prefix + "weighted_" + active + "_loss"] == pytest.approx(weight * raw)
                assert row[prefix + other + "_loss"] == row[prefix + "weighted_" + other + "_loss"] == 0
        for key in train.FEATURE_FIELDS:
            assert [log["epoch/" + key] for log in logs if "epoch/epoch" in log] == [
                row[key] for row in report["history"]]

        path = tmp_path / role / "resume.pt"
        saved = train.load_state_dict_cpu(path)
        assert saved["config"] == report["config"] and set(saved["weights"]) == set(train.PARTS)
        resumed, final = run_job(role + "-resume", *flags, "--resume", str(path))
        assert resumed["first_epoch"] == 2
        torch.testing.assert_close(final, state, rtol=0, atol=0)
        torch.testing.assert_close(teachers[-1].state_dict(), teachers[-2].state_dict(), rtol=0, atol=0)
        for key in (*train.FEATURE_FIELDS, "head_grad_norm", "ce", "kl"):
            assert resumed["history"][-1][key] == report["history"][-1][key]
        with pytest.raises(ValueError, match="identical"):
            run_job(role + "-wrong", *common, "--resume", str(path), "--lambda-" + other, str(weight))
