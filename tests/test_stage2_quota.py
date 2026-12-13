"""Offline checks for per-map teacher quotas in fixed Stage 2 training."""

import json
import math

import pytest
import torch

import stage2_model as stage
import stage2_train as train
from stage2_transfer import _source
from test_ablation_features import weights  # noqa: F401
from test_bf16_training import run_job  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_model import model  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401


def test_quota_cli():
    base = ["--arm", "fixed", "--output", "unused"]
    enabled = [*base, "--coverage-weight", "0.1"]
    assert train.parse_args(base).coverage_assignment is None
    assert train.parse_args(enabled).coverage_assignment is None
    for mode in ("rank", "spatial"):
        assignment = ["--coverage-assignment", mode]
        assert train.parse_args([*enabled, *assignment]).coverage_assignment == mode
        with pytest.raises(SystemExit):
            train.parse_args([*base, *assignment])
        for extra in (["--native-nms"], ["--fresh-head"], ["--arm", "progressive"],
                      ["--transport", "bf16"], ["--coverage-weight", "0"]):
            with pytest.raises(SystemExit):
                train.parse_args([*enabled, *assignment, *extra])
    with pytest.raises(SystemExit):
        train.parse_args([*enabled, "--coverage-assignment", "unknown"])


def test_cyclic_rank_and_morton_order():
    sites = (37 * torch.arange(8)[:, None] + torch.arange(9)).flatten()
    ids = torch.stack((sites.flip(0), sites))
    rank = stage.quota_teacher_ids(ids, "rank")
    spatial = stage.quota_teacher_ids(ids, "spatial")
    for i in range(4):
        assert torch.equal(rank[:, i], ids[:, i::4])
    assert torch.equal(spatial[0], spatial[1])
    # The first sixteen Morton sites traverse four 2x2 squares, x before y.
    assert spatial[0, :, :4].T.flatten().tolist() == [
        0, 1, 37, 38, 2, 3, 39, 40, 74, 75, 111, 112, 76, 77, 113, 114]
    for assigned in (rank, spatial):
        assert assigned.shape == (2, 4, 18) and assigned.is_contiguous()
        assert torch.equal(assigned.flatten(1).sort().values, sites.expand(2, -1))
    with pytest.raises(ValueError):
        stage.quota_teacher_ids(ids[:, :-1], "rank")
    with pytest.raises(ValueError):
        stage.quota_teacher_ids(ids, "unknown")


def test_quota_value_and_per_map_gradient():
    assigned = stage.quota_teacher_ids(torch.arange(72)[None], "rank")
    maps = torch.zeros(1, 4, 1369, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = stage.quota_kl(maps, assigned)
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(math.log(1369 / 18))
    loss.backward()
    target = torch.zeros_like(maps).scatter_(2, assigned, 1 / 18)
    torch.testing.assert_close(maps.grad, (1 / 1369 - target) / (4 * 0.25), rtol=1e-5, atol=1e-8)
    extreme = torch.zeros_like(maps)
    extreme[:, :, -1] = 10000
    loss = stage.quota_kl(extreme.requires_grad_(), assigned)
    assert loss > 39000 and torch.isfinite(torch.autograd.grad(loss, extreme)[0]).all()


def test_quota_verifier(capsys):
    from tpu.verify_native import check_quota

    check_quota(_ctx(rank=2, world=4))
    assert capsys.readouterr().out.splitlines() == ["Quota value and gradients verified rank=2"]


@pytest.mark.parametrize("assignment", ["rank", "spatial"])
def test_quota_uses_teacher_d2_and_leaves_selection_unchanged(model, assignment):
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(27))
    teacher, kept = [], []
    model.selector.register_forward_hook(lambda _, args, out: teacher.append(out))
    model.extractor.register_forward_pre_hook(lambda _, args: kept.append(args[2]))
    logits, kl, loss = model.train()(images, 37, coverage=True, coverage_assignment=assignment)
    assert len(teacher) == 1
    peaks = stage.select_per_map_nms_batched(teacher[0]["selector_map"][:, None], 72, 37, 2)
    with torch.no_grad():
        maps = model.maps(teacher[0]["patch_tokens"], 37)
        expected = stage.quota_kl(maps, stage.quota_teacher_ids(peaks, assignment))
    assert torch.equal(loss, expected)
    loss.backward()
    assert all(p.grad is None for part in (model.selector, model.extractor, model.classifier)
               for p in part.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters())
    assert sum(p.grad.abs().sum() for p in model.head.parameters()) > 0
    torch.testing.assert_close(model(images, 37), (logits, kl), rtol=0, atol=0)
    assert torch.equal(kept[0], kept[1])
    with pytest.raises(ValueError):
        model.eval()(images, 37, coverage=True, coverage_assignment=assignment)


def test_quota_profile_resume_and_provenance(run_job, tmp_path, monkeypatch):
    flags = ["--arm", "fixed", "--batch-size", "1", "--transport", "fp32", "--coverage-weight", "0.1"]
    calls = []
    assign = stage.quota_teacher_ids

    def observe(ids, assignment):
        calls.append(assignment)
        return assign(ids, assignment)

    monkeypatch.setattr(stage, "quota_teacher_ids", observe)
    mixture, _ = run_job("mixture", *flags)
    digest = mixture["config"]["checkpoint_sha256"]
    _, control = _source(tmp_path / "mixture", digest)
    assert "coverage_assignment" not in control and not calls
    for mode in ("rank", "spatial"):
        calls.clear()
        options = [*flags, "--coverage-assignment", mode]
        report, final = run_job(mode, *options, "--profile-after-training")
        assert calls == [mode] * (3 * 9 + 8)  # Three epochs and disposable replay, no validation.
        assert report["config"] == {**mixture["config"], "coverage_assignment": mode}
        assert report["pairing"] == mixture["pairing"]
        assert all(math.isfinite(row["coverage_kl"]) for row in report["history"])
        _, info = _source(tmp_path / mode, digest)
        assert info == {**control, "coverage_assignment": mode, "weights_sha256": report["checkpoint_sha256"]}
        assert info["weights_sha256"] != control["weights_sha256"]
    resume = ["--resume", str(tmp_path / "spatial" / "resume.pt")]
    restored, state = run_job("restored", *options, *resume)
    assert restored["first_epoch"] == 2
    assert restored["history"][-1]["coverage_kl"] == report["history"][-1]["coverage_kl"]
    torch.testing.assert_close(state, final, rtol=0, atol=0)
    with pytest.raises(ValueError, match="identical"):
        run_job("wrong-mode", *flags, "--coverage-assignment", "rank", *resume)
    with pytest.raises(ValueError, match="identical"):
        run_job("wrong-mixture", *flags, *resume)
    report["config"]["coverage_assignment"] = "invalid"
    (tmp_path / "spatial" / "metrics.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="coverage_assignment"):
        _source(tmp_path / "spatial", digest)
