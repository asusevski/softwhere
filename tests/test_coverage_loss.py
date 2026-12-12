"""Label-free coverage, exact budgets and mini training lifecycle on CPU."""

import hashlib
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

import mini_end_to_end as mini
from modeling import TokenLearnerSelectorHead


def test_fractional_cells_match_dense_area_reference_under_autocast():
    x = torch.rand(2, 4, 37, 37, generator=torch.Generator().manual_seed(42)).bfloat16()
    # Split patches into equal subpixels, then pool exactly 37x37 per cell.
    dense = x.double().repeat_interleave(8, -2).repeat_interleave(9, -1)
    cells = dense.reshape(2, 4, 8, 37, 9, 37).mean((3, 5)) + 1e-6
    pooled = (cells / cells.sum((-2, -1), keepdim=True)).mean(1)
    expected = F.kl_div(pooled.log(), torch.full_like(pooled, 1 / 72), reduction="batchmean")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = mini.coverage_loss(x)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected.float(), atol=2e-7, rtol=1e-5)
    assert mini.coverage_loss(torch.ones_like(x)).item() == pytest.approx(0., abs=2e-7)


def test_equal_quota_mixture_allows_specialization_within_each_image():
    maps = torch.ones(1, 4, 8, 9)
    for i in range(4):
        maps[:, i, 2 * i:2 * i + 2] = 5
        maps[:, i] *= i + 1
    assert mini.coverage_loss(maps).item() == pytest.approx(0., abs=2e-7)
    # Balancing across a batch would incorrectly hide four clustered images.
    clustered = maps.transpose(0, 1).contiguous().requires_grad_()
    loss = mini.coverage_loss(clustered)
    assert loss.item() > 0.1
    grad, = torch.autograd.grad(loss, clustered)
    assert torch.isfinite(grad).all()
    assert (grad[0, :, :2] > 0).all() and (grad[0, :, 2:] < 0).all()


def test_coverage_scale_for_two_to_one_mass_imbalance():
    # Each half covers 36 cells. Both losses are measured in nats per image.
    scores = torch.ones(1, 4, 8, 9)
    scores[:, :, :4] = 2
    coverage = mini.coverage_loss(scores)
    logits = scores.amax(1).flatten(1)
    teacher = torch.full_like(logits, 1 / 72)
    map_loss = F.kl_div(logits.log_softmax(-1), teacher, reduction="batchmean")
    assert coverage.item() == pytest.approx(0.0588915, abs=1e-6)
    assert map_loss.item() == pytest.approx(0.1201145, abs=1e-6)


def test_real_v10_sr_gradients_reach_both_head_stages():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        head = TokenLearnerSelectorHead(16, num_tokens=4, variant="v10", sr_mode="conv", sr_ratio=4)
        head(torch.randn(2, 121, 16))
    maps = mini.foveal_maps_at_grid(head, 37).unflatten(-1, (37, 37))
    loss = mini.coverage_loss(maps)
    loss.backward()
    for module in (head.tl, head.sr_refine):
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)


def test_train_step_opt_in_only_and_weighted_once(monkeypatch):
    args = mini.parse_args(["--budget", "72"])
    maps = torch.rand(2, 4, 37, 37, generator=torch.Generator().manual_seed(42), requires_grad=True)
    head = SimpleNamespace(_last_attn_sr=maps)
    s = maps.amax(1).flatten(1)
    t = s.detach().flip(1)
    teacher = SimpleNamespace(selector=lambda x: {"selector_map": t})
    student = SimpleNamespace(selector=lambda x: {"selector_map": s})
    features = torch.eye(2)
    monkeypatch.setattr(mini, "extractor_features", lambda *a, **kw: features)
    with monkeypatch.context() as m:
        m.setattr(mini, "coverage_loss", Mock(side_effect=AssertionError("coverage disabled")))
        base, parts = mini.train_step(args, teacher, student, None, args.budget, head)
    legacy = F.kl_div(s.log_softmax(-1), t.softmax(-1), reduction="batchmean")
    legacy = legacy + args.lambda_div * mini.diversity_loss_from_head(head)
    assert torch.equal(base, legacy)
    assert set(parts) == {"cls", "map", "pat", "div"}
    args.lambda_coverage = 0.75
    total, losses = mini.train_step(args, teacher, student, None, args.budget, head)
    expected = mini.coverage_loss(maps)
    torch.testing.assert_close(losses["coverage"], expected)
    torch.testing.assert_close(total, base + 0.75 * expected)
    delta, = torch.autograd.grad(total - base, maps)
    assert torch.isfinite(delta).all() and delta.abs().sum() > 0


def test_budget_defaults_and_logging(monkeypatch):
    default = mini.parse_args([])
    assert default.budget is None and default.k_ratio == 0.1 and default.lambda_coverage == 0
    args = mini.parse_args(["--budget", "72", "--lambda-coverage", "1"])
    assert args.budget == 72 and args.k_ratio is None
    config = mini.wandb_config(args, "cpu", 37, args.budget, 512, "head.pt")
    assert config["k"] == config["budget"] == 72
    assert config["lambda_coverage"] == 1 and config["coverage_cells"] == [8, 9]
    run = SimpleNamespace(summary={})
    log = Mock()
    monkeypatch.setattr(mini, "is_wandb_active", lambda run: True)
    monkeypatch.setattr(mini.wandb, "log", log)
    mini.log_training_metrics(run, 2, torch.tensor(1.), {"coverage": torch.tensor(.25)},
                              torch.tensor(2.), SimpleNamespace(param_groups=[{"lr": 3e-5}]))
    assert log.call_args.args[0]["train/coverage_loss"] == run.summary["final/coverage_loss"] == .25


@pytest.mark.parametrize("flags", [
    ["--lambda-coverage", "-1"], ["--lambda-coverage", "nan"], ["--lambda-coverage", "inf"],
    ["--budget", "0"], ["--budget", "1370"], ["--budget", "72", "--k-ratio", "0.1"],
])
def test_invalid_arguments(flags):
    with pytest.raises(SystemExit):
        mini.parse_args(flags)


@pytest.mark.parametrize("backend,failure", [("tpu_dist", None), ("gloo", None),
                                             ("tpu_dist", "train"), ("tpu_dist", "finish")])
def test_cleanup_deferred_only_after_successful_tpu_finish(monkeypatch, backend, failure):
    cleanup = Mock()
    monkeypatch.setattr(mini, "parse_args", object)
    monkeypatch.setattr(mini, "init_distributed", lambda: SimpleNamespace(backend=backend))
    monkeypatch.setattr(mini, "train", Mock(side_effect=RuntimeError() if failure == "train" else None))
    monkeypatch.setattr(mini, "finish_distributed_run",
                        Mock(side_effect=RuntimeError() if failure == "finish" else None))
    monkeypatch.setattr(mini, "cleanup_distributed", cleanup)
    if failure:
        with pytest.raises(RuntimeError):
            mini.main()
    else:
        mini.main()
    assert cleanup.call_count == int(bool(failure) or backend != "tpu_dist")


@pytest.mark.parametrize("flags", [
    [], ["--seed", "42"], ["--image-glob", "train/*/*.JPEG"],
    ["--image-glob", "train/*/*.JPEG", "--seed", "0", "--n-images", "0"],
])
def test_stratified_requires_explicit_inputs(flags):
    with pytest.raises(SystemExit):
        mini.parse_args(["--stratified", *flags])


def test_stratified_full_pool_round_robin_and_manifest(monkeypatch):
    # Simulate all Imagenette training paths in reverse filesystem order.
    names = [f"n{cls:02}/{i:04}.JPEG" for cls in range(10) for i in range(947 - (cls == 9))]

    def sample(root, seed):
        args = mini.parse_args(["--stratified", "--image-glob", f"{root}/*/*.JPEG", "--seed", str(seed)])
        with monkeypatch.context() as patch:
            patch.setattr("softwhere_experiment_utils.glob.glob",
                          lambda pattern: [f"{root}/{name}" for name in reversed(names)])
            paths = mini.training_image_paths(args)
        config = mini.wandb_config(args, "cpu", 37, 72, len(paths), "head.pt")
        assert root not in str(config)
        assert config["image_pool_count"] == 9469 and config["image_class_count"] == 10
        rows = [Path(path).relative_to(root).as_posix() for path in paths]
        digest = hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()
        assert config["image_manifest_sha256"] == digest
        return rows

    state = random.getstate()
    rows = sample("/first/train", 42)
    assert random.getstate() == state
    assert rows == sample("/second/train", 42)
    assert rows != sample("/first/train", 43)
    assert len(rows) == len(set(rows)) == 512
    assert [r.split("/")[0] for r in rows] == [f"n{i % 10:02}" for i in range(512)]
    assert sorted(Counter(r.split("/")[0] for r in rows).values()) == [51] * 8 + [52] * 2
    assert any(int(Path(row).stem) >= 512 for row in rows)


def test_stratified_exhaustion_and_legacy_prefix(tmp_path):
    for name in ("z/3", "a/1", "z/1", "z/2"):
        path = tmp_path / f"{name}.JPEG"
        path.parent.mkdir(exist_ok=True)
        path.touch()
    flags = ["--image-glob", str(tmp_path / "*" / "*.JPEG"), "--seed", "0"]
    plain = mini.parse_args(flags + ["--n-images", "2"])
    assert mini.training_image_paths(plain) == sorted(map(str, tmp_path.glob("*/*.JPEG")))[:2]
    args = mini.parse_args(flags + ["--stratified", "--n-images", "4"])
    paths = mini.training_image_paths(args)
    assert len(set(paths)) == 4
    assert [Path(p).parent.name for p in paths] == ["a", "z", "z", "z"]
    args.n_images = 5
    with pytest.raises(ValueError, match="5.*4"):
        mini.training_image_paths(args)
