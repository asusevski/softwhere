"""Exact greedy selection and opt-in Stage 2 replay with device-local NMS."""

from contextlib import nullcontext
import json

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from patch_selection import select_per_map_nms_batched as reference, select_per_map_nms_native as native
import stage2_model
import stage2_recall
import stage2_train as train
from test_ablation_features import weights  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401


@pytest.mark.parametrize("width,k", [(1, 16), (2, 72), (4, 72), (8, 128), (4, 219)])
@pytest.mark.parametrize("distance", [1, 2, 3])
def test_ordered_ids_match_across_budgets(width, k, distance):
    rng = torch.Generator().manual_seed(width * k)
    maps = torch.randint(-10, 20, (4, 37**2, width), generator=rng).float().transpose(1, 2)
    maps[0].zero_()
    maps[1].normal_(generator=rng)
    maps[2, :, 0] = maps[2, :, -1] = 20
    before = maps.clone()
    result = native(maps.requires_grad_(), k, 37, distance)
    assert result.shape == (4, k) and result.dtype == torch.long
    assert result.device == maps.device and not result.requires_grad
    assert torch.equal(result, reference(maps, k, 37, distance))
    assert torch.equal(before, maps)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.int32, torch.bool])
def test_per_image_fallback_and_ties(dtype):
    # The center pick exhausts one row immediately. Another can take four corners.
    maps = torch.tensor([
        [[0, 18, 7, 6, 20, 5, 4, 3, 2], [1, 9, 10, 11, 19, 12, 13, 14, 15]],
        [[20, 19, 18, 17, 16, 15, 14, 13, 12], [11, 10, 29, 8, 28, 6, 5, 4, 21]],
        [[0] * 9, [0] * 9],
    ], dtype=dtype)
    for distance in (1, 2, 4):
        ids = native(maps, 9, 3, distance)
        assert torch.equal(ids, reference(maps, 9, 3, distance))
        assert torch.equal(ids.sort(1).values, torch.arange(9).expand(3, -1))
    if dtype != torch.bool:
        assert native(maps, 4, 3)[:2].tolist() == [[4, 1, 8, 7], [0, 2, 8, 6]]


def test_extremes_empty_and_truncated_quotas():
    maps = torch.full((3, 4, 9), -torch.inf)
    maps[1, 0, 4] = torch.inf
    maps[1, 1, 0] = torch.nan
    maps[2, 0, :2] = torch.tensor([0., 1e-12])
    for k in (0, 1, 3, 7, 9):
        assert torch.equal(native(maps, k, 3), reference(maps, k, 3))
    assert native(maps[:0], 9, 3).shape == (0, 9)
    for shape, k, grid, dist in [((2, 9), 1, 3, 1), ((2, 0, 9), 1, 3, 1), ((2, 1, 9), 1, 2, 1),
                                 ((2, 1, 9), -1, 3, 1), ((2, 1, 9), 10, 3, 1), ((2, 1, 9), 1, 3, 0)]:
        with pytest.raises(ValueError):
            native(torch.zeros(shape), k, grid, dist)


def test_no_scalar_extraction_sort_scatter_or_long_intermediates():
    class Audit(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert all(op not in str(func) for op in ("_local_scalar_dense", "sort", "scatter", "nonzero"))
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor) and result.dtype == torch.long:
                assert result.shape == (2, 8)
            return result

    maps = torch.arange(36, dtype=torch.float32).reshape(2, 2, 9)
    with Audit():
        result = native(maps, 8, 3)
    assert torch.equal(result, reference(maps, 8, 3))
    compiled = torch.compile(native, backend="eager", fullgraph=True)
    for scores in (maps, maps.flip(2)):
        assert torch.equal(compiled(scores, 8, 3), reference(scores, 8, 3))


@pytest.mark.parametrize("resolution", [6, 18, 37])
def test_gate_ce_gradients_and_ade_diagnostics(weights, resolution):
    model = train.Stage2Model(*weights, 10)
    assert model.native_nms is False
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(13))
    picks = []
    model.extractor.register_forward_pre_hook(lambda _, args: picks.append(args[2]))
    outputs = []
    for mode in (False, True):
        model.native_nms = mode
        model.zero_grad(set_to_none=True)
        logits, kl = model.train()(images, resolution)
        torch.nn.functional.cross_entropy(logits, torch.tensor([1, 7])).backward()
        grads = [p.grad.clone() for p in model.parameters() if p.requires_grad]
        assert sum(p.grad.abs().sum() for p in model.head.parameters()) > 0
        with torch.no_grad():
            ade = stage2_recall._selections(model.eval(), images, 72, diagnostics=True)
        outputs.append((logits.detach(), kl.detach(), grads, ade))
    assert torch.equal(picks[0], picks[1])
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


def test_invalid_inactive_map_reaches_metric_checks(weights, monkeypatch):
    model = train.Stage2Model(*weights, 10, native_nms=True)
    images = torch.zeros(2, 3, 518, 518)
    maps = torch.zeros(2, 4, 1369)
    maps[0, 1, 98] = -torch.inf  # amax across maps alone would hide this.
    monkeypatch.setattr(model, "maps", lambda *_: maps)
    assert not torch.isfinite(model.train()(images, 37)[1])
    assert not torch.isfinite(model.eval()(images, 37)[0]).all()
    with pytest.raises(ValueError, match="Nonfinite"):
        stage2_recall._selections(model, images, 72)


def test_native_branch_from_legacy_boundary_matches_cpu(weights, root, split, tmp_path, monkeypatch):
    checkpoint, head, _ = weights
    base = ["--arm", "progressive", "--checkpoint", str(checkpoint), "--head", str(head),
            "--root", str(root), "--ade-root", str(split), "--workers", "0", "--batch-size", "3"]
    monkeypatch.setattr(train, "init_wandb_run", lambda **kw: nullcontext(None))
    monkeypatch.setattr(train.XProfCapture, "log_to_wandb", lambda *a, **kw: None)

    def run(name, *extra):
        dest = tmp_path / name
        args = train.parse_args([*base, "--output", str(dest), *extra])
        train.train_stage2(args, _ctx())
        return json.loads((dest / "metrics.json").read_bytes()), train.load_state_dict_cpu(dest / "weights.pt")

    original, _ = run("original")
    assert "native_nms" not in original["config"]
    resume = ["--resume", str(tmp_path / "original" / "resume.pt")]
    branch = [*resume, "--final-grid", "37"]
    cpu, cpu_weights = run("cpu", *branch)
    for module in (stage2_model, stage2_recall):
        monkeypatch.setattr(module, "select_per_map_nms_batched", lambda *a, **kw: pytest.fail("CPU NMS"))
    opt, opt_weights = run("native", *branch, "--native-nms")
    assert opt["config"] == dict(cpu["config"], native_nms=True)
    assert opt["first_epoch"] == 2 and opt["history"][:2] == original["history"][:2]
    assert opt["ade"] == cpu["ade"] and opt["val_hits"] == cpu["val_hits"]
    torch.testing.assert_close(opt_weights, cpu_weights, rtol=0, atol=0)
    with pytest.raises(ValueError, match="identical training"):
        run("ordinary", *resume, "--native-nms")
