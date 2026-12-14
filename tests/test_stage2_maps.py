"""Matched Stage 2 map-count initialization, selection and ADE diagnostics."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch

from device_utils import load_state_dict_cpu
from modeling import TokenLearnerSelectorHead
from stage2_model import Stage2Model, _head_digest
import stage2_recall as recall
import stage2_train as train
from test_ablation_features import weights  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401


def test_cli_requires_explicit_fresh_start_for_new_widths():
    base = ["--output", "unused", "--arm", "fixed"]
    default = train.parse_args(base)
    assert default.foveas == 4 and default.head is not None and not default.fresh_head
    for options in (["--foveas", "2"], ["--foveas", "8"], ["--fresh-head", "--foveas", "3"],
                    ["--fresh-head", "--head", "unused.pt"]):
        with pytest.raises(SystemExit):
            train.parse_args(base + options)


def test_common_seed_independent_of_width_and_training_rng(weights):
    checkpoint, warm, device = weights
    states = []
    with torch.random.fork_rng(devices=[]):
        for width in (2, 4, 8):
            torch.random.default_generator.manual_seed(123)
            model = Stage2Model(checkpoint, None, device, 2, fresh_head=True, foveas=width, seed=43)
            states.append((torch.get_rng_state(), *model.classifier.parameters()))
            torch.random.default_generator.manual_seed(43)
            expected = TokenLearnerSelectorHead(16, num_tokens=width, sr_mode="conv", sr_ratio=4)
            assert model.initial_head_sha256 == _head_digest(expected)
            for key, value in expected.state_dict().items():
                assert torch.equal(value, model.head.state_dict()[key])
            if width == 4:
                assert model.initial_head_sha256 != _head_digest(Stage2Model(*weights, 2).head)
        for tensors in zip(*states, strict=True):
            assert all(torch.equal(tensors[0], t) for t in tensors[1:])
        with pytest.raises(ValueError, match="Warm start"):
            Stage2Model(checkpoint, warm, device, 2, foveas=2)


@pytest.mark.parametrize("width", [2, 4, 8])
def test_train_eval_share_exact_budget_and_teacher_control(weights, width):
    model = Stage2Model(*weights, 2, foveas=width, fresh_head=True)
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(8))
    picked = []
    model.extractor.register_forward_pre_hook(lambda _, args: picked.append(args[2]))
    logits, kl = model(images, 37)
    (logits.sum() + kl).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters())
    with torch.no_grad():
        ids, control = recall._selections(model.eval(), images, 72)
        assert picked[0].tolist() == ids
        assert all(len(row) == len(set(row)) == 72 for row in ids)
        assert control == recall._selections(Stage2Model(*weights, 2).eval(), images, 72)[1]


def test_pre_nms_pairs_collision_ties_and_entropy():
    # Sets {0,1}, {0,2}, {2,3}, {4,5}. Two of six pairs share one site.
    maps = torch.zeros(3, 4, 8)
    maps[1, 1, 2] = maps[1, 2, 2] = maps[1, 3, 4] = 2
    maps[1, 2, 3] = maps[1, 3, 5] = 1
    maps[2, torch.arange(4), torch.arange(4)] = 1000
    jaccard, collision, entropy = recall._map_diagnostics(maps, 8).T
    assert jaccard[:2].tolist() == pytest.approx([1, 1 / 9])
    assert collision.tolist() == [1, 1, 0]
    assert entropy[0] == 1 and entropy[2] == 0
    assert 0 < entropy[1] < 1
    with pytest.raises(ValueError, match="quota"):
        recall._map_diagnostics(maps, 7)


def test_include_empty_images_exclude_padding_and_pool_crowded(monkeypatch):
    class Data:
        sha256 = "test"

        def __len__(self):
            return 5

        def __getitem__(self, i):
            size, hits = [(0, 0), (5, 5), (6, 2), (7, 4), (0, 0)][i] if i < 5 else (0, 0)
            regions = [set(range(4 * j, 4 * j + 3)) for j in range(hits)]
            regions += [set(range(400 + 4 * j, 403 + 4 * j)) for j in range(size - hits)]
            return torch.tensor(float(size)), i, regions

    def maps(sizes, resolution):
        # Only blank rows have identical maps. Each other map gets 36 spaced maxima.
        scores = torch.zeros(len(sizes), 2, 37, 37)
        for i in (0, 1):
            scores[:, i, 20*i:20*i+3:2, :36:2] = sizes[:, None, None]
        return scores.flatten(2)

    model = SimpleNamespace(fresh_head=True, foveas=2, training=False, maps=maps,
                            selector=lambda x, **kw: dict(patch_tokens=x, selector_map=x.new_zeros(len(x), 1369)))
    monkeypatch.setattr(recall, "_Validation", lambda root: Data())
    shards = []

    def collect(t):
        shards.append(t)
        return shards[0]

    monkeypatch.setattr(recall, "all_reduce_sum", collect)
    result = recall.evaluate_recall(model, _ctx(), None, 5, 0)
    assert result["hits"] == [0, 5, 2, 4, 0]
    assert result["diagnostic_images"] == 5
    assert result["mean_pairwise_jaccard"] == result["peak_collision_fraction"] == 2 / 5
    assert (result["crowded_images"], result["crowded_hits"], result["crowded_components"]) == (2, 6, 13)
    assert result["crowded_recall_pct"] == pytest.approx(100 * 6 / 13)
    for rank in range(4):
        got = recall.evaluate_recall(model, _ctx(rank, 4), None, 2, 0)
        assert got == (result if rank == 0 else None)
    assert torch.equal(torch.stack(shards[1:]).sum(0), shards[0])


@pytest.mark.parametrize("fresh", [False, True])
def test_config_resume_and_logging(weights, root, split, tmp_path, monkeypatch, fresh):
    checkpoint, head, _ = weights
    argv = ["--arm", "fixed", "--checkpoint", str(checkpoint), "--root", str(root),
            "--ade-root", str(split), "--output", str(tmp_path / "out"), "--workers", "0",
            "--batch-size", "3"]
    args = train.parse_args(argv + (["--fresh-head", "--foveas", "8"] if fresh else ["--head", str(head)]))
    logs = []
    run = SimpleNamespace(url=None, log=logs.append, summary={}, save=lambda *a, **kw: None)
    monkeypatch.setattr(train, "init_wandb_run", lambda **kw: nullcontext(run))
    monkeypatch.setattr(train, "log_checkpoint_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(train.XProfCapture, "log_to_wandb", lambda *a, **kw: None)
    train.train_stage2(args, _ctx())
    result = json.loads((args.output / "metrics.json").read_bytes())
    config = result["config"]
    assert config == load_state_dict_cpu(args.output / "resume.pt")["config"]
    assert config["k"] == 72
    if fresh:
        assert args.head is None and config["foveas"] == 8
        assert config["head_init"] == "fresh_v10_conv"
        initial = Stage2Model(checkpoint, None, _ctx().device, 2, foveas=8, fresh_head=True)
        assert config["head_sha256"] == config["initial_head_sha256"] == _head_digest(initial.head)
        assert result["ade"]["diagnostic_images"] == 5 and result["ade"]["crowded_components"] == 0
        for key in recall.DIAGNOSTIC_FIELDS:
            value = result["ade"][key]
            assert run.summary[f"final/ade_{key}"] == logs[-1][f"epoch/ade_{key}"] == value
    else:
        assert "head_init" not in config and "initial_head_sha256" not in config
        assert config["foveas"] == 4 and config["head_sha256"] == train.fingerprint(head)
        assert set(recall.DIAGNOSTIC_FIELDS).isdisjoint(result["ade"])
