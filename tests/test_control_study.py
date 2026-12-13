"""Offline coverage of the component-control runner and the shared PR37 path."""

from contextlib import nullcontext
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lookwhere import control_stats, grpo_stats, grpo_study as study
import lookthere_grpo as objective


def test_roles_and_counterbalancing():
    assert study.CONTROL_ROLES == control_stats._ORDER == tuple(
        "ea42 tb42 eb42 tc42 ec42 td42 ed42 te42 ee42 te43 ee43 td43 ed43 tc43 ec43 tb43 eb43 ea43".split())
    for role in study.CONTROL_ROLES:
        arm, seed = role[1], int(role[2:])
        assert study.role_settings(role) == dict(arm=arm, weight=.2, seed=seed, updates=0 if arm == "a" else 148)
        normal = ("native0", "k128", "k136")
        assert study.timing_order(role) == (normal if arm in ("ace" if seed == 42 else "bd") else normal[::-1])
    for role in grpo_stats._ORDER:
        assert study.role_settings(role) == dict(weight=grpo_stats._WEIGHTS["e" + role[1:]], seed=42, updates=148)


@pytest.mark.parametrize("seed", [42, 43])
def test_exact_shuffled_batches_masks_and_draws(seed):
    shards = [study.epoch_indices(rank, seed) for rank in range(4)]
    ids, valid = (torch.tensor(x).reshape(4, 148, 16).transpose(0, 1).flatten() for x in zip(*shards, strict=True))
    expected = torch.randperm(9469, generator=torch.Generator().manual_seed(seed))
    assert torch.equal(valid, torch.arange(9472) < 9469)
    assert torch.equal(ids[valid], expected) and ids[~valid].tolist() == [int(expected[-1])] * 3
    row = int(ids[-1])
    expected_draw = torch.rand(8, 1729, generator=torch.Generator().manual_seed(seed * 1_000_000 + row))
    assert torch.equal(study.uniforms([row, row], seed), expected_draw.expand(2, -1, -1))
    if seed == 42:
        assert torch.equal(study.uniforms([row]), study.uniforms([row], seed))
        assert study.epoch_indices(3) == shards[3]


class _Model(nn.Module):
    temperature = 0.300007

    def __init__(self):
        super().__init__()
        self.selector = nn.Module()
        self.selector.head = nn.Parameter(torch.linspace(-1., -.2, 1369))
        self.selector.betas = nn.ParameterList([torch.tensor(.2), torch.tensor(.3)])
        self.extractor = nn.Module()
        self.extractor.mix_lambda = nn.Parameter(torch.tensor(.5))
        self.extractor.head = nn.Linear(1, 2, bias=False)
        self.extractor.head.weight = nn.Parameter(torch.tensor([[1.], [-1.]]))
        self.requires_grad_(False).eval()

    def select_with_grad(self, images):
        return images, self.selector.head.expand(len(images), -1)

    def extract_cls(self, images, prefix, ids, mask):
        return self.extractor.mix_lambda * mask.float().mean(1, keepdim=True)

    def refresh_betas(self):
        self.refreshed = True


@pytest.mark.parametrize("role", ["tb42", "tc43", "td42", "te43", "t02"])
def test_smoke_uses_real_optimizer_and_masked_tail(monkeypatch, role):
    monkeypatch.setattr(study.dist, "barrier", lambda: None)
    ctx = SimpleNamespace(rank=3, world_size=4, is_main=False, device=torch.device("cpu"))
    cfg = dict(role=role, **study.role_settings(role))
    model = _Model()
    before = study.component_hashes(model.state_dict())
    seen = []
    step = objective.step

    def checked(*args, **kwargs):
        assert kwargs == ({"arm": role[1]} if len(role) == 4 else {})
        _, _, images, _, mask, noise, weight, _ = args
        assert weight == .2 and torch.equal(noise, study.uniforms(images, cfg["seed"]))
        seen.append(mask.tolist())
        return step(*args, **kwargs)

    # Simulate only the other ranks' valid counts for the global budget check.
    monkeypatch.setattr(objective, "step", checked)
    monkeypatch.setattr(study, "all_reduce_sum", lambda counts: torch.cat((counts[:1] + 48, counts[1:])))
    study.train(model, [(i, 0, i) for i in range(9469)], cfg, ctx, None, None, smoke=True)
    assert seen == [[True] * 16, [True] * 13 + [False] * 3]
    after = study.component_hashes(model.state_dict())
    assert {k for k in before if before[k] != after[k]} == control_stats._UPDATED[cfg.get("arm", "e")]


@pytest.mark.parametrize("role", ["ea42", "ea43"])
def test_frozen_evaluation_uses_original_checkpoint(monkeypatch, tmp_path, role):
    source = tmp_path / "original.pt"
    source.write_bytes(b"official")
    model = _Model().train().requires_grad_(True)
    ctx = SimpleNamespace(backend="tpu_dist", is_main=True, device=SimpleNamespace(type="tpu"), world_size=4)
    args = SimpleNamespace(role=role, output=tmp_path / role, smoke=False)
    seeds = []
    monkeypatch.setattr(study, "PRETRAINED", source)
    monkeypatch.setattr(study, "CHECKPOINT_SHA256", study.fingerprint(source))
    monkeypatch.setattr(study, "get_amp_dtype", lambda _: torch.bfloat16)
    monkeypatch.setattr(study, "seed_all", lambda seed, _: seeds.append(seed))
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda _: None)
    monkeypatch.setattr(study, "imagenette", lambda _, name: SimpleNamespace(digest=name))
    monkeypatch.setattr(study, "load_model", lambda path: model if path == source else pytest.fail())
    monkeypatch.setattr(model, "to", lambda _: model)
    monkeypatch.setattr(study, "init_wandb_run", lambda **kw: nullcontext())
    monkeypatch.setattr(study, "finish_distributed_run", lambda _: None)
    monkeypatch.setattr(study.dist, "barrier", lambda: None)

    def evaluate(net, validation, cfg, ctx, output, run):
        assert net is model and not net.training and not any(p.requires_grad for p in net.parameters())
        study.save_results(output, cfg, run, {}, {}, {}, None, None)

    monkeypatch.setattr(study, "evaluate", evaluate)
    study.execute(args, ctx)
    result = json.loads((args.output / "metrics.json").read_bytes())
    assert seeds == [int(role[2:])]
    assert result["config"] == dict(grpo_stats._CONFIG, role=role, seed=seeds[0], updates=0, arm="a", weight=.2,
                                    training_digest="train", val_digest="val", checkpoint_sha256=study.CHECKPOINT_SHA256)
    assert result["model_sha256"] == study.CHECKPOINT_SHA256
    assert not (args.output / "model.pt").exists()


def test_fit_proof_excludes_profile_and_restores_only_matching_state(monkeypatch, tmp_path):
    folder = tmp_path / "tb43"
    folder.mkdir()
    cfg = dict(role="tb43", **study.role_settings("tb43"))
    ctx = SimpleNamespace(rank=0, world_size=1, is_main=True, device=torch.device("cpu"))
    model = _Model()
    before = study.component_hashes(model.state_dict())
    monkeypatch.setattr(study.dist, "barrier", lambda: None)
    monkeypatch.setattr(study, "DataLoader", lambda data, sampler, batch_size, **kw:
                        torch.utils.data.DataLoader(data, sampler=sampler, batch_size=batch_size))
    monkeypatch.setattr(study, "uniforms", lambda rows, seed: None)
    fields = dict.fromkeys(study.FIELDS, 0.)
    fields.update(reward=-.5, keep=130., capacity=256., selector_norm=1.)
    monkeypatch.setattr(study, "reduce_step", lambda _, mask, i, ctx: dict(step=i, valid=61 if i == 148 else 64, **fields))

    @torch.no_grad()
    def update(net, *args, arm):
        assert arm == "b"
        net.selector.head.add_(1)

    def profile(*args, **kwargs):
        assert (folder / "model.pt").is_file()
        capture = nullcontext()
        capture.step_context = lambda *a, **kw: nullcontext()
        return capture

    monkeypatch.setattr(objective, "step", update)
    monkeypatch.setattr(study, "XProfCapture", profile)
    study.train(model, [(i, 0, i) for i in range(9469)], cfg, ctx, folder, None)
    proof = json.loads((folder / "evidence.json").read_bytes())
    metrics = json.loads((folder / "metrics.json").read_bytes())
    control_stats._training(cfg["role"], proof, metrics["results"])
    grpo_stats._timing(cfg["role"], metrics["timing"])
    assert set(proof) == {"steps", "components_before", "components_after", "order_sha256"}
    assert len(proof["steps"]) == 148 and proof["components_before"] == before
    order = torch.randperm(9469, generator=torch.Generator().manual_seed(43))
    assert proof["order_sha256"] == sha256(order.numpy().tobytes()).hexdigest()
    cfg["role"] = "eb43"
    saved = study.restore(_Model(), cfg, tmp_path / "eb43")
    assert saved.refreshed and not saved.training
    assert study.component_hashes(saved.state_dict()) == proof["components_after"]
    torch.testing.assert_close(model.selector.head, saved.selector.head + 8)
    wrong = _Model()
    wrong.extractor.mix_lambda.add_(1)
    with pytest.raises(ValueError, match="component hashes"):
        study.restore(wrong, cfg, tmp_path / "eb43")
    with pytest.raises(ValueError, match="component changes"):
        study.checkpoint(wrong, tmp_path, ctx, arm="b", evidence=proof)
    assert not (tmp_path / "model.pt").exists()
    monkeypatch.setattr(study, "save_checkpoint_cpu", lambda state, path: torch.save(wrong.state_dict(), path))
    with pytest.raises(ValueError, match="Saved model differs"):
        study.checkpoint(saved, tmp_path, ctx, arm="b", evidence=proof)
