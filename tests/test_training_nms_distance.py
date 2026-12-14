"""Training-distance coverage with a tiny ViT and local Imagenette/ADE fixtures."""

import pytest
import torch
import torch.nn.functional as F

import stage2_train as train
from patch_selection import select_per_map_nms_batched
from stage2_model import Stage2Model
from test_ablation_features import weights  # noqa: F401
from test_bf16_training import run_job  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_recall import split  # noqa: F401


def test_training_distance_cli():
    base = ["--arm", "fixed", "--output", "unused"]
    assert train.parse_args(base).nms_distance == 2
    for value in ("0", "4", "1.5"):
        with pytest.raises(SystemExit):
            train.parse_args([*base, "--nms-distance", value])
    for extra in (["--arm", "progressive"], ["--fresh-head"], ["--epochs", "6"], ["--transport", "bf16"],
                  ["--map-weight", "0.5"], ["--native-nms"], ["--stop-task-gradient"],
                  ["--coverage-weight", "0.1"], ["--lambda-cls", "1"], ["--lambda-pat", "0.5"]):
        train.parse_args([*base, "--nms-distance", "2", *extra])
        with pytest.raises(SystemExit):
            train.parse_args([*base, "--nms-distance", "3", *extra])
    for value in (True, 2.0, 0, 4):
        with pytest.raises(ValueError, match="nms_distance"):
            train._resume_config({"nms_distance": value})


@pytest.mark.parametrize("distance", [1, 2, 3])
def test_training_distance_ordered_ids_and_ce_gradient(weights, distance):
    model = Stage2Model(*weights, num_classes=10, nms_distance=distance)
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(32))
    extracted = []

    def capture(_, args, kwargs):
        extracted.append((args[2], kwargs["keep_gate"]))

    model.extractor.register_forward_pre_hook(capture, with_kwargs=True)
    logits, kl = model.train()(images, 37)
    F.cross_entropy(logits, torch.tensor([1, 7])).backward()
    assert kl.requires_grad and all(p.grad is None for p in model.selector.parameters())
    for part in (model.head.tl, model.head.sr_refine, model.extractor, model.classifier):
        norm = sum(p.grad.abs().sum() for p in part.parameters() if p.requires_grad)
        assert 0 < norm < float("inf")
    with torch.no_grad():
        model.eval()(images, 37)
        tokens = model.selector(images, fp32_resize=True)
        maps = model.maps(tokens["patch_tokens"], 37)
        expected = select_per_map_nms_batched(maps, 72, 37, min_dist=distance)
        if distance != 2:
            assert not torch.equal(expected, select_per_map_nms_batched(maps, 72, 37, min_dist=2))
    assert len(extracted) == 2 and extracted[0][1].requires_grad
    for ids, gate in extracted:
        assert torch.equal(ids, expected)
        assert torch.equal(gate, torch.ones_like(gate))


def test_training_distance_pairing_replay_and_recovery(run_job, tmp_path, monkeypatch):
    calls = []
    original = train.Stage2Model.forward

    def record(self, *args, **kwargs):
        calls.append((self.training, self.nms_distance))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(train.Stage2Model, "forward", record)
    common = ["--arm", "fixed", "--transport", "fp32", "--batch-size", "1", "--profile-after-training"]
    baseline, old = run_job("baseline", *common)
    assert baseline["config"]["nms_distance"] == 2
    for distance in (1, 2, 3):
        calls.clear()
        flags = [*common, "--nms-distance", str(distance)]
        report, state = run_job(f"t{distance}42", *flags)
        assert report["config"] == dict(baseline["config"], nms_distance=distance)
        assert report["pairing"] == baseline["pairing"]
        assert report["ade"]["nms_hits"] == baseline["ade"]["nms_hits"]
        assert calls == ([(True, distance)] * 9 + [(False, distance)] * 5) * 3 + [(True, distance)] * 8
        if distance == 2:
            torch.testing.assert_close(state, old, rtol=0, atol=0)
        elif distance == 3:
            d3_state = state
    resume = ["--resume", str(tmp_path / "t342" / "resume.pt")]
    restored, final = run_job("resumed", *common, "--nms-distance", "3", *resume)
    assert restored["first_epoch"] == 2
    torch.testing.assert_close(final, d3_state, rtol=0, atol=0)
    with pytest.raises(ValueError, match="identical"):
        run_job("wrong", *common, *resume)
