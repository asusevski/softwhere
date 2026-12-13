"""Integration checks for saved boundaries, split alignment and replay gates."""

import copy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from device_utils import DistributedContext
import stage2_transition as probe


CTX = DistributedContext(False, 0, 0, 1, None, torch.device("cpu"))


@pytest.fixture
def source():
    config = dict(arm="progressive", k=72, grid=37, foveas=4, nms_distance=2, epochs=3,
                  val_count=3, val_sha256="split", seed=42)
    history = [dict(epoch=i + 1, resolution=r) for i, r in enumerate([6, 18, 37])]
    history[1].update(val_top1_pct=200/3, ade_small_recall_pct=50, nms_small_recall_pct=75)
    return dict(config=config, history=history, ade=dict(totals=[4, 0], nms_hits=[3, 0]))


def test_checkpoint_requires_same_source_and_epoch(source, tmp_path):
    path = tmp_path / "resume.pt"
    weights = {name: {} for name in probe.PARTS}
    state = dict(config=source["config"], history=source["history"][:2], weights=weights)
    torch.save(state, path)
    assert probe.load_weights(path, source, {"val_sha256": "split"}) == weights
    with pytest.raises(ValueError, match="schedule"):
        probe.load_weights(path, source, {"val_sha256": "wrong split"})
    bad = copy.deepcopy(source)
    bad["config"]["seed"] += 1
    with pytest.raises(ValueError, match="matching"):
        probe.load_weights(path, bad, {})
    state["history"] = source["history"]
    torch.save(state, path)
    with pytest.raises(ValueError, match="epoch-two"):
        probe.load_weights(path, source, {})


def test_replay_checks_previous_epoch_and_control_per_image(source):
    val = dict(right37=[1, 0, 1])
    ade = dict(**source["ade"], hits37=[2, 0])
    probe.check_replay(source, val, ade)
    with pytest.raises(ValueError, match="control"):
        probe.check_replay(source, val, dict(ade, nms_hits=[0, 3]))
    with pytest.raises(ValueError, match="val_top1"):
        probe.check_replay(source, {"right37": [1, 1, 1]}, ade)
    with pytest.raises(ValueError, match="ade_small"):
        probe.check_replay(source, val, dict(ade, hits37=[1, 0]))


def test_tail_has_fixed_shape_and_exactly_one_observation(monkeypatch):
    def predict(model, images, *, classify):
        assert classify and len(images) == 2
        ids = torch.tensor([[0, 1], [0, 2]])
        return dict(ids18=ids, ids37=ids, nms=ids, kl18=images.float() / 2,
                    kl37=images.float(), pred18=images, pred37=images + 1)

    def loader(indices):
        data = TensorDataset(torch.arange(3), torch.tensor([0, 2, 3]), torch.tensor(indices))
        return DataLoader(data, batch_size=2)

    monkeypatch.setattr(probe, "paired_forward", predict)
    rows, seconds = probe.measure(None, loader([0, 1, 2]), CTX, classify=True)
    assert seconds >= 0
    assert rows == dict(kl18=[0., 0.5, 1.], kl37=[0., 1., 2.], overlap=[2, 2, 2],
                        right18=[1, 0, 0], right37=[0, 1, 1])
    with pytest.raises(ValueError, match="unshuffled"):
        probe.measure(None, loader([1, 0, 2]), CTX, classify=True)
    monkeypatch.setattr(probe, "all_reduce_sum", lambda x: x * 2)
    with pytest.raises(ValueError, match="duplicated"):
        probe.measure(None, loader([0, 1, 2]), CTX, classify=True)
