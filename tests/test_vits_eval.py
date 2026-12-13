"""PR #34. Exercise the real selection, input checks and scoring with small CPU fixtures."""

import hashlib
import io
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import vits_eval as v
from sparsity_scores import score_policies


def test_control_order_coverage_and_rng():
    state = torch.get_rng_state()
    p = v.random_sites("ade", 33)
    assert len(p) == len(set(p.tolist())) == 128 and 0 <= p.min() <= p.max() < 1369
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(p, v.random_sites("ade", 33))
    assert not torch.equal(p, v.random_sites("ade", 32))
    assert not torch.equal(p, v.random_sites("hr", 33))
    for k in v.BUDGETS:
        ids = v.grid_ids(k)
        assert len(ids) == ids.unique().numel() == k


class Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def select(self, images):
        return torch.ones(len(images), 5, 384), torch.zeros(len(images), 1369)

    def forward(self, images, ids, prefix):
        self.seen.append((ids.clone(), prefix))
        patches = ids[..., None].expand(-1, -1, 384).float()
        return patches[:, 0], patches


@pytest.mark.parametrize("mode", ["controls", "matched"])
def test_prefix_order_and_queries(mode):
    net = Recorder()
    data = torch.zeros(2, 3, 5, 5)
    sample = torch.tensor([[12, 0, 42], [2, 8, 17]])
    q = v.Probe(net, mode, "ade")
    outputs = q(data, sample, v.BUDGETS)
    assert all(t.shape == (2, 2, 384) for t in outputs.values())
    if mode == "matched":
        for (ids, prefix), k in zip(net.seen, v.BUDGETS, strict=True):
            assert torch.equal(ids, torch.arange(k).expand(2, -1)) and prefix.shape == (2, 5, 384)
        assert outputs["lookwhere_k72"][0, 1, 0].item() == pytest.approx(42)
    else:
        first = net.seen
        net.seen = []
        q(data, sample.flip(0), v.BUDGETS)
        for (ids, prefix), (other, _) in zip(first, net.seen, strict=True):
            assert prefix is None and torch.equal(ids.flip(0), other)
        assert torch.equal(first[1][0], first[5][0][:, :16])
        assert torch.equal(first[3][0], first[5][0][:, :72])


def test_decode_verifies_exact_image_and_target():
    data = v.ReviewedDataset.__new__(v.ReviewedDataset)
    data.task = "hr"
    data.items = range(1)
    data.transform = lambda x: x.size
    b = io.BytesIO()
    Image.new("RGB", (100, 80)).save(b, format="PNG")
    raw = b.getvalue()
    data.hr = [dict(image={"bytes": raw}, labels=[99, 1])]
    data.rows = [dict(id=0, labels=[1, 99], image_sha256=hashlib.sha256(raw).hexdigest())]
    shape, labels, pos = data[0]
    assert shape == (100, 80) and labels.sum().item() == 2 and pos.tolist() == [0]
    data.hr[0]["labels"] = [1]
    with pytest.raises(ValueError, match="Unreviewed"):
        data[0]
    data.hr[0].update(labels=[99, 1], image={"bytes": raw+b"extra"})
    with pytest.raises(ValueError, match="Unreviewed"):
        data[0]


def test_ade_rejects_changed_coordinates_and_mask(tmp_path):
    data = v.ReviewedDataset.__new__(v.ReviewedDataset)
    data.task, data.root, data.seed = "ade", tmp_path, v.SEED
    data.transform = lambda x: x.size
    p = tmp_path / "images/validation/a.jpg"
    q = tmp_path / "annotations/validation/a.png"
    for f in (p, q):
        f.parent.mkdir(parents=True)
    Image.new("RGB", (29, 29)).save(p)
    Image.new("L", (29, 29), 3).save(q)
    data.rows = v.audit.ade_rows(tmp_path, "validation", data.seed)
    data.items = [p]
    _, labels, positions = data[0]
    assert labels.tolist() == [2]*10 and positions.tolist() == [0, *data.rows[0]["positions"]]
    data.rows[0]["positions"].reverse()
    with pytest.raises(ValueError, match="Unreviewed"):
        data[0]
    data.rows[0]["positions"].reverse()
    Image.new("L", (29, 29), 4).save(q)
    with pytest.raises(ValueError, match="Unreviewed"):
        data[0]


def test_reference_needs_pair_and_parity(tmp_path):
    path = tmp_path / "fake"
    path.write_bytes(b"not weights")
    with pytest.raises(ValueError, match="pinned"):
        v.model_identity(SimpleNamespace(mode="controls", checkpoint=path, parity=None, provenance=None))
    with pytest.raises(SystemExit):
        v.parse_args(["--mode", "matched", "--preflight", "--checkpoint", str(path),
                      "--audit", str(tmp_path / "audit.json")])


def test_changed_audit_refused(monkeypatch):
    record = dict(labels_sha256=v.LABELS, splits={"hr_test": {"images": 5000}})
    report = dict(manifest=record, manifest_sha256=v.audit.digest(record), mode="controls",
                  verified_data_pins=["hr_labels", "ade_labels", "manifest"],
                  ade_cross_split_duplicates=9, checkpoint_sha256=v.CONTROL)
    monkeypatch.setattr(v, "MANIFEST", report["manifest_sha256"])
    identity = dict(checkpoint_sha256=v.CONTROL)
    v.check_manifest(report, identity, "controls")
    record["splits"]["hr_test"]["images"] -= 1
    with pytest.raises(ValueError, match="inputs changed"):
        v.check_manifest(report, identity, "controls")


def test_full_policy_banks_and_cpu_reference(tmp_path):
    cfg = dict(images=5, train_count=0, task="hr", methods=["grid","random"], budgets=list(v.BUDGETS),
               query_chunk_size=4, bank_chunk_size=5)
    ctx = SimpleNamespace(enabled=False, device=torch.device("cpu"), world_size=1, rank=0)
    features = v.Probe(Recorder(), "controls", "hr")(torch.zeros(5, 1), torch.arange(5)[:, None], v.BUDGETS)
    labels = torch.zeros(5, 1000, dtype=torch.bool)
    labels[:, 1] = True
    features["labels"] = labels
    scores, rows, timing = score_policies([], features, cfg, ctx)
    assert set(scores) == set(rows) == set(features)-{"labels"}
    assert all(v["correct"] == 5 and v["cpu_changed"] == 0 for v in scores.values())
    cfg["labels_sha256"] = "bad"
    with pytest.raises(ValueError, match="targets"):
        v.save_results(tmp_path, cfg, timing, scores, rows, None)
    cfg["labels_sha256"] = rows["grid_k16"]["labels_sha256"]
    v.save_results(tmp_path, cfg, timing, scores, rows, None)
    m = json.loads((tmp_path / "metrics.json").read_bytes())
    assert m["per_image_sha256"] == v.fingerprint(tmp_path / "per_image.json")
