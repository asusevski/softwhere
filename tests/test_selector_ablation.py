import json

import pytest
import torch
from torch.utils.data import TensorDataset

from device_utils import init_distributed
import selector_ablation as ab


def test_diagnostics_trim_padding_and_measure_set_overlap():
    real = torch.tensor([[0, 1, 2], [4, 5, 9]])
    replay = torch.tensor([[0, 2, 3], [4, 5, 9]])
    selections = {"fp32/L1": real, "bf16/L1": replay}
    ties = {"fp32/L1": torch.tensor([0, 3]), "bf16/L1": torch.tensor([1, 3])}
    assert ab.selection_counts(selections, ties, 1, 3) == {
        "fp32/L1": 0, "bf16/L1": 1, "overlap/L1": 2,
    }
    replay[0, 1] = 0
    with pytest.raises(ValueError, match="Invalid"):
        ab.selection_counts(selections, ties, 1, 3)


def test_missing_or_duplicate_rank_output_rejected():
    part = {"scores": {"fp32/L1": {}}, "selection": {}}
    with pytest.raises(ValueError, match="more than once"):
        ab.summarize([part, part], {})
    with pytest.raises(ValueError, match="Incomplete"):
        ab.summarize([part], {"selectors": ["fp32"]})


def test_offline_end_to_end(tmp_path, monkeypatch):
    """Exercise actual sharding, votes, intervals and result serialization without downloads."""
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF_DIR", str(tmp_path / "profiles"))
    manifest = {"queries": ["q1", "q2"], "train": ["a", "b", "c"]}
    monkeypatch.setattr(ab, "build_manifest", lambda *a, **kw: manifest)
    data = TensorDataset(torch.arange(5), torch.zeros(5, 10, dtype=torch.long),
                         torch.ones(5, 10, dtype=torch.long))
    data.train_count = 3
    monkeypatch.setattr(ab, "AblationDataset", lambda *a, **kw: data)

    class Model(torch.nn.Module):
        def forward(self, images, positions, budget, *, replay):
            assert replay and not torch.is_grad_enabled()
            size = len(images)
            keys = [f"{p}/{arm}" for p in ("fp32", "bf16") for arm in ab.ARMS]
            values = {key: torch.ones(size, 10, 3) for key in keys}
            ids = {key: torch.arange(budget).repeat(size, 1) for key in keys}
            ties = {key: torch.ones(size, dtype=torch.long) for key in keys}
            return values, ids, ties

    monkeypatch.setattr(ab, "AblationFeatures", lambda *a: Model())
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"fixture")
    root = tmp_path / "case"
    args = ab.parse_args(["--output", str(root), "--workers", "0", "--holdout", "2",
                          "--checkpoint", str(weights), "--head", str(weights), "--batch-size", "3"])
    ctx = init_distributed("cpu")
    ab.run_ablation(args, ctx)
    report = json.loads((root / "metrics.json").read_text())
    assert report["config"]["manifest_sha256"] == ab.fingerprint(root / "split.json")
    assert not report["config"]["primary_budget"]
    assert report["results"]["fp32"]["metrics"]["L1"]["queries"] == 20
    assert report["results"]["fp32"]["accuracy_pct"]["U2"] == 100
    bf16 = report["results"]["bf16"]
    assert bf16["changed_decisions"] == []
    assert bf16["overlap_fraction"]["A2"] == 1
    assert bf16["tie_fraction"]["U1_11"] == pytest.approx(1 / 72)
    assert (root / "intervals.png").is_file()
    assert not list(root.glob("features-*.pt"))
    assert len(json.loads((root / "per_image.json").read_text())) == 24
    with pytest.raises(FileExistsError):
        ab.prepare(args, ctx)
    args.output = tmp_path / "other"
    args.expect_manifest = "unexpected"
    with pytest.raises(ValueError, match="changed"):
        ab.prepare(args, ctx)
