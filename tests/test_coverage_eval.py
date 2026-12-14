"""Exercise real coverage scoring, padding, intervals and charts with tiny synthetic features."""

import json

import pytest
import torch
from torch.utils.data import TensorDataset

import coverage_eval as ev
from coverage_layouts import CoverageLayouts
from device_utils import init_distributed
import selector_ablation as ab
from swap_features import _GRID_IDS


@pytest.mark.parametrize("args", [
    ["--study", "controls", "--baseline", "b"],
    ["--study", "heads", "--baseline", "b"],
    ["--study", "heads", "--regularized", "c"],
    ["--study", "controls", "--bank-limit", "1"],
])
def test_cli_rejects_incomplete_or_misleading_studies(args):
    with pytest.raises(SystemExit):
        ev.parse_args(["--output", "new", *args])


@pytest.mark.parametrize("study", ["controls", "heads"])
def test_offline_coverage(study, tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    manifest = {"queries": ["q1", "q2"], "train": ["a", "b", "c"]}
    monkeypatch.setattr(ab, "build_manifest", lambda *a, **kw: manifest)
    positions = torch.zeros(5, 10, dtype=torch.long)
    positions[3:] = _GRID_IDS[:10]
    positions[3, -2:] = -1
    data = TensorDataset(torch.arange(5), (positions >= 0).long() - 1, positions)
    data.train_count = 3
    monkeypatch.setattr(ab, "AblationDataset", lambda *a, **kw: data)

    class Model(torch.nn.Module):
        groups = (("B", "O", "C", "G"),)

        def forward(self, images, pos, rows):
            assert torch.equal(images, rows) and not torch.is_grad_enabled()
            assert pos.min() >= 0
            grid = _GRID_IDS.repeat(len(rows), 1)
            selected = {"O": grid, "G": grid}
            if study == "controls":
                selected.update(CoverageLayouts()(rows))
            else:
                selected.update(B=grid, C=grid)
            return {key: torch.ones(len(rows), 10, 3) for key in selected}, selected

    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"fixture")
    root = tmp_path / study
    extra = ["--baseline", str(weights), "--regularized", str(weights)] if study == "heads" else []
    args = ev.parse_args(["--output", str(root), "--study", study, "--workers", "0", "--holdout", "2",
                          "--checkpoint", str(weights), "--head", str(weights), "--batch-size", "3", *extra])
    monkeypatch.setattr(ev, "CoverageFeatures", lambda *a, **kw: Model())
    ev.run_coverage(args, init_distributed("cpu"))
    report = json.loads((root / "metrics.json").read_text())
    results = report["results"]
    assert report["config"]["manifest_sha256"] == ev.fingerprint(root / "split.json")
    assert results["metrics"]["G"]["queries"] == 18
    assert results["coverage"]["G"]["sample_mean_distance"] == 0
    assert results["coverage"]["G"]["sample_within_2_pct"] == 100
    assert results["coverage"]["G"]["mean_distance"] > 1
    assert set(results["coverage"]) == set(results["accuracy_pct"])
    assert all(r["decision"] == "equivalent" for r in results["contrasts"].values())
    if study == "controls":
        assert results["coverage"]["J"]["mean_distance"] > results["coverage"]["G"]["mean_distance"]
    else:
        assert report["config"]["baseline_sha256"] == ev.fingerprint(weights)
    saved = torch.load(root / "selections.pt", weights_only=True)
    assert torch.equal(saved["positions"], positions)
    assert saved["G"].shape == (5, 72)
    assert (root / "intervals.png").stat().st_size > 0
    assert not list(root.glob("*-0.*"))
    with pytest.raises(FileExistsError):
        ev.run_coverage(args, init_distributed("cpu"))
