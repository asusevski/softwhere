"""Exercise the CLI, reciprocal swaps and local audit without weights or network."""

import json

import pytest
import torch
from torch.utils.data import TensorDataset

from device_utils import init_distributed
import selector_ablation as ab
from swap_features import _GRID_IDS


@pytest.mark.parametrize("args", [
    ["--budget", "128"], ["--holdout", "3"], ["--bank-limit", "5"], ["--batch-size", "7"],
])
def test_swap_rejects_incompatible_design(args):
    with pytest.raises(SystemExit):
        ab.parse_args(["--output", "out", "--patch-swap", *args])


def test_swap_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF_DIR", str(tmp_path / "profiles"))
    manifest = {"train": list(range(6)), "queries": list(range(6, 10))}
    monkeypatch.setattr(ab, "build_manifest", lambda *a, **kw: manifest)
    images = torch.arange(10)
    labels = torch.zeros(10, 10, dtype=torch.long)
    labels[6:, 0] = torch.tensor([1, -1, 0, 0])
    data = TensorDataset(images, labels, torch.zeros_like(labels))
    data.train_count = 6
    monkeypatch.setattr(ab, "AblationDataset", lambda *a, **kw: data)

    class Model(torch.nn.Module):
        def forward(self, images, positions):
            assert not torch.is_grad_enabled()
            # Offset the first patch for odd images while preserving spacing.
            own = _GRID_IDS.repeat(len(images), 1)
            own[:, 0] += images % 2
            other = own.view(-1, 2, 72).flip(1).flatten(0, 1)
            ids = {"O": own, "S": other, "G": _GRID_IDS.repeat(len(images), 1)}
            return {k: torch.ones(len(images), 10, 3) for k in ids}, ids

    monkeypatch.setattr(ab, "SwapFeatures", lambda *a: Model())
    weights = tmp_path / "weight"
    weights.write_bytes(b"test")
    out = tmp_path / "probe"
    args = ab.parse_args(["--patch-swap", "--output", str(out), "--holdout", "4",
                          "--batch-size", "4", "--workers", "0", "--head", str(weights),
                          "--checkpoint", str(weights)])
    ab.run_ablation(args, init_distributed("cpu"))
    report = json.loads((out / "metrics.json").read_text())
    assert report["config"]["selectors"] == ["fp32"]
    assert report["config"]["primary_contrast"] == "OO-SS"
    assert report["config"]["interval_pct"] == 95
    assert report["results"]["overlap_pct"] == {"bank": 100 * 71 / 72, "queries": 100.0}
    rows = json.loads((out / "per_image.json").read_text())
    assert set(rows) == {"OO", "OS", "SO", "SS", "GG"}
    for row in rows.values():
        assert row["queries"] == [10, 9, 10, 10]
        assert row["correct"] == [9, 9, 10, 10]
    saved = torch.load(out / "selections.pt", weights_only=True)
    assert torch.equal(saved["O"][:, 0], _GRID_IDS[0] + images % 2)
    assert (out / "intervals.png").is_file()
    assert not list(out.glob("*-0.*"))


@pytest.mark.parametrize("error", ["lattice", "repeated", "swap", "suppression", "unpadded", "order"])
def test_invalid_intervention_blocks_publication(tmp_path, error):
    rows = torch.arange(4)
    ids = _GRID_IDS.repeat(4, 3, 1)
    if error == "lattice":
        ids[0, 2, 0] += 1
    elif error == "repeated":
        ids[0, 0, 0] = ids[0, 0, 1]
    elif error == "suppression":
        ids[0, 0, 0] = ids[0, 0, 1] - 1
    elif error == "swap":
        ids[0, 1, 0] += 1
    elif error == "order":
        # Swapping an entire bank pair with a query pair preserves reciprocity.
        rows = rows.roll(2)
    else:
        ids = ids[:2]
    path = tmp_path / "ids.pt"
    torch.save((rows, ids), path)
    with pytest.raises(ValueError, match=error):
        ab.audit_selections([path], list(range(4)), 2, tmp_path)
    assert not (tmp_path / "selections.pt").exists()
