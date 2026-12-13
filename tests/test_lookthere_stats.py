"""Synthetic frozen HR receipts, including an independent paired-resampling oracle."""

from hashlib import sha256
import json
import sys

import pytest
import torch

from lookwhere import lookthere_stats as stats


def test_summary_multilabel_and_fallback():
    row = dict(predictions=[5, 4, 0], k=[1, 5, 9], capacity=[128] * 3, fallback=[True, False, False])
    assert stats.summary(row, [[1, 5], [3], [0]]) == dict(
        correct=2, top1_pct=200 / 3, mean_k=5, mean_capacity=128, fallback=1,
        sparsity_pct=100 * (1 - 5 / 1369))
    for name, value in (("k", 0), ("capacity", 1370), ("fallback", 0), ("predictions", True)):
        with pytest.raises(ValueError):
            stats.summary({**row, name: [value, *row[name][1:]]}, [[1], [2], [3]])


def test_bootstrap_matches_direct_paired_draws():
    # Unequal seed scores, overlapping errors and multilabel hits. Sample images once per draw.
    labels = [[0, 1]] * 11
    methods = ("native0", "native1", "native2", "threshold", "k16", "k72", "k128", "k136", "k219")
    hits = torch.tensor([[(i + j) % 11 <= j for j in range(9)] for i in range(11)]).double()
    policies = {name: dict(predictions=(2 - hits[:, j].long()).tolist()) for j, name in enumerate(methods)}
    rng = torch.random.get_rng_state()
    design, intervals, comparisons = stats._bootstrap(policies, labels)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert (design["draws"], design["seed"], design["family_size"]) == (20000, 42, 6)
    assert design["adjusted_interval_pct"] == pytest.approx(100 - 5 / 6)
    assert set(comparisons) == set(methods[3:])
    ids = torch.randint(11, (20000, 11), generator=torch.Generator().manual_seed(42))
    sampled = hits[ids].mean(1) * 100
    native = sampled[:, :3].mean(1)
    assert intervals["native_avg"]["low_pct"] == pytest.approx(native.quantile(.025).item())
    for j, name in enumerate(methods[3:], 3):
        pair = comparisons[name]
        gain = sampled[:, j] - native
        assert pair["gain_pp"] == pytest.approx(100 * (j - 1) / 11)
        for field, p in (("low_pp", .025), ("high_pp", .975),
                         ("adjusted_low_pp", .025 / 6), ("adjusted_high_pp", 1 - .025 / 6)):
            assert pair[field] == pytest.approx(gain.quantile(p).item())


def _seal(root, role, report, rows):
    def save(path, obj):
        raw = json.dumps(obj).encode()
        (root / role / path).write_bytes(raw)
        return sha256(raw).hexdigest()

    digest = report["per_image_sha256"] = save("per_image.json", rows)
    seals = {f"{role}.{key}": "1" * 64 for key in ("command", "log", "status", "wall")}
    seals[f"{role}.status"] = sha256(b"0\n").hexdigest()
    seals[f"{role}/metrics.json"] = save("metrics.json", report)
    seals[f"{role}/per_image.json"] = digest
    (root / f"{role}.sha256").write_text("".join(f"{h}  {p}\n" for p, h in seals.items()))


@pytest.fixture
def root(tmp_path, monkeypatch, request):
    ref = stats._REFERENCE
    (tmp_path / "inputs.sha256").write_text(
        f"{stats._CHECKPOINT}  personal/lookthere90.pt\n{stats._AUDIT}  personal/vits-a3fa659/audit.json\n"
        f"{ref}  personal/resnet18.pth\n")
    n = getattr(request, "param", 5000)
    monkeypatch.setattr(stats, "_IMAGES", n)
    labels = [[i % 1000] for i in range(n)]
    dense = bytearray(n * 1000)
    for i, (label,) in enumerate(labels):
        dense[1000 * i + label] = 1
    monkeypatch.setattr(stats, "_LABELS", sha256(dense).hexdigest())
    size = (n + 31) // 32 * 8
    probe = [dict(rank=i, rows=list(range(i * size, i * size + 8)), padding_max_abs=.001,
                  bf16_same_sites_top1_changed=1, bf16_threshold_sites_changed=2,
                  bf16_selector_max_abs=.05) for i in range(4)]
    for role, methods in stats._METHODS.items():
        (tmp_path / role).mkdir()
        (tmp_path / f"{role}.status").write_text("0\n")
        cfg = dict(role=role, device="tpu", world_size=4, images=n, methods=list(methods), seeds=[0, 1, 2],
                   architecture="LookThere DINOv2-B/14 reg4", resolution=518, batch_per_chip=8, workers=4,
                   checkpoint_sha256=stats._CHECKPOINT, manifest_sha256=stats._MANIFEST, labels_sha256=stats._LABELS,
                   reference_sha256=ref, profile_after_scoring=True)
        targets = [x[0] for x in labels]
        policies = {}
        for key in methods:
            k = int(key[1:]) if key.startswith("k") else 100
            cap = k if key.startswith("k") else 128
            pred = targets.copy()
            if key == "native1":
                pred[:min(n, 150)] = [999] * min(n, 150)
            policies[key] = dict(predictions=pred, k=[k] * n, capacity=[cap] * n, fallback=[False] * n,
                                 selection_sha256=[sha256(key.encode()).hexdigest()] * n)
        rows = dict(row_ids=list(range(n)), labels=labels, reference=targets, policies=policies)
        timing = dict(wall_seconds=10, images_per_second=n/10, warmup_seconds=2, first_batch_seconds=1,
                      reference_top1_pct=100)
        results = {k: stats.summary(v, labels) for k, v in policies.items()}
        _seal(tmp_path, role, dict(config=cfg, timing=timing, results=results, parity={"ranks": probe}), rows)
    return tmp_path


def test_cli_full_split(root, monkeypatch, capsys):
    # The independent oracle exercises all 20k draws. Keep the CLI round trip cheap.
    monkeypatch.setattr(stats.ablation_stats, "BOOTSTRAP_DRAWS", 128)
    args = ["lookthere_stats", str(root)]
    monkeypatch.setattr(sys, "argv", args + ["--stdout"])
    stats.main()
    result = json.loads(capsys.readouterr().out)
    assert not (root / "comparison.json").exists()
    assert result["reference"] == {"top1_pct": 100, "correct": 5000}
    assert result["scores"]["native_avg"]["top1_pct"] == 99
    assert result["scores"]["native_avg"]["observations"] == 15000
    assert result["variation"]["prediction_disagreement_pct"] == 3
    assert result["variation"]["seed_top1_pct"] == [100, 97, 100]
    assert result["scores"]["threshold"]["mean_padding"] == 28
    assert result["scores"]["threshold"]["padding_pct"] == 100 * 28 / 128
    assert result["scores"]["k219"]["p95_k"] == 219
    assert result["comparisons"]["k72"]["gain_pp"] == 1
    assert result["improvements"] == list(stats._COMPARE)
    monkeypatch.setattr(sys, "argv", args)
    stats.main()
    assert json.loads((root / "comparison.json").read_text()) == result


@pytest.mark.parametrize("root", [200], indirect=True)
def test_resealed_config_replay_and_receipts(root):
    rows = json.loads((root / "fixed/per_image.json").read_bytes())
    report = json.loads((root / "fixed/metrics.json").read_bytes())
    for target, key, value, error in (
        (report["config"], "seeds", [0, 1, 3], "seeds"),
        (report, "parity", {}, "parity"),
        (report["parity"]["ranks"][2], "bf16_same_sites_top1_changed", 9, "parity count"),
        (report["config"], "checkpoint_sha256", "0" * 64, "checkpoint_sha256"),
        (report["results"]["k16"], "top1_pct", 99, "top1_pct"),
        (report["timing"], "images_per_second", 600, "throughput"),
        (rows["row_ids"], 1, 0, "row_ids"),
        (rows["labels"], 0, [1], "PR34"),
        (rows["policies"]["k16"]["selection_sha256"], 4, "bad", "selection"),
        (rows["policies"]["threshold"]["selection_sha256"], 5, "c" * 64, "threshold replay"),
        (rows["policies"]["k72"]["capacity"], 3, 128, "fixed budget"),
    ):
        old, target[key] = target[key], value
        _seal(root, "fixed", report, rows)
        with pytest.raises(ValueError, match=error):
            stats.compare(root)
        target[key] = old
    rows["reference"][0] = 3
    report["timing"]["reference_top1_pct"] = 99.5
    _seal(root, "fixed", report, rows)
    with pytest.raises(ValueError, match="reference predictions"):
        stats.compare(root)
    rows["reference"] = list(range(40)) + [999] * 160
    report["timing"]["reference_top1_pct"] = 20
    _seal(root, "fixed", report, rows)
    with pytest.raises(ValueError, match="semantic"):
        stats.compare(root)
    (root / "native/per_image.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        stats.compare(root)
    (root / "native.status").write_text("1\n")
    with pytest.raises(ValueError, match="failed job"):
        stats.compare(root)


def test_global_padding_and_nonempty_checks():
    row = dict(k=[128] * 5000, capacity=[128] * 5000)
    for step, peak, bucket in ((0, 129, 256), (1, 257, 512), (2, 513, 1369)):
        row["k"][1256 + step * 8] = peak
        for rank in range(4):
            first = rank * 1256 + step * 8
            row["capacity"][first:first + 8] = [bucket] * 8
    # The last real image appears again in the final three padded rank-3 batches.
    row["k"][-1] = 513
    for rank in range(4):
        for i in range(rank * 1256 + 153 * 8, min((rank + 1) * 1256, 5000)):
            row["capacity"][i] = 1369
    stats._check_padding("threshold", row)
    row["capacity"][0] = 128
    with pytest.raises(ValueError, match="global padding"):
        stats._check_padding("threshold", row)
    with pytest.raises(ValueError, match="fallback"):
        stats.summary(dict(k=[2], capacity=[128], fallback=[True], predictions=[0]), [[0]])
