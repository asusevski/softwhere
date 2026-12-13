"""CPU-only GRPO analysis checks with synthetic receipts and an independent bootstrap."""

from hashlib import sha256
import json
import sys

import pytest
import torch

from lookwhere import grpo_stats as stats


ROLES = ("e02", "e05", "e20", "e50")
METHODS = ("native0", "native1", "native2", "k128", "k136")


def _rows(labels, fit):
    n = len(labels)
    data = dict(row_ids=list(range(n)), labels=labels, policies={})
    for j, m in enumerate(METHODS):
        k, cap = (150, 256) if j < 3 else (int(m[1:]), int(m[1:]))
        pred = [y[-1] if (i + j) % n < (j + 1 + fit) * n // 10 else 999 for i, y in enumerate(labels)]
        data["policies"][m] = dict(predictions=pred, k=[k] * n, capacity=[cap] * n, fallback=[False] * n,
                                   selection_sha256=[sha256(m.encode()).hexdigest()] * n)
    return data


def test_summary_counts_all_draws_and_accepts_any_valid_label():
    data = _rows([[0, 217]] * 10, 0)
    first = data["policies"]["native0"]
    first["fallback"][0], first["k"][0] = True, 1
    result = stats.summarize(data)
    assert result.keys() == {*METHODS, "native_avg"}
    assert result["native0"]["correct"] == 1
    assert result["native_avg"] == dict(correct=6, top1_pct=20, mean_k=4351 / 30, mean_capacity=256,
                                        fallback=1, sparsity_pct=100 * (1 - 4351 / (30 * 1369)))
    del data["policies"]["native2"]
    with pytest.raises(ValueError, match="policies"):
        stats.summarize(data)


def test_all_seventeen_contrasts_against_direct_resampling():
    n = 17
    data = {role: _rows([[0]] * n, i) for i, role in enumerate(ROLES)}
    state = torch.random.get_rng_state()
    intervals, comparisons = stats._bootstrap(data, True)
    assert torch.equal(state, torch.random.get_rng_state())
    assert len(comparisons) == 17 and stats.ablation_stats.BOOTSTRAP_DRAWS == 20000
    ids = torch.randint(n, (20000, n), generator=torch.Generator().manual_seed(42))
    hits = {}
    for e in ROLES:
        for name, row in data[e]["policies"].items():
            hits[e, name] = torch.tensor(row["predictions"]).eq(0).double()
        hits[e, "native_avg"] = sum(hits[e, m] for m in METHODS[:3]) / 3
    native = hits["e02", "native_avg"][ids].mean(1) * 100
    assert intervals["e02"]["native_avg"]["low_pct"] == pytest.approx(float(native.quantile(.025)))
    for e in ROLES:
        for policy in ("native_avg", "k128", "k136"):
            refs = [(e, "native_avg")] if policy != "native_avg" else []
            if e != "e02":
                refs.append(("e02", policy))
            for r, base in refs:
                pair = comparisons[f"{e}_{policy}-vs-{r}_{base}"]
                difference = 100 * (hits[e, policy] - hits[r, base])
                assert pair["gain_pp"] == pytest.approx(float(difference.mean()))
                draws = difference[ids].mean(1)
                for field, p in (("low_pp", .025), ("high_pp", .975),
                                 ("adjusted_low_pp", .025/17), ("adjusted_high_pp", 1-.025/17)):
                    assert pair[field] == pytest.approx(float(draws.quantile(p)))


def _train():
    steps = [dict(step=i, valid=61 if i == 148 else 64, loss=2. if i == 148 else 1., reward=-1.,
                  gate=.7, keep=150., entropy=.2, ties=0., floored=.1, adv_abs=.5, selector_norm=.15,
                  extractor_norm=.2, fallback=0., capacity=256.) for i in range(1, 149)]
    results = {k: v for k, v in steps[0].items() if k not in ("step", "valid")}
    results["loss"] += 61 / 9469
    timing = dict(wall_seconds=100, images_per_second=94.69, warm_seconds=90, warm_images_per_second=9277/90,
                  first_batch_seconds=3, checkpoint_seconds=1)
    return {"steps": steps}, results, timing


def _seal(root, role, report, evidence):
    def add(path, raw):
        (root / path).write_bytes(raw)
        seals[path] = sha256(raw).hexdigest()

    seals = {}
    command = f"./tpu/run_tpu_dist.sh lookwhere/grpo_study.py --role {role} --output personal/grpo-abcdef0/{role} "
    add(role + ".command", command.encode())
    seals[role + ".log"] = "a" * 64
    add(role + ".status", b"0\n")
    add(role + ".wall", b"102\n")
    raw = json.dumps(evidence).encode()
    report["evidence_sha256"] = sha256(raw).hexdigest()
    add(f"{role}/metrics.json", json.dumps(report).encode())
    add(f"{role}/evidence.json", raw)
    if role.startswith("t"):
        add(f"{role}/model.pt", role.encode())
    (root / f"{role}.sha256").write_text("".join(f"{h}  {name}\n" for name, h in seals.items()))


@pytest.fixture
def root(tmp_path, monkeypatch):
    # Small pinned inventories for CLI and failure-path tests. Keep all eight roles and 148 updates.
    monkeypatch.setattr(stats.ablation_stats, "BOOTSTRAP_DRAWS", 128)
    monkeypatch.setattr(stats, "_SPLITS", {"hr": 80, "val": 37})
    monkeypatch.setattr(stats, "_VAL_COUNTS", {0: 20, 217: 17})
    monkeypatch.setattr(stats.frozen, "_IMAGES", 80)
    monkeypatch.setattr(stats.frozen, "_LABELS", sha256((b"\1" + bytes(999)) * 80).hexdigest())
    (tmp_path / "commit").write_text("abcdef01" * 5)
    (tmp_path / "inputs.sha256").write_text(
        f"{stats.frozen._CHECKPOINT}  personal/lookthere90.pt\n{stats.frozen._AUDIT}  personal/vits-a3fa659/audit.json\n")
    for i, e in enumerate(ROLES):
        train = "t" + e[1:]
        for role in (train, e):
            (tmp_path / role).mkdir()
            config = dict(stats._CONFIG, role=role, weight=(.2, .5, 2., 5.)[i],
                          training_digest="b" * 64, val_digest="c" * 64)
            if role == train:
                evidence, results, timing = _train()
            else:
                evidence = dict(hr=_rows([[0]] * 80, i), val=_rows([[0]] * 20 + [[217]] * 17, i))
                results = {s: stats.summarize(v) for s, v in evidence.items()}
                timing = dict(hr_seconds=10, images_per_second=8, val_seconds=9, warmup_seconds=1,
                              first_batch_seconds=.25)
                for name in ("native0", "k128", "k136"):
                    timing.update({name + "_seconds": 4, name + "_images_per_second": 20})
            report = dict(config=config, timing=timing, results=results, wandb_url=None,
                          model_sha256=sha256(train.encode()).hexdigest())
            _seal(tmp_path, role, report, evidence)
    return tmp_path


def test_cli_and_secondary_family(root, monkeypatch, capsys):
    args = ["grpo_stats", str(root)]
    monkeypatch.setattr(sys, "argv", [*args, "--stdout"])
    stats.main()
    result = json.loads(capsys.readouterr().out)
    assert not (root / "comparison.json").exists()
    assert result["order"] == ["t02", "e02", "t05", "e05", "t20", "e20", "t50", "e50"]
    assert result["bootstrap"]["adjusted_interval_pct"] == pytest.approx(100 - 5/17)
    hr, val = result["hr"], result["val"]
    assert hr["scores"]["e50"]["native_avg"]["observations"] == 240
    assert hr["scores"]["e50"]["native_avg"]["mean_padding"] == 106
    assert hr["scores"]["e02"]["k128"]["padding_pct"] == 0
    assert "e50_native_avg-vs-e02_native_avg" in hr["improvements"]
    assert "e50_native_avg-vs-e02_native_avg" not in hr["qualifying"]
    assert "e50_k128-vs-e02_k128" in hr["qualifying"]
    assert hr["comparisons"].keys() == val["comparisons"].keys()
    assert all("adjusted_low_pp" not in c for c in val["comparisons"].values())
    monkeypatch.setattr(sys, "argv", args)
    stats.main()
    assert result == json.loads((root / "comparison.json").read_text())


def test_valid_weighting_and_masked_tail():
    data, results, _ = _train()
    stats._training(data, results, .2)
    with pytest.raises(ValueError, match="valid-weighted loss"):
        stats._training(data, dict(results, loss=1 + 1/148), .2)
    data["steps"][-1]["valid"] = 64
    with pytest.raises(ValueError, match="valid"):
        stats._training(data, results, .2)


def test_resealed_mixing_and_corruption(root):
    report = json.loads((root / "e02/metrics.json").read_text())
    rows = json.loads((root / "e02/evidence.json").read_text())
    for target, key, bad, match in (
        (report, "model_sha256", "1" * 64, "model mismatch"),
        (report["config"], "val_digest", "d" * 64, "val_digest"),
        (report["config"], "seed", 43, "seed"),
        (report["timing"], "k136_images_per_second", 21, "k136 rate"),
        (report["results"]["val"]["native_avg"], "correct", 0, "native_avg"),
        (rows["hr"]["row_ids"], 0, 1, "row_ids"),
        (rows["hr"]["labels"], 1, [1], "PR34"),
        (rows["val"]["labels"], 25, [1], "labels"),
        (rows["hr"]["policies"]["k128"]["selection_sha256"], 2, "bad", "selection"),
    ):
        old, target[key] = target[key], bad
        _seal(root, "e02", report, rows)
        with pytest.raises(ValueError, match=match):
            stats.compare(root)
        target[key] = old
    (root / "e02/evidence.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256"):
        stats.compare(root)
    (root / "t02/model.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="model bytes"):
        stats.compare(root)


def test_budget_and_global_padding(root):
    data = json.loads((root / "e02/evidence.json").read_text())["hr"]
    native = data["policies"]["native1"]
    native["capacity"][0] = 512
    with pytest.raises(ValueError, match="global padding"):
        stats._check_rows("hr", data, stats.summarize(data))
    native["capacity"][0] = 256
    data["policies"]["k136"]["capacity"][0] = 256
    with pytest.raises(ValueError, match="fixed budget"):
        stats._check_rows("hr", data, stats.summarize(data))
