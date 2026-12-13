"""Offline sealed control receipts and independent paired image resampling."""

from hashlib import sha256
import json
import sys

import numpy as np
import pytest
import torch

from lookwhere import control_stats as stats
from test_grpo_stats import _rows, _train


ORDER = ("ea42 tb42 eb42 tc42 ec42 td42 ed42 te42 ee42 "
         "te43 ee43 td43 ed43 tc43 ec43 tb43 eb43 ea43").split()
EVAL = [r for r in ORDER if r.startswith("e")]
GROUP = "controls-abcdef0-r1"
HR = [[0, 302]] * 5 + [[300, 301]] * 18
VAL = [[0]] * 12 + [[217]] * 8


def _hash(s):
    return sha256(s.encode()).hexdigest()


def _data(labels, fit):
    data = _rows(labels, fit)
    for j, row in enumerate(data["policies"].values()):
        # Correct via either label, wrong within the ten, or wrong outside them.
        row["predictions"] = [(y[-1], 217, 999, 0, y[0], 701, 998)[(i * 3 + j + fit) % 7]
                              for i, y in enumerate(labels)]
    if fit == 9:
        data["policies"]["native2"]["selection_sha256"][0] = _hash("changed")
    return data


@pytest.mark.parametrize("split, labels", [("hr", HR), ("val", VAL)])
def test_registered_draws_against_direct_indexing(split, labels):
    """Index the three draws together and recompute both denominators for each resample."""
    rows = {e: _data(labels, i) for i, e in enumerate(EVAL)}
    outside = np.arange(len(labels)) >= 5 if split == "hr" else None
    intervals, pairs = stats._bootstrap(rows, outside.tolist() if outside is not None else None)
    n = len(labels)
    ids = torch.randint(n, (20000, n), generator=torch.Generator().manual_seed(42)).numpy()
    nums = {}
    for e, data in rows.items():
        draws = [data["policies"][f"native{j}"]["predictions"] for j in range(3)]
        nums[e, "top1"] = np.array([sum(y in ys for y in preds) for ys, preds in zip(labels, zip(*draws))])
        expected = np.quantile(nums[e, "top1"][ids].mean(1) * (100 / 3), [.025, .975])
        assert intervals[e]["native_avg"] == pytest.approx(dict(low_pct=expected[0], high_pct=expected[1]))
        if split == "hr":
            nums[e, "outside"] = outside * np.isin(draws, [0, 217, 701]).sum(0)
    assert len(pairs) == (20 if split == "hr" else 10)
    for seed in (42, 43):
        for c, r in ["ba", "cb", "ce", "da", "ed"]:
            a, b = f"e{c}{seed}", f"e{r}{seed}"
            for metric in (("top1", "outside") if split == "hr" else ("top1",)):
                x, y = nums[a, metric], nums[b, metric]
                den = 3 * (outside if metric == "outside" else np.ones(n))
                sampled = 100 * (x - y)[ids].sum(1) / den[ids].sum(1)
                low, high, adj_low, adj_high = np.quantile(sampled, [.025, .975, .00125, .99875])
                expected = dict(candidate_pct=100*x.sum()/den.sum(), reference_pct=100*y.sum()/den.sum(),
                                gain_pp=100*(x-y).sum()/den.sum(), low_pp=low, high_pp=high)
                if split == "hr":
                    expected.update(adjusted_low_pp=adj_low, adjusted_high_pp=adj_high)
                assert pairs[f"{a}-vs-{b}_{metric}"] == pytest.approx(expected)


def test_any_accepted_label_and_false_positives():
    labels = [[0, 302], [217], [1, 2], [3]]
    values = stats._outside({"predictions": [302, 0, 2, 701]}, labels, [False, False, True, True])
    assert values == dict(outside_n=2, outside_observations=2, outside_correct=1, outside_top1_pct=50,
                          outside_to_ten=1, outside_to_ten_pct=50, errors=2, errors_to_ten=2,
                          errors_to_ten_pct=100, pred_ten=2, pred_ten_pct=50)
    assert stats._outside({"predictions": [2]}, [[1, 2]], [True])["errors_to_ten_pct"] is None


def _receipt(role):
    arm, seed = role[1], int(role[2:])
    cfg = dict(stats.prior._CONFIG, arm=arm, seed=seed, role=role, updates=0 if arm == "a" else 148,
               weight=.2, training_digest=_hash("train"), val_digest=_hash("val"))
    if role.startswith("t"):
        data, results, timing = _train()
        if arm in ("b", "d"):
            norm = "extractor_norm" if arm == "b" else "selector_norm"
            results[norm] = 0.
            for step in data["steps"]:
                step[norm] = 0.
        before = {key: _hash(key) for key in ("selector", "trunk", "head")}
        frozen = {"b": ("trunk", "head"), "c": ("head",), "d": ("selector",), "e": ()}
        after = {k: v if k in frozen[arm] else _hash(role + k) for k, v in before.items()}
        order = torch.randperm(9469, generator=torch.Generator().manual_seed(seed))
        data.update(components_before=before, components_after=after, order_sha256=sha256(order.numpy()).hexdigest())
    else:
        data = {"hr": _data(HR, EVAL.index(role)), "val": _data(VAL, EVAL.index(role))}
        results = {k: stats.prior.summarize(v) for k, v in data.items()}
        timing = dict(hr_seconds=10, images_per_second=len(HR)/10, val_seconds=9, warmup_seconds=1,
                      first_batch_seconds=.25)
        for name in ("native0", "k128", "k136"):
            timing.update({name + "_seconds": 4, name + "_images_per_second": len(HR)/4})
    model = stats.prior.frozen._CHECKPOINT if arm == "a" else _hash("t" + role[1:])
    return dict(config=cfg, timing=timing, results=results, wandb_url=None, model_sha256=model), data


def _seal(root, role, report, data):
    (root / role).mkdir(exist_ok=True)
    command = f"./tpu/run_tpu_dist.sh lookwhere/grpo_study.py --role {role} --output personal/{GROUP}/{role} "
    raw = json.dumps(data)
    report["evidence_sha256"] = _hash(raw)
    files = {role + ".command": command, role + ".log": "", role + ".status": "0\n", role + ".wall": "101\n",
             role + "/metrics.json": json.dumps(report), role + "/evidence.json": raw}
    if role.startswith("t"):
        files[role + "/model.pt"] = role
    for path, text in files.items():
        (root / path).write_text(text)
    (root / (role + ".sha256")).write_text("".join(f"{_hash(v)}  {k}\n" for k, v in files.items()))


@pytest.fixture
def root(tmp_path, monkeypatch):
    prior = stats.prior
    monkeypatch.setattr(prior.ablation_stats, "BOOTSTRAP_DRAWS", 128)
    monkeypatch.setattr(prior, "_SPLITS", {"hr": len(HR), "val": len(VAL)})
    monkeypatch.setattr(prior, "_VAL_COUNTS", {0: 12, 217: 8})
    monkeypatch.setattr(prior.frozen, "_IMAGES", len(HR))
    monkeypatch.setattr(stats, "_OUTSIDE_N", 18)
    dense = np.zeros((len(HR), 1000), dtype=bool)
    for i, ids in enumerate(HR):
        dense[i, ids] = True
    monkeypatch.setattr(prior.frozen, "_LABELS", sha256(dense).hexdigest())
    (tmp_path / "commit").write_text("abcdef01" * 5)
    (tmp_path / "inputs.sha256").write_text(
        f"{prior.frozen._CHECKPOINT}  personal/lookthere90.pt\n{prior.frozen._AUDIT}  personal/vits-a3fa659/audit.json\n")
    for role in ORDER:
        _seal(tmp_path, role, *_receipt(role))
    return tmp_path


def test_complete_study_cli_and_frozen_disagreement(root, monkeypatch, capsys):
    argv = ["control_stats", str(root)]
    monkeypatch.setattr(sys, "argv", [*argv, "--stdout"])
    stats.main()
    result = json.loads(capsys.readouterr().out)
    assert not (root / "comparison.json").exists()
    assert result["order"] == ORDER and result["weights"] == dict.fromkeys(EVAL, .2)
    assert result["bootstrap"]["adjusted_interval_pct"] == 99.75
    assert result["bootstrap"]["family_size"] == 20
    assert result["jobs"]["ea43"]["seed"] == 43
    orders = result["evidence"]["order_sha256"]
    assert orders["tb42"] == orders["td42"] != orders["tb43"]
    hr = result["hr"]
    assert "outside" not in result["val"]
    assert hr["outside"]["eb42"]["native_avg"]["outside_observations"] == 54
    assert hr["outside"]["eb42"]["k128"]["outside_n"] == 18
    assert hr["scores"]["eb42"]["native_avg"]["observations"] == 3 * len(HR)
    for split, n in (("hr", len(HR)), ("val", len(VAL))):
        repeat = result[split]["frozen_repeat"]["native_avg"]
        assert repeat["observations"] == 3*n and repeat["prediction_disagreements"] > 0
        assert repeat["selection_disagreements"] == 1
        assert repeat["selection_disagreement_pct"] == pytest.approx(100/(3*n))
    for seed in (42, 43):
        base = hr["outside"][f"ea{seed}"]["native_avg"]["outside_to_ten_pct"]
        pair = hr["comparisons"][f"eb{seed}-vs-ea{seed}_outside"]
        assert pair["reference_pct"] == base
        assert pair["gain_pp"] == pytest.approx(pair["candidate_pct"] - base)
    monkeypatch.setattr(sys, "argv", argv)
    stats.main()
    assert result == json.loads((root / "comparison.json").read_text())


def test_standalone_training_job_and_model_bytes(tmp_path):
    import control_stats as direct

    report, data = _receipt("tb43")
    _seal(tmp_path, "tb43", report, data)
    assert direct._job(tmp_path, "tb43", GROUP) == stats._job(tmp_path, "tb43", GROUP)
    (tmp_path / "tb43/model.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="model bytes"):
        stats._job(tmp_path, "tb43", GROUP)


@pytest.mark.parametrize("role,component", [("tb42", "trunk"), ("tc43", "head"), ("td43", "selector"),
                                             ("te42", "head"), ("tc42", "trunk")])
def test_frozen_changed_or_active_unchanged(tmp_path, role, component):
    report, data = _receipt(role)
    before = data["components_before"][component]
    data["components_after"][component] = _hash("drift") if data["components_after"][component] == before else before
    _seal(tmp_path, role, report, data)
    with pytest.raises(ValueError, match="component changes"):
        stats._job(tmp_path, role, GROUP)


@pytest.mark.parametrize("role,field,value,error", [
    ("te43", "order_sha256", _receipt("te42")[1]["order_sha256"], "training order"),
    ("ea43", "seed", 42, "seed"),
    ("ea42", "updates", 148, "updates"),
    ("ea42", "model_sha256", "1"*64, "checkpoint"),
    ("eb43", "arm", "d", "arm"),
    ("td42", "weight", .5, "weight"),
])
def test_reject_wrong_setting_or_order(tmp_path, role, field, value, error):
    report, data = _receipt(role)
    target = report if field in report else data if field in data else report["config"]
    target[field] = value
    _seal(tmp_path, role, report, data)
    with pytest.raises(ValueError, match=error):
        stats._job(tmp_path, role, GROUP)


@pytest.mark.parametrize("role,error", [("td42", "starting components"), ("eb42", "model mismatch"),
                                        ("tc43", "training_digest"), ("ea43", "HR labels")])
def test_reject_unpaired_receipts(root, role, error):
    report, data = _receipt(role)
    if role == "td42":
        data["components_before"]["head"] = _hash("other")
    elif role == "eb42":
        report["model_sha256"] = _hash("tb43")
    elif role == "tc43":
        report["config"]["training_digest"] = _hash("other")
    else:
        data["hr"]["labels"] = list(reversed(HR))
    _seal(root, role, report, data)
    with pytest.raises(ValueError, match=error):
        stats.compare(root)


def test_final_seals_and_split_size(root, monkeypatch):
    monkeypatch.setattr(stats, "_OUTSIDE_N", 17)
    with pytest.raises(ValueError, match="outside HR population"):
        stats.compare(root)
    (root / "ea42/evidence.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stats._job(root, "ea42", GROUP)
    (root / "ea42.status").write_text("1\n")
    with pytest.raises(ValueError, match="invalid status"):
        stats._job(root, "ea42", GROUP)
    (root / "commit").write_text("b" * 40)
    with pytest.raises(ValueError, match="group or commit"):
        stats.compare(root)
