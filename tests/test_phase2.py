"""Exercise both Phase 2 entrypoints without downloads or W&B credentials."""
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import benchmark
import nms_robustness_sweep as nms
import selection_policy_ablation as policy
import softwhere_experiment_utils as utils
import wandb_xprof


class Selector:
    def __init__(self, calls, tokens):
        self.head = SimpleNamespace()
        self.calls, self.tokens = calls, tokens

    def __call__(self, images):
        self.calls.append(len(images))
        # Distinct maps for each image, token and head, with no dependence on batch position.
        maps = torch.stack([torch.rand(self.tokens, 37, 37, generator=torch.Generator().manual_seed(
            int(value) + self.tokens * 10)) for value in images])
        self.head._last_attn_sr = maps
        return {"selector_map": maps.amax(1).flatten(1)}


@pytest.mark.parametrize("module", [policy, nms])
def test_coverage_batch_parity(module, monkeypatch, tmp_path, capsys):
    for folder in ["images", "annotations"]:
        (tmp_path / folder / "validation").mkdir(parents=True)
    for i in range(5):
        (tmp_path / f"images/validation/{i}.jpg").touch()
        mask = np.zeros((37, 37), dtype=np.uint8)
        if i != 1:
            mask[0, :6] = mask[4, :6] = mask[8, :6] = 1
        Image.fromarray(mask).resize((518, 518), Image.Resampling.NEAREST).save(
            tmp_path / f"annotations/validation/{i}.png")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(module, "resolve_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(utils, "load_batch", lambda paths, *_: torch.tensor(
        [int(Path(p).stem) for p in paths]))
    monkeypatch.setattr(wandb_xprof.StepPerfTracker, "render_chart", lambda *a, **kw: None)
    monkeypatch.setenv("SOFTWHERE_XPROF_DIR", str(tmp_path))
    calls = []

    def model(tokens):
        return SimpleNamespace(selector=Selector(calls, tokens), eval=lambda: None)

    monkeypatch.setattr(module, "LookWhereDownstream", lambda *a, **kw: model(1))
    out = tmp_path / "result.csv"
    if module is nms:
        monkeypatch.setattr(nms, "make_softwhere", lambda args, spec, *_: model(spec.num_tokens))
        flags = ["--head", "a,a.pt,2,v10,conv", "--head", "b,b.pt,4,v10,conv",
                 "--out-csv", str(out), "--k-values", "16", "72", "--nms-dists", "1", "2"]
    else:
        monkeypatch.setattr(policy, "make_student", lambda *_: model(4))
        flags = ["--distilled", "a.pt"]

    def evaluate(size):
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["test", "--no-xprof", "--ade-root", str(tmp_path),
                                          "--n-images", "4", "--eval-batch-size", str(size), *flags])
        module.main()
        printed = capsys.readouterr().out
        if module is nms:
            with out.open() as stream:
                return list(csv.DictReader(stream))
        return printed.split("ADE20K multi-object images evaluated: ")[1]

    reference = evaluate(1)
    assert evaluate(2) == reference
    count = 3 if module is nms else 2
    assert calls == [2] * count + [1] * count
    if module is nms:
        assert len(reference) == 8
        rng = torch.Generator().manual_seed(0)
        comps = [set(range(y * 37, y * 37 + 6)) for y in (0, 4, 8)]
        for k in [16, 72]:
            expected = np.mean([utils.object_recall(comps, utils.topk_set(
                torch.rand(1369, generator=rng), k)) for _ in range(3)])
            assert all(float(r["random"]) == expected and r["n_multi"] == "3"
                       for r in reference if int(r["k"]) == k)
    else:
        assert reference.startswith("3/4")


def test_benchmark_plan(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["benchmark", "--dry-run"])
    benchmark.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 16
    assert sum("--compile" in line for line in lines) == 6
    assert sum("--seed 0" in line for line in lines) == 12
    assert len({line.split("--wandb-name ")[-1] for line in lines}) == len(lines)


def test_window_after_trace(monkeypatch):
    times = iter([0, 1, 2, 2, 3, 4, 6])
    monkeypatch.setattr(wandb_xprof.time, "perf_counter", lambda: next(times))
    t = wandb_xprof.StepPerfTracker("cpu")
    for step, size in enumerate([8, 4, 2]):
        t.start_step(measure_from=1)
        t.end_step(step, size, force_sync=step == 2)
    monkeypatch.undo()
    assert t.summary()["perf/window_images"] == 6
    assert t.summary()["perf/window_imgs_per_sec"] == 1.5


def test_benchmark_report_pairs():
    from benchmark_report import paired_cases

    cases = ["e2e-eager-b8", "e2e-compiled-b8", "e2e-compiled-b32", "policy-b16", "policy-b1"]
    rows = {name: name for name in reversed(cases)}
    assert list(paired_cases(rows)) == [
        ("policy-b1", "policy-b16", "perf/overall_imgs_per_sec"),
        ("e2e-eager-b8", "e2e-compiled-b8", "perf/window_imgs_per_sec"),
    ]


def test_benchmark_records_failed_case_and_continues(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "HERE", tmp_path / "lookwhere")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--tasks", "policy"])

    def simulate(command, cwd, env):
        if env["WANDB_NAME"] == "policy-b1":
            return SimpleNamespace(returncode=1)
        Path(env["SOFTWHERE_BENCHMARK_RESULT"]).write_text('{"perf/overall_imgs_per_sec": 22.0}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark.subprocess, "run", simulate)
    with pytest.raises(SystemExit, match="policy-b1"):
        benchmark.main()
    with next(tmp_path.rglob("summary.csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["status"] for r in rows] == ["failed", "ok"]
