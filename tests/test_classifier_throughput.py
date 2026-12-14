"""Check the four-chip benchmark plan and compare both training input paths."""
import csv
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

import benchmark_classifiers as bench
from benchmark_report import completed_cases, paired_cases
import finetune_imagenet as lw
from tokenlearner.inputs import NormalizeBatch
from tokenlearner.checkpoint import capture_rng, restore_rng
import train as otl


def test_checkpoint_uses_public_accelerator_rng(monkeypatch):
    saved = torch.arange(8, dtype=torch.uint8)
    restored = []
    backend = SimpleNamespace(get_rng_state=lambda: pytest.fail("restricted backend getter"),
                              set_rng_state=restored.append)
    monkeypatch.setattr(torch, "tpu", backend, raising=False)
    monkeypatch.setattr(torch.accelerator, "random", SimpleNamespace(get_rng_state=lambda: saved),
                        raising=False)
    ctx = SimpleNamespace(rank=0, enabled=False, device=SimpleNamespace(type="tpu"))
    state = capture_rng(ctx)
    restore_rng(ctx, state)
    torch.testing.assert_close(restored[0], saved)


@pytest.mark.parametrize("trainer", ["lookwhere", "otl"])
def test_device_normalization_matches_augmented_input(tmp_path, trainer):
    rgb = np.random.default_rng(42).integers(0, 256, size=(43, 50, 3), dtype=np.uint8)
    for split in ("train", "val"):
        folder = tmp_path / split / "label"
        folder.mkdir(parents=True)
        Image.fromarray(rgb).save(folder / "image.png")

    def batch(compact):
        random.seed(43)
        torch.manual_seed(43)
        if trainer == "lookwhere":
            train, _ = lw.load_splits(tmp_path, 1)
            dataset = lw.ImageNetDataset(train, True, img_size=32, device_normalize=compact)
            return dataset[0][0].unsqueeze(0)
        cfg = yaml.safe_load((bench.OTL / "configs/vit_b16_imagenette.yaml").read_text())
        cfg["model"]["img_size"] = 32
        cfg["data"].update(root=str(tmp_path), num_workers=0, device_normalize=compact)
        cfg["train"]["batch_size"] = 1
        train, val = otl.build_loaders(cfg)
        assert next(iter(val))[0].dtype == torch.float32
        return next(iter(train))[0]

    host, compact = batch(False), batch(True)
    assert compact.nbytes * 4 == host.nbytes
    torch.testing.assert_close(NormalizeBatch("cpu")(compact), host, rtol=0, atol=0)
    with pytest.raises(TypeError, match="uint8"):
        NormalizeBatch("cpu")(host)


def test_classifier_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "validation_subset", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--cases", "4:0:host", "32:4:device"])

    def simulate(cmd, cwd, env, **kwargs):
        name = env["WANDB_NAME"]
        if name.startswith("otl"):
            config = yaml.safe_load(Path(cmd[cmd.index("--config") + 1]).read_text())
            assert config["train"]["steps_per_epoch"] == 32
            assert config["data"]["device_normalize"] == ("device" in name)
        else:
            assert ("--device-normalize" in cmd) == ("device" in name)
        batch = int(name.rsplit("-b", 1)[1])
        # A one-chip launch should never pass as a four-chip result.
        chips = 1 if name == "lookwhere-w4-device-b32" else 4
        data = {"perf/window_images": 22 * chips * batch, "perf/window_imgs_per_sec": 100}
        Path(env["SOFTWHERE_BENCHMARK_RESULT"]).write_text(json.dumps(data))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bench.subprocess, "run", simulate)
    with pytest.raises(SystemExit, match="lookwhere-w4-device-b32"):
        bench.main()
    with next(tmp_path.rglob("summary.csv")).open() as stream:
        assert [row["status"] for row in csv.DictReader(stream)] == ["ok", "ok", "failed", "ok"]


def test_classifier_report_keeps_models_separate():
    cases = ["otl-w0-host-b4", "otl-w0-host-b32", "otl-w4-host-b32", "otl-w4-device-b32",
             "lookwhere-w4-device-b32"]
    pairs = {(a, b) for a, b, _ in paired_cases({case: case for case in cases})}
    assert pairs == {(cases[0], cases[i]) for i in [1, 2, 3]} | {(cases[1], cases[2]), (cases[2], cases[3])}


def test_report_uses_successful_retry_and_its_charts(tmp_path):
    directories = [tmp_path / str(i) for i in range(3)]
    for i, path in enumerate(directories):
        path.mkdir()
        status = "ok" if i else "failed"
        (path / "summary.csv").write_text(f"case,status,run_id\notl-w4-host-b32,{status},{i}\n")
    rows, sources = completed_cases(directories[:2])
    assert rows["otl-w4-host-b32"]["run_id"] == "1"
    assert sources["otl-w4-host-b32"] == directories[1]
    with pytest.raises(ValueError, match="ambiguous"):
        completed_cases(directories)


def test_finetune_measured_window_and_checkpoint(tmp_path, monkeypatch):
    """Use the actual fine-tune loop with a tiny backbone and no downloads."""
    for split in ("train", "val"):
        for i in range(12 if split == "train" else 3):
            folder = tmp_path / split / str(i % 2)
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (28, 28), (25 * (i % 8), 40, 72)).save(folder / f"{i}.png")

    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF_DIR", str(tmp_path / "profiles"))
    monkeypatch.setenv("SOFTWHERE_XPROF_START_STEP", "1")
    monkeypatch.setenv("SOFTWHERE_XPROF_STEPS", "1")
    result = tmp_path / "metrics.json"
    monkeypatch.setenv("SOFTWHERE_BENCHMARK_RESULT", str(result))
    monkeypatch.setattr(lw.StepPerfTracker, "render_chart", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(lw, "DINOv2", lambda *_: torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)))
    weights = []
    for mode in ["host", "device"]:
        argv = ["finetune", "--image-folder", str(tmp_path), "--baseline-dinov2", "--num-classes", "2",
                "--img-size", "28", "--device", "cpu", "--epochs", "1", "--steps-per-epoch", "5",
                "--batch-size", "2", "--num-workers", "0", "--log-every", "0", "--no-xprof",
                "--log-file", str(tmp_path / f"{mode}.txt")]
        if mode == "device":
            argv.append("--device-normalize")
        monkeypatch.setattr(sys, "argv", argv)
        lw.main()
        data = json.loads(result.read_text())
        assert data["perf/total_steps"] == 5
        assert data["perf/window_images"] == 6
        weights.append(torch.load(tmp_path / f"{mode}.pt", map_location="cpu", weights_only=True))
    torch.testing.assert_close(*weights, rtol=0, atol=0)


def test_tokenlearner_times_complete_optimizer_steps(tmp_path, monkeypatch):
    for split in ("train", "val"):
        for i in range(13 if split == "train" else 3):
            folder = tmp_path / split / str(i % 2)
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (34, 35), (i, 32, 40)).save(folder / f"{i}.png")
    cfg = yaml.safe_load((bench.OTL / "configs/vit_b16_imagenette.yaml").read_text())
    cfg["model"].update(img_size=32, patch_size=8, embed_dim=32, depth=2, num_heads=2,
                        mlp_dim=64, tokenlearner_loc=1, num_tokens=4, num_classes=2)
    cfg["data"].update(root=str(tmp_path), num_workers=0, device_normalize=True)
    cfg["train"].update(epochs=1, batch_size=1, grad_accum_steps=2, steps_per_epoch=5)
    cfg["wandb"]["log_freq"] = 0
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(cfg))
    result = tmp_path / "metrics.json"
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("SOFTWHERE_XPROF_START_STEP", "1")
    monkeypatch.setenv("SOFTWHERE_XPROF_STEPS", "1")
    monkeypatch.setenv("SOFTWHERE_BENCHMARK_RESULT", str(result))
    monkeypatch.setattr(lw.StepPerfTracker, "render_chart", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(path), "--device", "cpu",
                                     "--output", str(tmp_path), "--no-xprof"])
    otl.main()
    metrics = json.loads(result.read_text())
    assert metrics["perf/total_steps"] == 5
    assert metrics["perf/window_images"] == 6
    assert torch.load(tmp_path / "last.pt", weights_only=True)["global_step"] == 5
