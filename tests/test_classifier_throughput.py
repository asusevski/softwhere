"""Check the four-chip benchmark plan and compare both training input paths."""
import csv
import json
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

import benchmark_classifiers as bench
from benchmark_report import paired_cases
import finetune_imagenet as lw
from tokenlearner.inputs import NormalizeBatch
import train as otl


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
            config = yaml.safe_load(bench.Path(cmd[cmd.index("--config") + 1]).read_text())
            assert config["train"]["steps_per_epoch"] == 32
            assert config["data"]["device_normalize"] == ("device" in name)
        else:
            assert ("--device-normalize" in cmd) == ("device" in name)
        batch = int(name.rsplit("-b", 1)[1])
        # A one-chip launch should never pass as a four-chip result.
        chips = 1 if name == "lookwhere-w4-device-b32" else 4
        data = {"perf/window_images": 22 * chips * batch, "perf/window_imgs_per_sec": 100}
        bench.Path(env["SOFTWHERE_BENCHMARK_RESULT"]).write_text(json.dumps(data))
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
