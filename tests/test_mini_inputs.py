"""Input caching must preserve mini E2E pixels, sampling and training behavior."""
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import mini_end_to_end as mini
from benchmark_report import paired_cases


def test_auto_mode_is_bounded():
    tpu = SimpleNamespace(type="tpu")
    assert mini.input_mode("auto", tpu, 512, 4800) == "device"
    assert mini.input_mode("auto", tpu, 512, 512) == "stream"
    assert mini.input_mode("auto", tpu, 4096, 10000) == "stream"
    assert mini.input_mode("auto", torch.device("cpu"), 512, 4800) == "stream"
    assert mini.input_mode("stream", tpu, 512, 4800) == "stream"


@pytest.mark.parametrize("count", [1, 19])
def test_cache_matches_streaming_with_repeated_indices(tmp_path, monkeypatch, count):
    monkeypatch.setattr(mini, "DEFAULT_HIGH_RES", 28)
    paths = []
    for i in range(count):
        path = tmp_path / f"{i}.jpg"
        Image.new("RGB", (33 + i, 46), (i, 2 * i, 255 - i)).save(path)
        paths.append(path)

    transform = mini.image_transform(28)
    decoded = []

    def track(image):
        decoded.append(image.size)
        return transform(image)

    rng = torch.random.get_rng_state()
    cached = mini.MiniInputs(paths, track, torch.device("cpu"), "device")
    assert torch.equal(torch.random.get_rng_state(), rng)
    streamed = mini.MiniInputs(paths, transform, torch.device("cpu"), "stream")
    for ids in ([0, count - 1, 0], [count - 1, 0]):
        idx = torch.tensor(ids)
        torch.testing.assert_close(cached.batch(idx), streamed.batch(idx), rtol=0, atol=0)
    assert len(decoded) == count


def test_report_compares_matching_input_modes():
    rows = {s: s for s in ("e2e-eager-stream-b64", "e2e-compiled-device-b64", "e2e-eager-device-b64")}
    assert list(paired_cases(rows)) == [
        ("e2e-eager-stream-b64", "e2e-eager-device-b64", "perf/window_imgs_per_sec"),
    ]


def test_setup_metrics_in_benchmark_json(monkeypatch, tmp_path):
    result = tmp_path / "case.json"
    monkeypatch.setenv("SOFTWHERE_BENCHMARK_RESULT", str(result))
    metrics = {"input/setup_s": 1.25, "input/setup_and_loop_s": 3.75}
    with mini.XProfCapture("cpu", "mini", 1, enabled=False) as profiler:
        profiler.log_to_wandb(None, extra_metrics=metrics)
    payload = json.loads(result.read_text())
    assert payload["input/setup_s"] == 1.25
    assert payload["input/setup_and_loop_s"] == 3.75
