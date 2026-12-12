"""Unit and compatibility tests for SoftWhere's TorchTPU / CUDA / CPU layer."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LOOKWHERE_DIR = REPO_ROOT / "lookwhere"
OTL_DIR = REPO_ROOT / "Open-TokenLearner"

for p in (REPO_ROOT, LOOKWHERE_DIR, OTL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import softwhere_config  # noqa: E402
import device_utils as lw_dev  # noqa: E402
from modeling import TokenLearnerSelectorHead  # noqa: E402
from tokenlearner import device as otl_dev  # noqa: E402
from tokenlearner import TokenLearnerViT  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Central config switch (softwhere_config.py) & experiment_env.sh parsing
# ---------------------------------------------------------------------------


def test_default_config_backend_is_tpu():
    assert softwhere_config.ACCELERATOR_BACKEND == "tpu"
    assert softwhere_config.AMP_DTYPE_BY_BACKEND["tpu"] == "bfloat16"
    assert softwhere_config.AMP_DTYPE_BY_BACKEND["cuda"] == "bfloat16"
    assert softwhere_config.AMP_DTYPE_BY_BACKEND["cpu"] == "float32"


def test_config_backend_precedence(monkeypatch):
    monkeypatch.delenv("SOFTWHERE_BACKEND", raising=False)
    monkeypatch.delenv("BACKEND", raising=False)
    assert softwhere_config.get_configured_backend() == "tpu"

    monkeypatch.setenv("BACKEND", "cpu")
    assert softwhere_config.get_configured_backend() == "cpu"

    monkeypatch.setenv("SOFTWHERE_BACKEND", "cuda")
    assert softwhere_config.get_configured_backend() == "cuda"

    assert softwhere_config.get_configured_backend("auto") == "auto"

    with pytest.raises(ValueError, match="Unsupported accelerator backend"):
        softwhere_config.get_configured_backend("rocm")


def test_experiment_env_reads_softwhere_config_backend():
    res = subprocess.run(
        ["bash", str(REPO_ROOT / "experiment_env.sh"), "print-backend"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert res.stdout.strip() == "tpu"

    res_override = subprocess.run(
        ["bash", str(REPO_ROOT / "experiment_env.sh"), "print-backend"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "SOFTWHERE_BACKEND": "cuda"},
    )
    assert res_override.stdout.strip() == "cuda"


# ---------------------------------------------------------------------------
# 2. Device resolution, strict failure on missing hardware, AMP & GradScaler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mod", [lw_dev, otl_dev])
def test_resolve_device_cpu_and_explicit_failures(mod, monkeypatch):
    monkeypatch.delenv("SOFTWHERE_DEVICE", raising=False)
    monkeypatch.delenv("SOFTWHERE_BACKEND", raising=False)
    monkeypatch.delenv("BACKEND", raising=False)

    assert mod.resolve_device("cpu") == torch.device("cpu")

    monkeypatch.setenv("SOFTWHERE_BACKEND", "cpu")
    assert mod.resolve_device() == torch.device("cpu")

    # Explicitly requesting TPU on a non-TPU host must fail loudly with guidance.
    monkeypatch.setattr(mod, "tpu_is_available", lambda: False)
    with pytest.raises(RuntimeError, match="softwhere_config.py"):
        mod.resolve_device("tpu")

    # Explicitly requesting CUDA when unavailable must fail loudly with guidance.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="softwhere_config.py"):
        mod.resolve_device("cuda")

    # Auto mode gracefully falls back to CPU when neither TPU nor CUDA is available.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    assert mod.resolve_device("auto") == torch.device("cpu")


@pytest.mark.parametrize("mod", [lw_dev, otl_dev])
def test_resolve_device_mocked_tpu(mod, monkeypatch):
    monkeypatch.delenv("SOFTWHERE_DEVICE", raising=False)
    monkeypatch.delenv("SOFTWHERE_BACKEND", raising=False)
    monkeypatch.delenv("BACKEND", raising=False)
    monkeypatch.setattr(mod, "tpu_is_available", lambda: True)

    class FakeTPUDevice:
        type = "tpu"

        def __eq__(self, other):
            return getattr(other, "type", None) == "tpu"

    fake_tpu = FakeTPUDevice()
    real_device = torch.device
    monkeypatch.setattr(
        mod.torch,
        "device",
        lambda x: fake_tpu if str(x).startswith("tpu") else real_device(x),
    )
    assert mod.resolve_device("tpu") == fake_tpu
    assert mod.resolve_device("auto") == fake_tpu


@pytest.mark.parametrize("mod", [lw_dev, otl_dev])
def test_amp_and_grad_scaler_semantics(mod, monkeypatch):
    # CPU autocast is a no-op nullcontext and scaler is disabled.
    ctx_cpu = mod.amp_autocast("cpu")
    assert isinstance(ctx_cpu, contextlib.nullcontext)
    assert not mod.make_grad_scaler("cpu", enabled=True).is_enabled()

    # CUDA bf16 disables GradScaler; CUDA fp16 enables GradScaler.
    assert not mod.make_grad_scaler("cuda", enabled=True, dtype=torch.bfloat16).is_enabled()
    fp16_scaler = mod.make_grad_scaler("cuda", enabled=True, dtype=torch.float16)
    assert isinstance(fp16_scaler, torch.amp.GradScaler)

    # TPU bf16 always uses disabled no-op GradScaler.
    class FakeTPUDevice:
        type = "tpu"

    monkeypatch.setattr(mod.torch, "device", lambda x: FakeTPUDevice() if x == "tpu" else torch.device(x))
    tpu_scaler = mod.make_grad_scaler("tpu", enabled=True, dtype=torch.bfloat16)
    assert not tpu_scaler.is_enabled()
    tpu_scaler_fp16 = mod.make_grad_scaler("tpu", enabled=True, dtype=torch.float16)
    assert not tpu_scaler_fp16.is_enabled()


# ---------------------------------------------------------------------------
# 3. CPU-portable checkpointing & RNG seeding
# ---------------------------------------------------------------------------


def test_portable_cpu_checkpoint_roundtrip(tmp_path):
    head = TokenLearnerSelectorHead(
        dim=32, num_tokens=4, variant="v10", agg="max", sr_mode="conv", sr_ratio=4
    )
    ckpt_path = tmp_path / "head.pt"
    lw_dev.save_checkpoint_cpu(lw_dev.cpu_state_dict(head), ckpt_path)
    loaded = lw_dev.load_state_dict_cpu(ckpt_path)

    assert set(loaded.keys()) == set(head.state_dict().keys())
    for k, v in loaded.items():
        assert v.device.type == "cpu"
        assert torch.equal(v, head.state_dict()[k].cpu())


def test_seed_all_determinism_on_cpu():
    lw_dev.seed_all(123, device="cpu")
    a = torch.randn(8)
    lw_dev.seed_all(123, device="cpu")
    b = torch.randn(8)
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# 4. SoftWhere TokenLearnerSelectorHead & Open-TokenLearner model smoke tests
# ---------------------------------------------------------------------------


def test_tokenlearner_selector_head_forward_backward():
    lw_dev.seed_all(7, device="cpu")
    head = TokenLearnerSelectorHead(
        dim=32, num_tokens=4, variant="v10", agg="max", sr_mode="conv", sr_ratio=4
    )
    x = torch.randn(2, 121, 32, requires_grad=True)  # 11x11 low-res grid -> 44x44 high-res
    with lw_dev.amp_autocast("cpu"):
        scores = head(x)
        loss = scores.pow(2).mean()
    loss.backward()

    assert scores.shape == (2, 1, 44, 44)
    assert head._last_attn is not None and head._last_attn.shape == (2, 4, 11, 11)
    assert head._last_attn_sr is not None and head._last_attn_sr.shape == (2, 4, 44, 44)
    assert torch.isfinite(loss).item()
    assert x.grad is not None and torch.isfinite(x.grad).all().item()
    for p in head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all().item()


def test_straight_through_gate_gradient_flow():
    lw_dev.seed_all(11, device="cpu")
    head = TokenLearnerSelectorHead(
        dim=32, num_tokens=4, variant="v10", agg="max", sr_mode="conv", sr_ratio=4
    )
    x = torch.randn(2, 121, 32)
    selector_map = head(x).flatten(1)  # (B, 1936)
    gate_soft = torch.sigmoid(selector_map)
    idx = torch.topk(selector_map, k=16, sorted=True).indices
    gate_hard = torch.zeros_like(selector_map).scatter_(1, idx, 1.0)
    gate_st = gate_hard + (gate_soft - gate_soft.detach())
    keep_gate = torch.gather(gate_st, 1, idx).unsqueeze(-1)
    # Forward values equal hard 1.0 on selected patches; backward reaches head params.
    assert torch.allclose(keep_gate, torch.ones_like(keep_gate))
    patch_feats = torch.randn(2, 16, 8)
    loss = (patch_feats * keep_gate).pow(2).mean()
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in head.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_open_tokenlearner_vit_forward_backward():
    otl_dev.seed_all(7, device="cpu")
    model = TokenLearnerViT(
        img_size=64,
        patch_size=16,
        num_classes=10,
        embed_dim=64,
        depth=2,
        num_heads=4,
        mlp_dim=128,
        tokenlearner_loc=1,
        num_tokens=4,
        use_v11=True,
        use_fuser=True,
    )
    images = torch.randn(2, 3, 64, 64)
    labels = torch.tensor([1, 5])
    with otl_dev.amp_autocast("cpu", enabled=False):
        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()

    assert logits.shape == (2, 10)
    assert torch.isfinite(loss).item()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 5. TPU provisioning & monitoring script dry-run checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_args,expected_snippets",
    [
        (
            ["tpu/create_disk.sh", "--dry-run", "--name", "test-disk", "--zone", "europe-west4-a"],
            ["gcloud", "compute", "disks", "create", "test-disk", "--type=hyperdisk-balanced"],
        ),
        (
            ["tpu/create_spot.sh", "--dry-run", "--name", "test-spot", "--machine-type", "ct6e-standard-1t"],
            [
                "gcloud",
                "compute",
                "instances",
                "create",
                "test-spot",
                "--provisioning-model=SPOT",
                "--boot-disk-size=100GB",
            ],
        ),
        (
            [
                "tpu/create_flex_start.sh",
                "--dry-run",
                "--name",
                "test-flex",
                "--max-run-duration",
                "72h",
            ],
            [
                "gcloud",
                "compute",
                "instances",
                "create",
                "test-flex",
                "--provisioning-model=FLEX_START",
                "--max-run-duration=72h",
            ],
        ),
        (
            [
                "tpu/create_flex_start.sh",
                "--dry-run",
                "--name",
                "test-mig",
                "--multi-host",
                "4x4",
                "--max-run-duration",
                "72h",
            ],
            [
                "instance-templates",
                "workload-policy",
                "--accelerator-topology=4x4",
                "instance-groups",
                "--size=4",
                "--target-size-policy-mode=bulk",
            ],
        ),
        (
            ["tpu/watch_tpu_top.sh", "--dry-run", "--name", "test-spot", "--zone", "europe-west4-a"],
            ["gcloud", "compute", "ssh", "test-spot", "--zone=europe-west4-a", "tpu-top"],
        ),
        (
            ["tpu/attach_tmux.sh", "--dry-run", "--name", "test-spot", "--zone", "europe-west4-a"],
            ["gcloud", "compute", "ssh", "test-spot", "--zone=europe-west4-a", "tmux", "tpu-top"],
        ),
    ],
)
def test_tpu_scripts_dry_run(script_args, expected_snippets):
    res = subprocess.run(
        ["bash", *script_args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    for snippet in expected_snippets:
        assert snippet in out, f"Expected {snippet!r} in output:\n{out}"


@pytest.mark.parametrize("scope", [[], ["--multi-host", "2x4"]])
@pytest.mark.parametrize("duration", [[], ["--max-run-duration"], ["--max-run-duration", "0h"],
                                      ["--max-run-duration", "169h"], ["--max-run-duration", "abc"]])
def test_flex_start_requires_runtime_per_launch(scope, duration):
    result = subprocess.run(
        ["bash", "tpu/create_flex_start.sh", "--dry-run", *scope, *duration],
        cwd=REPO_ROOT, text=True, capture_output=True, stdin=subprocess.DEVNULL,
    )
    assert result.returncode == 2
    assert "--max-run-duration" in result.stderr
    assert not result.stdout


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="requires a POSIX terminal")
def test_flex_start_prompts_for_hours_in_terminal():
    master, slave = os.openpty()
    try:
        os.write(master, b"4\n")
        result = subprocess.run(
            ["bash", "tpu/create_flex_start.sh", "--name", "test-flex", "--dry-run"],
            cwd=REPO_ROOT, text=True, stdin=slave, capture_output=True, timeout=5, check=True,
        )
    finally:
        os.close(slave)
        os.close(master)
    assert "Maximum runtime for test-flex" in result.stderr
    assert "--max-run-duration=4h" in result.stdout
    assert "--instance-termination-action=DELETE" in result.stdout
