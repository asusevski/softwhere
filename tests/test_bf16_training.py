"""Stage 2 training payloads, portable resume boundaries and frozen transfer."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from image_transport import ImageTransport
from stage2_data import make_loaders, training_batch_bytes
import stage2_train as train
from stage2_transfer import Stage2Transfer, _source
from test_ablation_features import weights  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_model import model  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401


def test_transport_cli_and_payload():
    base = ["--arm", "fixed", "--output", "out"]
    args = train.parse_args(base)
    assert args.transport is args.resume_output is None
    assert not args.native_nms and not args.compile
    with pytest.raises(SystemExit):
        train.parse_args([*base, "--transport", "uint8"])
    with pytest.raises(ValueError, match="transport"):
        training_batch_bytes("uint8", 16)
    assert training_batch_bytes("fp32", 16) == 51_518_208
    assert training_batch_bytes("bf16", 16) == 25_759_104


@pytest.mark.parametrize("workers", [0, 1])
def test_only_train_loader_rounds_normalized_crops(root, workers):
    kwargs = dict(rank=0, world_size=1, batch_size=3, seed=43)
    fp, val, info = make_loaders(root, workers=0, **kwargs)
    bf, control, other = make_loaders(root, workers=workers, transport="bf16", **kwargs)
    assert info == other and list(fp.sampler) == list(bf.sampler)
    for (images, labels), (rounded, targets) in zip(fp, bf, strict=True):
        assert rounded.is_contiguous() and rounded.dtype == torch.bfloat16
        assert rounded.nbytes * 2 == images.nbytes == training_batch_bytes("fp32", 3)
        assert torch.equal(rounded, images.bfloat16()) and torch.equal(labels, targets)
        assert not torch.equal(images, rounded.float())
    for original, actual in zip(val, control, strict=True):
        assert actual[0].dtype == torch.float32
        torch.testing.assert_close(original, actual, rtol=0, atol=0)


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_bf16_step_matches_widened_input_with_host_nms(model, weight):
    ctx = _ctx()
    x = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(42)).bfloat16()
    y = torch.tensor([1, 7])
    data = TensorDataset(x, y)
    loader = DataLoader(data, batch_size=2, sampler=DistributedSampler(data, 1, 0, shuffle=False))
    assert not model.native_nms
    selections = []
    model.extractor.register_forward_pre_hook(lambda _, args: selections.append((args[0], args[2])))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    logits, kl = model.train()(x.float(), 37)
    ce = F.cross_entropy(logits, y)
    (ce if not weight else ce + kl).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    with train.XProfCapture(ctx.device, "payload", total_steps=1, enabled=False) as profile:
        row = train.train_epoch(model, loader, 0, 37, optimizer, train.make_grad_scaler(ctx.device),
                                ctx, None, train.StepPerfTracker(ctx.device), profile,
                                map_weight=weight, transport=ImageTransport("bf16", ctx.device))
    torch.testing.assert_close(selections[0], selections[1], rtol=0, atol=0)
    assert [row[k] for k in ("ce", "kl", "grad_norm")] == [ce.item(), kl.item(), norm.item()]
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.grad, grads[name])
    assert sum(p.grad.abs().sum() for p in model.head.parameters()) > 0
    assert all(p.grad is None for p in model.selector.parameters())


@pytest.fixture
def run_job(weights, root, split, tmp_path, monkeypatch):
    checkpoint, head, _ = weights
    base = ["--arm", "progressive", "--checkpoint", str(checkpoint), "--head", str(head),
            "--root", str(root), "--ade-root", str(split), "--workers", "0", "--batch-size", "3"]
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    monkeypatch.setattr(train, "init_wandb_run", lambda **kw: nullcontext(None))
    monkeypatch.setattr(train.XProfCapture, "log_to_wandb", lambda *a, **kw: None)

    def run(label, *flags):
        folder = tmp_path / label
        args = train.parse_args([*base, "--output", str(folder), *flags])
        train.train_stage2(args, _ctx())
        return json.loads((folder / "metrics.json").read_bytes()), train.load_state_dict_cpu(folder / "weights.pt")

    return run


def test_pairing_checks_all_ranks_and_preserves_rng():
    model = torch.nn.Linear(3, 2)
    sampler = DistributedSampler(range(43), num_replicas=4, rank=0, seed=42)
    sampler.set_epoch(9)
    rng = torch.get_rng_state()
    first = train._pairing(model, sampler, range(3))
    assert len(set(first["epoch_order_sha256"])) == 3
    assert sampler.epoch == 9 and sampler.rank == 0 and torch.equal(rng, torch.get_rng_state())
    sampler.rank = 2
    assert train._pairing(model, sampler, range(3)) == first
    sampler.seed = 43
    model.weight.detach().add_(1)
    changed = train._pairing(model, sampler, range(3))
    assert all(first[key] != changed[key] for key in first)


def test_legacy_fp32_resume_and_explicit_transport_match(run_job, tmp_path):
    old, expected = run_job("legacy")
    assert {"transport", "batch_bytes"}.isdisjoint(old["config"])
    resume = ["--resume", str(tmp_path / "legacy" / "resume.pt")]
    for i, options in enumerate(([], ["--final-grid", "37"])):
        current, actual = run_job(f"fp{i}", *resume, *options, "--transport", "fp32")
        assert current["config"]["transport"] == "fp32"
        assert current["config"]["batch_bytes"] == training_batch_bytes("fp32", 3)
        assert current["val_hits"] == old["val_hits"] and current["ade"] == old["ade"]
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        with pytest.raises(ValueError, match="identical"):
            run_job(f"invalid{i}", *resume, *options, "--transport", "bf16")


def test_boot_checkpoint_profile_and_transfer_provenance(run_job, weights, tmp_path, monkeypatch):
    checkpoint, initial, device = weights
    scratch = tmp_path / "boot" / "resume.pt"
    folder = tmp_path / "bf"
    calls = []
    copy = ImageTransport.copy

    def observe(self, images):
        calls.append((self.mode, images.dtype, images.nbytes))
        return copy(self, images)

    monkeypatch.setattr(ImageTransport, "copy", observe)
    flags = ["--seed", "43", "--transport", "bf16", "--batch-size", "1"]
    report, final = run_job("bf", *flags, "--resume-output", str(scratch), "--profile-after-training")
    cfg = report["config"]
    size = training_batch_bytes("bf16", 1)
    assert cfg["transport"] == "bf16" and cfg["batch_bytes"] == size
    assert calls == [("bf16", torch.bfloat16, size)] * (1 + 3 * 9 + 8)  # verify, train, profile
    assert "resume_output" not in cfg and not (folder / "resume.pt").exists()
    boundary = train.load_state_dict_cpu(scratch)
    assert boundary["history"] == report["history"][:2] and boundary["config"] == cfg
    assert cfg["head_sha256"] == train.fingerprint(initial)
    assert report["checkpoint_sha256"] == train.fingerprint(folder / "weights.pt")
    resumed, restored = run_job("resumed", *flags, "--resume", str(scratch))
    assert resumed["first_epoch"] == 2 and resumed["ade"] == report["ade"]
    torch.testing.assert_close(final, restored, rtol=0, atol=0)
    with pytest.raises(ValueError, match="identical"):
        run_job("wrong", "--seed", "43", "--batch-size", "1", "--resume", str(scratch))

    transfer = Stage2Transfer(checkpoint, {"bf": folder}, device, (2,))
    info = transfer.provenance["bf"]
    assert info["transport"] == "bf16" and info["batch_bytes"] == size
    assert info["weights_sha256"] == report["checkpoint_sha256"]
    torch.testing.assert_close(transfer.heads[0].state_dict(), final["head"], rtol=0, atol=0)
    for bad in (dict(batch_bytes=size * 2), dict(transport="fp32"), dict(transport=None)):
        invalid = dict(report, config=dict(cfg, **bad))
        (folder / "metrics.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="transport"):
            _source(folder, cfg["checkpoint_sha256"])
    (folder / "metrics.json").write_text(json.dumps(report))
    (folder / "weights.pt").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="SHA-256"):
        _source(folder, cfg["checkpoint_sha256"])


def test_resume_output_never_claims_another_runs_path(tmp_path):
    path = tmp_path / "scratch" / "resume.pt"
    args = SimpleNamespace(output=tmp_path / "out", resume_output=path)
    assert train._resume_path(args) == path
    previous = train._publish_checkpoint({"epoch": 1}, path)
    with pytest.raises(FileExistsError):
        train._publish_checkpoint({"epoch": 1}, path)
    with pytest.raises(FileExistsError):
        train._resume_path(args)
    previous = train._publish_checkpoint({"epoch": 2}, path, previous=previous)
    assert train.load_state_dict_cpu(path) == {"epoch": 2}
    path.write_bytes(b"another run")
    with pytest.raises(FileExistsError):
        train._publish_checkpoint({"epoch": 3}, path, previous=previous)
    assert path.read_bytes() == b"another run"
    link = tmp_path / "dangling"
    link.symlink_to(tmp_path / "missing")
    args.resume_output = link
    with pytest.raises(FileExistsError):
        train._resume_path(args)
    assert link.is_symlink()
    for name in ("metrics.json", "weights.pt"):
        args.resume_output = args.output / name
        with pytest.raises(ValueError, match="conflicts"):
            train._resume_path(args)


def test_failed_checkpoint_write_preserves_previous_epoch(tmp_path, monkeypatch):
    path = tmp_path / "resume.pt"
    previous = train._publish_checkpoint({"epoch": 1}, path)

    def fail(state, staged):
        staged.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(train, "save_checkpoint_cpu", fail)
    with pytest.raises(OSError, match="disk full"):
        train._publish_checkpoint({"epoch": 2}, path, previous=previous)
    assert list(tmp_path.iterdir()) == [path]
    assert train.load_state_dict_cpu(path) == {"epoch": 1}
