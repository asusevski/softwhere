"""Offline PR41 orchestration and tensor fixtures. No model training or services."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import imagenet_perf as perf


def _spec(root, **overrides):
    spec = dict(mode="smoke", phase="dense", seed=42, variant="scheduled", images=79, batch=16,
                warmup=0, offset=0, lr=5e-5, weight_decay=.01, pair=0, arm="trial", name="smoke")
    spec.update({key: str(root / key) for key in ("weights", "output", "data", "manifest")})
    return {**spec, **overrides}


CPU = SimpleNamespace(device=torch.device("cpu"), rank=0, world_size=4, is_main=True)


def test_reject_cpu_and_invalid_trials(tmp_path):
    spec = _spec(tmp_path)
    with pytest.raises(RuntimeError, match="four-rank"):
        perf.execute(spec, SimpleNamespace(backend="gloo"))
    assert perf._validate(spec) == {"scheduled"}
    flags = ["compile", "defer", "bf16"]
    assert perf._validate(dict(spec, variant="combined", features=flags)) == set(flags)
    for change in (dict(variant="unknown"), dict(variant="pack"), dict(images=0), dict(offset=-1),
                   dict(mode="verify", lr=float("nan")), dict(mode="tune", weight_decay=-.01),
                   dict(mode="profile"), dict(mode="restore", recovery=spec["output"]),
                   dict(variant="combined", features=["compile", "compile-step"])):
        with pytest.raises(ValueError):
            perf._validate(dict(spec, **change))


@pytest.mark.parametrize("size", [1, 15, 64, 79, 128, 1921])
def test_shard_exactly_once_including_zero_ranks(size):
    schedule = np.stack([perf._slots(size, 16, r) for r in range(4)], 1)
    assert schedule.shape[1:] == (4, 16)
    np.testing.assert_array_equal(schedule[schedule >= 0], np.arange(size))
    if size == 79:
        assert (schedule >= 0).sum(2).tolist() == [[16] * 4, [15, 0, 0, 0]]


def test_window_validity_and_transport(monkeypatch, tmp_path):
    ids = np.array([50001, 999999, 1, 42, 10, 15])
    monkeypatch.setattr(perf, "rows_for", lambda manifest, split: ids)
    spec = _spec(tmp_path, offset=1, images=3)
    rows = perf._rows(spec, "train")
    assert rows.tolist() == [999999, 1, 42]
    np.testing.assert_array_equal(perf._rows(spec, "tune"), ids)
    with pytest.raises(ValueError):
        perf._rows(dict(spec, offset=4), "train")
    data = {int(i): (torch.tensor([1.0135]), 12, int(i)) for i in rows}
    subset = perf._Subset(data, rows, bf16=True)
    positions = perf._slots(3, 4, 0)[0]
    batch = torch.utils.data.default_collate([subset[int(i)] for i in positions])
    host = perf._fetch(iter([batch]), rows, positions)
    images, _, valid = perf._ship(host, CPU.device, None)
    assert host[0].dtype == torch.bfloat16 and images.dtype == torch.float32
    assert torch.equal(images, host[0].float()) and valid.tolist() == [True] * 3 + [False]
    with pytest.raises(ValueError, match="scheduled rows"):
        perf._fetch(iter([batch]), rows[::-1], positions)
    batch[-1][-1] = True
    with pytest.raises(ValueError, match="scheduled rows"):
        perf._fetch(iter([batch]), rows, positions)


@pytest.mark.parametrize("mode", ["verify", "tune"])
def test_compressed_schedule_separates_offset_from_lr(tmp_path, mode):
    spec = _spec(tmp_path, mode=mode, lr=3e-5, weight_decay=.03, images=1280, offset=7000)
    plans = [perf._plan(spec, i, 0) for i in range(20)]
    assert [p["lr_extractor"] for p in plans[:2]] == [1.5e-5, 3e-5]
    assert plans[-1]["lr_extractor"] == 1e-6
    assert all(p["lr_selector"] == 0 and p["weight_decay"] == .03 for p in plans)
    assert perf._plan(dict(spec, mode="confirm"), 10, 0) == perf.objective.schedule(10)
    with pytest.raises(ValueError, match="phase boundary"):
        perf._plan(spec, 1, perf._START["grpo6"] - 1)


@pytest.mark.parametrize("phase", ["grpo6", "grpo18", "grpo37"])
def test_runner_preserves_eight_pr40_draws_and_schedule(monkeypatch, tmp_path, phase):
    spec = _spec(tmp_path, phase=phase)
    start = perf._START[phase]
    plans, samples = [], []
    monkeypatch.setattr(perf.objective, "_configure", lambda model, opts, plan: plans.append(plan))
    monkeypatch.setattr(perf.grpo, "step", lambda *args, **kw: samples.append((args[5], args[6], kw)))
    batch = (torch.empty(16, 0), None, None)
    for features in (set(), {"scheduled", "pack"}):
        perf._runner(None, None, spec, features, CPU, start)(batch, 1, 15)
    assert plans[0] == plans[1] == perf.objective.schedule(start + 1)
    assert samples[0][1:] == samples[1][1:] and samples[0][1] == .2
    assert samples[0][0].shape[:2] == (16, 8)
    assert torch.equal(samples[0][0], samples[1][0])


@pytest.mark.parametrize("empty", [True, False])
def test_device_pack_exact_host_parity_global_capacity_and_nonempty_padding(monkeypatch, empty):
    keep = torch.zeros(3, 8, 1369, dtype=torch.bool)
    for i, count in enumerate([1, 256, 257, 512, 513, 1369, 2, 23]):
        keep[0, i, -count:] = True
    keep[1, :, ::100] = True
    keep[-1] = True
    valid = torch.tensor([not empty, not empty, False])
    remote = torch.zeros(4, 9)
    remote[2] = torch.tensor([1, 23, 17, 1, 9, 500, 1369, 512, 513])
    for module in (perf.grpo, perf):
        monkeypatch.setattr(module, "all_reduce_sum", lambda x: x + remote)
    expected = perf.grpo._pack(keep, valid, CPU)
    actual = perf._device_pack(keep, valid, CPU)
    assert expected[2:] == actual[2:] and actual[-1] == (1 if empty else 3)
    assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])
    assert actual[1][:, -1].sum().item() == 8


def test_device_pack_scoped_and_empty_global_batch():
    before = perf.grpo._pack
    with pytest.raises(ValueError, match="Empty global"):
        with perf._kernels(None, {"pack"}, CPU, {}):
            assert perf.grpo._pack is perf._device_pack
            perf.grpo._pack(torch.zeros(2, 8, 1369, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), CPU)
    assert perf.grpo._pack is before


def test_wall_rate_is_global_over_slowest_rank(monkeypatch):
    ranks = torch.tensor([[.2, 1., 31], [.4, 2., 16], [.6, 4., 16], [.3, 3., 16]])
    monkeypatch.setattr(perf, "all_reduce_sum", lambda _: ranks)
    row = perf._timing(CPU, dict(update=.2, seconds=1.), 31, 79)
    assert row["seconds"] == 4 and row["ips"] == 79 / 4
    assert row["timings"]["rank0_ips"] == 31 and row["timings"]["rank2_ips"] == 4
    assert row["timings"]["update"] == pytest.approx(.6)
    with pytest.raises(ValueError, match="image count"):
        perf._timing(CPU, dict(update=.2, seconds=1.), 31, 80)


@pytest.mark.parametrize("defer", [False, True])
def test_measure_valid_weighting_and_deferred_logging(monkeypatch, tmp_path, defer):
    history, calls = [], []
    tracker = SimpleNamespace(step=lambda i: nullcontext(), log=lambda i, row: history.append((i, row)))
    monkeypatch.setattr(perf.dist, "barrier", lambda: None)
    monkeypatch.setattr(perf, "collectively", lambda ctx, fn: fn())
    monkeypatch.setattr(perf, "_batches", lambda *args: iter([None, None]))
    monkeypatch.setattr(perf, "_timing", lambda *args: {})
    monkeypatch.setattr(perf, "all_reduce_sum", lambda values: calls.append(values.shape) or values)

    def stats(batch, i, count):
        assert not history
        return dict(loss=torch.tensor(count * (1 + i)), extractor_norm=torch.tensor(2 * count))

    row = perf._measure(_spec(tmp_path), [], perf._slots(79, 16, 0), stats, CPU, None,
                        {"defer"} if defer else set(), tracker)
    assert row.pop("started_unix") > 0
    assert row == {"loss": 94 / 79, "extractor_norm": 2.}
    assert calls == ([(2, 2)] if defer else [(2,), (2,)])
    assert [r["valid"] for _, r in history] == [64, 15]
    assert [r["train/loss"] for _, r in history] == [1., 2.]
    with pytest.raises(FloatingPointError):
        perf._totals(torch.tensor(float("nan")))


def test_deferred_batches_are_bounded_even_on_long_trials(monkeypatch, tmp_path):
    shapes = []
    tracker = SimpleNamespace(step=lambda i: nullcontext(), log=lambda i, row: None)
    monkeypatch.setattr(perf.dist, "barrier", lambda: None)
    monkeypatch.setattr(perf, "collectively", lambda ctx, fn: fn())
    monkeypatch.setattr(perf, "_batches", lambda *args: iter([None] * 35))
    monkeypatch.setattr(perf, "_timing", lambda *args: {})
    monkeypatch.setattr(perf, "all_reduce_sum", lambda values: shapes.append(tuple(values.shape)) or values)
    spec = _spec(tmp_path, images=64 * 34 + 1)
    row = perf._measure(spec, [], perf._slots(spec["images"], 16, 0),
                        lambda b, i, n: dict(loss=torch.tensor(n)), CPU, None, {"defer"}, tracker)
    assert row["loss"] == 1 and shapes == [(32, 1), (3, 1)]


@pytest.mark.parametrize(("mode", "split"), [("tune", "tune"), ("verify", "confirm")])
def test_private_predictions_use_global_ids_and_stable_ties(monkeypatch, tmp_path, mode, split):
    spec = _spec(tmp_path, mode=mode, output=str(tmp_path))
    rows = np.array([120001, 120000, 1000000], dtype=np.int64)
    logits = torch.zeros(3, 1000)
    logits[1, 19] = 4
    data = {int(row): (logits[i], label, int(row)) for i, (row, label) in enumerate(zip(rows, [0, 19, 6]))}
    dataset = perf._Subset(data, rows, False)
    slots = perf._slots(len(dataset), 8, 0)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=slots.tolist())

    def held_out(config, name, ctx, features):
        assert name == split and not features
        return loader, slots

    monkeypatch.setattr(perf, "_loader", held_out)
    model = SimpleNamespace(eval=lambda: None, selector_prefix=lambda x: None,
                            dense_cls=lambda x, prefix: x, extractor=SimpleNamespace(head=lambda x: x))
    stats = perf._evaluate(spec, model, np.array([11, 12]), CPU)
    assert stats["top1_pct"] == stats["top5_pct"] == pytest.approx(200 / 3)
    assert (tmp_path / "predictions.npz").stat().st_mode & 0o077 == 0
    with np.load(tmp_path / "predictions.npz", allow_pickle=False) as saved:
        assert set(saved.files) == {"rows", "correct", "ce"}
        np.testing.assert_array_equal(saved["rows"], rows)
        assert saved["correct"].tolist() == [True, True, False]
        assert stats["ce"] == pytest.approx(saved["ce"].mean(dtype=np.float64))
    with pytest.raises(ValueError, match="overlap"):
        perf._evaluate(spec, model, rows, CPU)


def test_digest_covers_optimizer_and_rejects_nonfinite_state():
    model = SimpleNamespace(state_dict=lambda: {"weight": torch.tensor([1.])})
    state = {0: {"step": torch.tensor(7.)}}
    opt = SimpleNamespace(state_dict=lambda: state)
    ctx = SimpleNamespace(world_size=1)
    first = perf._digest(model, [opt], ctx)
    assert len(first) == 64 and first == perf._digest(model, [opt], ctx)
    state[0]["step"].add_(1)
    assert perf._digest(model, [opt], ctx) != first
    state[0]["step"].fill_(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        perf._digest(model, [opt], ctx)


@pytest.mark.parametrize("mode", ["smoke", "tune", "restore"])
def test_trial_reset_and_separate_probe(monkeypatch, tmp_path, mode):
    # A counter stands in for updates. No accelerator, training, or actual Tracker.
    spec = _spec(tmp_path, mode=mode, warmup=3, recovery=str(tmp_path / "recovery"))
    ctx = SimpleNamespace(device=SimpleNamespace(type="tpu"), world_size=4, backend="tpu_dist")
    events = []
    model = SimpleNamespace(value=0, to=lambda device: None, zero_grad=lambda **kw: None)
    model.load_state_dict = lambda state, strict: setattr(model, "value", state)
    opts = (SimpleNamespace(state={}), SimpleNamespace(state={}))
    start = 100 if mode == "restore" else 0

    def load(*args):
        events.append("restore")
        model.value = start
        return start

    def outside(spec, loader, slots, run, ctx, stream, steps):
        events.append(("extra", steps, run))
        model.value += steps
        opts[1].state["counter"] = 9

    def measure(*args):
        assert model.value == start and not opts[1].state
        events.append("measurement")
        model.value += 2
        return dict(ips=10., loss=1., seconds=7.9, timings={})

    def probe(callback):
        events.append("probe")
        callback(0)

    def score(*args):
        events.append("heldout")
        return dict(top1_pct=0., top5_pct=0., ce=1.)

    tracker = SimpleNamespace(start=lambda: events.append("start"), probe=probe, finish=lambda result: result)
    loader = SimpleNamespace(dataset=SimpleNamespace(rows=np.arange(79)))
    for name, fn in dict(get_amp_dtype=lambda d: torch.bfloat16, collectively=lambda ctx, fn: fn(),
                         _prepare=lambda *a: {}, seed_all=lambda *a: None, Tracker41=lambda *a: tracker,
                         _loader=lambda *a: (loader, [0, 1]), cpu_state_dict=lambda m: m.value,
                         _runner=lambda m, o, s, flags, *a: bool(flags), synchronize=lambda d: None,
                         _outside_timer=outside, _measure=measure, restore=load, _evaluate=score,
                         _digest=lambda m, *a: str(m.value)).items():
        monkeypatch.setattr(perf, name, fn)
    monkeypatch.setattr(perf.objective, "build_model", lambda path: model)
    monkeypatch.setattr(perf.objective, "make_optimizers", lambda m: opts)
    result = perf.execute(spec, ctx)
    assert result["status"] == "ok" and result["digest"] == str(start + 2)
    assert events[-2:] == ["probe", ("extra", 1, True)] and model.value == start + 3
    assert events.index(("extra", 3, True)) < events.index("start") < events.index("measurement")
    if mode == "tune":
        assert events[-3] == "heldout" and result["ce"] == 1
    else:
        assert events[-3] == ("extra", 2, False) and result["replay_verified"] == 1
    if mode == "restore":
        assert events.count("restore") == 3 and result["start_update"] == start


@pytest.mark.parametrize("active", [0, 1, 2])
def test_scheduled_dense_passes_global_denominator_and_masks_local_ce(monkeypatch, active):
    logits = torch.tensor([[1., 0.], [-1., 1.]])
    valid = torch.arange(2) < active
    labels = torch.tensor([0, 1]).masked_fill(~valid, -1)
    model = SimpleNamespace(selector_prefix=lambda x: None, dense_cls=lambda x, prefix: x,
                            extractor=SimpleNamespace(head=lambda x: x))
    opts = [SimpleNamespace(zero_grad=lambda **kwargs: None) for _ in range(2)]

    def check(ext, optimizer, ce, mask, total):
        assert optimizer is opts[1] and total == 15 and torch.equal(mask, valid)
        assert torch.isfinite(ce).all()
        return torch.tensor(3.)

    monkeypatch.setattr(perf.grpo, "_step_extractor", check)
    stats = perf._scheduled_dense(model, opts, logits, labels, valid, CPU, 15)
    expected = -logits.log_softmax(1).diag()[:active].sum()
    torch.testing.assert_close(stats["loss"], expected)
    assert stats["keep"] == active * 1369 and stats["extractor_norm"] == active * 3
    assert stats["selector_norm"] == 0


def test_compiled_forwards_reused_for_probe_and_eager_eval_restored(monkeypatch):
    names = ("selector_prefix", "dense_cls", "select_with_grad", "extract_cls")
    model = SimpleNamespace(**{k: object() for k in names})
    originals = vars(model).copy()
    cache, calls = {}, []

    def compile_stub(fn, device, enabled, **options):
        assert enabled and options == {"fullgraph": True, "dynamic": False}
        calls.append(fn)
        return object()

    monkeypatch.setattr(perf, "maybe_compile", compile_stub)
    for _ in range(2):
        with perf._kernels(model, {"compile"}, CPU, cache):
            assert vars(model) == cache and vars(model) != originals
        assert vars(model) == originals
    assert len(calls) == 4


def test_no_stream_support_skips_prefetch(monkeypatch):
    def unavailable(*args):
        raise NotImplementedError

    monkeypatch.setattr(perf, "all_reduce_sum", lambda count: count + 3)
    monkeypatch.setattr(perf.torch, "accelerator", SimpleNamespace(current_stream=unavailable))
    assert perf._stream(CPU) is None
