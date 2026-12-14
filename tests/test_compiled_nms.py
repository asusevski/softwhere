"""CPU regressions for opt-in, full-graph Stage 2 patch selection."""

from contextlib import nullcontext
from functools import wraps
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from device_utils import maybe_compile
from patch_selection import CompiledNMS, select_per_map_nms_batched as reference
import stage2_model
import stage2_probe
import stage2_recall
import stage2_train
import stage2_transport
import stage2_transition
from stage2_transfer import Stage2Transfer
from test_ablation_features import weights  # noqa: F401
from test_stage2_data import root  # noqa: F401
from test_stage2_model import model  # noqa: F401
from test_stage2_recall import _ctx, split  # noqa: F401
from test_stage2_transfer import source
import transfer_eval


@pytest.fixture
def graphs(monkeypatch):
    # Count real Dynamo captures and executions without depending on an accelerator compiler.
    captures, executions = [], []
    compile_graph = torch.compile

    def backend(graph, inputs):
        scores, = inputs
        captures.append(scores.shape)

        def execute(maps):
            assert maps.is_contiguous() and not maps.requires_grad
            assert not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
            executions.append(maps.shape)
            return graph(maps)

        return execute

    @wraps(compile_graph)
    def compile_cpu(fn, **options):
        assert options["fullgraph"] is True and options["dynamic"] is False
        assert "backend" not in options
        return compile_graph(fn, backend=backend, **options)

    monkeypatch.setattr(torch, "compile", compile_cpu)
    return captures, executions


def test_static_graph_reuse_for_teacher_and_student(graphs):
    captures, executions = graphs
    select = CompiledNMS()
    rng = torch.Generator().manual_seed(22)
    teacher = torch.randn(2, 1, 37**2, generator=rng)
    student = torch.randn(2, 37**2, 4, generator=rng).transpose(1, 2).requires_grad_()
    # Replay has one teacher and two student grids. Score values, including
    # ties, must stay runtime inputs even when every shape is specialized.
    batches = [teacher, student, student.flip(-1).contiguous(), torch.zeros_like(teacher), torch.zeros_like(student)]
    for i, scores in enumerate(batches):
        before = scores.detach().clone()
        with torch.autocast("cpu", enabled=bool(i % 2)):
            ids = select(scores, 72, 37, min_dist=2)
        assert ids.shape == (2, 72) and ids.dtype == torch.long and ids.device == scores.device
        assert torch.equal(ids, reference(scores, 72, 37, min_dist=2))
        assert torch.equal(scores, before)
    assert captures == [teacher.shape, student.shape]
    assert executions == [scores.shape for scores in batches]
    stats = select.counters()
    assert (stats["calls"], stats["specializations"], stats["cache_hits"]) == (5, 2, 3)
    assert {s["num_maps"]: s["calls"] for s in stats["signatures"]} == {1: 2, 4: 3}


def test_compiled_exhaustion_is_per_image_and_preserves_order(graphs):
    # Picking the center exhausts row 0 immediately. Row 1 can still use all
    # four corners. After exhaustion, only unused sites may enter the fill.
    maps = torch.zeros(3, 2, 9)
    maps[0, 0, 4] = 5
    maps[0, 1, [1, 7]] = 4
    maps[1, 0, [0, 4]] = 3
    maps[2].fill_(-torch.inf)
    select = CompiledNMS()
    expected = torch.tensor([
        [4, 1, 7, 0, 2, 3, 5, 6, 8],
        [0, 2, 6, 8, 4, 1, 3, 5, 7],
        [0, 2, 6, 8, 1, 3, 4, 5, 7],
    ])
    assert torch.equal(select(maps, 9, 3), expected)
    assert torch.equal(select(maps.flip(0), 9, 3), expected.flip(0))
    assert graphs == ([maps.shape], [maps.shape, maps.shape])


def test_distinct_static_signatures_and_model_local_cache(monkeypatch):
    compiled = []

    def compile_spy(fn, **options):
        compiled.append(fn)
        return fn

    monkeypatch.setattr(torch, "compile", compile_spy)
    select = CompiledNMS()
    x = torch.arange(72).reshape(2, 4, 9).float()
    x[0, 0, :3] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    cases = [(x, 5, 3, 2), (x, 5, 3, 1), (x, 2, 3, 2), (x[:1], 5, 3, 2),
             (x[:, :2], 5, 3, 2), (x.bfloat16(), 5, 3, 2), (x[..., :4], 2, 2, 2)]
    for maps, k, grid, distance in cases + cases[::-1]:
        assert torch.equal(select(maps, k, grid, distance), reference(maps, k, grid, distance))
    stats = json.loads(json.dumps(select.counters()))
    assert len(compiled) == stats["specializations"] == stats["cache_hits"] == len(cases)
    assert stats["calls"] == 2 * len(cases)
    assert all(row["calls"] == 2 for row in stats["signatures"])
    CompiledNMS()(*cases[0])
    assert len(compiled) == len(cases) + 1


def test_empty_and_invalid_inputs_do_not_compile(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: pytest.fail("unexpected compilation"))
    select = CompiledNMS()
    x = torch.zeros(2, 4, 9)
    for maps, k in ((x, 0), (x[:0], 9)):
        ids = select(maps, k, 3)
        assert ids.shape == (len(maps), k) and ids.dtype == torch.long and ids.device == maps.device
    for args in ((x[:, 0], 1, 3), (x[:, :0], 1, 3), (x, 0, 2), (x, -1, 3), (x, 10, 3), (x, 0, 3, 0)):
        with pytest.raises(ValueError):
            select(*args)
    assert select.counters() == dict(calls=0, specializations=0, cache_hits=0, signatures=[])


@pytest.mark.parametrize("lazy", [False, True])
def test_compile_errors_propagate_without_retry_or_eager_fallback(monkeypatch, lazy):
    attempts = []

    def fail(*args):
        raise RuntimeError("NMS compiler failed")

    def compiler(fn, **options):
        attempts.append(options)
        return fail if lazy else fail()

    monkeypatch.setattr(torch, "compile", compiler)
    select = CompiledNMS()
    with pytest.raises(RuntimeError, match="NMS compiler failed"):
        select(torch.zeros(2, 4, 9), 4, 3)
    assert attempts == [dict(fullgraph=True, dynamic=False)]
    assert select.counters() == dict(calls=0, specializations=0, cache_hits=0, signatures=[])


def test_compile_backend_and_options_are_local_to_the_request(monkeypatch):
    # A CPU wheel may not recognize the TPU device string. No accelerator is initialized.
    device = torch.device
    monkeypatch.setattr(torch, "device", lambda d: SimpleNamespace(type=d) if d == "tpu" else device(d))
    calls = []

    def compiler(fn, **options):
        calls.append(options)
        return fn

    monkeypatch.setattr(torch, "compile", compiler)
    fn = torch.relu
    static = dict(fullgraph=True, dynamic=False)
    assert maybe_compile(fn, "tpu", **static) is fn
    assert calls == []
    for name in ("tpu", "cpu", "cuda"):
        maybe_compile(fn, name, enable=True, **static)
    maybe_compile(fn, "tpu", enable=True)
    maybe_compile(fn, "cpu", enable=True)
    assert calls == [dict(backend="tpu", **static), static, static, {"backend": "tpu"}, {}]


@pytest.mark.parametrize("entry,required", [
    (stage2_train, ["--arm", "progressive"]),
    (stage2_transition, ["--source", "boundary"]),
    (stage2_transport, ["--source", "boundary", "--transport", "fp32", "--repeat", "1",
                        "--reference", "ref.json"]),
    (transfer_eval, ["--task", "hr", "--stage2-source", "f42=boundary"]),
])
def test_compile_requires_explicit_native_selection(entry, required):
    base = ["--output", "unused", *required]
    with pytest.raises(SystemExit):
        entry.parse_args([*base, "--compile"])
    for flags, expected in [([], {}), (["--native-nms"], {"native_nms": True}),
                            (["--native-nms", "--compile"], {"native_nms": True, "compile": True})]:
        args = entry.parse_args(base + flags)
        assert args.native_nms is ("native_nms" in expected)
        assert args.compile is ("compile" in expected)
        if entry in (stage2_transition, stage2_transport):
            target, config = SimpleNamespace(), {}
            entry.configure_nms(args, target, config)
            assert (target.native_nms, target.compile_nms) == (args.native_nms, args.compile)
            assert config == expected


def test_stage2_compiles_only_nms_and_preserves_task_gradients(model, weights, monkeypatch):
    with pytest.raises(ValueError, match="native_nms"):
        stage2_model.Stage2Model(*weights, 10, compile_nms=True)
    compiled, calls, picks = [], [], []

    def compiler(fn, **options):
        compiled.append(options)

        def run(scores):
            assert not scores.requires_grad
            calls.append(scores.size(1))
            return fn(scores)

        return run

    monkeypatch.setattr(torch, "compile", compiler)
    model.extractor.register_forward_pre_hook(lambda _, args: picks.append(args[2]))
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(22))
    state_keys = set(model.state_dict())

    def step():
        model.zero_grad(set_to_none=True)
        logits, kl = model.train()(images, 37)
        # CE alone must train the selector through the straight-through gate.
        F.cross_entropy(logits, torch.tensor([1, 7])).backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
        assert sum(p.grad.abs().sum() for p in model.head.parameters()) > 0
        with torch.no_grad():
            paired = stage2_probe.paired_forward(model.eval(), images, classify=True)
            ade = stage2_recall._selections(model, images, 72)
        return logits.detach(), kl.detach(), grads, paired, ade

    expected = step()
    model.native_nms = True
    torch.testing.assert_close(step(), expected, rtol=0, atol=0)
    assert not compiled and not calls
    model.compile_nms = True
    torch.testing.assert_close(step(), expected, rtol=0, atol=0)
    torch.testing.assert_close(picks[:3], picks[-3:], rtol=0, atol=0)
    assert compiled == [dict(fullgraph=True, dynamic=False)] * 2
    assert calls == [4, 1, 4, 4, 4, 1]  # Training, paired replay, ADE.
    assert set(model.state_dict()) == state_keys


def test_compiled_path_surfaces_hidden_nonfinite_scores(model, monkeypatch):
    model.native_nms = model.compile_nms = True
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    maps = torch.zeros(1, 4, 37**2)
    maps[0, 1, 3] = -torch.inf  # Hidden by the other maps' maxima.
    monkeypatch.setattr(model, "maps", lambda *_: maps)
    images = torch.zeros(1, 3, 518, 518)
    assert not torch.isfinite(model.train()(images, 37)[1])
    assert not torch.isfinite(model.eval()(images, 37)[0]).all()
    with pytest.raises(ValueError, match="Nonfinite"):
        stage2_recall._selections(model, images, 72)
    with pytest.raises(ValueError, match="Nonfinite"):
        stage2_probe.paired_forward(model, images, classify=False)


def test_compiled_final_epoch_from_host_checkpoint_excludes_diagnostic_calls(weights, root, split, tmp_path, monkeypatch):
    checkpoint, head, _ = weights
    argv = ["--arm", "progressive", "--checkpoint", str(checkpoint), "--head", str(head),
            "--root", str(root), "--ade-root", str(split), "--batch-size", "1", "--workers", "0"]
    monkeypatch.setenv("SOFTWHERE_XPROF", "0")
    monkeypatch.setattr(stage2_train, "init_wandb_run", lambda **kw: nullcontext(None))
    monkeypatch.setattr(stage2_train.XProfCapture, "log_to_wandb", lambda *a, **kw: None)
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)

    def run(name, *flags):
        dest = tmp_path / name
        args = stage2_train.parse_args([*argv, "--output", str(dest), *flags])
        stage2_train.train_stage2(args, _ctx())
        return json.loads((dest / "metrics.json").read_bytes()), stage2_train.load_state_dict_cpu(dest / "weights.pt")

    host, original = run("host")
    assert "compile" not in host["config"] and "nms_counters" not in host
    resume = ["--resume", str(tmp_path / "host" / "resume.pt"), "--native-nms", "--compile"]
    with pytest.raises(ValueError, match="identical training"):
        run("ordinary", *resume)
    branch, trained = run("branch", *resume, "--final-grid", "37", "--profile-after-training")
    assert branch["config"]["compile"] is branch["config"]["native_nms"] is True
    assert branch["first_epoch"] == 2 and branch["profile_after_training"] is True
    assert branch["val_hits"] == host["val_hits"] and branch["ade"] == host["ade"]
    torch.testing.assert_close(trained, original, rtol=0, atol=0)
    # Nine updates, five validation calls and five ADE pairs, before profiling.
    assert {s["num_maps"]: s["calls"] for s in branch["nms_counters"]["signatures"]} == {4: 19, 1: 5}


@torch.no_grad()
def test_frozen_transfer_reuses_graphs_across_hr_and_ade(weights, tmp_path, monkeypatch):
    checkpoint, _, device = weights
    source(tmp_path / "student", checkpoint)
    args = (checkpoint, {"s": tmp_path / "student"}, device, (2,))
    with pytest.raises(ValueError, match="native_nms"):
        Stage2Transfer(*args, compile_nms=True)
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    host = Stage2Transfer(*args)
    opt = Stage2Transfer(*args, native_nms=True, compile_nms=True)
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(42))
    for positions in (torch.empty(2, 0, dtype=torch.long), torch.arange(20).view(2, 10)):
        torch.testing.assert_close(opt(images, positions, (72,)), host(images, positions, (72,)), rtol=0, atol=0)
    stats = opt.compiled_nms.counters()
    assert (stats["calls"], stats["specializations"], stats["cache_hits"]) == (6, 3, 3)
    assert {(r["num_maps"], r["min_dist"]) for r in stats["signatures"]} == {(1, 1), (1, 2), (4, 2)}
