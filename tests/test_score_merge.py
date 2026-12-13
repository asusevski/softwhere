"""CPU parity and static graph checks for quota-constrained score merging."""

import pytest
import torch

from patch_selection import CompiledNMS, select_per_map_nms_batched, select_score_merge
from stage2_transfer import Stage2Transfer
from test_ablation_features import weights  # noqa: F401
from test_compiled_nms import graphs  # noqa: F401
from test_stage2_transfer import source


def _oracle(maps):
    """Scan one sorted list. Quotas and exclusions can only remove candidates."""
    rows, owners = [], []
    for image in maps.detach().tolist():
        candidates = sorted((-value, site, label) for label, scores in enumerate(image)
                            for site, value in enumerate(scores))
        blocked, ids, labels = set(), [], []
        for _, site, label in candidates:
            if labels.count(label) == 18 or site in blocked:
                continue
            ids.append(site)
            labels.append(label)
            if len(ids) == 72:
                break
            y, x = divmod(site, 37)
            for yy in range(max(0, y - 1), min(37, y + 2)):
                for xx in range(max(0, x - 1), min(37, x + 2)):
                    blocked.add(37 * yy + xx)
        rows.append(ids)
        owners.append(labels)
    return torch.tensor(rows), torch.tensor(owners)


def _cases():
    rng = torch.Generator().manual_seed(28)
    maps = torch.randn(16, 37**2, 4, generator=rng).transpose(1, 2)
    maps[0].zero_()
    # One-ULP victory, then a flat-ID tie across maps, then a same-site map tie.
    maps[1].fill_(-3)
    maps[1, 0, -1] = 1 + torch.finfo(torch.float32).eps
    maps[1, 3, 0] = maps[1, 0, 1] = 1
    maps[1, 2:, 4] = 1
    # Four maps competing for the same 3x3 hotspot. The strongest map also
    # dominates everywhere else, and must drop out immediately after pick 18.
    maps[2, 3].add_(20)
    maps[2].view(4, 37, 37)[:, 17:20, 17:20] = 100
    maps[2, 3, 18 * 37 + 18] = 101
    maps[3].fill_(torch.finfo(torch.float32).min)
    maps[4:8].round_()
    return maps


def test_score_merge_oracle_ties_quota_and_spacing():
    scores = _cases().requires_grad_()
    before = scores.detach().clone()
    expected = _oracle(scores)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ids, owners = select_score_merge(scores, 72, 37, return_maps=True)
    torch.testing.assert_close((ids, owners), expected, rtol=0, atol=0)
    assert torch.equal(scores, before)
    assert torch.equal(select_score_merge(scores, 72, 37), ids)
    assert ids.dtype == owners.dtype == torch.long and ids.device == owners.device == scores.device
    assert ids.shape == owners.shape == (16, 72)
    assert owners[0].tolist() == [i for i in range(4) for _ in range(18)]
    assert ids[1, :3].tolist() == [1368, 0, 4] and owners[1, :3].tolist() == [0, 3, 2]
    assert ids[2, 0] == 18 * 37 + 18 and (owners[2, :18] == 3).all()
    assert torch.equal(ids[0], ids[3])
    assert ((owners[:, :, None] == torch.arange(4)).sum(1) == 18).all()
    coords = torch.stack((ids // 37, ids % 37), dim=-1)
    distances = (coords[:, None] - coords[:, :, None]).abs().amax(-1)
    assert (distances[:, ~torch.eye(72, dtype=torch.bool)] >= 2).all()
    empty = select_score_merge(scores[:0], 72, 37, return_maps=True)
    assert all(t.shape == (0, 72) for t in empty)


@torch.no_grad()
def test_score_merge_compiled_outputs_and_cache(graphs):
    cases = _cases()
    compiled = torch.compile(select_score_merge, fullgraph=True, dynamic=False)
    select = CompiledNMS()
    for scores in (cases.contiguous(), cases.flip(-1).contiguous()):
        ids, owners = _oracle(scores)
        actual = compiled(scores, 72, 37, return_maps=True)
        torch.testing.assert_close(actual, (ids, owners), rtol=0, atol=0)
        assert torch.equal(select(scores, 72, 37, score_merge=True), ids)
        sequential = select_per_map_nms_batched(scores, 72, 37)
        assert not torch.equal(sequential, ids)
        assert torch.equal(select(scores, 72, 37), sequential)
    captures, executions = graphs
    assert len(captures) == 3 and len(executions) == 6
    stats = select.counters()
    assert (stats["calls"], stats["specializations"], stats["cache_hits"]) == (4, 2, 2)
    assert [(r.get("score_merge", False), r["calls"]) for r in stats["signatures"]] == [
        (True, 2), (False, 2)]


def test_score_merge_rejects_other_signatures():
    maps = torch.zeros(1, 4, 37**2)
    select = CompiledNMS()
    for args in ((maps.bfloat16(), 72, 37), (maps[:, :2], 72, 37), (maps, 16, 37),
                 (maps, 128, 37), (maps, 72, 37, 1), (maps[:, :, :36**2], 72, 36)):
        with pytest.raises(ValueError, match="Score merge"):
            select_score_merge(*args)
        with pytest.raises(ValueError, match="Score merge"):
            select(*args, score_merge=True)
    assert select.counters()["calls"] == 0


@torch.inference_mode()
def test_transfer_shared_selection_and_controls(weights, tmp_path, graphs):
    checkpoint, _, device = weights
    sources = {label: tmp_path / label for label in ("a", "b")}
    for folder in sources.values():
        source(folder, checkpoint)
    args = (checkpoint, sources, device, (2,))
    images = torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(28))
    default = Stage2Transfer(*args)
    baseline, _ = default.spatial_selections(images, 72)
    assert not default.score_merge
    expected = {}
    for native, compile_nms in ((False, False), (True, False), (True, True)):
        model = Stage2Transfer(*args, score_merge=True, native_nms=native, compile_nms=compile_nms)
        assert model.score_merge and model.methods == default.methods
        ids, maps = model.spatial_selections(images, 72)
        for name in ("lookwhere", "lookwhere_nms", "grid"):
            assert torch.equal(ids[name], baseline[name])
        for label in sources:
            assert torch.equal(ids[f"{label}_d2"], _oracle(maps[label])[0])
        seen = []
        model.model.extractor.register_forward_pre_hook(lambda _, args: seen.append(args[2]))
        for n in (0, 10):
            seen.clear()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                features = model(images, torch.arange(2 * n).view(2, n), (72,))
            for name, row in zip(model.methods, seen, strict=True):
                assert torch.equal(row, ids[name])
            torch.testing.assert_close(features, expected.setdefault(n, features), rtol=0, atol=0)
        if compile_nms:
            stats = model.compiled_nms.counters()
            assert (stats["calls"], stats["specializations"], stats["cache_hits"]) == (12, 3, 9)
            assert [(s["num_maps"], s["min_dist"], s.get("score_merge"), s["calls"])
                    for s in stats["signatures"]] == [(1, 1, None, 3), (1, 2, None, 3), (4, 2, True, 6)]
        with pytest.raises(ValueError, match="k=72"):
            model.spatial_selections(images, 16)
        model.heads[0].sr_refine[-1].bias[0] = torch.nan
        with pytest.raises(ValueError, match="Nonfinite"):
            model.spatial_selections(images, 72)
    with pytest.raises(ValueError, match="distance 2"):
        Stage2Transfer(checkpoint, sources, device, (1, 2), score_merge=True)
    source(tmp_path / "two", checkpoint, s=2)
    with pytest.raises(ValueError, match="four-map"):
        Stage2Transfer(checkpoint, {"tiny": tmp_path / "two"}, device, (2,), score_merge=True)
