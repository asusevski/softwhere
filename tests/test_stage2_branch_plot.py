import hashlib
import json

from PIL import Image
import pytest

import stage2_branch_plot as plot


def write_runs(root):
    """Two reference pairs, two branches and some cancelling row changes."""
    for seed in (42, 43):
        for name, grid in (("f", 37), ("p", 37), ("g18", 18), ("g37", 37)):
            branch = name.startswith("g")
            fixed = name == "f"
            cfg = dict(arm="fixed" if fixed else "progressive", seed=seed, epochs=3, grid=37,
                       nms_distance=2, k=72, foveas=4, batch_size=16, workers=4, world_size=4,
                       train_count=9469, val_count=3925, steps_per_epoch=148, draws_per_epoch=9472,
                       classes=list("abcdefghij"), device="tpu", lr=3e-5, weight_decay=.01, map_weight=1.,
                       head_sha256="a"*64, checkpoint_sha256="b"*64, train_sha256="c"*64, val_sha256="d"*64)
            if branch:
                cfg.update(resume_sha256=hashlib.sha256(str(seed).encode()).hexdigest(), final_grid=grid)

            correct = 3640 if fixed else 3600
            extra = (20 if seed == 42 else -10) if grid == 18 else 0
            val = [int(i < correct - extra) for i in range(3925)]
            totals = [0, 3, 5, 6, 8] * 400
            nms = [0, 2, 3, 4, 6] * 400
            hits = [0, 2, 3, 4, 5] * 400
            if name == "g37" and seed == 42:
                val[0], val[-1] = val[-1], val[0]
                hits[3], hits[4] = hits[4], hits[3]
            if grid == 18:
                for i in range(30):
                    hits[5*i + 3] += 1 if seed == 42 else -1
            if fixed:
                hits[1] += 1

            def macro(values):
                return sum(100*h/t for h, t in zip(values, totals) if t) / 1600

            ade = dict(sha256="e"*64, eligible_images=1600, totals=totals, hits=hits, nms_hits=nms,
                       macro_recall_pct=macro(hits), nms_macro_recall_pct=macro(nms))
            scores = dict(val_top1_pct=100 * sum(val) / 3925, ade_small_recall_pct=100 * sum(hits) / 8800,
                          nms_small_recall_pct=100 * sum(nms) / 8800)
            history = [dict(epoch=e, resolution=r, ce=.1, kl=.2, grad_norm=3., train_seconds=10.,
                            eval_seconds=2., draws_per_second=947.2, val_top1_pct=80.,
                            ade_small_recall_pct=55., nms_small_recall_pct=scores["nms_small_recall_pct"])
                       for e, r in enumerate((37, 37, 37) if fixed else (6, 18, grid), 1)]
            history[-1].update(scores, train_seconds=20., eval_seconds=4., draws_per_second=473.6)
            summary = dict(scores, train_seconds=40., draws_per_second=710.4)
            if branch:
                covered = sum(h for h, t in zip(hits, totals) if t >= 6)
                summary.update(train_seconds=20., draws_per_second=473.6, ade_crowded_images=800,
                               ade_crowded_components=5600, ade_crowded_hits=covered,
                               ade_crowded_recall_pct=100 * covered / 5600)
            final = {f"final/{key}": v for key, v in summary.items()}
            role = f"{name}r{seed}" if branch else f"{name}{seed}"
            report = dict(config=cfg, val_hits=val, ade=ade, first_epoch=2 if branch else 0, final=final,
                          history=history, checkpoint_sha256=hashlib.sha256(role.encode()).hexdigest())
            folder = (root if branch else root / "reference") / role
            folder.mkdir(parents=True)
            (folder / "metrics.json").write_text(json.dumps(report))


def test_cli_paired_direction_and_cancelled_changes(tmp_path, monkeypatch):
    write_runs(tmp_path)
    captured = {}
    make_figure = plot.make_figure

    def capture(data):
        captured.update(data)
        return make_figure(data)

    monkeypatch.setattr(plot, "make_figure", capture)
    plot.main([str(tmp_path)])
    with Image.open(tmp_path / "sweep.png") as image:
        assert image.width > image.height > 1000
        image.verify()
    assert (tmp_path / "sweep.pdf").read_bytes().startswith(b"%PDF-")

    assert captured["interval_pct"] == 97.5
    for seed, net_correct, net_ade in ((42, 20, -30), (43, -10, 30)):
        for j, gain in enumerate((100 * net_correct / 3925, 100 * net_ade / 8800)):
            point, low, high = captured["differences"][seed, j]
            assert point == pytest.approx(gain)
            assert low < point < high
        crowded = captured["differences"][seed, 2]
        assert crowded == (pytest.approx(100 * net_ade / 5600), None, None)
        assert captured["rows"][seed, "f"][0] == pytest.approx(100 * 3640 / 3925)
        assert captured["rows"][seed, "p"] == captured["rows"][seed, "g37"]
        for key in ("f", "p", "g18", "g37"):
            assert captured["rows"][seed, key][3:] == (20., 4.)  # Exclude inherited timing.
    assert captured["replay"][42] == ((2, 3925), (2, 2000), (2, 800))
    assert captured["replay"][43] == ((0, 3925), (0, 2000), (0, 800))


@pytest.mark.parametrize("field", ["resume", "history", "reference", "controls"])
def test_inconsistent_pair_preserves_existing_chart(tmp_path, field):
    write_runs(tmp_path)
    path = tmp_path / "g18r42" / "metrics.json"
    run = json.loads(path.read_bytes())
    if field == "resume":
        run["config"]["resume_sha256"] = "f"*64
    elif field == "history":
        run["history"][0]["ce"] = .5
    elif field == "reference":
        (tmp_path / "reference" / "p43" / "metrics.json").unlink()
    else:
        run["ade"]["nms_hits"][1] = 1
    path.write_text(json.dumps(run))
    (tmp_path / "sweep.pdf").write_bytes(b"previous")
    with pytest.raises(SystemExit) as exc:
        plot.main([str(tmp_path)])
    assert exc.value.code == 2
    assert (tmp_path / "sweep.pdf").read_bytes() == b"previous"
    assert not (tmp_path / "sweep.png").exists()
