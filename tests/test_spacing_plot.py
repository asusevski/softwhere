import hashlib
import json

import pytest
from PIL import Image

import spacing_plot as plot
from stage2_spacing import config_digest, summarize


def write_runs(root):
    """Full-size synthetic reports. Teacher hits agree, teacher accuracy varies by checkpoint."""
    for idx, name in enumerate(("f42", "p42", "p43", "f43")):
        cfg = dict(arm="fixed" if name.startswith("f") else "progressive", seed=int(name[1:]),
                   epoch=3, epochs=3, k=72, grid=37, foveas=4, nms_distance=2, distances=[1, 2, 3],
                   train_count=9469, val_count=3925, ade_count=2000, classes=list("abcdefghij"),
                   batch_size=16, world_size=4, workers=4, warmup_steps=3, device="tpu",
                   teacher_top1_conditional=True)
        for field in ("train", "val", "ade", "checkpoint", "head", "weights", "source_config", "source_metrics"):
            tag = field + (name if field in ("weights", "source_config", "source_metrics") else "")
            cfg[field + "_sha256"] = hashlib.sha256(tag.encode()).hexdigest()
        images, ade = {}, {"totals": [0, 3, 5, 6, 8] * 400}
        for d in (1, 2, 3):
            for policy in ("student", "teacher"):
                key = f"{policy}_d{d}"
                for rows, n in ((images, 3925), (ade, 2000)):
                    rows[key + "_overlap"] = [72 if d == 2 else 44] * n
                    rows[key + "_fallback"] = [0] * n
                if policy == "student":
                    hits, correct = [0, 2, 3, d + 1, 4 + idx], 3600 + 12 * d
                else:
                    hits, correct = [0, 1, 4, 4, 3 + d], 3600 + 10 * idx
                ade[key + "_hits"] = hits * 400
                images[key + "_right"] = [1] * correct + [0] * (3925 - correct)
        report = dict(config=cfg, config_sha256=config_digest(cfg), d2_parity=True, imagenette=images,
                      ade=ade, summary=summarize(images, ade))
        (root / name).mkdir()
        (root / name / "metrics.json").write_text(json.dumps(report))


def test_same_distance_gaps_and_conditional_accuracy():
    scores = {f"{policy}_d{d}": (61 + d if policy == "student" else 64 - d) for d in (1, 2, 3)
              for policy in ("student", "teacher")}
    row = dict(summary={metric: scores.copy() for metric in plot.METRICS},
               contrasts={f"student_d{d}-teacher_d{d}": dict(low_pp=2*d - 4, high_pp=2*d - 2)
                          for d in (1, 2, 3)})
    assert plot._series(row, "recall_pct") == ([62, 63, 64], [63, 62, 61], [-1, 1, 3],
                                               [(-2, 0), (0, 2), (2, 4)])
    assert plot._series(row, "crowded_recall_pct")[-1] == []
    row["summary"]["top1_pct"]["teacher_d2"] = 67
    assert plot._series(row, "top1_pct")[2:] == ([-1, -4, 3], [])


def test_cli_separate_seeds_and_both_formats(tmp_path, monkeypatch):
    write_runs(tmp_path)
    figures = []
    make_figure = plot.make_figure

    def capture(*args):
        fig = make_figure(*args)
        figures.append(fig)
        return fig

    monkeypatch.setattr(plot, "make_figure", capture)
    plot.main([str(tmp_path)])
    with Image.open(tmp_path / "spacing.png") as image:
        assert image.width > image.height > 1000
        image.verify()
    assert (tmp_path / "spacing.pdf").read_bytes().startswith(b"%PDF-")
    axes = figures[0].axes
    assert len(axes) == 6
    for i, (fixed, progressive) in enumerate(((0, 1), (3, 2))):
        for a, idx in enumerate((fixed, progressive)):
            for j, denominator in enumerate((22, 14)):
                line = axes[2 * j + i].lines[1 + a]
                assert line.get_ydata() == pytest.approx([100 * (idx - 2) / denominator] * 3)
            accuracy = axes[4 + i].lines[1 + a]
            assert accuracy.get_ydata() == pytest.approx([100 * (12*d - 10*idx) / 3925 for d in (1, 2, 3)])
    assert axes[0].get_ylim() == axes[3].get_ylim()
    assert axes[4].get_ylim() == axes[5].get_ylim()


def test_failed_replay_preserves_existing_chart(tmp_path):
    write_runs(tmp_path)
    path = tmp_path / "p43" / "metrics.json"
    report = json.loads(path.read_text())
    report["d2_parity"] = False
    path.write_text(json.dumps(report))
    (tmp_path / "spacing.png").write_bytes(b"old chart")
    with pytest.raises(SystemExit) as exc:
        plot.main([str(tmp_path)])
    assert exc.value.code == 2
    assert (tmp_path / "spacing.png").read_bytes() == b"old chart"
    assert not (tmp_path / "spacing.pdf").exists()
