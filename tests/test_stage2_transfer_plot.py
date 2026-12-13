import json

import pytest
from PIL import Image

import stage2_transfer_plot as plot


def write_runs(root):
    methods = ["lookwhere", "lookwhere_nms", "grid", "lookwhere_d3",
               "f42_d1", "f42_d2", "f42_d3", "f43_d1", "f43_d2", "f43_d3"]
    budgets = [16, 72, 128]
    for task in ("hr", "ade"):
        results = {}
        for i, k in enumerate(budgets):
            for j, method in enumerate(methods):
                row = {"top1_pct": (75 if task == "hr" else 61) + i + .1 * j}
                if task == "ade":
                    row["sample_miou_pct"] = 28 + 2 * i - .3 * j
                results[f"{method}_k{k}"] = row
        report = dict(config=dict(methods=methods, budgets=budgets), results=results)
        (root / task).mkdir()
        (root / task / "metrics.json").write_text(json.dumps(report))


def test_distance_matched_comparisons_and_separate_seeds(tmp_path):
    write_runs(tmp_path)
    panels = plot.load_panels(tmp_path)
    assert panels[0][1][0] == (16, 1, 75.2, 75, (75.4, 75.7))
    assert panels[1][1][4] == (72, 2, 62.2, 62.1, (62.5, 62.8))
    assert panels[2][1][8] == (128, 3, 31.4, 31.1, (30.2, 29.3))
    fig = plot.make_figure(panels)
    assert "sampled mIoU" in panels[2][0]
    assert len(fig.axes) == 6
    for p, scale in enumerate((.1, .1, -.3)):
        teacher, grid = fig.axes[2*p:2*p+2]
        assert teacher.get_xlim() == grid.get_xlim()
        assert teacher.get_xlim()[0] < 0 < teacher.get_xlim()[1]
        for ax, gaps in ((teacher, (4, 4, 3)), (grid, (2, 3, 4))):
            points = {line.get_label(): line.get_xdata() for line in ax.lines}
            for seed, offset in ((42, 0), (43, 3)):
                expected = [scale * (x + offset) for x in gaps] * 3
                assert points[f"Seed {seed}"] == pytest.approx(expected)


def test_cli_handles_ties_and_renders_both_formats(tmp_path):
    write_runs(tmp_path)
    path = tmp_path / "hr" / "metrics.json"
    report = json.loads(path.read_text())
    for row in report["results"].values():
        row["top1_pct"] = 100
    path.write_text(json.dumps(report))
    plot.main([str(tmp_path)])
    with Image.open(tmp_path / "transfer.png") as image:
        assert image.width > image.height > 1000
        image.verify()
    assert (tmp_path / "transfer.pdf").read_bytes().startswith(b"%PDF-")
    assert set(p.name for p in tmp_path.iterdir()) == {"hr", "ade", "transfer.png", "transfer.pdf"}


@pytest.mark.parametrize("fault", ["budget", "method", "source", "missing", "nan", "range", "bool"])
def test_incomplete_or_invalid_reports_preserve_chart(tmp_path, fault):
    write_runs(tmp_path)
    path = tmp_path / "ade" / "metrics.json"
    report = json.loads(path.read_text())
    cfg = report["config"]
    row = report["results"]["f43_d3_k128"]
    if fault == "budget":
        cfg["budgets"].pop()
    elif fault == "method":
        cfg["methods"][3] = "lookwhere_nms"
    elif fault == "source":
        cfg["checkpoint_sha256"] = "a" * 64
    elif fault == "missing":
        del row["sample_miou_pct"]
    else:
        row["top1_pct"] = {"nan": float("nan"), "range": 101, "bool": False}[fault]
    path.write_text(json.dumps(report))
    (tmp_path / "transfer.png").write_bytes(b"previous")
    with pytest.raises(SystemExit) as exc:
        plot.main([str(tmp_path)])
    assert exc.value.code == 2
    assert (tmp_path / "transfer.png").read_bytes() == b"previous"
    assert not (tmp_path / "transfer.pdf").exists()
