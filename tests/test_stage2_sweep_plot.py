import hashlib
import json

from PIL import Image
import pytest
from matplotlib.figure import Figure

import stage2_sweep_plot as plot


def write_runs(root):
    """Small scored fixtures with an empty mask and unequal region counts."""
    def save(name, data):
        (root / name).mkdir()
        (root / name / "metrics.json").write_text(json.dumps(data))

    sources = {}
    for seed in (42, 43):
        for i, width in enumerate((2, 4, 8)):
            name = f"s{width}r{seed}"
            cfg = dict(seed=seed, foveas=width, arm="fixed", grid=37, nms_distance=2, k=72,
                       head_init="fresh_v10_conv", map_weight=1, val_sha256="a"*64, val_count=10,
                       epochs=3, checkpoint_sha256="b"*64)
            digest = hashlib.sha256(name.encode()).hexdigest()
            sources[name] = dict(weights_sha256=digest, seed=seed, foveas=width)
            j = seed - 42
            val = [int(x < 6 + i + j) for x in range(10)]
            hits = [0, 2, 3, 2 + i, 5 + j]
            ade = dict(totals=[0, 3, 5, 6, 8], hits=hits, nms_hits=[0, 1, 4, 5, 5], sha256="c"*64,
                       diagnostic_images=5, crowded_components=14, crowded_images=2, crowded_hits=sum(hits[3:]),
                       crowded_recall_pct=100 * sum(hits[3:]) / 14, mean_pairwise_jaccard=.6 - .1*i,
                       peak_collision_fraction=(i + j) / 5, mean_normalized_entropy=.998)
            final = {"final/val_top1_pct": 100 * sum(val) / 10, "final/ade_small_recall_pct": 100 * sum(hits) / 22,
                     "final/nms_small_recall_pct": 100 * 15 / 22}
            for key in ("crowded_recall_pct", "mean_pairwise_jaccard", "peak_collision_fraction", "mean_normalized_entropy"):
                final[f"final/ade_{key}"] = ade[key]
            save(name, dict(config=cfg, checkpoint_sha256=digest, final=final, ade=ade, val_hits=val))

    for task in ("hr", "ade"):
        methods = ["lookwhere", "lookwhere_nms", "grid", *(f"{s}_d2" for s in sources)]
        cfg = dict(task=task, budgets=[72], distances=[2], stage2=sources,
                   methods=methods[::-1], checkpoint_sha256="b"*64)
        results = {}
        for i, method in enumerate(methods):
            row = {"top1_pct": (75 if task == "hr" else 67) + i / 10}
            if task == "ade":
                row["sample_miou_pct"] = 30 - .2*i
            results[f"{method}_k72"] = row
        save(task, dict(config=cfg, results=results))


def test_maps_preserves_seed_and_uses_pooled_counts(tmp_path):
    write_runs(tmp_path)
    validation, diagnostics, transfer = (panels for _, _, panels in plot.load_maps(tmp_path))
    top1, pooled, crowded = validation
    assert top1.scores == {42: [60, 70, 80], 43: [70, 80, 90]}
    assert pooled.scores[42] == pytest.approx([100 * n / 22 for n in (12, 13, 14)])
    assert pooled.nms == pytest.approx(100 * 15 / 22)
    assert crowded.scores[43] == pytest.approx([100 * n / 14 for n in (8, 9, 10)])
    assert crowded.nms == pytest.approx(100 * 10 / 14)
    assert diagnostics[0].scores[42] == pytest.approx([60, 50, 40])
    assert diagnostics[1].scores[43] == pytest.approx([20, 40, 60])
    assert diagnostics[2].scores[42] == pytest.approx([99.8] * 3)
    hr, ade, miou = transfer
    assert hr.scores[43] == pytest.approx([75.6, 75.7, 75.8])
    assert ade.scores[42] == pytest.approx([67.3, 67.4, 67.5])
    assert miou.scores[43] == pytest.approx([28.8, 28.6, 28.4])
    assert "sampled mIoU" in miou.title
    assert (miou.nms, miou.grid) == pytest.approx((29.8, 29.6))
    assert "30.000" in miou.detail


def test_tied_seeds_are_on_the_same_axis_coordinates():
    ax = Figure().subplots()
    scores = {seed: [0, 100, 50] for seed in (42, 43)}
    plot._plot(ax, plot.Panel("Test", "", scores), (2, 4, 8))
    for line in ax.lines:
        assert list(line.get_xdata()) == [0, 1, 2]
        assert list(line.get_ydata()) == [0, 100, 50]
    assert ax.lines[0].get_marker() != ax.lines[1].get_marker()


def test_maps_cli_and_tied_scores(tmp_path):
    write_runs(tmp_path)
    plot.main([str(tmp_path), "maps"])
    with Image.open(tmp_path / "sweep.png") as image:
        assert image.width > image.height > 1000
        image.verify()
    assert (tmp_path / "sweep.pdf").read_bytes().startswith(b"%PDF-")
    assert len(list(tmp_path.iterdir())) == 10


@pytest.mark.parametrize("folder,path,value", [
    ("s8r42", ("config", "seed"), 43),
    ("s2r43", ("config", "head_init"), "warm"),
    ("s4r42", ("ade", "nms_hits"), [0, 2, 3, 5, 5]),
    ("s8r43", ("ade", "crowded_components"), 12),
    ("s2r42", ("final", "final/ade_small_recall_pct"), 50),
    ("hr", ("config", "stage2", "s8r42", "weights_sha256"), "d"*64),
    ("ade", ("config", "budgets"), [128]),
    ("ade", ("results", "grid_k72", "sample_miou_pct"), float("nan")),
    ("hr", ("results", "s2r43_d2_k72", "top1_pct"), 101),
])
def test_bad_sweep_preserves_existing_output(tmp_path, folder, path, value):
    write_runs(tmp_path)
    file = tmp_path / folder / "metrics.json"
    report = item = json.loads(file.read_bytes())
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = value
    file.write_text(json.dumps(report))
    (tmp_path / "sweep.pdf").write_bytes(b"previous")
    with pytest.raises(SystemExit) as exc:
        plot.main([str(tmp_path), "maps"])
    assert exc.value.code == 2
    assert (tmp_path / "sweep.pdf").read_bytes() == b"previous"
    assert not (tmp_path / "sweep.png").exists()
