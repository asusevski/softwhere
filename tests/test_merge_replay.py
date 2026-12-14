"""Exercise the optional replay and its independent untimed audit."""
import io
import json

import pytest
import torch

from patch_selection import select_per_map_nms_batched, select_score_merge
from sparsity_scores import QUOTA_SOURCES
from sparsity_spatial import _replay_rows
from transfer_eval import parse_args


def test_replay_needs_paired_quota_design():
    cli = ["--task", "hr", "--output", "trial", "--merge-replay"]
    with pytest.raises(SystemExit, match="2"):
        parse_args(cli)
    cli.extend(["--quota-study", "--native-nms", "--compile", "--native-knn",
                "--deterministic-knn", "--budgets", "72"])
    for role in QUOTA_SOURCES:
        cli.extend(["--stage2-source", f"{role}=frozen/{role}"])
    assert not parse_args(cli).score_merge
    assert parse_args(cli + ["--score-merge"]).score_merge
    cli.remove("--merge-replay")
    with pytest.raises(SystemExit, match="2"):
        parse_args(cli + ["--score-merge"])


@pytest.mark.parametrize("merge", [False, True])
def test_replay_checks_order_and_records_exact_sites(merge):
    scores = torch.zeros(2, 4, 1369)
    scores[1, 3, 1368] = 1.
    select = select_score_merge if merge else select_per_map_nms_batched
    ids = select(scores, 72, 37)
    sink = io.StringIO()
    kwargs = dict(score_merge=merge, audit=sink, indices=[3, 7], name="f42_d2")
    result = _replay_rows(scores, ids, **kwargs)
    assert result.shape == (2, 6)
    assert (result[:, 2:] == 18).all()
    first, last = [json.loads(row) for row in sink.getvalue().splitlines()]
    assert first["image"] == 3 and last["image"] == 7
    assert set(first["dropped"]) == set(range(18)) - set(first["selected"])
    assert set(first["replacements"]) == set(first["selected"]) - set(range(18))
    assert result[0, :2].tolist() == [len(first["dropped"]), len(first["replacements"])]
    assert first["maps_sha256"] != last["maps_sha256"]
    assert last["owners"][0] == (3 if merge else 0)
    with pytest.raises(ValueError, match="Ordered"):
        _replay_rows(scores, ids.flip(1), **kwargs)
