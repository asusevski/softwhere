"""Check the task-gradient comparison on matched, full frozen transfer splits."""

import pytest

from sparsity_scores import TASK_GRADIENT_SOURCES, study_sources, validate_sources
from sparsity_spatial import _study_heads
from transfer_eval import parse_args


@pytest.mark.parametrize("task", ["hr", "ade"])
def test_gradient_study_is_ordered_and_full(task):
    args = ["--task", task, "--output", "out", "--native-nms", "--compile",
            "--native-knn", "--deterministic-knn", "--budgets", "72", "--task-gradient-study"]
    for label in TASK_GRADIENT_SOURCES:
        args.extend(["--stage2-source", f"{label}=out/{label}"])
    parsed = parse_args(args)
    assert parsed.task_gradient_study and parsed.distances == [2]
    assert tuple(parsed.stage2_source) == ("f42", "t42", "t43", "f43")
    for bad in (args[:-2], args[:-4] + args[-2:] + args[-4:-2], args + ["--quota-study"],
                args + ["--limit", "1"], args + ["--budgets", "128"], args + ["--distances", "1"],
                args + ["--score-merge"], [x for x in args if x != "--compile"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_gradient_study_provenance_and_policy_names():
    labels = study_sources(task_gradient=True)
    with pytest.raises(ValueError):
        study_sources(coverage=True, task_gradient=True)
    policies = ["lookwhere", "lookwhere_nms", "grid"] + [f"{k}_d2" for k in labels]
    assert list(_study_heads(policies).values()) == list(labels)
    sources = {k: dict(arm="fixed", seed=int(k[1:]), foveas=4, nms_distance=2,
                       map_weight=1, transport="fp32") for k in labels}
    for label in ("t42", "t43"):
        sources[label]["stop_task_gradient"] = True
    validate_sources(sources, task_gradient=True)
    for label, bad in [("t43", False), ("f42", True), ("t42", 1)]:
        changed = {**sources, label: dict(sources[label], stop_task_gradient=bad)}
        with pytest.raises(ValueError, match="provenance"):
            validate_sources(changed, task_gradient=True)
