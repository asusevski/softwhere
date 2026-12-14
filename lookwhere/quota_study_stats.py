"""Compare rank and spatial quota distillation against the frozen PR26 controls.

ROOT contains eight training reports and both full transfer splits. Only four
fits are new. Timing differences against reused fits are historical. Pointwise
95% image intervals condition on each fitted head and frozen bank. The primary
test requires a positive crowded-recall lower bound against fixed in both seeds.
"""

import argparse
from itertools import combinations
from pathlib import Path

import torch

if __package__:
    from . import coverage_study_stats as coverage
    from .coverage_study_stats import _canonical, _close, _require
else:
    import coverage_study_stats as coverage
    from coverage_study_stats import _canonical, _close, _require


_PR26 = "0a5fdbd1e4e49a6c8a43b648f60f04f220ed4b9b"
_TRAINED = ("q42", "s42", "s43", "q43")
_FITS = coverage._FITS + _TRAINED
_HEADS = tuple(f"{role}_d2" for role in _FITS)
_SEEDS = ("42", "43")
_CONTRASTS = {
    f"{c}{s}-vs-{r}{s}": (c + s, r + s)
    for s in _SEEDS for r, c in combinations("fcqs", 2)
}
_FIELDS = {
    "pre_teacher": "spatial_pre_teacher_hits",
    "quota_teacher": "spatial_quota_teacher_hits",
    "quota_unique": "spatial_quota_unique",
    "retained_teacher": "spatial_retained_teacher_hits",
}


def _prior(root, group, pr26):
    """Match original fit bytes, then every shared per-image field on both splits."""
    revision = root / "prior.commit"
    if revision.is_file():
        _require(revision.read_text().strip() == _PR26, "wrong PR26 revision")
    if pr26 is None:
        return {}
    if (pr26 / "commit").is_file():
        _require((pr26 / "commit").read_text().strip() == _PR26, "wrong PR26 commit")
    prior = coverage._load(pr26)
    for role in coverage._FITS:
        _require(group.hashes[role] == prior.hashes[role], f"PR26 {role}: copied metrics differ")
    for task, rows in prior.rows.items():
        for method, old in rows.items():
            current = group.rows[task][method]
            shared = {k: v for k, v in current.items() if k not in _FIELDS.values()}
            _require(_canonical(shared) == _canonical(old), f"PR26 {task}/{method}: per-image data differ")
    return prior.hashes


def _diagnostics(group):
    """Resample all rankings and heads together, including masks with no small objects."""
    fields = set(_FIELDS.values())
    scalars = {f"spatial_{key}_pct" for key in _FIELDS}
    for task, rows in group.rows.items():
        for method, row in rows.items():
            result = group.runs[task + "72"]["results"][method + "_k72"]
            learned = task == "ade" and method in _HEADS
            _require(row.keys() & fields == (fields if learned else set())
                     and result.keys() & scalars == (scalars if learned else set()),
                     f"{task}/{method}: wrong quota diagnostic fields")

    rows = group.rows["ade"]
    slots = [72] * len(group.tables["recall"])
    data = {(key, m): dict(queries=slots, correct=rows[m][field])
            for key, field in _FIELDS.items() for m in _HEADS}
    table = coverage.ablation_stats._image_counts(data, arms=tuple(data))
    # Quota matches and final matches are subsets of the same 72 teacher
    # sites. Only their intersection counts as retained, even after refill.
    _, quota, unique, retained = table[:, 1:].split(len(_HEADS), dim=1)
    final = torch.tensor([rows[m]["spatial_teacher_overlap"] for m in _HEADS]).T
    _require(((unique >= 18) & (quota <= unique) & (retained <= quota) & (retained <= final)
              & (quota + final - retained <= 72)).all(), "impossible quota or retained teacher counts")
    for m in (*_HEADS, "lookwhere_nms"):
        _require(not any(rows[m]["spatial_spacing_violations"]), f"{m}: unexpected D2 spacing violation")

    pooled = coverage.ablation_stats._pooled_counts(table, coverage._SEED)
    totals = dict(zip(data, pooled[:, 1:].T, strict=True))
    rates, summary = {}, {}
    for m in _HEADS:
        result = group.runs["ade72"]["results"][m + "_k72"]
        rates[m], summary[m] = {}, {}
        for key, field in _FIELDS.items():
            values = totals[key, m] / pooled[:, 0]
            _close(result[f"spatial_{key}_pct"], 100 * float(values[0]), f"{m} {key}")
            rates[m][key] = values
            summary[m][field.removeprefix("spatial_")] = int(totals[key, m][0])
            summary[m][key + "_pct"] = 100 * float(values[0])
        # Conditional survival is a ratio of pooled hits, separate from
        # retained_teacher / 72. Never treat an empty denominator as zero.
        hits = totals["quota_teacher", m]
        surviving = totals["retained_teacher", m]
        summary[m]["retention_pct"] = 100 * float(surviving[0] / hits[0]) if hits[0] else None
        if (hits > 0).all():
            rates[m]["retention"] = surviving / hits
    return rates, summary


def compare(root: Path, *, pr26: Path | None = None) -> dict:
    group = coverage._load(root, trained=_TRAINED, reused=coverage._FITS, study="quota_study")
    prior = _prior(root, group, pr26)
    rates, summary = _diagnostics(group)
    report = coverage._report(group, _CONTRASTS, prior)
    report["training"]["reused"] = list(coverage._FITS)
    report["transfer"]["diagnostics"] = summary
    pairs = report["transfer"]["comparisons"]
    for c, r in _CONTRASTS.values():
        candidate, reference = c + "_d2", r + "_d2"
        pair = pairs[f"{candidate}-vs-{reference}"]
        for key in (*_FIELDS, "retention"):
            values = {m: rates[m][key] for m in (candidate, reference) if key in rates[m]}
            pair[key] = coverage._contrast(values, candidate, reference) if len(values) == 2 else None
    report["primary_success"] = {
        assignment: all(pairs[f"{role}{s}_d2-vs-f{s}_d2"]["crowded"]["low_pp"] > 0 for s in _SEEDS)
        for role, assignment in coverage._ASSIGNMENTS.items()
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr26", type=Path, help="Verify copied fits and shared PR26 per-image results")
    coverage._run_cli(parser, compare)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
