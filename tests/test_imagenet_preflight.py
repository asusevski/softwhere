"""Read-only CLI tests. Capacity and small inventory responses are simulated."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import imagenet_preflight as preflight


ROOT = Path(__file__).with_name("private-source") / "missing"


def run(capsys, *flags, status):
    assert preflight.main(["--root", str(ROOT), *flags]) == status
    out, err = capsys.readouterr()
    assert not err and "private-source" not in out and str(ROOT.parent.parent) not in out
    report = json.loads(out)
    assert set(report) == {"inventory", "storage", "workload"}
    assert report["workload"] == preflight.workload()
    assert report["inventory"]["license_check"] == "not_performed"
    return report


def test_missing_data_reports_nearest_existing_filesystem_and_schedule(monkeypatch, capsys):
    probes = []

    def statvfs(path):
        probes.append(path)
        if path in (ROOT, ROOT.parent):
            raise FileNotFoundError(str(path))
        return SimpleNamespace(f_bavail=144_300_000, f_frsize=1000, f_favail=123)

    monkeypatch.setattr(preflight.os, "statvfs", statvfs)
    report = run(capsys, status=2)
    assert not ROOT.parent.exists()
    assert probes == [ROOT, ROOT.parent, ROOT.parent.parent]
    assert not report["inventory"]["valid"] and report["inventory"]["issues"]
    storage = report["storage"]
    assert storage["probe"] == "ancestor" and storage["free_inodes"] == 123
    assert storage["free_bytes"] == storage["archive_estimate_bytes"] == 144_300_000_000
    assert storage["archive_estimate_fits"] is True


@pytest.mark.parametrize("content,valid", [(False, True), (True, True), (True, False), (False, False)])
def test_only_requested_inventory_check_gates_staged_inputs(monkeypatch, capsys, content, valid):
    def audit(root, *, content):
        assert root == ROOT
        return dict(scope="content" if content else "structure", valid=valid, label_sha256="a" * 64,
                    issues=[] if valid else ["invalid_split"], splits={"train": {}, "val": {}})

    monkeypatch.setattr(preflight, "audit", audit)
    monkeypatch.setattr(preflight.os, "statvfs", lambda _: SimpleNamespace(f_bavail=1, f_frsize=4096, f_favail=0))
    flags = ["--content"] if content else []
    report = run(capsys, *flags, status=0 if valid else 2)
    assert report["inventory"]["scope"] == ("content" if content else "structure")
    assert report["inventory"]["valid"] is valid
    assert report["storage"]["probe"] == "root" and report["storage"]["free_bytes"] == 4096
    assert report["storage"]["archive_estimate_fits"] is False


def test_inaccessible_mount_and_inventory_error_do_not_disclose_paths(monkeypatch, capsys):
    def denied(path, **kwargs):
        assert path == ROOT
        raise PermissionError(str(path))

    monkeypatch.setattr(preflight, "audit", denied)
    monkeypatch.setattr(preflight.os, "statvfs", denied)
    report = run(capsys, "--content", status=2)
    assert report["inventory"]["scope"] == "content" and not report["inventory"]["valid"]
    assert report["storage"]["probe"] == "unavailable"
    for key in ("free_bytes", "free_inodes", "archive_estimate_fits"):
        assert report["storage"][key] is None
