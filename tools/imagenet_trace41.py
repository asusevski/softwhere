"""Separate structural artifact completeness from source profiler truncation."""

import json
from pathlib import Path


def parser_warnings(root, trial):
    """Count event-limit messages locally or use a per-trial sanitized log inventory."""
    log = trial / "launch.log"
    if log.is_file() and not log.is_symlink():
        with log.open("rb") as f:
            return sum(b"Hit maximum event limit" in line and b"truncating trace" in line for line in f)
    inventory = Path(root) / "profile-warnings.json"
    if inventory.is_file() and not inventory.is_symlink():
        count = json.loads(inventory.read_bytes()).get(trial.name, {}).get("count")
        if type(count) is int and count >= 0:
            return count
    return None
