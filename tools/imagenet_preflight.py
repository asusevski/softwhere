"""Check an existing ImageNet-1K ImageFolder and print the proposed workload.

The check is read-only. Filesystem access cannot establish licensing or authorization.
"""

import argparse
import json
import os
from pathlib import Path

from .imagenet_inventory import audit
from .imagenet_schedule import workload


# Decimal GB for the original ILSVRC2012 train and validation archives.
ARCHIVE_ESTIMATE_BYTES = 138_000_000_000 + 6_300_000_000


def storage(root: Path) -> dict:
    """Report unprivileged capacity without exposing the mount or input path."""
    probe = "unavailable"
    free_bytes = free_inodes = None
    for candidate in (root, *root.parents):
        try:
            fs = os.statvfs(candidate)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            break  # An inaccessible mount may be on a different disk from its parent.
        probe = "root" if candidate == root else "ancestor"
        free_bytes = fs.f_bavail * fs.f_frsize
        free_inodes = fs.f_favail
        break
    return {
        "probe": probe,
        "free_bytes": free_bytes,
        "free_inodes": free_inodes,
        "archive_estimate_bytes": ARCHIVE_ESTIMATE_BYTES,
        "archive_estimate_fits": None if free_bytes is None else free_bytes >= ARCHIVE_ESTIMATE_BYTES,
        "advisory": "Train and validation archives only. Excludes extraction. Staged inputs need no download.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path, help="ImageFolder root containing train and val")
    parser.add_argument("--content", action="store_true", help="Also check image content for corruption")
    args = parser.parse_args(argv)
    try:
        inventory = audit(args.root, content=args.content)
    except (OSError, ValueError):
        # Filesystem and decoder errors can include private paths.
        inventory = dict(valid=False, scope="content" if args.content else "structure",
                         issues=["inventory_unavailable"], splits={}, label_sha256=None)
    inventory["license_check"] = "not_performed"
    report = dict(inventory=inventory, storage=storage(args.root), workload=workload())
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0 if inventory["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
