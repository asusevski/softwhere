"""Read only the four utilization rows from a running tpu-top pane."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time


def sample(pane):
    rows = {}
    for line in pane.splitlines():
        match = re.match(r"^.\s+TPU\s+([0-3])\s+", line)
        if not match:
            continue
        values = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)%", line.split("TC0")[0])]
        if len(values) == 3 and all(0 <= x <= 100 for x in values):
            rows[int(match[1])] = values
    if len(rows) == 4:
        return {key: [rows[i][col] for i in range(4)]
                for col, key in enumerate(("hbm_pct", "tensorcore_pct", "duty_pct"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pane", default="softwhere:0.0")
    args = parser.parse_args()
    os.umask(0o077)
    with args.output.open("x") as stream:
        while True:
            try:
                capture = subprocess.check_output(["tmux", "capture-pane", "-pt", args.pane],
                                                  timeout=2, text=True, stderr=subprocess.DEVNULL)
                row = sample(capture)
                if row:
                    print(json.dumps(dict(unix=time.time(), **row)), file=stream, flush=True)
            except (OSError, subprocess.SubprocessError):
                # Leave a visible gap. No missing sample may be interpreted as zero.
                pass
            time.sleep(0.51)


if __name__ == "__main__":
    main()
