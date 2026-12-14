"""Convert measured throughput to single-host scenarios. Rates and reserves are explicit."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import median

from tools.imagenet_observations41 import PHASES


def forecast(data, chip_rate, contingency):
    if not (math.isfinite(chip_rate) and chip_rate > 0 and 0 <= contingency < 1):
        raise ValueError("Invalid cost inputs")
    compares = data["comparisons"]
    if any(compares[k]["decision"] not in ("A", "B") for k in PHASES):
        raise ValueError("Four complete confirmations required")
    times = {}
    for phase in PHASES:
        for arm in ("A", "B"):
            rows = [t["timings"]["setup_including_warmup"] for t in data["trials"]
                    if t["mode"] == "confirm" and t["safe"] and t["phase"] == phase
                    and t["arm"] == arm and t["name"].startswith("primary-")]
            if len(rows) != 6:
                raise ValueError("Expected six warmup measurements per arm")
            times[phase, arm] = median(rows)
    output = {}
    # Hold save frequency fixed in consumed images, even if the batch changes.
    for name, origin, choice in (("resume", "continue", "reference"),
                                 ("resume_observed", "continue", "reference"),
                                 ("restart", "fresh", "reference"),
                                 ("restart_selected", "fresh", "selected")):
        row = data["forecast"][origin]
        by_phase = dict(row[choice])
        if name == "resume_observed":
            by_phase["dense"] = row["examples"]["dense"] / data["history40"]["warm_ips"] / 3600
        startup = sum(times[p, compares[p]["decision"] if choice == "selected" else "A"]
                      for p in PHASES) / 3600
        cadence = row["pr40_cadence"]
        hours = sum(by_phase.values()) + startup + cadence["validation_hours"] + cadence["checkpoint_hours"]
        padded = hours * (1 + contingency)
        output[name] = dict(phase_hours=by_phase, setup_hours=startup, **cadence,
                            hours=hours, chip_hours=4 * hours, usd=chip_rate * 4 * hours,
                            reserve_hours=padded, reserve_usd=chip_rate * 4 * padded)
    return dict(chip_hour_usd=chip_rate, contingency_fraction=contingency, scenarios=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Verified report41.json")
    parser.add_argument("--usd-per-chip-hour", required=True, type=float)
    parser.add_argument("--reserve", required=True, type=float)
    parser.add_argument("--as-of", type=datetime.fromisoformat, required=True)
    parser.add_argument("--expires", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if any(t.tzinfo is None for t in (args.as_of, args.expires)):
        parser.error("Pass UTC offsets with timestamps")
    budget = forecast(json.loads(args.report.read_bytes()), args.usd_per_chip_hour, args.reserve)
    remaining = max(0., (args.expires - args.as_of).total_seconds() / 3600)
    budget.update(as_of=args.as_of.isoformat(), expires=args.expires.isoformat(),
                  available_hours=remaining, available_chip_hours=4 * remaining)
    print(json.dumps(budget, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
