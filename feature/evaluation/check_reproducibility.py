# check_reproducibility.py
"""
Check that two runs of the same experiment produced identical results.

    python -m feature.evaluation.check_reproducibility RUN_A RUN_B

RUN_A / RUN_B are results folders (or experiment ids in results/). The configs
must be identical apart from experiment_id. Every row of games.csv, hands.csv,
decisions.csv and rejections.csv must match in the same order; only the
columns that are expected to differ between runs are ignored:

  experiment_id              the run's own name
  decision_ms, duration_s    wall-clock timings (machine load), never seeded

Exit code 0 when everything matches, 1 otherwise.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from feature.evaluation.collect_statistics import RESULTS_DIR

FILES = ("games.csv", "hands.csv", "decisions.csv", "rejections.csv")
IGNORED = {"experiment_id", "decision_ms", "duration_s"}


def _rows(path):
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return [{k: v for k, v in r.items() if k not in IGNORED} for r in csv.DictReader(f)]


def compare_runs(dir_a, dir_b):
    """{file: message}, where the message starts with "identical" when the
    file matches."""
    a, b = Path(dir_a), Path(dir_b)
    report = {}
    cfg_a, cfg_b = (json.loads((d / "config.json").read_text()) for d in (a, b))
    cfg_a.pop("experiment_id"), cfg_b.pop("experiment_id")
    report["config.json"] = "identical" if cfg_a == cfg_b else "DIFFERENT settings"
    for name in FILES:
        ra, rb = _rows(a / name), _rows(b / name)
        if ra is None or rb is None:
            report[name] = "missing in " + " and ".join(
                str(d.name) for d, r in ((a, ra), (b, rb)) if r is None)
            continue
        if ra == rb:
            report[name] = f"identical ({len(ra)} rows)"
            continue
        first = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), min(len(ra), len(rb)))
        detail = f"{len(ra)} vs {len(rb)} rows; first difference at row {first + 1}"
        if first < min(len(ra), len(rb)):
            cols = [k for k in ra[first] if ra[first][k] != rb[first].get(k)]
            detail += f" in {cols}"
        report[name] = "DIFFERENT: " + detail
    return report


def identical(report):
    return all(v.startswith("identical") for v in report.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare two runs of the same experiment.")
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    args = parser.parse_args(argv)
    dirs = [Path(r) if Path(r).exists() else RESULTS_DIR / r for r in (args.run_a, args.run_b)]
    report = compare_runs(*dirs)
    for name, msg in report.items():
        print(f"{name:15} {msg}")
    ok = identical(report)
    print("REPRODUCED: all results identical" if ok else "NOT REPRODUCED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
