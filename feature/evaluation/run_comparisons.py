# run_comparisons.py
"""
Every paired comparison in the report, in one place.

    python -m feature.evaluation.run_comparisons [--results-dir DIR]

Each entry is (name, baseline experiment, baseline strategy, candidate
experiment, candidate strategy) and is written to
results/comparisons/<name>.csv by compare_strategies.compare. Comparisons whose
experiments have not been run are skipped with a message.
"""

import argparse
from pathlib import Path

from feature.evaluation.collect_statistics import RESULTS_DIR
from feature.evaluation.compare_strategies import compare, describe

COMPARISONS = [
    # Method check: identical strategies must differ by exactly zero
    ("call_station_B_vs_call_station_A", "aa_sanity", "call_station_A", "aa_sanity", "call_station_B"),
    # Opponent model, on the old baseline and on the live policy
    ("field_model_vs_baseline", "field_baseline", "team_bot_no_model", "field_model", "team_bot"),
    ("head_to_head_model_vs_no_model", "head_to_head", "team_bot_no_model", "head_to_head", "team_bot"),
    ("field_staged_model_vs_no_model", "field_staged_no_model", "staged_bot_no_model", "field_staged", "staged_bot"),
    ("head_to_head_staged_model_vs_no_model", "head_to_head_staged", "staged_bot_no_model",
     "head_to_head_staged", "staged_bot"),
    ("field_street_model_vs_no_model", "field_street_no_model", "street_bot_no_model", "field_street", "street_bot"),
    # Raising strategies vs the old baseline
    ("field_staged_vs_baseline", "field_baseline", "team_bot_no_model", "field_staged", "staged_bot"),
    ("field_staged_vs_team_bot", "field_model", "team_bot", "field_staged", "staged_bot"),
    ("field_street_vs_baseline", "field_baseline", "team_bot_no_model", "field_street", "street_bot"),
    ("field_street_vs_team_bot", "field_model", "team_bot", "field_street", "street_bot"),
    ("head_to_head_staged_vs_team_bot", "head_to_head_upgrade", "team_bot", "head_to_head_upgrade", "staged_bot"),
    ("heads_up_raise_bot_staged_vs_team_bot", "heads_up_raise_bot", "team_bot",
     "heads_up_raise_bot_staged", "staged_bot"),
    ("heads_up_raise_bot_street_vs_team_bot", "heads_up_raise_bot", "team_bot",
     "heads_up_raise_bot_street", "street_bot"),
    # The two raising strategies against each other
    ("field_street_vs_staged", "field_staged", "staged_bot", "field_street", "street_bot"),
    ("head_to_head_street_vs_staged", "head_to_head_ai_strategies", "staged_bot",
     "head_to_head_ai_strategies", "street_bot"),
    # Monte Carlo budget
    ("field_staged_1000_vs_500", "field_staged", "staged_bot", "field_staged_1000", "staged_bot_1000"),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write every paired comparison used in the report.")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)
    root = Path(args.results_dir)
    out_dir = root / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, base_exp, base, cand_exp, cand in COMPARISONS:
        missing = [e for e in (base_exp, cand_exp) if not (root / e / "games.csv").exists()]
        if missing:
            print(f"{name}: skipped, not run yet: {', '.join(missing)}")
            continue
        table = compare(root / base_exp, base, root / cand_exp, cand)
        table.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"{name}:")
        for _, row in table.iterrows():
            print("  " + describe(row))


if __name__ == "__main__":
    main()
