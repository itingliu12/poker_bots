# compare_strategies.py
"""
Baseline vs improved strategy, game by game under identical conditions.

    # both strategies seated in the same experiment (head to head)
    python -m feature.evaluation.compare_strategies EXP --baseline A --candidate B

    # same opponents, cards and seats, one experiment per strategy
    python -m feature.evaluation.compare_strategies EXP_A --baseline A \
        --candidate-experiment EXP_B --candidate B

By default results are paired per seed, with all seat rotations of the seed
combined, so both sides were dealt the same cards from every seat
(--pair-by game pairs single games instead). For each metric the paired mean difference
(candidate - baseline), its 95% confidence interval and t statistic are
reported; the difference is called significant when the interval excludes 0.

Writes results/comparisons/<name>.csv and prints the table. Experiments run
with different settings are refused, since their games are not comparable.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from feature.evaluation.collect_statistics import (
    RESULTS_DIR,
    game_results,
    load_experiment,
    paired_comparison,
    seed_key,
)

METRICS = ("bb_per_100", "net", "game_win")
# Settings that must match for two experiments' games to be paired
MATCHING_SETTINGS = ("num_seeds", "base_seed", "hands_per_game", "starting_stack",
                     "small_blind", "big_blind", "rotate_seats")


def _settings(exp_dir):
    path = Path(exp_dir) / "config.json"
    if not path.exists():
        return None
    cfg = json.loads(path.read_text())
    return {k: cfg.get(k) for k in MATCHING_SETTINGS} | {"seats": len(cfg.get("seats", []))}


def by_seed(games):
    """Combine the seat rotations of each seed into one observation per
    strategy. Rotations of a seed share the same cards, so they are not
    independent samples; summing them is the duplicate-poker estimate in which
    each strategy has played every seat on those cards."""
    g = games.assign(game_id=seed_key(games["game_id"]))
    out = (g.groupby(["game_id", "strategy"], sort=False)
           .agg(hands=("hands", "sum"), net=("net", "mean"), net_bb=("net_bb", "sum"),
                game_win=("game_win", "mean"))
           .reset_index())
    out["bb_per_100"] = out["net_bb"] / out["hands"] * 100
    return out


def compare(baseline_dir, baseline, candidate_dir, candidate, metrics=METRICS, pair_by="seed"):
    """DataFrame with one paired_comparison row per metric. pair_by="seed"
    (default) pairs whole seeds, all rotations combined; "game" pairs single
    games."""
    a, b = _settings(baseline_dir), _settings(candidate_dir)
    if Path(baseline_dir) != Path(candidate_dir) and a != b:
        raise ValueError(f"experiments were run with different settings:\n  {a}\n  {b}")
    hands_a, _, games_a = load_experiment(baseline_dir)
    hands_b, _, games_b = load_experiment(candidate_dir)
    ok = set(games_a.loc[games_a["status"] == "ok", "game_id"]) & set(
        games_b.loc[games_b["status"] == "ok", "game_id"])
    results_a = game_results(hands_a[hands_a["game_id"].isin(ok)])
    results_b = game_results(hands_b[hands_b["game_id"].isin(ok)])
    for name, df in ((baseline, results_a), (candidate, results_b)):
        if name not in set(df["strategy"]):
            raise KeyError(f"strategy {name!r} not found; have {sorted(set(df['strategy']))}")
    games = pd.concat([results_a[results_a["strategy"] == baseline],
                       results_b[results_b["strategy"] == candidate]])
    if pair_by == "seed":
        games = by_seed(games)
    rows = [paired_comparison(games, baseline, candidate, m) for m in metrics]
    table = pd.DataFrame(rows).rename(columns={"paired_games": "pairs"})
    table.insert(3, "pair_by", pair_by)
    table.insert(0, "candidate_experiment", Path(candidate_dir).name)
    table.insert(0, "baseline_experiment", Path(baseline_dir).name)
    return table


def describe(row):
    """One plain-language sentence for a comparison row."""
    verdict = ("a statistically significant difference" if row["significant"]
               else "no statistically significant difference")
    return (
        f"{row['candidate']} vs {row['baseline']} on {row['metric']}: mean difference "
        f"{row['mean_difference']:+.2f} (95% CI {row['ci95_low']:+.2f} to {row['ci95_high']:+.2f}) "
        f"over {row['pairs']} paired {row['pair_by']}s; {row['candidate']} did better in "
        f"{row['candidate_better_games']} of them; {verdict}."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Paired baseline vs candidate comparison.")
    parser.add_argument("experiment", help="baseline experiment id (folder in results/)")
    parser.add_argument("--baseline", required=True, help="baseline strategy name")
    parser.add_argument("--candidate", required=True, help="candidate strategy name")
    parser.add_argument("--candidate-experiment", help="default: same as the baseline experiment")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--name", help="output file name (default: <candidate>_vs_<baseline>)")
    parser.add_argument("--pair-by", choices=("seed", "game"), default="seed",
                        help="seed (default): all seat rotations of a seed form one pair")
    args = parser.parse_args(argv)

    root = Path(args.results_dir)
    table = compare(root / args.experiment, args.baseline,
                    root / (args.candidate_experiment or args.experiment), args.candidate,
                    pair_by=args.pair_by)
    out = root / "comparisons" / f"{args.name or f'{args.candidate}_vs_{args.baseline}'}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    for _, row in table.iterrows():
        print(describe(row))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
