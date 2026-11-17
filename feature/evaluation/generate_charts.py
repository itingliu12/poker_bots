# generate_charts.py
"""
Tables and charts for one experiment, built only from its recorded CSVs.

    python -m feature.evaluation.generate_charts EXPERIMENT_ID [EXPERIMENT_ID ...]

Writes into results/<experiment_id>/:
  strategy_comparison.csv  the per-strategy performance table
  strategy_comparison.md   the same table, rounded, for reports
  win_rate_chart.png       hand win rate and game win rate per strategy
  chip_profit_chart.png    average chips won per game (95% CI)
  bb100_chart.png          pooled BB/100 per strategy (95% CI)
  trend_chart.png          running BB/100 as games accumulate
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402

from feature.evaluation.collect_statistics import (  # noqa: E402
    RESULTS_DIR,
    game_results,
    load_experiment,
    seed_key,
    summarize,
    t_critical_95,
)

TABLE_COLUMNS = [
    "strategy", "games", "hands", "hand_win_rate", "game_win_rate", "total_net",
    "avg_net_per_game", "bb_per_100", "bb_per_100_ci95", "showdown_rate",
    "showdown_win_rate", "avg_decision_ms", "invalid_actions",
]


def markdown_table(df):
    """A DataFrame as a Markdown table (NaN shown as blank)."""
    cells = df.astype(object).where(df.notna(), "")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in cells.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _ok_hands(exp_dir):
    hands, decisions, games = load_experiment(exp_dir)
    if not games.empty:
        ok = set(games.loc[games["status"] == "ok", "game_id"])
        hands = hands[hands["game_id"].isin(ok)]
        decisions = decisions[decisions["game_id"].isin(ok)] if not decisions.empty else decisions
    return hands, decisions


def _title(ax, exp_id, text, n_games, n_hands):
    ax.set_title(f"{text}\n{exp_id} ({n_games} games, {n_hands} player-hands)", fontsize=10)


def _ci(series):
    n = len(series)
    return t_critical_95(n - 1) * series.std(ddof=1) / n ** 0.5 if n > 1 else 0.0


def generate(exp_dir):
    exp_dir = Path(exp_dir)
    exp_id = exp_dir.name
    hands, decisions = _ok_hands(exp_dir)
    if hands.empty:
        raise ValueError(f"{exp_dir} has no completed games")
    table = summarize(hands, decisions)
    table = table[[c for c in TABLE_COLUMNS if c in table.columns]]
    table = table.sort_values("bb_per_100", ascending=False)
    table.to_csv(exp_dir / "strategy_comparison.csv", index=False)
    (exp_dir / "strategy_comparison.md").write_text(markdown_table(table.round(3)))

    games = game_results(hands)
    order = list(table["strategy"])
    n_games = games["game_id"].nunique()
    n_hands = len(hands)
    written = []

    # Win rates
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(order))
    t = table.set_index("strategy").loc[order]
    ax.bar([i - 0.2 for i in x], t["hand_win_rate"] * 100, 0.4, label="hands won")
    ax.bar([i + 0.2 for i in x], t["game_win_rate"] * 100, 0.4, label="games won (chip leader)")
    ax.set_xticks(list(x), order, rotation=15)
    ax.set_ylabel("win rate (%)")
    ax.legend()
    _title(ax, exp_id, "Win rate by strategy", n_games, n_hands)
    written.append(_save(fig, exp_dir / "win_rate_chart.png"))

    # Chip profit per game and pooled BB/100, both with 95% CIs in which the
    # seat rotations of a seed (same cards) count as one observation
    per_seed = (games.assign(seed=seed_key(games["game_id"]))
                .groupby(["strategy", "seed"])["net"].mean().groupby("strategy"))
    for values, cis, ylabel, title, name in (
        (per_seed.mean().loc[order], per_seed.apply(_ci).loc[order],
         "average chips won per game", "Average chip profit per game", "chip_profit_chart.png"),
        (t["bb_per_100"], t["bb_per_100_ci95"].fillna(0),
         "big blinds won per 100 hands", "BB/100 by strategy", "bb100_chart.png"),
    ):
        means = values
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = ["tab:green" if v >= 0 else "tab:red" for v in means]
        ax.bar(order, means, yerr=cis, capsize=5, color=colors)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=15)
        _title(ax, exp_id, f"{title} (error bars: 95% CI)", n_games, n_hands)
        written.append(_save(fig, exp_dir / name))

    # Running BB/100 over games in play order
    order_of_games = {g: i for i, g in enumerate(dict.fromkeys(hands["game_id"]))}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for strategy in order:
        s = games[games["strategy"] == strategy].copy()
        s["idx"] = s["game_id"].map(order_of_games)
        s = s.sort_values("idx")
        running = s["net_bb"].cumsum() / s["hands"].cumsum() * 100
        ax.plot(range(1, len(s) + 1), running, label=strategy)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("games played")
    ax.set_ylabel("cumulative BB/100")
    ax.legend(fontsize=8)
    _title(ax, exp_id, "BB/100 trend as games accumulate", n_games, n_hands)
    written.append(_save(fig, exp_dir / "trend_chart.png"))
    return table, written


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tables and charts for experiments.")
    parser.add_argument("experiments", nargs="+", help="experiment ids (folders in results/)")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)
    for exp in args.experiments:
        table, written = generate(Path(args.results_dir) / exp)
        print(table.round(3).to_string(index=False))
        for path in written:
            print("Saved", path)


if __name__ == "__main__":
    main()
