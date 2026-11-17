# collect_statistics.py
"""
Result records and the statistics computed from them.

Every data source (tournament_runner, live_runner, analyze_logs) produces the
same three record types, so the statistics below never care where a hand was
played:

  hands.csv      one row per player per hand (net chips, showdown, win)
  decisions.csv  one row per decision a bot made (action, time taken)
  games.csv      one row per game (seed, seat order, status, errors)
  rejections.csv one row per action the engine refused: the attempted action,
                 the engine's reason and the fallback action that was applied

Definitions used throughout:
  net          chips at the end of the hand minus chips at its start
  won          the player received part of the pot (split pots count)
  showdown     the player reached showdown (more than one player left at payout)
  BB/100       big blinds won per 100 hands = sum(net / big_blind) / hands * 100
  game win     finishing a game with the most chips; ties share the win
"""

import csv
import math
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent / "results"

HAND_FIELDS = [
    "experiment_id", "game_id", "seed", "hand_number", "player", "strategy", "seat",
    "start_stack", "end_stack", "net", "big_blind", "won", "showdown", "showdown_won",
    "ended_by",
]
DECISION_FIELDS = [
    "experiment_id", "game_id", "hand_number", "player", "strategy", "street",
    "action", "amount", "decision_ms", "valid",
]
GAME_FIELDS = [
    "experiment_id", "game_id", "seed", "rotation", "seat_order", "hands_played",
    "status", "error", "duration_s",
]
REJECTION_FIELDS = [
    "experiment_id", "game_id", "hand_number", "player", "strategy", "street",
    "attempted_action", "attempted_amount", "reason", "fallback_action",
]
BOOL_FIELDS = ("won", "showdown", "showdown_won", "valid")

# Two-sided 95% Student-t critical values.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
    23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045,
    30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}


def t_critical_95(df):
    """Two-sided 95% t critical value for `df` degrees of freedom. Between
    table entries the smaller df is used, which gives a slightly wider
    (conservative) interval."""
    if df < 1:
        return math.nan
    return _T95[max(k for k in _T95 if k <= df)]


# --- CSV storage -------------------------------------------------------------

def append_rows(path, fields, rows):
    """Append rows to a CSV, writing the header if the file is new. Refuses to
    append to a file whose header differs, so old results are never mixed with
    a different layout."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != list(fields):
            raise ValueError(f"{path} has columns {header}, expected {list(fields)}")
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    return path


def keep_rows(path, fields, keep):
    """Rewrite a results CSV keeping only complete rows for which keep(row) is
    true. Used by --resume to drop rows of a game that was interrupted while
    being written, including a cut-off last line. Returns the number dropped."""
    path = Path(path)
    if not path.exists():
        return 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(fields):
            raise ValueError(f"{path} has columns {reader.fieldnames}, expected {list(fields)}")
        rows = list(reader)
    good = [r for r in rows if None not in r.values() and None not in r and keep(r)]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(good)
    tmp.replace(path)
    return len(rows) - len(good)


def load_csv(path, fields=None):
    """Read a results CSV as a DataFrame (empty, with `fields` as columns, if
    the file does not exist). Boolean columns are parsed from True/False."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=fields or [])
    df = pd.read_csv(path)
    for col in BOOL_FIELDS:
        if col in df.columns and df[col].dtype != bool:
            df[col] = df[col].astype(str).str.lower().isin(("true", "1"))
    return df


def load_experiment(experiment_dir):
    """(hands, decisions, games) DataFrames from one results/<experiment_id>/."""
    d = Path(experiment_dir)
    return (
        load_csv(d / "hands.csv", HAND_FIELDS),
        load_csv(d / "decisions.csv", DECISION_FIELDS),
        load_csv(d / "games.csv", GAME_FIELDS),
    )


# --- Statistics --------------------------------------------------------------

def _ratio(num, den):
    return num / den if den else math.nan


def ratio_ci95(totals, counts):
    """
    Half-width of the 95% CI of sum(totals) / sum(counts), where each game
    contributes one (total, count) pair. Games, not hands, are the independent
    units, and games differ in length (a player who busts plays fewer hands),
    so this uses the ratio-estimator variance
        var(R) = k/(k-1) * sum((total_i - R * count_i)^2) / sum(count_i)^2
    over k games. With equal counts it equals the usual CI of the per-game mean.
    """
    k = len(totals)
    n = sum(counts)
    if k < 2 or not n:
        return math.nan
    r = sum(totals) / n
    resid = sum((t - r * c) ** 2 for t, c in zip(totals, counts))
    return t_critical_95(k - 1) * math.sqrt(k / (k - 1) * resid) / n


def seed_key(game_ids):
    """Tournament game ids are "s<seed>-r<rotation>"; the seat rotations of one
    seed share its cards, so they are grouped. Other ids are left as they are."""
    return pd.Series(game_ids).astype(str).str.replace(r"-r\d+$", "", regex=True).values


def _clustered_ci(per_game):
    """95% CI half-width of pooled BB/100, treating each seed as one unit."""
    seeds = per_game.groupby(seed_key(per_game["game_id"]))[["net_bb", "hands"]].sum()
    return ratio_ci95(list(seeds["net_bb"]), list(seeds["hands"])) * 100


def game_results(hands, by="strategy"):
    """
    One row per (experiment_id, game_id, `by`) with: hands, net, net_bb,
    bb_per_100 and game_win (1 for the chip leader, shared on ties, summed
    over seats when several seats use the same strategy).
    """
    if hands.empty:
        return pd.DataFrame(
            columns=["experiment_id", "game_id", by, "hands", "net", "net_bb",
                     "bb_per_100", "game_win"]
        )
    h = hands.assign(net_bb=hands["net"] / hands["big_blind"])
    keys = ["experiment_id", "game_id"]
    players = (
        h.groupby(keys + ["player"], sort=False)
        .agg(strategy=("strategy", "first"), hands=("net", "size"),
             net=("net", "sum"), net_bb=("net_bb", "sum"))
        .reset_index()
    )
    best = players.groupby(keys)["net"].transform("max")
    leaders = (players["net"] == best).groupby([players[k] for k in keys]).transform("sum")
    players["game_win"] = (players["net"] == best) / leaders

    games = (
        players.groupby(keys + [by], sort=False)
        .agg(hands=("hands", "sum"), net=("net", "sum"),
             net_bb=("net_bb", "sum"), game_win=("game_win", "sum"))
        .reset_index()
    )
    games["bb_per_100"] = games["net_bb"] / games["hands"] * 100
    return games


def summarize(hands, decisions=None, by="strategy"):
    """
    Performance table, one row per `by` value ("strategy" or "player").

    Columns: games, hands, hands_won, hand_win_rate, game_wins, game_win_rate,
    total_net, avg_net_per_hand, avg_net_per_game, bb_per_100 (pooled over all
    hands), bb_per_100_sd (spread of per-game BB/100), bb_per_100_ci95
    (half-width of the 95% CI of bb_per_100, see ratio_ci95; the seat rotations
    of a seed count as one unit), showdowns, showdown_rate,
    showdown_wins, showdown_win_rate and, when decisions are given,
    decisions, avg_decision_ms, max_decision_ms, invalid_actions.
    """
    if hands.empty:
        return pd.DataFrame()
    h = hands.assign(net_bb=hands["net"] / hands["big_blind"])
    rows = []
    games = game_results(hands, by)
    for name, g in h.groupby(by, sort=True):
        per_game = games[games[by] == name]
        n_games, n_hands = len(per_game), len(g)
        sd = per_game["bb_per_100"].std(ddof=1) if n_games > 1 else math.nan
        showdowns = int(g["showdown"].sum())
        sd_wins = int(g["showdown_won"].sum())
        rows.append({
            by: name,
            "games": n_games,
            "hands": n_hands,
            "hands_won": int(g["won"].sum()),
            "hand_win_rate": _ratio(g["won"].sum(), n_hands),
            "game_wins": float(per_game["game_win"].sum()),
            "game_win_rate": _ratio(per_game["game_win"].sum(), n_games),
            "total_net": int(g["net"].sum()),
            "avg_net_per_hand": _ratio(g["net"].sum(), n_hands),
            "avg_net_per_game": _ratio(g["net"].sum(), n_games),
            "bb_per_100": _ratio(g["net_bb"].sum(), n_hands) * 100,
            "bb_per_100_sd": sd,
            "bb_per_100_ci95": _clustered_ci(per_game),
            "showdowns": showdowns,
            "showdown_rate": _ratio(showdowns, n_hands),
            "showdown_wins": sd_wins,
            "showdown_win_rate": _ratio(sd_wins, showdowns),
        })
    table = pd.DataFrame(rows)

    if decisions is not None and not decisions.empty:
        d = (
            decisions.groupby(by)
            .agg(decisions=("action", "size"),
                 avg_decision_ms=("decision_ms", "mean"),
                 max_decision_ms=("decision_ms", "max"),
                 invalid_actions=("valid", lambda v: int((~v.astype(bool)).sum())))
            .reset_index()
        )
        table = table.merge(d, on=by, how="left")
    return table


def paired_comparison(games, baseline, candidate, metric="bb_per_100", by="strategy"):
    """
    Compare two strategies game by game. Games are paired on game_id, which
    encodes the seed and seat rotation, so both strategies faced the same cards
    from the same seats (in the same experiment, or in two experiments run with
    the same config shape). Returns a dict with n, means, the mean difference
    (candidate - baseline), its sd, standard error, 95% CI, t statistic,
    how many games the candidate did better in, and `significant` (the CI
    excludes zero).
    """
    b = games[games[by] == baseline].groupby("game_id")[metric].mean()
    c = games[games[by] == candidate].groupby("game_id")[metric].mean()
    paired = pd.concat({"baseline": b, "candidate": c}, axis=1, join="inner")
    diff = paired["candidate"] - paired["baseline"]
    n = len(diff)
    mean = diff.mean() if n else math.nan
    sd = diff.std(ddof=1) if n > 1 else math.nan
    se = sd / math.sqrt(n) if n > 1 else math.nan
    half = t_critical_95(n - 1) * se if n > 1 else math.nan
    lo, hi = mean - half, mean + half
    return {
        "baseline": baseline,
        "candidate": candidate,
        "metric": metric,
        "paired_games": n,
        "baseline_mean": paired["baseline"].mean() if n else math.nan,
        "candidate_mean": paired["candidate"].mean() if n else math.nan,
        "mean_difference": mean,
        "sd_difference": sd,
        "std_error": se,
        "ci95_low": lo,
        "ci95_high": hi,
        "t_statistic": mean / se if se and not math.isnan(se) else math.nan,
        "candidate_better_games": int((diff > 0).sum()),
        "significant": bool(n > 1 and (lo > 0 or hi < 0)),
    }
