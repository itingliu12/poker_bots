# extract_player_stats.py
"""
Per-player stats from the raw_log_*.csv recordings.

    python -m feature.opponent_model.extract_player_stats [file.csv ...]

With no files it reads every raw_logs/raw_log_*.csv. Each file is one run, so
hands are extracted per file and then pooled.
"""

import csv
import json
import sys
from pathlib import Path

from feature.opponent_model.extract_game_log import extract_game_log

RAW_LOG_DIR = Path(__file__).resolve().parent / "raw_logs"

ACTIONS = ("fold", "check", "call", "raise")
STREETS = ("PREFLOP", "FLOP", "TURN", "RIVER")


def _new_player(name):
    return {
        "name": name,
        "hands_dealt": 0,
        "vpip_hands": 0,
        "pfr_hands": 0,
        "actions": {s: dict.fromkeys(ACTIONS, 0) for s in STREETS},
        "raise_targets": [],  # (street, target, big_blind)
        "showdowns": 0,
        "showdown_wins": 0,
        "showdown_cards": [],  # (hand_number, [labels])
        "chips_won": 0,
        "hands_won": 0,
    }


def load_states(path):
    """State messages from one raw_log CSV, read from its `message` column."""
    with open(path, newline="") as f:
        messages = (json.loads(row["message"]) for row in csv.DictReader(f))
        return [m for m in messages if m.get("type") == "state"]


def extract_player_stats_from_csv(paths=None):
    """Stats pooled over raw_log CSVs (default: every one in raw_logs/)."""
    paths = sorted(paths or RAW_LOG_DIR.glob("raw_log_*.csv"))
    hands = [h for path in paths for h in extract_game_log(load_states(path))]
    return stats_from_hands(hands)


def extract_player_stats(states):
    """
    Per-player stats for the run, built from extract_game_log.

    `states` is the full ordered stream of server state snapshots (payloads or
    full messages). Returns {player_id: stats}. Raw counts are kept, plus
    derived rates: vpip, pfr, aggression_factor, fold_rate, wtsd,
    showdown_win_rate, avg_raise_bb.
    """
    return stats_from_hands(extract_game_log(states))


def stats_from_hands(hands):
    players = {}
    for hand in hands:
        for pid in hand["players"]:
            players.setdefault(pid, _new_player(pid))["hands_dealt"] += 1

        voluntary, raised = set(), set()
        for a in hand["actions"]:
            s = players[a["player"]]
            s["actions"][a["street"]][a["action"]] += 1
            if a["action"] == "raise":
                s["raise_targets"].append((a["street"], a["target"], hand["big_blind_amount"]))
            if a["street"] == "PREFLOP":
                if a["action"] == "raise":
                    raised.add(a["player"])
                if a["action"] == "raise" or (a["action"] == "call" and a["amount"] > 0):
                    voluntary.add(a["player"])
        for pid in voluntary:
            players[pid]["vpip_hands"] += 1
        for pid in raised:
            players[pid]["pfr_hands"] += 1

        for pid, cards in hand["showdown"].items():
            s = players[pid]
            s["showdowns"] += 1
            s["showdown_wins"] += pid in hand["winners"]
            s["showdown_cards"].append((hand["hand_number"], cards))
        for pid, chips in hand["payouts"].items():
            players[pid]["chips_won"] += chips
            players[pid]["hands_won"] += 1

    for s in players.values():
        _add_rates(s)
    return players


def _add_rates(s):
    totals = {a: sum(s["actions"][st][a] for st in STREETS) for a in ACTIONS}
    acted = sum(totals.values())
    dealt = s["hands_dealt"]
    s["totals"] = totals
    s["vpip"] = s["vpip_hands"] / dealt if dealt else 0.0
    s["pfr"] = s["pfr_hands"] / dealt if dealt else 0.0
    s["aggression_factor"] = (
        totals["raise"] / totals["call"] if totals["call"] else float(totals["raise"])
    )
    s["fold_rate"] = totals["fold"] / acted if acted else 0.0
    s["wtsd"] = s["showdowns"] / dealt if dealt else 0.0
    s["showdown_win_rate"] = (
        s["showdown_wins"] / s["showdowns"] if s["showdowns"] else 0.0
    )
    s["avg_raise_bb"] = (
        sum(t / bb for _, t, bb in s["raise_targets"]) / len(s["raise_targets"])
        if s["raise_targets"]
        else 0.0
    )


if __name__ == "__main__":
    stats = extract_player_stats_from_csv(sys.argv[1:] or None)
    print(f"{'player':<16}{'hands':>6}{'vpip':>7}{'pfr':>7}{'af':>7}{'fold':>7}{'wtsd':>7}{'sd_win':>8}{'avg_raise_bb':>14}")
    for pid, s in stats.items():
        print(f"{pid:<16}{s['hands_dealt']:>6}{s['vpip']:>7.2f}{s['pfr']:>7.2f}"
              f"{s['aggression_factor']:>7.2f}{s['fold_rate']:>7.2f}{s['wtsd']:>7.2f}"
              f"{s['showdown_win_rate']:>8.2f}{s['avg_raise_bb']:>14.2f}")
