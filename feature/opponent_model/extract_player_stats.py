# extract_player_stats.py
"""
Per-player stats from the raw_log_*.csv recordings.

    python -m feature.opponent_model.extract_player_stats [file.csv ...]

With no files it reads every raw_logs/raw_log_*.csv. Each file is one run, so
hands are extracted per file and then pooled. Each run is also written to
player_logs/<timestamp>/: kpis.csv plus one <player>.csv of actions each.
"""

import csv
import json
import sys
from pathlib import Path

from feature.evaluate_hand.hand_score import CATEGORY_NAME, best_score
from feature.opponent_model.extract_game_log import extract_actions_by_player, extract_game_log
from feature.opponent_model.record_hole_cards import load_hole_cards

RAW_LOG_DIR = Path(__file__).resolve().parent / "raw_logs"
PLAYER_LOG_DIR = Path(__file__).resolve().parent / "player_logs"
HAND_GROUPS_PATH = Path(__file__).resolve().parent / "poker_hand_groups.json"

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


_SUIT_IDX = {"H": 0, "D": 1, "C": 2, "S": 3}
_RANKS = {"A": 14, "K": 13, "Q": 12, "J": 11}


def _card(label):
    rank, suit = label[:-1], label[-1]
    return _RANKS.get(rank) or int(rank), _SUIT_IDX[suit]


def _load_hand_groups():
    """{'AKs': 1, ...} from poker_hand_groups.json (1 strongest .. 10 weakest)."""
    with open(HAND_GROUPS_PATH) as f:
        groups = json.load(f)["groups"]
    return {hand: g["group"] for g in groups for hand in g["hands"]}


def hand_group(hole):
    """Preflop group (1-10) of two hole card labels, or '' if unknown."""
    (r1, s1), (r2, s2) = sorted((_card(c) for c in hole), reverse=True)
    name = {14: "A", 13: "K", 12: "Q", 11: "J", 10: "T"}
    key = name.get(r1, str(r1)) + name.get(r2, str(r2))
    if r1 != r2:
        key += "s" if s1 == s2 else "o"
    return HAND_GROUPS.get(key, "")


HAND_GROUPS = _load_hand_groups()


def _actual_hand(hole, board):
    """Made-hand category of known hole cards plus the board at that moment."""
    cards = [_card(c) for c in hole + board]
    if len(cards) < 5:  # preflop: only a pocket pair is already a made hand
        return "pair" if _card(hole[0])[0] == _card(hole[1])[0] else "high_card"
    return CATEGORY_NAME[best_score(cards)[0]]


ACTION_FIELDS = [
    "hand_number", "hole_cards", "hand_group", "actual_hand", "seq", "street", "street_seq", "player_street_seq", "action", "amount", "target", "to_call",
    "pot_before", "pot_after", "stack_before", "stack_after", "board",
    "players_left", "inferred", "big_blind",
]
KPI_FIELDS = [
    "player", "hands_dealt", "vpip", "pfr", "aggression_factor", "fold_rate",
    "wtsd", "showdown_win_rate", "avg_raise_bb", "vpip_hands", "pfr_hands",
    "showdowns", "showdown_wins", "hands_won", "chips_won",
    *(f"total_{a}" for a in ACTIONS),
    *(f"{st.lower()}_{a}" for st in STREETS for a in ACTIONS),
]


def write_player_logs(raw_path, output_dir=PLAYER_LOG_DIR):
    """
    raw_log_<time>.csv -> player_logs/<time>/, holding kpis.csv (one row per
    player) and <player>.csv (every action that player took). Returns the run
    folder, or None (nothing written) if the recording holds no hands.
    """
    raw_path = Path(raw_path)
    hands = extract_game_log(load_states(raw_path))
    if not hands:
        return None
    actions = extract_actions_by_player(hands)
    run_dir = Path(output_dir) / raw_path.stem.replace("raw_log_", "", 1)
    run_dir.mkdir(parents=True, exist_ok=True)
    stats = stats_from_hands(hands)
    # id -> hole cards: showdown cards, plus the cards our own bots logged on
    # every hand (record_hole_cards.py), which covers their folds
    logged = load_hole_cards(raw_path)
    shown = {
        h["hand_number"]: {
            **{pid: cards for (n, pid), cards in logged.items() if n == h["hand_number"]},
            **h["showdown"],
        }
        for h in hands
    }
    big_blind = {h["hand_number"]: h["big_blind_amount"] for h in hands}

    with open(run_dir / "kpis.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=KPI_FIELDS)
        writer.writeheader()
        for pid, s in stats.items():
            row = {k: s[k] for k in KPI_FIELDS if k in s}
            row["player"] = pid
            for a in ACTIONS:
                row[f"total_{a}"] = s["totals"][a]
                for st in STREETS:
                    row[f"{st.lower()}_{a}"] = s["actions"][st][a]
            for k in ("vpip", "pfr", "aggression_factor", "fold_rate", "wtsd",
                      "showdown_win_rate", "avg_raise_bb"):
                row[k] = round(row[k], 3)
            writer.writerow(row)

    for pid in stats:
        player_actions = actions.get(pid, [])
        with open(run_dir / f"{pid}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ACTION_FIELDS)
            writer.writeheader()
            for a in player_actions:
                hole = shown[a["hand_number"]].get(pid, [])
                writer.writerow({
                    **{k: a[k] for k in ACTION_FIELDS if k in a},
                    "hole_cards": " ".join(hole),
                    "hand_group": hand_group(hole) if hole else "",
                    "actual_hand": _actual_hand(hole, a["board"]) if hole else "",
                    "board": " ".join(a["board"]),
                    "big_blind": big_blind[a["hand_number"]],
                })
    return run_dir


if __name__ == "__main__":
    for raw in sys.argv[1:] or sorted(RAW_LOG_DIR.glob("raw_log_*.csv")):
        out = write_player_logs(raw)
        print(f"{Path(raw).name} -> {out.relative_to(out.parent.parent) if out else 'no hands, skipped'}")
    print()
    stats = extract_player_stats_from_csv(sys.argv[1:] or None)
    print(f"{'player':<16}{'hands':>6}{'vpip':>7}{'pfr':>7}{'af':>7}{'fold':>7}{'wtsd':>7}{'sd_win':>8}{'avg_raise_bb':>14}")
    for pid, s in stats.items():
        print(f"{pid:<16}{s['hands_dealt']:>6}{s['vpip']:>7.2f}{s['pfr']:>7.2f}"
              f"{s['aggression_factor']:>7.2f}{s['fold_rate']:>7.2f}{s['wtsd']:>7.2f}"
              f"{s['showdown_win_rate']:>8.2f}{s['avg_raise_bb']:>14.2f}")
