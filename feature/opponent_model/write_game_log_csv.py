# write_game_log_csv.py
"""
CSV writers for the extracted game log.

    python -m feature.opponent_model.write_game_log_csv [raw_log.csv ...]

With no files, every raw_logs/raw_log_*.csv becomes game_log/game_log_*.csv.
"""

import csv
import sys
from pathlib import Path

from feature.opponent_model.extract_game_log import extract_game_log
from feature.opponent_model.extract_player_stats import RAW_LOG_DIR, load_states

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "evaluation" / "output"
GAME_LOG_DIR = Path(__file__).resolve().parent / "game_log"

HAND_CONTEXT = ["hand_number", "dealer", "small_blind", "big_blind", "ended_by"]

ACTION_FIELDS = [
    "hand_number", "seq", "street", "street_seq", "player_street_seq", "player", "action", "amount", "target",
    "to_call", "pot_before", "pot_after", "stack_before", "stack_after",
    "board", "players_left", "inferred",
]
HAND_FIELDS = [
    "hand_number", "player", "start_stack", "is_dealer", "is_small_blind",
    "is_big_blind", "blind_posted", "blind_short", "showdown_cards", "won",
    "payout", "net", "ended_by", "pot", "board",
]


def raw_log_to_game_log(raw_path, output_dir=GAME_LOG_DIR):
    """
    raw_log_<time>.csv -> game_log_<time>.csv: one row per action, each carrying
    its hand's dealer, blinds and how the hand ended. Returns the path written,
    or None (nothing written) if the recording holds no hands.
    """
    raw_path = Path(raw_path)
    hands = extract_game_log(load_states(raw_path))
    if not hands:
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / raw_path.name.replace("raw_log_", "game_log_", 1)
    fields = HAND_CONTEXT + [f for f in ACTION_FIELDS if f != "hand_number"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for hand in hands:
            for a in hand["actions"]:
                writer.writerow(
                    {**{k: hand[k] for k in HAND_CONTEXT}, **a, "board": " ".join(a["board"])}
                )
    return out_path


def write_game_log_csv(states_or_hands, output_dir=OUTPUT_DIR):
    """
    Write the run to CSV in feature/evaluation/output.

    action_log.csv: one row per action (every transaction of the hand).
    hand_log.csv: one row per player per hand (position, result, showdown).

    Accepts the raw state stream or the output of extract_game_log. Files are
    overwritten, so pass the whole run. Returns the two paths written, or None
    (and writes nothing) if the run has no hands.
    """
    hands = states_or_hands
    if not (isinstance(hands, list) and (not hands or "actions" in hands[0])):
        hands = extract_game_log(states_or_hands)

    if not hands:
        return None  # nothing was played: leave any existing CSVs untouched

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    action_path = output_dir / "action_log.csv"
    hand_path = output_dir / "hand_log.csv"

    with open(action_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ACTION_FIELDS)
        writer.writeheader()
        for hand in hands:
            for a in hand["actions"]:
                row = {k: a[k] for k in ACTION_FIELDS if k in a}
                row["hand_number"] = hand["hand_number"]
                row["board"] = " ".join(a["board"])
                writer.writerow(row)

    with open(hand_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HAND_FIELDS)
        writer.writeheader()
        board = {}
        for hand in hands:
            final = list(hand["board"].values())[-1:] or [[]]
            for pid, start in hand["players"].items():
                posted, short = "", ""
                if pid == hand["small_blind"]:
                    posted, short = hand["small_blind_posted"], hand["small_blind_short"]
                elif pid == hand["big_blind"]:
                    posted, short = hand["big_blind_posted"], hand["big_blind_short"]
                writer.writerow({
                    "hand_number": hand["hand_number"],
                    "player": pid,
                    "start_stack": start,
                    "is_dealer": pid == hand["dealer"],
                    "is_small_blind": pid == hand["small_blind"],
                    "is_big_blind": pid == hand["big_blind"],
                    "blind_posted": posted,
                    "blind_short": short,
                    "showdown_cards": " ".join(hand["showdown"].get(pid, [])),
                    "won": pid in hand["winners"],
                    "payout": hand["payouts"].get(pid, 0),
                    "net": hand["net"].get(pid, 0),
                    "ended_by": hand["ended_by"],
                    "pot": hand["pot"],
                    "board": " ".join(final[0]),
                })

    return action_path, hand_path


if __name__ == "__main__":
    for raw in sys.argv[1:] or sorted(RAW_LOG_DIR.glob("raw_log_*.csv")):
        out = raw_log_to_game_log(raw)
        print(f"{Path(raw).name} -> {out.name if out else 'no hands, skipped'}")
