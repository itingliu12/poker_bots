# write_game_log_csv.py

import csv
from pathlib import Path

from feature.opponent_model.extract_game_log import extract_game_log

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "evaluation" / "output"

ACTION_FIELDS = [
    "hand_number", "seq", "street", "player", "action", "amount", "target",
    "to_call", "pot_before", "pot_after", "stack_before", "stack_after",
    "board", "players_left", "inferred",
]
HAND_FIELDS = [
    "hand_number", "player", "start_stack", "is_dealer", "is_small_blind",
    "is_big_blind", "blind_posted", "blind_short", "showdown_cards", "won",
    "payout", "net", "ended_by", "pot", "board",
]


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
