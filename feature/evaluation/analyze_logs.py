# analyze_logs.py
"""
Statistics for games already played on the live server, from the raw logs that
bot_client.py / record_raw_log.py save in feature/opponent_model/raw_logs/.

    python -m feature.evaluation.analyze_logs [raw_log.csv ...] [--experiment live_logs]

Each raw log is one server session and is treated as one game (stacks carry
over between hands within a session). Writes results/<experiment>/hands.csv,
games.csv and summary_by_player.csv / summary_by_strategy.csv. Decision times
are not in the logs, so decisions.csv is not written.

Reuses the team's parser (feature.opponent_model.extract_game_log); the logs
themselves are only read.
"""

import argparse
import re
from pathlib import Path

from feature.evaluation.collect_statistics import (
    GAME_FIELDS,
    HAND_FIELDS,
    RESULTS_DIR,
    append_rows,
    load_csv,
    summarize,
)
from feature.opponent_model.extract_game_log import extract_game_log, iter_unique_states
from feature.opponent_model.record_raw_log import RAW_LOG_DIR, load_raw_log

# Player ids seen on the live table -> the strategy that player runs.
# Anything unmatched keeps its id as the strategy name.
LIVE_STRATEGIES = [
    (r"^(csc4444-bot-j|Lao_of_Probabilities)$", "team_bot"),  # old id, current id
    (r"^demo-bot-\d+$", "call_station"),
    (r"^raise-bot", "raise_bot"),
]


def strategy_of(player_id):
    for pattern, name in LIVE_STRATEGIES:
        if re.search(pattern, player_id):
            return name
    return player_id


def dealt_in(states):
    """{hand_number: set of player ids dealt cards}, from the deal snapshot.
    A seat that is disconnected or bust stays in the broadcast but gets no
    cards, and must not be counted as playing the hand."""
    dealt = {}
    for s in iter_unique_states(states):
        action = s.get("last_action") or {}
        if action.get("type") == "deal" and s["hand_number"] not in dealt:
            dealt[s["hand_number"]] = {p["id"] for p in s["players"] if len(p["hole_cards"]) == 2}
    return dealt


def payout_contenders(states):
    """{hand_number: set of players still in the hand when it was paid}.

    More than one means the hand went to showdown. This is read from the
    `folded` flags of the payout snapshot rather than from a SHOWDOWN phase,
    because only the newer server build broadcasts a SHOWDOWN snapshot;
    ai-poker-server-master goes straight from the last action to WAITING."""
    dealt = dealt_in(states)
    contenders = {}
    for s in iter_unique_states(states):
        action = s.get("last_action") or {}
        if action.get("type") == "payout" and s["phase"] == "WAITING":
            num = s["hand_number"]
            contenders[num] = {p["id"] for p in s["players"]
                               if not p["folded"] and p["id"] in dealt.get(num, ())}
    return contenders


def payout_stacks(states):
    """{hand_number: {player_id: stack}} after each hand is paid.

    Net chips are taken from these server-reported stacks rather than from
    extract_game_log's `net`, which does not count an uncalled bet returned to
    the raiser and so under-reports the raiser's profit in those hands.

    The server sends a SHOWDOWN snapshot before crediting the pot and a WAITING
    one after it, both with a payout action, so only WAITING is used. Its `bet`
    fields can still hold the final round's bets, so only `stack` is read."""
    stacks = {}
    for s in iter_unique_states(states):
        action = s.get("last_action") or {}
        if action.get("type") == "payout" and s["phase"] == "WAITING":
            stacks[s["hand_number"]] = {p["id"]: p["stack"] for p in s["players"]}
    return stacks


def hand_rows(hands, dealt, end_stacks, contenders, experiment_id, game_id):
    """Rows in HAND_FIELDS for every complete hand (a hand cut off by the end
    of the recording has no payout and is skipped). Net chips come from
    end_stacks (payout_stacks) and showdowns from contenders
    (payout_contenders), not from extract_game_log's net / ended_by."""
    rows = []
    for h in hands:
        num = h["hand_number"]
        if not h["payouts"] or num not in end_stacks:
            continue
        players = dealt.get(num, set(h["players"]))
        ends = end_stacks[num]
        in_at_end = contenders.get(num, set())
        multiway = len(in_at_end) > 1
        for seat, pid in enumerate(h["players"]):
            if pid not in players:
                continue
            net = ends[pid] - h["players"][pid]
            showdown = multiway and pid in in_at_end
            rows.append({
                "experiment_id": experiment_id,
                "game_id": game_id,
                "seed": "",
                "hand_number": num,
                "player": pid,
                "strategy": strategy_of(pid),
                "seat": seat,
                "start_stack": h["players"][pid],
                "end_stack": h["players"][pid] + net,
                "net": net,
                "big_blind": h["big_blind_amount"],
                "won": pid in h["winners"],
                "showdown": showdown,
                "showdown_won": showdown and pid in h["winners"],
                "ended_by": "showdown" if multiway else "fold",
            })
    return rows


def rows_from_states(states, experiment_id, game_id):
    """hand_rows for one recorded state stream."""
    return hand_rows(extract_game_log(states), dealt_in(states), payout_stacks(states),
                     payout_contenders(states), experiment_id, game_id)


def analyze(raw_paths, experiment_id="live_logs", results_dir=RESULTS_DIR):
    out = Path(results_dir) / experiment_id
    if (out / "hands.csv").exists():
        raise FileExistsError(
            f"{out} already has results; pick another --experiment name or move it away"
        )
    for raw in raw_paths:
        raw = Path(raw)
        game_id = raw.stem.replace("raw_log_", "")
        rows = rows_from_states(load_raw_log(raw), experiment_id, game_id)
        append_rows(out / "hands.csv", HAND_FIELDS, rows)
        append_rows(out / "games.csv", GAME_FIELDS, [{
            "experiment_id": experiment_id, "game_id": game_id, "seed": "", "rotation": "",
            "seat_order": " ".join(dict.fromkeys(r["player"] for r in rows)),
            "hands_played": len({r["hand_number"] for r in rows}),
            "status": "ok", "error": "", "duration_s": "",
        }])
        print(f"{raw.name}: {len({r['hand_number'] for r in rows})} complete hands")

    hands = load_csv(out / "hands.csv", HAND_FIELDS)
    for by in ("player", "strategy"):
        summarize(hands, by=by).to_csv(out / f"summary_by_{by}.csv", index=False)
    print(f"Results written to {out}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Statistics from recorded live games.")
    parser.add_argument("raw_logs", nargs="*", help=f"default: every raw_log_*.csv in {RAW_LOG_DIR}")
    parser.add_argument("--experiment", default="live_logs", help="results folder name")
    args = parser.parse_args(argv)
    paths = args.raw_logs or sorted(RAW_LOG_DIR.glob("raw_log_*.csv"))
    analyze(paths, args.experiment)


if __name__ == "__main__":
    main()
