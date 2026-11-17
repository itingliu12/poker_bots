# validate_findings.py
"""
Evidence for the two measurement issues found during evaluation.

    python -m feature.evaluation.validate_findings

1. Net chips per hand. feature/opponent_model/extract_game_log.py computes
   `net` as payout minus chips put in. analyze_logs.py instead takes the
   stacks the server reports after the payout. Both are checked against
   accounting that does not depend on either method:
     - recorded live logs: the player's stack at the start of the next hand;
     - the server engine itself: an in-process replay that captures the same
       public broadcasts an observer receives, compared with the engine's own
       stacks before and after every hand.
2. Rejected actions. Summarises results/<experiment>/rejections.csv: which
   strategy's action was refused, the engine's reason, and the fallback used.

Writes results/validation/findings.md plus CSVs with the per-hand evidence.
Teammates' code is only called, never changed.
"""

import argparse
from pathlib import Path

import pandas as pd

from feature.evaluation.analyze_logs import rows_from_states
from feature.evaluation.collect_statistics import REJECTION_FIELDS, RESULTS_DIR, load_csv
from feature.evaluation.experiment_config import ExperimentConfig
from feature.evaluation.generate_charts import markdown_table
from feature.evaluation.tournament_runner import load_engine, play_game
from feature.opponent_model.extract_game_log import extract_game_log
from feature.opponent_model.record_raw_log import RAW_LOG_DIR, load_raw_log

OUT_DIR = RESULTS_DIR / "validation"


def put_in(hand):
    """Chips each player committed to the hand (blinds + every action)."""
    total = dict.fromkeys(hand["players"], 0)
    total[hand["small_blind"]] += hand["small_blind_posted"]
    total[hand["big_blind"]] += hand["big_blind_posted"]
    for a in hand["actions"]:
        total[a["player"]] += a["amount"]
    return total


def uncalled_amount(contributions):
    """Chips the biggest contributor put in beyond the next biggest. Nobody
    matched them, so they go back to that player whether the hand ends by a
    fold or at showdown (e.g. against a short all-in)."""
    paid = sorted(contributions.values(), reverse=True)
    return paid[0] - paid[1] if len(paid) > 1 else 0


def parser_error_cause(row):
    if row["parser_net"] == row["true_net"]:
        return ""
    if row["true_showdown"] and row["parser_ended_by"] == "fold":
        return "showdown without a SHOWDOWN snapshot (closing call missed)"
    if row["uncalled_bet"] > 0:
        return "uncalled bet returned to the raiser"
    return "other"


def compare_hands(states, truth, source, game_id, contributions=None):
    """One row per player per complete hand, comparing three accounts:
      parser_*   extract_game_log (team parser)
      analyzer_* analyze_logs.rows_from_states (what this framework records)
      true_*     `truth(hand_number, player)` -> (net, showdown) or None,
                 from a source independent of both.
    contributions ({hand: {player: chips}}) gives the true chips committed;
    without it the parser's own action amounts are used."""
    hands = {h["hand_number"]: h for h in extract_game_log(states)}
    rows = []
    for r in rows_from_states(states, "validation", game_id):
        num, pid = r["hand_number"], r["player"]
        t = truth(num, pid)
        if t is None:
            continue
        h = hands[num]
        row = {
            "source": source, "game_id": game_id, "hand_number": num, "player": pid,
            "uncalled_bet": uncalled_amount((contributions or {}).get(num) or put_in(h)),
            "parser_ended_by": h["ended_by"], "parser_net": h["net"].get(pid, 0),
            "analyzer_net": r["net"], "analyzer_showdown": r["showdown"],
            "true_net": t[0], "true_showdown": t[1],
        }
        row["parser_error_cause"] = parser_error_cause(row)
        rows.append(row)
    return rows


def live_log_rows(raw_paths):
    """Truth for recorded logs: net = next hand's starting stack minus this
    hand's; showdown = the player's cards were revealed in the SHOWDOWN
    snapshot this server build sends (two or more players revealed)."""
    rows = []
    for path in raw_paths:
        states = load_raw_log(path)
        hands = {h["hand_number"]: h for h in extract_game_log(states)}

        def truth(num, pid):
            nxt = hands.get(num + 1)
            if nxt is None or pid not in nxt["players"]:
                return None  # last hand of the log, or player not dealt in next
            revealed = hands[num]["showdown"]
            return (nxt["players"][pid] - hands[num]["players"][pid],
                    len(revealed) > 1 and pid in revealed)

        rows += compare_hands(states, truth, "live log (newer server build)",
                              Path(path).stem.replace("raw_log_", ""))
    return rows


def engine_rows(config_name, games):
    """Replay games on the engine; truth is the engine's own stack change."""
    cfg = ExperimentConfig.load(config_name)
    engine_cls = load_engine()
    rows = []
    for game_id, seed, rotation in list(cfg.games())[:games]:
        stream, contributions = [], {}

        def capture(e):
            stream.append(e.snapshot())
            if (e.last_action or {}).get("type") == "payout":
                contributions[e.hand_number] = {
                    pid: p.hand_contribution for pid, p in e.players.items() if p.hole_cards}

        hand_rows, _, _ = play_game(cfg, game_id, seed, rotation, engine_cls, on_broadcast=capture)
        # Engine truth: play_game reads each player's stack straight from the
        # engine before start_hand() and after the payout, not from broadcasts.
        truth = {(r["hand_number"], r["player"]): (r["net"], r["showdown"]) for r in hand_rows}
        rows += compare_hands(stream, lambda n, p: truth.get((n, p)),
                              "engine replay (ai-poker-server-master)", game_id, contributions)
    return rows


def _hands(df):
    return df.groupby(["game_id", "hand_number"]).ngroups


def summarize_nets(df):
    """Per source: hands checked, and in how many hands each method was wrong."""
    out = []
    for source, g in df.groupby("source", sort=False):
        out.append({
            "source": source,
            "hands_checked": _hands(g),
            "showdown_hands": _hands(g[g["true_showdown"]]),
            "uncalled_bet_hands": _hands(g[g["uncalled_bet"] > 0]),
            "parser_net_wrong": _hands(g[g["parser_net"] != g["true_net"]]),
            "analyzer_net_wrong": _hands(g[g["analyzer_net"] != g["true_net"]]),
            "analyzer_showdown_wrong": _hands(g[g["analyzer_showdown"] != g["true_showdown"]]),
        })
    return pd.DataFrame(out)


def parser_causes(df):
    wrong = df[df["parser_error_cause"] != ""]
    return (wrong.groupby(["source", "parser_error_cause"])
            .apply(_hands, include_groups=False).rename("hands").reset_index())


def rejection_summary(results_dir):
    frames = []
    for path in sorted(Path(results_dir).glob("*/rejections.csv")):
        df = load_csv(path, REJECTION_FIELDS)
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    return (df.groupby(["experiment_id", "strategy", "attempted_action", "reason", "fallback_action"])
            .size().rename("count").reset_index())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evidence for the measurement issues found.")
    parser.add_argument("--config", default="field_baseline.json", help="config replayed on the engine")
    parser.add_argument("--games", type=int, default=20, help="games replayed on the engine")
    args = parser.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    nets = pd.DataFrame(live_log_rows(sorted(RAW_LOG_DIR.glob("raw_log_*.csv")))
                        + engine_rows(args.config, args.games))
    wrong = nets[(nets["parser_net"] != nets["true_net"]) | (nets["analyzer_net"] != nets["true_net"])
                 | (nets["analyzer_showdown"] != nets["true_showdown"])]
    wrong.to_csv(OUT_DIR / "net_mismatches.csv", index=False)
    net_table = summarize_nets(nets)
    net_table.to_csv(OUT_DIR / "net_accounting_summary.csv", index=False)
    causes = parser_causes(nets)
    rejections = rejection_summary(RESULTS_DIR)
    rejections.to_csv(OUT_DIR / "rejections_summary.csv", index=False)

    lines = [
        "# Validation of measurement issues", "",
        "Generated by `python -m feature.evaluation.validate_findings`.", "",
        "## 1. Net chips per hand", "",
        "`parser` = `extract_game_log` (net = payout - chips put in); `analyzer` = "
        "`analyze_logs`, as used by this framework (net from the stacks the server reports "
        "after the payout, showdown from who had not folded at the payout). Both are "
        "compared with independent truth: for recorded logs, the next hand's starting stack "
        "and the cards revealed in the SHOWDOWN snapshot; for the engine replay "
        f"({args.games} games of `{args.config}`), the engine's own player stacks read "
        "before and after each hand.", "",
        markdown_table(net_table), "",
        "Why the parser's net was wrong (hands):", "",
        markdown_table(causes) if not causes.empty else "No parser errors.", "",
        "Every per-hand disagreement is listed in `net_mismatches.csv`.", "",
        "## 2. Rejected actions", "",
        markdown_table(rejections) if not rejections.empty else "No rejections recorded.", "",
    ]
    (OUT_DIR / "findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(net_table.to_string(index=False))
    print(causes.to_string(index=False))
    print(rejections.to_string(index=False) if not rejections.empty else "No rejections.csv yet")
    print("Saved", OUT_DIR / "findings.md")


if __name__ == "__main__":
    main()
