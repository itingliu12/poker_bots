# replay.py
"""
Replay one logged hand for one player and print the 10 group probabilities
after each action.

    python -m feature.opponent_model.hand_range_inference.bayesian.replay RUN_DIR --hand N --player ID
        [--checkpoint PATH] [--our-cards "AS KD"] [--top K] [--include-inferred]

Without --player it lists the players in that hand. The player's real hole
cards (when the log has them) are shown for comparison only: the tracker never
sees them.
"""

import argparse
from pathlib import Path

from feature.opponent_model.hand_range_inference.common.data import load_rows
from feature.opponent_model.hand_range_inference.common.features import holding_group, parse_card
from feature.opponent_model.hand_range_inference.bayesian.tracker import (
    ModelLikelihood,
    RangeTracker,
    event_from_row,
)
from feature.opponent_model.hand_range_inference.neural_network.train import DEFAULT_CHECKPOINT


def replay_hand(rows, likelihood, known_cards=(), include_inferred=False):
    """Yield (row or None, tracker) after the prior (None) and after each action."""
    tracker = RangeTracker(likelihood, known_cards)
    yield None, tracker
    for row in rows:
        if row["inferred"] and not include_inferred:
            continue
        if tracker.observe(event_from_row(row)):
            yield row, tracker


def _probs_line(probs, mark=None):
    return " ".join(f"{('*' if g == mark else ' ')}{probs[g]:.3f}" for g in range(1, 11))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--hand", type=int, required=True)
    ap.add_argument("--player")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--our-cards", default="", help='our hole cards, excluded from the range, e.g. "AS KD"')
    ap.add_argument("--top", type=int, default=0, help="also print the K most likely holdings each step")
    ap.add_argument("--include-inferred", action="store_true")
    args = ap.parse_args(argv)

    rows = [r for r in load_rows(args.run_dir) if r["hand_number"] == args.hand]
    if not rows:
        raise SystemExit(f"hand {args.hand} not found in {args.run_dir}")
    players = sorted({r["player"] for r in rows})
    if args.player is None:
        raise SystemExit(f"hand {args.hand} players: {', '.join(players)}  (pick one with --player)")
    rows = [r for r in rows if r["player"] == args.player]
    if not rows:
        raise SystemExit(f"{args.player} did not act in hand {args.hand}; players: {', '.join(players)}")
    if not args.checkpoint.exists():
        raise SystemExit(f"no checkpoint at {args.checkpoint}: run hand_range_inference.neural_network.train first")

    likelihood, _ = ModelLikelihood.from_checkpoint(args.checkpoint)
    hole = rows[0]["hole_cards"]
    true_group = holding_group(tuple(parse_card(c) for c in hole)) + 1 if hole else None
    print(f"hand {args.hand}  player {args.player}  "
          f"actual hole cards: {' '.join(hole) or 'unknown (not shown)'}"
          + (f"  group {true_group}" if true_group else ""))
    print(f"{'step':<28}" + " ".join(f" g{g:<4}" for g in range(1, 11)) + "   (* = actual group)")

    for row, tracker in replay_hand(rows, likelihood, args.our_cards.split(), args.include_inferred):
        label = "prior" if row is None else f"seq {row['seq']} {row['street']} {row['action']}"
        print(f"{label:<28}" + _probs_line(tracker.group_probabilities(), true_group))
        if args.top:
            print("    top: " + ", ".join(f"{' '.join(h)} {w:.3f}" for h, w in tracker.weighted_holdings()[:args.top]))


if __name__ == "__main__":
    main()
