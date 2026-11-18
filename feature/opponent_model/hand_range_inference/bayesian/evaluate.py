# evaluate.py
"""
Does the tracker beat a no-information baseline at naming the true group?

    python -m feature.opponent_model.hand_range_inference.bayesian.evaluate [RUN_DIR_OR_PARENT ...]
        [--checkpoint PATH] [--all-runs] [--include-inferred]

At every decision point of every hand where the player's hole cards are known,
the true group's negative log probability is measured twice: under the tracker's
posterior, and under the baseline (legal two-card combinations per group, given
the visible board, before any action is taken into account). Lower is better, and both use exactly the same points.

By default only the runs held out during training (stored in the checkpoint) are
used; --all-runs includes training runs, which is in-sample and optimistic.
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path

from feature.opponent_model.hand_range_inference.common.data import find_run_dirs, load_rows
from feature.opponent_model.hand_range_inference.common.features import holding_group, parse_card
from feature.opponent_model.hand_range_inference.bayesian.tracker import (
    ModelLikelihood,
    RangeTracker,
    event_from_row,
)
from feature.opponent_model.hand_range_inference.neural_network.train import DEFAULT_CHECKPOINT


def score_rows(rows, likelihood, include_inferred=False):
    """[(street, nll_model, nll_baseline, run, hand_number, player, model_rank,
    baseline_rank)] over every decision point in rows. The ranks are the true
    group's place (1 = most likely) among the 10 group probabilities."""
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["run"], r["hand_number"], r["player"])].append(r)
    points = []
    for acts in by_key.values():
        if not acts[0]["hole_cards"]:
            continue
        true = holding_group(tuple(parse_card(c) for c in acts[0]["hole_cards"])) + 1
        tracker = RangeTracker(likelihood)
        for r in sorted(acts, key=lambda r: r["seq"]):
            if r["inferred"] and not include_inferred:
                continue
            if tracker.observe(event_from_row(r)):
                probs, base = tracker.group_probabilities(), tracker.baseline_group_probabilities()
                points.append((r["street"], -math.log(probs[true]), -math.log(base[true]),
                               r["run"], r["hand_number"], r["player"], _rank(probs, true), _rank(base, true)))
    return points


def _rank(probs, group):
    return sorted(probs, key=lambda g: -probs[g]).index(group) + 1


SUMMARY_FIELDS = ["player", "hands_to_showdown", "actions", "top1", "top3", "baseline_top1",
                  "mean_p", "baseline_mean_p", "mean_nll", "baseline_nll"]


def summary_row(player, points):
    """The same per-player figures as tests/compare_groups.py writes to summary.csv."""
    n = len(points)

    def mean(values):
        return f"{sum(values) / n:.4f}"

    return {
        "player": player,
        "hands_to_showdown": len({(p[3], p[4]) for p in points}),
        "actions": n,
        "top1": mean(p[6] == 1 for p in points),
        "top3": mean(p[6] <= 3 for p in points),
        "baseline_top1": mean(p[7] == 1 for p in points),
        "mean_p": mean(math.exp(-p[1]) for p in points),
        "baseline_mean_p": mean(math.exp(-p[2]) for p in points),
        "mean_nll": mean(p[1] for p in points),
        "baseline_nll": mean(p[2] for p in points),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--all-runs", action="store_true")
    ap.add_argument("--include-inferred", action="store_true")
    args = ap.parse_args(argv)

    likelihood, ckpt = ModelLikelihood.from_checkpoint(args.checkpoint)
    run_dirs = find_run_dirs(args.paths or None)
    val_runs = ckpt["meta"].get("val_runs", [])
    in_sample = args.all_runs or not val_runs
    if not in_sample:
        run_dirs = [d for d in run_dirs if d.name in val_runs]
    elif not args.all_runs:
        print("NOTE: this checkpoint has no held-out runs, so the numbers below are in-sample.")
    rows = [r for d in run_dirs for r in load_rows(d)]
    points = score_rows(rows, likelihood, args.include_inferred)
    if not points:
        raise SystemExit("no decision points with known hole cards in the selected runs")

    n = len(points)
    model = sum(p[1] for p in points) / n
    base = sum(p[2] for p in points) / n
    print(f"validation type: {'in-sample (includes training runs, optimistic)' if in_sample else 'held-out'}")
    print(f"runs: {', '.join(sorted({p[3] for p in points}))}")
    print(f"total number of hands: {len({(p[3], p[4]) for p in points})}")
    print(f"number of decision points: {n}")
    print("mean NLL of true group (lower is better):")
    print(f"  model: {model:.4f}, baseline: {base:.4f}, improvement: {base - model:+.4f}")
    print(f"decision points where the model beats the baseline: {sum(p[1] < p[2] for p in points)} of {n}")
    print("by street:")
    for street in ("PREFLOP", "FLOP", "TURN", "RIVER"):
        sub = [p for p in points if p[0] == street]
        if sub:
            print(f"  {street:<8} decision points: {len(sub):>4}, model: {sum(p[1] for p in sub) / len(sub):.4f},"
                  f" baseline: {sum(p[2] for p in sub) / len(sub):.4f}")
    print("by player:")
    table = [summary_row(player, [p for p in points if p[5] == player]) for player in sorted({p[5] for p in points})]
    total = summary_row("ALL", points)
    # like summary.csv: a hand counts once for each player who showed down in it
    total["hands_to_showdown"] = sum(r["hands_to_showdown"] for r in table)
    table.append(total)
    widths = {k: max(len(k), *(len(str(r[k])) for r in table)) for k in SUMMARY_FIELDS}
    for r in [dict(zip(SUMMARY_FIELDS, SUMMARY_FIELDS))] + table:
        print("  " + "  ".join(f"{r[k]:<{widths[k]}}" if k == "player" else f"{r[k]:>{widths[k]}}" for k in SUMMARY_FIELDS))


if __name__ == "__main__":
    main()
