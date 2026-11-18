# compare_groups.py
"""
Compare the tracker's estimated group probabilities (g1..g10) with the hand
each player actually held.

    python -m feature.opponent_model.hand_range_inference.tests.compare_groups [RUN_DIR_OR_PARENT ...]
        [--checkpoint PATH] [--include-inferred]

With no paths it reads every run in player_logs/. Each run is written to
tests/group_comparison/<timestamp>/: summary.csv plus one <player>.csv, the
same layout as player_logs/. Only hands that reached showdown are used, since
the actual hole cards are unknown otherwise. The tracker never sees them.

<player>.csv has one row per action: the 10 probabilities after that action,
the actual group, the estimated (most likely) group, and the probability the
tracker and the no-information baseline gave to the actual group.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from feature.opponent_model.hand_range_inference.bayesian.replay import replay_hand
from feature.opponent_model.hand_range_inference.bayesian.tracker import ModelLikelihood
from feature.opponent_model.hand_range_inference.common.data import find_run_dirs, load_rows
from feature.opponent_model.hand_range_inference.common.features import (
    CATEGORIES,
    hand_category,
    holding_group,
    parse_card,
)
from feature.opponent_model.hand_range_inference.neural_network.train import DEFAULT_CHECKPOINT

OUTPUT_DIR = Path(__file__).resolve().parent / "group_comparison"

GROUPS = range(1, 11)
ROW_FIELDS = [
    "hand_number", "hole_cards", "actual_group", "actual_hand", "seq", "street", "street_seq", "player_street_seq", "action", "board",
    *(f"g{g}" for g in GROUPS),
    "estimated_group", "correct", "actual_rank", "p_actual", "baseline_p_actual",
]
SUMMARY_FIELDS = [
    "player", "data", "hands_to_showdown", "actions", "top1_accuracy", "top3_accuracy",
    "baseline_top1_accuracy", "mean_p_actual", "mean_baseline_p_actual",
    "mean_nll", "mean_baseline_nll",
]


def compare_rows(rows, likelihood, include_inferred=False):
    """{player: [comparison row, ...]} over every action of every showdown hand."""
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["player"], r["hand_number"])].append(r)
    out = defaultdict(list)
    for (player, _), acts in sorted(by_key.items()):
        hole = acts[0]["hole_cards"]
        if not hole:
            continue
        cards = tuple(parse_card(c) for c in hole)
        actual = holding_group(cards) + 1
        acts.sort(key=lambda r: r["seq"])
        for row, tracker in replay_hand(acts, likelihood, include_inferred=include_inferred):
            if row is None:  # the prior, before any action
                continue
            probs = tracker.group_probabilities()
            base = tracker.baseline_group_probabilities()
            ranked = sorted(GROUPS, key=lambda g: -probs[g])
            out[player].append({
                "hand_number": row["hand_number"],
                "hole_cards": " ".join(hole),
                "actual_group": actual,
                "actual_hand": CATEGORIES[hand_category(cards, [parse_card(c) for c in row["board"]])],
                "seq": row["seq"],
                "street": row["street"],
                "street_seq": row["street_seq"],
                "player_street_seq": row["player_street_seq"],
                "action": row["action"],
                "board": " ".join(row["board"]),
                **{f"g{g}": probs[g] for g in GROUPS},
                "estimated_group": ranked[0],
                "correct": ranked[0] == actual,
                "actual_rank": ranked.index(actual) + 1,
                "p_actual": probs[actual],
                "baseline_p_actual": base[actual],
                "baseline_correct": max(GROUPS, key=lambda g: base[g]) == actual,
            })
    return out


def summarize(player, rows, data):
    n = len(rows)

    def mean(values):
        return round(sum(values) / n, 4)

    return {
        "player": player,
        "data": data,
        "hands_to_showdown": len({r["hand_number"] for r in rows}),
        "actions": n,
        "top1_accuracy": mean(r["correct"] for r in rows),
        "top3_accuracy": mean(r["actual_rank"] <= 3 for r in rows),
        "baseline_top1_accuracy": mean(r["baseline_correct"] for r in rows),
        "mean_p_actual": mean(r["p_actual"] for r in rows),
        "mean_baseline_p_actual": mean(r["baseline_p_actual"] for r in rows),
        "mean_nll": mean(-math.log(max(r["p_actual"], 1e-12)) for r in rows),
        "mean_baseline_nll": mean(-math.log(max(r["baseline_p_actual"], 1e-12)) for r in rows),
    }


def write_comparison(run_dir, likelihood, meta=None, output_dir=OUTPUT_DIR, include_inferred=False):
    """
    player_logs/<time>/ -> tests/group_comparison/<time>/, holding summary.csv
    (one row per player plus ALL) and <player>.csv (one row per action).
    Returns the folder, or None (nothing written) if no hand reached showdown.
    """
    run_dir = Path(run_dir)
    by_player = compare_rows(load_rows(run_dir), likelihood, include_inferred)
    if not by_player:
        return None
    meta = meta or {}
    # "train" runs were used to fit the model, so their numbers are optimistic
    data = ("train" if run_dir.name in meta.get("train_runs", [])
            else "validation" if run_dir.name in meta.get("val_runs", []) else "new")
    out_dir = Path(output_dir) / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    for player, rows in by_player.items():
        with open(out_dir / f"{player}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ROW_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for r in rows:  # rounded only here: the summary uses full precision
                writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})

    with open(out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for player, rows in by_player.items():
            writer.writerow(summarize(player, rows, data))
        # hand numbers repeat across players, so count ALL's hands per player
        everything = [r for rows in by_player.values() for r in rows]
        total = summarize("ALL", everything, data)
        total["hands_to_showdown"] = sum(len({r["hand_number"] for r in rows}) for rows in by_player.values())
        writer.writerow(total)
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--include-inferred", action="store_true")
    args = ap.parse_args(argv)

    likelihood, ckpt = ModelLikelihood.from_checkpoint(args.checkpoint)
    for run_dir in find_run_dirs(args.paths or None):
        out = write_comparison(run_dir, likelihood, ckpt["meta"], include_inferred=args.include_inferred)
        print(f"{run_dir.name} -> {out.relative_to(out.parent.parent) if out else 'no showdown hands, skipped'}")
        if out:
            with open(out / "summary.csv", newline="") as f:
                for s in csv.DictReader(f):
                    print(f"  {s['player']:<16}{s['data']:<11}hands_to_showdown {s['hands_to_showdown']:>3}  actions {s['actions']:>4}"
                          f"  top1 {float(s['top1_accuracy']):.2f} (baseline {float(s['baseline_top1_accuracy']):.2f})"
                          f"  top3 {float(s['top3_accuracy']):.2f}"
                          f"  p_actual {float(s['mean_p_actual']):.3f} (baseline {float(s['mean_baseline_p_actual']):.3f})")


if __name__ == "__main__":
    main()
