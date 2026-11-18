# data.py
"""
Load the cleaned per-player action CSVs (player_logs/<run>/<player>.csv) and turn
them into training examples.

One example is one opponent decision with known hole cards and a reliable label.
Rows are dropped, and counted in the report, when:
    no_hole_cards    the player never showed down, so the holding is unknown
    inferred         the hand-ending action, which the server never broadcasts:
                     it is rebuilt from stack and bet changes, so its label is
                     less certain (pass include_inferred=True to keep them)
    excluded_player  the player was listed in exclude_players
    unknown_action   the action is not fold/check/call/raise
    illegal_label    the action is not legal under the rebuilt legal-action mask

kpis.csv holds full-run aggregates (every hand of the run), so it would leak
future hands. It is never read.
"""

import csv
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch

from feature.opponent_model.extract_player_stats import ACTIONS, PLAYER_LOG_DIR, STREETS
from feature.opponent_model.hand_range_inference.common.features import (
    encode,
    hand_category,
    holding_group,
    legal_mask,
    parse_card,
    state_scalars,
)

DEFAULT_LOG_DIR = PLAYER_LOG_DIR


def find_run_dirs(paths=None):
    """Run folders from paths that are either a run folder or a folder of them."""
    found = []
    for p in map(Path, paths or [DEFAULT_LOG_DIR]):
        if (p / "kpis.csv").exists():
            found.append(p)
        else:
            found.extend(sorted(d for d in p.iterdir() if (d / "kpis.csv").exists()))
    if not found:
        raise FileNotFoundError(f"no run folders (containing kpis.csv) under {paths or [DEFAULT_LOG_DIR]}")
    return found


def load_rows(run_dir):
    """Every action row of one run, parsed, sorted by (hand, seq)."""
    run_dir = Path(run_dir)
    rows = []
    for path in sorted(run_dir.glob("*.csv")):
        if path.name == "kpis.csv":
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if "big_blind" not in r:
                    raise ValueError(
                        f"{path} has no big_blind column: regenerate it with "
                        "python -m feature.opponent_model.extract_player_stats"
                    )
                rows.append({
                    "run": run_dir.name,
                    "player": path.stem,
                    "hand_number": int(r["hand_number"]),
                    "seq": int(r["seq"]),
                    "street": r["street"],
                    # both absent from logs written before they existed
                    "street_seq": int(r["street_seq"]) if r.get("street_seq") else None,
                    "player_street_seq": int(r["player_street_seq"]) if r.get("player_street_seq") else None,
                    "action": r["action"],
                    "to_call": float(r["to_call"]),
                    "pot_before": float(r["pot_before"]),
                    "stack_before": float(r["stack_before"]),
                    "players_left": int(r["players_left"]),
                    "big_blind": float(r["big_blind"]),
                    "board": r["board"].split(),
                    "hole_cards": r["hole_cards"].split(),
                    "hand_group": r["hand_group"],
                    "inferred": r["inferred"] == "True",
                })
    rows.sort(key=lambda r: (r["hand_number"], r["seq"]))
    return rows


@dataclass
class Examples:
    groups: torch.Tensor
    categories: torch.Tensor
    streets: torch.Tensor
    scalars: torch.Tensor
    masks: torch.Tensor
    labels: torch.Tensor
    runs: list = field(default_factory=list)
    hands: list = field(default_factory=list)
    players: list = field(default_factory=list)

    def __len__(self):
        return len(self.labels)

    def features(self):
        return encode(self.groups, self.categories, self.streets, self.scalars)

    def subset(self, runs):
        idx = [i for i, r in enumerate(self.runs) if r in runs]
        t = torch.tensor(idx, dtype=torch.long)
        return Examples(
            self.groups[t], self.categories[t], self.streets[t], self.scalars[t],
            self.masks[t], self.labels[t],
            [self.runs[i] for i in idx], [self.hands[i] for i in idx],
            [self.players[i] for i in idx],
        )

    def counts(self):
        """Rows per action, every action listed (zero for missing classes)."""
        c = Counter(self.labels.tolist())
        return {a: c.get(i, 0) for i, a in enumerate(ACTIONS)}

    def summary(self):
        return {
            "runs": len(set(self.runs)),
            "hands": len(set(zip(self.runs, self.hands))),
            "rows": len(self),
            "per_action": self.counts(),
        }


def build_examples(rows, include_inferred=False, exclude_players=()):
    """(Examples, report) from rows already sorted by run, hand, seq."""
    drops = Counter()
    keep = []
    for r in rows:
        if not r["hole_cards"]:
            drops["no_hole_cards"] += 1
        elif r["inferred"] and not include_inferred:
            drops["inferred"] += 1
        elif r["player"] in exclude_players:
            drops["excluded_player"] += 1
        elif r["action"] not in ACTIONS:
            drops["unknown_action"] += 1
        elif not legal_mask(r["to_call"], r["stack_before"])[ACTIONS.index(r["action"])]:
            drops["illegal_label"] += 1
        else:
            keep.append(r)
    keep.sort(key=lambda r: (r["run"], r["hand_number"], r["seq"]))

    groups, cats, streets, masks, labels = [], [], [], [], []
    group_mismatch = 0
    for r in keep:
        hole = tuple(parse_card(c) for c in r["hole_cards"])
        board = [parse_card(c) for c in r["board"]]
        groups.append(holding_group(hole))
        group_mismatch += str(groups[-1] + 1) != r["hand_group"]
        cats.append(hand_category(hole, board))
        streets.append(STREETS.index(r["street"]))
        masks.append(legal_mask(r["to_call"], r["stack_before"]))
        labels.append(ACTIONS.index(r["action"]))

    def col(key):
        return torch.tensor([r[key] for r in keep], dtype=torch.float32)

    examples = Examples(
        groups=torch.tensor(groups, dtype=torch.long),
        categories=torch.tensor(cats, dtype=torch.long),
        streets=torch.tensor(streets, dtype=torch.long),
        scalars=(
            state_scalars(col("players_left"), col("to_call"), col("pot_before"),
                          col("stack_before"), col("big_blind"))
            if keep else torch.zeros(0, 3)
        ),
        masks=torch.tensor(masks, dtype=torch.bool).reshape(-1, len(ACTIONS)),
        labels=torch.tensor(labels, dtype=torch.long),
        runs=[r["run"] for r in keep],
        hands=[r["hand_number"] for r in keep],
        players=[r["player"] for r in keep],
    )
    report = {"rows_read": len(rows), "dropped": dict(drops), "hand_group_mismatch": group_mismatch}
    return examples, report


def load_examples(run_dirs, include_inferred=False, exclude_players=()):
    rows = [r for d in run_dirs for r in load_rows(d)]
    return build_examples(rows, include_inferred, exclude_players)


def split_runs(run_ids, val_fraction=0.2, seed=0, min_runs=3):
    """
    Whole runs go to validation, never single hands, so a hand's rows cannot
    straddle the split. With fewer than min_runs runs there is nothing to hold
    out: returns (all runs, []).
    """
    run_ids = sorted(set(run_ids))
    if len(run_ids) < min_runs:
        return run_ids, []
    shuffled = run_ids[:]
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, round(val_fraction * len(run_ids)))
    return sorted(shuffled[n_val:]), sorted(shuffled[:n_val])


def select_runs(run_ids, train_runs, val_runs=None):
    """
    A split chosen by hand: train on exactly train_runs and validate on
    val_runs (default: every other run). Raises ValueError for a run that is
    not in run_ids or that is listed on both sides.
    """
    run_ids = sorted(set(run_ids))
    train = sorted(set(train_runs))
    val = sorted(set(run_ids) - set(train)) if val_runs is None else sorted(set(val_runs))
    unknown = sorted(set(train + val) - set(run_ids))
    if unknown:
        raise ValueError(f"unknown run(s) {unknown}; runs with usable examples: {run_ids}")
    both = sorted(set(train) & set(val))
    if both:
        raise ValueError(f"run(s) {both} listed for both training and validation")
    return train, val
