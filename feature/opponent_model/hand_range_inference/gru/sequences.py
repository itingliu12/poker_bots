# sequences.py
"""
Action sequences for the GRU: one sequence per (run, hand, player) with known
hole cards, one step per action in seq order, labelled with the player's
starting-hand group (0-9, group 1 is 0).

The GRU predicts the group directly, so a step holds only what an observer
sees, never the player's cards or anything derived from them:

    positions 0-3     action taken, one-hot (fold, check, call, raise)
    positions 4-7     street, one-hot
    positions 8-10    players left, to_call / pot_before, stack in big blinds,
                      scaled exactly as common/features.state_scalars
    positions 11-15   only with KPIs: vpip, pfr, aggression, fold_rate,
                      hands_seen, from neural_network_incl_kpis/kpis.py

The board cards are left out on purpose. As a 52-input multi-hot the GRU
memorised them: held-out NLL was best after 2 epochs (1.59) and climbed to
5.8 by epoch 300, while without them it held at about 1.56-1.58. The street
input still says how many board cards there are.

The steps kept are the ones bayesian/evaluate.py scores: every action of a
player with known hole cards, minus the rebuilt hand-ending ones unless
include_inferred. So GRU and MLP results line up decision point by point.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from feature.opponent_model.extract_player_stats import ACTIONS, STREETS
from feature.opponent_model.hand_range_inference.common.data import load_rows
from feature.opponent_model.hand_range_inference.common.features import (
    holding_group,
    parse_card,
    state_scalars,
)
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import NUM_KPIS

BASE_STEP_DIM = len(ACTIONS) + len(STREETS) + 3


def step_dim(use_kpis):
    return BASE_STEP_DIM + (NUM_KPIS if use_kpis else 0)


def encode_steps(rows, kpis=None):
    """[len(rows), step_dim] for one player's actions in one hand. rows need
    action, street, players_left, to_call, pot_before, stack_before and
    big_blind; kpis is one NUM_KPIS list for the hand, or None for no KPIs."""
    n = len(rows)

    def col(key):
        return torch.tensor([float(r[key]) for r in rows])

    parts = [
        F.one_hot(torch.tensor([ACTIONS.index(r["action"]) for r in rows]), len(ACTIONS)).float(),
        F.one_hot(torch.tensor([STREETS.index(r["street"]) for r in rows]), len(STREETS)).float(),
        state_scalars(col("players_left"), col("to_call"), col("pot_before"), col("stack_before"), col("big_blind")),
    ]
    if kpis is not None:
        parts.append(torch.tensor(kpis, dtype=torch.float32).expand(n, NUM_KPIS))
    return torch.cat(parts, dim=1)


@dataclass
class Sequences:
    steps: list                      # [T_i, step_dim] tensors
    labels: torch.Tensor             # [N] group index 0-9
    keys: list                       # (run, hand_number, player)
    streets: list = field(default_factory=list)  # per sequence, the street of each step

    def __len__(self):
        return len(self.labels)

    @property
    def runs(self):
        return [k[0] for k in self.keys]

    def subset(self, runs=None, players=None):
        idx = [i for i, (r, _, p) in enumerate(self.keys)
               if (runs is None or r in runs) and (players is None or p in players)]
        return Sequences([self.steps[i] for i in idx], self.labels[torch.tensor(idx, dtype=torch.long)],
                         [self.keys[i] for i in idx], [self.streets[i] for i in idx])

    def padded(self):
        """(x [N, T, D], mask [N, T] True on real steps, y [N, T] the label on every step)."""
        lengths = torch.tensor([len(s) for s in self.steps])
        x = torch.nn.utils.rnn.pad_sequence(self.steps, batch_first=True)
        mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
        return x, mask, self.labels[:, None].expand(-1, x.shape[1])

    def n_steps(self):
        return sum(len(s) for s in self.steps)

    def summary(self):
        return {"runs": len(set(self.runs)), "hands": len({(r, h) for r, h, _ in self.keys}),
                "sequences": len(self), "steps": self.n_steps()}


def build_sequences(rows, kpi_table=None, include_inferred=False, exclude_players=()):
    """Sequences from data.load_rows rows of any number of runs."""
    by_key = defaultdict(list)
    for r in rows:
        if r["hole_cards"] and r["player"] not in exclude_players and (include_inferred or not r["inferred"]):
            by_key[(r["run"], r["hand_number"], r["player"])].append(r)
    steps, labels, keys, streets = [], [], [], []
    for key in sorted(by_key):
        acts = sorted(by_key[key], key=lambda r: r["seq"])
        kpis = None
        if kpi_table is not None:
            kpis = kpi_table.get(key, [0.0] * NUM_KPIS)
        steps.append(encode_steps(acts, kpis))
        labels.append(holding_group(tuple(parse_card(c) for c in acts[0]["hole_cards"])))
        keys.append(key)
        streets.append([r["street"] for r in acts])
    return Sequences(steps, torch.tensor(labels, dtype=torch.long), keys, streets)


def load_sequences(run_dirs, kpi_table=None, include_inferred=False, exclude_players=()):
    rows = [r for d in run_dirs for r in load_rows(d)]
    return build_sequences(rows, kpi_table, include_inferred, exclude_players)
