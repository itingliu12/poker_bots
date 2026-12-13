# sequences.py
"""
The neural network's training rows (common/data.load_examples), grouped into
one sequence per player per hand, in action order, for the action GRU.

Every step is exactly one MLP example: the same 27 inputs (32 with KPIs),
the same legal-action mask and the same action label, after the same row
drops (unknown hole cards, inferred hand-ending actions, illegal labels).

    x      [N, T, D]  float inputs, zeros on padding
    legal  [N, T, 4]  legal-action mask; all False on padding, so
                      legal.any(-1) is the real-step mask
    y      [N, T]     action index (0 on padding)

prev_action=True appends PREV_DIM inputs to every step: a one-hot of the
player's previous action in this hand (position 0: none yet, then fold,
check, call, raise), known before the action being predicted.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from feature.opponent_model.extract_player_stats import ACTIONS
from feature.opponent_model.hand_range_inference.common.data import load_examples


PREV_DIM = len(ACTIONS) + 1  # none, fold, check, call, raise


def previous_actions(y, steps):
    """[N, T, PREV_DIM]: step 0 'none', step t the action of step t-1; zeros on padding."""
    prev = torch.zeros(*y.shape, PREV_DIM)
    prev[:, 0, 0] = 1.0
    if y.shape[1] > 1:
        prev[:, 1:, 1:] = F.one_hot(y[:, :-1], len(ACTIONS)).float()
    return prev * steps.unsqueeze(-1)


@dataclass
class ActionSequences:
    x: torch.Tensor
    legal: torch.Tensor
    y: torch.Tensor
    keys: list = field(default_factory=list)  # (run, hand_number, player) per sequence

    def __len__(self):
        return len(self.keys)

    @property
    def runs(self):
        return [k[0] for k in self.keys]

    def steps(self):
        """[N, T] True on real steps."""
        return self.legal.any(-1)

    def subset(self, runs):
        idx = [i for i, k in enumerate(self.keys) if k[0] in runs]
        t = torch.tensor(idx, dtype=torch.long)
        return ActionSequences(self.x[t], self.legal[t], self.y[t], [self.keys[i] for i in idx])

    def counts(self):
        """Real steps per action, every action listed."""
        y = self.y[self.steps()]
        return {a: int((y == i).sum()) for i, a in enumerate(ACTIONS)}

    def summary(self):
        return {"runs": len(set(self.runs)), "hands": len({k[:2] for k in self.keys}),
                "sequences": len(self), "steps": int(self.steps().sum())}


def build(ex, x, prev_action=False):
    """ActionSequences from an Examples and its [n, D] feature matrix."""
    rows = {}
    for i, key in enumerate(zip(ex.runs, ex.hands, ex.players)):  # ex is sorted by run, hand, seq
        rows.setdefault(key, []).append(i)
    keys = sorted(rows)
    n, t, d = len(keys), max((len(r) for r in rows.values()), default=0), x.shape[1]
    xs = torch.zeros(n, t, d)
    legal = torch.zeros(n, t, len(ACTIONS), dtype=torch.bool)
    y = torch.zeros(n, t, dtype=torch.long)
    for j, key in enumerate(keys):
        idx = torch.tensor(rows[key], dtype=torch.long)
        xs[j, :len(idx)] = x[idx]
        legal[j, :len(idx)] = ex.masks[idx]
        y[j, :len(idx)] = ex.labels[idx]
    if prev_action:
        xs = torch.cat([xs, previous_actions(y, legal.any(-1))], dim=2)
    return ActionSequences(xs, legal, y, keys)


def load_action_sequences(run_dirs, table=None, include_inferred=False, exclude_players=(), prev_action=False):
    """table: a KPI table (neural_network_incl_kpis.kpis.kpi_table) for the KPI
    variant, else None."""
    ex, _ = load_examples(run_dirs, include_inferred, exclude_players)
    if table is None:
        x = ex.features()
    else:
        from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.train import features
        x = features(ex, table)
    return build(ex, x, prev_action)
