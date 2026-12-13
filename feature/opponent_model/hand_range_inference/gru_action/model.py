# model.py
"""
P(action | candidate holding, this state, the earlier states of the hand):
the neural network's inputs and output, with a GRU in place of its hidden
layer.

    neural_network/   27 inputs -> Linear(32) + ReLU -> Linear(4 actions)
    gru_action/       27 inputs -> GRU(32)           -> Linear(4 actions)

Same 27 inputs (32 with the KPIs, gru_action_incl_kpis/), same legal-action
mask, same 4-action output, read through the same Bayesian tracker: after
each action every candidate holding's weight is multiplied by P(that action |
holding, ...). The difference is memory: the MLP scores each action alone,
the GRU carries 32 hidden units per candidate holding from one action of the
hand to the next, so "how would K-T act here" can depend on how a K-T would
have played the earlier streets.

The prev_action variant (gru_action_prev, gru_action_prev_kpis) also gets
the player's previous action in the hand as a one-hot (sequences.PREV_DIM),
so the memory can learn patterns like "raised preflop, then checked".

GRUActionRangeTracker is a bayesian.tracker.RangeTracker whose likelihood is
this model, with one hidden state per candidate holding (dropped with the
holding when a board card rules it out).
"""

import torch
from torch import nn

from feature.opponent_model.extract_player_stats import ACTIONS, STREETS
from feature.opponent_model.hand_range_inference.bayesian.tracker import RangeTracker
from feature.opponent_model.hand_range_inference.common.features import (
    INPUT_DIM,
    encode,
    feature_spec,
    holding_categories,
    legal_mask,
    state_scalars,
)
from feature.opponent_model.hand_range_inference.gru_action.sequences import PREV_DIM
from feature.opponent_model.hand_range_inference.neural_network.model import MASK_FILL
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import NUM_KPIS
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import (
    encode_with_kpis,
    kpi_feature_spec,
)

ARCH = "gru_action"
HIDDEN = 32


class GRUActionModel(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden=HIDDEN, n_actions=len(ACTIONS)):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_actions)

    def forward(self, x, mask=None, h0=None):
        """x [batch, steps, D], mask [batch, steps, 4] True where legal ->
        (action logits [batch, steps, 4], last hidden [1, batch, 32])."""
        out, h = self.gru(x, h0)
        logits = self.fc(out)
        return (logits if mask is None else logits.masked_fill(~mask, MASK_FILL)), h


def action_spec(kpis=None, prev_action=False):
    """The neural network's feature spec (with KPIs: neural_network_incl_kpis's),
    tagged with the architecture; prev_action adds the previous-action inputs."""
    base = feature_spec() if kpis is None else kpi_feature_spec(kpis["scope"], kpis.get("window"))
    spec = dict(base, arch=ARCH, hidden=HIDDEN)
    if prev_action:
        spec.update(input_dim=base["input_dim"] + PREV_DIM, prev_action=["none"] + list(ACTIONS))
    return spec


def save_checkpoint(path, model, kpis=None, prev_action=False, **meta):
    torch.save({"state_dict": model.state_dict(), "features": action_spec(kpis, prev_action), "meta": meta},
               path)


def load_checkpoint(path):
    """(model in eval mode, checkpoint dict); refuses a different feature spec."""
    ckpt = torch.load(path, weights_only=True)
    if ckpt["features"] != action_spec(ckpt["features"].get("kpis"), bool(ckpt["features"].get("prev_action"))):
        raise ValueError(f"{path} was trained with a different feature spec; retrain it")
    model = GRUActionModel(ckpt["features"]["input_dim"], ckpt["features"]["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class GRUActionLikelihood:
    """A loaded action GRU. Like KpiModelLikelihood, the KPI variant reads
    `kpis` = {(hand_number, player): [NUM_KPIS floats]} (zeros if missing).
    Because it has memory, ranges come from new_tracker(), one per opponent
    per hand, instead of RangeTracker(likelihood)."""

    def __init__(self, model, train_counts=None, uses_kpis=False, prev_action=False):
        self.model = model
        self.train_counts = train_counts
        self.uses_kpis = uses_kpis
        self.prev_action = prev_action
        self.kpis = {}

    @classmethod
    def from_checkpoint(cls, path):
        model, ckpt = load_checkpoint(path)
        f = ckpt["features"]
        return cls(model, ckpt["meta"].get("train_counts"), bool(f.get("kpis")), bool(f.get("prev_action"))), ckpt

    def new_tracker(self, known_cards=()):
        return GRUActionRangeTracker(self, known_cards)


class GRUActionRangeTracker(RangeTracker):
    def __init__(self, likelihood, known_cards=()):
        self._lik = likelihood
        self._h = None  # [1, n holdings, HIDDEN], aligned with self.holdings
        self._prev = 0  # previous action as a PREV_DIM index: 0 none, 1 + ACTIONS.index
        super().__init__(self._step, known_cards)

    def set_board(self, cards):
        before = self.holdings
        super().set_board(cards)
        if self._h is not None and len(self.holdings) < len(before):
            alive = set(self.holdings)
            self._h = self._h[:, [i for i, h in enumerate(before) if h in alive]]

    @torch.no_grad()
    def _step(self, holdings, groups, board, event):
        """One GRU step for every candidate holding; P(observed action) each.
        The hidden states always advance, even when the action is left
        uninformative (the same two cases ModelLikelihood skips)."""
        n = len(holdings)
        a = ACTIONS.index(event.action)
        mask = legal_mask(event.to_call, event.stack_before)
        scalars = state_scalars(*(
            torch.full((n,), float(v)) for v in
            (event.players_left, event.to_call, event.pot_before, event.stack_before, event.big_blind)
        ))
        args = (groups, holding_categories(holdings, board),
                torch.full((n,), STREETS.index(event.street), dtype=torch.long), scalars)
        if self._lik.uses_kpis:
            kpi = torch.tensor(self._lik.kpis.get((event.hand_number, event.player), [0.0] * NUM_KPIS))
            x = encode_with_kpis(*args, kpi.expand(n, NUM_KPIS))
        else:
            x = encode(*args)
        if self._lik.prev_action:
            prev = torch.zeros(n, PREV_DIM)
            prev[:, self._prev] = 1.0
            x = torch.cat([x, prev], dim=1)
            self._prev = 1 + a
        logits, self._h = self._lik.model(x[:, None], torch.tensor(mask).expand(n, 1, len(ACTIONS)), self._h)
        if (self._lik.train_counts and self._lik.train_counts[a] == 0) or not mask[a]:
            return torch.ones(n, dtype=torch.float64)
        return torch.softmax(logits[:, 0], dim=1)[:, a].double()
