# model.py
"""
P(starting-hand group | the player's actions so far): one GRU layer of 32
hidden units, then one fully connected layer with 10 outputs (groups 1-10).

The 32 hidden units are the memory carried from one action to the next: after
each action the GRU folds that step into them, and the linear layer reads the
10 group logits off them. So unlike neural_network/ (P(action | holding) fed
to a Bayesian tracker), this model outputs the range itself.

The same class serves gru/ (no KPIs) and gru_incl_kpis/; only the input width
differs, recorded in the checkpoint's spec.
"""

import torch
from torch import nn

from feature.opponent_model.extract_player_stats import ACTIONS, STREETS
from feature.opponent_model.hand_range_inference.common.features import (
    CALL_RATIO_CAP,
    NUM_GROUPS,
    PLAYERS_LEFT_CAP,
    STACK_BB_CAP,
)
from feature.opponent_model.hand_range_inference.gru.sequences import encode_steps, step_dim
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import HANDS_SEEN_CAP, KPI_NAMES

HIDDEN = 32


class GRURangeModel(nn.Module):
    def __init__(self, input_dim, hidden=HIDDEN, n_groups=NUM_GROUPS):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_groups)

    def forward(self, x, h0=None):
        """x [batch, steps, input_dim] -> (group logits [batch, steps, 10], last hidden [1, batch, 32])."""
        out, h = self.gru(x, h0)
        return self.fc(out), h


def gru_spec(kpis=None):
    """kpis: None, or {"scope": ..., "window": ...} for the KPI variant."""
    spec = {
        "version": 1,
        "arch": "gru",
        "hidden": HIDDEN,
        "input_dim": step_dim(kpis is not None),
        "num_groups": NUM_GROUPS,
        "actions": list(ACTIONS),
        "streets": list(STREETS),
        "scalars": ["players_left", "to_call_over_pot", "stack_bb"],
        "players_left_cap": PLAYERS_LEFT_CAP,
        "call_ratio_cap": CALL_RATIO_CAP,
        "stack_bb_cap": STACK_BB_CAP,
        "kpis": None,
    }
    if kpis is not None:
        spec["kpis"] = {"names": list(KPI_NAMES), "hands_seen_cap": HANDS_SEEN_CAP,
                        "scope": kpis["scope"], "window": kpis["window"]}
    return spec


def save_checkpoint(path, model, kpis=None, **meta):
    torch.save({"state_dict": model.state_dict(), "features": gru_spec(kpis), "meta": meta}, path)


def load_checkpoint(path):
    """(model in eval mode, checkpoint dict); refuses a different feature spec."""
    ckpt = torch.load(path, weights_only=True)
    kpis = ckpt["features"].get("kpis")
    if ckpt["features"] != gru_spec(kpis):
        raise ValueError(f"{path} was trained with a different feature spec; retrain it")
    model = GRURangeModel(ckpt["features"]["input_dim"], ckpt["features"]["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class GRURangeTracker:
    """
    One opponent, one hand, live: feed each action as it happens.

        tracker = GRURangeTracker(model, kpis=[...])   # kpis only for the KPI model
        tracker.observe(event)                         # bayesian.tracker.ActionEvent
        tracker.group_probabilities()                  # {1: p1, ..., 10: p10}

    Before any action it returns the model's output for no history, i.e. a
    uniform 0.1 each (the GRU has not been run yet).
    """

    def __init__(self, model, kpis=None):
        self.model = model
        self.kpis = kpis
        self.h = None
        self._probs = torch.full((NUM_GROUPS,), 1.0 / NUM_GROUPS)
        self._seen = set()

    @torch.no_grad()
    def observe(self, event):
        key = (event.hand_number, event.seq)
        if key in self._seen:
            return False
        row = {"action": event.action, "street": event.street, "players_left": event.players_left,
               "to_call": event.to_call, "pot_before": event.pot_before, "stack_before": event.stack_before,
               "big_blind": event.big_blind}
        x = encode_steps([row], self.kpis)[None]  # [1, 1, D]
        logits, self.h = self.model(x, self.h)
        self._probs = torch.softmax(logits[0, -1], dim=0)
        self._seen.add(key)
        return True

    def group_probabilities(self):
        return {g + 1: self._probs[g].item() for g in range(NUM_GROUPS)}
