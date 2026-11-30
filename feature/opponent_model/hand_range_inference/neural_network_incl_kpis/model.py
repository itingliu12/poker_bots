# model.py
"""
P(action | candidate holding, pre-action state, player KPIs).

The same MLP as neural_network/model.py (same hidden size, same masking), with
the NUM_KPIS running KPIs from kpis.py appended to the 27 original inputs:

    positions 0-26   exactly common/features.encode
    positions 27-31  vpip, pfr, aggression, fold_rate, hands_seen

Only the input width differs, so a comparison with the original model measures
what the KPIs add and nothing else.
"""

import torch

from feature.opponent_model.extract_player_stats import ACTIONS, STREETS
from feature.opponent_model.hand_range_inference.common.features import (
    INPUT_DIM,
    encode,
    feature_spec,
    holding_categories,
    legal_mask,
    state_scalars,
)
from feature.opponent_model.hand_range_inference.neural_network.model import HIDDEN, ActionModel
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import (
    HANDS_SEEN_CAP,
    KPI_NAMES,
    NUM_KPIS,
)

KPI_INPUT_DIM = INPUT_DIM + NUM_KPIS


def kpi_feature_spec(scope, window=None):
    spec = dict(feature_spec(), input_dim=KPI_INPUT_DIM)
    spec["kpis"] = {"names": list(KPI_NAMES), "hands_seen_cap": HANDS_SEEN_CAP, "scope": scope, "window": window}
    return spec


def encode_with_kpis(groups, categories, streets, scalars, kpis):
    """[n, KPI_INPUT_DIM]: the original encoding followed by the KPI columns."""
    return torch.cat([encode(groups, categories, streets, scalars), kpis.float()], dim=1)


def new_model():
    return ActionModel(KPI_INPUT_DIM, HIDDEN)


def save_checkpoint(path, model, scope, window=None, **meta):
    torch.save(
        {"state_dict": model.state_dict(), "hidden": HIDDEN, "features": kpi_feature_spec(scope, window),
         "meta": meta},
        path,
    )


def load_checkpoint(path):
    """(model in eval mode, checkpoint dict); refuses a different feature spec."""
    ckpt = torch.load(path, weights_only=True)
    kpis = ckpt["features"].get("kpis", {})
    if ckpt["features"] != kpi_feature_spec(kpis.get("scope"), kpis.get("window")):
        raise ValueError(f"{path} was trained with a different feature spec; retrain it")
    model = ActionModel(ckpt["features"]["input_dim"], ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class KpiModelLikelihood:
    """
    Drop-in likelihood for bayesian.tracker.RangeTracker. Before replaying a
    run, set `kpis` to {(hand_number, player): [NUM_KPIS floats]} for that run
    (kpis.run_table); a player with no entry gets an all-zero, no-history row.
    """

    def __init__(self, model, train_counts=None, kpis=None):
        self.model = model
        self.train_counts = train_counts
        self.kpis = kpis or {}

    @classmethod
    def from_checkpoint(cls, path):
        model, ckpt = load_checkpoint(path)
        return cls(model, ckpt["meta"].get("train_counts")), ckpt

    @torch.no_grad()
    def __call__(self, holdings, groups, board, event):
        n = len(holdings)
        a = ACTIONS.index(event.action)
        mask = legal_mask(event.to_call, event.stack_before)
        if (self.train_counts and self.train_counts[a] == 0) or not mask[a]:
            return torch.ones(n, dtype=torch.float64)
        scalars = state_scalars(*(
            torch.full((n,), float(v)) for v in
            (event.players_left, event.to_call, event.pot_before, event.stack_before, event.big_blind)
        ))
        kpi = torch.tensor(self.kpis.get((event.hand_number, event.player), [0.0] * NUM_KPIS))
        x = encode_with_kpis(groups, holding_categories(holdings, board),
                             torch.full((n,), STREETS.index(event.street), dtype=torch.long),
                             scalars, kpi.expand(n, NUM_KPIS))
        logits = self.model(x, torch.tensor(mask).expand(n, len(ACTIONS)))
        return torch.softmax(logits, dim=1)[:, a].double()
