# gru_live.py
"""
The GRU range models behind the same live interface as the Bayesian tracker,
so LiveRangeTracker and the bot use them unchanged.

    GRUModel          stands where a ModelLikelihood stands: holds the model and,
                      for the KPI model, the `kpis` dict LiveKpis fills each hand
    GRUHandRanges     drop-in for bayesian.tracker.HandRangeTracker: one range
                      per opponent per hand, created on first sight
    GRUPlayerRange    drop-in for bayesian.tracker.RangeTracker

The GRU outputs P(group 1..10) directly. The live bot also needs a weight per
specific two-card holding (LiveRangeTracker.weighted_ranges, read by the
equity evaluator in RANGE_MODEL=on). The candidates are the ones the Bayesian
tracker keeps: every holding without our hole cards or a visible board card.

Hybrid weights (default): the GRU decides how much each GROUP gets; a
Bayesian tracker run alongside on the fine-tuned MLP (SHAPE_CHECKPOINT)
decides how that share is split among the group's holdings:

    weight(h) = P_gru(group of h) * bayes(h) / sum of bayes over h's group

The GRU never sees the board, so on its own it cannot tell K-T from A-Q
inside group 2 on a K-7-2 flop; the MLP scores every holding with the hand it
makes on the board, so after a flop bet the Kx holdings get more of group 2.
Group totals stay exactly the GRU's.

    RANGE_MODEL_SHAPE  "bayes" (default) the hybrid above; "even" spreads each
                       group's probability evenly over its holdings (the GRU
                       alone). If the MLP cannot be loaded, "even" is used.

A group left with no possible holding gets probability 0 and the rest are
renormalised, so group_probabilities() and the holding weights always agree.

Each opponent's hidden state starts at zero when they first act in a hand
and takes their actions in order, as in training (one sequence per player per
hand). The KPI model gets the player's KPIs from finished hands, fixed for
the hand, or zeros for a player with no history yet.
"""

import os
from pathlib import Path

import torch

from feature.opponent_model.hand_range_inference.bayesian.tracker import PROB_FLOOR, ModelLikelihood, RangeTracker
from feature.opponent_model.hand_range_inference.common.features import NUM_GROUPS
from feature.opponent_model.hand_range_inference.gru.model import GRURangeTracker, load_checkpoint
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import NUM_KPIS

# The within-group shape: the MLP fine-tuned like the GRUs (class games, 25% simulated)
SHAPE_CHECKPOINT = (Path(__file__).resolve().parent.parent / "neural_network" / "checkpoints"
                    / "model_org_debug" / "range_model_mix25.pt")
SHAPES = ("bayes", "even")
_shape_cache = {}


def load_shape():
    """The shape likelihood RANGE_MODEL_SHAPE asks for, or None for even
    splits. Loaded once and shared by the base and KPI GRUs."""
    shape = os.getenv("RANGE_MODEL_SHAPE", "bayes").lower()
    if shape not in SHAPES:
        raise ValueError(f"RANGE_MODEL_SHAPE must be one of {SHAPES}, not {shape!r}")
    if shape == "even":
        return None
    if SHAPE_CHECKPOINT not in _shape_cache:
        try:
            _shape_cache[SHAPE_CHECKPOINT], _ = ModelLikelihood.from_checkpoint(SHAPE_CHECKPOINT)
        except Exception as exc:  # the hybrid is a refinement; never stop the GRU over it
            print(f"Range shape model unavailable, splitting groups evenly: {exc}")
            _shape_cache[SHAPE_CHECKPOINT] = None
    return _shape_cache[SHAPE_CHECKPOINT]


class GRUModel:
    """A loaded GRU checkpoint. The KPI variant has a `kpis` attribute
    ({(hand_number, player): [NUM_KPIS floats]}), set by LiveKpis.record.
    `shape`: a ModelLikelihood that splits each group among its holdings, or
    None to split evenly."""

    def __init__(self, model, uses_kpis, shape=None):
        self.model = model
        self.uses_kpis = uses_kpis
        self.shape = shape
        if uses_kpis:
            self.kpis = {}

    @classmethod
    def from_checkpoint(cls, path):
        model, ckpt = load_checkpoint(path)
        return cls(model, bool(ckpt["features"].get("kpis")), load_shape()), ckpt

    def kpis_for(self, hand_number, player):
        if not self.uses_kpis:
            return None
        return self.kpis.get((hand_number, player)) or [0.0] * NUM_KPIS


class GRUPlayerRange(RangeTracker):
    """One opponent's range for one hand, read off the GRU after each action."""

    def __init__(self, gru, known_cards=(), kpis=None):
        self._gru = GRURangeTracker(gru.model, kpis)
        self._group_p = torch.full((NUM_GROUPS,), 1.0 / NUM_GROUPS, dtype=torch.float64)
        self._shape_model = getattr(gru, "shape", None)
        self._shape = None  # Bayesian weight per holding, aligned with self.holdings
        super().__init__(likelihood=None, known_cards=known_cards)
        if self._shape_model is not None:
            self._shape = torch.full((len(self.holdings),), 1.0 / len(self.holdings), dtype=torch.float64)

    def set_board(self, cards):
        before = self.holdings
        super().set_board(cards)  # drops holdings that contain a board card
        if self._shape is not None and len(self.holdings) < len(before):
            alive = set(self.holdings)
            self._shape = self._shape[[i for i, h in enumerate(before) if h in alive]]
        self._reweight()

    def observe(self, event):
        """Same contract as RangeTracker.observe: False for a replayed action,
        ValueError for one that arrives out of order."""
        key = (event.hand_number, event.seq)
        if key in self._seen:
            return False
        if self._last_seq is not None and key < self._last_seq:
            raise ValueError(f"action {key} arrived after {self._last_seq}")
        self.set_board(event.board)
        if self._shape is not None:  # the same update RangeTracker.observe makes
            like = self._shape_model(self.holdings, self.groups, self.board, event).double()
            self._shape = self._shape * like.clamp(min=PROB_FLOOR)
            self._shape = self._shape / self._shape.sum()
        self._gru.observe(event)
        probs = self._gru.group_probabilities()
        self._group_p = torch.tensor([probs[g + 1] for g in range(NUM_GROUPS)], dtype=torch.float64)
        self._reweight()
        self._seen.add(key)
        self._last_seq = key
        self.history.append({"seq": event.seq, "action": event.action, "groups": self.group_probabilities()})
        return True

    def _reweight(self):
        """weight(h) = P_gru(group) * shape(h) / shape total of the group;
        shape is 1 per holding for even splits."""
        shape = self._shape if self._shape is not None else torch.ones(len(self.holdings), dtype=torch.float64)
        totals = torch.zeros(NUM_GROUPS, dtype=torch.float64).index_add_(0, self.groups, shape)
        p = torch.where(totals > 0, self._group_p, torch.zeros_like(self._group_p))
        p = p / p.sum()
        self.weights = p[self.groups] * shape / totals[self.groups]


class GRUHandRanges:
    """Drop-in for HandRangeTracker: one GRUPlayerRange per opponent in a hand."""

    def __init__(self, gru, known_cards=()):
        self.gru = gru
        self.known_cards = tuple(known_cards)
        self.ranges = {}

    def observe(self, event):
        r = self.ranges.get(event.player)
        if r is None:
            kpis = self.gru.kpis_for(event.hand_number, event.player)
            r = self.ranges[event.player] = GRUPlayerRange(self.gru, self.known_cards, kpis)
        return r.observe(event)

    def group_probabilities(self, player):
        return self.ranges[player].group_probabilities()
