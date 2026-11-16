# tracker.py
"""
Bayesian range tracker: P(opponent's starting-hand group | the actions seen).

One RangeTracker holds one opponent's range for one hand: a weight per legal
two-card holding. Each new action multiplies every holding's weight by
P(observed action | holding, state before the action) and renormalises. Weights
summed by starting-hand group give the 10 probabilities.

    tracker = RangeTracker(likelihood, known_cards=["AS", "KD"])
    tracker.observe(event)            # an ActionEvent, once per action
    tracker.group_probabilities()     # {1: p1, ..., 10: p10}

`likelihood(holdings, groups, board, event)` returns P(observed action) for each
holding as a float tensor; ModelLikelihood builds one from a trained checkpoint.
"""

from dataclasses import dataclass
from itertools import combinations

import torch

from feature.evaluate_hand.count_suits import FULL_DECK
from feature.opponent_model.extract_player_stats import ACTIONS, STREETS
from feature.opponent_model.hand_range_inference.common.features import (
    NUM_GROUPS,
    card_label,
    encode,
    holding_categories,
    holding_groups,
    legal_mask,
    parse_card,
    state_scalars,
)
from feature.opponent_model.hand_range_inference.neural_network.model import load_checkpoint

PROB_FLOOR = 1e-6  # keeps one surprising action from zeroing a holding for good


@dataclass(frozen=True)
class ActionEvent:
    """One opponent action with the state before it. `board` is the community
    cards visible at that moment, as labels like "AS" or "10D"."""
    hand_number: int
    seq: int
    street: str
    action: str
    to_call: float
    pot_before: float
    stack_before: float
    players_left: int
    big_blind: float
    board: tuple = ()
    player: str = ""


def event_from_row(row):
    """ActionEvent from a data.load_rows row. Hole cards are deliberately left out."""
    return ActionEvent(
        hand_number=row["hand_number"], seq=row["seq"], street=row["street"],
        action=row["action"], to_call=row["to_call"], pot_before=row["pot_before"],
        stack_before=row["stack_before"], players_left=row["players_left"],
        big_blind=row["big_blind"], board=tuple(row["board"]), player=row["player"],
    )


class ModelLikelihood:
    """P(observed action | holding, state) from a trained ActionModel."""

    def __init__(self, model, train_counts=None):
        self.model = model
        self.train_counts = train_counts

    @classmethod
    def from_checkpoint(cls, path):
        model, ckpt = load_checkpoint(path)
        return cls(model, ckpt["meta"].get("train_counts")), ckpt

    @torch.no_grad()
    def __call__(self, holdings, groups, board, event):
        n = len(holdings)
        a = ACTIONS.index(event.action)
        mask = legal_mask(event.to_call, event.stack_before)
        # Uninformative cases leave every weight unchanged: a class the model
        # never saw in training, or an action the rebuilt mask calls illegal.
        if (self.train_counts and self.train_counts[a] == 0) or not mask[a]:
            return torch.ones(n, dtype=torch.float64)
        scalars = state_scalars(*(
            torch.full((n,), float(v)) for v in
            (event.players_left, event.to_call, event.pot_before, event.stack_before, event.big_blind)
        ))
        x = encode(groups, holding_categories(holdings, board),
                   torch.full((n,), STREETS.index(event.street), dtype=torch.long), scalars)
        logits = self.model(x, torch.tensor(mask).expand(n, len(ACTIONS)))
        return torch.softmax(logits, dim=1)[:, a].double()


class RangeTracker:
    def __init__(self, likelihood, known_cards=(), board=(), holdings=None):
        """
        known_cards: our own hole cards. They and the visible board are excluded
        from the candidates. holdings: an explicit candidate list (default: every
        legal two-card combination, equally weighted).
        """
        self.likelihood = likelihood
        self.known = {parse_card(c) for c in known_cards}
        self.board = []
        if holdings is None:
            deck = [c for c in FULL_DECK if c not in self.known]
            holdings = combinations(deck, 2)
        self.holdings = [tuple(parse_card(c) for c in h) for h in holdings]
        self.holdings = [h for h in self.holdings if not (set(h) & self.known)]
        self.groups = holding_groups(self.holdings)
        self.weights = torch.full((len(self.holdings),), 1.0, dtype=torch.float64)
        self._seen = set()
        self._last_seq = None
        self.history = []
        self.set_board(board)

    def set_board(self, cards):
        """Add visible board cards: drop holdings containing one, renormalise."""
        for c in map(parse_card, cards):
            if c not in self.board:
                self.board.append(c)
        keep = [i for i, h in enumerate(self.holdings) if not (set(h) & set(self.board))]
        if not keep:
            raise ValueError("no legal holdings left")
        if len(keep) < len(self.holdings):
            idx = torch.tensor(keep, dtype=torch.long)
            self.holdings = [self.holdings[i] for i in keep]
            self.groups, self.weights = self.groups[idx], self.weights[idx]
        self.weights = self.weights / self.weights.sum()

    def observe(self, event):
        """
        Fold one action into the range. Returns False, changing nothing, if this
        (hand, seq) was already processed, so replayed broadcasts are harmless.
        Actions must arrive in sequence: an unseen seq below the last raises.
        """
        key = (event.hand_number, event.seq)
        if key in self._seen:
            return False
        if self._last_seq is not None and key < self._last_seq:
            raise ValueError(f"action {key} arrived after {self._last_seq}")
        self.set_board(event.board)
        like = self.likelihood(self.holdings, self.groups, self.board, event).double()
        self.weights = self.weights * like.clamp(min=PROB_FLOOR)
        self.weights = self.weights / self.weights.sum()
        self._seen.add(key)
        self._last_seq = key
        self.history.append({"seq": event.seq, "action": event.action,
                             "groups": self.group_probabilities()})
        return True

    def group_probabilities(self):
        """{1..10: probability}; 0.0 for a group with no legal holdings."""
        return self._by_group(self.weights)

    def baseline_group_probabilities(self):
        """No-information baseline: legal combinations per group, same holdings."""
        return self._by_group(torch.ones_like(self.weights) / len(self.weights))

    def weighted_holdings(self):
        """[((card, card), weight)] largest weight first; cards as labels."""
        order = self.weights.argsort(descending=True).tolist()
        return [(tuple(card_label(c) for c in self.holdings[i]), self.weights[i].item()) for i in order]

    def _by_group(self, weights):
        totals = torch.zeros(NUM_GROUPS, dtype=torch.float64).index_add_(0, self.groups, weights)
        return {g + 1: totals[g].item() for g in range(NUM_GROUPS)}


class HandRangeTracker:
    """One RangeTracker per opponent for a single hand, created on first sight."""

    def __init__(self, likelihood, known_cards=()):
        self.likelihood = likelihood
        self.known_cards = tuple(known_cards)
        self.ranges = {}

    def observe(self, event):
        r = self.ranges.get(event.player)
        if r is None:
            r = self.ranges[event.player] = RangeTracker(self.likelihood, self.known_cards)
        return r.observe(event)

    def group_probabilities(self, player):
        return self.ranges[player].group_probabilities()
