# features.py
"""
Feature code shared by training and range tracking. Both must call exactly
these functions, so a candidate holding is encoded the same way in both places.

A decision is described by what was known before the action:
    starting-hand group (1-10, fixed for the hand), made-hand category from the
    hole cards and the board visible at the time (or "preflop" with no board),
    street, players left, to_call / pot_before, stack in big blinds.
The action amount, pot_after, stack_after, future cards and showdown results
are never inputs.
"""

import torch
import torch.nn.functional as F

from feature.evaluate_hand.evaluate_pair import preflop_class
from feature.evaluate_hand.hand_score import CATEGORY_NAME, best_score
from feature.opponent_model.extract_player_stats import ACTIONS, HAND_GROUPS, STREETS

NUM_GROUPS = 10
CATEGORIES = ("preflop",) + CATEGORY_NAME
INPUT_DIM = NUM_GROUPS + len(CATEGORIES) + len(STREETS) + 3

PLAYERS_LEFT_CAP = 10.0
CALL_RATIO_CAP = 5.0
STACK_BB_CAP = 200.0

_SUIT_IDX = {"H": 0, "D": 1, "C": 2, "S": 3}
_RANKS = {"A": 14, "K": 13, "Q": 12, "J": 11}
_RANK_LABEL = {14: "A", 13: "K", 12: "Q", 11: "J"}


def parse_card(label):
    """'10D' -> (10, 1). Tuples pass through, so callers can use either form."""
    if not isinstance(label, str):
        return tuple(label)
    rank, suit = label[:-1], label[-1]
    return (_RANKS.get(rank) or int(rank)), _SUIT_IDX[suit]


def card_label(card):
    rank, suit = card
    return f"{_RANK_LABEL.get(rank, rank)}{'HDCS'[suit]}"


def holding_group(holding):
    """Starting-hand group index 0-9 (group 1 is index 0) of two cards."""
    return HAND_GROUPS[preflop_class(list(holding))] - 1


def hand_category(holding, board):
    """Index into CATEGORIES: 0 with fewer than 3 board cards, else 1 + made hand."""
    if len(board) < 3:
        return 0
    return 1 + best_score(list(holding) + list(board))[0]


def holding_groups(holdings):
    return torch.tensor([holding_group(h) for h in holdings], dtype=torch.long)


def holding_categories(holdings, board):
    return torch.tensor([hand_category(h, board) for h in holdings], dtype=torch.long)


def legal_mask(to_call, stack_before):
    """
    [fold, check, call, raise] legality, rebuilt from the pre-action state.
    Fold needs a bet to face, check needs none, call needs one, and a raise
    needs chips left beyond the call.
    """
    return [to_call > 0, to_call <= 0, to_call > 0, stack_before > to_call]


def state_scalars(players_left, to_call, pot_before, stack_before, big_blind):
    """[n, 3] scaled scalars. Inputs are float tensors of length n. A zero pot
    gives a call ratio of 0 and a zero big blind is treated as 1."""
    ratio = torch.where(
        pot_before > 0, to_call / pot_before.clamp(min=1e-9), torch.zeros_like(to_call)
    )
    stack_bb = stack_before / big_blind.clamp(min=1.0)
    return torch.stack(
        [
            players_left.clamp(0, PLAYERS_LEFT_CAP) / PLAYERS_LEFT_CAP,
            ratio.clamp(0, CALL_RATIO_CAP) / CALL_RATIO_CAP,
            stack_bb.clamp(0, STACK_BB_CAP) / STACK_BB_CAP,
        ],
        dim=1,
    )


def encode(groups, categories, streets, scalars):
    """[n, INPUT_DIM] float features from per-row index tensors and scalars."""
    return torch.cat(
        [
            F.one_hot(groups, NUM_GROUPS).float(),
            F.one_hot(categories, len(CATEGORIES)).float(),
            F.one_hot(streets, len(STREETS)).float(),
            scalars.float(),
        ],
        dim=1,
    )


def feature_spec():
    """Everything needed to rebuild the encoding; stored in the checkpoint."""
    return {
        "version": 1,
        "input_dim": INPUT_DIM,
        "num_groups": NUM_GROUPS,
        "categories": list(CATEGORIES),
        "streets": list(STREETS),
        "actions": list(ACTIONS),
        "scalars": ["players_left", "to_call_over_pot", "stack_bb"],
        "players_left_cap": PLAYERS_LEFT_CAP,
        "call_ratio_cap": CALL_RATIO_CAP,
        "stack_bb_cap": STACK_BB_CAP,
    }
