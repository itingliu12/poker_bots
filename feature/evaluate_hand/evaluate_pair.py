# feature/evaluate_hand/evaluate_pair.py
"""
Evaluate OUR pair of hole cards: what class they are, what pair they make, and
how much equity they have.

    preflop_class(hole)                       -> "AKs" / "T9o" / "QQ"  (169 classes)
    preflop_equity(hole, opponents)           -> O(1) lookup from preflop_table.json
    evaluate_pair(hole, board, phase)         -> {phase, has_pair, pair_type, pair_rank}
    estimate_equity(hole, board, opponents, simulations) -> float
        preflop  -> preflop_equity (table, no sims run)
        postflop -> shared postflop evaluator with uniform opponent ranges
"""
import json
import random
from pathlib import Path

from feature.evaluate_hand.hand_score import RANK_NAME, best_score, card_key
from feature.evaluate_hand.count_suits import remaining_deck

_TABLE_PATH = Path(__file__).with_name("preflop_table.json")
_PREFLOP_TABLE = None


# ------------------------------------------------------------------ preflop class
def preflop_class(hole):
    (r1, s1), (r2, s2) = sorted((card_key(c) for c in hole), reverse=True)
    n1, n2 = RANK_NAME.get(r1, str(r1)), RANK_NAME.get(r2, str(r2))
    if r1 == r2:
        return n1 + n2
    return n1 + n2 + ("s" if s1 == s2 else "o")


def _load_preflop_table():
    global _PREFLOP_TABLE
    if _PREFLOP_TABLE is None:
        _PREFLOP_TABLE = json.loads(_TABLE_PATH.read_text()) if _TABLE_PATH.exists() else {}
    return _PREFLOP_TABLE


def preflop_equity(hole, opponents, simulations=3000):
    """P(win) + P(tie)/2 vs `opponents` random hands, whole board to come.
    Table (10k sims/cell, ±0.5%); live Monte Carlo if the JSON is missing."""
    opponents = max(1, int(opponents))
    row = _load_preflop_table().get(preflop_class(hole))
    if row:
        return row[str(min(opponents, max(int(k) for k in row)))]
    return _monte_carlo(hole, [], opponents, simulations)


# ------------------------------------------------------------------ pair type
def evaluate_pair(hole_cards, community_cards, phase="preflop"):
    """pair_type: pocket_pair, overpair, pocket_pair_below_board, top_pair,
    middle_pair, bottom_pair, board_pair, none. Only reports a pair when a pair
    is our BEST made hand."""
    hole = [card_key(c) for c in hole_cards]
    board = [card_key(c) for c in community_cards]
    result = {"phase": phase, "has_pair": False, "pair_type": "none", "pair_rank": None}
    if len(hole) != 2:
        raise ValueError("Expected exactly two hole cards")

    if len(board) < 3:
        if hole[0][0] == hole[1][0]:
            result.update(has_pair=True, pair_type="pocket_pair", pair_rank=hole[0][0])
        return result

    score = best_score(hole + board)
    if score[0] != 1:
        return result
    pair_rank = score[1][0]                      # tiebreaks are a tuple: (pair, k1, k2, k3)
    board_ranks = [r for r, _ in board]
    hole_ranks = [r for r, _ in hole]

    if hole_ranks[0] == hole_ranks[1] == pair_rank:
        pair_type = "overpair" if pair_rank > max(board_ranks) else "pocket_pair_below_board"
    elif pair_rank in hole_ranks:
        if pair_rank == max(board_ranks):
            pair_type = "top_pair"
        elif pair_rank == min(board_ranks):
            pair_type = "bottom_pair"
        else:
            pair_type = "middle_pair"
    else:
        pair_type = "board_pair"
    result.update(has_pair=True, pair_type=pair_type, pair_rank=pair_rank)
    return result


# ------------------------------------------------------------------ equity
def _monte_carlo(hole, board, opponents, simulations, rng=random):
    hole = [card_key(c) for c in hole]
    board = [card_key(c) for c in board]
    if len(hole) != 2 or len(set(hole + board)) != len(hole) + len(board):
        raise ValueError("Invalid or duplicate known cards")
    deck = remaining_deck(hole, board)
    to_come = 5 - len(board)
    if to_come < 0 or opponents < 1 or to_come + 2 * opponents > len(deck):
        raise ValueError("Invalid simulation parameters")
    wins = 0.0
    for _ in range(simulations):
        drawn = rng.sample(deck, to_come + 2 * opponents)
        full = board + drawn[:to_come]
        mine = best_score(hole + full)
        scores = [mine] + [best_score(drawn[i:i + 2] + full) for i in range(to_come, len(drawn), 2)]
        best = max(scores)
        if mine == best:
            wins += 1 / scores.count(best)
    return wins / simulations


def estimate_equity(hole_cards, community_cards, opponents=1, simulations=200):
    if not community_cards:
        return preflop_equity(hole_cards, opponents)
    # Preserve the float-returning API for existing callers while sharing the
    # verified postflop implementation. New callers can request the full result.
    from feature.evaluate_hand.postflop_evaluator import evaluate_postflop
    return evaluate_postflop(
        hole_cards, community_cards, num_opponents=opponents, samples=simulations,
    ).showdown_equity
