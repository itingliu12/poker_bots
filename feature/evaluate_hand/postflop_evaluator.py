"""Shared flop/turn/river equity against weighted, specific opponent hands.

Weights describe independent prior ranges, conditioned jointly on cards not
colliding. They are supplied by the caller; the online opponent range model
updates them from actions. No opponent's actual hidden cards are read here.
"""
from __future__ import annotations

from bisect import bisect
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from itertools import combinations
import math
import random
from time import monotonic

from feature.evaluate_hand.count_suits import FULL_DECK
from feature.evaluate_hand.hand_score import best_score, card_key, hand_name


@lru_cache(maxsize=50000)
def _score(cards):
    # Sorted immutable keys reuse deterministic showdown scores across runouts.
    return best_score(cards)


def _rank(cards):
    return _score(tuple(sorted(cards)))


def _normalize_range(weights, known):
    """Remove hero/board blockers and normalize a specific-combination range."""
    if weights is None:
        deck = [card for card in FULL_DECK if card not in known]
        weights = dict.fromkeys(combinations(deck, 2), 1.0)
    if not isinstance(weights, Mapping):
        raise ValueError("Each range must map two-card combinations to weights")
    entries = []
    for combo, weight in weights.items():
        if not isinstance(combo, (tuple, list)) or len(combo) != 2:
            raise ValueError("Range keys must contain exactly two cards")
        hand = tuple(sorted(card_key(card) for card in combo))
        if hand[0] == hand[1]:
            raise ValueError("A range combination contains a duplicate card")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise ValueError("Range weights must be finite nonnegative numbers")
        if not known.intersection(hand) and weight:
            entries.append((hand, weight))
    if not entries:
        # Empty caller ranges are not silently replaced with random hands.
        raise ValueError("Opponent range has no positive legal combinations")
    # Scale before summing so very large, finite weights do not overflow.
    scale = max(weight for _, weight in entries)
    combined = {}
    for hand, weight in entries:
        combined[hand] = combined.get(hand, 0.0) + weight / scale
    total = math.fsum(combined.values())
    return tuple((hand, weight / total) for hand, weight in sorted(combined.items()))


@dataclass(frozen=True)
class PostflopEvaluation:
    street: str
    hero_hand_class: str
    num_opponents: int
    showdown_equity: float
    win_probability: float
    tie_probability: float
    loss_probability: float
    current_range_advantage: float
    samples: int
    attempts: int
    method: str
    equity_standard_error: float
    opponent_range_summary: tuple
    confidence: str
    budget_exhausted: bool
    pot_equities: tuple = ()
    expected_payout: float | None = None
    payout_standard_error: float | None = None
    outcome_estimates: dict = field(default_factory=dict)

    def to_strategy_payload(self):
        return asdict(self)


def evaluate_postflop(hole_cards, community_cards, *, num_opponents=1,
                      opponent_ranges=None, samples=1000, seed=None, method="auto",
                      max_exact_outcomes=50000, time_limit=1.0, max_attempts=100000,
                      pots=None, player_id=None, opponent_ids=None,
                      outcome_evaluator=None):
    """Return evaluation data; strategy chooses actions and bet sizes.

    opponent_ranges is one mapping per opponent, or None for uniform ranges.
    Keys are pairs of internal (rank, suit) cards; weights need not sum to one.
    Exact enumeration is heads-up only and bounded by max_exact_outcomes.
    Monte Carlo stops at samples, max_attempts, or time_limit; no accepted draws
    raises ValueError/TimeoutError. A fixed seed is reproducible when the sample
    budget is reached before the wall-clock deadline. Optional pots contain
    amount and eligible_player_ids; all opponent hands are still sampled jointly
    so cards held by opponents outside a pot remain blockers.

    An optional outcome_evaluator receives simulated scores keyed by player ID
    and returns finite numeric metrics. Their means and standard errors are
    returned as data; the evaluator never selects an action. This mode also
    supports a zero-card board for preflop all-in settlement comparisons.
    """
    started = monotonic()
    for value, name in ((num_opponents, "num_opponents"), (samples, "samples"),
                        (max_exact_outcomes, "max_exact_outcomes"), (max_attempts, "max_attempts")):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(time_limit) not in (int, float) or not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and positive")
    if method not in ("auto", "exact", "monte_carlo"):
        raise ValueError("Unknown evaluation method")
    hole = tuple(card_key(card) for card in hole_cards)
    board = tuple(card_key(card) for card in community_cards)
    if outcome_evaluator is not None and not callable(outcome_evaluator):
        raise ValueError("outcome_evaluator must be callable")
    board_sizes = (0, 3, 4, 5) if outcome_evaluator is not None else (3, 4, 5)
    if len(hole) != 2 or len(board) not in board_sizes:
        raise ValueError("Expected two hole cards and a flop, turn, or river board")
    known = set(hole + board)
    if len(known) != len(hole + board):
        raise ValueError("Duplicate known cards")
    deck = tuple(card for card in FULL_DECK if card not in known)
    to_come = 5 - len(board)
    if 2 * num_opponents + to_come > len(deck):
        raise ValueError("Too many opponents for the remaining deck")
    if opponent_ranges is not None:
        try:
            opponent_ranges = tuple(opponent_ranges)
        except TypeError as error:
            raise ValueError("opponent_ranges must contain one mapping per opponent") from error
        if len(opponent_ranges) != num_opponents:
            raise ValueError("Supply exactly one range per active opponent")
    else:
        opponent_ranges = (None,) * num_opponents
    ranges = tuple(_normalize_range(weights, known) for weights in opponent_ranges)
    summary = tuple({"combinations": len(weights),
                     "source": "uniform" if original is None else "supplied_weights"}
                    for weights, original in zip(ranges, opponent_ranges))

    if pots is not None and not isinstance(pots, (tuple, list)):
        raise ValueError("pots must be a sequence of pot mappings")
    pot_specs = tuple(pots or ())
    ids = tuple(opponent_ids or ())
    if pot_specs or outcome_evaluator is not None:
        if (not isinstance(player_id, str) or len(ids) != num_opponents
                or any(not isinstance(pid, str) for pid in ids)
                or len(set(ids)) != len(ids) or player_id in ids):
            raise ValueError("Pots require hero ID and unique ordered opponent IDs")
        known_ids = {player_id, *ids}
        for pot in pot_specs:
            if not isinstance(pot, Mapping):
                raise ValueError("Each pot must be a mapping")
            amount, eligible = pot.get("amount"), pot.get("eligible_player_ids")
            if (type(amount) is not int or amount <= 0
                    or not isinstance(eligible, (tuple, list)) or not eligible
                    or any(not isinstance(pid, str) for pid in eligible)
                    or len(set(eligible)) != len(eligible) or not set(eligible) <= known_ids):
                raise ValueError("Invalid pot amount or eligibility")
    pot_totals = [0.0] * len(pot_specs)
    payout_total = payout_second = 0.0
    outcome_totals = {}

    # On heads-up river, even a complete range has only 990 hands. Restricted
    # flop/turn ranges can also be enumerated; larger problems use simulations.
    outcomes = len(ranges[0]) * math.comb(len(deck) - 2, to_come)
    exact = num_opponents == 1 and outcomes <= max_exact_outcomes
    if method == "exact" and not exact:
        raise ValueError("Exact evaluation requires heads-up and a sufficient outcome budget")
    exact = exact and method != "monte_carlo"
    deadline = started + time_limit
    hero_current = _rank(hole + board) if board else None
    totals = [0.0] * 7  # mass, equity, equity squared, win, tie, loss, current advantage
    accepted = attempts = 0

    def record(hands, full_board, weight):
        nonlocal accepted, payout_total, payout_second
        hero = _rank(hole + full_board)
        others = [_rank(hand + full_board) for hand in hands]
        best = max([hero] + others)
        winners = 1 + others.count(hero) if hero == best else 0
        share = 1 / winners if winners else 0.0
        payout = 0.0
        scores = dict(zip(ids, others))
        scores[player_id] = hero
        for index, pot in enumerate(pot_specs):
            eligible = set(pot["eligible_player_ids"])
            share_for_pot = 0.0
            if player_id in eligible:
                best_for_pot = max(scores[pid] for pid in eligible)
                if hero == best_for_pot:
                    share_for_pot = 1 / sum(scores[pid] == best_for_pot for pid in eligible)
            pot_totals[index] += weight * share_for_pot
            payout += pot["amount"] * share_for_pot
        payout_total += weight * payout
        payout_second += weight * payout * payout
        if outcome_evaluator is not None:
            metrics = outcome_evaluator(scores)
            if (not isinstance(metrics, Mapping) or not metrics
                    or any(not isinstance(name, str) or type(value) not in (int, float)
                           or not math.isfinite(value) for name, value in metrics.items())):
                raise ValueError("Outcome metrics must map names to finite numbers")
            if outcome_totals and set(metrics) != set(outcome_totals):
                raise ValueError("Outcome metric names changed between draws")
            for name, value in metrics.items():
                total = outcome_totals.setdefault(name, [0.0, 0.0])
                total[0] += weight * value
                total[1] += weight * value * value
        # Current made-hand advantage is strictly ahead of ALL opponents now.
        # It excludes ties and differs from final equity before the river.
        ahead = bool(board) and all(hero_current > _rank(hand + board) for hand in hands)
        values = (1, share, share * share, winners == 1, winners > 1, winners == 0, ahead)
        for index, value in enumerate(values):
            totals[index] += weight * value
        accepted += 1

    if exact:
        # Every legal runout has equal probability conditional on opponent cards.
        # Each combo has the same number of runouts, so its weight can be reused.
        for hand, weight in ranges[0]:
            available = [card for card in deck if card not in hand]
            for runout in combinations(available, to_come):
                if monotonic() >= deadline:
                    # Returning a truncated enumeration would bias the result.
                    raise TimeoutError("Exact evaluation exceeded its time budget")
                record((hand,), board + runout, weight)
        attempts = accepted
    else:
        rng = random.Random(seed)
        choices = []
        for weights in ranges:
            hands, cumulative, total = [], [], 0.0
            for hand, weight in weights:
                hands.append(hand)
                total += weight
                cumulative.append(total)
            choices.append((hands, cumulative))
        # Draw each independent prior, then reject the ENTIRE joint assignment
        # on collision. Sequentially renormalizing each later player's range
        # would bias the earlier player's distribution.
        while accepted < samples and attempts < max_attempts and monotonic() < deadline:
            attempts += 1
            hands = tuple(hands[min(bisect(cumulative, rng.random() * cumulative[-1]), len(hands) - 1)]
                          for hands, cumulative in choices)
            used = {card for hand in hands for card in hand}
            if len(used) != 2 * num_opponents:
                continue
            available = [card for card in deck if card not in used]
            runout = tuple(rng.sample(available, to_come))
            record(hands, board + runout, 1.0)
        if not accepted:
            if monotonic() >= deadline:
                raise TimeoutError("No samples completed within the time budget")
            raise ValueError("No compatible joint range sample within the attempt budget")

    mass, equity, second, win, tie, loss, advantage = totals
    mean = equity / mass
    # Error measures Monte Carlo sampling uncertainty only, not range accuracy.
    # One draw cannot estimate variance; report the worst-case bound instead.
    error = 0.0 if exact else (.5 if accepted == 1 else
            math.sqrt(max(0.0, second / mass - mean * mean) / (accepted - 1)))
    outcome_estimates = {
        name: {
            "mean": total / mass,
            "standard_error": (0.0 if exact else (None if accepted == 1 else
                math.sqrt(max(0.0, second / mass - (total / mass) ** 2) / (accepted - 1)))),
        }
        for name, (total, second) in outcome_totals.items()
    }
    return PostflopEvaluation(
        {0: "preflop", 3: "flop", 4: "turn", 5: "river"}[len(board)],
        hand_name(hero_current) if board else "not_evaluated_preflop",
        num_opponents, mean, win / mass, tie / mass, loss / mass, advantage / mass,
        accepted, attempts, "exact" if exact else "monte_carlo", error, summary,
        "exact_given_ranges" if exact else "estimated_given_ranges",
        not exact and accepted < samples,
        tuple(total / mass for total in pot_totals),
        payout_total / mass if pot_specs else None,
        (0.0 if exact else (sum(p["amount"] for p in pot_specs) / 2 if accepted == 1 else
         math.sqrt(max(0.0, payout_second / mass - (payout_total / mass) ** 2) / (accepted - 1))))
        if pot_specs else None,
        outcome_estimates,
    )
