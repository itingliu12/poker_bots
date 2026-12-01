"""Preflop estimates and baseline advice; strategy owns final actions and sizing.

The bundled table estimates equity against random hands. Its generation method
has not been verified. Rankings compare 169 categories equally, not their
different numbers of physical combinations. Existing bot APIs remain separate.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from types import MappingProxyType

from feature.evaluate_hand.hand_score import SUIT_INDEX

# Canonical categories use descending ranks and distinguish suited/offsuit cards.
RANKS = "23456789TJQKA"
SUITS = {"H": 0, "D": 1, "C": 2, "S": 3}
EQUITY_PATH = Path(__file__).with_name("preflop_table.json")
HAND_KEYS = frozenset(
    [rank * 2 for rank in RANKS]
    + [high + low + kind for i, high in enumerate(RANKS)
       for low in RANKS[:i] for kind in ("s", "o")]
)


# Card normalization is local to this API so the existing showdown scorer keeps
# its current interface. Validate before sorting or indexing the equity table.
def _card(card):
    if isinstance(card, str):
        value = card.upper()
        if len(value) != 2 or value[0] not in RANKS or value[1] not in SUITS:
            raise ValueError("Expected a card such as AS or TD")
        return RANKS.index(value[0]) + 2, SUITS[value[1]]
    if isinstance(card, dict):
        rank, suit = card.get("rank"), card.get("suit")
        if not isinstance(suit, str) or suit not in SUIT_INDEX:
            raise ValueError("Expected a visible server card with a valid suit")
        suit = SUIT_INDEX[suit]
    elif isinstance(card, (tuple, list)) and len(card) == 2:
        rank, suit = card
        if isinstance(suit, str):
            if suit not in SUIT_INDEX:
                raise ValueError("Invalid suit")
            suit = SUIT_INDEX[suit]
    else:
        raise ValueError("Expected a card string, server card, or (rank, suit)")
    if type(rank) is not int or not 2 <= rank <= 14:
        raise ValueError("Card rank must be an integer from 2 to 14")
    if type(suit) is not int or not 0 <= suit <= 3:
        raise ValueError("Card suit must be an integer from 0 to 3")
    return rank, suit


def hand_key(card1, card2):
    """Accept server dictionaries, internal tuples, or strings such as AS/TD."""
    first, second = _card(card1), _card(card2)
    if first == second:
        raise ValueError("Cannot use the same physical card twice")
    (r1, s1), (r2, s2) = sorted((first, second), reverse=True)
    high, low = RANKS[r1 - 2], RANKS[r2 - 2]
    return high + low if r1 == r2 else high + low + ("s" if s1 == s2 else "o")


def _validate_opponents(count):
    if type(count) is not int or not 1 <= count <= 9:
        raise ValueError("num_opponents must be an integer from 1 to 9")


# Cache validated, immutable data so a strategy caller cannot corrupt later reads.
@lru_cache(maxsize=1)
def load_equities():
    """Load once, fail on missing/corrupt data, and prevent caller mutation."""
    with EQUITY_PATH.open(encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, dict) or set(data) != HAND_KEYS:
        raise ValueError("Equity table must contain exactly the 169 canonical hands")
    for key, row in data.items():
        if not isinstance(row, dict) or set(row) != {str(n) for n in range(1, 10)}:
            raise ValueError(f"Invalid opponent counts for {key}")
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
               for v in row.values()):
            raise ValueError(f"Invalid equity for {key}")
    return MappingProxyType({key: MappingProxyType(row) for key, row in data.items()})


# Each opponent count gets its own equity ordering; alphabetical ties are stable.
@lru_cache(maxsize=9)
def _rank_hands(num_opponents):
    return tuple(sorted(
        ((key, row[str(num_opponents)]) for key, row in load_equities().items()),
        key=lambda item: (-item[1], item[0]),
    ))


def rank_hands(num_opponents):
    """Immutable ordering, strongest first; alphabetical ordering breaks ties."""
    _validate_opponents(num_opponents)
    return _rank_hands(num_opponents)


# Evaluation is data, not a network command. Strategy owns the final decision.
@dataclass(frozen=True)
class PreflopAdvice:
    hand_key: str
    num_opponents: int
    equity_vs_random: float
    equity_rank: int
    percentile_from_top: float
    suggested_action: str
    rationale: str
    estimated_call_pot_odds: float | None
    street: str = "preflop"
    confidence: str = "baseline_only"

    def to_strategy_payload(self):
        return asdict(self)


def evaluate_preflop(card1, card2, num_opponents, *, amount_to_call=0,
                     pot_before_call=0, legal_actions=("fold", "check", "call", "raise"),
                     equity_safety_margin=0.05):
    """Return baseline advice, never an executable server action.

    amount_to_call must be capped at hero's stack. pot_before_call includes bets
    already committed, excluding hero's pending call. Side pots, opponent ranges,
    position and future betting are not modeled. percentile_from_top is rank/169
    (a fraction, not a percentage and not weighted by card combinations).
    Callers must supply actual legal actions; defaults are illustrative only.
    """
    _validate_opponents(num_opponents)
    for value in (amount_to_call, pot_before_call, equity_safety_margin):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Amounts and margin must be finite nonnegative numbers")
    if equity_safety_margin > 1:
        raise ValueError("Safety margin must be at most 1")
    if isinstance(legal_actions, str):
        raise ValueError("legal_actions must be a collection of action names")
    try:
        allowed = set(legal_actions)
    except TypeError as error:
        raise ValueError("Invalid legal_actions") from error
    if not allowed or not allowed <= {"fold", "check", "call", "raise"}:
        raise ValueError("Invalid legal_actions")
    if amount_to_call and "check" in allowed:
        # The illustrative default permits check; ignore it when facing a bet.
        allowed.discard("check")
    key = hand_key(card1, card2)
    equity = load_equities()[key][str(num_opponents)]
    ranked = rank_hands(num_opponents)
    rank = next(i for i, (name, _) in enumerate(ranked, 1) if name == key)
    fraction = rank / len(ranked)
    odds = amount_to_call / (pot_before_call + amount_to_call) if amount_to_call else None
    # Baseline advice considers only immediate odds and category rank. Never
    # suggest an action absent from the caller's supported legal action set.
    action, reason = "undetermined", "Strategy must reassess the available actions"
    if not amount_to_call:
        if fraction <= 0.1 and "raise" in allowed:
            action, reason = "raise", "Top 10% category by random-hand equity; consider raising"
        elif "check" in allowed:
            action, reason = "check", "Checking is free"
    elif equity < odds + equity_safety_margin:
        if "fold" in allowed:
            action, reason = "fold", "Random-hand equity does not clear the pot-odds margin"
    elif fraction <= 0.1 and "raise" in allowed:
        action, reason = "raise", "Top 10% category clears the pot-odds margin; consider raising"
    elif "call" in allowed:
        action, reason = "call", "Random-hand equity clears the pot-odds margin"
    return PreflopAdvice(key, num_opponents, equity, rank, fraction, action, reason, odds)


def evaluate_preflop_data(card1, card2, num_opponents):
    """Data-only policy interface. Legacy advice remains in evaluate_preflop.

    Action selection and pot odds belong exclusively to the strategy layer.
    """
    _validate_opponents(num_opponents)
    key = hand_key(card1, card2)
    rank = next(i for i, (name, _) in enumerate(rank_hands(num_opponents), 1) if name == key)
    return {
        "hand_key": key, "num_opponents": num_opponents,
        "equity_vs_random": load_equities()[key][str(num_opponents)],
        "equity_rank": rank, "percentile_from_top": rank / len(HAND_KEYS),
        "street": "preflop", "method": "table", "confidence": "baseline_only",
        "equity_standard_error": None,
    }


def strategy_handoff(card1, card2, num_opponents, **kwargs):
    """Legacy baseline-advice interface; new policies use evaluate_preflop_data."""
    return evaluate_preflop(card1, card2, num_opponents, **kwargs).to_strategy_payload()
