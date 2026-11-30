# feature/ai_strategy/j_poker_bot_peter.py
"""
AI strategy for the Team J bot, defined street by street.

Each street has its own strategy class with its own settings and four action
rules. On our turn the street's class tries its rules in order
raise -> call -> check -> fold, and the first one that fires is the action.

    PREFLOP   PreflopStrategy   starting-hand group (poker_hand_groups.json)
    FLOP      FlopStrategy      value bets, semi-bluff draws, call draws
    TURN      TurnStrategy      bigger bets, semi-bluff heads-up only
    RIVER     RiverStrategy     no draws left: value bet or call on price

Every rule reads the same context (build_context), which pulls in:

    feature.evaluate_hand    preflop_class, estimate_equity, evaluate_pair,
                             best_score, flush_info
    opponent model           the stats dict from j_poker_bot OpponentTracker.stats()
                             (vpip, pfr, aggression_factor, fold_rate, and
                             range_margin when RANGE_MODEL=on)

    choose_action(state, player_id, opponent_stats)  -> (action, amount)
    action_message(state, player_id, opponent_stats) -> {"type": "action", ...}

`amount` is the server's raise target: the total bet for this round, not the
extra chips (see ai-poker-server/app/engine.py place_action).

All numbers are first guesses, not tuned on data.
"""
import sys
from pathlib import Path

# Make the repo root importable from any working directory
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from feature.evaluate_hand.count_suits import flush_info  # noqa: E402
from feature.evaluate_hand.evaluate_pair import (  # noqa: E402
    estimate_equity,
    evaluate_pair,
    preflop_class,
)
from feature.evaluate_hand.hand_score import best_score, hand_name  # noqa: E402
from feature.opponent_model.extract_player_stats import HAND_GROUPS  # noqa: E402


# ==================================================================
# SHARED: opponent model
# ==================================================================
BASE_MARGIN = 0.05  # safety margin for sampling uncertainty
MIN_HANDS = 10  # hands observed before we trust a player's stats
# Equity is measured against random hands, but big bets come from strong
# ranges: add this much margin per pot-sized bet we have to call
BET_SIZE_MARGIN = 0.12


def _trusted(stats):
    return bool(stats) and stats.get("hands_dealt", 0) >= MIN_HANDS


def call_margin(bettor_stats):
    """Extra equity required to call, adjusted for who made the bet. Adds the
    range model's range_margin when it is present (RANGE_MODEL=on)."""
    margin = BASE_MARGIN
    if _trusted(bettor_stats):
        if bettor_stats["vpip"] < 0.25 and bettor_stats["pfr"] < 0.15:
            margin += 0.05  # tight player: a bet usually means a real hand
        elif bettor_stats["vpip"] > 0.50 or bettor_stats["aggression_factor"] > 2.5:
            margin -= 0.04  # loose or aggressive: more bluffs, call lighter
    if bettor_stats and "range_margin" in bettor_stats:
        margin += bettor_stats["range_margin"]
    return max(0.0, margin)


def bet_size_margin(to_call, pot):
    """Extra equity to call a big bet: BET_SIZE_MARGIN per pot-sized bet, where
    `pot` already holds the bet we face. A shove into a small pot costs ~+0.12."""
    return BET_SIZE_MARGIN * min(1.0, to_call / pot) if pot else 0.0


def field_fold_rate(opponents, opponent_stats):
    """Lowest trusted fold rate among the live opponents (a bluff has to get
    through all of them). None when we have no trusted read."""
    rates = [
        opponent_stats[p["id"]]["fold_rate"]
        for p in opponents
        if _trusted(opponent_stats.get(p["id"]))
    ]
    return min(rates) if len(rates) == len(opponents) and rates else None


# ==================================================================
# SHARED: context (hand strength + table + opponents)
# ==================================================================
def build_context(state, player_id, opponent_stats=None, simulations=200):
    """Everything the street strategies need, computed once per decision."""
    opponent_stats = opponent_stats or {}
    players = state["players"]
    me = next(p for p in players if p["id"] == player_id)
    opponents = [
        p for p in players
        if p["id"] != player_id and not p["folded"] and len(p["hole_cards"]) == 2
    ]
    phase = state["phase"]
    hole, board = me["hole_cards"], state["community_cards"]
    big_blind = state["big_blind"]
    current_bet = state.get("current_bet", max(p["bet"] for p in players))
    to_call = min(max(0, current_bet - me["bet"]), me["stack"])
    pot = state["pot"]

    ctx = {
        "phase": phase,
        "me": me,
        "hole": hole,
        "board": board,
        "opponents": opponents,
        "n_opponents": max(1, len(opponents)),
        "big_blind": big_blind,
        "pot": pot,
        "current_bet": current_bet,
        "to_call": to_call,
        "pot_odds": to_call / (pot + to_call) if to_call else 0.0,
        "min_target": current_bet + state.get("minimum_raise", big_blind),
        "max_target": me["bet"] + me["stack"],  # raising to this is all-in
        "fold_rate": field_fold_rate(opponents, opponent_stats),
        # The server refuses a raise when every opponent left is all-in
        "can_raise": any(not p["all_in"] and p["stack"] > 0 for p in opponents),
        # We already bet or raised this round (preflop the blind does not count)
        "we_raised": me["bet"] > (big_blind if phase == "PREFLOP" else 0),
    }

    # Who we are calling: the opponent with the highest bet this round
    bettor = max(opponents, key=lambda p: p["bet"]) if opponents else None
    ctx["bettor_stats"] = opponent_stats.get(bettor["id"]) if bettor else None
    ctx["margin"] = (
        call_margin(ctx["bettor_stats"]) + bet_size_margin(to_call, pot) if to_call else 0.0
    )

    # Hand strength from feature.evaluate_hand
    ctx["equity"] = estimate_equity(
        hole, board, opponents=ctx["n_opponents"], simulations=simulations
    )
    ctx["pair"] = evaluate_pair(hole, board, phase.lower())
    if phase == "PREFLOP":
        ctx["preflop_class"] = preflop_class(hole)
        ctx["group"] = HAND_GROUPS.get(ctx["preflop_class"], 10)
    else:
        ctx["made_hand"] = hand_name(best_score(hole + board))
        ctx["flush"] = flush_info(hole, board)
    return ctx


# ==================================================================
# SHARED: bet sizing and checks used by every street
# ==================================================================
def priced_in(ctx, bonus=0.0):
    """Equity (+ any draw bonus) beats pot odds plus the opponent margin."""
    return ctx["equity"] + bonus >= ctx["pot_odds"] + ctx["margin"]


def raise_to(ctx, target):
    """A legal raise to `target`, clamped to [min raise, all-in]. Calls when
    there is no room to raise or nobody left who could call it."""
    if ctx["max_target"] <= ctx["current_bet"] or not ctx["can_raise"]:
        return ("call", 0) if ctx["to_call"] else ("check", 0)
    target = max(ctx["min_target"], int(target))
    return "raise", min(target, ctx["max_target"])


def bet_pot_fraction(ctx, fraction):
    """Raise by `fraction` of the pot after our call."""
    size = fraction * (ctx["pot"] + ctx["to_call"])
    return raise_to(ctx, ctx["me"]["bet"] + ctx["to_call"] + size)


def has_flush_draw(ctx):
    return ctx["flush"]["we_have_draw"]


class StreetStrategy:
    """Base for one street. A rule returns (action, amount) when it fires or
    None to pass to the next rule. Check and fold are the same everywhere
    unless a street overrides them."""

    street = None
    simulations = 200  # Monte Carlo runs for equity (unused preflop: table lookup)
    ACTION_ORDER = ("raise", "call", "check", "fold")

    def decide(self, ctx):
        """Try the rules in ACTION_ORDER. Returns (rule, action, amount)."""
        for rule in self.ACTION_ORDER:
            decision = getattr(self, f"{rule}_rule")(ctx)
            if decision is not None:
                return (rule, *decision)
        return "fold", "fold", 0

    def raise_rule(self, ctx):
        return None

    def call_rule(self, ctx):
        return None

    def check_rule(self, ctx):
        return ("check", 0) if ctx["to_call"] == 0 else None

    def fold_rule(self, ctx):
        return "fold", 0


# ==================================================================
# PREFLOP STRATEGY
# ==================================================================
class PreflopStrategy(StreetStrategy):
    """
    Plays by starting-hand group, 1 (best) .. 10 (weakest).

    Unopened (no raise yet):
        raise  groups 1-2 to 3 BB; groups 3-4 to 2.5 BB with <= 3 opponents
        call   groups 5-6 (limp / complete the blind)
    Facing a raise:
        raise  AA-QQ / AK re-raise to 3x the bet, once; after that only AA-KK
               keep re-raising (so medium hands never escalate to all-in)
        call   groups 1-4 when the price is right (equity vs pot odds + margin,
               and the margin grows with the size of the bet)
    Otherwise check if free, else fold.
    """

    street = "PREFLOP"
    OPEN_RAISE_BB = 3.0  # groups 1-2
    LIGHT_OPEN_BB = 2.5  # groups 3-4
    LIGHT_OPEN_MAX_OPPONENTS = 3
    RERAISE_MULTIPLE = 3.0  # vs a raise
    RERAISE_HANDS = frozenset({"AA", "KK", "QQ", "AKs", "AKo"})  # re-raise once
    RERAISE_AGAIN_HANDS = frozenset({"AA", "KK"})  # keep re-raising after we already raised
    LIMP_MAX_GROUP = 6
    DEFEND_MAX_GROUP = 4

    def facing_raise(self, ctx):
        return ctx["current_bet"] > ctx["big_blind"]

    def raise_rule(self, ctx):
        group, bb = ctx["group"], ctx["big_blind"]
        if self.facing_raise(ctx):
            allowed = self.RERAISE_AGAIN_HANDS if ctx["we_raised"] else self.RERAISE_HANDS
            if ctx["preflop_class"] in allowed:
                return raise_to(ctx, self.RERAISE_MULTIPLE * ctx["current_bet"])
            return None
        if group <= 2:
            return raise_to(ctx, self.OPEN_RAISE_BB * bb)
        if group <= 4 and ctx["n_opponents"] <= self.LIGHT_OPEN_MAX_OPPONENTS:
            return raise_to(ctx, self.LIGHT_OPEN_BB * bb)
        return None

    def call_rule(self, ctx):
        if ctx["to_call"] == 0:
            return None
        if self.facing_raise(ctx):
            return ("call", 0) if ctx["group"] <= self.DEFEND_MAX_GROUP and priced_in(ctx) else None
        return ("call", 0) if ctx["group"] <= self.LIMP_MAX_GROUP else None


# ==================================================================
# FLOP STRATEGY
# ==================================================================
class FlopStrategy(StreetStrategy):
    """
    Two cards to come, so draws are worth chasing and bluffing with.

        raise  equity >= VALUE_EQUITY (scaled down per extra opponent): bet half pot
               or semi-bluff a flush draw when checked to and the field folds
               >= BLUFF_FOLD_RATE
               facing a bet the bar is RAISE_EXTRA higher; once we have bet or
               raised this street, only RERAISE_EQUITY hands raise again
        call   equity + DRAW_BONUS (draws only) beats pot odds + margin
    Otherwise check if free, else fold.
    """

    street = "FLOP"
    simulations = 300
    VALUE_EQUITY = 0.65  # heads-up; lower with more opponents
    RAISE_EXTRA = 0.10  # extra equity to raise a bet instead of calling it
    RERAISE_EQUITY = 0.90  # raise again after we bet/raised: near-nut hands only
    BET_FRACTION = 0.50  # of the pot
    DRAW_BONUS = 0.06  # implied-odds credit for a flush draw
    BLUFF_FOLD_RATE = 0.45  # semi-bluff when the field folds this often
    SEMI_BLUFF_MAX_OPPONENTS = 9  # any number of opponents

    def value_threshold(self, ctx):
        # More opponents spread equity thinner, so the bar drops with field size
        bar = self.VALUE_EQUITY / (1 + 0.25 * (ctx["n_opponents"] - 1))
        if ctx["to_call"] == 0:
            return bar  # first bet of the street
        if ctx["we_raised"]:
            return self.RERAISE_EQUITY  # they raised our bet
        return min(bar + self.RAISE_EXTRA, self.RERAISE_EQUITY)

    def can_semi_bluff(self, ctx):
        return (
            ctx["to_call"] == 0
            and has_flush_draw(ctx)
            and ctx["n_opponents"] <= self.SEMI_BLUFF_MAX_OPPONENTS
            and ctx["fold_rate"] is not None
            and ctx["fold_rate"] >= self.BLUFF_FOLD_RATE
        )

    def raise_rule(self, ctx):
        if ctx["equity"] >= self.value_threshold(ctx) or self.can_semi_bluff(ctx):
            return bet_pot_fraction(ctx, self.BET_FRACTION)
        return None

    def call_rule(self, ctx):
        if ctx["to_call"] == 0:
            return None
        bonus = self.DRAW_BONUS if has_flush_draw(ctx) else 0.0
        return ("call", 0) if priced_in(ctx, bonus) else None


# ==================================================================
# TURN STRATEGY
# ==================================================================
class TurnStrategy(FlopStrategy):
    """
    One card to come: draws are worth less, bets get bigger.

        raise  equity >= VALUE_EQUITY: bet 2/3 pot
               or semi-bluff a flush draw heads-up only
        call   equity + smaller DRAW_BONUS beats pot odds + margin
    Otherwise check if free, else fold.
    """

    street = "TURN"
    VALUE_EQUITY = 0.68
    BET_FRACTION = 0.66
    DRAW_BONUS = 0.03
    SEMI_BLUFF_MAX_OPPONENTS = 1


# ==================================================================
# RIVER STRATEGY
# ==================================================================
class RiverStrategy(FlopStrategy):
    """
    No cards to come: a missed draw is just a weak hand, so no draw credit
    and no semi-bluffs.

        raise  equity >= VALUE_EQUITY: bet 3/4 pot
        call   equity beats pot odds + margin
    Otherwise check if free, else fold.
    """

    street = "RIVER"
    VALUE_EQUITY = 0.72
    BET_FRACTION = 0.75
    DRAW_BONUS = 0.0

    def can_semi_bluff(self, ctx):
        return False


# ==================================================================
# ENTRY POINTS
# ==================================================================
STRATEGIES = {
    s.street: s for s in (PreflopStrategy(), FlopStrategy(), TurnStrategy(), RiverStrategy())
}


def choose_action(state, player_id, opponent_stats=None):
    """Return a legal (action, amount) for our turn."""
    strategy = STRATEGIES.get(state["phase"])
    if strategy is None:
        return "check", 0
    ctx = build_context(state, player_id, opponent_stats, strategy.simulations)
    if not ctx["opponents"]:
        return ("call", 0) if ctx["to_call"] else ("check", 0)
    rule, action, amount = strategy.decide(ctx)

    detail = (
        f"group={ctx['group']} ({ctx['preflop_class']})"
        if ctx["phase"] == "PREFLOP"
        else f"hand={ctx['made_hand']} pair={ctx['pair']['pair_type']}"
    )
    print(
        f"Phase={ctx['phase']} | Rule={type(strategy).__name__}.{rule} | {detail} | "
        f"Equity={ctx['equity']:.1%} | "
        f"Required={ctx['pot_odds'] + ctx['margin']:.1%} | "
        f"Action={action} {amount or ''}".rstrip()
    )
    return action, amount


def action_message(state, player_id, opponent_stats=None):
    """The websocket message for our turn."""
    action, amount = choose_action(state, player_id, opponent_stats)
    message = {"type": "action", "action": action}
    if action == "raise":
        message["amount"] = amount
    return message
