"""Final decision policy for the poker bot.

This module combines the preflop table, postflop equity evaluator, behavioral
opponent statistics, and optional action-conditioned opponent ranges.  The
evaluation modules return data only; this module is responsible for choosing
and sizing a server action.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from feature.evaluate_hand.postflop_evaluator import evaluate_postflop
from feature.evaluate_hand.preflop_evaluator import strategy_handoff


BASE_MARGIN = 0.05
MIN_HANDS = 10


def active_opponents(state: Mapping, player_id: str) -> list[Mapping]:
    """Count players who are still eligible to win the pot."""
    return [
        player
        for player in state["players"]
        if player["id"] != player_id
        and not player.get("folded", False)
        and len(player.get("hole_cards", [])) == 2
    ]


def call_margin(bettor_stats: Mapping | None) -> float:
    """Return an extra equity requirement based on the bettor's profile."""
    # Until a bettor has enough observed hands, do not make assumptions based
    # on a tiny or empty sample.
    if not bettor_stats or bettor_stats.get("hands_dealt", 0) < MIN_HANDS:
        return BASE_MARGIN

    margin = BASE_MARGIN
    vpip = bettor_stats.get("vpip", 0.0)
    pfr = bettor_stats.get("pfr", 0.0)
    aggression = bettor_stats.get("aggression_factor", 0.0)
    # Tight and infrequent raisers make a bet look stronger.
    if vpip < 0.25 and pfr < 0.15:
        margin += 0.05
    # Loose or highly aggressive players make bluffs more likely, so require
    # slightly less equity before calling.
    elif vpip > 0.50 or aggression > 2.5:
        margin -= 0.04
    # Keep every margin in the valid [0, 1] probability range.
    return max(0.0, min(1.0, margin))


def _hero(state: Mapping, player_id: str) -> Mapping:
    for player in state["players"]:
        if player["id"] == player_id:
            return player
    raise ValueError(f"Unknown player id: {player_id}")


def _betting_state(state: Mapping, player_id: str) -> tuple[int, int, int, int]:
    hero = _hero(state, player_id)
    highest = max(player["bet"] for player in state["players"])
    # The total call is the difference between the table's highest bet and the
    # chips hero has already committed. It is then capped by hero's stack.
    to_call = max(0, highest - hero["bet"])
    amount_to_call = min(to_call, hero["stack"])
    pot = state["pot"]
    # Some callers do not provide minimum_raise; fall back to one big blind.
    minimum_raise = state.get("minimum_raise", state["big_blind"])
    return to_call, amount_to_call, pot, minimum_raise


def _raise_target(state: Mapping, hero: Mapping, pot: int,
                  street: str, equity: float) -> int | None:
    """Size a raise to a legal target, or return None if raising is unavailable."""
    highest = max(player["bet"] for player in state["players"])
    max_target = hero["bet"] + hero["stack"]
    if max_target <= highest:
        return None

    minimum_target = highest + state.get("minimum_raise", state["big_blind"])
    if max_target < minimum_target:
        # The server can accept a short all-in as a raise, but it may not reopen
        # the betting action.  Treat it as unavailable for the final policy.
        return None

    big_blind = state["big_blind"]
    if street == "preflop":
        # Preflop raises are measured in big blinds rather than pot size.
        extra = 3 * big_blind
    elif street == "river":
        # A river raise is deliberately larger because no future street remains.
        extra = 2 * pot // 3
    else:
        # Flop and turn raises start near a pot-sized continuation bet.
        extra = pot // 2

    desired = max(minimum_target, highest + extra)
    # Very strong equity converts the bet into an all-in when the stack is
    # available, while the normal case is capped by the final sizing above.
    if equity >= 0.85:
        desired = max(desired, max_target)
    return min(desired, max_target)


def _range_bindings(opponents: Sequence[Mapping],
                    opponent_ranges: Mapping | None) -> list[Mapping] | None:
    if opponent_ranges is None:
        return None
    return [opponent_ranges.get(player["id"]) for player in opponents]


def get_stage(state: Mapping) -> str:
    """Identify one of the four labeled decision stages from public board size."""
    board = state.get("community_cards", [])
    # Each stage has a different information set and therefore a separate policy.
    if len(board) == 0:
        return "preflop"
    if len(board) == 3:
        return "flop"
    if len(board) == 4:
        return "turn"
    if len(board) == 5:
        return "river"
    raise ValueError("Board must be preflop (0 cards), flop (3), turn (4), or river (5)")


POSTFLOP_STAGE_CONFIG = {
    # FREE-CARD RAISE: how strong equity must be before raising with no call.
    # CALL-VS-RAISE: how strong equity must be before raising instead of calling.
    "flop": {"raise_threshold": 0.68, "strong_threshold": 0.72},
    "turn": {"raise_threshold": 0.70, "strong_threshold": 0.75},
    "river": {"raise_threshold": 0.72, "strong_threshold": 0.78},
}


def _stage_context(state: Mapping, player_id: str,
                   opponent_stats: Mapping | None,
                   opponent_ranges: Mapping | None):
    """Shared setup used at the start of every stage."""
    # Normalize missing opponent stats to an empty mapping throughout the
    # stage-specific code below.
    opponent_stats = opponent_stats or {}
    hero = _hero(state, player_id)
    opponents = active_opponents(state, player_id)
    _, amount_to_call, pot, _ = _betting_state(state, player_id)

    if not opponents:
        # There is no opponent to act against. Checking is free; facing a bet
        # while no eligible opponent remains still returns the safe fold action.
        return None

    bettor = max(opponents, key=lambda player: player["bet"])
    margin = call_margin(opponent_stats.get(bettor["id"]))
    bettor_stats = opponent_stats.get(bettor["id"], {})
    # Range margins are intended only for preflop in this implementation.
    # Applying them postflop would double-count the learned hand-range data.
    if not state.get("community_cards") and "range_margin" in bettor_stats:
        margin = max(0.0, min(1.0, margin + bettor_stats["range_margin"]))
    return hero, opponents, amount_to_call, pot, margin


def decide_preflop(state: Mapping, player_id: str,
                   opponent_stats: Mapping | None = None,
                   *, opponent_ranges: Mapping | None = None,
                   samples: int = 500, seed: int | None = None) -> tuple[str, int]:
    """PREFLOP stage: starting-hand equity against pot odds and player profile."""
    context = _stage_context(state, player_id, opponent_stats, opponent_ranges)
    if context is None:
        _, amount_to_call, _, _ = _betting_state(state, player_id)
        return ("check" if amount_to_call == 0 else "fold"), 0
    hero, opponents, amount_to_call, pot, margin = context
    # Only actions that the server can execute in this situation are passed to
    # the evaluator. This prevents the evaluator from suggesting a raise.
    legal_actions = ("check",) if amount_to_call == 0 else ("fold", "call")

    try:
        evaluation = strategy_handoff(
            *hero["hole_cards"],
            num_opponents=len(opponents),
            amount_to_call=amount_to_call,
            pot_before_call=pot,
            legal_actions=legal_actions,
            equity_safety_margin=margin,
        )
        equity = evaluation["equity_vs_random"]
        percentile = evaluation["percentile_from_top"]
    except (ValueError, OSError, KeyError, IndexError):
        # Evaluation failure must never make the bot behave unpredictably.
        # Checking is safe without a call; folding is safe when chips are needed.
        return ("check" if amount_to_call == 0 else "fold"), 0

    if amount_to_call == 0:
        # No call means hero can take a free card. Raise only for the strongest
        # top portion of the preflop category table.
        if percentile <= 0.08:
            target = _raise_target(state, hero, pot, "preflop", equity)
            if target is not None:
                return "raise", target
        return "check", 0

    # A call is profitable enough only when random-hand equity clears both the
    # immediate pot odds and the bettor-adjusted safety margin.
    if equity >= evaluation["estimated_call_pot_odds"] + margin:
        if percentile <= 0.08:
            target = _raise_target(state, hero, pot, "preflop", equity)
            if target is not None:
                return "raise", target
        return "call", 0
    return "fold", 0


def _decide_postflop(state: Mapping, player_id: str, stage: str,
                     opponent_stats: Mapping | None = None,
                     *, opponent_ranges: Mapping | None = None,
                     samples: int = 500, seed: int | None = None) -> tuple[str, int]:
    """Shared postflop evaluator with stage-specific thresholds."""
    context = _stage_context(state, player_id, opponent_stats, opponent_ranges)
    if context is None:
        _, amount_to_call, _, _ = _betting_state(state, player_id)
        return ("check" if amount_to_call == 0 else "fold"), 0
    hero, opponents, amount_to_call, pot, margin = context
    # Convert opponent IDs to the evaluator's range order. None keeps the
    # evaluator's uniform fallback for that opponent.
    ranges = _range_bindings(opponents, opponent_ranges)

    try:
        evaluation = evaluate_postflop(
            hero["hole_cards"],
            state["community_cards"],
            num_opponents=len(opponents),
            opponent_ranges=ranges,
            samples=samples,
            seed=seed,
            time_limit=0.5,
            max_exact_outcomes=5000,
        )
        payload = evaluation.to_strategy_payload()
        equity = payload["showdown_equity"]
    except (ValueError, TimeoutError, OSError, KeyError, IndexError):
        # Invalid ranges, insufficient samples, or evaluator errors should cause
        # a conservative action instead of stopping or crashing the bot.
        return ("check" if amount_to_call == 0 else "fold"), 0

    config = POSTFLOP_STAGE_CONFIG[stage]
    if amount_to_call == 0:
        # A free postflop decision: bet only above this stage's configured
        # raise threshold; otherwise check to see the next card at no cost.
        if equity >= config["raise_threshold"]:
            target = _raise_target(state, hero, pot, stage, equity)
            if target is not None:
                return "raise", target
        return "check", 0

    # Facing a bet, compare equity with the chips required plus the
    # opponent-behavior margin: call_amount / (pot + call_amount).
    required = amount_to_call / (pot + amount_to_call)
    if equity >= required + margin:
        # Exceptionally strong hands may raise back; weaker profitable calls
        # remain calls rather than forcing additional chips into the pot.
        if equity >= config["strong_threshold"]:
            target = _raise_target(state, hero, pot, stage, equity)
            if target is not None:
                return "raise", target
        return "call", 0
    return "fold", 0


def decide_flop(state: Mapping, player_id: str,
                opponent_stats: Mapping | None = None,
                **kwargs) -> tuple[str, int]:
    """FLOP stage: high uncertainty, smaller pressure to turn equity into raises."""
    # The shared evaluator supplies all equity data; this wrapper only identifies
    # the flop configuration and keeps the stage implementations easy to extend.
    return _decide_postflop(state, player_id, "flop", opponent_stats, **kwargs)


def decide_turn(state: Mapping, player_id: str,
                opponent_stats: Mapping | None = None,
                **kwargs) -> tuple[str, int]:
    """TURN stage: stronger holding threshold than flop; one card remains."""
    # Turn follows flop logic but requires more equity because one fewer future
    # card remains for hero to improve.
    return _decide_postflop(state, player_id, "turn", opponent_stats, **kwargs)


def decide_river(state: Mapping, player_id: str,
                 opponent_stats: Mapping | None = None,
                 **kwargs) -> tuple[str, int]:
    """RIVER stage: no future cards; require strong realized showdown equity."""
    # This stage uses the final board only, so river raises are more selective.
    return _decide_postflop(state, player_id, "river", opponent_stats, **kwargs)


def make_decision(state: Mapping, player_id: str,
                  opponent_stats: Mapping | None = None,
                  *, opponent_ranges: Mapping | None = None,
                  samples: int = 500, seed: int | None = None) -> tuple[str, int]:
    """Dispatch to the labeled stage policy for this snapshot."""
    stage = get_stage(state)
    # Keep these inputs identical across every stage, while allowing each stage
    # to interpret them according to its own rules.
    common = {
        "opponent_ranges": opponent_ranges,
        "samples": samples,
        "seed": seed,
    }
    if stage == "preflop":
        return decide_preflop(state, player_id, opponent_stats, **common)
    if stage == "flop":
        return decide_flop(state, player_id, opponent_stats, **common)
    if stage == "turn":
        return decide_turn(state, player_id, opponent_stats, **common)
    if stage == "river":
        return decide_river(state, player_id, opponent_stats, **common)
    raise ValueError(f"Unknown stage: {stage}")


# Existing bot code expects an action-only function.
def choose_action(state: Mapping, player_id: str,
                  opponent_stats: Mapping | None = None,
                  *, opponent_ranges: Mapping | None = None,
                  **kwargs) -> str:
    # Compatibility interface for code that only accepts an action name.
    action, _ = make_decision(
        state,
        player_id,
        opponent_stats,
        opponent_ranges=opponent_ranges,
        **kwargs,
    )
    return action


def decide(state: Mapping, player_id: str,
           opponent_stats: Mapping | None = None,
           *, opponent_ranges: Mapping | None = None,
           **kwargs) -> tuple[str, int]:
    """Descriptive alias for make_decision, retaining raise target information."""
    return make_decision(
        state,
        player_id,
        opponent_stats,
        opponent_ranges=opponent_ranges,
        **kwargs,
    )