# poker_ai.py

# Support both the existing script launcher and package imports in tests/tools.
if __package__:
    from .evaluate_hand import evaluate_postflop, strategy_handoff
else:
    from evaluate_hand import evaluate_postflop, strategy_handoff


BASE_MARGIN = 0.05  # safety margin for sampling uncertainty
MIN_HANDS = 10  # hands observed before we trust a player's stats


def call_margin(bettor_stats):
    """Extra equity required to call, adjusted for who made the bet."""
    if not bettor_stats or bettor_stats["hands_dealt"] < MIN_HANDS:
        return BASE_MARGIN

    margin = BASE_MARGIN
    if bettor_stats["vpip"] < 0.25 and bettor_stats["pfr"] < 0.15:
        margin += 0.05  # tight player: a bet usually means a real hand
    elif bettor_stats["vpip"] > 0.50 or bettor_stats["aggression_factor"] > 2.5:
        margin -= 0.04  # loose or aggressive: more bluffs, call lighter
    return max(0.0, margin)


def choose_action(state, player_id, opponent_stats=None, *, opponent_ranges=None):
    """Use evaluation data to choose check/call/fold; the client sends it.

    Raising remains disabled until strategy tracks reopening rights and sizing.
    The evaluator's baseline recommendation cannot enable an unsupported action.
    """
    opponent_stats = opponent_stats or {}

    players = state["players"]

    me = next(player for player in players if player["id"] == player_id)

    hole_cards = me["hole_cards"]
    community_cards = state["community_cards"]

    # Count hands still eligible for the pot, not seats or connected sockets.
    # Hidden cards remain two placeholders. A disconnected all-in player still
    # contests the pot; folded and undealt players do not.
    active_opponents = [
        player
        for player in players
        if player["id"] != player_id
        and not player["folded"]
        and len(player["hole_cards"]) == 2
    ]

    opponent_count = len(active_opponents)

    # The server's bring-in can be a full blind even if the blind posted short.
    # Never reconstruct this value from player bets. Short-stack calls pay only
    # the available stack; the server calculates that payment for a 'call'.
    current_bet = state["current_bet"]
    call_amount = max(0, current_bet - me["bet"])
    actual_call = min(call_amount, me["stack"])

    pot = state["pot"]

    # This policy intentionally supports only actions that need no bet sizing.
    # A free check is preferable to folding; otherwise call or fold are legal.
    legal_actions = ("check",) if call_amount == 0 else ("fold", "call")
    safe_action = "check" if call_amount == 0 else "fold"
    if opponent_count == 0:
        return safe_action

    # Opponent statistics adjust our required margin, not the equity estimate.
    # The online tracker supplies action-conditioned postflop ranges. Absent
    # ranges default explicitly to uniform hands; preflop table equity remains
    # against random hands, regardless of the player's behavioral profile.
    bettor = max(active_opponents, key=lambda player: player["bet"])
    margin = call_margin(opponent_stats.get(bettor["id"]))

    # Preserve main's learned group-margin adjustment for preflop, where equity
    # still comes from the random-hand table. Postflop consumes specific weights
    # directly, so applying that same range adjustment again would double-count it.
    bettor_stats = opponent_stats.get(bettor["id"], {})
    if not community_cards and "range_margin" in bettor_stats:
        margin = max(0.0, margin + bettor_stats["range_margin"])

    # Preflop uses the validated table and structured handoff. If data is invalid
    # or the table's 1–9-opponent coverage is exceeded, check/fold conservatively
    # and explain why rather than silently clamping the opponent count.
    if not community_cards:
        try:
            evaluation = strategy_handoff(
                *hole_cards, num_opponents=opponent_count,
                amount_to_call=actual_call, pot_before_call=pot,
                legal_actions=legal_actions, equity_safety_margin=margin,
            )
        except (ValueError, OSError) as error:
            print(f"Preflop evaluation unavailable: {error} | Action={safe_action}")
            return safe_action
        equity = evaluation["equity_vs_random"]
        suggested = evaluation["suggested_action"]
        action = suggested if suggested in legal_actions else safe_action
        required_equity = evaluation["estimated_call_pot_odds"] or 0.0
        print(
            f"Phase={state['phase']} | Hand={evaluation['hand_key']} | "
            f"Opponents={opponent_count} | Rank={evaluation['equity_rank']}/169 | "
            f"EquityVsRandom={equity:.1%} | Required={required_equity:.1%} | "
            f"Action={action}"
        )
        return action

    # Bind range weights by player ID, in the same order as active opponents.
    # Never use their hole_cards values: only hero's cards and public board are
    # passed to evaluation. The client supplies updated beliefs from its tracker.
    ranges = None if opponent_ranges is None else [
        opponent_ranges.get(player["id"]) for player in active_opponents
    ]
    try:
        evaluation = evaluate_postflop(
            hole_cards, community_cards, num_opponents=opponent_count,
            opponent_ranges=ranges, samples=500, time_limit=0.5,
            max_exact_outcomes=5000,
        ).to_strategy_payload()
    except (ValueError, TimeoutError) as error:
        print(f"Postflop evaluation unavailable: {error} | Action={safe_action}")
        return safe_action
    equity = evaluation["showdown_equity"]

    # If no money is required, take the free card
    if call_amount == 0:
        action = "check"
        required_equity = 0.0
    else:
        required_equity = actual_call / (pot + actual_call)

        if equity >= required_equity + margin:
            action = "call"
        else:
            action = "fold"

    print(
        f"Phase={state['phase']} | "
        f"Equity={equity:.1%} | Method={evaluation['method']} | "
        f"Samples={evaluation['samples']} | "
        f"Required={required_equity:.1%} | "
        f"Action={action}"
    )

    return action
