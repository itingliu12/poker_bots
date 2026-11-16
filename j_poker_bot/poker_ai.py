# poker_ai.py

from evaluate_hand import estimate_equity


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


def choose_action(state, player_id, opponent_stats=None):
    """Choose a legal basic action from the game state."""
    opponent_stats = opponent_stats or {}

    players = state["players"]

    me = next(player for player in players if player["id"] == player_id)

    hole_cards = me["hole_cards"]
    community_cards = state["community_cards"]

    # Ignore folded opponents
    active_opponents = [
        player
        for player in players
        if player["id"] != player_id
        and not player["folded"]
        and player["stack"] + player["bet"] >= 0
        and len(player["hole_cards"]) == 2
    ]

    opponent_count = len(active_opponents)

    if opponent_count == 0:
        return "check"

    # Estimate winning equity using Monte Carlo simulation
    equity = estimate_equity(
        hole_cards, community_cards, opponents=opponent_count, simulations=200
    )

    current_bet = max(player["bet"] for player in players)
    call_amount = max(0, current_bet - me["bet"])
    actual_call = min(call_amount, me["stack"])

    pot = state["pot"]

    # If no money is required, take the free card
    if call_amount == 0:
        action = "check"
        required_equity = 0.0
    else:
        required_equity = actual_call / (pot + actual_call)

        # The player holding the highest bet is the one we are calling
        bettor = max(active_opponents, key=lambda player: player["bet"])
        bettor_stats = opponent_stats.get(bettor["id"])
        margin = call_margin(bettor_stats)
        if bettor_stats and "range_margin" in bettor_stats:  # RANGE_MODEL=on
            margin = max(0.0, margin + bettor_stats["range_margin"])

        if equity >= required_equity + margin:
            action = "call"
        else:
            action = "fold"

    print(
        f"Phase={state['phase']} | "
        f"Equity={equity:.1%} | "
        f"Required={required_equity:.1%} | "
        f"Action={action}"
    )

    return action
