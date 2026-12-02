"""Finite-match context and showdown scoring, without choosing poker actions.

The lead bound assumes the repository's fixed-blind, no-rebuy game. Terminal
scenarios are scored only when no further betting can follow the action.
"""
from __future__ import annotations

from collections.abc import Mapping

from feature.evaluate_hand.pots import build_pots


def match_context(state, player_id, default_hands):
    """Describe the deadline and a conservative check/fold lead guarantee."""
    total_hands = (None if default_hands is None else
                   state.get("match_total_hands", default_hands))
    hand_number = state.get("hand_number")
    context = {
        "objective": "first_place_probability",
        "total_hands": total_hands,
        "hand_number": hand_number,
        "enabled": False,
    }
    if total_hands is None:
        context["unavailable_reason"] = "no_fixed_horizon"
        return context
    if type(total_hands) is not int or total_hands < 1:
        raise ValueError("Match length must be a positive integer or None")
    if hand_number is None:
        context["unavailable_reason"] = "missing_hand_number"
        return context
    if type(hand_number) is not int or not 1 <= hand_number <= total_hands:
        context["unavailable_reason"] = "outside_match"
        return context

    players = state["players"]
    hero = next(p for p in players if p["id"] == player_id)
    remaining = total_hands - hand_number
    total_chips = state["pot"] + sum(p["stack"] for p in players)
    # Current commitments are already excluded from stack. Folding every future
    # hand costs at most one big blind per hand under the fixed table rules.
    future_blind_budget = remaining * state["big_blind"]
    protected_stack = max(0, hero["stack"] - future_blind_budget)
    context.update(
        enabled=True,
        hands_remaining_after_current=remaining,
        final_hand=remaining == 0,
        total_chips=total_chips,
        future_blind_budget=future_blind_budget,
        protected_stack=protected_stack,
        # Even if one rival collects every other chip, hero still finishes first.
        lead_secured=2 * protected_stack > total_chips,
        standings={p["id"]: p["stack"] for p in players},
    )
    return context


def terminal_scorer(state, player_id, amount_to_call):
    """Build paired call/fold outcome metrics for a closed final-hand decision.

    Contribution totals are needed to rebuild both counterfactual pot structures.
    Explicit payout order is needed to reproduce the engine's odd-chip rule.
    Returning None leaves callers on the ordinary policy for older snapshots.
    """
    players = state["players"]
    order = state.get("payout_order")
    if not all("hand_contribution" in p for p in players) or order is None:
        return None
    if (
        not isinstance(order, (list, tuple))
        or len(order) != len(players)
        or any(not isinstance(pid, str) for pid in order)
        or len(set(order)) != len(order)
        or set(order) != {p["id"] for p in players}
    ):
        raise ValueError("Invalid payout order")

    contributions = {p["id"]: p["hand_contribution"] for p in players}
    eligible = {
        p["id"] for p in players
        if not p.get("folded", False) and len(p.get("hole_cards", [])) == 2
    }
    call_contributions = dict(contributions)
    call_contributions[player_id] += amount_to_call
    call_pots = build_pots(call_contributions, eligible)
    fold_pots = build_pots(contributions, eligible - {player_id})
    # Invalid/unsettleable scenarios must not silently lose committed chips.
    if any(not pot.eligible_player_ids for pot in (*call_pots, *fold_pots)):
        return None

    base_stacks = {p["id"]: p["stack"] for p in players}

    def settle(scores, pots, cost):
        stacks = dict(base_stacks)
        stacks[player_id] -= cost
        for pot in pots:
            best = max(scores[pid] for pid in pot.eligible_player_ids)
            winners = {pid for pid in pot.eligible_player_ids if scores[pid] == best}
            share, remainder = divmod(pot.amount, len(winners))
            for pid in winners:
                stacks[pid] += share
            # The first winners clockwise from the dealer receive odd chips.
            ordered = [pid for pid in order if pid in winners]
            for pid in ordered[:remainder]:
                stacks[pid] += 1
        highest = max(stacks.values())
        leaders = [pid for pid, stack in stacks.items() if stack == highest]
        first = float(stacks[player_id] == highest)
        return (
            first if len(leaders) == 1 else 0.0,
            first / len(leaders),
            float(stacks[player_id]),
        )

    def score(scores: Mapping):
        call = settle(scores, call_pots, amount_to_call)
        fold = settle(scores, fold_pots, 0)
        # Paired differences use the SAME hidden-hand/runout draw, so their
        # sampling error accounts for the correlation between the two actions.
        return {
            "call_first": call[0],
            "fold_first": fold[0],
            "first_difference": call[0] - fold[0],
            "call_first_share": call[1],
            "fold_first_share": fold[1],
            "share_difference": call[1] - fold[1],
            "call_final_stack": call[2],
            "fold_final_stack": fold[2],
            "stack_difference": call[2] - fold[2],
        }

    return score
