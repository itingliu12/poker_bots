"""Choose a legal action from hand evaluations and configured policy rules.

make_decision() handles every street and returns a Decision with its reasoning.
Preflop uses the starting-hand table; postflop uses showdown equity against
opponent ranges. Evaluators provide data; this module owns actions and sizing.

When older snapshots lack legal actions or contribution totals, diagnostics
identify the approximate fallback. Position and future betting are not modeled.
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Mapping

from feature.ai_strategy.match_objective import match_context, terminal_scorer
from feature.evaluate_hand.postflop_evaluator import evaluate_postflop
from feature.evaluate_hand.preflop_evaluator import evaluate_preflop_data
from feature.evaluate_hand.pots import build_pots

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageConfig:
    """Postflop equity thresholds and the pot fraction used for raise sizing."""

    # Use raise_threshold when checking is free; strong_threshold when facing a bet.
    raise_threshold: float
    strong_threshold: float
    raise_pot_fraction: float


@dataclass(frozen=True)
class StrategyConfig:
    """Policy settings recorded under a name so decisions can be reproduced."""

    name: str = "staged_v3_match_first"

    # A fixed match rewards first place at the deadline. None disables match rules.
    match_hands: int | None = 100

    # Opponent profiles adjust the extra equity required above immediate pot odds.
    base_margin: float = 0.05
    min_observed_hands: int = 10
    tight_vpip_threshold: float = 0.25
    tight_pfr_threshold: float = 0.15
    loose_vpip_threshold: float = 0.50
    aggression_threshold: float = 2.5
    tight_margin_adjustment: float = 0.05
    loose_margin_adjustment: float = -0.04

    # Preflop ranks are fractions of the 169 hand categories, strongest first.
    preflop_raise_percentile: float = 0.08
    preflop_raise_blinds: int = 3

    # This equity threshold applies to all-in sizing on every street.
    all_in_equity: float = 0.85

    # The same postflop decision flow reads a different configuration per street.
    flop: StageConfig = StageConfig(0.68, 0.72, 0.5)
    turn: StageConfig = StageConfig(0.70, 0.75, 0.5)
    river: StageConfig = StageConfig(0.72, 0.78, 2 / 3)

    # Bound evaluation work so one decision cannot hold up the client indefinitely.
    evaluation_time_limit: float = 0.5
    max_exact_outcomes: int = 5000

    def __post_init__(self):
        # Reject invalid settings early, before the bot receives a game snapshot.
        if self.match_hands is not None and (
            type(self.match_hands) is not int or self.match_hands < 1
        ):
            raise ValueError("match_hands must be a positive integer or None")
        probabilities = (
            self.base_margin,
            self.preflop_raise_percentile,
            self.all_in_equity,
            self.tight_vpip_threshold,
            self.tight_pfr_threshold,
            self.loose_vpip_threshold,
        )
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in probabilities):
            raise ValueError("Policy probabilities must be finite and within [0, 1]")
        if (
            any(
                not math.isfinite(v)
                for v in (
                    self.tight_margin_adjustment,
                    self.loose_margin_adjustment,
                    self.aggression_threshold,
                )
            )
            or self.aggression_threshold < 0
        ):
            raise ValueError("Invalid opponent profile configuration")
        for stage in (self.flop, self.turn, self.river):
            if not 0 <= stage.raise_threshold <= stage.strong_threshold <= 1:
                raise ValueError("Invalid stage thresholds")
            if (
                not math.isfinite(stage.raise_pot_fraction)
                or stage.raise_pot_fraction < 0
            ):
                raise ValueError("Invalid pot sizing fraction")
        if (
            any(
                type(v) is not int or v < 1
                for v in (
                    self.min_observed_hands,
                    self.preflop_raise_blinds,
                    self.max_exact_outcomes,
                )
            )
            or not math.isfinite(self.evaluation_time_limit)
            or self.evaluation_time_limit <= 0
        ):
            raise ValueError("Policy budgets and counts must be positive")


DEFAULT_CONFIG = StrategyConfig()


@dataclass(frozen=True)
class Decision:
    """Executable action plus the evidence and fallback details behind it."""

    action: str
    # Total bet for this street, not extra chips; zero for non-raise actions.
    raise_target: int
    stage: str
    reason_code: str
    policy: str
    evaluation: Mapping = field(default_factory=dict)
    diagnostics: Mapping = field(default_factory=dict)

    def as_tuple(self):
        """Convert at the evaluation runner's common (action, amount) boundary."""
        return self.action, self.raise_target

    def to_payload(self):
        """Expose the complete decision as a dictionary for JSON logging."""
        return asdict(self)


def get_stage(state: Mapping) -> str:
    """Derive the street from the public board, rejecting impossible sizes."""
    try:
        return {
            0: "preflop",
            3: "flop",
            4: "turn",
            5: "river",
        }[len(state.get("community_cards", []))]
    except KeyError as exc:
        raise ValueError("Board must have 0, 3, 4, or 5 cards") from exc


def _call_margin(bettor_stats: Mapping | None, config) -> float:
    """Adjust the base equity margin once enough opponent hands are observed."""
    margin = config.base_margin
    if bettor_stats and bettor_stats.get("hands_dealt", 0) >= config.min_observed_hands:
        # VPIP measures voluntary pot participation; PFR measures preflop raising.
        if (
            bettor_stats.get("vpip", 0) < config.tight_vpip_threshold
            and bettor_stats.get("pfr", 0) < config.tight_pfr_threshold
        ):
            margin += config.tight_margin_adjustment
        elif (
            bettor_stats.get("vpip", 0) > config.loose_vpip_threshold
            or bettor_stats.get("aggression_factor", 0) > config.aggression_threshold
        ):
            margin += config.loose_margin_adjustment
    return max(0.0, min(1.0, margin))


def _legal_contract(state, hero, opponents, amount_to_call, highest, minimum_raise):
    """Prefer engine authority; old logs retain a documented approximation."""
    # New server snapshots supply legal actions and raise-to bounds directly.
    supplied = state.get("legal_actions")
    if supplied is not None:
        if not isinstance(supplied, Mapping):
            raise ValueError("legal_actions must be an engine action contract")
        actions = frozenset(supplied["actions"])
        if not actions or not actions <= {"fold", "check", "call", "raise"}:
            raise ValueError("No valid actions for this actor")
        if "check" in actions and amount_to_call:
            raise ValueError("Engine permits checking while facing a bet")
        if "raise" in actions:
            low, high = supplied["min_raise_target"], supplied["max_raise_target"]
            if (
                type(low) is not int
                or type(high) is not int
                or not highest < low <= high <= hero["bet"] + hero["stack"]
            ):
                raise ValueError("Invalid engine raise bounds")
        return dict(supplied), "engine"

    # Old snapshots cannot fully establish whether previous action permits a raise.
    # Keep this compatibility path visible in the returned diagnostics.
    actions = ["fold", "call"] if amount_to_call else ["check"]
    maximum = hero["bet"] + hero["stack"]
    minimum = highest + minimum_raise
    # Missing per-player reopening information cannot be reconstructed from a snapshot.
    can_raise = state.get("raise_reopened", True) and any(
        p["stack"] > 0 and p.get("connected", True) and not p.get("all_in", False)
        for p in opponents
    )
    if can_raise and maximum >= minimum:
        actions.append("raise")
    return {
        "actions": actions,
        "min_raise_target": minimum,
        "max_raise_target": maximum,
    }, "legacy_approximation"


def _pots_after_call(state, hero, amount_to_call, eligible_ids):
    """Project only hero's immediate call, not hypothetical future wagers."""
    players = state["players"]
    # Contribution totals include earlier streets and folded players' chips.
    # Current street bets alone cannot reconstruct main and side pots.
    supplied = ["hand_contribution" in p for p in players]
    if any(supplied):
        if not all(supplied):
            raise ValueError("Incomplete hand contributions")
        contributions = {p["id"]: p["hand_contribution"] for p in players}
        if any(type(v) is not int or v < 0 for v in contributions.values()):
            raise ValueError("Invalid hand contribution")
        if any(p["hand_contribution"] < p["bet"] for p in players):
            raise ValueError("Hand contribution is smaller than street bet")
        if sum(contributions.values()) != state["pot"]:
            raise ValueError("Hand contributions do not sum to pot")

        # Work on a copy: evaluate the pot after hero calls without mutating state.
        contributions[hero["id"]] += amount_to_call
        pots = tuple(p.to_dict() for p in build_pots(contributions, eligible_ids))
        if any(not p["eligible_player_ids"] for p in pots):
            raise ValueError("Pot has no eligible player")
        return pots, "hand_contributions"

    # Existing pot layers are sufficient for a free decision. Projecting a call
    # requires the contribution totals above, because eligibility may change.
    if "pots" in state and not amount_to_call:
        pots = tuple(state["pots"])
        if (
            any(
                type(p["amount"]) is not int
                or p["amount"] <= 0
                or not p["eligible_player_ids"]
                or not set(p["eligible_player_ids"]) <= eligible_ids
                for p in pots
            )
            or sum(p["amount"] for p in pots) != state["pot"]
        ):
            raise ValueError("Invalid public pots")
        return pots, "explicit_pots"

    # An empty tuple signals that the caller must use the legacy single-pot math.
    return (), "legacy_single_pot"


def _raise_target(highest, pot, big_blind, stage, equity, contract, config):
    """Size a raise within legal total-bet bounds, or return None if unavailable."""
    if "raise" not in contract["actions"]:
        return None
    low, high = contract["min_raise_target"], contract["max_raise_target"]
    # Preflop sizing uses blinds; postflop sizing uses the street's pot fraction.
    extra = (
        config.preflop_raise_blinds * big_blind
        if stage == "preflop"
        else int(pot * getattr(config, stage).raise_pot_fraction)
    )
    desired = high if equity >= config.all_in_equity else max(low, highest + extra)
    return min(desired, high)


def make_decision(
    state,
    player_id,
    opponent_stats=None,
    *,
    opponent_ranges=None,
    samples=500,
    seed=None,
    config=DEFAULT_CONFIG,
) -> Decision:
    """Validate state, evaluate equity, then select and explain one legal action.

    state contains public betting information and hero's visible hole cards.
    Optional opponent ranges are keyed by player ID; missing ranges are uniform.
    samples and seed control postflop sampling, subject to the evaluation deadline.
    """
    # 1. Validate the snapshot before attempting any hand evaluation.
    # Invalid state is a caller error; evaluator failures have a fallback below.
    stage = get_stage(state)
    players = state["players"]
    players_by_id = {p["id"]: p for p in players}
    if len(players_by_id) != len(players):
        raise ValueError("Duplicate player IDs")
    try:
        hero = players_by_id[player_id]
    except KeyError as exc:
        raise ValueError(f"Unknown player id: {player_id}") from exc
    for value in [state["pot"], *[p[k] for p in players for k in ("bet", "stack")]]:
        if type(value) is not int or value < 0:
            raise ValueError("Chip amounts must be nonnegative integers")
    if type(state["big_blind"]) is not int or state["big_blind"] <= 0:
        raise ValueError("Big blind must be a positive integer")
    if (
        hero.get("folded", False)
        or hero.get("all_in", False)
        or hero["stack"] == 0
        or len(hero.get("hole_cards", [])) != 2
    ):
        raise ValueError("Hero cannot act")
    if state.get("current_turn", player_id) != player_id:
        raise ValueError("It is not hero's turn")

    # 2. Collect betting context. A call cannot exceed hero's remaining stack.
    highest_bet = max(p["bet"] for p in players)
    highest = state.get("current_bet", highest_bet)
    minimum = state.get("minimum_raise", state["big_blind"])
    if (
        type(highest) is not int
        or highest < highest_bet
        or type(minimum) is not int
        or minimum <= 0
    ):
        raise ValueError("Invalid current bet or minimum raise")
    # All-in opponents still contest pots. Only count dealt, non-folded players;
    # inspect card counts, never opponents' hidden card values.
    opponents = [
        p
        for p in players
        if p["id"] != player_id
        and not p.get("folded", False)
        and len(p.get("hole_cards", [])) == 2
    ]
    amount_to_call = min(max(0, highest - hero["bet"]), hero["stack"])
    pot = state["pot"]
    contract, legal_source = _legal_contract(
        state, hero, opponents, amount_to_call, highest, minimum
    )
    eligible_ids = {player_id, *(p["id"] for p in opponents)}
    pots, pot_source = _pots_after_call(state, hero, amount_to_call, eligible_ids)
    # Exclude side pots hero cannot win from the immediate call comparison.
    eligible_amount = sum(
        p["amount"] for p in pots if player_id in p["eligible_player_ids"]
    )
    diagnostics = {
        "legal_action_source": legal_source,
        "pot_source": pot_source,
        "amount_to_call": amount_to_call,
        "pots_after_call": pots,
        "legal_actions": contract,
        "position_modeled": False,
        "future_actions_modeled": False,
    }
    match = match_context(state, player_id, config.match_hands)
    diagnostics["match"] = match
    payload = {}

    def result(action, reason, target=0):
        """Attach shared evidence and enforce legality on every return path."""
        if action not in contract["actions"]:
            action = next(
                (a for a in ("check", "fold", "call") if a in contract["actions"]),
                None,
            )
            if action is None:
                raise ValueError("No safe legal fallback")
            reason, target = "legal_action_fallback", 0
        return Decision(action, target, stage, reason, config.name, payload, diagnostics)

    safe = "check" if amount_to_call == 0 else "fold"
    if not opponents:
        return result(safe, "no_opponents")

    # Preserve a guaranteed first-place finish rather than chase extra chips.
    # The bound reserves future blinds and assumes every current commitment lost.
    if match.get("lead_secured") and safe in contract["actions"]:
        return result(safe, "secured_match_lead")

    # Compare terminal outcomes only when call/fold are the only material choices
    # and calling leads directly to showdown. No opponent-response model is assumed.
    settles_now = contract.get("call_ends_hand", False) or all(
        p.get("all_in", False) or p["stack"] == 0 for p in opponents
    )
    terminal = None
    if (
        match.get("final_hand")
        and amount_to_call > 0
        and {"call", "fold"} <= set(contract["actions"])
        and "raise" not in contract["actions"]
        and settles_now
    ):
        terminal = terminal_scorer(state, player_id, amount_to_call)
        match["terminal_comparison"] = (
            "call_vs_fold" if terminal is not None else "missing_settlement_metadata"
        )

    # 3. Use the highest-betting opponent as the bettor-profile approximation.
    stats = opponent_stats or {}
    bettor = max(opponents, key=lambda p: p["bet"])
    margin = _call_margin(stats.get(bettor["id"]), config)
    if stage == "preflop":
        # Apply the range-model margin only preflop. Postflop already evaluates
        # supplied hand ranges, so adding it there would count that signal twice.
        margin = max(
            0.0,
            min(1.0, margin + stats.get(bettor["id"], {}).get("range_margin", 0)),
        )
    diagnostics["call_margin"] = margin

    # 4. Obtain equity data. Only evaluation failures trigger a safe fallback.
    try:
        if stage == "preflop" and terminal is None:
            # The table estimates equity against random hands, not learned ranges.
            payload = evaluate_preflop_data(
                *hero["hole_cards"], num_opponents=len(opponents)
            )
            equity, percentile = payload["equity_vs_random"], payload["percentile_from_top"]
            if pots:
                weighted = 0.0
                per_pot = []
                # Each pot has its own opponent count. A pot with only hero
                # eligible returns all its chips; ineligible pots contribute zero.
                for layer in pots:
                    layer_equity = 0.0
                    if player_id in layer["eligible_player_ids"]:
                        count = len(layer["eligible_player_ids"]) - 1
                        layer_equity = (
                            evaluate_preflop_data(
                                *hero["hole_cards"], num_opponents=count
                            )["equity_vs_random"]
                            if count
                            else 1.0
                        )
                        weighted += layer["amount"] * layer_equity
                    per_pot.append(layer_equity)
                equity = weighted / eligible_amount if eligible_amount else 0.0
                payload = {
                    **payload,
                    "pot_equities": tuple(per_pot),
                    "expected_payout": weighted,
                    "side_pot_method": "random_hand_table_by_eligible_count",
                }
        else:
            if stage == "preflop":
                # Retain the category rank for the ordinary policy if a sampled
                # match comparison is inconclusive; all-in equity uses full runouts.
                percentile = evaluate_preflop_data(
                    *hero["hole_cards"], num_opponents=len(opponents)
                )["percentile_from_top"]
            # Bind ranges in the same order as opponent IDs. The evaluator keeps
            # every opponent as a card blocker, even outside hero's eligible pots.
            evaluation = evaluate_postflop(
                hero["hole_cards"],
                state["community_cards"],
                num_opponents=len(opponents),
                opponent_ranges=(
                    None
                    if opponent_ranges is None
                    else [opponent_ranges.get(p["id"]) for p in opponents]
                ),
                samples=samples,
                seed=seed,
                time_limit=config.evaluation_time_limit,
                max_exact_outcomes=config.max_exact_outcomes,
                pots=pots,
                player_id=player_id,
                opponent_ids=[p["id"] for p in opponents],
                outcome_evaluator=terminal,
            )
            # Preserve method, samples, uncertainty and budget status for logs.
            payload = evaluation.to_strategy_payload()
            equity = payload["showdown_equity"]
            if pots:
                equity = (
                    payload["expected_payout"] / eligible_amount
                    if eligible_amount
                    else 0.0
                )

        # Tolerate tiny floating-point drift, but reject invalid evaluator output.
        if not math.isfinite(equity) or not -1e-12 <= equity <= 1 + 1e-12:
            raise ValueError("Invalid evaluated equity")
        equity = max(0.0, min(1.0, equity))
    except (ValueError, TimeoutError, OSError, KeyError, IndexError) as exc:
        LOGGER.warning("%s evaluation failed: %s", stage, exc)
        diagnostics.update(error_type=type(exc).__name__, error=str(exc))
        return result(safe, "evaluation_error")

    if terminal is not None:
        estimates = payload["outcome_estimates"]
        match["terminal_outcomes"] = estimates
        exact = payload["method"] == "exact"
        action = None
        # A trailing player cannot become sole leader by folding into an already
        # larger rival stack. An observed winning call has positive probability
        # under the supplied ranges, even when its immediate chip EV is negative.
        fold_cannot_win = hero["stack"] <= max(
            p["stack"] for p in players if p["id"] != player_id
        )
        if fold_cannot_win and estimates["call_first"]["mean"] > 0:
            action = "call"
        else:
            for metric in ("first_difference", "share_difference", "stack_difference"):
                estimate = estimates[metric]
                difference, error = estimate["mean"], estimate["standard_error"]
                if error is None:
                    break
                # Exact results need no sampling margin. For sampled first-place
                # probabilities use a bounded-difference 95% Hoeffding margin in
                # addition to the reported paired standard error.
                noise = 0.0 if exact else max(
                    2 * error, math.sqrt(2 * math.log(40) / payload["samples"])
                )
                if abs(difference) > noise:
                    action = "call" if difference > 0 else "fold"
                    break
                if not exact:
                    break
            else:
                # Exact ties on all objectives provide no benefit for extra risk.
                action = "fold"
        if action is not None:
            return result(action, f"terminal_match_{action}")
        match["terminal_comparison"] = "inconclusive_using_base_policy"

    # 5. Compare equity with call cost / eligible pot after calling, plus margin.
    # This is an immediate-cost rule; it does not simulate future betting actions.
    denominator = eligible_amount if pots else pot + amount_to_call
    required = amount_to_call / denominator if denominator else 0.0
    diagnostics.update(policy_equity=equity, required_equity=required)

    # Preflop strength uses category rank. Postflop uses the street's threshold,
    # with a stricter requirement when raising instead of calling an existing bet.
    strong = (
        percentile <= config.preflop_raise_percentile
        if stage == "preflop"
        else (
            equity >= (
                getattr(config, stage).raise_threshold
                if amount_to_call == 0
                else getattr(config, stage).strong_threshold
            )
        )
    )

    # A raise is considered only after the hand clears the call requirement.
    if amount_to_call and equity < required + margin:
        return result("fold", "equity_below_call_requirement")
    if strong:
        target = _raise_target(
            highest, pot, state["big_blind"], stage, equity, contract, config
        )
        if target is not None:
            return result("raise", "strong_hand_raise", target)

    # Otherwise continue with a call, or check when no chips are required.
    return result(
        "call" if amount_to_call else "check",
        "equity_clears_call_requirement" if amount_to_call else "free_check",
    )
