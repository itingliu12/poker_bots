"""Finite deadline regressions: first place is different from chip expectation."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

from feature.ai_strategy.match_objective import match_context, terminal_scorer
from feature.ai_strategy.strategy import DEFAULT_CONFIG, make_decision
from feature.evaluate_hand.postflop_evaluator import evaluate_postflop
from feature.evaluation.tournament_runner import load_engine, table_state
from test_hand_score import cards


def final_table(hero_stack=1000, leader_stack=900, hand_number=100):
    return {
        "players": [
            {"id": "hero", "stack": hero_stack, "bet": 0, "hand_contribution": 0,
             "folded": False, "hole_cards": cards("KS KH")},
            {"id": "villain", "stack": 0, "bet": 500, "hand_contribution": 500,
             "all_in": True, "folded": False, "hole_cards": [{"rank": "?"}] * 2},
            {"id": "leader", "stack": leader_stack, "bet": 0, "hand_contribution": 0,
             "folded": True, "hole_cards": [{"rank": "?"}] * 2},
        ],
        "community_cards": cards("2H 3D 7C 9S JH"),
        "big_blind": 20, "minimum_raise": 20, "current_bet": 500,
        "pot": 500, "hand_number": hand_number, "current_turn": "hero",
        "payout_order": ["villain", "leader", "hero"],
    }


def weights(win_weight, lose_weight):
    return {"villain": {tuple(cards("QS QH")): win_weight,
                         tuple(cards("AS AH")): lose_weight}}


class MatchContextTests(unittest.TestCase):
    def test_future_blinds_prevent_premature_lead_lock(self):
        table = final_table(hero_stack=2200, leader_stack=1300, hand_number=1)
        early = match_context(table, "hero", 100)
        self.assertFalse(early["lead_secured"])
        self.assertEqual(early["future_blind_budget"], 99 * 20)
        table["hand_number"] = 95
        late = match_context(table, "hero", 100)
        self.assertEqual(late["hands_remaining_after_current"], 5)
        self.assertEqual(late["protected_stack"], 2100)
        self.assertTrue(late["lead_secured"])
        # An exact tie in the worst case is not a secured first-place finish.
        table["players"][0]["stack"] = 2100
        table["players"][2]["stack"] = 1400
        self.assertFalse(match_context(table, "hero", 100)["lead_secured"])

    def test_missing_or_expired_deadline_does_not_trigger_endgame(self):
        table = final_table()
        table.pop("hand_number")
        self.assertEqual(match_context(table, "hero", 100)["unavailable_reason"], "missing_hand_number")
        for hand in (0, 101, True):
            table["hand_number"] = hand
            self.assertFalse(match_context(table, "hero", 100)["enabled"])

    def test_runner_deadline_and_explicit_disable(self):
        table = final_table(hand_number=15)
        table["match_total_hands"] = 15
        self.assertTrue(match_context(table, "hero", 100)["final_hand"])
        self.assertFalse(match_context(table, "hero", None)["enabled"])
        with self.assertRaises(ValueError):
            replace(DEFAULT_CONFIG, match_hands=0)
        table["match_total_hands"] = -1
        with self.assertRaises(ValueError):
            match_context(table, "hero", 100)


class MatchDecisionTests(unittest.TestCase):
    def test_secured_lead_avoids_extra_risk_without_evaluating_hand(self):
        table = final_table(hero_stack=2200, leader_stack=1300, hand_number=95)
        with patch("feature.ai_strategy.strategy.evaluate_postflop") as evaluator:
            result = make_decision(table, "hero")
        self.assertEqual(result.as_tuple(), ("fold", 0))
        self.assertEqual(result.reason_code, "secured_match_lead")
        evaluator.assert_not_called()
        # A free decision checks rather than needlessly surrendering eligibility.
        table["players"][0]["bet"] = 500
        table["players"][0]["hand_contribution"] = 500
        table["pot"] = 1000
        table["players"][2]["stack"] = 800
        self.assertEqual(make_decision(table, "hero").as_tuple(), ("check", 0))

    def test_positive_chip_value_can_reduce_first_place_probability(self):
        table = final_table()
        before = deepcopy(table)
        result = make_decision(table, "hero", opponent_ranges=weights(4, 1))
        self.assertEqual(result.as_tuple(), ("fold", 0))
        self.assertEqual(result.reason_code, "terminal_match_fold")
        outcome = result.evaluation["outcome_estimates"]
        self.assertAlmostEqual(outcome["call_first"]["mean"], .8)
        self.assertEqual(outcome["fold_first"]["mean"], 1)
        self.assertEqual(outcome["call_final_stack"]["mean"], 1300)
        self.assertEqual(outcome["fold_final_stack"]["mean"], 1000)
        self.assertEqual(result.evaluation["method"], "exact")
        baseline = make_decision(table, "hero", opponent_ranges=weights(4, 1),
                                 config=replace(DEFAULT_CONFIG, match_hands=None))
        self.assertEqual(baseline.action, "call")
        self.assertEqual(table, before)

    def test_negative_chip_value_can_be_only_chance_of_first(self):
        table = final_table(hero_stack=500, leader_stack=600)
        result = make_decision(table, "hero", opponent_ranges=weights(1, 3))
        self.assertEqual(result.as_tuple(), ("call", 0))
        self.assertEqual(result.reason_code, "terminal_match_call")
        outcome = result.evaluation["outcome_estimates"]
        self.assertEqual(outcome["fold_first"]["mean"], 0)
        self.assertEqual(outcome["call_first"]["mean"], .25)
        self.assertEqual(outcome["call_final_stack"]["mean"], 250)
        self.assertEqual(outcome["fold_final_stack"]["mean"], 500)
        baseline = make_decision(table, "hero", opponent_ranges=weights(1, 3),
                                 config=replace(DEFAULT_CONFIG, match_hands=None))
        self.assertEqual(baseline.action, "fold")
        table["hand_number"] = 99
        self.assertEqual(make_decision(table, "hero", opponent_ranges=weights(1, 3)).action, "fold")

    def test_preflop_all_in_compares_full_runouts(self):
        table = final_table(hero_stack=500, leader_stack=600)
        table["community_cards"] = []
        result = make_decision(table, "hero", opponent_ranges=weights(0, 1), samples=100, seed=42)
        self.assertEqual(result.evaluation["street"], "preflop")
        self.assertEqual(result.evaluation["method"], "monte_carlo")
        self.assertEqual(result.action, "call")
        self.assertGreater(result.evaluation["outcome_estimates"]["call_first"]["mean"], 0)

    def test_open_betting_and_missing_metadata_stay_on_base_policy(self):
        table = final_table()
        table["players"][1].update(all_in=False, stack=100)
        result = make_decision(table, "hero", opponent_ranges=weights(4, 1))
        self.assertNotIn("terminal_outcomes", result.diagnostics["match"])
        table = final_table()
        table.pop("payout_order")
        result = make_decision(table, "hero", opponent_ranges=weights(4, 1))
        self.assertEqual(result.action, "call")
        self.assertEqual(result.diagnostics["match"]["terminal_comparison"], "missing_settlement_metadata")

    def test_hidden_opponent_cards_are_never_used(self):
        table = final_table(hero_stack=500, leader_stack=600)
        first = make_decision(table, "hero", opponent_ranges=weights(1, 3))
        table["players"][1]["hole_cards"] = cards("KS KH")  # Deliberately inconsistent revelation.
        second = make_decision(table, "hero", opponent_ranges=weights(1, 3))
        self.assertEqual(first.evaluation, second.evaluation)
        self.assertEqual(first.action, second.action)

    def test_timeout_preserves_match_diagnostics_and_safe_fallback(self):
        with patch("feature.ai_strategy.strategy.evaluate_postflop", side_effect=TimeoutError("test")):
            result = make_decision(final_table(), "hero")
        self.assertEqual(result.as_tuple(), ("fold", 0))
        self.assertEqual(result.reason_code, "evaluation_error")
        self.assertTrue(result.diagnostics["match"]["final_hand"])


class SettlementTests(unittest.TestCase):
    def test_final_standings_distinguish_joint_and_sole_first(self):
        table = final_table(leader_stack=1000)
        table["community_cards"] = cards("AS KS QS JS TS")
        table["players"][0]["hole_cards"] = cards("2H 3C")
        result = make_decision(table, "hero", opponent_ranges={"villain": {tuple(cards("4H 5D")): 1}})
        metrics = result.evaluation["outcome_estimates"]
        self.assertEqual(metrics["call_first"]["mean"], 0)
        self.assertEqual(metrics["call_first_share"]["mean"], .5)

    def test_odd_chips_follow_engine_payout_order(self):
        table = final_table(hero_stack=5, leader_stack=4)
        table["pot"] = 4
        for player, contribution in zip(table["players"], (1, 2, 1)):
            player["bet"] = player["hand_contribution"] = contribution
        scores = {"hero": (1,), "villain": (1,)}
        scorer = terminal_scorer(table, "hero", 0)
        self.assertEqual(scorer(scores)["call_final_stack"], 6)
        table["payout_order"] = ["hero", "villain", "leader"]
        self.assertEqual(terminal_scorer(table, "hero", 0)(scores)["call_final_stack"], 7)

    def test_callback_validation_and_paired_sampling_uncertainty(self):
        hole, board = cards("KS KH"), cards("2H 3D 7C 9S JH")
        kwargs = dict(player_id="hero", opponent_ids=["v"], samples=1,
                      method="monte_carlo", seed=1,
                      opponent_ranges=[{tuple(cards("QS QH")): 1}])
        result = evaluate_postflop(hole, board, outcome_evaluator=lambda _: {"test": 1.0}, **kwargs)
        self.assertIsNone(result.outcome_estimates["test"]["standard_error"])
        for callback in (lambda _: {}, lambda _: {"bad": float("nan")}, lambda _: None):
            with self.assertRaises(ValueError):
                evaluate_postflop(hole, board, outcome_evaluator=callback, **kwargs)

    def test_all_in_call_settlement_matches_real_engine(self):
        engine = load_engine()(deck_seed=17)
        for pid in ("hero", "villain", "leader"):
            engine.add_player(pid, pid)
        engine.start_hand()
        from app.engine import Card, Suit
        table = final_table(hero_stack=500, leader_stack=600)
        for data in table["players"]:
            player = engine.players[data["id"]]
            player.stack = data["stack"]
            player.bet = data["bet"]
            player.hand_contribution = data["hand_contribution"]
            player.folded = data["folded"]
            player.all_in = data.get("all_in", False)
        suits = list(Suit)
        engine.players["hero"].hole_cards = [Card(rank, suits[suit]) for rank, suit in cards("KS KH")]
        engine.players["villain"].hole_cards = [Card(rank, suits[suit]) for rank, suit in cards("QS QH")]
        engine.community_cards = [Card(rank, suits[suit]) for rank, suit in table["community_cards"]]
        engine.phase, engine.current_turn = "RIVER", "hero"
        engine.current_bet, engine.pot, engine.hand_number = 500, 500, 100
        snapshot = table_state(engine, "hero", 100)
        self.assertTrue(snapshot["legal_actions"]["call_ends_hand"])
        result = make_decision(snapshot, "hero", opponent_ranges=weights(1, 0))
        expected = result.evaluation["outcome_estimates"]["call_final_stack"]["mean"]
        self.assertEqual(result.action, "call")
        self.assertTrue(engine.place_action("hero", "call")["ok"])
        engine.finalize_showdown()
        self.assertEqual(engine.players["hero"].stack, expected)
        self.assertEqual(expected, 1000)
