"""Regressions for pot eligibility, engine contracts and decision diagnostics."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from feature.ai_strategy.strategy import DEFAULT_CONFIG, make_decision
from feature.evaluate_hand.pots import build_pots
from feature.evaluate_hand.postflop_evaluator import evaluate_postflop
from feature.evaluate_hand.preflop_evaluator import evaluate_preflop_data
from feature.evaluation.tournament_runner import load_engine
from test_ai_strategy import state
from test_hand_score import cards


class PotTests(unittest.TestCase):
    def test_folded_contributions_remain_but_cannot_win(self):
        pots = build_pots({"a": 20, "b": 100, "c": 100, "folded": 30}, ["a", "b", "c"])
        self.assertEqual([p.amount for p in pots], [80, 30, 140])
        self.assertEqual(pots[0].eligible_player_ids, ("a", "b", "c"))
        self.assertEqual(pots[-1].eligible_player_ids, ("b", "c"))
        self.assertEqual(sum(p.amount for p in pots), 250)

    def test_side_pot_can_be_won_while_main_pot_is_lost(self):
        pots = [p.to_dict() for p in build_pots({"a": 20, "hero": 100, "b": 100}, ["a", "hero", "b"])]
        result = evaluate_postflop(cards("KS KH"), cards("2H 3D 7C 9S JH"),
            num_opponents=2, opponent_ranges=[{tuple(cards("AS AH")): 1}, {tuple(cards("QS QH")): 1}],
            samples=4, seed=1, time_limit=10, pots=pots, player_id="hero", opponent_ids=["a", "b"])
        self.assertEqual(result.showdown_equity, 0)
        self.assertEqual(result.pot_equities, (0, 1))
        self.assertEqual(result.expected_payout, 160)
        self.assertEqual(result.payout_standard_error, 0)

    def test_ties_split_each_pot_among_its_eligible_players(self):
        pots = [p.to_dict() for p in build_pots({"a": 20, "hero": 100, "b": 100}, ["a", "hero", "b"])]
        result = evaluate_postflop(cards("2H 3C"), cards("AS KS QS JS TS"),
            num_opponents=2, samples=10, seed=5, pots=pots, player_id="hero", opponent_ids=["a", "b"])
        self.assertAlmostEqual(result.pot_equities[0], 1/3)
        self.assertEqual(result.pot_equities[1], .5)
        self.assertAlmostEqual(result.expected_payout, 100)

    def test_ineligible_opponents_still_block_cards(self):
        with self.assertRaisesRegex(ValueError, "compatible joint"):
            evaluate_postflop(cards("KS KH"), cards("2H 3D 7C 9S JH"), num_opponents=2,
                opponent_ranges=[{tuple(cards("AS AH")): 1}] * 2,
                pots=[{"amount": 20, "eligible_player_ids": ["hero", "b"]}],
                player_id="hero", opponent_ids=["a", "b"], max_attempts=5, time_limit=10)

    def test_exact_payout_and_invalid_pot_contracts(self):
        kwargs = dict(pots=[{"amount": 100, "eligible_player_ids": ["hero", "v"]}],
                      player_id="hero", opponent_ids=["v"])
        result = evaluate_postflop(cards("AS AH"), cards("2H 3D 7C 9S JH"),
            opponent_ranges=[{tuple(cards("KS KH")): 1}], **kwargs)
        self.assertEqual(result.method, "exact")
        self.assertEqual(result.expected_payout, 100)
        self.assertEqual(result.payout_standard_error, 0)
        for pots in ({"amount": 100}, [None], [{"amount": -1, "eligible_player_ids": ["hero"]}],
                     [{"amount": 10, "eligible_player_ids": ["unknown"]}],
                     [{"amount": 10, "eligible_player_ids": ["hero", "hero"]}]):
            with self.subTest(pots=pots), self.assertRaises(ValueError):
                evaluate_postflop(cards("AS AH"), cards("2H 3D 7C 9S JH"),
                    **{**kwargs, "pots": pots})


class DecisionTests(unittest.TestCase):
    def test_preflop_interface_contains_no_action_advice(self):
        payload = evaluate_preflop_data("AS", "KH", 2)
        self.assertNotIn("suggested_action", payload)
        self.assertNotIn("rationale", payload)

    def test_engine_contract_prevents_raise_and_survives_serialization(self):
        table = state()
        table["legal_actions"] = {"actions": ["check"], "min_raise_target": None, "max_raise_target": None}
        with patch("feature.ai_strategy.strategy.evaluate_preflop_data", return_value={
                "equity_vs_random": .9, "percentile_from_top": .01}):
            result = make_decision(table, "hero")
        self.assertEqual(result.as_tuple(), ("check", 0))
        self.assertEqual(result.diagnostics["legal_action_source"], "engine")
        self.assertEqual(json.loads(json.dumps(result.to_payload()))["reason_code"], "free_check")

    def test_short_all_in_bound_is_honored(self):
        table = state(stack=25, opponent_bet=20, pot=40)
        table["legal_actions"] = {"actions": ["fold", "call", "raise"],
                                  "min_raise_target": 25, "max_raise_target": 25}
        with patch("feature.ai_strategy.strategy.evaluate_preflop_data", return_value={
                "equity_vs_random": .9, "percentile_from_top": .01}):
            self.assertEqual(make_decision(table, "hero").as_tuple(), ("raise", 25))

    def test_short_call_excludes_unwinnable_opponent_side_pot(self):
        table = state(stack=20, opponent_bet=100, pot=200, hole=cards("KS KH"),
                      community=cards("2H 3D 7C 9S JH"))
        table["players"][0]["hand_contribution"] = 0
        table["players"][1]["hand_contribution"] = 100
        other = deepcopy(table["players"][1]); other["id"] = "other"
        table["players"].append(other)
        before = deepcopy(table)
        result = make_decision(table, "hero", samples=5, seed=1,
            opponent_ranges={"villain": {tuple(cards("AS AH")): 1},
                             "other": {tuple(cards("QS QH")): 1}})
        self.assertEqual(result.diagnostics["pots_after_call"][0]["amount"], 60)
        self.assertAlmostEqual(result.diagnostics["required_equity"], 1/3)
        self.assertEqual(result.evaluation["expected_payout"], 0)
        self.assertEqual(table, before)

    def test_invalid_contributions_are_not_silently_approximated(self):
        table = state()
        table["players"][0]["hand_contribution"] = 0
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            make_decision(table, "hero")

    def test_timeout_records_cause_and_safe_action(self):
        table = state(community=cards("2H 3D 7C"), opponent_bet=20)
        with patch("feature.ai_strategy.strategy.evaluate_postflop", side_effect=TimeoutError("budget")):
            result = make_decision(table, "hero")
        self.assertEqual(result.as_tuple(), ("fold", 0))
        self.assertEqual(result.reason_code, "evaluation_error")
        self.assertEqual(result.diagnostics["error_type"], "TimeoutError")

    def test_sampling_metadata_is_preserved(self):
        result = make_decision(state(community=cards("2H 3D 7C")), "hero", samples=5, seed=1)
        self.assertEqual(result.evaluation["samples"], 5)
        self.assertEqual(result.evaluation["method"], "monte_carlo")
        self.assertIn("equity_standard_error", result.evaluation)
        self.assertIn("budget_exhausted", result.evaluation)
        self.assertEqual(result.diagnostics["pot_source"], "legacy_single_pot")

    def test_empty_supplied_range_is_reported_not_replaced(self):
        result = make_decision(state(community=cards("2H 3D 7C")), "hero",
                                      opponent_ranges={"villain": {}})
        self.assertEqual(result.reason_code, "evaluation_error")
        self.assertEqual(result.action, "check")
        self.assertIn("no positive legal combinations", result.diagnostics["error"])

    def test_configuration_is_validated(self):
        with self.assertRaises(ValueError):
            replace(DEFAULT_CONFIG, base_margin=float("nan"))


class EngineContractTests(unittest.TestCase):
    def game(self, count=3):
        game = load_engine()(deck_seed=1)
        for index in range(count):
            game.add_player(str(index), str(index))
        game.start_hand()
        return game

    def test_bounds_match_engine_rejections_without_mutating_snapshot(self):
        game = self.game()
        for _ in range(12):
            pid = game.current_turn
            if pid is None:
                break
            before = deepcopy({k: v for k, v in game.__dict__.items() if k != "deck_rng"})
            rng_before = game.deck_rng.getstate()
            snapshot = game.snapshot(pid)
            self.assertEqual({k: v for k, v in game.__dict__.items() if k != "deck_rng"}, before)
            self.assertEqual(game.deck_rng.getstate(), rng_before)
            contract = snapshot["legal_actions"]
            self.assertEqual(sum(p["amount"] for p in snapshot["pots"]), snapshot["pot"])
            for action in ("fold", "check", "call", "raise"):
                clone = deepcopy(game)
                target = (contract["min_raise_target"] or 0) if action == "raise" else 0
                self.assertEqual(clone.place_action(pid, action, target)["ok"], action in contract["actions"])
                if action == "call" and contract.get("call_ends_hand"):
                    self.assertIn(clone.phase, ("WAITING", "SHOWDOWN"))
            action = "check" if "check" in contract["actions"] else "call"
            self.assertTrue(game.place_action(pid, action)["ok"])

    def test_short_all_in_does_not_reopen_and_all_in_opponents_prevent_raise(self):
        game = self.game()
        first = game.current_turn
        self.assertTrue(game.place_action(first, "raise", 60)["ok"])
        short = game.current_turn
        game.players[short].stack = 70 - game.players[short].bet
        self.assertEqual(game.legal_actions(short)["min_raise_target"], 70)
        self.assertTrue(game.place_action(short, "raise", 70)["ok"])
        self.assertTrue(game.place_action(game.current_turn, "call")["ok"])
        self.assertEqual(game.current_turn, first)
        self.assertNotIn("raise", game.legal_actions(first)["actions"])
        for pid, player in game.players.items():
            if pid != first:
                player.all_in = True
        self.assertNotIn("raise", game.legal_actions(first)["actions"])
