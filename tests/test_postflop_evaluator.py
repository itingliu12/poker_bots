"""Weighted range, legal runout, probability and offline integration checks."""
import copy
import io
import json
from pathlib import Path
from contextlib import redirect_stdout
import unittest
from unittest.mock import patch

from feature.evaluate_hand.postflop_evaluator import evaluate_postflop
from feature.evaluate_hand.evaluate_pair import estimate_equity
from j_poker_bot import poker_ai
from test_hand_score import cards, reference_best


def combo(labels):
    return tuple(cards(labels))


class PostflopTests(unittest.TestCase):
    def setUp(self):
        self.hole = cards("AS AH")
        self.board = cards("2H 3D 7C 9S JH")
        self.weights = {combo("KS KH"): 2, combo("JS JD"): 1, combo("AC AD"): 1}

    def evaluate(self, **kwargs):
        return evaluate_postflop(self.hole, self.board, opponent_ranges=[self.weights], **kwargs)

    def assert_probabilities(self, result):
        for value in (result.showdown_equity, result.win_probability,
                      result.tie_probability, result.loss_probability, result.current_range_advantage):
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 1)
        self.assertAlmostEqual(result.win_probability + result.tie_probability + result.loss_probability, 1)

    def test_exact_weighted_river_win_tie_loss(self):
        result = self.evaluate()
        self.assertEqual(result.method, "exact")
        self.assertAlmostEqual(result.win_probability, .5)
        self.assertAlmostEqual(result.tie_probability, .25)
        self.assertAlmostEqual(result.loss_probability, .25)
        self.assertAlmostEqual(result.showdown_equity, .625)
        self.assertAlmostEqual(result.current_range_advantage, .5)
        self.assertEqual(result.hero_hand_class, "pair")
        self.assertEqual(result.samples, 3)
        self.assertEqual(result.equity_standard_error, 0)
        self.assert_probabilities(result)
        self.assertEqual(json.loads(json.dumps(result.to_strategy_payload()))["street"], "river")

    def test_blockers_zero_weights_and_reversed_combinations(self):
        self.weights.update({combo("AS KD"): 100, combo("2H KD"): 100,
                             combo("4H 5D"): 0, tuple(reversed(combo("KS KH"))): 2})
        before = copy.deepcopy(self.weights)
        result = self.evaluate()
        self.assertAlmostEqual(result.showdown_equity, .75)
        self.assertEqual(result.opponent_range_summary[0]["combinations"], 3)
        self.assertEqual(self.weights, before)

    def test_uniform_river_enumerates_990_legal_hands(self):
        result = evaluate_postflop(self.hole, self.board)
        self.assertEqual(result.samples, 990)
        self.assertEqual(result.opponent_range_summary[0]["source"], "uniform")
        self.assert_probabilities(result)

    def test_all_streets_exact_against_independent_runout_reference(self):
        from itertools import combinations
        from feature.evaluate_hand.count_suits import FULL_DECK
        opponent = combo("KS KH")
        for size in (3, 4, 5):
            board = self.board[:size]
            result = evaluate_postflop(self.hole, board, opponent_ranges=[{opponent: 1}],
                                      method="exact", time_limit=10)
            available = [card for card in FULL_DECK if card not in self.hole + board + list(opponent)]
            shares = []
            for runout in combinations(available, 5 - size):
                full = board + list(runout)
                hero, villain = reference_best(self.hole + full), reference_best(list(opponent) + full)
                shares.append(1 if hero > villain else .5 if hero == villain else 0)
            self.assertAlmostEqual(result.showdown_equity, sum(shares) / len(shares))
            self.assertEqual(result.samples, len(shares))
            self.assertEqual(result.street, {3: "flop", 4: "turn", 5: "river"}[size])
            self.assert_probabilities(result)
            if size == 3:
                self.assertEqual(result.current_range_advantage, 1)
                self.assertLess(result.showdown_equity, 1)

    def test_seed_reproducibility_and_mc_matches_exact(self):
        exact = self.evaluate()
        first = self.evaluate(method="monte_carlo", samples=6000, seed=42, time_limit=10)
        second = self.evaluate(method="monte_carlo", samples=6000, seed=42, time_limit=10)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first.showdown_equity, exact.showdown_equity, delta=.02)
        self.assertGreater(first.equity_standard_error, 0)
        self.assert_probabilities(first)

    def test_sampled_flop_agrees_with_exact_runouts(self):
        weights = [{combo("KS KH"): 1}]
        exact = evaluate_postflop(self.hole, self.board[:3], opponent_ranges=weights,
                                 method="exact", time_limit=10)
        sampled = evaluate_postflop(self.hole, self.board[:3], opponent_ranges=weights,
                                   method="monte_carlo", samples=5000, seed=7, time_limit=10)
        self.assertAlmostEqual(sampled.showdown_equity, exact.showdown_equity, delta=.025)

    def test_multiway_board_ties_split_the_whole_pot(self):
        for count in (1, 2, 3):
            result = evaluate_postflop(cards("2H 3C"), cards("AS KS QS JS TS"),
                                      num_opponents=count, samples=200, seed=5)
            self.assertAlmostEqual(result.showdown_equity, 1 / (count + 1))
            self.assertEqual(result.tie_probability, 1)
            self.assertEqual(result.current_range_advantage, 0)
            self.assert_probabilities(result)

    def test_joint_collision_rejection_does_not_bias_earlier_ranges(self):
        # Three equally likely compatible assignments remain. Hero loses only
        # when opponent 1 has JJ; resampling only opponent 2 would bias this to 1/2.
        ranges = [{combo("JS JD"): 1, combo("TS TH"): 1},
                  {combo("JS 4D"): 1, combo("8S 8H"): 1}]
        result = evaluate_postflop(cards("QS QH"), self.board, num_opponents=2,
                                  opponent_ranges=ranges, samples=6000, seed=1, time_limit=10)
        self.assertAlmostEqual(result.showdown_equity, 2 / 3, delta=.02)
        self.assertGreater(result.attempts, result.samples)
        self.assert_probabilities(result)

    def test_impossible_joint_ranges_are_bounded(self):
        with self.assertRaisesRegex(ValueError, "compatible joint"):
            evaluate_postflop(self.hole, self.board, num_opponents=2,
                              opponent_ranges=[{combo("KS KH"): 1}] * 2,
                              max_attempts=10, time_limit=10)

    def test_attempt_and_time_budgets(self):
        result = self.evaluate(method="monte_carlo", samples=100, max_attempts=7)
        self.assertEqual(result.samples, 7)
        self.assertTrue(result.budget_exhausted)
        with patch("feature.evaluate_hand.postflop_evaluator.monotonic", side_effect=[0, 2, 2]):
            with self.assertRaises(TimeoutError):
                self.evaluate(method="monte_carlo", time_limit=1)
        with patch("feature.evaluate_hand.postflop_evaluator.monotonic", side_effect=[0, 2]):
            with self.assertRaises(TimeoutError):
                self.evaluate(method="exact", time_limit=1)

    def test_large_weights_remain_finite_and_normalized(self):
        self.weights = {combo("KS KH"): 1e308, tuple(reversed(combo("KS KH"))): 1e308,
                        combo("JS JD"): 1e308}
        result = self.evaluate()
        self.assertAlmostEqual(result.showdown_equity, 2 / 3)
        self.assert_probabilities(result)

    def test_invalid_ranges_and_parameters(self):
        for weights in ({}, {combo("AS KD"): 1}, {combo("KS KH"): 0},
                        {combo("KS KH"): -1}, {combo("KS KH"): True},
                        {combo("KS KH"): float("nan")}, {combo("KS KH"): float("inf")},
                        {combo("KS KS"): 1}, {((15, 0), (2, 0)): 1}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                evaluate_postflop(self.hole, self.board, opponent_ranges=[weights])
        for kwargs in ({"num_opponents": 0}, {"num_opponents": True}, {"samples": 0},
                       {"samples": 1.5}, {"method": "unknown"}, {"time_limit": 0},
                       {"time_limit": float("nan")}, {"max_attempts": 0},
                       {"max_exact_outcomes": 0}, {"opponent_ranges": []},
                       {"num_opponents": 2, "method": "exact"},
                       {"method": "exact", "max_exact_outcomes": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                evaluate_postflop(self.hole, self.board, **kwargs)
        for board in ([], self.board[:2], self.board + cards("4S"), cards("AS 3D 7C")):
            with self.subTest(board=board), self.assertRaises(ValueError):
                evaluate_postflop(self.hole, board)

    def test_existing_float_api(self):
        self.assertAlmostEqual(estimate_equity(cards("2H 3C"), cards("AS KS QS JS TS")), .5)

    def test_real_server_fixtures_for_every_postflop_street(self):
        fixtures = json.loads((Path(__file__).parent / "fixtures/postflop_server_states.json").read_text())
        for street, state in fixtures.items():
            with self.subTest(street=street):
                before = copy.deepcopy(state)
                hero = next(player for player in state["players"] if player["id"] == "hero")
                result = evaluate_postflop(hero["hole_cards"], state["community_cards"],
                                          num_opponents=2, samples=200, seed=3)
                self.assertEqual(result.street, street)
                self.assert_probabilities(result)
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(poker_ai.choose_action(state, "hero"), "check")
                self.assertEqual(state, before)

    def test_strategy_uses_supplied_ranges_without_reading_hidden_cards(self):
        state = json.loads((Path(__file__).parent / "fixtures/preflop_server_state.json").read_text())
        state.update(phase="RIVER", community_cards=[
            {"rank": r, "suit": ("hearts", "diamonds", "clubs", "spades")[s]} for r, s in self.board])
        state["players"][0]["hole_cards"] = self.hole
        ranges = {"opponent-1": {combo("KS KH"): 1}, "opponent-2": {combo("8S 8H"): 1}}
        with redirect_stdout(io.StringIO()):
            action = poker_ai.choose_action(state, "hero", opponent_ranges=ranges)
        self.assertEqual(action, "call")
        # Even if a log reveals different opponent cards, range evaluation uses
        # only supplied priors, public board and hero's own cards.
        for player in state["players"][1:]:
            player["hole_cards"] = [{"rank": 14, "suit": "spades"}] * 2
        with redirect_stdout(io.StringIO()):
            self.assertEqual(poker_ai.choose_action(state, "hero", opponent_ranges=ranges), action)

    def test_strategy_falls_back_safely_on_invalid_ranges_or_timeout(self):
        state = json.loads((Path(__file__).parent / "fixtures/postflop_server_states.json").read_text())["flop"]
        for error in (ValueError("empty legal range"), TimeoutError("evaluation timeout")):
            with patch.object(poker_ai, "evaluate_postflop", side_effect=error):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(poker_ai.choose_action(state, "hero"), "check")
                    state["current_bet"] = 20
                    self.assertEqual(poker_ai.choose_action(state, "hero"), "fold")
                    state["current_bet"] = 0


if __name__ == "__main__":
    unittest.main()
