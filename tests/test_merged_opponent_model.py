"""Integration of main's neural tracker with our hand evaluator and strategy."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from feature.opponent_model.hand_range_inference.deploy.live import LiveRangeTracker
from feature.opponent_model.extract_game_log import build_action
from j_poker_bot.opponent_model import OpponentTracker
from j_poker_bot import poker_ai


class MergedModelTests(unittest.TestCase):
    def setUp(self):
        self.states = json.loads((Path(__file__).parent / "fixtures/range_model_states.json").read_text())

    def tracker(self, mode):
        tracker = OpponentTracker("hero", range_mode="off")
        tracker.ranges = LiveRangeTracker("hero", likelihood=lambda h, g, b, e: torch.ones(len(h), dtype=torch.float64))
        tracker.ranges.mode = mode
        return tracker

    def test_off_does_not_import_or_construct_predictor(self):
        with patch("j_poker_bot.opponent_model._load_range_tracker") as load:
            tracker = OpponentTracker("hero", range_mode="off")
            for state in self.states:
                tracker.record(state)
            load.assert_not_called()
        self.assertIsNone(tracker.equity_ranges())
        self.assertEqual(len(tracker._states), len(self.states))

    def test_new_predictor_is_enabled_by_default(self):
        predictor = SimpleNamespace(mode="on")
        with patch.dict(os.environ, {}, clear=True):
            with patch("j_poker_bot.opponent_model._load_range_tracker", return_value=predictor) as load:
                tracker = OpponentTracker("hero")
        load.assert_called_once_with("hero", "on", True)
        self.assertIs(tracker.ranges, predictor)

    def test_new_checkpoint_weights_reach_live_postflop_evaluator(self):
        tracker = OpponentTracker("hero", range_mode="on", log_ranges=False)
        reached = set()
        for state in self.states:
            tracker.record(state)
            if state["current_turn"] == "hero" and state["phase"] in ("FLOP", "TURN", "RIVER"):
                weights = tracker.equity_ranges()
                self.assertTrue(weights)
                with patch.object(poker_ai, "evaluate_postflop", wraps=poker_ai.evaluate_postflop) as evaluate:
                    with redirect_stdout(io.StringIO()):
                        action = poker_ai.choose_action(state, "hero", tracker.historical_stats(), opponent_ranges=weights)
                self.assertIn(action, ("check", "call", "fold"))
                self.assertTrue(all(value is not None for value in evaluate.call_args.kwargs["opponent_ranges"]))
                reached.add(state["phase"])
        self.assertEqual(reached, {"FLOP", "TURN", "RIVER"})

    def test_shadow_records_predictions_but_supplies_no_weights_or_margins(self):
        tracker = self.tracker("shadow")
        for state in self.states[:4]:
            tracker.record(state)
        self.assertGreater(tracker.ranges.updates, 0)
        self.assertIsNone(tracker.equity_ranges())
        stats = {"opponent-1": {"hands_dealt": 10}}
        self.assertEqual(tracker._with_range_margins(stats), stats)

    def test_on_converts_specific_hands_without_mutating_weights(self):
        tracker = self.tracker("on")
        for state in self.states[:4]:
            tracker.record(state)
        weights = tracker.equity_ranges()
        self.assertEqual(set(weights), {"opponent-1", "opponent-2"})
        for value in weights.values():
            self.assertAlmostEqual(sum(value.values()), 1)
            self.assertTrue(all(len(combo) == 2 for combo in value))
        weights["opponent-1"].clear()
        self.assertTrue(tracker.equity_ranges()["opponent-1"])

    def test_shipped_checkpoint_loads_and_runs(self):
        tracker = OpponentTracker("hero", range_mode="on", log_ranges=False)
        self.assertIsNotNone(tracker.ranges)
        for state in self.states[:4]:
            tracker.record(state)
        self.assertTrue(tracker.equity_ranges())

    def test_blockers_update_all_players_even_after_hero_closes_street(self):
        tracker = self.tracker("on")
        for state in self.states[:6]:
            tracker.record(state)
        board = {card["label"] for card in self.states[5]["community_cards"]}
        self.assertTrue(board)
        from feature.opponent_model.hand_range_inference.common.features import parse_card
        blocked = {parse_card(card) for card in board}
        for weights in tracker.equity_ranges().values():
            self.assertTrue(all(blocked.isdisjoint(combo) for combo in weights))

    def test_future_board_and_revealed_opponent_cards_do_not_enter_likelihood(self):
        contexts = []
        tracker = self.tracker("on")
        def likelihood(holdings, groups, board, event):
            contexts.append((event.street, tuple(board)))
            return torch.ones(len(holdings), dtype=torch.float64)
        tracker.ranges.likelihood = likelihood
        for state in self.states:
            tracker.record(state)
        self.assertTrue(contexts)
        self.assertTrue(all(len(board) == {"PREFLOP": 0, "FLOP": 3, "TURN": 4, "RIVER": 5}[street]
                            for street, board in contexts))
        first, second = self.tracker("on"), self.tracker("on")
        for state in self.states:
            changed = deepcopy(state)
            for player in changed["players"]:
                if player["id"] != "hero":
                    player["hole_cards"] = [{"rank": 14, "suit": "spades", "label": "AS"}] * 2
            first.record(state)
            second.record(changed)
            self.assertEqual(first.equity_ranges(), second.equity_ranges())

    def test_connection_change_does_not_replay_last_action(self):
        tracker = self.tracker("on")
        for state in self.states[:3]:
            tracker.record(state)
        updates = tracker.ranges.updates
        changed = deepcopy(self.states[2])
        changed["players"][0]["stack"] += 1
        tracker.record(changed)
        self.assertEqual(tracker.ranges.updates, updates)

    def test_action_log_uses_full_bring_in_for_short_blind(self):
        before, after = deepcopy(self.states[0]), deepcopy(self.states[1])
        before["current_bet"] = 100
        action = {"type": "call", "player": "hero", "amount": 100}
        self.assertEqual(build_action(before, after, action)["to_call"], 100)

    def test_preflop_margin_and_postflop_weights_are_not_double_counted(self):
        state = deepcopy(self.states[0])
        stats = {"opponent-2": {"hands_dealt": 0, "range_margin": .1}}
        with redirect_stdout(io.StringIO()):
            with patch.object(poker_ai, "strategy_handoff", wraps=poker_ai.strategy_handoff) as handoff:
                poker_ai.choose_action(state, "hero", stats)
            self.assertAlmostEqual(handoff.call_args.kwargs["equity_safety_margin"], .15)
            state.update(phase="FLOP", community_cards=self.states[5]["community_cards"])
            result = SimpleNamespace(to_strategy_payload=lambda: {
                "showdown_equity": .5, "method": "monte_carlo", "samples": 500})
            with patch.object(poker_ai, "evaluate_postflop", return_value=result):
                self.assertEqual(poker_ai.choose_action(state, "hero", stats), "call")


if __name__ == "__main__":
    unittest.main()
