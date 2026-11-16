"""Offline integration tests: no sockets, gameplay logs, or live actions."""
import copy
import io
import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from types import SimpleNamespace

from j_poker_bot import poker_ai


class PreflopStrategyTests(unittest.TestCase):
    def setUp(self):
        # Captured from PokerEngine.snapshot('hero') after a deterministic deal.
        # Only hero's cards are visible; opponent hands remain server placeholders.
        self.state = json.loads((Path(__file__).parent / "fixtures/preflop_server_state.json").read_text())

    def choose(self, state=None, stats=None):
        with redirect_stdout(io.StringIO()):
            return poker_ai.choose_action(state or self.state, "hero", stats)

    def test_real_server_fixture_handoff(self):
        before = copy.deepcopy(self.state)
        with patch.object(poker_ai, "strategy_handoff", wraps=poker_ai.strategy_handoff) as handoff:
            action = self.choose()
        # Q9 suited versus two random hands does not clear 40% pot odds + 5%.
        self.assertEqual(action, "fold")
        kwargs = handoff.call_args.kwargs
        self.assertEqual(kwargs["num_opponents"], 2)
        self.assertEqual(kwargs["amount_to_call"], 20)
        self.assertEqual(kwargs["pot_before_call"], 30)
        self.assertEqual(kwargs["legal_actions"], ("fold", "call"))
        self.assertEqual(self.state, before)

    def test_counts_all_in_even_disconnected_but_not_folded_or_undealt(self):
        opponent = self.state["players"][1]
        opponent.update(stack=0, connected=False, all_in=True)
        for identity, folded, hole in [("folded", True, [{"rank": "?", "suit": "?"}] * 2),
                                      ("undealt", False, [])]:
            extra = copy.deepcopy(self.state["players"][2])
            extra.update(id=identity, folded=folded, hole_cards=hole)
            self.state["players"].append(extra)
        with patch.object(poker_ai, "strategy_handoff", wraps=poker_ai.strategy_handoff) as handoff:
            self.choose()
        self.assertEqual(handoff.call_args.kwargs["num_opponents"], 2)

    def test_authoritative_bet_and_stack_capped_call(self):
        # A short blind can leave current_bet above every visible player's bet.
        self.state["current_bet"] = 100
        self.state["players"][0].update(stack=15, bet=10)
        with patch.object(poker_ai, "strategy_handoff", wraps=poker_ai.strategy_handoff) as handoff:
            action = self.choose()
        self.assertEqual(handoff.call_args.kwargs["amount_to_call"], 15)
        self.assertEqual(action, "call")

    def test_free_check_and_expensive_fold(self):
        self.state["players"][0]["bet"] = self.state["current_bet"]
        self.assertEqual(self.choose(), "check")
        self.state["players"][0].update(bet=0, hole_cards=[
            {"rank": 7, "suit": "hearts"}, {"rank": 2, "suit": "clubs"}])
        self.state.update(current_bet=900, pot=1)
        self.assertEqual(self.choose(), "fold")

    def test_existing_stats_affect_margin_not_equity(self):
        stats = {"opponent-2": {"hands_dealt": 20, "vpip": .1, "pfr": .1, "aggression_factor": 1}}
        with patch.object(poker_ai, "strategy_handoff", wraps=poker_ai.strategy_handoff) as handoff:
            self.choose(stats=stats)
        self.assertAlmostEqual(handoff.call_args.kwargs["equity_safety_margin"], .1)

    def test_evaluator_cannot_enable_unsupported_raise(self):
        with patch.object(poker_ai, "strategy_handoff", return_value={
            "suggested_action": "raise", "equity_vs_random": .9,
            "estimated_call_pot_odds": .4, "hand_key": "AA", "equity_rank": 1,
        }):
            self.assertEqual(self.choose(), "fold")

    def test_missing_table_or_invalid_input_has_safe_fallback(self):
        for error in (FileNotFoundError("missing table"), ValueError("invalid cards")):
            with patch.object(poker_ai, "strategy_handoff", side_effect=error):
                self.assertEqual(self.choose(), "fold")
                free = copy.deepcopy(self.state)
                free["players"][0]["bet"] = free["current_bet"]
                self.assertEqual(self.choose(free), "check")

    def test_more_than_nine_opponents_not_silently_clamped(self):
        for number in range(8):
            opponent = copy.deepcopy(self.state["players"][1])
            opponent["id"] = f"extra-{number}"
            self.state["players"].append(opponent)
        self.assertEqual(self.choose(), "fold")

    def test_no_opponents_does_not_call_evaluator(self):
        for player in self.state["players"][1:]:
            player["folded"] = True
        with patch.object(poker_ai, "strategy_handoff") as handoff:
            self.assertEqual(self.choose(), "fold")
            handoff.assert_not_called()

    def test_postflop_uses_shared_evaluator(self):
        self.state.update(phase="FLOP", community_cards=[
            {"rank": 2, "suit": "hearts"}, {"rank": 5, "suit": "clubs"},
            {"rank": 9, "suit": "diamonds"}])
        result = SimpleNamespace(to_strategy_payload=lambda: {
            "showdown_equity": .8, "method": "monte_carlo", "samples": 500})
        with patch.object(poker_ai, "evaluate_postflop", return_value=result) as evaluator:
            with patch.object(poker_ai, "strategy_handoff") as handoff:
                self.assertEqual(self.choose(), "call")
                handoff.assert_not_called()
        self.assertEqual(evaluator.call_args.kwargs["num_opponents"], 2)
        self.assertEqual(evaluator.call_args.kwargs["samples"], 500)


if __name__ == "__main__":
    unittest.main()
