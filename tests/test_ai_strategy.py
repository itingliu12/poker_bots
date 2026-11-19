import unittest
from types import SimpleNamespace
from unittest.mock import patch

from feature.ai_strategy.strategy import (
    choose_action,
    decide,
    decide_flop,
    decide_preflop,
    decide_river,
    decide_turn,
    get_stage,
    make_decision,
)


def state(*, community=None, hole=None, bet=0, opponent_bet=0, pot=100, stack=1000):
    return {
        "players": [
            {
                "id": "hero",
                "bet": bet,
                "stack": stack,
                "folded": False,
                "hole_cards": hole or [
                    {"rank": 14, "suit": "spades"},
                    {"rank": 13, "suit": "spades"},
                ],
            },
            {
                "id": "villain",
                "bet": opponent_bet,
                "stack": 1000,
                "folded": False,
                "hole_cards": [{"rank": "?", "suit": "?"}] * 2,
            },
        ],
        "current_bet": opponent_bet,
        "minimum_raise": 20,
        "big_blind": 10,
        "pot": pot,
        "community_cards": community or [],
    }


class AIStrategyTests(unittest.TestCase):
    def test_stage_is_derived_from_public_board_size(self):
        for stage, board in (
            ("preflop", []),
            ("flop", [{"rank": 14, "suit": "hearts"}] * 3),
            ("turn", [{"rank": 14, "suit": "hearts"}] * 4),
            ("river", [{"rank": 14, "suit": "hearts"}] * 5),
        ):
            with self.subTest(stage=stage):
                self.assertEqual(get_stage(state(community=board)), stage)

    def test_make_decision_dispatches_to_stage_handlers(self):
        community = [
            {"rank": 14, "suit": "hearts"},
            {"rank": 13, "suit": "clubs"},
            {"rank": 2, "suit": "diamonds"},
        ]
        table = state(community=community)
        with patch(
            "feature.ai_strategy.strategy.decide_flop",
            return_value=("check", 0),
        ) as flop:
            self.assertEqual(make_decision(table, "hero"), ("check", 0))
            flop.assert_called_once()

        with patch(
            "feature.ai_strategy.strategy.decide_preflop",
            return_value=("fold", 0),
        ) as preflop:
            self.assertEqual(make_decision(state(), "hero"), ("fold", 0))
            preflop.assert_called_once()

    def test_action_and_decision_interfaces_agree(self):
        table = state()
        with patch(
            "feature.ai_strategy.strategy.strategy_handoff",
            return_value={
                "equity_vs_random": 0.55,
                "percentile_from_top": 0.2,
                "suggested_action": "check",
                "estimated_call_pot_odds": None,
            },
        ):
            self.assertEqual(choose_action(table, "hero"), "check")
            self.assertEqual(make_decision(table, "hero"), ("check", 0))
            self.assertEqual(decide(table, "hero"), ("check", 0))

    def test_preflop_strong_free_hand_can_raise(self):
        table = state(opponent_bet=10, bet=10, pot=30)
        with patch(
            "feature.ai_strategy.strategy.strategy_handoff",
            return_value={
                "equity_vs_random": 0.80,
                "percentile_from_top": 0.02,
                "suggested_action": "call",
                "estimated_call_pot_odds": 0.25,
            },
        ):
            action, target = make_decision(table, "hero")
        self.assertEqual(action, "raise")
        self.assertGreater(target, table["current_bet"])

    def test_preflop_short_call_folds_below_equity_threshold(self):
        table = state(opponent_bet=20, bet=10, pot=30)
        with patch(
            "feature.ai_strategy.strategy.strategy_handoff",
            return_value={
                "equity_vs_random": 0.20,
                "percentile_from_top": 0.75,
                "suggested_action": "fold",
                "estimated_call_pot_odds": 0.25,
            },
        ):
            self.assertEqual(make_decision(table, "hero"), ("fold", 0))

    def test_postflop_free_check(self):
        table = state(
            community=[
                {"rank": 14, "suit": "hearts"},
                {"rank": 13, "suit": "clubs"},
                {"rank": 2, "suit": "diamonds"},
            ],
            pot=40,
        )
        result = SimpleNamespace(
            to_strategy_payload=lambda: {"street": "flop", "showdown_equity": 0.40}
        )
        with patch("feature.ai_strategy.strategy.evaluate_postflop", return_value=result):
            self.assertEqual(make_decision(table, "hero"), ("check", 0))

    def test_turn_stage_uses_turn_policy(self):
        table = state(
            community=[
                {"rank": 14, "suit": "hearts"},
                {"rank": 13, "suit": "clubs"},
                {"rank": 2, "suit": "diamonds"},
                {"rank": 7, "suit": "spades"},
            ]
        )
        result = SimpleNamespace(
            to_strategy_payload=lambda: {"street": "turn", "showdown_equity": 0.69}
        )
        with patch("feature.ai_strategy.strategy.evaluate_postflop", return_value=result):
            self.assertEqual(decide_turn(table, "hero"), ("check", 0))

    def test_river_stage_uses_river_policy(self):
        table = state(
            community=[
                {"rank": 14, "suit": "hearts"},
                {"rank": 13, "suit": "clubs"},
                {"rank": 2, "suit": "diamonds"},
                {"rank": 7, "suit": "spades"},
                {"rank": 4, "suit": "clubs"},
            ]
        )
        result = SimpleNamespace(
            to_strategy_payload=lambda: {"street": "river", "showdown_equity": 0.71}
        )
        with patch("feature.ai_strategy.strategy.evaluate_postflop", return_value=result):
            self.assertEqual(decide_river(table, "hero"), ("check", 0))

    def test_postflop_calls_above_required_equity(self):
        table = state(
            opponent_bet=20,
            bet=0,
            pot=40,
            community=[
                {"rank": 14, "suit": "hearts"},
                {"rank": 13, "suit": "clubs"},
                {"rank": 2, "suit": "diamonds"},
            ],
        )
        result = SimpleNamespace(
            to_strategy_payload=lambda: {"street": "flop", "showdown_equity": 0.60}
        )
        with patch("feature.ai_strategy.strategy.evaluate_postflop", return_value=result):
            self.assertEqual(make_decision(table, "hero"), ("call", 0))

    def test_no_opponents_returns_free_safe_action(self):
        table = state()
        table["players"][1]["folded"] = True
        self.assertEqual(make_decision(table, "hero"), ("check", 0))

if __name__ == "__main__":
    unittest.main()
