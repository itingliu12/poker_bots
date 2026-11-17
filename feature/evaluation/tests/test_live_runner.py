"""live_runner parts that do not need a running server.

    python -m unittest feature.evaluation.tests.test_live_runner
"""

import asyncio
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from feature.evaluation.collect_statistics import load_experiment
from feature.evaluation.experiment_config import ExperimentConfig
from feature.evaluation.live_runner import run_session, turn_key, with_betting_fields

STATE = {
    "hand_number": 3, "phase": "FLOP", "pot": 60, "current_turn": "a", "big_blind": 20,
    "players": [
        {"id": "a", "bet": 0, "stack": 970, "folded": False},
        {"id": "b", "bet": 40, "stack": 930, "folded": False},
    ],
}


class Helpers(unittest.TestCase):
    def test_fills_missing_betting_fields(self):
        s = with_betting_fields(STATE)
        self.assertEqual(s["current_bet"], 40)
        self.assertEqual(s["minimum_raise"], 20)
        self.assertNotIn("current_bet", STATE)  # input left unchanged

    def test_keeps_server_values(self):
        s = with_betting_fields({**STATE, "current_bet": 40, "minimum_raise": 60})
        self.assertEqual(s["minimum_raise"], 60)

    def test_repeated_broadcast_is_same_turn(self):
        again = {**STATE, "last_action": {"type": "whatever"}}
        self.assertEqual(turn_key(STATE), turn_key(again))
        moved = {**STATE, "pot": 100}
        self.assertNotEqual(turn_key(STATE), turn_key(moved))


class NoServer(unittest.TestCase):
    def test_unreachable_server_is_recorded_not_raised(self):
        cfg = ExperimentConfig.from_dict({
            "experiment_id": "live_t", "hands_per_game": 2,
            "seats": [{"strategy": "call_station"}, {"strategy": "random"}],
        })
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "live_t"
            with contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(run_session(cfg, "ws://127.0.0.1:9/ws", [], out))
            hands, decisions, games = load_experiment(out)
            self.assertEqual(list(games["status"]), ["error"])
            self.assertTrue(hands.empty and decisions.empty)
            self.assertEqual(len(list((out / "raw_logs").glob("raw_log_live_*.csv"))), 1)


if __name__ == "__main__":
    unittest.main()
