"""analyze_logs on the real recordings in feature/opponent_model/raw_logs/.

    python -m unittest feature.evaluation.tests.test_analyze_logs
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from feature.evaluation.analyze_logs import analyze
from feature.evaluation.collect_statistics import load_experiment
from feature.opponent_model.record_raw_log import RAW_LOG_DIR

RAW_LOGS = sorted(RAW_LOG_DIR.glob("raw_log_*.csv"))


@unittest.skipUnless(RAW_LOGS, "no raw logs recorded")
class RealLogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        with contextlib.redirect_stdout(io.StringIO()):
            out = analyze(RAW_LOGS, "logs", cls._tmp.name)
        cls.hands, _, cls.games = load_experiment(out)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_chips_balance_in_every_hand(self):
        # Includes hands where an uncalled raise is returned to the raiser
        self.assertTrue((self.hands.groupby(["game_id", "hand_number"])["net"].sum() == 0).all())

    def test_end_stack_is_next_start_stack(self):
        h = self.hands.sort_values(["game_id", "player", "hand_number"])
        nxt = h.groupby(["game_id", "player"])["start_stack"].shift(-1)
        self.assertTrue(((nxt == h["end_stack"]) | nxt.isna()).all())

    def test_one_game_per_log(self):
        self.assertEqual(len(self.games), len(RAW_LOGS))

    def test_refuses_to_overwrite(self):
        with self.assertRaises(FileExistsError):
            analyze(RAW_LOGS, "logs", self._tmp.name)


if __name__ == "__main__":
    unittest.main()
