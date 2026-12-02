"""Exercise the benchmark's real server import and exported chip accounting."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import unittest

from scripts.benchmark_hand_evaluation import benchmark


class HandEvaluationBenchmark(unittest.TestCase):
    def test_server_package_import_and_chip_accounting(self):
        server = Path(__file__).resolve().parents[1] / "ai-poker-server"
        if not (server / "app/engine.py").exists():
            self.skipTest("Local poker server not available")
        with redirect_stdout(io.StringIO()):
            report = benchmark(2, 3, 42, server, "off")
        self.assertEqual(report["hands"], 2)
        self.assertEqual(report["rejected_actions"], 0)
        self.assertTrue(report["csv_net_matches_engine"])
        self.assertGreater(report["hero_decisions"], 0)
