"""Statistics and CSV handling, on small synthetic data worked out by hand.

    python -m unittest feature.evaluation.tests.test_collect_statistics
"""

import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from feature.evaluation.collect_statistics import (
    HAND_FIELDS,
    append_rows,
    game_results,
    load_csv,
    paired_comparison,
    ratio_ci95,
    seed_key,
    summarize,
    t_critical_95,
)


def hand(game, num, player, strategy, net, won=False, showdown=False, showdown_won=False):
    return {
        "experiment_id": "synthetic", "game_id": game, "seed": 1, "hand_number": num,
        "player": player, "strategy": strategy, "seat": 0, "start_stack": 1000,
        "end_stack": 1000 + net, "net": net, "big_blind": 20, "won": won,
        "showdown": showdown, "showdown_won": showdown_won, "ended_by": "showdown",
    }


# Game g1: A (strategy x) ends +30, B (y) +10, C (y) -40. A is the chip leader.
G1 = [
    hand("g1", 1, "A", "x", 40, won=True, showdown=True, showdown_won=True),
    hand("g1", 1, "B", "y", -20, showdown=True),
    hand("g1", 1, "C", "y", -20),
    hand("g1", 2, "A", "x", -10),
    hand("g1", 2, "B", "y", 30, won=True),
    hand("g1", 2, "C", "y", -20),
]
# Game g2: A and B tie on +20, so they share the game win.
G2 = [
    hand("g2", 1, "A", "x", 20, won=True),
    hand("g2", 1, "B", "y", 20, won=True),
    hand("g2", 1, "C", "y", -40),
]


class Summary(unittest.TestCase):
    def test_single_game_by_strategy(self):
        table = summarize(pd.DataFrame(G1)).set_index("strategy")
        x, y = table.loc["x"], table.loc["y"]
        self.assertEqual(x["hands"], 2)
        self.assertEqual(x["total_net"], 30)
        self.assertAlmostEqual(x["bb_per_100"], 75.0)  # (40-10)/20 / 2 hands * 100
        self.assertAlmostEqual(x["hand_win_rate"], 0.5)
        self.assertEqual(x["showdowns"], 1)
        self.assertAlmostEqual(x["showdown_win_rate"], 1.0)
        self.assertEqual(x["game_wins"], 1.0)
        self.assertEqual(y["hands"], 4)  # two seats x two hands
        self.assertEqual(y["total_net"], -30)
        self.assertAlmostEqual(y["bb_per_100"], -37.5)
        self.assertAlmostEqual(y["showdown_win_rate"], 0.0)
        self.assertEqual(y["game_wins"], 0.0)

    def test_by_player(self):
        table = summarize(pd.DataFrame(G1), by="player").set_index("player")
        self.assertEqual(table.loc["C", "total_net"], -40)
        self.assertTrue(math.isnan(table.loc["C", "showdown_win_rate"]))  # never at showdown

    def test_tied_game_win_is_shared(self):
        games = game_results(pd.DataFrame(G2)).set_index("strategy")
        self.assertAlmostEqual(games.loc["x", "game_win"], 0.5)
        self.assertAlmostEqual(games.loc["y", "game_win"], 0.5)

    def test_chips_are_conserved(self):
        games = game_results(pd.DataFrame(G1 + G2))
        self.assertEqual(games.groupby("game_id")["net"].sum().tolist(), [0, 0])

    def test_variability_over_games(self):
        table = summarize(pd.DataFrame(G1 + G2)).set_index("strategy")
        # x: game BB/100 of 75 (g1) and 100 (g2) -> sd = 25/sqrt(2)
        self.assertEqual(table.loc["x", "games"], 2)
        self.assertAlmostEqual(table.loc["x", "bb_per_100_sd"], 25 / math.sqrt(2))
        self.assertAlmostEqual(table.loc["x", "game_win_rate"], 0.75)

    def test_ratio_ci(self):
        # Equal game lengths: same as the CI of the per-game mean
        totals, counts = [1.0, 3.0, 2.0, 6.0], [10, 10, 10, 10]
        per_game = pd.Series(totals) / 10
        expected = t_critical_95(3) * per_game.std(ddof=1) / math.sqrt(4)
        self.assertAlmostEqual(ratio_ci95(totals, counts), expected)
        # Unequal lengths, worked by hand: R = 12/40 = 0.3, residuals
        # 1-1.5, 3-3, 2-3, 6-4.5 = (-0.5, 0, -1, 1.5), squares sum 3.5
        expected = t_critical_95(3) * math.sqrt(4 / 3 * 3.5) / 40
        self.assertAlmostEqual(ratio_ci95(totals, [5, 10, 10, 15]), expected)
        self.assertTrue(math.isnan(ratio_ci95([1.0], [10])))

    def test_seed_key_groups_rotations(self):
        self.assertEqual(list(seed_key(["s7-r0", "s7-r3", "s12-r1", "20261108_231619"])),
                         ["s7", "s7", "s12", "20261108_231619"])

    def test_decision_times(self):
        decisions = pd.DataFrame([
            {"strategy": "x", "player": "A", "action": "call", "decision_ms": 2.0, "valid": True},
            {"strategy": "x", "player": "A", "action": "raise", "decision_ms": 4.0, "valid": False},
        ])
        table = summarize(pd.DataFrame(G1), decisions).set_index("strategy")
        self.assertEqual(table.loc["x", "decisions"], 2)
        self.assertAlmostEqual(table.loc["x", "avg_decision_ms"], 3.0)
        self.assertEqual(table.loc["x", "invalid_actions"], 1)
        self.assertTrue(math.isnan(table.loc["y", "decisions"]))

    def test_empty(self):
        self.assertTrue(summarize(pd.DataFrame(columns=HAND_FIELDS)).empty)


class Paired(unittest.TestCase):
    def test_paired_difference(self):
        games = pd.DataFrame([
            {"game_id": g, "strategy": s, "bb_per_100": v}
            for g, b, c in [("g1", 0, 10), ("g2", 10, 30), ("g3", 20, 20)]
            for s, v in [("base", b), ("new", c)]
        ])
        r = paired_comparison(games, "base", "new")
        self.assertEqual(r["paired_games"], 3)
        self.assertAlmostEqual(r["mean_difference"], 10.0)
        self.assertAlmostEqual(r["sd_difference"], 10.0)
        half = 4.303 * 10 / math.sqrt(3)
        self.assertAlmostEqual(r["ci95_low"], 10 - half)
        self.assertAlmostEqual(r["ci95_high"], 10 + half)
        self.assertEqual(r["candidate_better_games"], 2)
        self.assertFalse(r["significant"])

    def test_unpaired_games_are_ignored(self):
        games = pd.DataFrame([
            {"game_id": "g1", "strategy": "base", "bb_per_100": 0},
            {"game_id": "g1", "strategy": "new", "bb_per_100": 5},
            {"game_id": "g2", "strategy": "new", "bb_per_100": 99},
        ])
        r = paired_comparison(games, "base", "new")
        self.assertEqual(r["paired_games"], 1)
        self.assertFalse(r["significant"])  # one pair cannot be significant

    def test_t_table(self):
        self.assertTrue(math.isnan(t_critical_95(0)))
        self.assertEqual(t_critical_95(1), 12.706)
        self.assertEqual(t_critical_95(35), 2.042)  # conservative: uses df=30
        self.assertEqual(t_critical_95(500), 1.980)


class Csv(unittest.TestCase):
    def test_append_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "hands.csv"
            append_rows(path, HAND_FIELDS, G1[:2])
            append_rows(path, HAND_FIELDS, G1[2:])
            lines = path.read_text().splitlines()
            self.assertEqual(lines[0], ",".join(HAND_FIELDS))
            self.assertEqual(len(lines), 1 + len(G1))  # header written once
            df = load_csv(path)
            self.assertEqual(df["won"].dtype, bool)
            self.assertEqual(df["net"].sum(), 0)

    def test_refuses_different_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hands.csv"
            path.write_text("a,b\n1,2\n")
            with self.assertRaises(ValueError):
                append_rows(path, HAND_FIELDS, G1)
            self.assertEqual(path.read_text(), "a,b\n1,2\n")  # untouched

    def test_missing_file_is_empty(self):
        df = load_csv(Path(tempfile.gettempdir()) / "does_not_exist_eval.csv", HAND_FIELDS)
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), HAND_FIELDS)


if __name__ == "__main__":
    unittest.main()
