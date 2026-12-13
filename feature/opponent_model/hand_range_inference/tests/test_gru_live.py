# test_gru_live.py
"""
The fine-tuned GRUs in the live path: the bot must get the same kinds of output
it got from the Bayesian tracker.

    python -m unittest feature.opponent_model.hand_range_inference.tests.test_gru_live -v
"""

import os
import unittest
from unittest import mock

import torch

from feature.opponent_model.hand_range_inference.bayesian.tracker import ActionEvent
from feature.opponent_model.hand_range_inference.common.features import holding_group, parse_card
from feature.opponent_model.hand_range_inference.deploy.gru_live import GRUHandRanges, GRUModel, GRUPlayerRange
from feature.opponent_model.hand_range_inference.deploy.live import (
    AUTO_MIN_HANDS,
    GRU_CHECKPOINT,
    GRU_KPI_CHECKPOINT,
    LiveRangeTracker,
)
from feature.opponent_model.hand_range_inference.gru.model import GRURangeTracker
from feature.opponent_model.hand_range_inference.tests.test_deploy import state


def live_default(inputs="auto"):
    with mock.patch.dict(os.environ, {"RANGE_MODEL_INPUTS": inputs}):
        os.environ.pop("RANGE_MODEL_PATH", None)
        os.environ.pop("RANGE_MODEL_ARCH", None)
        return LiveRangeTracker("us")


def play_raise(live, hand, board=(), phase="PREFLOP"):
    """Hand `hand`: a posts, then raises; b is the big blind."""
    deal = state(hand, {"type": "deal", "dealer": "us", "small_blind": "a", "big_blind": "b"},
                 {"a": 10, "b": 20, "us": 0}, phase=phase, board=board)
    deal["current_turn"] = "a"
    raised = state(hand, {"type": "raise", "player": "a", "amount": 50, "target": 60},
                   {"a": 60, "b": 20, "us": 0}, pot=80, phase=phase, board=board)
    raised["current_turn"] = "b"
    live.update(deal)
    return live.update(raised)


class DefaultModels(unittest.TestCase):
    def test_default_is_the_fine_tuned_gru_pair_with_auto(self):
        live = live_default()
        self.assertTrue(live.enabled)
        self.assertEqual(live.inputs, "auto")
        self.assertIsInstance(live.base, GRUModel)
        self.assertFalse(live.base.uses_kpis)
        self.assertIsInstance(live.kpis.likelihood, GRUModel)
        self.assertTrue(live.kpis.likelihood.uses_kpis)
        self.assertTrue(GRU_CHECKPOINT.name.endswith("range_gru_mix25.pt"))
        self.assertTrue(GRU_KPI_CHECKPOINT.name.endswith("range_gru_kpis_mix25.pt"))

    def test_mlp_arch_is_still_available(self):
        with mock.patch.dict(os.environ, {"RANGE_MODEL_ARCH": "mlp", "RANGE_MODEL_INPUTS": "auto"}):
            os.environ.pop("RANGE_MODEL_PATH", None)
            live = LiveRangeTracker("us")
        self.assertEqual(live.inputs, "auto")
        self.assertNotIsInstance(live.base, GRUModel)

    def test_a_bad_arch_disables_instead_of_crashing(self):
        with mock.patch.dict(os.environ, {"RANGE_MODEL_ARCH": "nope"}):
            self.assertFalse(LiveRangeTracker("us").enabled)

    def test_checkpoint_path_loads_a_gru(self):
        live = LiveRangeTracker("us", checkpoint=str(GRU_KPI_CHECKPOINT))
        self.assertEqual(live.inputs, "kpis")
        self.assertIsInstance(live.kpis.likelihood, GRUModel)


class Outputs(unittest.TestCase):
    """What the bot reads: probabilities(), weighted_ranges(), update()'s return."""

    def setUp(self):
        self.live = live_default()
        self.out = play_raise(self.live, 1)

    def test_update_returns_ten_probabilities_for_the_actor(self):
        self.assertEqual(set(self.out), {"a"})
        self.assertEqual(sorted(self.out["a"]), list(range(1, 11)))
        self.assertAlmostEqual(sum(self.out["a"].values()), 1.0, places=6)
        self.assertEqual(self.live.probabilities(), self.out)

    def test_probabilities_are_the_gru_output(self):
        raw = GRURangeTracker(self.live.base.model)
        raw.observe(ActionEvent(1, 1, "PREFLOP", "raise", 10, 30, 990, 3, 20, (), "a"))
        for g in range(1, 11):
            self.assertAlmostEqual(self.out["a"][g], raw.group_probabilities()[g], places=6)

    def test_weighted_ranges_have_the_bayesian_trackers_format(self):
        w = self.live.weighted_ranges()["a"]
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        ours = {parse_card("AS"), parse_card("AH")}
        self.assertEqual(len(w), 50 * 49 // 2)  # every holding without our two aces
        for holding in w:
            self.assertEqual(holding, tuple(sorted(holding)))
            self.assertFalse(set(holding) & ours)
        by_group = {g: 0.0 for g in range(1, 11)}
        for holding, weight in w.items():
            by_group[holding_group(holding) + 1] += weight
        for g in range(1, 11):
            self.assertAlmostEqual(by_group[g], self.out["a"][g], places=6)

    def test_board_cards_leave_every_range(self):
        live = live_default()
        play_raise(live, 1)
        live.update(state(1, {"type": "check", "player": "b"}, {"a": 60, "b": 60, "us": 0},
                          pot=120, phase="FLOP", board=("KD", "7C", "2S")))
        board = {parse_card(c) for c in ("KD", "7C", "2S")}
        for holding in live.weighted_ranges()["a"]:
            self.assertFalse(set(holding) & board)
        self.assertAlmostEqual(sum(live.probabilities()["a"].values()), 1.0, places=6)

    def test_range_margin_still_works(self):
        from j_poker_bot.opponent_model import range_margin
        margin = range_margin(self.out["a"])
        self.assertTrue(-0.05 <= margin <= 0.10)


class HybridShape(unittest.TestCase):
    """weighted_ranges: GRU group totals, split inside each group by the MLP's Bayesian weights."""

    OURS = ("2D", "3C")
    FLOP = ("KH", "7C", "2S")
    EVENTS = [ActionEvent(1, 1, "PREFLOP", "call", 20, 30, 990, 3, 20, (), "a"),
              ActionEvent(1, 4, "FLOP", "raise", 0, 60, 970, 2, 20, FLOP, "a")]

    def ranges(self, shape):
        with mock.patch.dict(os.environ, {"RANGE_MODEL_SHAPE": shape}):
            gru, _ = GRUModel.from_checkpoint(GRU_CHECKPOINT)
        r = GRUPlayerRange(gru, self.OURS)
        for e in self.EVENTS:
            r.observe(e)
        return r

    @staticmethod
    def weight(r, a, b):
        return next(w for h, w in zip(r.holdings, r.weights.tolist()) if set(h) == {parse_card(a), parse_card(b)})

    def test_default_is_the_hybrid(self):
        os.environ.pop("RANGE_MODEL_SHAPE", None)
        gru, _ = GRUModel.from_checkpoint(GRU_CHECKPOINT)
        self.assertIsNotNone(gru.shape)

    def test_group_totals_stay_the_grus(self):
        hybrid, even = self.ranges("bayes"), self.ranges("even")
        self.assertAlmostEqual(sum(hybrid.weights.tolist()), 1.0, places=9)
        for g in range(1, 11):
            self.assertAlmostEqual(hybrid.group_probabilities()[g], even.group_probabilities()[g], places=9)

    def test_holdings_that_hit_the_board_weigh_more_after_a_flop_bet(self):
        hybrid, even = self.ranges("bayes"), self.ranges("even")
        # both in group 2 (offsuit broadways): K-T paired the king, A-Q missed
        self.assertEqual(holding_group((parse_card("10H"), parse_card("KD"))),
                         holding_group((parse_card("QC"), parse_card("AS"))))
        self.assertGreater(self.weight(hybrid, "10H", "KD"), 2 * self.weight(hybrid, "QC", "AS"))
        self.assertAlmostEqual(self.weight(even, "10H", "KD"), self.weight(even, "QC", "AS"), places=12)

    def test_even_shape_and_bad_shape(self):
        with mock.patch.dict(os.environ, {"RANGE_MODEL_SHAPE": "even"}):
            self.assertIsNone(GRUModel.from_checkpoint(GRU_CHECKPOINT)[0].shape)
        with mock.patch.dict(os.environ, {"RANGE_MODEL_SHAPE": "nope"}):
            self.assertRaises(ValueError, GRUModel.from_checkpoint, GRU_CHECKPOINT)

    def test_board_pruning_keeps_shape_aligned(self):
        r = self.ranges("bayes")
        r.set_board(self.FLOP + ("9D",))
        self.assertEqual(len(r._shape), len(r.holdings))
        self.assertFalse(any(parse_card("9D") in h for h in r.holdings))
        self.assertAlmostEqual(sum(r.weights.tolist()), 1.0, places=9)


def play_heads_up(live, hand):
    """Hand `hand`, heads-up: a posts the small blind and raises."""
    deal = state(hand, {"type": "deal", "dealer": "us", "small_blind": "a", "big_blind": "us"}, {"a": 10, "us": 20})
    deal["current_turn"] = "a"
    raised = state(hand, {"type": "raise", "player": "a", "amount": 50, "target": 60}, {"a": 60, "us": 20}, pot=80)
    raised["current_turn"] = "us"
    live.update(deal)
    return live.update(raised)


class Auto(unittest.TestCase):
    def test_auto_switches_to_the_kpi_gru_after_more_than_20_hands(self):
        live = live_default()
        for n in range(1, AUTO_MIN_HANDS + 3):
            play_heads_up(live, n)
            # the model for hand n is chosen at its start, from hands 1..n-1
            self.assertEqual(live.active, "kpis" if n - 1 > AUTO_MIN_HANDS else "base")
        self.assertEqual(live.active, "kpis")
        self.assertIsInstance(live._ranges, GRUHandRanges)
        kpis = live.kpis.vector("a")
        self.assertEqual(len(kpis), 5)
        self.assertAlmostEqual(kpis[1], 1.0)  # pfr: a raised preflop every hand

    def test_kpi_gru_gets_zeros_for_a_player_without_history(self):
        gru, _ = GRUModel.from_checkpoint(GRU_KPI_CHECKPOINT)
        self.assertEqual(gru.kpis_for(7, "newcomer"), [0.0] * 5)


if __name__ == "__main__":
    unittest.main()
