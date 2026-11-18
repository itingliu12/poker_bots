# test_hand_range_inference.py
"""
    python -m unittest feature.opponent_model.hand_range_inference.tests.test_hand_range_inference -v
"""

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from feature.opponent_model.hand_range_inference.common import features
from feature.opponent_model.hand_range_inference.common.data import (
    build_examples,
    find_run_dirs,
    load_rows,
    select_runs,
    split_runs,
)
from feature.opponent_model.hand_range_inference.neural_network.model import ActionModel, load_checkpoint, save_checkpoint
from feature.opponent_model.hand_range_inference.bayesian.tracker import (
    ActionEvent,
    HandRangeTracker,
    ModelLikelihood,
    RangeTracker,
)
from feature.opponent_model.hand_range_inference.neural_network.train import main as train_main
from feature.opponent_model.hand_range_inference.neural_network.train import parse_run_list


def event(seq, action="raise", board=(), street="PREFLOP", player="p"):
    return ActionEvent(hand_number=1, seq=seq, street=street, action=action, to_call=20,
                       pot_before=30, stack_before=1000, players_left=3, big_blind=20,
                       board=tuple(board), player=player)


def raise_likelihood(holdings, groups, board, ev):
    """Stub model: raise likelihood 0.30 for the first candidate, 0.05 for the second."""
    return torch.tensor([0.30, 0.05], dtype=torch.float64)[: len(holdings)]


class BayesUpdate(unittest.TestCase):
    def test_two_candidates_after_a_raise(self):
        t = RangeTracker(raise_likelihood, holdings=[("AS", "AH"), ("7C", "2D")])
        self.assertEqual(t.group_probabilities()[1], 0.5)
        t.observe(event(0))
        probs = t.group_probabilities()
        self.assertAlmostEqual(probs[1], 6 / 7)   # AA is group 1
        self.assertAlmostEqual(probs[10], 1 / 7)  # 72o is group 10

    def test_group_probabilities_sum_to_one_with_zeros(self):
        t = RangeTracker(raise_likelihood, holdings=[("AS", "AH"), ("7C", "2D")])
        t.observe(event(0))
        probs = t.group_probabilities()
        self.assertEqual(sorted(probs), list(range(1, 11)))
        self.assertEqual(probs[5], 0.0)
        self.assertAlmostEqual(sum(probs.values()), 1.0)

    def test_new_board_card_removes_incompatible_holdings(self):
        ones = lambda h, g, b, e: torch.ones(len(h), dtype=torch.float64)
        t = RangeTracker(ones, holdings=[("AS", "AH"), ("KC", "KD"), ("7C", "2D")])
        t.observe(event(0))
        t.observe(event(1, board=["AS", "9H", "3D"], street="FLOP"))
        self.assertEqual(len(t.holdings), 2)
        self.assertNotIn(("AS", "AH"), [tuple(features.card_label(c) for c in h) for h in t.holdings])
        self.assertAlmostEqual(sum(t.group_probabilities().values()), 1.0)
        self.assertAlmostEqual(t.weights[0].item(), 0.5)

    def test_known_cards_and_board_are_excluded_from_the_full_range(self):
        ones = lambda h, g, b, e: torch.ones(len(h), dtype=torch.float64)
        t = RangeTracker(ones, known_cards=["AS", "KD"], board=["2C", "3C", "4C"])
        self.assertEqual(len(t.holdings), 47 * 46 // 2)
        self.assertAlmostEqual(sum(t.group_probabilities().values()), 1.0)

    def test_duplicate_action_does_not_update_twice(self):
        calls = []

        def counting(h, g, b, e):
            calls.append(e.seq)
            return raise_likelihood(h, g, b, e)

        t = RangeTracker(counting, holdings=[("AS", "AH"), ("7C", "2D")])
        self.assertTrue(t.observe(event(0)))
        self.assertFalse(t.observe(event(0)))
        self.assertEqual(calls, [0])
        self.assertAlmostEqual(t.group_probabilities()[1], 6 / 7)

    def test_out_of_order_action_is_rejected(self):
        t = RangeTracker(raise_likelihood, holdings=[("AS", "AH"), ("7C", "2D")])
        t.observe(event(3))
        with self.assertRaises(ValueError):
            t.observe(event(1))

    def test_one_range_per_player(self):
        h = HandRangeTracker(raise_likelihood)
        h.ranges["a"] = RangeTracker(raise_likelihood, holdings=[("AS", "AH"), ("7C", "2D")])
        h.ranges["b"] = RangeTracker(raise_likelihood, holdings=[("AS", "AH"), ("7C", "2D")])
        h.observe(event(0, player="a"))
        self.assertAlmostEqual(h.group_probabilities("a")[1], 6 / 7)
        self.assertAlmostEqual(h.group_probabilities("b")[1], 0.5)


class Features(unittest.TestCase):
    def test_groups_and_categories(self):
        card = features.parse_card
        self.assertEqual(features.holding_group((card("AS"), card("AH"))), 0)
        self.assertEqual(features.holding_group((card("7C"), card("2D"))), 9)
        self.assertEqual(features.parse_card("10D"), (10, 1))
        aa = (card("AS"), card("AH"))
        self.assertEqual(features.CATEGORIES[features.hand_category(aa, [])], "preflop")
        board = [card(c) for c in ("2C", "7D", "9H")]
        self.assertEqual(features.CATEGORIES[features.hand_category(aa, board)], "pair")

    def test_legal_mask(self):
        self.assertEqual(features.legal_mask(0, 500), [False, True, False, True])
        self.assertEqual(features.legal_mask(20, 500), [True, False, True, True])
        self.assertEqual(features.legal_mask(20, 20), [True, False, True, False])  # call is all-in

    def test_zero_pot_is_safe(self):
        t = lambda v: torch.tensor([float(v)])
        s = features.state_scalars(t(3), t(0), t(0), t(1000), t(20))
        self.assertTrue(torch.isfinite(s).all())
        self.assertEqual(s[0, 1].item(), 0.0)


HEADER = ["hand_number", "hole_cards", "hand_group", "seq", "street", "action", "to_call",
          "pot_before", "stack_before", "board", "players_left", "inferred", "big_blind"]


def write_run(root, name, hands):
    """A run folder: kpis.csv plus one player CSV. hands: [(hole, hand_group, [(street, action, to_call)])]."""
    run = Path(root) / name
    run.mkdir()
    (run / "kpis.csv").write_text("player\nbot\n")
    with open(run / "bot.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for n, (hole, group, acts) in enumerate(hands, 1):
            for seq, (street, action, to_call) in enumerate(acts):
                w.writerow([n, hole, group, seq, street, action, to_call, 30, 1000, "", 3, False, 20])
        w.writerow([99, "", "", 0, "PREFLOP", "call", 20, 30, 1000, "", 3, False, 20])   # no hole cards
        w.writerow([1, "AS AH", 1, 50, "PREFLOP", "call", 20, 30, 1000, "", 3, True, 20])  # inferred
    return run


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        hands = [
            ("AS AH", 1, [("PREFLOP", "raise", 20), ("PREFLOP", "raise", 0)]),
            ("7C 2D", 10, [("PREFLOP", "call", 20), ("PREFLOP", "check", 0)]),
        ] * 3
        self.runs = [write_run(self.tmp.name, f"run{i}", hands) for i in range(3)]

    def test_rows_are_filtered_and_kpis_is_never_read(self):
        rows = load_rows(self.runs[0])
        self.assertEqual(len(rows), 14)  # 6 hands x 2 actions + 2 extra rows; kpis.csv not read
        ex, report = build_examples(rows)
        self.assertEqual(report["dropped"], {"no_hole_cards": 1, "inferred": 1})
        self.assertEqual(report["hand_group_mismatch"], 0)
        self.assertEqual(len(ex), 12)
        self.assertEqual(ex.counts(), {"fold": 0, "check": 3, "call": 3, "raise": 6})

    def test_split_holds_out_whole_runs_only_when_enough(self):
        self.assertEqual(split_runs(["a", "b"]), (["a", "b"], []))
        train, val = split_runs(["a", "b", "c", "d", "e"], 0.2)
        self.assertEqual((len(train), len(val)), (4, 1))

    def test_select_runs_by_name(self):
        runs = ["a", "b", "c", "d"]
        self.assertEqual(select_runs(runs, ["c", "a"]), (["a", "c"], ["b", "d"]))
        self.assertEqual(select_runs(runs, ["a"], ["d"]), (["a"], ["d"]))
        self.assertEqual(select_runs(runs, runs), (runs, []))
        with self.assertRaises(ValueError):
            select_runs(runs, ["z"])
        with self.assertRaises(ValueError):
            select_runs(runs, ["a"], ["a"])

    def test_train_runs_option_sets_the_split(self):
        out = Path(self.tmp.name) / "m.pt"
        self.assertEqual(parse_run_list(["[a,", "b]"]), ["a", "b"])
        self.assertEqual(parse_run_list(["a", "b"]), ["a", "b"])
        train_main([self.tmp.name, "--out", str(out), "--epochs", "2", "--train-runs", "[run0, run2]"])
        meta = load_checkpoint(out)[1]["meta"]
        self.assertEqual((meta["train_runs"], meta["val_runs"]), (["run0", "run2"], ["run1"]))

    def test_train_save_load_and_track(self):
        out = Path(self.tmp.name) / "m.pt"
        train_main([self.tmp.name, "--out", str(out), "--epochs", "5"])
        model, ckpt = load_checkpoint(out)
        self.assertEqual(ckpt["meta"]["train_counts"][0], 0)  # fold never seen
        like = ModelLikelihood(model, ckpt["meta"]["train_counts"])
        t = RangeTracker(like)
        self.assertTrue(t.observe(event(0, action="raise")))
        self.assertAlmostEqual(sum(t.group_probabilities().values()), 1.0, places=9)
        before = t.group_probabilities()
        t.observe(event(1, action="fold"))  # unseen class: leaves the range unchanged
        for g, p in t.group_probabilities().items():
            self.assertAlmostEqual(p, before[g], places=12)

    def test_find_run_dirs_accepts_run_or_parent(self):
        self.assertEqual(len(find_run_dirs([self.tmp.name])), 3)
        self.assertEqual(find_run_dirs([self.runs[0]]), [self.runs[0]])

    def test_checkpoint_roundtrip_preserves_outputs(self):
        m = ActionModel()
        path = Path(self.tmp.name) / "c.pt"
        save_checkpoint(path, m)
        m2, _ = load_checkpoint(path)
        x = torch.randn(4, features.INPUT_DIM)
        self.assertTrue(torch.allclose(m(x), m2(x)))


if __name__ == "__main__":
    unittest.main()
