# test_gru_action.py
"""
The action GRU: the neural network's inputs and output, with memory.

    python -m unittest feature.opponent_model.hand_range_inference.tests.test_gru_action -v
"""

import unittest

import torch

from feature.opponent_model.extract_player_stats import ACTIONS
from feature.opponent_model.hand_range_inference.bayesian.tracker import ActionEvent, event_from_row
from feature.opponent_model.hand_range_inference.common.data import build_examples, find_run_dirs, load_rows
from feature.opponent_model.hand_range_inference.common.features import INPUT_DIM, parse_card
from feature.opponent_model.hand_range_inference.finetune.train import (
    CLASS_LOG_DIR,
    Data,
    action_counts,
    concat,
    sequence_loss,
)
from feature.opponent_model.hand_range_inference.gru_action.model import (
    GRUActionLikelihood,
    GRUActionModel,
)
from feature.opponent_model.hand_range_inference.gru_action.sequences import PREV_DIM, build, previous_actions
from feature.opponent_model.hand_range_inference.neural_network.model import MASK_FILL
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import KPI_INPUT_DIM


class Model(unittest.TestCase):
    def test_same_inputs_and_outputs_as_the_neural_network(self):
        torch.manual_seed(0)
        for dim in (INPUT_DIM, KPI_INPUT_DIM):
            logits, h = GRUActionModel(dim)(torch.randn(3, 5, dim))
            self.assertEqual(logits.shape, (3, 5, len(ACTIONS)))
            self.assertEqual(h.shape, (1, 3, 32))

    def test_illegal_actions_are_masked(self):
        mask = torch.tensor([True, False, True, True]).expand(2, 4, 4)
        logits, _ = GRUActionModel()(torch.randn(2, 4, INPUT_DIM), mask)
        self.assertTrue((logits[..., 1] == MASK_FILL).all())


class Sequences(unittest.TestCase):
    def setUp(self):
        run = find_run_dirs([CLASS_LOG_DIR])[0]
        self.rows = load_rows(run)
        self.ex, _ = build_examples(self.rows)
        self.seqs = build(self.ex, self.ex.features())

    def test_every_mlp_row_is_one_step(self):
        self.assertEqual(int(self.seqs.steps().sum()), len(self.ex))
        self.assertEqual(self.seqs.counts(), self.ex.counts())
        steps = self.seqs.steps()
        self.assertTrue(torch.equal(torch.sort(self.seqs.x[steps].sum(1)).values,
                                    torch.sort(self.ex.features().sum(1)).values))

    def test_padding_has_no_legal_action(self):
        lengths = self.seqs.steps().sum(1)
        self.assertGreater(int(lengths.max()), int(lengths.min()))
        i = int(lengths.argmin())
        self.assertFalse(self.seqs.legal[i, int(lengths[i]):].any())

    def test_previous_action_inputs(self):
        seqs = build(self.ex, self.ex.features(), prev_action=True)
        self.assertEqual(seqs.x.shape[2], INPUT_DIM + PREV_DIM)
        prev, steps = seqs.x[..., INPUT_DIM:], seqs.steps()
        self.assertTrue(torch.equal(prev[steps].sum(1), torch.ones(int(steps.sum()))))  # one-hot on real steps
        self.assertFalse(prev[~steps].any())
        self.assertTrue((prev[:, 0, 0] == 1).all())  # 'none' at every first action
        j = int(steps.sum(1).argmax())
        for t in range(1, int(steps[j].sum())):
            self.assertEqual(int(prev[j, t].argmax()), 1 + int(seqs.y[j, t - 1]))
        y = torch.tensor([[2, 3, 0]])
        self.assertEqual(previous_actions(y, torch.tensor([[True, True, False]])).argmax(-1).tolist()[0][:2], [0, 3])

    def test_tracker_gives_the_true_holding_the_trained_models_probabilities(self):
        """Offline (training) and live (tracker) see the same inputs in the same order."""
        for prev_action in (False, True):
            with self.subTest(prev_action=prev_action):
                self._check_tracker(prev_action)

    def _check_tracker(self, prev_action):
        torch.manual_seed(0)
        seqs = build(self.ex, self.ex.features(), prev_action)
        lik = GRUActionLikelihood(GRUActionModel(seqs.x.shape[2]), prev_action=prev_action)
        key = max(seqs.keys, key=lambda k: int(seqs.steps()[seqs.keys.index(k)].sum()))
        j = seqs.keys.index(key)
        n = int(seqs.steps()[j].sum())
        with torch.no_grad():
            logits, _ = lik.model(seqs.x[j:j + 1, :n], seqs.legal[j:j + 1, :n])
        expected = torch.softmax(logits[0], 1)[torch.arange(n), seqs.y[j, :n]]
        rows = [r for r in self.rows if (r["run"], r["hand_number"], r["player"]) == key and not r["inferred"]]
        self.assertEqual(len(rows), n)
        hole = set(parse_card(c) for c in rows[0]["hole_cards"])
        tracker = lik.new_tracker()
        got = []
        for r in rows:
            seen = {}
            original = tracker.likelihood

            def spy(holdings, groups, board, event):
                like = original(holdings, groups, board, event)
                seen["p"] = like[next(i for i, h in enumerate(holdings) if set(h) == hole)].item()
                return like
            tracker.likelihood = spy
            tracker.observe(event_from_row(r))
            tracker.likelihood = original
            got.append(seen["p"])
        for a, b in zip(got, expected.tolist()):
            self.assertAlmostEqual(a, b, places=5)


class Tracker(unittest.TestCase):
    def test_board_cards_drop_holdings_and_their_hidden_states(self):
        torch.manual_seed(0)
        tracker = GRUActionLikelihood(GRUActionModel(INPUT_DIM)).new_tracker(["2D", "3C"])
        tracker.observe(ActionEvent(1, 1, "PREFLOP", "call", 20, 30, 990, 3, 20, (), "a"))
        tracker.observe(ActionEvent(1, 4, "FLOP", "raise", 0, 60, 970, 2, 20, ("KH", "7C", "2S"), "a"))
        self.assertEqual(tracker._h.shape[1], len(tracker.holdings))
        self.assertEqual(len(tracker.holdings), 47 * 46 // 2)
        self.assertAlmostEqual(sum(tracker.group_probabilities().values()), 1.0, places=9)


class FineTuneLoss(unittest.TestCase):
    def test_action_steps_weighted_per_sequence_and_padding_ignored(self):
        torch.manual_seed(0)
        model = GRUActionModel(3)
        x = torch.randn(2, 3, 3)
        legal = torch.ones(2, 3, 4, dtype=torch.bool)
        legal[1, 1:] = False  # the second sequence has one step
        y = torch.tensor([[1, 2, 3], [0, 0, 0]])
        d = Data("gru_action", x, legal, y, torch.tensor([0, 1]), ["r", "r"], [("r", 0), ("r", 1)])
        logits, _ = model(x, legal)
        long = torch.nn.functional.cross_entropy(logits[0], y[0]).item()
        short = torch.nn.functional.cross_entropy(logits[1, :1], y[1, :1]).item()
        self.assertAlmostEqual(sequence_loss(model, d).item(), (long + short) / 2, places=5)
        self.assertEqual(action_counts(d), {"fold": 1, "check": 1, "call": 1, "raise": 1})

    def test_concat_repads_the_action_mask(self):
        def one(t, s):
            return Data("gru_action", torch.zeros(1, t, 3), torch.ones(1, t, 4, dtype=torch.bool),
                        torch.zeros(1, t, dtype=torch.long), torch.tensor([s]), ["a"], [("a", s)])
        c = concat(one(2, 0), one(4, 1))
        self.assertEqual(c.mask.shape, (2, 4, 4))
        self.assertEqual(int(c.mask.any(-1).sum()), 6)


if __name__ == "__main__":
    unittest.main()
