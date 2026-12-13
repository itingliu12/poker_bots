"""Tests for finetune/train.py: per-sequence loss weighting and best-checkpoint selection."""

import unittest

import torch
import torch.nn.functional as F

from feature.opponent_model.hand_range_inference.finetune.train import Data, concat, fit, sequence_loss
from feature.opponent_model.hand_range_inference.gru.model import GRURangeModel
from feature.opponent_model.hand_range_inference.neural_network.model import ActionModel


class TestSequenceLoss(unittest.TestCase):
    def test_mlp_rows_weighted_by_sequence(self):
        torch.manual_seed(0)
        model = ActionModel(5, 4)
        x, mask = torch.randn(4, 5), torch.ones(4, 4, dtype=torch.bool)
        y, seq = torch.tensor([0, 1, 2, 3]), torch.tensor([7, 7, 7, 9])  # one 3-row and one 1-row sequence
        d = Data("mlp", x, mask, y, seq, ["r"] * 4, [("r", 0)] * 4)
        ce = F.cross_entropy(model(x, mask), y, reduction="none")
        expected = (ce[:3].mean() + ce[3]) / 2
        self.assertAlmostEqual(sequence_loss(model, d).item(), expected.item(), places=5)

    def test_gru_padding_ignored_and_sequences_equal(self):
        torch.manual_seed(0)
        model = GRURangeModel(3)
        x = torch.randn(2, 3, 3)
        mask = torch.tensor([[True, True, True], [True, False, False]])
        y = torch.tensor([[1, 1, 1], [4, 4, 4]])
        d = Data("gru", x, mask, y, torch.tensor([0, 1]), ["r", "r"], [("r", 0), ("r", 1)])
        logits, _ = model(x)
        long = F.cross_entropy(logits[0], y[0]).item()
        short = F.cross_entropy(logits[1, :1], y[1, :1]).item()
        self.assertAlmostEqual(sequence_loss(model, d).item(), (long + short) / 2, places=5)

    def test_concat_repads_gru(self):
        a = Data("gru", torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool), torch.zeros(1, 2, dtype=torch.long),
                 torch.tensor([0]), ["a"], [("a", 0)])
        b = Data("gru", torch.zeros(1, 4, 3), torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 4, dtype=torch.long),
                 torch.tensor([1]), ["b"], [("b", 0)])
        c = concat(a, b)
        self.assertEqual(c.x.shape, (2, 4, 3))
        self.assertEqual(c.mask.sum().item(), 6)


class TestFit(unittest.TestCase):
    def test_keeps_starting_weights_when_validation_never_improves(self):
        torch.manual_seed(0)
        model = ActionModel(5, 4)
        start = {k: v.clone() for k, v in model.state_dict().items()}
        x, mask = torch.randn(8, 5), torch.ones(8, 4, dtype=torch.bool)
        train_d = Data("mlp", x, mask, torch.zeros(8, dtype=torch.long), torch.arange(8), ["r"] * 8, [("r", i) for i in range(8)])
        val_d = Data("mlp", x, mask, torch.ones(8, dtype=torch.long), torch.arange(8), ["r"] * 8, [("r", i) for i in range(8)])  # opposite label
        model, _, best_epoch = fit(model, train_d, val_d, lr=0.1, batch_size=4, epochs=5, patience=3,
                                   log=lambda *_: None)
        self.assertEqual(best_epoch, 0)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, start[k]))


if __name__ == "__main__":
    unittest.main()
