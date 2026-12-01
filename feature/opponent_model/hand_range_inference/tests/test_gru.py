"""Tests for gru/ and gru_incl_kpis/: encoding, model shape, checkpoints, live tracker."""

import tempfile
import unittest
from pathlib import Path

import torch

from feature.opponent_model.hand_range_inference.bayesian.tracker import ActionEvent
from feature.opponent_model.hand_range_inference.gru.model import (
    HIDDEN,
    GRURangeModel,
    GRURangeTracker,
    load_checkpoint,
    save_checkpoint,
)
from feature.opponent_model.hand_range_inference.gru.sequences import (
    BASE_STEP_DIM,
    build_sequences,
    encode_steps,
    step_dim,
)
from feature.opponent_model.hand_range_inference.gru.train import evaluate_loss, train


def row(seq, action, street="PREFLOP", player="p1", hand=1, run="r1", hole="AS KS", inferred=False, to_call=20):
    return {"run": run, "player": player, "hand_number": hand, "seq": seq, "street": street,
            "action": action, "to_call": float(to_call), "pot_before": 30.0, "stack_before": 1000.0,
            "players_left": 3, "big_blind": 20.0, "board": [], "hole_cards": hole.split() if hole else [],
            "inferred": inferred}


class TestSequences(unittest.TestCase):
    def test_step_encoding(self):
        x = encode_steps([row(0, "raise"), row(1, "check", street="FLOP", to_call=0)])
        self.assertEqual(x.shape, (2, BASE_STEP_DIM))
        self.assertEqual(x[0, :4].tolist(), [0, 0, 0, 1])   # raise
        self.assertEqual(x[1, 4:8].tolist(), [0, 1, 0, 0])  # flop
        self.assertEqual(step_dim(True), BASE_STEP_DIM + 5)

    def test_kpis_are_appended(self):
        x = encode_steps([row(0, "call")], kpis=[0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertTrue(torch.allclose(x[0, -5:], torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])))

    def test_build_drops_unknown_cards_and_inferred(self):
        rows = [row(1, "call"), row(0, "raise"), row(2, "fold", inferred=True),
                row(0, "call", player="p2", hole="")]
        s = build_sequences(rows)
        self.assertEqual(s.keys, [("r1", 1, "p1")])
        self.assertEqual(len(s.steps[0]), 2)
        self.assertEqual(s.steps[0][0, 3].item(), 1.0)  # sorted by seq: the raise first
        self.assertEqual(s.labels.tolist(), [0])          # AKs is group 1

    def test_padding_mask(self):
        s = build_sequences([row(0, "call"), row(1, "call"), row(0, "raise", player="p2")])
        x, mask, y = s.padded()
        self.assertEqual(x.shape[:2], (2, 2))
        self.assertEqual(mask.sum().item(), 3)


class TestModel(unittest.TestCase):
    def test_shapes(self):
        model = GRURangeModel(BASE_STEP_DIM)
        logits, h = model(torch.zeros(3, 4, BASE_STEP_DIM))
        self.assertEqual(logits.shape, (3, 4, 10))
        self.assertEqual(h.shape, (1, 3, HIDDEN))

    def test_live_tracker_matches_the_whole_sequence(self):
        torch.manual_seed(0)
        model = GRURangeModel(BASE_STEP_DIM).eval()
        rows = [row(0, "raise"), row(1, "call", street="FLOP"), row(2, "raise", street="TURN")]
        with torch.no_grad():
            full = torch.softmax(model(encode_steps(rows)[None])[0][0, -1], 0)
        tracker = GRURangeTracker(model)
        self.assertAlmostEqual(tracker.group_probabilities()[1], 0.1)
        for r in rows:
            tracker.observe(ActionEvent(1, r["seq"], r["street"], r["action"], r["to_call"], r["pot_before"],
                                        r["stack_before"], r["players_left"], r["big_blind"], (), "p1"))
        self.assertFalse(tracker.observe(ActionEvent(1, 2, "TURN", "raise", 20, 30, 1000, 3, 20, (), "p1")))
        got = tracker.group_probabilities()
        for g in range(10):
            self.assertAlmostEqual(got[g + 1], full[g].item(), places=5)

    def test_checkpoint_round_trip_and_spec_check(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.pt"
            model = GRURangeModel(step_dim(True))
            save_checkpoint(path, model, {"scope": "all", "window": None}, val_runs=["r9"])
            loaded, ckpt = load_checkpoint(path)
            self.assertEqual(ckpt["meta"]["val_runs"], ["r9"])
            self.assertEqual(ckpt["features"]["input_dim"], BASE_STEP_DIM + 5)
            ckpt["features"]["input_dim"] = 99
            torch.save(ckpt, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path)

    def test_training_learns_an_easy_signal(self):
        # raisers hold AKs (group 1), callers 72o (group 10)
        rows = []
        for h in range(40):
            raiser = h % 2 == 0
            rows.append(row(0, "raise" if raiser else "call", hand=h, hole="AS KS" if raiser else "7D 2C"))
        s = build_sequences(rows)
        model = train(s, epochs=60, log=lambda *_: None)
        self.assertLess(evaluate_loss(model, s)[0], 0.1)


if __name__ == "__main__":
    unittest.main()
