import copy
import json
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from feature.evaluate_hand import preflop_evaluator as evaluator
from feature.evaluate_hand.evaluate_pair import preflop_equity


class PreflopTests(unittest.TestCase):
    def test_card_formats_and_order(self):
        cases = [
            ("AS", "KS", "AKs"), ("KD", "AH", "AKo"),
            ("QC", "QD", "QQ"), ("ts", "9s", "T9s"),
            ({"rank": 14, "suit": "spades", "label": "AS"},
             {"rank": 13, "suit": "spades", "label": "KS"}, "AKs"),
            ((14, 3), (13, "hearts"), "AKo"),
        ]
        for a, b, expected in cases:
            with self.subTest(a=a, b=b):
                self.assertEqual(evaluator.hand_key(a, b), expected)
                self.assertEqual(evaluator.hand_key(b, a), expected)

    def test_duplicate_cards_across_formats(self):
        for duplicate in ("AS", (14, 3), {"rank": 14, "suit": "spades"}):
            with self.subTest(duplicate=duplicate), self.assertRaises(ValueError):
                evaluator.hand_key("AS", duplicate)

    def test_all_1326_physical_hands_map_to_169_categories(self):
        counts = {}
        deck = [(rank, suit) for rank in range(2, 15) for suit in range(4)]
        for first, second in combinations(deck, 2):
            key = evaluator.hand_key(first, second)
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(set(counts), evaluator.HAND_KEYS)
        self.assertEqual(sum(counts.values()), 1326)
        for key, count in counts.items():
            self.assertEqual(count, 6 if len(key) == 2 else 4 if key.endswith("s") else 12)

    def test_equal_equities_use_alphabetical_tiebreak(self):
        evaluator._rank_hands.cache_clear()
        try:
            with patch.object(evaluator, "load_equities", return_value={
                "KK": {"1": .5}, "AA": {"1": .5}, "QQ": {"1": .4},
            }):
                self.assertEqual(evaluator.rank_hands(1), (("AA", .5), ("KK", .5), ("QQ", .4)))
        finally:
            evaluator._rank_hands.cache_clear()

    def test_bad_and_hidden_cards(self):
        bad = [None, "", "10S", "ZZ", "??", (1, 0), (15, 1), (True, 0),
               (14.0, 0), (14, True), (14, -1), (14, 4), (14, "S"), (),
               {}, {"rank": "?", "suit": "?"}, {"rank": 14, "suit": []}]
        for card in bad:
            with self.subTest(card=card), self.assertRaises(ValueError):
                evaluator.hand_key(card, "KS")

    def test_opponent_validation_on_both_entry_points(self):
        for count in (0, 10, -1, True, False, 1.0, "2", None):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    evaluator.rank_hands(count)
                with self.assertRaises(ValueError):
                    evaluator.evaluate_preflop("AS", "KS", count)

    def test_known_values_and_boundary_counts(self):
        self.assertAlmostEqual(evaluator.evaluate_preflop("AS", "AH", 1).equity_vs_random, .852)
        self.assertAlmostEqual(evaluator.evaluate_preflop("AS", "KS", 2).equity_vs_random, .5057)
        self.assertAlmostEqual(evaluator.evaluate_preflop("AS", "AH", 9).equity_vs_random, .3086)

    def test_all_categories_ranked_for_every_opponent_count(self):
        table = evaluator.load_equities()
        self.assertEqual(len(table), 169)
        for count in range(1, 10):
            ranked = evaluator.rank_hands(count)
            self.assertEqual({key for key, _ in ranked}, evaluator.HAND_KEYS)
            self.assertEqual(len(ranked), 169)
            self.assertEqual(ranked, tuple(sorted(ranked, key=lambda item: (-item[1], item[0]))))
            for key, value in ranked:
                self.assertEqual(value, table[key][str(count)])
        self.assertNotEqual(evaluator.rank_hands(1), evaluator.rank_hands(9))

    def test_table_loaded_once_and_immutable(self):
        evaluator.load_equities.cache_clear()
        with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
            first = evaluator.load_equities()
            self.assertIs(first, evaluator.load_equities())
            self.assertEqual(opened.call_count, 1)
        with self.assertRaises(TypeError):
            first["AA"]["1"] = 0
        with self.assertRaises(TypeError):
            first["AA"] = {}

    def test_missing_and_corrupt_table(self):
        original = json.loads(evaluator.EQUITY_PATH.read_text())
        mutations = []
        for mutation in ("missing_hand", "bad_key", "missing_count", "bad_count", "bool", "nan", "range", "row"):
            data = copy.deepcopy(original)
            if mutation == "missing_hand":
                del data["AA"]
            elif mutation == "bad_key":
                data["ZZ"] = data.pop("AA")
            elif mutation == "missing_count":
                del data["AA"]["9"]
            elif mutation == "bad_count":
                data["AA"]["10"] = data["AA"].pop("9")
            elif mutation == "row":
                data["AA"] = []
            else:
                data["AA"]["1"] = {"bool": True, "nan": float("nan"), "range": 1.1}[mutation]
            mutations.append(data)
        mutations.extend([[], {}, None])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "equities.json"
            try:
                with patch.object(evaluator, "EQUITY_PATH", path):
                    evaluator.load_equities.cache_clear()
                    with self.assertRaises(FileNotFoundError):
                        evaluator.load_equities()
                    for data in mutations:
                        with self.subTest(data_type=type(data).__name__):
                            path.write_text(json.dumps(data))
                            evaluator.load_equities.cache_clear()
                            with self.assertRaises(ValueError):
                                evaluator.load_equities()
                    path.write_text("{broken")
                    with self.assertRaises(ValueError):
                        evaluator.load_equities()
            finally:
                evaluator.load_equities.cache_clear()
                evaluator._rank_hands.cache_clear()

    def test_free_check_and_baseline_raise(self):
        weak = evaluator.evaluate_preflop("7S", "2H", 1, legal_actions=("check", "raise"))
        strong = evaluator.evaluate_preflop("AS", "AH", 1, legal_actions=("check", "raise"))
        self.assertEqual(weak.suggested_action, "check")
        self.assertIsNone(weak.estimated_call_pot_odds)
        self.assertEqual(strong.suggested_action, "raise")
        self.assertEqual(strong.equity_rank, 1)
        self.assertAlmostEqual(strong.percentile_from_top, 1 / 169)

    def test_calls_and_folds(self):
        call = evaluator.evaluate_preflop("AS", "AH", 1, amount_to_call=10,
                                          pot_before_call=40, legal_actions=("fold", "call"))
        fold = evaluator.evaluate_preflop("7S", "2H", 9, amount_to_call=100,
                                          pot_before_call=1, legal_actions=("fold", "call"))
        self.assertEqual(call.suggested_action, "call")
        self.assertAlmostEqual(call.estimated_call_pot_odds, .2)
        self.assertEqual(fold.suggested_action, "fold")

    def test_legal_action_restrictions(self):
        for allowed, call, expected in [(("check",), 0, "check"),
                                         (("fold",), 0, "undetermined"),
                                         (("check",), 10, "undetermined"),
                                         (("call",), 100, "undetermined")]:
            result = evaluator.evaluate_preflop("7S", "2H", 9, amount_to_call=call,
                                                pot_before_call=1, legal_actions=allowed)
            self.assertEqual(result.suggested_action, expected)
        for allowed in ((), ("bet",), ("dance",), "call", None, (["call"],)):
            with self.subTest(allowed=allowed), self.assertRaises(ValueError):
                evaluator.evaluate_preflop("AS", "KS", 1, legal_actions=allowed)

    def test_invalid_amounts(self):
        for field in ("amount_to_call", "pot_before_call", "equity_safety_margin"):
            for value in (-1, True, "10", None, float("nan"), float("inf")):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    evaluator.evaluate_preflop("AS", "KS", 1, **{field: value})
        with self.assertRaises(ValueError):
            evaluator.evaluate_preflop("AS", "KS", 1, equity_safety_margin=1.1)

    def test_serializable_handoff_and_existing_lookup_compatibility(self):
        hole = [{"rank": 14, "suit": "spades", "label": "AS"},
                {"rank": 13, "suit": "spades", "label": "KS"}]
        result = evaluator.strategy_handoff(*hole, 2)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(result["street"], "preflop")
        self.assertEqual(result["confidence"], "baseline_only")
        self.assertEqual(result["equity_vs_random"], preflop_equity(hole, 2))


if __name__ == "__main__":
    unittest.main()
