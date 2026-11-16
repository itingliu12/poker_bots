"""Showdown examples and an independent five-card-combination reference.

The reference uses rank lists and frequency groups rather than the production
bit masks. Six/seven-card results enumerate all five-card subsets, providing a
different implementation against which to check the optimized evaluator.
"""
from collections import Counter
from itertools import combinations
import random
import unittest

from feature.evaluate_hand.hand_score import best_score, card_key, hand_name, score_five
from feature.evaluate_hand.count_suits import FULL_DECK, remaining_deck
from feature.evaluate_hand.evaluate_pair import _monte_carlo


def cards(labels):
    ranks = "23456789TJQKA"
    suits = "HDCS"
    return [(ranks.index(label[0]) + 2, suits.index(label[1])) for label in labels.split()]


def reference_five(hand):
    """Straightforward five-card rules, independent of production helpers."""
    ranks = sorted((rank for rank, _ in hand), reverse=True)
    groups = sorted(((count, rank) for rank, count in Counter(ranks).items()), reverse=True)
    flush = len({suit for _, suit in hand}) == 1
    unique = sorted(set(ranks))
    straight = 0
    if unique == [2, 3, 4, 5, 14]:
        straight = 5
    elif len(unique) == 5 and unique[-1] - unique[0] == 4:
        straight = unique[-1]
    if flush and straight:
        return 8, (straight,)
    if groups[0][0] == 4:
        return 7, (groups[0][1], groups[1][1])
    if [count for count, _ in groups] == [3, 2]:
        return 6, (groups[0][1], groups[1][1])
    if flush:
        return 5, tuple(ranks)
    if straight:
        return 4, (straight,)
    # Frequency ordering puts trips/pairs first and singleton kickers last.
    ordered = tuple(rank for _, rank in groups)
    if groups[0][0] == 3:
        return 3, ordered
    if [count for count, _ in groups[:2]] == [2, 2]:
        return 2, ordered
    if groups[0][0] == 2:
        return 1, ordered
    return 0, tuple(ranks)


def reference_best(hand):
    return max(reference_five(combo) for combo in combinations(hand, 5))


class HandScoreTests(unittest.TestCase):
    def test_all_categories_and_ordering(self):
        examples = [
            ("AS KD 9C 6H 3S", (0, (14, 13, 9, 6, 3)), "high_card"),
            ("AS AH KC 9H 3S", (1, (14, 13, 9, 3)), "pair"),
            ("AS AH KC KH 3S", (2, (14, 13, 3)), "two_pair"),
            ("AS AH AC KH 3S", (3, (14, 13, 3)), "trips"),
            ("9S 8H 7C 6H 5S", (4, (9,)), "straight"),
            ("AS JS 9S 6S 3S", (5, (14, 11, 9, 6, 3)), "flush"),
            ("AS AH AC KH KS", (6, (14, 13)), "full_house"),
            ("AS AH AC AD KS", (7, (14, 13)), "quads"),
            ("AS KS QS JS TS", (8, (14,)), "straight_flush"),
        ]
        scores = []
        for labels, expected, name in examples:
            with self.subTest(name=name):
                score = best_score(cards(labels))
                self.assertEqual(score, expected)
                self.assertEqual(hand_name(score), name)
                scores.append(score)
        self.assertEqual(scores, sorted(scores))

    def test_wheel_and_overlapping_straights(self):
        for labels, expected in [
            ("AS 2H 3C 4D 5S", (4, (5,))),
            ("AS 2H 3C 4D 5S 6H 7C", (4, (7,))),
            ("AS 2S 3S 4S 5S", (8, (5,))),
            ("AS 2H 3C 4D 6S", (0, (14, 6, 4, 3, 2))),
        ]:
            with self.subTest(labels=labels):
                self.assertEqual(best_score(cards(labels)), expected)

    def test_best_five_from_six_or_seven(self):
        for labels, expected in [
            ("AS AH AC KS KH KC 2D", (6, (14, 13))),  # two triplets
            ("AS AH AC KS KH QH QC", (6, (14, 13))),  # trips and two pairs
            ("AS AH KS KH QS QH JC", (2, (14, 13, 12))),  # three pairs
            ("AS JS 9S 6S 3S 2S KD", (5, (14, 11, 9, 6, 3))),
            ("AS AH AC AD 2S KS QH", (7, (14, 13))),
            ("AS KS QS JS TS 9S 8S", (8, (14,))),
            ("AS AH KC QD JS 9H", (1, (14, 13, 12, 11))),
        ]:
            with self.subTest(labels=labels):
                self.assertEqual(best_score(cards(labels)), expected)

    def test_every_kicker_position_breaks_ties(self):
        # These ordered pairs differ only at progressively later tie breakers.
        for stronger, weaker in [
            ("AS KD QH 9C 8S", "AS KD QH 9C 7S"),
            ("AS AH KC QD JS", "AS AH KC QD TS"),
            ("AS AH KC QD JS", "AS AH KC JD TS"),
            ("AS AH KC QD JS", "AS AH QC JD TS"),
            ("AS AH KS KH QC", "AS AH KS KH JC"),
            ("AS AH KS KH QC", "AS AH QS QH KC"),
            ("AS AH AC KS QH", "AS AH AC KS JH"),
            ("AS AH AC KS QH", "AS AH AC QS JH"),
            ("AS JS 9S 6S 3S", "AS JS 9S 6S 2S"),
            ("AS AH AC KS KH", "AS AH AC QS QH"),
            ("KS KH KC AS AH", "QS QH QC AS AH"),
            ("AS AH AC AD KS", "AS AH AC AD QS"),
        ]:
            with self.subTest(stronger=stronger, weaker=weaker):
                self.assertGreater(best_score(cards(stronger)), best_score(cards(weaker)))

    def test_board_only_ties_and_unused_hole_cards(self):
        board = cards("AS KS QS JS TS")
        self.assertEqual(best_score(board + cards("2H 3C")), best_score(board + cards("9H 9C")))
        # A suit never breaks ties, and the sixth/seventh card cannot act as a kicker.
        self.assertEqual(best_score(cards("AS AH KC QD JS 2H 3C")),
                         best_score(cards("AC AD KH QS JC 4H 5C")))

    def test_server_cards_generators_and_compatibility_alias(self):
        hand = cards("AS AH KC QD JS")
        server = [{"rank": rank, "suit": ("hearts", "diamonds", "clubs", "spades")[suit]}
                  for rank, suit in hand]
        self.assertEqual(best_score(iter(server)), (1, (14, 13, 12, 11)))
        self.assertEqual(score_five(hand), best_score(hand))

    def test_invalid_hand_sizes_and_duplicates(self):
        hand = cards("AS AH KC QD JS 2H 3C 4D")
        for count in (0, 1, 2, 3, 4, 8):
            with self.subTest(count=count), self.assertRaises(ValueError):
                best_score(hand[:count])
        with self.assertRaises(ValueError):
            best_score(cards("AS AS KC QD JS"))
        with self.assertRaises(ValueError):
            best_score([{"rank": 14, "suit": "spades"}, (14, 3), *cards("KC QD JS")])

    def test_invalid_or_hidden_cards(self):
        for bad in (None, "AS", (), (1, 0), (15, 0), (2.5, 0), (True, 0),
                    (2, -1), (2, 4), (2, True), (2, "bad"), {},
                    {"rank": "?", "suit": "?"}, {"rank": 2, "suit": []}):
            with self.subTest(card=bad), self.assertRaises(ValueError):
                card_key(bad)

    def test_random_hands_against_independent_subset_reference(self):
        rng = random.Random(20261116)
        for size in (5, 6, 7):
            for _ in range(1000):
                hand = rng.sample(FULL_DECK, size)
                self.assertEqual(best_score(hand), reference_best(hand), hand)

    def test_card_order_and_suit_permutation_do_not_change_score(self):
        rng = random.Random(131)
        for _ in range(100):
            hand = rng.sample(FULL_DECK, 7)
            expected = best_score(hand)
            rng.shuffle(hand)
            self.assertEqual(best_score(iter(hand)), expected)
            self.assertEqual(best_score([(rank, (suit + 1) % 4) for rank, suit in hand]), expected)

    def test_blockers_and_multiway_board_tie_equity(self):
        hole, board = cards("2H 3C"), cards("AS KS QS JS TS")
        deck = remaining_deck(hole, board)
        self.assertEqual(len(deck), 45)
        self.assertTrue(set(deck).isdisjoint(hole + board))
        # A board royal flush ties every player: equity is 1/(opponents+1).
        for opponents in (1, 2, 3):
            equity = _monte_carlo(hole, board, opponents, 20, rng=random.Random(5))
            self.assertAlmostEqual(equity, 1 / (opponents + 1))
        with self.assertRaises(ValueError):
            _monte_carlo(hole, board + hole[:1], 1, 20)


if __name__ == "__main__":
    unittest.main()
