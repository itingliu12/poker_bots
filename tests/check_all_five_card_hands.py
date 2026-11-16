"""Optional exhaustive validation; run separately from the fast unit suite.

From the repository root:
    PYTHONPATH=. python3 tests/check_all_five_card_hands.py
"""
from collections import Counter
from itertools import combinations

from feature.evaluate_hand.count_suits import FULL_DECK
from feature.evaluate_hand.hand_score import best_score
from test_hand_score import reference_five


def main():
    # Exact category frequencies for the 52-choose-5 distinct physical hands.
    # Straight-flush counts include royals; straights/flushes exclude them.
    expected = {0: 1302540, 1: 1098240, 2: 123552, 3: 54912, 4: 10200,
                5: 5108, 6: 3744, 7: 624, 8: 40}
    counts = Counter()
    for hand in combinations(FULL_DECK, 5):
        actual, reference = best_score(hand), reference_five(hand)
        if actual != reference:
            raise AssertionError((hand, actual, reference))
        counts[actual[0]] += 1
    if dict(counts) != expected:
        raise AssertionError((dict(counts), expected))
    print("PASS: all 2,598,960 five-card hands match the independent reference.")
    print("Category frequencies and all tie breakers match.")


if __name__ == "__main__":
    main()
