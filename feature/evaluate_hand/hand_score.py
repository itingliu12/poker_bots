# hand_score.py

from collections import Counter
from itertools import combinations


def card_key(card):
    return (int(card["rank"]), card["suit"])


def score_five(cards):
    """Return a comparable score for exactly five cards."""
    ranks = sorted((card[0] for card in cards), reverse=True)
    counts = Counter(ranks)

    flush = len({card[1] for card in cards}) == 1

    unique = set(ranks)
    if 14 in unique:
        unique.add(1)  # Ace can be low in A-2-3-4-5

    straight = 0
    for high in range(14, 4, -1):
        if all(rank in unique for rank in range(high - 4, high + 1)):
            straight = high
            break

    groups = sorted(((count, rank) for rank, count in counts.items()), reverse=True)

    if flush and straight:
        return (8, straight)
    if groups[0][0] == 4:
        return (7, groups[0][1], groups[1][1])
    if groups[0][0] == 3 and groups[1][0] == 2:
        return (6, groups[0][1], groups[1][1])
    if flush:
        return (5, *ranks)
    if straight:
        return (4, straight)
    if groups[0][0] == 3:
        trips = groups[0][1]
        kickers = sorted((r for r in ranks if r != trips), reverse=True)
        return (3, trips, *kickers)
    if groups[0][0] == groups[1][0] == 2:
        pairs = sorted((groups[0][1], groups[1][1]), reverse=True)
        return (2, *pairs, groups[2][1])
    if groups[0][0] == 2:
        pair = groups[0][1]
        kickers = sorted((r for r in ranks if r != pair), reverse=True)
        return (1, pair, *kickers)

    return (0, *ranks)


def best_score(cards):
    """Find the strongest 5-card hand from 5 to 7 cards."""
    return max(score_five(hand) for hand in combinations(cards, 5))
