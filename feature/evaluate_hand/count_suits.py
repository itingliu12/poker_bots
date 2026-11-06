# feature/evaluate_hand/count_suits.py
"""
Count cards: suits, ranks, and what's left in the deck.

    count_suits(hole, board)   {suit_name: (board_count, hand_count)}
    count_ranks(cards)         {rank: count}
    flush_info(hole, board)    the most-represented suit and whether we/they can flush
    remaining_deck(*known)     every (rank, suit_idx) not already seen
"""
from feature.evaluate_hand.hand_score import SUITS, card_key

FULL_DECK = tuple((r, s) for s in range(4) for r in range(2, 15))


def count_suits(hole_cards, community_cards):
    """{suit: (board_count, hand_count)}, e.g. hearts (3, 1) = 3 on board, 1 in hand."""
    counts = {suit: [0, 0] for suit in SUITS}
    for card in community_cards:
        counts[SUITS[card_key(card)[1]]][0] += 1
    for card in hole_cards:
        counts[SUITS[card_key(card)[1]]][1] += 1
    return {suit: tuple(pair) for suit, pair in counts.items()}


def count_ranks(cards):
    counts = {}
    for card in cards:
        r = card_key(card)[0]
        counts[r] = counts.get(r, 0) + 1
    return counts


def flush_info(hole_cards, community_cards):
    """Summarise the suit with the most cards between board and hand."""
    counts = count_suits(hole_cards, community_cards)
    suit, (board_n, hand_n) = max(counts.items(), key=lambda kv: kv[1][0] + kv[1][1])
    return {
        "suit": suit,
        "board_count": board_n,
        "hand_count": hand_n,
        "we_have_flush": board_n + hand_n >= 5,
        "we_have_draw": board_n + hand_n == 4 and hand_n >= 1 and len(community_cards) < 5,
        "opponent_flush_possible": board_n >= 3,
        "cards_to_come": 5 - len(community_cards),
    }


def remaining_deck(*card_groups):
    """Deck minus every card in the given groups (hole, board, ...)."""
    known = {card_key(c) for group in card_groups for c in group}
    return [c for c in FULL_DECK if c not in known]