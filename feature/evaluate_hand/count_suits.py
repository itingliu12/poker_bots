# count_suits.py

SUITS = ("hearts", "diamonds", "clubs", "spades")


def count_suits(hole_cards, community_cards):
    """
    Count each suit on the board and in our hand.

    Returns {suit: (board_count, hand_count)}, e.g. hearts (3, 1) means
    3 hearts on the board and 1 heart in our hole cards.
    """
    counts = {suit: [0, 0] for suit in SUITS}
    for card in community_cards:
        counts[card["suit"]][0] += 1
    for card in hole_cards:
        counts[card["suit"]][1] += 1
    return {suit: tuple(pair) for suit, pair in counts.items()}
