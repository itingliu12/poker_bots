# feature/evaluate_hand/hand_score.py
"""
Rank a poker hand.

    card_key(card)      server dict {"rank","suit"} or (rank, suit) tuple -> (rank, suit_idx)
    best_score(cards)   best 5-card hand from 5..7 cards -> (category, tiebreaks)
    score_five(cards)   alias of best_score (kept for older callers)
    hand_name(score)    -> "pair", "two_pair", "flush", ...

Categories: 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight, 5 flush,
6 full house, 7 quads, 8 straight flush. Tiebreak ordering is identical to the
server's PokerEngine.evaluate_best_hand, so < > == agree with the engine.

Cards are (rank 2..14, suit_idx 0..3). Ints for suits so we can index by suit.
"""

SUITS = ("hearts", "diamonds", "clubs", "spades")
SUIT_INDEX = {name: i for i, name in enumerate(SUITS)}
RANK_NAME = {14: "A", 13: "K", 12: "Q", 11: "J", 10: "T"}
CATEGORY_NAME = ("high_card", "pair", "two_pair", "trips", "straight",
                 "flush", "full_house", "quads", "straight_flush")


def card_key(card):
    """Normalize a visible server card or (rank, suit) without coercing bad data."""
    if isinstance(card, dict):
        r, s = card.get("rank"), card.get("suit")
        if not isinstance(s, str) or s not in SUIT_INDEX:
            raise ValueError("Expected a visible server card with a valid suit")
    elif isinstance(card, (tuple, list)) and len(card) == 2:
        r, s = card
    else:
        raise ValueError("Expected a server card or (rank, suit) pair")
    if isinstance(s, str):
        if s not in SUIT_INDEX:
            raise ValueError("Invalid card suit")
        s = SUIT_INDEX[s]
    # In particular, reject hidden '?' cards, booleans, and fractional ranks.
    if type(r) is not int or not 2 <= r <= 14:
        raise ValueError("Card rank must be an integer from 2 to 14")
    if type(s) is not int or not 0 <= s <= 3:
        raise ValueError("Card suit must be an integer from 0 to 3")
    return r, s


def card_label(card):
    r, s = card_key(card)
    return f"{RANK_NAME.get(r, str(r))}{SUITS[s][0]}"


def _straight_high(rank_mask):
    """rank_mask has bit (rank-2) set per rank present. Top rank of the best straight
    or 0. The ace is copied below the 2 so the wheel (A-2-3-4-5 -> 5) works."""
    m = (rank_mask << 1) | ((rank_mask >> 12) & 1)
    runs = m & (m >> 1) & (m >> 2) & (m >> 3) & (m >> 4)
    return (runs.bit_length() - 1) + 5 if runs else 0


def _top_ranks(rank_mask, n):
    out = []
    while rank_mask and len(out) < n:
        b = rank_mask.bit_length() - 1
        out.append(b + 2)
        rank_mask ^= 1 << b
    return out


def best_score(cards):
    """Compare valid 5–7-card hands by category, then descending kickers.

    Hole cards and board cards are treated equally: Hold'em can use zero, one,
    or both hole cards. Duplicate physical cards cannot describe a real hand.
    """
    # Materialize once so generators work just like lists. Fail before any bit
    # operations if the input contains impossible cards or the wrong hand size.
    cards = tuple(card_key(card) for card in cards)
    if not 5 <= len(cards) <= 7:
        raise ValueError("Showdown evaluation requires 5 to 7 cards")
    if len(set(cards)) != len(cards):
        raise ValueError("Duplicate physical cards in showdown hand")

    # Suit bit masks find flushes/straights; rank counts find repeated ranks.
    suit_masks = [0, 0, 0, 0]
    counts = [0] * 15
    for r, s in cards:
        suit_masks[s] |= 1 << (r - 2)
        counts[r] += 1
    # In at most seven cards, a five-card flush cannot coexist with quads or
    # a full house (either combination would require at least eight cards).
    # This makes the early flush return safe within our validated size limit.
    for sm in suit_masks:
        if sm.bit_count() >= 5:
            sh = _straight_high(sm)
            return (8, (sh,)) if sh else (5, tuple(_top_ranks(sm, 5)))

    # Visit ranks high to low so the strongest repeated groups come first.
    rank_mask, quads, trips, pairs = 0, 0, [], []
    for r in range(14, 1, -1):
        c = counts[r]
        if c:
            rank_mask |= 1 << (r - 2)
            if c == 4:
                quads = r
            elif c == 3:
                trips.append(r)
            elif c == 2:
                pairs.append(r)

    # A score's first item is the category. Remaining ranks resolve ties in
    # poker order: group ranks first, followed by the highest usable kickers.
    if quads:
        return 7, (quads, _top_ranks(rank_mask ^ (1 << (quads - 2)), 1)[0])
    if trips and (len(trips) > 1 or pairs):    # two trips -> lower trips is the pair
        return 6, (trips[0], max(trips[1] if len(trips) > 1 else 0, pairs[0] if pairs else 0))
    sh = _straight_high(rank_mask)
    if sh:
        return 4, (sh,)
    if trips:
        return 3, (trips[0], *_top_ranks(rank_mask ^ (1 << (trips[0] - 2)), 2))
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        return 2, (p1, p2, _top_ranks(rank_mask ^ (1 << (p1 - 2)) ^ (1 << (p2 - 2)), 1)[0])
    if pairs:
        return 1, (pairs[0], *_top_ranks(rank_mask ^ (1 << (pairs[0] - 2)), 3))
    return 0, tuple(_top_ranks(rank_mask, 5))


score_five = best_score


def hand_name(score):
    return CATEGORY_NAME[score[0]]
