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
    """Server dict -> (rank, suit_idx). Also accepts a tuple with int or str suit."""
    if isinstance(card, dict):
        return int(card["rank"]), SUIT_INDEX[card["suit"]]
    r, s = card
    return int(r), (SUIT_INDEX[s] if isinstance(s, str) else s)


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
    suit_masks = [0, 0, 0, 0]
    counts = [0] * 15
    n = 0
    for card in cards:
        r, s = card_key(card)
        suit_masks[s] |= 1 << (r - 2)
        counts[r] += 1
        n += 1
    if n < 5:
        return 0, tuple(sorted((card_key(c)[0] for c in cards), reverse=True))

    for sm in suit_masks:                      # flush / straight flush
        if sm.bit_count() >= 5:
            sh = _straight_high(sm)
            return (8, (sh,)) if sh else (5, tuple(_top_ranks(sm, 5)))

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