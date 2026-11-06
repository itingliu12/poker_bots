# evaluate_pair.py

from feature.evaluate_hand.hand_score import best_score, card_key


def evaluate_pair(hole_cards, community_cards, phase="preflop"):
    """
    Describe the pair (if any) our hand makes, and the game phase it is in.

    pair_type is one of: pocket_pair, overpair, pocket_pair_below_board,
    top_pair, middle_pair, bottom_pair, board_pair, none.
    """
    hole = [card_key(c) for c in hole_cards]
    board = [card_key(c) for c in community_cards]
    result = {"phase": phase, "has_pair": False, "pair_type": "none", "pair_rank": None}

    if len(hole) != 2:
        raise ValueError("Expected exactly two hole cards")

    # Preflop: the only possible pair is a pocket pair
    if len(board) < 3:
        if hole[0][0] == hole[1][0]:
            result.update(has_pair=True, pair_type="pocket_pair", pair_rank=hole[0][0])
        return result

    # Postflop: only report a pair if it is our best made hand
    score = best_score(hole + board)
    if score[0] != 1:
        return result

    pair_rank = score[1]
    board_ranks = [rank for rank, _ in board]
    hole_ranks = [rank for rank, _ in hole]

    if hole_ranks[0] == hole_ranks[1] == pair_rank:
        pair_type = (
            "overpair" if pair_rank > max(board_ranks) else "pocket_pair_below_board"
        )
    elif pair_rank in hole_ranks:
        if pair_rank == max(board_ranks):
            pair_type = "top_pair"
        elif pair_rank == min(board_ranks):
            pair_type = "bottom_pair"
        else:
            pair_type = "middle_pair"
    else:
        pair_type = "board_pair"  # the pair is entirely on the board

    result.update(has_pair=True, pair_type=pair_type, pair_rank=pair_rank)
    return result
