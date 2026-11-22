from feature.evaluate_hand.postflop_evaluator import evaluate_postflop


def test_guaranteed_win():
    """A royal flush should always have 100% equity."""

    hole_cards = [
        {"rank": 14, "suit": "spades"},
        {"rank": 13, "suit": "spades"},
    ]

    community_cards = [
        {"rank": 12, "suit": "spades"},
        {"rank": 11, "suit": "spades"},
        {"rank": 10, "suit": "spades"},
        {"rank": 2, "suit": "hearts"},
        {"rank": 7, "suit": "diamonds"},
    ]

    result = evaluate_postflop(
        hole_cards,
        community_cards,
        num_opponents=3,
        samples=1000,
        seed=42,
        method="monte_carlo",
    )

    assert result.showdown_equity == 1.0

    print("PASS: Royal flush has 100% equity.")


def test_guaranteed_tie():
    """A royal flush on the board should split the pot equally."""

    hole_cards = [
        {"rank": 2, "suit": "clubs"},
        {"rank": 3, "suit": "diamonds"},
    ]

    community_cards = [
        {"rank": 10, "suit": "spades"},
        {"rank": 11, "suit": "spades"},
        {"rank": 12, "suit": "spades"},
        {"rank": 13, "suit": "spades"},
        {"rank": 14, "suit": "spades"},
    ]

    result = evaluate_postflop(
        hole_cards,
        community_cards,
        num_opponents=3,
        samples=1000,
        seed=42,
        method="monte_carlo",
    )

    assert abs(result.showdown_equity - 0.25) < 1e-9

    print("PASS: Four players split the pot equally.")


def test_reproducibility():
    """The same random seed should produce the same equity estimate."""

    hole_cards = [
        {"rank": 14, "suit": "spades"},
        {"rank": 13, "suit": "spades"},
    ]

    community_cards = [
        {"rank": 12, "suit": "spades"},
        {"rank": 11, "suit": "spades"},
        {"rank": 2, "suit": "hearts"},
    ]

    first_result = evaluate_postflop(
        hole_cards,
        community_cards,
        num_opponents=3,
        samples=1000,
        seed=42,
        method="monte_carlo",
        time_limit=30.0,
    )

    second_result = evaluate_postflop(
        hole_cards,
        community_cards,
        num_opponents=3,
        samples=1000,
        seed=42,
        method="monte_carlo",
        time_limit=30.0,
    )

    assert first_result.samples == 1000
    assert second_result.samples == 1000
    assert first_result.showdown_equity == second_result.showdown_equity

    print("PASS: Same random seed produces identical equity.")


def test_monte_carlo_vs_exact():
    """Compare Monte Carlo equity against exact river equity."""

    hole_cards = [
        {"rank": 14, "suit": "spades"},
        {"rank": 13, "suit": "spades"},
    ]

    community_cards = [
        {"rank": 12, "suit": "spades"},
        {"rank": 11, "suit": "spades"},
        {"rank": 2, "suit": "hearts"},
        {"rank": 7, "suit": "diamonds"},
        {"rank": 4, "suit": "clubs"},
    ]

    exact_result = evaluate_postflop(
        hole_cards,
        community_cards,
        num_opponents=1,
        method="exact",
    )

    monte_carlo_result = evaluate_postflop(
        hole_cards,
        community_cards,
        num_opponents=1,
        samples=1000,
        seed=42,
        method="monte_carlo",
        time_limit=30.0,
    )

    difference = abs(
        monte_carlo_result.showdown_equity
        - exact_result.showdown_equity
    )

    print(f"Exact equity: {exact_result.showdown_equity:.2%}")
    print(f"Monte Carlo equity: {monte_carlo_result.showdown_equity:.2%}")
    print(f"Absolute error: {difference:.2%}")

    assert difference < 0.05

    print("PASS: Monte Carlo estimate is within 5 percentage points of exact equity.")


def test_guaranteed_loss():
    """A fixed opponent royal flush should give us zero equity."""

    hole_cards = [
        {"rank": 2, "suit": "clubs"},
        {"rank": 3, "suit": "diamonds"},
    ]

    community_cards = [
        {"rank": 14, "suit": "spades"},
        {"rank": 13, "suit": "spades"},
        {"rank": 12, "suit": "spades"},
        {"rank": 11, "suit": "spades"},
        {"rank": 9, "suit": "hearts"},
    ]

    # Opponent holds 10 of Spades and 8 of Clubs.
    opponent_hand = (
        (10, 3),
        (8, 2),
    )

    result = evaluate_postflop(
        hole_cards,
        community_cards,
        num_opponents=1,
        opponent_ranges=[{opponent_hand: 1.0}],
        samples=1000,
        seed=42,
        method="monte_carlo",
    )

    assert result.showdown_equity == 0.0

    print("PASS: Opponent royal flush gives hero 0% equity.")


if __name__ == "__main__":
    test_guaranteed_win()
    test_guaranteed_tie()
    test_reproducibility()
    test_monte_carlo_vs_exact()
    test_guaranteed_loss()