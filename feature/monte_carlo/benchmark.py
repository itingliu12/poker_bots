# Monte Carlo Simulation Benchmark

import random
from statistics import stdev
from time import perf_counter

from feature.evaluate_hand.postflop_evaluator import evaluate_postflop

# Number of Monte Carlo simulations to compare.
SIMULATION_COUNTS = [100, 500, 1000, 5000, 100000]

# Fixed random seed for reproducible experiments.
RANDOM_SEED = 42
NUM_TRIALS = 10

# Test scenario: Ace of Spades and King of Spades.
HOLE_CARDS = [
    {"rank": 14, "suit": "spades"},
    {"rank": 13, "suit": "spades"},
]

# Community cards: Queen of Spades, Jack of Spades, Two of Hearts.
COMMUNITY_CARDS = [
    {"rank": 12, "suit": "spades"},
    {"rank": 11, "suit": "spades"},
    {"rank": 2, "suit": "hearts"},
    {"rank": 7, "suit": "diamonds"},
]

# Start by testing against one opponent.
NUM_OPPONENTS = 3

TEST_SCENARIOS = [
    {
        "name": "Flop - 1 Opponent",
        "hole_cards": HOLE_CARDS,
        "community_cards": COMMUNITY_CARDS[:3],
        "num_opponents": 1,
    },
    {
        "name": "Flop - 3 Opponents",
        "hole_cards": HOLE_CARDS,
        "community_cards": COMMUNITY_CARDS[:3],
        "num_opponents": 3,
    },
    {
        "name": "Turn - 3 Opponents",
        "hole_cards": HOLE_CARDS,
        "community_cards": COMMUNITY_CARDS,
        "num_opponents": 3,
    },
]


def run_benchmark(simulations, seed, scenario):
    """Run a Monte Carlo simulation and measure its execution time."""

    start_time = perf_counter()

    result = evaluate_postflop(
        scenario["hole_cards"],
        scenario["community_cards"],
        num_opponents=scenario["num_opponents"],
        samples=simulations,
        seed=seed,
        method="monte_carlo",
        time_limit=30.0,
        max_attempts=simulations * 10,
    )

    elapsed_time = perf_counter() - start_time

    return {
        "requested_samples": simulations,
        "completed_samples": result.samples,
        "equity": result.showdown_equity,
        "execution_time": elapsed_time,
        "standard_error": result.equity_standard_error,
        "budget_exhausted": result.budget_exhausted,
    }

def main():
    print("\nMonte Carlo Simulation Benchmark")
    print("=" * 75)

    for scenario in TEST_SCENARIOS:
        print(f"\nScenario: {scenario['name']}")
        print("-" * 75)

        for simulations in SIMULATION_COUNTS:
            equities = []
            execution_times = []
            completed_samples = []

            for trial in range(NUM_TRIALS):
                seed = RANDOM_SEED + trial

                result = run_benchmark(simulations, seed, scenario)

                equities.append(result["equity"])
                execution_times.append(result["execution_time"])
                completed_samples.append(result["completed_samples"])

            average_equity = sum(equities) / NUM_TRIALS
            equity_std_dev = stdev(equities)
            average_time = sum(execution_times) / NUM_TRIALS

            print(f"\nSimulations per trial: {simulations}")
            print(f"Number of trials: {NUM_TRIALS}")
            print(f"Average estimated equity: {average_equity:.2%}")
            print(f"Equity standard deviation: {equity_std_dev:.2%}")
            print(f"Minimum estimated equity: {min(equities):.2%}")
            print(f"Maximum estimated equity: {max(equities):.2%}")
            print(f"Average execution time: {average_time:.4f} seconds")
            print(f"Completed samples: {min(completed_samples)}–{max(completed_samples)}")


if __name__ == "__main__":
    main()