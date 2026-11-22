
# Monte Carlo Simulation — Benchmarking and Validation

## Overview

This module benchmarks and validates the existing Monte Carlo equity estimator used by Team J's Texas Hold'em poker bot.

The core equity estimation algorithm is implemented in `feature/evaluate_hand/postflop_evaluator.py`. This module focuses on evaluating its accuracy, consistency, and computational performance rather than reimplementing the estimator.

## Files

- `benchmark.py` — Runs repeated Monte Carlo experiments and measures equity estimates, execution time, variability, and completed samples.
- `test_monte_carlo.py` — Validates the evaluator using known poker outcomes, reproducibility tests, and comparisons against exact equity.

## Benchmark Methodology

The benchmark evaluates five simulation counts:

- 100
- 500
- 1,000
- 5,000
- 100,000

Each configuration is repeated 10 times using reproducible random seeds.

Three poker scenarios are tested:

1. Flop — 1 opponent
2. Flop — 3 opponents
3. Turn — 3 opponents

The benchmark measures:

- Average estimated showdown equity
- Standard deviation of equity estimates
- Minimum and maximum estimated equity
- Average execution time
- Actual number of completed simulations

Monte Carlo mode is explicitly selected to avoid substituting exact enumeration.

The offline benchmark uses an extended time limit and sets `max_attempts` to ten times the requested simulation count.

## Benchmark Results

The following measurements were collected during development. Execution times are machine-dependent.

### Flop — 1 Opponent

| Simulations | Average Equity | Standard Deviation | Average Time |
|---|---|---|---|
| 100 | 78.10% | 2.87% | 4.1 ms |
| 500 | 76.01% | 1.83% | 7.9 ms |
| 1,000 | 76.59% | 1.08% | 11.7 ms |
| 5,000 | 76.53% | 0.62% | 60.8 ms |
| 100,000 | 76.42% | 0.13% | 1,145.1 ms |

### Flop — 3 Opponents

| Simulations | Average Equity | Standard Deviation | Average Time |
|---|---|---|---|
| 100 | 56.88% | 4.27% | 18.6 ms |
| 500 | 57.64% | 2.80% | 21.0 ms |
| 1,000 | 58.25% | 1.35% | 24.1 ms |
| 5,000 | 58.04% | 0.90% | 130.6 ms |

### Turn — 3 Opponents

| Simulations | Average Equity | Standard Deviation | Average Time |
|---|---|---|---|
| 100 | 41.50% | 5.25% | 17.5 ms |
| 500 | 40.08% | 2.55% | 15.2 ms |
| 1,000 | 39.88% | 1.54% | 18.7 ms |
| 5,000 | 39.27% | 0.86% | 58.1 ms |

The 100,000-simulation experiments initially completed fewer samples than requested in the multi-opponent scenarios because of the default attempt limit. Increasing `max_attempts` allowed all requested samples to complete.

## Correctness Tests

Five automated tests were implemented:

1. **Guaranteed win:** An unbeatable royal flush produces 100% equity.
2. **Guaranteed tie:** Four players sharing a royal flush split the pot equally, producing 25% equity.
3. **Reproducibility:** Identical inputs and random seeds produce identical equity estimates.
4. **Monte Carlo versus exact equity:** A 1,000-sample Monte Carlo estimate is compared with exact enumeration for a heads-up river scenario.
5. **Guaranteed loss:** A restricted opponent range containing a royal flush produces 0% equity for the hero.

All five tests passed during development.

For the exact-equity comparison:

- Exact equity: 39.24%
- Monte Carlo equity: 38.45%
- Absolute error: 0.79 percentage points

This is one test scenario and does not establish a universal accuracy guarantee.

## Running the Benchmark

From the repository root:

```powershell
python -m feature.monte_carlo.benchmark
```

## Running the Correctness Tests

From the repository root:

```powershell
python -m feature.monte_carlo.test_monte_carlo
```

## Findings and Recommendation

Increasing the simulation count generally reduced the variability of estimated equity.

In the tested scenarios, increasing from 500 to 1,000 simulations improved consistency while adding relatively little execution time.

A potential improvement is to increase the live strategy's postflop simulation count from 500 to 1,000.

## Limitations

- Only three benchmark scenarios were tested.
- Each configuration used 10 trials.
- Results depend on the tested cards, opponent counts, and hardware.
- The benchmark uses uniform opponent ranges.
- Large-sample Monte Carlo results are approximations, not exact equity.
- The current experiments do not establish improved tournament performance or win rates.
- Additional testing is needed before recommending a universal simulation count.

## Contribution

This module provides an automated benchmarking and correctness-validation framework for the team's existing Monte Carlo equity estimator. It supports reproducible experiments, identifies simulation-budget limitations, and provides measurements to inform future strategy decisions.
