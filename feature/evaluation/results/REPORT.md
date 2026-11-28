# Evaluation & Experiments Report

Generated 2026-11-28 13:25 by `python -m feature.evaluation.report` from the CSV files in this folder. Every number below comes from recorded games.

## Methodology

- **Engine.** Games run on the course server's own rules engine (`app/engine.py`,
  imported unchanged) inside one Python process, driven exactly as `app/server.py`
  drives it: each seat receives the same state snapshot a websocket bot would (its own
  hole cards only) and acts on its turn. Teammates' strategies are called unchanged.
- **Reproducibility.** Each game has a seed. The deck is shuffled by a random generator
  seeded with it, so a seed deals the same cards whatever the strategies do; Python's
  global random is re-seeded per game; strategy-specific randomness, including the seed
  of every postflop Monte Carlo evaluation made by the Team J strategies, comes from a
  generator seeded per seat.
- **Seat rotation.** Each seed is played once per seating, shifting every strategy one
  seat each time, so all strategies play all seats with the same cards.
- **Games.** Every game starts with fresh stacks; the dealer button moves every hand.
  A game ends after the configured number of hands or when one player has all the chips.
- **Metrics.** net = chips after the hand minus chips before; BB/100 = big blinds won per
  100 hands dealt, pooled over all hands; game win = finishing with the most chips
  (shared on ties); showdown = more than one player left when the pot is paid.
  Decision time is wall-clock time of the strategy's decision function.
- **Uncertainty.** BB/100 intervals use a ratio estimator with each seed (all its seat
  rotations together) as one independent unit. Baseline-vs-improved comparisons are
  paired per seed and use a paired t interval; a difference is called significant when
  its 95% interval excludes zero.
- **Method check.** `aa_sanity` seats two identical strategies; with seat rotation their
  difference must be exactly zero, which verifies the seeding and rotation.

## Strategies tested

- `call_station`: Calls any bet, otherwise checks (the server's demo bot).
- `raise_bot`: Teammate raise bot (feature/opponent_model/raise_bot.py).
- `random`: Uniformly random legal action; raises are minimum raises.
- `staged_bot`: Live bot policy (feature/ai_strategy/strategy.py): separate preflop/flop/turn/river rules with sized raises, opponent stats.
- `staged_bot_no_model`: Live bot policy with opponent stats switched off.
- `street_bot`: Street-by-street rule bot (feature/ai_strategy/j_poker_bot_peter.py): hand groups preflop, value bets and semi-bluffs, opponent stats.
- `street_bot_no_model`: Street-by-street rule bot with opponent stats switched off.
- `team_bot`: Team J baseline (j_poker_bot/poker_ai.py): equity vs pot odds, call margin from opponent stats, never raises.
- `team_bot_no_model`: Team J baseline with opponent stats switched off.

## Results by experiment

### aa_sanity

Method check: two identical call stations heads-up. With seat rotation each plays the other's cards, so their paired difference must be exactly zero.

- Seats: call_station_A, call_station_B
- 20 seeds (from 1) x 2 seat rotation(s) = 40 games; 40 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 4000 hands played, 100.0 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| call_station_A | 40 | 4000 | 0.0 | 0.0 | 0.0 | 0.516 | 0.5 | 1.0 | 0.516 | 0.002 | 0 |
| call_station_B | 40 | 4000 | 0.0 | 0.0 | 0.0 | 0.516 | 0.5 | 1.0 | 0.516 | 0.002 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station_A | 16000 | 0.0 | 0.875 | 0.125 | 0.0 |
| call_station_B | 16000 | 0.0 | 0.875 | 0.125 | 0.0 |

Observations:

- **call_station_A**: +0.0 BB/100 (95% CI +0.0 to +0.0), not distinguishable from break-even (95% CI includes 0). Reached showdown in 100.0% of hands and won 51.6% of those showdowns. Actions: fold 0.0%, check 87.5%, call 12.5%, raise 0.0% of 16000 decisions. It never raised.
- **call_station_B**: +0.0 BB/100 (95% CI +0.0 to +0.0), not distinguishable from break-even (95% CI includes 0). Reached showdown in 100.0% of hands and won 51.6% of those showdowns. Actions: fold 0.0%, check 87.5%, call 12.5%, raise 0.0% of 16000 decisions. It never raised.

![BB/100 - aa_sanity](aa_sanity/bb100_chart.png)
![Average chip profit per game - aa_sanity](aa_sanity/chip_profit_chart.png)
![Win rates - aa_sanity](aa_sanity/win_rate_chart.png)
![BB/100 trend - aa_sanity](aa_sanity/trend_chart.png)

### field_baseline

Baseline: Team J baseline (poker_ai, never raises) WITHOUT opponent stats against the available opponents. Pair with field_model and the field_staged / field_street experiments (same seeds, seats and opponents).

- Seats: team_bot_no_model, call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 9710 hands played, 97.1 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| team_bot_no_model | 100 | 9648 | 27.69 | 9.735 | 534.3 | 0.309 | 0.3 | 0.544 | 0.555 | 16.866 | 0 |
| raise_bot | 100 | 6217 | 12.94 | 14.594 | 160.9 | 0.534 | 0.33 | 0.848 | 0.45 | 0.004 | 14 |
| call_station | 100 | 6338 | 4.722 | 16.989 | 59.85 | 0.464 | 0.3 | 1.0 | 0.464 | 0.004 | 0 |
| random | 100 | 3324 | -113.576 | 25.903 | -755.05 | 0.251 | 0.07 | 0.573 | 0.414 | 0.006 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 31873 | 0.0 | 0.573 | 0.427 | 0.0 |
| raise_bot | 24387 | 0.0 | 0.393 | 0.114 | 0.493 |
| random | 10631 | 0.129 | 0.313 | 0.129 | 0.428 |
| team_bot_no_model | 31805 | 0.136 | 0.546 | 0.318 | 0.0 |

Observations:

- **team_bot_no_model**: +27.7 BB/100 (95% CI +18.0 to +37.4), a winning result (95% CI above 0). Reached showdown in 54.4% of hands and won 55.5% of those showdowns. Actions: fold 13.6%, check 54.6%, call 31.8%, raise 0.0% of 31805 decisions. It never raised.
- **raise_bot**: +12.9 BB/100 (95% CI -1.7 to +27.5), not distinguishable from break-even (95% CI includes 0). Reached showdown in 84.8% of hands and won 45.0% of those showdowns. Actions: fold 0.0%, check 39.3%, call 11.4%, raise 49.3% of 24387 decisions. 14 actions were rejected by the engine.
- **call_station**: +4.7 BB/100 (95% CI -12.3 to +21.7), not distinguishable from break-even (95% CI includes 0). Reached showdown in 100.0% of hands and won 46.4% of those showdowns. Actions: fold 0.0%, check 57.3%, call 42.7%, raise 0.0% of 31873 decisions. It never raised.
- **random**: -113.6 BB/100 (95% CI -139.5 to -87.7), a losing result (95% CI below 0). Reached showdown in 57.3% of hands and won 41.4% of those showdowns. Actions: fold 12.9%, check 31.3%, call 12.9%, raise 42.8% of 10631 decisions.

![BB/100 - field_baseline](field_baseline/bb100_chart.png)
![Average chip profit per game - field_baseline](field_baseline/chip_profit_chart.png)
![Win rates - field_baseline](field_baseline/win_rate_chart.png)
![BB/100 trend - field_baseline](field_baseline/trend_chart.png)

### field_model

Team J baseline (poker_ai, never raises) WITH opponent stats (call margin adjusted per bettor). Same seeds, seats and opponents as field_baseline.

- Seats: team_bot, call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 9523 hands played, 95.2 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| team_bot | 100 | 9354 | 32.446 | 11.277 | 607.0 | 0.332 | 0.28 | 0.594 | 0.546 | 17.514 | 0 |
| raise_bot | 100 | 6002 | 10.197 | 19.328 | 122.4 | 0.518 | 0.33 | 0.876 | 0.451 | 0.004 | 14 |
| call_station | 100 | 6210 | 0.479 | 16.66 | 5.95 | 0.455 | 0.32 | 0.999 | 0.454 | 0.004 | 0 |
| random | 100 | 3461 | -106.234 | 23.858 | -735.35 | 0.249 | 0.07 | 0.575 | 0.418 | 0.007 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 31149 | 0.0 | 0.573 | 0.427 | 0.0 |
| raise_bot | 24017 | 0.0 | 0.39 | 0.114 | 0.496 |
| random | 11102 | 0.13 | 0.314 | 0.13 | 0.427 |
| team_bot | 32576 | 0.114 | 0.548 | 0.338 | 0.0 |

Observations:

- **team_bot**: +32.4 BB/100 (95% CI +21.2 to +43.7), a winning result (95% CI above 0). Reached showdown in 59.4% of hands and won 54.6% of those showdowns. Actions: fold 11.4%, check 54.8%, call 33.8%, raise 0.0% of 32576 decisions. It never raised.
- **raise_bot**: +10.2 BB/100 (95% CI -9.1 to +29.5), not distinguishable from break-even (95% CI includes 0). Reached showdown in 87.6% of hands and won 45.1% of those showdowns. Actions: fold 0.0%, check 39.0%, call 11.4%, raise 49.6% of 24017 decisions. 14 actions were rejected by the engine.
- **call_station**: +0.5 BB/100 (95% CI -16.2 to +17.1), not distinguishable from break-even (95% CI includes 0). Reached showdown in 99.9% of hands and won 45.4% of those showdowns. Actions: fold 0.0%, check 57.3%, call 42.7%, raise 0.0% of 31149 decisions. It never raised.
- **random**: -106.2 BB/100 (95% CI -130.1 to -82.4), a losing result (95% CI below 0). Reached showdown in 57.5% of hands and won 41.8% of those showdowns. Actions: fold 13.0%, check 31.4%, call 13.0%, raise 42.7% of 11102 decisions.

![BB/100 - field_model](field_model/bb100_chart.png)
![Average chip profit per game - field_model](field_model/chip_profit_chart.png)
![Win rates - field_model](field_model/win_rate_chart.png)
![BB/100 trend - field_model](field_model/trend_chart.png)

### field_staged

Improved: the live bot's staged policy (feature/ai_strategy/strategy.py, raises) WITH opponent stats. Same seeds, seats and opponents as field_baseline and field_model.

- Seats: staged_bot, call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 3048 hands played, 30.5 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| staged_bot | 100 | 2405 | 481.892 | 81.575 | 2317.9 | 0.307 | 0.83 | 0.42 | 0.568 | 14.738 | 8 |
| call_station | 100 | 2240 | -170.96 | 78.566 | -765.9 | 0.468 | 0.07 | 0.971 | 0.453 | 0.003 | 1 |
| raise_bot | 100 | 1730 | -181.329 | 90.452 | -627.4 | 0.505 | 0.09 | 0.937 | 0.471 | 0.003 | 12 |
| random | 100 | 2175 | -212.552 | 56.738 | -924.6 | 0.268 | 0.01 | 0.51 | 0.484 | 0.006 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 11623 | 0.0 | 0.459 | 0.541 | 0.0 |
| raise_bot | 7650 | 0.0 | 0.336 | 0.173 | 0.491 |
| random | 6986 | 0.146 | 0.292 | 0.147 | 0.415 |
| staged_bot | 6918 | 0.178 | 0.394 | 0.298 | 0.131 |

Observations:

- **staged_bot**: +481.9 BB/100 (95% CI +400.3 to +563.5), a winning result (95% CI above 0). Reached showdown in 42.0% of hands and won 56.8% of those showdowns. Actions: fold 17.8%, check 39.4%, call 29.8%, raise 13.1% of 6918 decisions. 8 actions were rejected by the engine.
- **call_station**: -171.0 BB/100 (95% CI -249.5 to -92.4), a losing result (95% CI below 0). Reached showdown in 97.1% of hands and won 45.3% of those showdowns. Actions: fold 0.0%, check 45.9%, call 54.1%, raise 0.0% of 11623 decisions. It never raised. 1 action was rejected by the engine.
- **raise_bot**: -181.3 BB/100 (95% CI -271.8 to -90.9), a losing result (95% CI below 0). Reached showdown in 93.7% of hands and won 47.1% of those showdowns. Actions: fold 0.0%, check 33.6%, call 17.3%, raise 49.1% of 7650 decisions. 12 actions were rejected by the engine.
- **random**: -212.6 BB/100 (95% CI -269.3 to -155.8), a losing result (95% CI below 0). Reached showdown in 51.0% of hands and won 48.4% of those showdowns. Actions: fold 14.6%, check 29.2%, call 14.7%, raise 41.5% of 6986 decisions.

![BB/100 - field_staged](field_staged/bb100_chart.png)
![Average chip profit per game - field_staged](field_staged/chip_profit_chart.png)
![Win rates - field_staged](field_staged/win_rate_chart.png)
![BB/100 trend - field_staged](field_staged/trend_chart.png)

### field_staged_1000

Monte Carlo budget: the staged policy with 1000 postflop samples instead of the bot's 500 (the change suggested in feature/monte_carlo/README.md). Pair with field_staged.

- Seats: staged_bot_1000 (staged_bot, {'samples': 1000}), call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 3015 hands played, 30.1 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| staged_bot_1000 | 100 | 2255 | 496.674 | 75.308 | 2240.0 | 0.292 | 0.81 | 0.411 | 0.584 | 23.813 | 9 |
| raise_bot | 100 | 1787 | -154.085 | 84.51 | -550.7 | 0.505 | 0.12 | 0.941 | 0.474 | 0.003 | 13 |
| call_station | 100 | 2325 | -164.28 | 78.955 | -763.9 | 0.469 | 0.06 | 0.967 | 0.451 | 0.003 | 1 |
| random | 100 | 2131 | -217.128 | 68.19 | -925.4 | 0.262 | 0.01 | 0.515 | 0.474 | 0.006 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 12044 | 0.0 | 0.456 | 0.544 | 0.0 |
| raise_bot | 7910 | 0.0 | 0.337 | 0.172 | 0.491 |
| random | 6819 | 0.146 | 0.289 | 0.147 | 0.418 |
| staged_bot_1000 | 6397 | 0.189 | 0.385 | 0.292 | 0.134 |

Observations:

- **staged_bot_1000**: +496.7 BB/100 (95% CI +421.4 to +572.0), a winning result (95% CI above 0). Reached showdown in 41.1% of hands and won 58.4% of those showdowns. Actions: fold 18.9%, check 38.5%, call 29.2%, raise 13.4% of 6397 decisions. 9 actions were rejected by the engine.
- **raise_bot**: -154.1 BB/100 (95% CI -238.6 to -69.6), a losing result (95% CI below 0). Reached showdown in 94.1% of hands and won 47.4% of those showdowns. Actions: fold 0.0%, check 33.7%, call 17.2%, raise 49.1% of 7910 decisions. 13 actions were rejected by the engine.
- **call_station**: -164.3 BB/100 (95% CI -243.2 to -85.3), a losing result (95% CI below 0). Reached showdown in 96.7% of hands and won 45.1% of those showdowns. Actions: fold 0.0%, check 45.6%, call 54.4%, raise 0.0% of 12044 decisions. It never raised. 1 action was rejected by the engine.
- **random**: -217.1 BB/100 (95% CI -285.3 to -148.9), a losing result (95% CI below 0). Reached showdown in 51.5% of hands and won 47.4% of those showdowns. Actions: fold 14.6%, check 28.9%, call 14.7%, raise 41.8% of 6819 decisions.

![BB/100 - field_staged_1000](field_staged_1000/bb100_chart.png)
![Average chip profit per game - field_staged_1000](field_staged_1000/chip_profit_chart.png)
![Win rates - field_staged_1000](field_staged_1000/win_rate_chart.png)
![BB/100 trend - field_staged_1000](field_staged_1000/trend_chart.png)

### field_staged_no_model

The live bot's staged policy WITHOUT opponent stats. Pair with field_staged to measure the opponent model on the policy that actually plays.

- Seats: staged_bot_no_model, call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 3307 hands played, 33.1 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| staged_bot_no_model | 100 | 2542 | 448.466 | 82.226 | 2280.0 | 0.295 | 0.82 | 0.388 | 0.597 | 14.548 | 8 |
| call_station | 100 | 2451 | -148.817 | 75.807 | -729.5 | 0.479 | 0.07 | 0.965 | 0.46 | 0.003 | 2 |
| raise_bot | 100 | 1881 | -166.614 | 81.02 | -626.8 | 0.515 | 0.1 | 0.928 | 0.478 | 0.003 | 13 |
| random | 100 | 2302 | -200.63 | 56.597 | -923.7 | 0.272 | 0.01 | 0.521 | 0.471 | 0.005 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 12588 | 0.0 | 0.461 | 0.539 | 0.0 |
| raise_bot | 8200 | 0.0 | 0.341 | 0.169 | 0.49 |
| random | 7326 | 0.142 | 0.298 | 0.142 | 0.418 |
| staged_bot_no_model | 7120 | 0.196 | 0.386 | 0.285 | 0.134 |

Observations:

- **staged_bot_no_model**: +448.5 BB/100 (95% CI +366.2 to +530.7), a winning result (95% CI above 0). Reached showdown in 38.8% of hands and won 59.7% of those showdowns. Actions: fold 19.6%, check 38.6%, call 28.5%, raise 13.4% of 7120 decisions. 8 actions were rejected by the engine.
- **call_station**: -148.8 BB/100 (95% CI -224.6 to -73.0), a losing result (95% CI below 0). Reached showdown in 96.5% of hands and won 46.0% of those showdowns. Actions: fold 0.0%, check 46.1%, call 53.9%, raise 0.0% of 12588 decisions. It never raised. 2 actions were rejected by the engine.
- **raise_bot**: -166.6 BB/100 (95% CI -247.6 to -85.6), a losing result (95% CI below 0). Reached showdown in 92.8% of hands and won 47.8% of those showdowns. Actions: fold 0.0%, check 34.1%, call 16.9%, raise 49.0% of 8200 decisions. 13 actions were rejected by the engine.
- **random**: -200.6 BB/100 (95% CI -257.2 to -144.0), a losing result (95% CI below 0). Reached showdown in 52.1% of hands and won 47.1% of those showdowns. Actions: fold 14.2%, check 29.8%, call 14.2%, raise 41.8% of 7326 decisions.

![BB/100 - field_staged_no_model](field_staged_no_model/bb100_chart.png)
![Average chip profit per game - field_staged_no_model](field_staged_no_model/chip_profit_chart.png)
![Win rates - field_staged_no_model](field_staged_no_model/win_rate_chart.png)
![BB/100 trend - field_staged_no_model](field_staged_no_model/trend_chart.png)

### field_street

Improved (alternative): the street-by-street rule bot (feature/ai_strategy/j_poker_bot_peter.py, raises) WITH opponent stats. Same seeds, seats and opponents as field_baseline.

- Seats: street_bot, call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 4326 hands played, 43.3 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| street_bot | 100 | 2968 | 301.297 | 64.475 | 1788.5 | 0.31 | 0.7 | 0.319 | 0.569 | 55.695 | 29 |
| call_station | 100 | 2597 | -73.679 | 62.42 | -382.69 | 0.54 | 0.17 | 0.918 | 0.499 | 0.003 | 1 |
| raise_bot | 100 | 1823 | -141.078 | 82.916 | -514.37 | 0.574 | 0.11 | 0.839 | 0.492 | 0.003 | 16 |
| random | 100 | 3051 | -146.09 | 38.403 | -891.44 | 0.398 | 0.02 | 0.425 | 0.504 | 0.006 | 2 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 12311 | 0.0 | 0.462 | 0.538 | 0.0 |
| raise_bot | 7259 | 0.0 | 0.33 | 0.178 | 0.492 |
| random | 7966 | 0.15 | 0.286 | 0.152 | 0.412 |
| street_bot | 6895 | 0.238 | 0.34 | 0.165 | 0.257 |

Observations:

- **street_bot**: +301.3 BB/100 (95% CI +236.8 to +365.8), a winning result (95% CI above 0). Reached showdown in 31.9% of hands and won 56.9% of those showdowns. Actions: fold 23.8%, check 34.0%, call 16.5%, raise 25.7% of 6895 decisions. 29 actions were rejected by the engine.
- **call_station**: -73.7 BB/100 (95% CI -136.1 to -11.3), a losing result (95% CI below 0). Reached showdown in 91.8% of hands and won 49.9% of those showdowns. Actions: fold 0.0%, check 46.2%, call 53.8%, raise 0.0% of 12311 decisions. It never raised. 1 action was rejected by the engine.
- **raise_bot**: -141.1 BB/100 (95% CI -224.0 to -58.2), a losing result (95% CI below 0). Reached showdown in 83.9% of hands and won 49.2% of those showdowns. Actions: fold 0.0%, check 33.0%, call 17.8%, raise 49.2% of 7259 decisions. 16 actions were rejected by the engine.
- **random**: -146.1 BB/100 (95% CI -184.5 to -107.7), a losing result (95% CI below 0). Reached showdown in 42.5% of hands and won 50.4% of those showdowns. Actions: fold 15.0%, check 28.6%, call 15.2%, raise 41.2% of 7966 decisions. 2 actions were rejected by the engine.

![BB/100 - field_street](field_street/bb100_chart.png)
![Average chip profit per game - field_street](field_street/chip_profit_chart.png)
![Win rates - field_street](field_street/win_rate_chart.png)
![BB/100 trend - field_street](field_street/trend_chart.png)

### field_street_no_model

The street-by-street rule bot WITHOUT opponent stats. Pair with field_street.

- Seats: street_bot_no_model, call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 4242 hands played, 42.4 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| street_bot_no_model | 100 | 2910 | 284.545 | 70.258 | 1656.05 | 0.299 | 0.67 | 0.302 | 0.579 | 53.693 | 26 |
| call_station | 100 | 2559 | -64.945 | 57.744 | -332.39 | 0.536 | 0.18 | 0.917 | 0.494 | 0.003 | 1 |
| raise_bot | 100 | 1736 | -118.41 | 87.033 | -411.12 | 0.577 | 0.14 | 0.838 | 0.495 | 0.003 | 15 |
| random | 100 | 3151 | -144.802 | 36.061 | -912.54 | 0.392 | 0.01 | 0.436 | 0.489 | 0.006 | 1 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 12179 | 0.0 | 0.459 | 0.541 | 0.0 |
| raise_bot | 6974 | 0.0 | 0.321 | 0.186 | 0.493 |
| random | 8329 | 0.146 | 0.289 | 0.148 | 0.417 |
| street_bot_no_model | 6664 | 0.251 | 0.326 | 0.166 | 0.257 |

Observations:

- **street_bot_no_model**: +284.5 BB/100 (95% CI +214.3 to +354.8), a winning result (95% CI above 0). Reached showdown in 30.2% of hands and won 57.9% of those showdowns. Actions: fold 25.1%, check 32.6%, call 16.6%, raise 25.7% of 6664 decisions. 26 actions were rejected by the engine.
- **call_station**: -64.9 BB/100 (95% CI -122.7 to -7.2), a losing result (95% CI below 0). Reached showdown in 91.7% of hands and won 49.4% of those showdowns. Actions: fold 0.0%, check 45.9%, call 54.1%, raise 0.0% of 12179 decisions. It never raised. 1 action was rejected by the engine.
- **raise_bot**: -118.4 BB/100 (95% CI -205.4 to -31.4), a losing result (95% CI below 0). Reached showdown in 83.8% of hands and won 49.5% of those showdowns. Actions: fold 0.0%, check 32.1%, call 18.6%, raise 49.3% of 6974 decisions. 15 actions were rejected by the engine.
- **random**: -144.8 BB/100 (95% CI -180.9 to -108.7), a losing result (95% CI below 0). Reached showdown in 43.6% of hands and won 48.9% of those showdowns. Actions: fold 14.6%, check 28.9%, call 14.8%, raise 41.7% of 8329 decisions. 1 action was rejected by the engine.

![BB/100 - field_street_no_model](field_street_no_model/bb100_chart.png)
![Average chip profit per game - field_street_no_model](field_street_no_model/chip_profit_chart.png)
![Win rates - field_street_no_model](field_street_no_model/win_rate_chart.png)
![BB/100 trend - field_street_no_model](field_street_no_model/trend_chart.png)

### head_to_head

Team J bot with and without opponent stats at the same table, with a call station and a raise bot.

- Seats: team_bot, team_bot_no_model, call_station, raise_bot (raise_bot, {'raise_chance': 0.5})
- 25 seeds (from 2000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 10000 hands played, 100.0 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| team_bot | 100 | 9945 | 17.959 | 6.297 | 357.2 | 0.228 | 0.26 | 0.456 | 0.5 | 15.71 | 0 |
| team_bot_no_model | 100 | 9737 | 15.734 | 8.518 | 306.4 | 0.229 | 0.3 | 0.465 | 0.493 | 15.55 | 0 |
| call_station | 100 | 6631 | -20.084 | 12.71 | -266.35 | 0.427 | 0.25 | 1.0 | 0.427 | 0.004 | 0 |
| raise_bot | 100 | 6410 | -30.987 | 15.424 | -397.25 | 0.479 | 0.19 | 0.898 | 0.42 | 0.004 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 31707 | 0.0 | 0.627 | 0.373 | 0.0 |
| raise_bot | 24425 | 0.0 | 0.412 | 0.092 | 0.496 |
| team_bot | 26904 | 0.201 | 0.573 | 0.226 | 0.0 |
| team_bot_no_model | 28890 | 0.18 | 0.596 | 0.224 | 0.0 |

Observations:

- **team_bot**: +18.0 BB/100 (95% CI +11.7 to +24.3), a winning result (95% CI above 0). Reached showdown in 45.6% of hands and won 50.0% of those showdowns. Actions: fold 20.1%, check 57.3%, call 22.6%, raise 0.0% of 26904 decisions. It never raised.
- **team_bot_no_model**: +15.7 BB/100 (95% CI +7.2 to +24.3), a winning result (95% CI above 0). Reached showdown in 46.5% of hands and won 49.3% of those showdowns. Actions: fold 18.0%, check 59.6%, call 22.4%, raise 0.0% of 28890 decisions. It never raised.
- **call_station**: -20.1 BB/100 (95% CI -32.8 to -7.4), a losing result (95% CI below 0). Reached showdown in 100.0% of hands and won 42.7% of those showdowns. Actions: fold 0.0%, check 62.7%, call 37.3%, raise 0.0% of 31707 decisions. It never raised.
- **raise_bot**: -31.0 BB/100 (95% CI -46.4 to -15.6), a losing result (95% CI below 0). Reached showdown in 89.8% of hands and won 42.0% of those showdowns. Actions: fold 0.0%, check 41.2%, call 9.2%, raise 49.6% of 24425 decisions.

![BB/100 - head_to_head](head_to_head/bb100_chart.png)
![Average chip profit per game - head_to_head](head_to_head/chip_profit_chart.png)
![Win rates - head_to_head](head_to_head/win_rate_chart.png)
![BB/100 trend - head_to_head](head_to_head/trend_chart.png)

### head_to_head_ai_strategies

The two raising strategies at the same table, both with opponent stats: the staged policy (strategy.py, used by the live bot) and the street-by-street rule bot (j_poker_bot_peter.py), with a call station and a raise bot.

- Seats: staged_bot, street_bot, call_station, raise_bot (raise_bot, {'raise_chance': 0.5})
- 25 seeds (from 2000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 2657 hands played, 26.6 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| staged_bot | 100 | 2467 | 283.745 | 93.415 | 1400.0 | 0.428 | 0.6 | 0.429 | 0.553 | 14.711 | 7 |
| street_bot | 100 | 2395 | 83.507 | 67.98 | 400.0 | 0.295 | 0.35 | 0.423 | 0.544 | 58.782 | 9 |
| call_station | 100 | 1218 | -410.509 | 123.462 | -1000.0 | 0.477 | 0.0 | 0.92 | 0.431 | 0.004 | 0 |
| raise_bot | 100 | 929 | -430.571 | 141.302 | -800.0 | 0.533 | 0.05 | 0.913 | 0.488 | 0.004 | 4 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 5650 | 0.0 | 0.499 | 0.501 | 0.0 |
| raise_bot | 3661 | 0.0 | 0.326 | 0.176 | 0.498 |
| staged_bot | 6515 | 0.144 | 0.423 | 0.296 | 0.136 |
| street_bot | 6553 | 0.187 | 0.453 | 0.099 | 0.26 |

Observations:

- **staged_bot**: +283.7 BB/100 (95% CI +190.3 to +377.2), a winning result (95% CI above 0). Reached showdown in 42.9% of hands and won 55.3% of those showdowns. Actions: fold 14.4%, check 42.3%, call 29.6%, raise 13.6% of 6515 decisions. 7 actions were rejected by the engine.
- **street_bot**: +83.5 BB/100 (95% CI +15.5 to +151.5), a winning result (95% CI above 0). Reached showdown in 42.3% of hands and won 54.4% of those showdowns. Actions: fold 18.7%, check 45.3%, call 9.9%, raise 26.0% of 6553 decisions. 9 actions were rejected by the engine.
- **call_station**: -410.5 BB/100 (95% CI -534.0 to -287.0), a losing result (95% CI below 0). Reached showdown in 92.0% of hands and won 43.1% of those showdowns. Actions: fold 0.0%, check 49.9%, call 50.1%, raise 0.0% of 5650 decisions. It never raised.
- **raise_bot**: -430.6 BB/100 (95% CI -571.9 to -289.3), a losing result (95% CI below 0). Reached showdown in 91.3% of hands and won 48.8% of those showdowns. Actions: fold 0.0%, check 32.6%, call 17.6%, raise 49.8% of 3661 decisions. 4 actions were rejected by the engine.

![BB/100 - head_to_head_ai_strategies](head_to_head_ai_strategies/bb100_chart.png)
![Average chip profit per game - head_to_head_ai_strategies](head_to_head_ai_strategies/chip_profit_chart.png)
![Win rates - head_to_head_ai_strategies](head_to_head_ai_strategies/win_rate_chart.png)
![BB/100 trend - head_to_head_ai_strategies](head_to_head_ai_strategies/trend_chart.png)

### head_to_head_staged

The live bot's staged policy with and without opponent stats at the same table, with a call station and a raise bot.

- Seats: staged_bot, staged_bot_no_model, call_station, raise_bot (raise_bot, {'raise_chance': 0.5})
- 25 seeds (from 2000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 2114 hands played, 21.1 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| staged_bot | 100 | 2074 | 289.296 | 58.512 | 1200.0 | 0.294 | 0.55 | 0.414 | 0.568 | 13.856 | 3 |
| staged_bot_no_model | 100 | 2061 | 174.672 | 67.297 | 720.0 | 0.299 | 0.43 | 0.426 | 0.546 | 14.128 | 4 |
| raise_bot | 100 | 1141 | -403.155 | 95.703 | -920.0 | 0.493 | 0.02 | 0.945 | 0.463 | 0.004 | 0 |
| call_station | 100 | 1124 | -444.84 | 81.826 | -1000.0 | 0.42 | 0.0 | 1.0 | 0.42 | 0.004 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 5837 | 0.0 | 0.492 | 0.508 | 0.0 |
| raise_bot | 4557 | 0.0 | 0.359 | 0.145 | 0.496 |
| staged_bot | 5688 | 0.192 | 0.47 | 0.21 | 0.128 |
| staged_bot_no_model | 5988 | 0.175 | 0.492 | 0.199 | 0.134 |

Observations:

- **staged_bot**: +289.3 BB/100 (95% CI +230.8 to +347.8), a winning result (95% CI above 0). Reached showdown in 41.4% of hands and won 56.8% of those showdowns. Actions: fold 19.2%, check 47.0%, call 21.0%, raise 12.8% of 5688 decisions. 3 actions were rejected by the engine.
- **staged_bot_no_model**: +174.7 BB/100 (95% CI +107.4 to +242.0), a winning result (95% CI above 0). Reached showdown in 42.6% of hands and won 54.6% of those showdowns. Actions: fold 17.5%, check 49.2%, call 19.9%, raise 13.4% of 5988 decisions. 4 actions were rejected by the engine.
- **raise_bot**: -403.2 BB/100 (95% CI -498.9 to -307.5), a losing result (95% CI below 0). Reached showdown in 94.5% of hands and won 46.3% of those showdowns. Actions: fold 0.0%, check 35.9%, call 14.5%, raise 49.6% of 4557 decisions.
- **call_station**: -444.8 BB/100 (95% CI -526.7 to -363.0), a losing result (95% CI below 0). Reached showdown in 100.0% of hands and won 42.0% of those showdowns. Actions: fold 0.0%, check 49.2%, call 50.8%, raise 0.0% of 5837 decisions. It never raised.

![BB/100 - head_to_head_staged](head_to_head_staged/bb100_chart.png)
![Average chip profit per game - head_to_head_staged](head_to_head_staged/chip_profit_chart.png)
![Win rates - head_to_head_staged](head_to_head_staged/win_rate_chart.png)
![BB/100 trend - head_to_head_staged](head_to_head_staged/trend_chart.png)

### head_to_head_upgrade

Old baseline (poker_ai, never raises) and the live bot's staged policy at the same table, both with opponent stats, with a call station and a raise bot.

- Seats: team_bot, staged_bot, call_station, raise_bot (raise_bot, {'raise_chance': 0.5})
- 25 seeds (from 2000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 3937 hands played, 39.4 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| staged_bot | 100 | 2921 | 423.566 | 63.192 | 2474.47 | 0.279 | 0.87 | 0.502 | 0.475 | 16.991 | 3 |
| team_bot | 100 | 3932 | -103.976 | 27.735 | -817.67 | 0.308 | 0.04 | 0.547 | 0.563 | 16.899 | 0 |
| raise_bot | 100 | 2331 | -157.743 | 65.266 | -735.4 | 0.488 | 0.06 | 0.911 | 0.438 | 0.005 | 0 |
| call_station | 100 | 2200 | -209.409 | 61.401 | -921.4 | 0.445 | 0.03 | 1.0 | 0.445 | 0.004 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 10804 | 0.0 | 0.567 | 0.433 | 0.0 |
| raise_bot | 9036 | 0.0 | 0.396 | 0.104 | 0.5 |
| staged_bot | 8504 | 0.157 | 0.547 | 0.169 | 0.126 |
| team_bot | 12451 | 0.143 | 0.577 | 0.28 | 0.0 |

Observations:

- **staged_bot**: +423.6 BB/100 (95% CI +360.4 to +486.8), a winning result (95% CI above 0). Reached showdown in 50.2% of hands and won 47.5% of those showdowns. Actions: fold 15.7%, check 54.7%, call 16.9%, raise 12.6% of 8504 decisions. 3 actions were rejected by the engine.
- **team_bot**: -104.0 BB/100 (95% CI -131.7 to -76.2), a losing result (95% CI below 0). Reached showdown in 54.7% of hands and won 56.3% of those showdowns. Actions: fold 14.3%, check 57.7%, call 28.0%, raise 0.0% of 12451 decisions. It never raised.
- **raise_bot**: -157.7 BB/100 (95% CI -223.0 to -92.5), a losing result (95% CI below 0). Reached showdown in 91.1% of hands and won 43.8% of those showdowns. Actions: fold 0.0%, check 39.6%, call 10.4%, raise 50.0% of 9036 decisions.
- **call_station**: -209.4 BB/100 (95% CI -270.8 to -148.0), a losing result (95% CI below 0). Reached showdown in 100.0% of hands and won 44.5% of those showdowns. Actions: fold 0.0%, check 56.7%, call 43.3%, raise 0.0% of 10804 decisions. It never raised.

![BB/100 - head_to_head_upgrade](head_to_head_upgrade/bb100_chart.png)
![Average chip profit per game - head_to_head_upgrade](head_to_head_upgrade/chip_profit_chart.png)
![Win rates - head_to_head_upgrade](head_to_head_upgrade/win_rate_chart.png)
![BB/100 trend - head_to_head_upgrade](head_to_head_upgrade/trend_chart.png)

### heads_up_raise_bot

Team J bot heads-up against the raise bot, the most aggressive opponent available.

- Seats: team_bot, raise_bot (raise_bot, {'raise_chance': 0.5})
- 50 seeds (from 3000) x 2 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 6305 hands played, 63.0 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| team_bot | 100 | 6305 | 41.015 | 9.171 | 517.2 | 0.451 | 0.79 | 0.744 | 0.606 | 14.397 | 0 |
| raise_bot | 100 | 6305 | -41.015 | 9.171 | -517.2 | 0.578 | 0.21 | 0.744 | 0.433 | 0.005 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| raise_bot | 22612 | 0.0 | 0.427 | 0.07 | 0.503 |
| team_bot | 28423 | 0.057 | 0.49 | 0.453 | 0.0 |

Observations:

- **team_bot**: +41.0 BB/100 (95% CI +31.8 to +50.2), a winning result (95% CI above 0). Reached showdown in 74.4% of hands and won 60.6% of those showdowns. Actions: fold 5.7%, check 49.0%, call 45.3%, raise 0.0% of 28423 decisions. It never raised.
- **raise_bot**: -41.0 BB/100 (95% CI -50.2 to -31.8), a losing result (95% CI below 0). Reached showdown in 74.4% of hands and won 43.3% of those showdowns. Actions: fold 0.0%, check 42.7%, call 7.0%, raise 50.3% of 22612 decisions.

![BB/100 - heads_up_raise_bot](heads_up_raise_bot/bb100_chart.png)
![Average chip profit per game - heads_up_raise_bot](heads_up_raise_bot/chip_profit_chart.png)
![Win rates - heads_up_raise_bot](heads_up_raise_bot/win_rate_chart.png)
![BB/100 trend - heads_up_raise_bot](heads_up_raise_bot/trend_chart.png)

### heads_up_raise_bot_staged

The live bot's staged policy heads-up against the raise bot. Same seeds as heads_up_raise_bot.

- Seats: staged_bot, raise_bot (raise_bot, {'raise_chance': 0.5})
- 50 seeds (from 3000) x 2 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 568 hands played, 5.7 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| staged_bot | 100 | 568 | 633.803 | 149.839 | 720.0 | 0.444 | 0.86 | 0.743 | 0.597 | 13.528 | 2 |
| raise_bot | 100 | 568 | -633.803 | 149.839 | -720.0 | 0.636 | 0.14 | 0.743 | 0.509 | 0.004 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| raise_bot | 2049 | 0.0 | 0.354 | 0.173 | 0.473 |
| staged_bot | 2340 | 0.062 | 0.386 | 0.394 | 0.158 |

Observations:

- **staged_bot**: +633.8 BB/100 (95% CI +484.0 to +783.6), a winning result (95% CI above 0). Reached showdown in 74.3% of hands and won 59.7% of those showdowns. Actions: fold 6.2%, check 38.6%, call 39.4%, raise 15.8% of 2340 decisions. 2 actions were rejected by the engine.
- **raise_bot**: -633.8 BB/100 (95% CI -783.6 to -484.0), a losing result (95% CI below 0). Reached showdown in 74.3% of hands and won 50.9% of those showdowns. Actions: fold 0.0%, check 35.4%, call 17.3%, raise 47.3% of 2049 decisions.

![BB/100 - heads_up_raise_bot_staged](heads_up_raise_bot_staged/bb100_chart.png)
![Average chip profit per game - heads_up_raise_bot_staged](heads_up_raise_bot_staged/chip_profit_chart.png)
![Win rates - heads_up_raise_bot_staged](heads_up_raise_bot_staged/win_rate_chart.png)
![BB/100 trend - heads_up_raise_bot_staged](heads_up_raise_bot_staged/trend_chart.png)

### heads_up_raise_bot_street

The street-by-street rule bot heads-up against the raise bot. Same seeds as heads_up_raise_bot.

- Seats: street_bot, raise_bot (raise_bot, {'raise_chance': 0.5})
- 50 seeds (from 3000) x 2 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 1054 hands played, 10.5 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| street_bot | 100 | 1054 | 256.167 | 86.44 | 540.0 | 0.251 | 0.77 | 0.394 | 0.639 | 73.83 | 12 |
| raise_bot | 100 | 1054 | -256.167 | 86.44 | -540.0 | 0.803 | 0.23 | 0.394 | 0.499 | 0.004 | 7 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| raise_bot | 2282 | 0.0 | 0.246 | 0.28 | 0.473 |
| street_bot | 2863 | 0.223 | 0.332 | 0.186 | 0.259 |

Observations:

- **street_bot**: +256.2 BB/100 (95% CI +169.7 to +342.6), a winning result (95% CI above 0). Reached showdown in 39.4% of hands and won 63.9% of those showdowns. Actions: fold 22.3%, check 33.2%, call 18.6%, raise 25.9% of 2863 decisions. 12 actions were rejected by the engine.
- **raise_bot**: -256.2 BB/100 (95% CI -342.6 to -169.7), a losing result (95% CI below 0). Reached showdown in 39.4% of hands and won 49.9% of those showdowns. Actions: fold 0.0%, check 24.6%, call 28.0%, raise 47.3% of 2282 decisions. 7 actions were rejected by the engine.

![BB/100 - heads_up_raise_bot_street](heads_up_raise_bot_street/bb100_chart.png)
![Average chip profit per game - heads_up_raise_bot_street](heads_up_raise_bot_street/chip_profit_chart.png)
![Win rates - heads_up_raise_bot_street](heads_up_raise_bot_street/win_rate_chart.png)
![BB/100 trend - heads_up_raise_bot_street](heads_up_raise_bot_street/trend_chart.png)

## Baseline vs improved (paired comparisons)

Each row pairs the two strategies on the same seeds. Pairs combine all seat rotations of a seed unless pair_by says game. Difference = candidate - baseline.

**call_station_B_vs_call_station_A** (aa_sanity vs aa_sanity)

- call_station_B vs call_station_A on bb_per_100: mean difference +0.00 (95% CI +0.00 to +0.00) over 20 paired seeds; call_station_B did better in 0 of them; no statistically significant difference.
- call_station_B vs call_station_A on net: mean difference +0.00 (95% CI +0.00 to +0.00) over 20 paired seeds; call_station_B did better in 0 of them; no statistically significant difference.
- call_station_B vs call_station_A on game_win: mean difference +0.00 (95% CI +0.00 to +0.00) over 20 paired seeds; call_station_B did better in 0 of them; no statistically significant difference.

**field_model_vs_baseline** (field_baseline vs field_model)

- team_bot vs team_bot_no_model on bb_per_100: mean difference +3.59 (95% CI -4.55 to +11.73) over 25 paired seeds; team_bot did better in 14 of them; no statistically significant difference.
- team_bot vs team_bot_no_model on net: mean difference +72.70 (95% CI -72.67 to +218.07) over 25 paired seeds; team_bot did better in 15 of them; no statistically significant difference.
- team_bot vs team_bot_no_model on game_win: mean difference -0.02 (95% CI -0.09 to +0.05) over 25 paired seeds; team_bot did better in 4 of them; no statistically significant difference.

**field_staged_1000_vs_500** (field_staged vs field_staged_1000)

- staged_bot_1000 vs staged_bot on bb_per_100: mean difference +9.58 (95% CI -28.08 to +47.23) over 25 paired seeds; staged_bot_1000 did better in 14 of them; no statistically significant difference.
- staged_bot_1000 vs staged_bot on net: mean difference -77.90 (95% CI -192.54 to +36.74) over 25 paired seeds; staged_bot_1000 did better in 1 of them; no statistically significant difference.
- staged_bot_1000 vs staged_bot on game_win: mean difference -0.02 (95% CI -0.05 to +0.01) over 25 paired seeds; staged_bot_1000 did better in 0 of them; no statistically significant difference.

**field_staged_model_vs_no_model** (field_staged_no_model vs field_staged)

- staged_bot vs staged_bot_no_model on bb_per_100: mean difference +18.16 (95% CI -22.43 to +58.76) over 25 paired seeds; staged_bot did better in 12 of them; no statistically significant difference.
- staged_bot vs staged_bot_no_model on net: mean difference +37.90 (95% CI -149.89 to +225.69) over 25 paired seeds; staged_bot did better in 3 of them; no statistically significant difference.
- staged_bot vs staged_bot_no_model on game_win: mean difference +0.01 (95% CI -0.04 to +0.06) over 25 paired seeds; staged_bot did better in 3 of them; no statistically significant difference.

**field_staged_vs_baseline** (field_baseline vs field_staged)

- staged_bot vs team_bot_no_model on bb_per_100: mean difference +485.44 (95% CI +399.50 to +571.38) over 25 paired seeds; staged_bot did better in 25 of them; a statistically significant difference.
- staged_bot vs team_bot_no_model on net: mean difference +1783.60 (95% CI +1437.91 to +2129.29) over 25 paired seeds; staged_bot did better in 25 of them; a statistically significant difference.
- staged_bot vs team_bot_no_model on game_win: mean difference +0.53 (95% CI +0.41 to +0.65) over 25 paired seeds; staged_bot did better in 23 of them; a statistically significant difference.

**field_staged_vs_team_bot** (field_model vs field_staged)

- staged_bot vs team_bot on bb_per_100: mean difference +481.85 (95% CI +394.56 to +569.14) over 25 paired seeds; staged_bot did better in 25 of them; a statistically significant difference.
- staged_bot vs team_bot on net: mean difference +1710.90 (95% CI +1316.14 to +2105.66) over 25 paired seeds; staged_bot did better in 23 of them; a statistically significant difference.
- staged_bot vs team_bot on game_win: mean difference +0.55 (95% CI +0.44 to +0.66) over 25 paired seeds; staged_bot did better in 22 of them; a statistically significant difference.

**field_street_model_vs_no_model** (field_street_no_model vs field_street)

- street_bot vs street_bot_no_model on bb_per_100: mean difference +25.74 (95% CI -17.42 to +68.91) over 25 paired seeds; street_bot did better in 10 of them; no statistically significant difference.
- street_bot vs street_bot_no_model on net: mean difference +132.45 (95% CI -84.21 to +349.11) over 25 paired seeds; street_bot did better in 5 of them; no statistically significant difference.
- street_bot vs street_bot_no_model on game_win: mean difference +0.03 (95% CI -0.02 to +0.08) over 25 paired seeds; street_bot did better in 3 of them; no statistically significant difference.

**field_street_vs_baseline** (field_baseline vs field_street)

- street_bot vs team_bot_no_model on bb_per_100: mean difference +308.32 (95% CI +226.98 to +389.67) over 25 paired seeds; street_bot did better in 25 of them; a statistically significant difference.
- street_bot vs team_bot_no_model on net: mean difference +1254.20 (95% CI +907.99 to +1600.41) over 25 paired seeds; street_bot did better in 24 of them; a statistically significant difference.
- street_bot vs team_bot_no_model on game_win: mean difference +0.40 (95% CI +0.29 to +0.51) over 25 paired seeds; street_bot did better in 22 of them; a statistically significant difference.

**field_street_vs_staged** (field_staged vs field_street)

- street_bot vs staged_bot on bb_per_100: mean difference -177.12 (95% CI -280.74 to -73.50) over 25 paired seeds; street_bot did better in 6 of them; a statistically significant difference.
- street_bot vs staged_bot on net: mean difference -529.40 (95% CI -892.38 to -166.42) over 25 paired seeds; street_bot did better in 3 of them; a statistically significant difference.
- street_bot vs staged_bot on game_win: mean difference -0.13 (95% CI -0.22 to -0.04) over 25 paired seeds; street_bot did better in 3 of them; a statistically significant difference.

**field_street_vs_team_bot** (field_model vs field_street)

- street_bot vs team_bot on bb_per_100: mean difference +304.73 (95% CI +222.66 to +386.81) over 25 paired seeds; street_bot did better in 25 of them; a statistically significant difference.
- street_bot vs team_bot on net: mean difference +1181.50 (95% CI +794.84 to +1568.16) over 25 paired seeds; street_bot did better in 22 of them; a statistically significant difference.
- street_bot vs team_bot on game_win: mean difference +0.42 (95% CI +0.32 to +0.52) over 25 paired seeds; street_bot did better in 23 of them; a statistically significant difference.

**head_to_head_model_vs_no_model** (head_to_head vs head_to_head)

- team_bot vs team_bot_no_model on bb_per_100: mean difference +2.15 (95% CI -7.22 to +11.52) over 25 paired seeds; team_bot did better in 13 of them; no statistically significant difference.
- team_bot vs team_bot_no_model on net: mean difference +50.80 (95% CI -137.24 to +238.84) over 25 paired seeds; team_bot did better in 13 of them; no statistically significant difference.
- team_bot vs team_bot_no_model on game_win: mean difference -0.04 (95% CI -0.18 to +0.10) over 25 paired seeds; team_bot did better in 6 of them; no statistically significant difference.

**head_to_head_staged_model_vs_no_model** (head_to_head_staged vs head_to_head_staged)

- staged_bot vs staged_bot_no_model on bb_per_100: mean difference +88.52 (95% CI -56.88 to +233.93) over 25 paired seeds; staged_bot did better in 10 of them; no statistically significant difference.
- staged_bot vs staged_bot_no_model on net: mean difference +480.00 (95% CI +32.22 to +927.78) over 25 paired seeds; staged_bot did better in 8 of them; a statistically significant difference.
- staged_bot vs staged_bot_no_model on game_win: mean difference +0.12 (95% CI +0.01 to +0.23) over 25 paired seeds; staged_bot did better in 8 of them; a statistically significant difference.

**head_to_head_staged_vs_team_bot** (head_to_head_upgrade vs head_to_head_upgrade)

- staged_bot vs team_bot on bb_per_100: mean difference +589.70 (95% CI +487.78 to +691.61) over 25 paired seeds; staged_bot did better in 25 of them; a statistically significant difference.
- staged_bot vs team_bot on net: mean difference +3292.14 (95% CI +2933.06 to +3651.22) over 25 paired seeds; staged_bot did better in 25 of them; a statistically significant difference.
- staged_bot vs team_bot on game_win: mean difference +0.83 (95% CI +0.74 to +0.92) over 25 paired seeds; staged_bot did better in 25 of them; a statistically significant difference.

**head_to_head_street_vs_staged** (head_to_head_ai_strategies vs head_to_head_ai_strategies)

- street_bot vs staged_bot on bb_per_100: mean difference -305.29 (95% CI -534.19 to -76.40) over 25 paired seeds; street_bot did better in 8 of them; a statistically significant difference.
- street_bot vs staged_bot on net: mean difference -1000.00 (95% CI -1674.10 to -325.90) over 25 paired seeds; street_bot did better in 3 of them; a statistically significant difference.
- street_bot vs staged_bot on game_win: mean difference -0.25 (95% CI -0.42 to -0.08) over 25 paired seeds; street_bot did better in 3 of them; a statistically significant difference.

**heads_up_raise_bot_staged_vs_team_bot** (heads_up_raise_bot vs heads_up_raise_bot_staged)

- staged_bot vs team_bot on bb_per_100: mean difference +768.33 (95% CI +563.61 to +973.04) over 50 paired seeds; staged_bot did better in 37 of them; a statistically significant difference.
- staged_bot vs team_bot on net: mean difference +202.80 (95% CI +64.32 to +341.28) over 50 paired seeds; staged_bot did better in 26 of them; a statistically significant difference.
- staged_bot vs team_bot on game_win: mean difference +0.07 (95% CI -0.02 to +0.16) over 50 paired seeds; staged_bot did better in 14 of them; no statistically significant difference.

**heads_up_raise_bot_street_vs_team_bot** (heads_up_raise_bot vs heads_up_raise_bot_street)

- street_bot vs team_bot on bb_per_100: mean difference +297.42 (95% CI +168.81 to +426.04) over 50 paired seeds; street_bot did better in 29 of them; a statistically significant difference.
- street_bot vs team_bot on net: mean difference +22.80 (95% CI -126.74 to +172.34) over 50 paired seeds; street_bot did better in 21 of them; no statistically significant difference.
- street_bot vs team_bot on game_win: mean difference -0.02 (95% CI -0.11 to +0.07) over 50 paired seeds; street_bot did better in 8 of them; no statistically significant difference.

## Recorded live-server games

From the raw logs in feature/opponent_model/raw_logs (4 sessions, 144 complete hands). Too few hands for conclusions; listed as a record of real server play.

| player | games | hands | total_net | bb_per_100 | hand_win_rate | showdowns | showdown_win_rate |
|---|---|---|---|---|---|---|---|
| raise-bot-1 | 1 | 20 | 1000 | 250.0 | 0.6 | 16 | 0.5 |
| csc4444-bot-j | 4 | 144 | 920 | 31.944 | 0.16 | 74 | 0.311 |
| demo-bot-3 | 2 | 121 | 160 | 6.612 | 0.331 | 121 | 0.331 |
| silent | 1 | 3 | -10 | -16.667 | 0.0 | 0 |  |
| demo-bot-2 | 4 | 136 | -1030 | -37.868 | 0.287 | 136 | 0.287 |
| demo-bot-1 | 4 | 136 | -1040 | -38.235 | 0.279 | 136 | 0.279 |


## Conclusions

*Written from the experiments run on 2026-11-28 (15 configs in `feature/evaluation/configs/`,
code as merged up to PR #20). Every figure below is taken from the tables and comparisons
above; revise this section if the experiments are re-run or strategies change.*

**The method works as intended.** In `aa_sanity`, two identical bots finished exactly
level on every one of the 20 seeds, and every experiment was reproduced row for row in a
second, separate run (`validation/reproducibility.md`).

### How to read BB/100 here

The raising strategies take whole stacks quickly, so their games end early: about 30 hands
per game in `field_staged` and 43 in `field_street`, against 97 for the non-raising baseline
in `field_baseline`. BB/100 divides by hands played, so for a strategy that ends games fast it
is large and not comparable across experiments. **Chips won per game** (paired by seed) and
**game win rate** compare like with like, and the conclusions below rely on them first.

### Main result: the raising policy is a large, consistent improvement

The live bot's policy (`staged_bot`, `feature/ai_strategy/strategy.py`) against the old
non-raising baseline (`poker_ai`), same seeds, seats and opponents:

- **Four-player field** (`field_staged` vs `field_baseline`): +1,784 chips per game
  (95% CI +1,438 to +2,129), better on all 25 seeds; it finished chip leader in 83% of games
  against 30% for the baseline (+0.53, CI +0.41 to +0.65). Against the baseline with
  opponent stats on (`field_model`) the gain is the same size (+1,711 chips per game).
- **Same table** (`head_to_head_upgrade`): +3,292 chips per game (CI +2,933 to +3,651),
  better on all 25 seeds; chip leader in 87% of games, the old bot in 4%. The old bot is
  profitable in every experiment without a raising Team J bot, but lost here (-104 BB/100,
  CI -132 to -76).
- **Heads-up against the raise bot** (`heads_up_raise_bot_staged` vs `heads_up_raise_bot`):
  +203 chips per game (CI +64 to +341). The game win rate rose from 79% to 86%, which is
  not significant (+0.07, CI -0.02 to +0.16).

The raising policy raised in about 13% of its decisions. In the field experiments it folded
more than the baseline (18% to 20% vs 11% to 14% of decisions) and went to showdown less
often (39% to 42% vs 54% to 59% of hands)
and won a similar or slightly higher share of those showdowns (57% to 60% vs 55%). It wins more pots before showdown and
bigger pots when it is ahead, which is the gap the previous report identified ("it never
raised").

### The two raising strategies

The street-by-street bot (`street_bot`, `feature/ai_strategy/j_poker_bot_peter.py`) also
clearly beats the old baseline in the field (+1,254 chips per game, CI +908 to +1,600,
better on 24 of 25 seeds). It loses to the staged policy in both direct tests:

- same seeds, separate fields (`field_street` vs `field_staged`): -529 chips per game
  (CI -892 to -166), better on only 3 of 25 seeds;
- same table (`head_to_head_ai_strategies`): -1,000 chips per game (CI -1,674 to -326),
  chip leader in 35% of games against 60% for the staged policy.

Heads-up against the raise bot it beat the old baseline on BB/100 but not on chips per game
(+23, CI -127 to +172). It is also about four times slower (54 to 74 ms per decision against
14 to 17 ms) and was refused more often (24 to 26 short all-in raises per field experiment, vs
6 to 9 for the staged policy). **The staged policy, which `bot_client.py` already uses, is the
better of the two.**

### Opponent model

- **Old baseline:** with the current code, opponent stats no longer give a significant gain:
  +3.6 BB/100 in the field (CI -4.5 to +11.7) and +2.2 at the same table (CI -7.2 to +11.5).
  The 2026-11-16 report measured +7.9 (significant). The bot has changed since: it now uses
  the shared postflop evaluator, and the stats are frozen at the start of each hand
  (`historical_stats()`, as `bot_client.py` passes them). Both changes come from teammates'
  updates, so the earlier figure no longer describes the current bot.
- **Staged policy:** in the field the difference is not significant (+38 chips per game,
  CI -150 to +226). At the same table (`head_to_head_staged`), the version with stats won
  480 more chips per game (CI +32 to +928) and was chip leader 12 points more often
  (CI +1 to +23), both just significant.
- **Street bot:** not significant (+132 chips per game, CI -84 to +349).

The model's effect is small and only clearly visible when both versions share a table.
Its size is far below the effect of raising.

### Monte Carlo sample budget

Raising the staged policy's postflop samples from 500 to 1,000 (`field_staged_1000`, the
change suggested in `feature/monte_carlo/README.md`) made no significant difference in play
(+9.6 BB/100, CI -28.1 to +47.2; chips per game -78, CI -193 to +37). Decision time rose
from about 15 ms to 24 ms. The extra precision measured by the Monte Carlo benchmark does
not show up in results against these opponents, so **500 samples is sufficient**.

### Opponents

- **raise_bot** wins the most hands (48% to 80%), because opponents often fold to its
  raises, but loses in every experiment with a raising Team J bot and wins only 42% to 51%
  of its showdowns.
- **call_station** reaches showdown in almost every hand; roughly break-even against the
  old baseline, clearly losing once a raising bot is at the table.
- **random** is the weakest strategy in every experiment (-106 to -217 BB/100).

### Live server

- **Recorded team logs:** 144 complete hands in four sessions. The team bot (`csc4444-bot-j`)
  was at +31.9 BB/100, with a 95% interval of ±138.8: far too few hands for a conclusion.
- **Live WebSocket runs** with the evaluation framework against the course server
  (Docker image of `ai-poker-server-master`) worked end to end. The staged policy played,
  raised with legal amounts, and every hand's chips balanced (`field_staged_ws`). The
  session lasted 5 hands, because the raise bot lost its stack and a player keeps its chips
  on the server between sessions.
- **The real `bot_client.py` could not play against this server build:** it stops on its
  first turn with `KeyError: 'current_bet'`, because this build does not broadcast that
  field (`field_staged_live`). The newer server build that the recorded logs come from does
  send it.

### Measurement checks

- **Reproducibility:** all 15 experiments were run twice in separate processes and matched
  in every game, hand, decision and rejection row. Three of them were interrupted and
  resumed, and still matched.
- **Chip accounting:** in every experiment, every hand conserved chips and stacks carried
  over correctly. `analyze_logs` was right in every hand checked: 141 live-log hands and
  1,941 engine-replay hands. The team parser `extract_game_log` was wrong in 4 and 341 of
  them, for the reasons in `validation/findings.md`.
- **Rejected actions:** every refused action was recorded once and replaced by a legal call.
  There were two causes: raising after a short all-in (all raising bots) and an engine quirk
  with a short big blind ("Cannot check while facing a bet", any bot in the small blind).

### Main recommendations

1. Keep `strategy.py` (the staged policy) as the live policy; it is the strongest strategy
   tested.
2. Leave the Monte Carlo budget at 500 samples.
3. Fix `bot_client.py` so it works without `current_bet` (fall back to the highest player
   bet), or always play on the newer server build.
4. Test the hand-range model (`RANGE_MODEL=on`) once `torch` is available. Every result here
   uses uniform opponent ranges.
5. Add stronger, adaptive opponents. Against these scripted bots, the raising policy's margin
   is very large.

## Limitations

- The opponents available today are simple scripted bots (call station, random raiser,
  random actions). Results show how strategies do against these bots, not against
  strong or adaptive players.
- In-process games use `ai-poker-server-master`. The recorded live logs come from a newer
  server build that broadcasts differently (a separate SHOWDOWN snapshot, payout `pot`
  without the uncalled bet). Net chips and showdowns were checked against both builds
  (`validation/findings.md`), but other rule differences between them were not checked.
- Results are reproducible for a given seed, strategy code and engine code
  (`validation/reproducibility.md`); a change to any of them changes the results.
- Stacks carry over within a game, so busted players play fewer hands and BB/100 is per
  hand actually dealt.
- When several comparisons are reported, a borderline "significant" result can occur
  by chance; look for the same direction across experiments.
- The hand-range model (RANGE_MODEL=on, the live bot's default) was not tested: it
  needs torch and its trained checkpoint, and torch is not installed in this
  environment. Every Team J strategy here plays with uniform opponent ranges, which is
  what the live bot also does when the model cannot load.
- The live bot leaves its postflop Monte Carlo unseeded; here each evaluation gets a
  seed from the seat's generator. The sampling is the same, only reproducible.
- Decision times are measured on one machine, with several experiments running at
  once, and include Python overhead; treat them as relative, not absolute.

## Recommendations

- Re-run the same configs whenever a strategy changes (`--experiment-id` with a new name)
  and compare with `compare_strategies` against the stored baseline.
- Add stronger opponents to `strategies.py` so the comparisons are less one-sided;
  today the strongest opponents are the team's own bots.
- Use more seeds when a paired interval is close to zero; the interval narrows roughly
  with the square root of the number of seeds.
- Validate in-process results with a few live-server games (`live_runner.py`).
