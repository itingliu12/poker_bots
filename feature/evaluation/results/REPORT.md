# Evaluation & Experiments Report

Generated 2026-11-16 16:23 by `python -m feature.evaluation.report` from the CSV files in this folder. Every number below comes from recorded games.

## Methodology

- **Engine.** Games run on the course server's own rules engine (`app/engine.py`,
  imported unchanged) inside one Python process, driven exactly as `app/server.py`
  drives it: each seat receives the same state snapshot a websocket bot would (its own
  hole cards only) and acts on its turn. Teammates' strategies are called unchanged.
- **Reproducibility.** Each game has a seed. The deck is shuffled by a random generator
  seeded with it, so a seed deals the same cards whatever the strategies do; Python's
  global random (used by the equity simulation) is re-seeded per game; strategy-specific
  randomness is seeded per seat.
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
- `team_bot`: Team J bot: equity vs pot odds, call margin from opponent stats.
- `team_bot_no_model`: Team J bot with opponent stats switched off (baseline).

## Results by experiment

### aa_sanity

Method check: two identical call stations heads-up. With seat rotation each plays the other's cards, so their paired difference must be exactly zero.

- Seats: call_station_A, call_station_B
- 20 seeds (from 1) x 2 seat rotation(s) = 40 games; 40 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 4000 hands played, 100.0 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| call_station_A | 40 | 4000 | 0.0 | 0.0 | 0.0 | 0.516 | 0.5 | 1.0 | 0.516 | 0.001 | 0 |
| call_station_B | 40 | 4000 | 0.0 | 0.0 | 0.0 | 0.516 | 0.5 | 1.0 | 0.516 | 0.001 | 0 |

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

Baseline: Team J bot WITHOUT opponent stats against the available opponents. Pair with field_model (same seeds, seats and opponents).

- Seats: team_bot_no_model, call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 9713 hands played, 97.1 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| team_bot_no_model | 100 | 9706 | 27.635 | 9.439 | 536.45 | 0.312 | 0.325 | 0.542 | 0.561 | 1.497 | 0 |
| raise_bot | 100 | 6164 | 13.623 | 13.863 | 167.95 | 0.537 | 0.295 | 0.835 | 0.446 | 0.002 | 15 |
| call_station | 100 | 6253 | 4.534 | 16.719 | 56.7 | 0.463 | 0.31 | 1.0 | 0.463 | 0.002 | 0 |
| random | 100 | 3381 | -112.555 | 25.077 | -761.1 | 0.251 | 0.07 | 0.569 | 0.414 | 0.004 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 31415 | 0.0 | 0.575 | 0.425 | 0.0 |
| raise_bot | 24175 | 0.0 | 0.391 | 0.116 | 0.494 |
| random | 10835 | 0.13 | 0.313 | 0.129 | 0.428 |
| team_bot_no_model | 32049 | 0.136 | 0.547 | 0.316 | 0.0 |

Observations:

- **team_bot_no_model**: +27.6 BB/100 (95% CI +18.2 to +37.1), a winning result (95% CI above 0). Reached showdown in 54.2% of hands and won 56.1% of those showdowns. Actions: fold 13.6%, check 54.7%, call 31.6%, raise 0.0% of 32049 decisions. It never raised.
- **raise_bot**: +13.6 BB/100 (95% CI -0.2 to +27.5), not distinguishable from break-even (95% CI includes 0). Reached showdown in 83.5% of hands and won 44.6% of those showdowns. Actions: fold 0.0%, check 39.1%, call 11.6%, raise 49.4% of 24175 decisions. 15 actions were rejected by the engine.
- **call_station**: +4.5 BB/100 (95% CI -12.2 to +21.3), not distinguishable from break-even (95% CI includes 0). Reached showdown in 100.0% of hands and won 46.3% of those showdowns. Actions: fold 0.0%, check 57.5%, call 42.5%, raise 0.0% of 31415 decisions. It never raised.
- **random**: -112.6 BB/100 (95% CI -137.6 to -87.5), a losing result (95% CI below 0). Reached showdown in 56.9% of hands and won 41.4% of those showdowns. Actions: fold 13.0%, check 31.3%, call 12.9%, raise 42.8% of 10835 decisions.

![BB/100 - field_baseline](field_baseline/bb100_chart.png)
![Average chip profit per game - field_baseline](field_baseline/chip_profit_chart.png)
![Win rates - field_baseline](field_baseline/win_rate_chart.png)
![BB/100 trend - field_baseline](field_baseline/trend_chart.png)

### field_model

Improved: Team J bot WITH opponent stats (call margin adjusted per bettor). Same seeds, seats and opponents as field_baseline.

- Seats: team_bot, call_station, raise_bot (raise_bot, {'raise_chance': 0.5}), random
- 25 seeds (from 1000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 9510 hands played, 95.1 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| team_bot | 100 | 9364 | 36.638 | 10.992 | 686.15 | 0.339 | 0.37 | 0.596 | 0.551 | 4.998 | 0 |
| raise_bot | 100 | 5750 | 2.313 | 20.261 | 26.6 | 0.512 | 0.235 | 0.878 | 0.444 | 0.002 | 12 |
| call_station | 100 | 6232 | 0.393 | 16.315 | 4.9 | 0.455 | 0.325 | 0.999 | 0.454 | 0.002 | 0 |
| random | 100 | 3603 | -99.591 | 26.707 | -717.65 | 0.262 | 0.07 | 0.592 | 0.421 | 0.004 | 1 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 31202 | 0.0 | 0.574 | 0.426 | 0.0 |
| raise_bot | 23051 | 0.0 | 0.391 | 0.114 | 0.495 |
| random | 11570 | 0.123 | 0.325 | 0.122 | 0.43 |
| team_bot | 32478 | 0.113 | 0.55 | 0.336 | 0.0 |

Observations:

- **team_bot**: +36.6 BB/100 (95% CI +25.6 to +47.6), a winning result (95% CI above 0). Reached showdown in 59.6% of hands and won 55.1% of those showdowns. Actions: fold 11.3%, check 55.0%, call 33.6%, raise 0.0% of 32478 decisions. It never raised.
- **raise_bot**: +2.3 BB/100 (95% CI -17.9 to +22.6), not distinguishable from break-even (95% CI includes 0). Reached showdown in 87.8% of hands and won 44.4% of those showdowns. Actions: fold 0.0%, check 39.1%, call 11.4%, raise 49.5% of 23051 decisions. 12 actions were rejected by the engine.
- **call_station**: +0.4 BB/100 (95% CI -15.9 to +16.7), not distinguishable from break-even (95% CI includes 0). Reached showdown in 99.9% of hands and won 45.4% of those showdowns. Actions: fold 0.0%, check 57.4%, call 42.6%, raise 0.0% of 31202 decisions. It never raised.
- **random**: -99.6 BB/100 (95% CI -126.3 to -72.9), a losing result (95% CI below 0). Reached showdown in 59.2% of hands and won 42.1% of those showdowns. Actions: fold 12.3%, check 32.5%, call 12.2%, raise 43.0% of 11570 decisions. 1 action was rejected by the engine.

![BB/100 - field_model](field_model/bb100_chart.png)
![Average chip profit per game - field_model](field_model/chip_profit_chart.png)
![Win rates - field_model](field_model/win_rate_chart.png)
![BB/100 trend - field_model](field_model/trend_chart.png)

### head_to_head

Team J bot with and without opponent stats at the same table, with a call station and a raise bot.

- Seats: team_bot, team_bot_no_model, call_station, raise_bot (raise_bot, {'raise_chance': 0.5})
- 25 seeds (from 2000) x 4 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 10000 hands played, 100.0 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| team_bot | 100 | 9934 | 22.31 | 6.636 | 443.25 | 0.23 | 0.35 | 0.452 | 0.509 | 5.375 | 0 |
| team_bot_no_model | 100 | 9668 | 12.329 | 7.708 | 238.4 | 0.221 | 0.25 | 0.452 | 0.489 | 1.572 | 0 |
| call_station | 100 | 6695 | -19.115 | 13.524 | -255.95 | 0.427 | 0.23 | 1.0 | 0.427 | 0.002 | 0 |
| raise_bot | 100 | 6559 | -32.452 | 13.365 | -425.7 | 0.478 | 0.17 | 0.899 | 0.419 | 0.002 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| call_station | 32140 | 0.0 | 0.623 | 0.377 | 0.0 |
| raise_bot | 25053 | 0.0 | 0.413 | 0.09 | 0.497 |
| team_bot | 26845 | 0.203 | 0.563 | 0.234 | 0.0 |
| team_bot_no_model | 28345 | 0.187 | 0.589 | 0.224 | 0.0 |

Observations:

- **team_bot**: +22.3 BB/100 (95% CI +15.7 to +28.9), a winning result (95% CI above 0). Reached showdown in 45.2% of hands and won 50.9% of those showdowns. Actions: fold 20.3%, check 56.3%, call 23.4%, raise 0.0% of 26845 decisions. It never raised.
- **team_bot_no_model**: +12.3 BB/100 (95% CI +4.6 to +20.0), a winning result (95% CI above 0). Reached showdown in 45.2% of hands and won 48.9% of those showdowns. Actions: fold 18.7%, check 58.9%, call 22.4%, raise 0.0% of 28345 decisions. It never raised.
- **call_station**: -19.1 BB/100 (95% CI -32.6 to -5.6), a losing result (95% CI below 0). Reached showdown in 100.0% of hands and won 42.7% of those showdowns. Actions: fold 0.0%, check 62.3%, call 37.7%, raise 0.0% of 32140 decisions. It never raised.
- **raise_bot**: -32.5 BB/100 (95% CI -45.8 to -19.1), a losing result (95% CI below 0). Reached showdown in 89.9% of hands and won 41.9% of those showdowns. Actions: fold 0.0%, check 41.3%, call 9.0%, raise 49.7% of 25053 decisions.

![BB/100 - head_to_head](head_to_head/bb100_chart.png)
![Average chip profit per game - head_to_head](head_to_head/chip_profit_chart.png)
![Win rates - head_to_head](head_to_head/win_rate_chart.png)
![BB/100 trend - head_to_head](head_to_head/trend_chart.png)

### heads_up_raise_bot

Team J bot heads-up against the raise bot, the most aggressive opponent available.

- Seats: team_bot, raise_bot (raise_bot, {'raise_chance': 0.5})
- 50 seeds (from 3000) x 2 seat rotation(s) = 100 games; 100 completed, 0 failed
- Up to 100 hands per game (a game stops early when only one player has chips); 6154 hands played, 61.5 per game on average
- Starting stack 1000, blinds 10/20

| strategy | games | hands | bb_per_100 | bb_per_100_ci95 | avg_net_per_game | hand_win_rate | game_win_rate | showdown_rate | showdown_win_rate | avg_decision_ms | invalid_actions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| team_bot | 100 | 6154 | 39.795 | 9.089 | 489.8 | 0.454 | 0.75 | 0.752 | 0.603 | 3.229 | 0 |
| raise_bot | 100 | 6154 | -39.795 | 9.089 | -489.8 | 0.575 | 0.25 | 0.752 | 0.434 | 0.002 | 0 |

Action mix:

| strategy | decisions | fold | check | call | raise |
|---|---|---|---|---|---|
| raise_bot | 22218 | 0.0 | 0.429 | 0.07 | 0.501 |
| team_bot | 27875 | 0.055 | 0.491 | 0.454 | 0.0 |

Observations:

- **team_bot**: +39.8 BB/100 (95% CI +30.7 to +48.9), a winning result (95% CI above 0). Reached showdown in 75.2% of hands and won 60.3% of those showdowns. Actions: fold 5.5%, check 49.1%, call 45.4%, raise 0.0% of 27875 decisions. It never raised.
- **raise_bot**: -39.8 BB/100 (95% CI -48.9 to -30.7), a losing result (95% CI below 0). Reached showdown in 75.2% of hands and won 43.4% of those showdowns. Actions: fold 0.0%, check 42.9%, call 7.0%, raise 50.1% of 22218 decisions.

![BB/100 - heads_up_raise_bot](heads_up_raise_bot/bb100_chart.png)
![Average chip profit per game - heads_up_raise_bot](heads_up_raise_bot/chip_profit_chart.png)
![Win rates - heads_up_raise_bot](heads_up_raise_bot/win_rate_chart.png)
![BB/100 trend - heads_up_raise_bot](heads_up_raise_bot/trend_chart.png)

## Baseline vs improved (paired comparisons)

Each row pairs the two strategies on the same seeds. Pairs combine all seat rotations of a seed unless pair_by says game. Difference = candidate - baseline.

**call_station_B_vs_call_station_A** (aa_sanity vs aa_sanity)

- call_station_B vs call_station_A on bb_per_100: mean difference +0.00 (95% CI +0.00 to +0.00) over 20 paired seeds; call_station_B did better in 0 of them; no statistically significant difference.
- call_station_B vs call_station_A on net: mean difference +0.00 (95% CI +0.00 to +0.00) over 20 paired seeds; call_station_B did better in 0 of them; no statistically significant difference.
- call_station_B vs call_station_A on game_win: mean difference +0.00 (95% CI +0.00 to +0.00) over 20 paired seeds; call_station_B did better in 0 of them; no statistically significant difference.

**field_model_vs_baseline** (field_baseline vs field_model)

- team_bot vs team_bot_no_model on bb_per_100: mean difference +7.92 (95% CI +1.24 to +14.60) over 25 paired seeds; team_bot did better in 19 of them; a statistically significant difference.
- team_bot vs team_bot_no_model on net: mean difference +149.70 (95% CI +21.70 to +277.70) over 25 paired seeds; team_bot did better in 18 of them; a statistically significant difference.
- team_bot vs team_bot_no_model on game_win: mean difference +0.04 (95% CI -0.01 to +0.10) over 25 paired seeds; team_bot did better in 7 of them; no statistically significant difference.

**head_to_head_model_vs_no_model** (head_to_head vs head_to_head)

- team_bot vs team_bot_no_model on bb_per_100: mean difference +10.15 (95% CI -0.43 to +20.73) over 25 paired seeds; team_bot did better in 16 of them; no statistically significant difference.
- team_bot vs team_bot_no_model on net: mean difference +204.85 (95% CI -3.28 to +412.98) over 25 paired seeds; team_bot did better in 16 of them; no statistically significant difference.
- team_bot vs team_bot_no_model on game_win: mean difference +0.10 (95% CI -0.07 to +0.27) over 25 paired seeds; team_bot did better in 11 of them; no statistically significant difference.

## Recorded live-server games

From the raw logs in feature/opponent_model/raw_logs (3 sessions, 44 complete hands). Too few hands for conclusions; listed as a record of real server play.

| player | games | hands | total_net | bb_per_100 | hand_win_rate | showdowns | showdown_win_rate |
|---|---|---|---|---|---|---|---|
| raise-bot-1 | 1 | 20 | 1000 | 250.0 | 0.6 | 16 | 0.5 |
| csc4444-bot-j | 3 | 44 | 890 | 101.136 | 0.182 | 20 | 0.4 |
| demo-bot-3 | 1 | 21 | 10 | 2.381 | 0.333 | 21 | 0.333 |
| silent | 1 | 3 | -10 | -16.667 | 0.0 | 0 |  |
| demo-bot-1 | 3 | 36 | -870 | -120.833 | 0.278 | 36 | 0.278 |
| demo-bot-2 | 3 | 36 | -1020 | -141.667 | 0.278 | 36 | 0.278 |


## Conclusions

*Written from the experiments run on 2026-11-16 (configs in `feature/evaluation/configs/`).
Every figure below is taken from the tables above; revise this section if the
experiments are re-run or strategies change.*

**The method works as intended.** In `aa_sanity`, two identical bots finished exactly
level on every one of the 20 seeds, which confirms that a seed deals the same cards
regardless of the strategies and that seat rotation cancels card luck.

**Opponent statistics give the Team J bot a modest, consistent gain against these
opponents.** With everything else fixed, turning the opponent model on improved the
bot by +7.9 BB/100 (95% CI +1.2 to +14.6, better on 19 of 25 seeds) in the four-player
field, and by +10.2 BB/100 (95% CI -0.4 to +20.7, better on 16 of 25 seeds) when both
versions sat at the same table. The first result is significant, the second just misses,
and both point the same way. The likely size of the gain is roughly +8 to +10 BB/100.
The model did not significantly change how often the bot finished a game as chip leader.

In the field experiments the model version folded less (11.3% vs 13.6% of decisions),
called more (33.6% vs 31.6%) and reached showdown more often (59.6% vs 54.2% of hands),
which fits its design (a lower call margin against loose or aggressive bettors such as
the call station and the raise bot). The head-to-head experiment did not show the same
shift, so this explanation is plausible but not confirmed.

### Strengths and weaknesses

- **team_bot / team_bot_no_model.** Profitable in every experiment: +12.3 to +39.8 BB/100,
  every 95% interval above zero. Heads-up it beat the raise bot by +39.8 BB/100 (CI +30.7
  to +48.9) and finished chip leader in 75% of games. It also had the highest showdown
  win rates (49% to 60%): it reaches showdown with stronger hands than its opponents.
  Weakness: **it never raised** in about 148,000 decisions. `poker_ai.choose_action`
  only returns check, call or fold, so the bot cannot bet its strong hands for value,
  bluff or protect a hand; against a call station that never folds, value betting is the
  main way to win, and the bot does not use it. The opponent model costs time: about
  5.0 to 5.4 ms per decision against 1.5 ms without it, because the statistics are rebuilt
  from the whole game history on every decision. That is still far below any time limit.
- **raise_bot.** Wins the most hands (48% to 58%), because opponents often check or fold to
  its raises, but has a low showdown win rate (42% to 45%). Results range from about
  break-even (field) to clearly losing (-32.5 BB/100 head-to-head, -39.8 heads-up). Its
  raises were rejected 27 times in total, every time by the server's rule that a short
  all-in does not reopen raising; it then falls back to calling, as it does on the live
  server.
- **call_station.** Reaches showdown in almost every hand and wins 43% to 46% of them. About
  break-even in the field experiments (CIs include 0), losing (-19.1 BB/100) at the table
  with both team bots.
- **random.** The weakest strategy in every experiment it played (-99.6 to -112.6 BB/100).
  It is useful only as a floor.

### Live-server data

The three recorded live sessions hold only 44 complete hands, too few for any conclusion.
They do confirm that the statistics pipeline handles real server logs. Analysing them
also found that `extract_game_log`'s `net` misses uncalled bets returned to the raiser
(5 of 44 hands), and an engine replay found that on `ai-poker-server-master`, which sends
no SHOWDOWN snapshot, it misses the closing call of hands that reach showdown (336 of
1922 hands). `analyze_logs.py` instead reads the stacks the server reports and was right
in every hand checked against independent truth (`validation/findings.md`).

### Measurement checks

- **Reproducibility.** Every config was run twice in separate processes: all games,
  hands, decisions and rejections were identical, and identical to the stored results.
  A run killed after 37 of 100 games and resumed matched an uninterrupted run, with no
  game duplicated or skipped (`validation/reproducibility.md`).
- **Rejected actions.** 28 actions were refused by the engine in the field experiments,
  all "A short all-in did not reopen raising" (27 by raise_bot, 1 by random), and each
  was replaced by a call. They are listed in each experiment's `rejections.csv`.

### Main recommendation

The clearest improvement to test next is letting the Team J bot raise (value bets when
its equity is high, at least against players the opponent model marks as loose). The
opponent model's effect is real but small next to that missing capability. The same
configs can measure any new version against the stored `field_baseline` and
`head_to_head` results.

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
- The hand-range model (RANGE_MODEL=on) was not tested: it needs torch and its trained
  checkpoint, and torch is not installed in this environment.
- Decision times are measured on one machine and include Python overhead; treat them
  as relative, not absolute.

## Recommendations

- Re-run the same configs whenever a strategy changes (`--experiment-id` with a new name)
  and compare with `compare_strategies` against the stored baseline.
- Add teammates' strategies (AI strategy, Monte Carlo) to `strategies.py` as they are
  merged, and add stronger opponents so the comparisons are less one-sided.
- Use more seeds when a paired interval is close to zero; the interval narrows roughly
  with the square root of the number of seeds.
- Validate in-process results with a few live-server games (`live_runner.py`).
