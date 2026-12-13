# opponent_model

Records what the other players do at the table, turns it into hands and per-player
statistics, and uses it to estimate what each opponent is holding.

All commands run from the repo root (`poker_bots/`).

## Data pipeline

### After a simulation run

Each run leaves one new file in `raw_logs/`, named `raw_log_<time>.csv`. Pass that
file to the two commands below. Leave the file name off either command to process
every raw log.

#### Updating the game log

```
python -m feature.opponent_model.write_game_log_csv feature/opponent_model/raw_logs/raw_log_20261116_131254.csv
```

Prints `raw_log_20261116_131254.csv -> game_log_20261116_131254.csv` and writes that
file to `game_log/`: one row per action for the whole table.

#### Updating the player logs

```
python -m feature.opponent_model.extract_player_stats feature/opponent_model/raw_logs/raw_log_20261116_131254.csv
```

Prints `raw_log_20261116_131254.csv -> player_logs/20261116_131254` and writes that
folder: `kpis.csv` plus one `<player>.csv` per player. It then prints a KPI table
for the run.

### How the files fit together

```
poker server ──► record_raw_log.py ──► raw_logs/raw_log_<time>.csv      every broadcast, unprocessed
                                              │
                                    extract_game_log.py                  states -> list of hand dicts (in memory)
                                    │                    │
                  write_game_log_csv.py        extract_player_stats.py
                  game_log/game_log_<time>.csv   player_logs/<time>/kpis.csv + <player>.csv
```

| File | Purpose |
|---|---|
| `record_raw_log.py` | Watches the server as an observer and saves every broadcast. Also run by the bot while it plays (`RECORD_RAW_LOG`). Observers never see hole cards before showdown. |
| `record_hole_cards.py` | Saves a bot's own hole cards every hand, folds included, to `hole_card_logs/`. Observers only see cards at showdown, so this is the only source of cards for folded hands. Used by the bots in `creating_bot/`; `extract_player_stats.py` merges the cards in. |
| `extract_game_log.py` | Rebuilds each hand from the broadcasts: blinds, every action with the state before it, board, showdown cards, payouts. `build_action` builds one action record and is reused live. |
| `write_game_log_csv.py` | Writes the hands as flat CSVs: one row per action in `game_log/`. |
| `extract_player_stats.py` | Computes the KPIs per player and writes `player_logs/<run>/`. |
| `creating_bot/raise_bot.py` | A test opponent that raises at random, to generate raise data. |
| `poker_hand_groups.json` | The 169 starting hands in 10 groups, 1 (strongest) to 10 (weakest). |

### KPIs (`extract_player_stats.py`)

`vpip`, `pfr`, `aggression_factor`, `fold_rate`, `wtsd`, `showdown_win_rate`, `avg_raise_bb`,
plus raw counts, `chips_won`, and fold/check/call/raise counts in total and per street.

```
python -m feature.opponent_model.extract_player_stats        # all raw logs -> player_logs/
python -m feature.opponent_model.write_game_log_csv          # all raw logs -> game_log/
```

### Output folders

- `raw_logs/` one CSV per run, every message.
- `hole_card_logs/` one CSV per bot per session: `received_at, hand_number, player, hole_cards`.
  A row is matched to a raw log by hand number and by time (written while that raw log was recording).
- `game_log/` one CSV per run, one row per action.
  - `seq`: the action's position in the hand, counting every player's actions from 0.
  - `street_seq`: its position within the street, restarting at 0 on each new street.
    Hand 2 of run `20261116_131254`: `seq` 4, 5, 6, 7 are the flop's `street_seq` 0, 1, 2, 3.
  - `player_street_seq`: the same count for that player's own actions on the street. 0 is
    their first action there; 1 or more means the betting came back round to them, e.g.
    after a raise.
  - All three columns are also in each `player_logs/<run>/<player>.csv`. Blinds are not actions and have none of them.
- `player_logs/<run>/`
  - `kpis.csv`: one row per player, full-run aggregates.
  - `<player>.csv`: every action that player took, with `hole_cards` and `hand_group` (known at showdown, and on every hand for a bot that logs its own cards in `hole_card_logs/`), `actual_hand` (made hand at that moment), and `big_blind`.

## hand_range_inference/

Estimates P(starting-hand group 1-10) for an opponent from their betting actions.

```
common/          used by both parts
  features.py      feature encoding, hand groups/categories, legal-action mask
  data.py          load the player_logs CSVs, build and split training examples
neural_network/  P(action | candidate holding, state)
  model.py         the MLP, checkpoint save/load
  train.py         training CLI -> checkpoints/range_model.pt
bayesian/        turns those probabilities into a range
  tracker.py       per-opponent range, Bayes update, group probabilities
  replay.py        replay a logged hand, print the 10 probabilities per action
  evaluate.py      tracker vs. legal-combination baseline
deploy/          runs the tracker inside the live bot (RANGE_MODEL=off|shadow|on)
  live.py          LiveRangeTracker: feed it each state broadcast
  simulate.py      dry run on a recorded raw log, no server
tests/
```

```
python -m feature.opponent_model.hand_range_inference.neural_network.train
python -m feature.opponent_model.hand_range_inference.bayesian.replay RUN_DIR --hand N --player ID
python -m feature.opponent_model.hand_range_inference.bayesian.evaluate
python -m feature.opponent_model.hand_range_inference.deploy.simulate RAW_LOG.csv
python -m unittest feature.opponent_model.hand_range_inference.tests.test_hand_range_inference \
                   feature.opponent_model.hand_range_inference.tests.test_deploy -v
```

### Neural Network Model input

The network takes a float tensor of shape `[n, 27]`: one row per decision, built by
`encode` in `common/features.py` from what was known before the action.

| Positions | Size | What it encodes | Values |
|---|---|---|---|
| 0–9 | 10 | Starting-hand group | One-hot, group 1 to 10 |
| 10–19 | 10 | Made hand at that moment | One-hot: `preflop`, `high_card`, `pair`, `two_pair`, `trips`, `straight`, `flush`, `full_house`, `quads`, `straight_flush` |
| 20–23 | 4 | Street | One-hot: preflop, flop, turn, river |
| 24 | 1 | Players left | `players_left / 10`, capped at 1 |
| 25 | 1 | Bet to call relative to the pot | `(to_call / pot_before) / 5`, capped at 1 |
| 26 | 1 | Stack size | `(stack_before / big_blind) / 200`, capped at 1 |

The individual cards are not inputs: the hole cards and the board enter only through
the group and the made-hand category.

Example: `demo-bot-1` in run `20261116_131254`, hand 1, checking the flop with 2D 9D
on a QH 4S 7C board, 3 players left, nothing to call, 980 chips at a 20 big blind.

```
group        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]     group 10
made hand    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]     high_card
street       [0, 1, 0, 0]                       flop
scalars      [0.30, 0.00, 0.245]                positions 24, 25, 26
```

A legal-action mask of shape `[n, 4]` (fold, check, call, raise) is passed with the
input; here it is `[False, True, False, True]`, since there is no bet to fold to or
call. The output is `[n, 4]` logits over the same four actions.

#### Scalars: Positions 24 to 26

These three are the `scalars` row of the example above, `[0.30, 0.00, 0.245]`, built
by `state_scalars` in `common/features.py`. They describe the betting situation.
Each is a raw quantity divided by a largest sensible value (the cap) and clipped to
1, so it stays in the same 0 to 1 range as the one-hot inputs.

- **24, players left.** Players who had not folded at the moment of the decision,
  including the one acting, divided by 10. 3 players gives 0.3. With more opponents
  still in, the same action means something different: betting into five players
  suggests more strength than betting into one.
- **25, bet to call relative to the pot.** `to_call / pot_before` is the price of
  staying in, independent of the blind level; it is then divided by 5, so a bet of
  five times the pot or more reads as 1. An empty pot gives 0.

  | Situation | `to_call / pot_before` | Input value |
  |---|---|---|
  | Nothing to call | 0 | 0.00 |
  | Call 20 into a pot of 30 | 0.67 | 0.13 |
  | Call 100 into a pot of 100 | 1.0 | 0.20 |
  | Call 600 into a pot of 100 | 6.0, capped at 5 | 1.00 |

  Calling a small bet says little about the hand; calling a large overbet says a
  lot. Ordinary bets all land between 0 and 0.2, a narrow band.
- **26, stack size.** `stack_before / big_blind` is the player's chips in big blinds,
  divided by 200. 980 chips at a 20 big blind is 49 big blinds, giving 0.245. A
  big blind of 0 is treated as 1. Short stacks go all-in with a wider range of
  hands, so the same raise implies a weaker hand when the stack is short.

The caps (10, 5 and 200) are constants at the top of `common/features.py`. They are
saved in the checkpoint, and loading refuses a model trained with different values,
so changing them means retraining.

### Choosing the training and validation runs

A run is one folder in `player_logs/`, named by its timestamp. Which runs `train`
learns from and which it holds out for validation depends on the options you give.

Class-game runs are kept apart in `player_logs_class/`, so a plain `train` (no
paths) uses only the creating_bot training runs. In class games opponents' cards
are known only at showdown, so these runs have no fold labels. Train on them only
on purpose, by passing the folder:

```bash
python -m feature.opponent_model.hand_range_inference.neural_network.train \
    feature/opponent_model/player_logs_class \
    --out feature/opponent_model/hand_range_inference/neural_network/checkpoints/model_debug/range_model.pt
```

`compare_model_sets.py` compares the default checkpoints with the
`checkpoints/model_debug/` set on both folders.


| You pass | Trains on | Validates on |
|---|---|---|
| neither option | a random 80% of the runs | the other 20% (nothing if there are fewer than 3 runs) |
| `--train-runs` only | exactly the runs listed | every run not listed |
| `--train-runs` listing every run | all runs | nothing: no run is picked at random |
| `--train-runs` and `--val-runs` | exactly the `--train-runs` list | exactly the `--val-runs` list; a run on neither list is unused |

Write each list in quoted brackets. The quotes are required, because the shell
rejects bare brackets.

Train on three runs and validate on every other run:

```
python -m feature.opponent_model.hand_range_inference.neural_network.train \
    --train-runs "[20261108_224820, 20261108_231619, 20261116_131254]"
```

Train on two runs and validate on one named run:

```
python -m feature.opponent_model.hand_range_inference.neural_network.train \
    --train-runs "[20261108_224820, 20261108_231619]" \
    --val-runs "[20261116_131254]"
```

When nothing is held out, `train` prints `NOTE: no runs held out, so validation is
not possible.` and `evaluate` can only score the model on its own training runs,
which is optimistic. Record a new run afterwards to check such a model properly.

### Reviewing Results: Evaluating the model

```
python -m feature.opponent_model.hand_range_inference.bayesian.evaluate
```

It checks whether the tracker does better than a baseline that knows nothing about
the opponent's actions. Every showdown hand in the selected runs is replayed, and after each action
the probability given to the group the player really held is scored twice: once for
the tracker (model) and once for the baseline, which only counts card combinations
given the visible board. The baseline is the tracker's own starting point, so the gap
between the two is what the actions added.

```
validation type: held-out
runs: 20261108_231619
total number of hands: 16
number of decision points: 207
mean NLL of true group (lower is better):
  model: 1.8797, baseline: 1.8797, improvement: -0.0000
decision points where the model beats the baseline: 131 of 207
by street:
  PREFLOP  decision points:   55, model: 1.8876, baseline: 1.8876
  FLOP     decision points:   56, model: 1.9154, baseline: 1.9154
  TURN     decision points:   56, model: 1.8632, baseline: 1.8632
  RIVER    decision points:   40, model: 1.8417, baseline: 1.8417
by player:
  player         hands_to_showdown  actions    top1    top3  baseline_top1  mean_p  baseline_mean_p  mean_nll  baseline_nll
  csc4444-bot-j                  9       45  0.5556  0.8889         0.5556  0.3298           0.3298    1.4490        1.4490
  demo-bot-1                    12       50  0.3400  0.4400         0.3400  0.2157           0.2157    2.1553        2.1553
  demo-bot-2                    12       51  0.5098  0.6667         0.5098  0.2914           0.2914    1.9649        1.9649
  raise-bot-1                   16       61  0.5246  0.5738         0.5246  0.2950           0.2950    1.9001        1.9001
  ALL                           49      207  0.4831  0.6329         0.4831  0.2825           0.2825    1.8797        1.8797
```

- `validation type`: `held-out` means the model never trained on these runs, so the
  score is honest. `in-sample` means it did, so the score is optimistic.
- `runs`: the runs that were scored. By default, the validation runs stored in the
  checkpoint.
- `total number of hands`: hands that reached showdown, so the true cards are known.
- `number of decision points`: actions scored, one per player action in those hands,
  over all players (our own bot included).
- `mean NLL of true group`: NLL is negative log likelihood, `-ln(probability given to
  the true group)`, averaged over the decision points. Lower is better, and a
  confident wrong answer is punished heavily.

  | Probability on the true group | NLL |
  |---|---|
  | 100% | 0.00 |
  | 50% | 0.69 |
  | 15% | 1.90 |
  | 9% | 2.41 |
  | 1% | 4.61 |

- `improvement`: baseline minus model. Positive means the actions are helping.
- `decision points where the model beats the baseline`: wins by any margin, however
  small.
- `by street`: the same NLL comparison for each street.
- `by player`: one row per player plus `ALL`, with the same figures that
  `tests/compare_groups.py` writes to `summary.csv`.
  - `hands_to_showdown`, `actions`: the player's showdown hands and the actions scored
    in them. In `ALL` a hand counts once for each player who showed down in it.
  - `top1`, `top3`: share of actions where the true group was the model's most likely
    group, or among its three most likely. `baseline_top1` is the same for the baseline.
  - `mean_p`, `baseline_mean_p`: average probability given to the true group.
  - `mean_nll`, `baseline_nll`: average NLL.

  The model adds something only where `top1` and `mean_p` are above their baseline
  columns and `mean_nll` is below. Compare within a row, not across rows: players
  have different baselines.

Options: `--all-runs` scores every run, training runs included; paths score only the
run folders given; `--checkpoint PATH` scores another saved model;
`--include-inferred` also scores the rebuilt hand-ending actions.

The output above is from a model trained on checks and calls only (no raises, no
folds). Such a model predicts the observed action with near certainty for every
hand, so the actions carry no information and it ties the baseline exactly.

### Reviewing Results: Replaying a hand

```
python -m feature.opponent_model.hand_range_inference.bayesian.replay \
    feature/opponent_model/player_logs/20261116_131254 --hand 2 --player demo-bot-1
```

It prints g1 to g10 for one player in one hand, first before any action (the prior)
and then after each action. The `*` marks the group the player actually held, shown
for comparison only; the tracker never sees it.

```
game hand: 2, player: demo-bot-1, actual hole cards: AH QD, classified group: group 2  (* = actual group)
seq street  st_sq own_sq action  g1     g2     g3     g4     g5     g6     g7     g8     g9     g10    board
prior                            0.053 *0.090  0.033  0.081  0.023  0.087  0.014  0.039  0.054  0.525
0   PREFLOP 0     0      call    0.053 *0.090  0.033  0.081  0.023  0.087  0.014  0.039  0.054  0.525
6   FLOP    2     0      check   0.048 *0.082  0.035  0.087  0.023  0.085  0.015  0.040  0.056  0.529   10H 7H KH
10  TURN    2     0      check   0.044 *0.076  0.035  0.090  0.024  0.082  0.016  0.042  0.059  0.531   10H 7H KH QC
14  RIVER   2     0      check   0.046 *0.080  0.035  0.092  0.022  0.084  0.017  0.039  0.059  0.526   10H 7H KH QC 8C
```

The first columns locate each action, all counting from 0: `seq` is its position in
the hand, `st_sq` (`street_seq`) its position within the street, and `own_sq`
(`player_street_seq`) this player's own count on that street. The row `6 FLOP 2 0
check` is the hand's 7th action, the 3rd on the flop, and this player's first on the
flop. `seq` skips because only this player's actions are shown. `board` is the
community cards visible when the player acted.

- `RUN_DIR`: a folder in `player_logs/`.
- `--hand N`: the hand number. Leave `--player` off and it lists who played that hand.
- `--top K`: also prints the K most likely exact holdings at each step.
- `--our-cards "AS KD"`: removes your own cards from the candidates, as the live bot does.

Use this to see whether an action actually moves the probabilities. In the hand
above the call changes nothing, and the later rows barely move. AH QD is group 2
(offsuit high cards) in `poker_hand_groups.json`.

`deploy/README_deploy_opponent_model.md` explains the `RANGE_MODEL` switch and how the bot uses it.
The model is trained on very little data so far (3 runs, no fold examples), so keep
`RANGE_MODEL` on `shadow` until it has been validated on more runs.
