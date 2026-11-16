# opponent_model

Records what the other players do at the table, turns it into hands and per-player
statistics, and uses it to estimate what each opponent is holding.

All commands run from the repo root (`poker_bots/`).

## Data pipeline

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
| `extract_game_log.py` | Rebuilds each hand from the broadcasts: blinds, every action with the state before it, board, showdown cards, payouts. `build_action` builds one action record and is reused live. |
| `write_game_log_csv.py` | Writes the hands as flat CSVs: one row per action in `game_log/`. |
| `extract_player_stats.py` | Computes the KPIs per player and writes `player_logs/<run>/`. |
| `raise_bot.py` | A test opponent that raises at random, to generate raise data. |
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
- `game_log/` one CSV per run, one row per action.
- `player_logs/<run>/`
  - `kpis.csv`: one row per player, full-run aggregates.
  - `<player>.csv`: every action that player took, with `hole_cards` and `hand_group` (known only at showdown), `actual_hand` (made hand at that moment), and `big_blind`.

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

`deploy/README_deploy_opponent_model.md` explains the `RANGE_MODEL` switch and how the bot uses it.
The model is trained on very little data so far (3 runs, no fold examples), so keep
`RANGE_MODEL` on `shadow` until it has been validated on more runs.
