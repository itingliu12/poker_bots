# deploy

Runs the range tracker inside the live bot: it records the 10
group probabilities after every opponent action (see RANGE_MODEL below for
whether they also affect play).

- `live.py` `LiveRangeTracker`: feed it every state broadcast. Never raises, and
  disables itself (the bot plays as before) if the checkpoint will not load.
- `simulate.py`: dry run on a recorded raw log, no server needed.
- `logs/`: shadow logs, one CSV per bot run (`hand_number, seq, player, street, action, ms, g1..g10`).

## Turn it on

`RANGE_MODEL` has three settings. The bot defaults to `on` in this branch:

| value | what happens |
|---|---|
| `off` | nothing: the bot plays exactly as before |
| `shadow` | records the 10 probabilities to `deploy/logs/`, decisions unchanged |
| `on` (default in the bot) | supplies specific-hand weights to postflop equity; preflop can use the group-based margin adjustment |

```
RANGE_MODEL=shadow python j_poker_bot/bot_client.py
RANGE_MODEL_PATH=/path/to/range_model.pt   # optional, default is neural_network/checkpoints/
```

## Which model: with or without KPIs

`RANGE_MODEL_INPUTS` picks the model; everything downstream (strategy.py,
bot_client.py, opponent_model.py) is the same for all three.

| value | model |
|---|---|
| `auto` (default) | loads both; each hand uses `kpis` if **every** opponent dealt into it has more than 20 finished hands of history, otherwise `base` |
| `base` | 27 inputs, `neural_network/checkpoints/range_model.pt` |
| `kpis` | 27 + vpip, pfr, aggression, fold_rate, hands_seen, `neural_network_incl_kpis/checkpoints/range_model_kpis.pt` |

```
python j_poker_bot/bot_client.py                          # auto
RANGE_MODEL_INPUTS=base python j_poker_bot/bot_client.py  # force one model
```

Auto rules (`AUTO_MIN_HANDS = 20` in `live.py`):
- Decided once at the start of each hand and kept for the whole hand, so a range is never built by two models.
- "Dealt into the hand" means a seat with chips (stack or bet > 0, or all-in); busted players do not hold the switch back.
- A hand counts for a player once they acted in it (a big blind whose blind is walked gets no hand).
- A new opponent sitting down sends the bot back to `base` until they too have more than 20 hands.
- If the KPI checkpoint will not load, auto runs on `base` alone.

`RANGE_MODEL_PATH` loads one checkpoint instead (no auto); its kind is read
from the checkpoint. The bot prints its setup and every switch
(`Range model: hand 24 switches to kpis`). Shadow logs have a `model` column
saying which model produced each row.

Live KPIs are counted from the hands this bot has watched, finished hands only,
with the same `extract_game_log` that wrote the training player logs (checked:
identical to `kpis.kpi_table` on 518 hand/player rows of three recorded runs).
History starts empty at bot start, like training's `--kpi-scope run`, so the
KPIs need about 20-50 hands before they help (see the sensitivity table in
`neural_network_incl_kpis/README.md`). The deployed checkpoint was trained with
`--kpi-scope all`. Against opponents it never trained on, the KPI model scored
worse than the base model in leave-one-player-out tests.

## Matches of 100 hands

The server plays matches of `max_hands` hands (100). A restart keeps every
seat and socket but starts `hand_number` again at 1. The bot keeps one
continuous count (`extract_game_log.HandNumbering`: match 2's hand 1 is 101),
so stats, KPI history and the `auto` switch carry across matches, since
player ids do not change. The same numbering is applied offline (in
`iter_unique_states`) and by the hole-card recorder, so a raw log spanning
several matches turns into player logs with unique hand numbers. Raw logs
keep the server's own numbers.

## Where it is wired in

- `j_poker_bot/opponent_model.py` imports `LiveRangeTracker` from here. `OpponentTracker`
  feeds it every state in `record()`, and its `stats()` adds `range_margin` for each
  opponent who has acted this hand (only when `RANGE_MODEL=on`). The strategy itself,
  `range_margin()`, is in that file: P(starting-hand groups 1-3) above 0.18 raises
  the equity needed to call, up to +0.10, and below it lowers it, down to -0.05.
  The constants are a first guess, not tuned on data.
- `j_poker_bot/bot_client.py` passes our player id to `OpponentTracker`.
- `j_poker_bot/poker_ai.py` adds `range_margin` before the flop when present.
  Postflop it uses the learned specific-combination weights through
  `OpponentTracker.equity_ranges()` and the shared equity evaluator, without
  also adding the group correction. Off and shadow supply no weights to play.
- `LiveRangeTracker.weighted_ranges()` returns copies of specific internal-card
  combinations and weights. New public blockers are applied to all opponents
  after the action likelihood uses the previous board.

If torch or the checkpoint is missing, the bot prints a message and plays without it.

## Check it without a server

```
python -m feature.opponent_model.hand_range_inference.deploy.simulate \
    feature/opponent_model/raw_logs/raw_log_20261108_231619.csv
```

It confirms the live path sees the same opponent actions as the offline logs and
reports the time per update.

## GRU models (default since 2026-12-01)

`RANGE_MODEL_ARCH=gru` (the default) loads the two GRUs fine-tuned on the class
games with 25% simulated hands:

| model | checkpoint |
|---|---|
| base | `gru/checkpoints/model_org_debug/range_gru_mix25.pt` |
| kpis | `gru_incl_kpis/checkpoints/model_org_debug/range_gru_kpis_mix25.pt` |

`RANGE_MODEL_INPUTS=auto` still switches from base to kpis once every opponent
in the hand has more than 20 finished hands. `RANGE_MODEL_ARCH=mlp` goes back
to the original Bayesian-tracker models.

The bot sees the same outputs as before (`deploy/gru_live.py`):

- `probabilities()` and `update()`: the GRU's 10 group probabilities.
- `weighted_ranges()`: same `{(card, card): weight}` format, over the holdings
  still possible (our hole cards and the board removed). Hybrid by default:
  the GRU sets each group's total, and a Bayesian tracker on the fine-tuned MLP
  (`neural_network/checkpoints/model_org_debug/range_model_mix25.pt`) splits
  it among the group's holdings, using the hand each holding makes on the
  board. Example: opponent calls preflop, bets a K♥7♣2♠ flop; inside group 2
  K♦T♥ (pair of kings) gets 3.22‰ and A♣Q♠ (ace high) 1.07‰, where an even
  split gave both 1.79‰. Group totals are unchanged. Costs about 2-3 ms per
  postflop action.

  `RANGE_MODEL_SHAPE=even` turns the hybrid off (even split inside each group,
  the GRU alone). If the MLP checkpoint cannot be loaded the bot prints a
  warning and uses the even split.
