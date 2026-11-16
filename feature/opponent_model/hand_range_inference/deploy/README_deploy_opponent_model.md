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
