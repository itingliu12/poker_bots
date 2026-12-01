# Poker Bots

CSC 4444 poker bot (Team J). The bot decides by comparing its equity with the pot odds,
adjusts how much it trusts a bet using statistics about the player who made it, and can
estimate which starting hands that player is likely holding.

## Layout

```
ai-poker-server/        the poker server (Docker) and demo bots
j_poker_bot/            our bot
  bot_client.py           connects to the server, records the game, plays
  poker_ai.py             existing baseline: call if equity beats the pot odds plus a margin
  feature/ai_strategy/    staged final decision policy used by the live bot
  opponent_model.py       per-player stats and range-model strategy used by poker_ai
feature/
  evaluate_hand/          hand ranking, preflop table, equity estimate
  opponent_model/         logs -> hands -> per-player KPIs -> hand-range model
  ai_strategy/            combines evaluations and opponent data into final actions
  ReadMe_opponent_model.md  full description of opponent_model/
run_poker_simulation.txt  commands to start the server and bots
```

## Setup

Python 3.12 with [uv](https://docs.astral.sh/uv/). From the repo root:

```
uv sync
source .venv/bin/activate
```

Dependencies include `websockets`, `torch` and `numpy` (the last two for the range model).

## Running a game

Each in its own terminal (also in `run_poker_simulation.txt`):

```
# 1. server
cd ai-poker-server && docker compose up --build -d poker-server      # stop: docker compose down

# 2. demo bots
cd ai-poker-server && python scripts/demo_bots.py --count 2

# 3. our bot
cd j_poker_bot && python bot_client.py

# 4. optional raising opponent, to generate raise data
python feature/opponent_model/creating_bot/raise_bot.py raise-bot-1
```

While it plays, the bot saves every server broadcast to `feature/opponent_model/raw_logs/`
(set `RECORD_RAW_LOG=0` to turn that off).

## Opponent model

Raw logs become per-player data and KPIs (VPIP, PFR, aggression factor, fold rate, WTSD,
showdown win rate, average raise size):

```
python -m feature.opponent_model.extract_player_stats    # raw_logs -> player_logs/<run>/
python -m feature.opponent_model.write_game_log_csv      # raw_logs -> game_log/
```

`player_logs/<run>/kpis.csv` has one row per player, and `<player>.csv` lists every action
with `hole_cards`, `hand_group`, `actual_hand` and `big_blind`. The hole cards are only known
for players who reached showdown. `poker_ai.py` already uses the KPIs to adjust its call margin.

## Hand-range inference model

`feature/opponent_model/hand_range_inference/` estimates the probability that an opponent
holds each of the 10 starting-hand groups (1 strongest, 10 weakest, from
`poker_hand_groups.json`), updated after every action they take.

- `neural_network/` a small MLP that learns P(fold/check/call/raise | candidate hand, situation).
- `bayesian/` applies Bayes' rule over every possible two-card hand and sums by group. It also has `replay.py` (step through a logged hand) and `evaluate.py` (compare with a baseline).
- `deploy/` runs it live inside the bot.
- `common/` feature code used by both parts, and `tests/`.

```
python -m feature.opponent_model.hand_range_inference.neural_network.train
python -m feature.opponent_model.hand_range_inference.bayesian.replay RUN_DIR --hand N --player ID
python -m feature.opponent_model.hand_range_inference.bayesian.evaluate
```

### Using it in the bot

Controlled by the `RANGE_MODEL` environment variable. It is on by default in this branch.

| `RANGE_MODEL` | Effect |
|---|---|
| `off` | Uses uniform opponent ranges while keeping gameplay logging active. |
| `shadow` | Records the 10 probabilities after every opponent action to `hand_range_inference/deploy/logs/`. Decisions unchanged. |
| `on` (default) | Supplies weighted opponent hands to the postflop equity evaluator. Preflop can adjust the call margin from the bettor's group probabilities (up to +0.10 or down to -0.05; untuned). |

```
cd j_poker_bot && RANGE_MODEL=shadow python bot_client.py
```

Without torch or a trained checkpoint the bot prints a message and plays without the model.

**Status:** trained on very little data (3 runs, no fold examples, one random raiser), and the
held-out check covers only 25 decision points. Use `shadow` and compare the logs with showdown
results before switching to `on`. See `feature/ReadMe_opponent_model.md` and
`feature/opponent_model/hand_range_inference/deploy/README_deploy_opponent_model.md`.

## AI decision stages

The final policy handles all four street stages in
`feature/ai_strategy/strategy.py`:

`make_decision` is the single decision pipeline for every stage. It
identifies the stage, selects the preflop or postflop evaluator, and applies
stage-specific configuration before returning an action with diagnostics.
It always returns a `Decision` with action, raise target, reason, and evaluation
diagnostics. The live client and evaluation runner apply the `main` branch's
`leak_guard` rules through the same structured interface. Match safeguards and
legal bounds take priority over guard overrides. The live client uses the fields
directly; the evaluation runner
uses `Decision.as_tuple()` for its common strategy interface.

The public community-card count determines which stage configuration applies.
The default match objective is first place after 100 hands. Deadline rules protect
secured leads and compare closed final-hand call/fold outcomes using final
standings; see [strategy details](feature/ai_strategy/README.md).

## Tests

```
python -m unittest feature.opponent_model.hand_range_inference.tests.test_hand_range_inference \
                   feature.opponent_model.hand_range_inference.tests.test_deploy
```

## Equity

**Equity** is the expected share of the pot a hand wins against an opponent's range, assuming the hand is played to showdown. A win counts fully and a tie counts as half:

$$
\text{Equity} = P(\text{Win}) + \frac{P(\text{Tie})}{2}
$$

- `P(Win)`: probability our hand beats the opponent's hand at showdown.
- `P(Tie)`: probability our hand and the opponent's hand tie (the pot is split).
