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

## Loading the bots

Use one terminal per step, and run `source .venv/bin/activate` in each one first, from the
repo root. The steps are also in `run_poker_simulation.txt`.

### 1. Start the server

```
cd ai-poker-server && docker compose up --build -d poker-server
```

Without Docker, use `cd ai-poker-server && python -m uvicorn app.server:app --port 8000`.
Open <http://localhost:8000> in a browser to watch the table. Stop the Docker server with
`docker compose down` (from `ai-poker-server/`).

The server seats at most 6 players (`max_players` in `ai-poker-server/config.toml`) and plays
matches of 100 hands.

### 2. Load our bot

```
cd j_poker_bot && python bot_client.py
```

It joins as player ID `Lao_of_Probabilities` (shown as "Lao of Probabilities"). Every
decision goes through `feature/ai_strategy/leak_guard.py`, which wraps the staged
strategy in `feature/ai_strategy/strategy.py`. The opponent model is on.

To play on the class server instead of your own, replace `SERVER_HOST` with the address
your instructor gave you:

```
cd j_poker_bot && POKER_WS_URL=ws://SERVER_HOST:8000/ws python bot_client.py
```

| Variable | Default | Effect |
|---|---|---|
| `POKER_WS_URL` | `ws://localhost:8000/ws` | Server to connect to. |
| `RANGE_MODEL` | `on` | Opponent hand-range model: `on`, `shadow` or `off` (see below). |
| `RANGE_MODEL_INPUTS` | `auto` | `auto` uses the base MLP, then the KPI MLP once every opponent in the hand has played more than 20 hands; `base` or `kpis` forces one. |
| `RECORD_RAW_LOG` | `1` | Saves every server broadcast to `feature/opponent_model/raw_logs/`; `0` turns it off. |

### 3. Load opponents

Add any mix, up to 6 players in total including our bot. Each runs in its own terminal from
the repo root. A bot's player ID is its first argument; give two copies of a bot different IDs.

```
# Server demo bots (call stations). --count sets how many.
cd ai-poker-server && python scripts/demo_bots.py --count 2

# Raises at random, for raise data
python feature/opponent_model/creating_bot/raise_bot.py raise-bot-1

# Fixed playing styles, whose actions depend on their cards
python feature/opponent_model/creating_bot/lag_bot.py lag-bot-1
python feature/opponent_model/creating_bot/tag_bot.py tag-bot-1
python feature/opponent_model/creating_bot/loose_passive_bot.py loose-passive-bot-1
python feature/opponent_model/creating_bot/tight_passive_bot.py tight-passive-bot-1

# Plays feature/ai_strategy/j_poker_bot_peter.py
python feature/opponent_model/creating_bot/peter_bot_1.py peter-bot-1
```

To use a server other than `localhost`, add `--url ws://HOST:8000/ws` to the raise and style
bots, and set `POKER_WS_URL` for `demo_bots.py` and `peter_bot_1.py`.

### 4. Start and stop

Once everyone has joined, click **Start** in the browser. `demo_bots.py --auto-start` starts
every hand instead. Stop a bot with Ctrl+C.

### Automated training runs

To play long games without the browser, `run_training_games.py` starts its own server on port
8765 and seats our bot, `peter-bot-1` and the four style bots, saving each run to `raw_logs/`:

```
python feature/opponent_model/creating_bot/run_training_games.py --runs 4 --hands 1000
```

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
diagnostics. The `leak_guard` rules are enabled through the
same structured interface for the live client and evaluation
runner (see `feature/ai_strategy/README.md`). The live client uses the fields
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
