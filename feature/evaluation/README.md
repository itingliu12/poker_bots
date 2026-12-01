# Evaluation & Experiments

Tools to measure how well the poker bots play: automated tournaments, statistics,
baseline-vs-improved comparisons, charts and a report. Teammates' code (the bots, the
opponent model, the server engine) is used as-is and never modified.

The latest report is in [`results/REPORT.md`](results/REPORT.md).

## Files

| File | Purpose |
|---|---|
| `strategies.py` | Every strategy a tournament can seat, behind one interface (`act(state)`). |
| `experiment_config.py` | Experiment settings loaded from `configs/*.json`. |
| `tournament_runner.py` | Seeded, reproducible tournaments on the server's own engine, in-process. |
| `live_runner.py` | The same, played over websockets against a running server. |
| `analyze_logs.py` | Statistics from raw logs already recorded by `bot_client.py`. |
| `collect_statistics.py` | Result CSV formats and all statistics (win rate, BB/100, CIs...). |
| `compare_strategies.py` | Paired baseline vs candidate comparison with a 95% CI. |
| `generate_charts.py` | Comparison table and charts per experiment. |
| `report.py` | Writes `results/REPORT.md` from the recorded data. |
| `check_reproducibility.py` | Checks that two runs of the same config produced identical results. |
| `validate_findings.py` | Checks net-chip accounting against the engine, and summarises rejected actions. |
| `configs/` | Ready-made experiments. |
| `tests/` | Unit tests (synthetic data, real engine, real logs). |
| `results/` | All experiment output. Summaries, charts and the report are committed; the large `hands.csv` / `decisions.csv` stay local (`results/.gitignore`) and can be regenerated exactly from the configs. |
| `output/` | Left for `bot_client.py`, which overwrites `action_log.csv` / `hand_log.csv` here (gitignored). Nothing in this framework writes to it. |

## Setup (Windows PowerShell)

The virtual environment lives one folder above the repo, at `POKER BOT\.venv`
(where the repo's `.venv\pyvenv.cfg` points), with `websockets`, `numpy`, `pandas`
and `matplotlib`. Run everything from the repo root:

```powershell
cd "C:\Users\loren\OneDrive\Documents\POKER BOT\poker_bots"
$py = "C:\Users\loren\OneDrive\Documents\POKER BOT\.venv\Scripts\python.exe"
```

(Or activate it with `& "..\.venv\Scripts\Activate.ps1"` and use `python`. If PowerShell
refuses to run the script, use `$py` as above instead.)

The project's `uv.lock` includes pandas and matplotlib. To install the locked versions
with uv instead (this also installs torch for the range model):

```powershell
uv sync --locked
```

Regenerate the lockfile with uv 0.12.x (`uv lock`); newer uv versions rewrite it in a
newer lockfile format.

The tournament runner imports the server engine from `ai-poker-server/` or
`ai-poker-server-master/` at the repo root, or from the folder in `$env:POKER_SERVER_DIR`.

## Running experiments

```powershell
# 1. Run a tournament (config path, or a file name in configs/)
& $py -m feature.evaluation.tournament_runner field_model.json

#    quick try-out with fewer games/hands under another name
& $py -m feature.evaluation.tournament_runner field_model.json --num-seeds 2 --hands 30 --experiment-id try_1

#    continue an interrupted run (finished games are kept and skipped)
& $py -m feature.evaluation.tournament_runner field_model.json --resume

# 2. Tables and charts
& $py -m feature.evaluation.generate_charts field_model

# 3. Baseline vs improved
#    two strategies at the same table:
& $py -m feature.evaluation.compare_strategies head_to_head --baseline team_bot_no_model --candidate team_bot
#    one experiment per strategy, same seeds/opponents:
& $py -m feature.evaluation.compare_strategies field_baseline --baseline team_bot_no_model `
    --candidate-experiment field_model --candidate team_bot --name field_model_vs_baseline
#    every comparison in the report (all experiments must have been run):
& $py -m feature.evaluation.run_comparisons

# 4. Statistics from logs recorded on the live server
& $py -m feature.evaluation.analyze_logs

# 5. Report
& $py -m feature.evaluation.report

# Checks
#    same config run twice (e.g. with --results-dir $env:TEMP\a and $env:TEMP\b) -> identical?
& $py -m feature.evaluation.check_reproducibility $env:TEMP\a\field_model $env:TEMP\b\field_model
#    net-chip accounting vs the engine, and rejected actions -> results/validation/
& $py -m feature.evaluation.validate_findings

# Tests
& $py -m unittest discover -s feature/evaluation/tests -t .
```

A run refuses to overwrite an existing `results/<experiment_id>/`; use `--resume` or a
new `--experiment-id`.

### Live server

Start the server (`docker compose up --build -d poker-server` in the server folder), then:

```powershell
& $py -m feature.evaluation.live_runner heads_up_raise_bot.json --hands 20
# with the real bot process as an extra seat (start it in another terminal first):
#   cd j_poker_bot; $env:RECORD_RAW_LOG = "0"; & $py bot_client.py
#   (RECORD_RAW_LOG=0 stops it adding its own copy of the log to feature/opponent_model/raw_logs)
& $py -m feature.evaluation.live_runner heads_up_raise_bot.json --hands 20 --external csc4444-bot-j
```

Results go to `results/<experiment_id>_live/`. Live play cannot be seeded, and a
player id keeps its chips until the server restarts.

## Strategies

| Name | What it runs |
|---|---|
| `team_bot` / `team_bot_no_model` | `j_poker_bot/poker_ai.choose_action`, the README's "existing baseline": check, call or fold only. |
| `staged_bot` / `staged_bot_no_model` | `feature/ai_strategy/leak_guard.make_decision`, also used by `bot_client.py`: the staged policy plus upstream guard rules, preserving match safeguards and legal bounds. `params: {"samples": N}` sets the Monte Carlo budget (default 500). The runner supplies its actual hand limit; `params: {"match_hands": null}` disables deadline optimization for a baseline comparison. |
| `street_bot` / `street_bot_no_model` | `feature/ai_strategy/j_poker_bot_peter.choose_action`: hand groups preflop, value bets and semi-bluffs. Not used by `bot_client.py`. |
| `call_station`, `raise_bot`, `random` | Simple opponents (the server's demo bot, the teammate raise bot, random legal actions). |

The Team J strategies get exactly what `bot_client.py` passes: `OpponentTracker.historical_stats()`
and `equity_ranges()` (`None` unless the range model is on). The `_no_model` versions pass no
opponent data. All three would leave their postflop Monte Carlo unseeded; the wrappers pass
it a seed drawn from the seat's seeded generator so games stay reproducible.

## Adding a strategy

In `strategies.py`:

```python
@register("my_bot", "One-line description")
class MyBot(Strategy):
    def __init__(self, aggression=1.0):      # "params" from the config
        self.aggression = aggression

    def act(self, state):                    # the state a websocket bot receives
        return "call", 0                     # (action, raise target); the target is only used for "raise"
```

Then put `{"strategy": "my_bot", "params": {"aggression": 2}}` in a config's `seats`.
`self.player_id` and a seeded `self.rng` are set before each game; override `observe`
to see every state broadcast. Use a `label` to run the same strategy with different
params as separate entries.

## How experiments are made fair

- **Same cards.** The deck is shuffled by a generator seeded per game, so a seed deals
  the same cards whatever the strategies do. Global `random` (used by the equity
  simulation) is re-seeded per game.
- **Same seats.** With `rotate_seats`, each seed is played once per seating, so every
  strategy plays every seat with the same cards. `configs/aa_sanity.json` checks this:
  two identical bots must finish exactly level on every seed.
- **Same rules.** Stacks and blinds default to the server's (1000 chips, 10/20), and every
  game starts with fresh stacks.
- **Honest uncertainty.** All rotations of a seed share the same cards, so the seed, not
  the game, is the independent unit for confidence intervals and paired comparisons.

## Metrics

| Metric | Definition |
|---|---|
| net | chips after the hand minus chips before it |
| BB/100 | big blinds won per 100 hands dealt, pooled: sum(net/BB) / hands x 100 |
| hand win rate | share of hands in which the player received chips from the pot |
| game win rate | share of games finished as chip leader (ties shared) |
| showdown rate / win rate | hands reaching showdown with 2+ players, and the share of those won |
| decision time | wall-clock time of the strategy's `act` call (in-process and live seats) |
| invalid actions | actions the engine rejected; the runner then checks, else calls, else folds (each one is listed in `rejections.csv`) |

## Result files (`results/<experiment_id>/`)

`config.json` (exact settings), `games.csv` (one row per game, with status and any
error), `hands.csv` (one row per player per hand), `decisions.csv` (one row per
decision), `rejections.csv` (one row per action the engine refused: the attempted action,
the engine's reason, and the fallback that was applied), `errors.log` (tracebacks of
failed games), `summary_by_strategy.csv`, `summary_by_player.csv`,
`strategy_comparison.csv/.md` and the charts. Comparisons go to `results/comparisons/`;
accounting and reproducibility checks to `results/validation/`.

## Notes for teammates

These were found while analysing results; the teammates' code was not changed.
Details and per-hand data: `results/validation/`.

- `feature/opponent_model/extract_game_log.py` (`net`) is wrong in two situations,
  one per server build:
  - **Newer build (the recorded live logs):** an uncalled bet returned to the raiser is
    not counted, so `net` under-reports the raiser's profit (5 of 44 live hands).
  - **`ai-poker-server-master`:** there is no SHOWDOWN snapshot, so a hand that ends at
    showdown looks like it ended by a fold and the closing call is not inferred. The
    caller's `net` is then overstated by that call, 10 to 80 chips (336 of 1922 hands in
    a 20-game engine replay).

  `analyze_logs.py` does not use that `net`: it reads the stacks the server reports
  after each payout, and counts a showdown when more than one player had not folded at
  the payout. Checked against independent truth (next hand's starting stacks; the
  engine's own stacks), it was right in every hand of both builds.
- `raise_bot.py`, `strategy.py`, `j_poker_bot_peter.py` (and once the `random` test bot)
  sometimes raise after a short all-in, which the server refuses ("A short all-in did not
  reopen raising"); the runner then calls. The state a bot receives does not say when
  raising is closed, so a bot cannot easily avoid this. Counts per experiment:
  `results/validation/findings.md`.
- On `ai-poker-server-master`, when the big blind cannot post in full, the engine sets
  `current_bet` to that short amount, below the small blind's bet. The small blind then
  has nothing to call, but the engine refuses its check ("Cannot check while facing a
  bet") because its bet differs from `current_bet`; the runner's fallback call is
  accepted. This is an engine quirk and hits any bot in that seat (seen for
  `call_station`, `team_bot` and `staged_bot`), a few times per experiment at most.
- `bot_client.py` reads `state["current_bet"]` directly, which `ai-poker-server-master`
  does not broadcast; against that server build it stops with `KeyError: 'current_bet'`
  on its first turn. It works with the newer server build that sends the field.
- `poker_ai.py`, `strategy.py` and `evaluate_pair.estimate_equity` (used by
  `j_poker_bot_peter.py`) call `evaluate_postflop` without a seed, so live play is not
  reproducible; the evaluation wrappers supply one (see Strategies).
