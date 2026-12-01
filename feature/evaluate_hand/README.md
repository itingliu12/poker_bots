# Hand evaluation

For the current staged bot, see [the strategy interface and limitations](../ai_strategy/README.md).
It uses the action-free `evaluate_preflop_data` API and supports explicit pot
eligibility. The historical integration notes below also describe the separate
legacy `poker_ai.py` policy, which retains its baseline-advice interface.

## Preflop foundation (Step 1)

`preflop_evaluator.py` provides the structured preflop evaluation API.

```python
from feature.evaluate_hand.preflop_evaluator import strategy_handoff

evaluation = strategy_handoff(
    {"rank": 14, "suit": "spades", "label": "AS"},
    {"rank": 13, "suit": "spades", "label": "KS"},
    num_opponents=2,
    amount_to_call=10,
    pot_before_call=40,
    legal_actions=("fold", "call"),
)
```

The JSON-serializable result includes `hand_key`, `equity_vs_random`,
`equity_rank` (1 is strongest), `percentile_from_top` (rank/169, a fraction),
`estimated_call_pot_odds`, `suggested_action`, `rationale`, `street`,
`num_opponents`, and `confidence` (`baseline_only`).

The existing table covers all 169 categories and 1–9 opponents. It is validated
and cached once per process; rankings are cached per opponent count. Missing or
invalid table data raises an error instead of inventing an equity estimate.
Inputs accept visible server cards, internal rank/suit tuples, or strings such
as `AS`. Hidden cards, duplicates, and invalid inputs raise `ValueError`.

Equity is an estimate against random hands; the table's generation assumptions
have not been verified. Category percentile does not weight the different
numbers of physical card combinations. Baseline advice considers only category
ranking, immediate pot odds, a safety margin, and supplied legal actions.
It returns `undetermined` when no supported action fits, including when the
equity fails the margin and folding is unavailable. It does not send actions,
choose bet sizes, model side pots, or account for position or opponent ranges.

The caller must supply the active opponent count, cap the call at hero's stack,
and supply actual legal actions. The default actions are illustrative. Strategy
remains responsible for final legal decisions, including raise sizing.

Run the focused tests from the repository root:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Strategy integration (Step 2)

`j_poker_bot/poker_ai.py` now consumes this handoff before the flop. It counts
non-folded players with two dealt cards, including disconnected all-in players.
Opponent card placeholders are counted without reading hidden card values.
Calls use the server's `current_bet` and are capped at hero's remaining stack.
Existing player statistics adjust the safety margin; they do not change the
table's random-hand equity into range-specific equity.

The strategy supports check/call/fold and filters the returned suggestion to
that supported action set. Raising remains disabled until strategy tracks
betting reopening rights and chooses legal raise targets. The server does not
expose those rights directly in snapshots. No amount is sent for these three
actions; the server calculates call payment.

Invalid/missing preflop data or more than nine active opponents causes a logged
check-if-free/fold-otherwise fallback rather than an invented table estimate.
Step 4 below replaces the earlier postflop Monte Carlo implementation.
Pot odds remain a simple estimate, without side-pot eligibility adjustments.

`tests/fixtures/preflop_server_state.json` is a sanitized snapshot generated
locally from the adjacent server's `PokerEngine.snapshot('hero')`. Three
anonymous players were added in hero/opponent-1/opponent-2 order, and a hand
was started using an unshuffled deck ordered by suit then rank. Opponent cards
are masked by the server itself. Integration tests read this fixture offline;
they require neither the server repository nor a running server.

## Showdown verification (Step 3)

`hand_score.best_score` ranks 5–7 distinct visible cards. It returns a category
and a tuple of tie breakers; larger scores win. It accepts server dictionaries
or internal rank/suit pairs, including generators of those cards. It rejects
duplicates, hidden cards, invalid ranks/suits, and hands outside the supported
size range. It no longer reports incomplete hands as high-card showdowns.
The existing `score_five` compatibility alias remains available.

Comments explain why the optimized flush-first check is safe for at most seven
cards, how rank bit masks handle ace-low straights, and how group ranks and
kickers resolve ties. No ranking defect was found for valid 5–7-card inputs.

Tests cover all categories, wheel straights, multiple possible straights, two
triplets, three pairs, all relevant kickers, board-only ties, suit independence,
card blockers, and equal pot shares in multiway ties. A simple independent
five-card reference checks 3,000 seeded random 5/6/7-card hands by enumerating
all five-card subsets. The existing preflop/strategy tests also remain in the
fast suite.

For exhaustive five-card validation (separate from the fast suite), run:

```sh
PYTHONPATH=. python3 tests/check_all_five_card_hands.py
```

This checks every one of the 2,598,960 physical five-card hands, including tie
breakers, against the independent reference and verifies exact category counts.
Six/seven-card validation is sampled rather than exhaustive.

## Shared postflop evaluation (Step 4)

`postflop_evaluator.evaluate_postflop` handles flop, turn, and river using the
same interface. It accepts hero's two visible cards, a 3/4/5-card board, and
one weighted specific-combination range per active opponent. Use server card
dictionaries or internal `(rank, suit_index)` cards. Range mapping keys are
two-card tuples; a range is not a 169-category preflop table.

```python
from feature.evaluate_hand.postflop_evaluator import evaluate_postflop

result = evaluate_postflop(
    [(14, 3), (14, 0)],                  # AS AH
    [(2, 0), (3, 1), (7, 2), (9, 3)],  # turn board
    opponent_ranges=[{
        ((13, 3), (13, 0)): 2,          # KS KH, twice the prior weight
        ((11, 3), (11, 1)): 1,          # JS JD
    }],
    seed=42,
)
payload = result.to_strategy_payload()
```

Ranges are normalized after removing hero/board blockers. Zero weights are
removed; reversed copies of a combination have their weights combined. An
empty legal range raises an error rather than silently becoming random hands.
Omit a range (or supply `None` for that opponent) for a uniform legal prior.
The new opponent model supplies action-conditioned ranges by default. Strategy
callers can also pass `opponent_ranges={player_id: range_mapping}`
to `choose_action` to use custom weights.

Heads-up evaluation enumerates every legal combination/runout when the work
fits `max_exact_outcomes`; a full river range has 990 combinations. Larger
heads-up problems and all multiway problems use Monte Carlo. Joint draws that
reuse a physical card are rejected in full, preserving the product of supplied
prior weights conditioned on compatibility. These priors approximate opponents
independently; they do not model behavioral correlations between players.
Runouts are drawn uniformly from the remaining cards after all opponent hands.

The result reports:

- `showdown_equity`: expected pot share, including multiway split ties.
- `win_probability`, `tie_probability`, `loss_probability`: hero wins outright,
  shares the best hand, or loses. A tie among opponents that beat hero is a loss.
- `current_range_advantage`: probability hero is strictly ahead of every sampled
  opponent on the current board, excluding ties. This is not final equity.
- `hero_hand_class`: made-hand category, such as pair/flush, not a positional
  description such as top pair.
- `method`, `samples`, `attempts`, `opponent_range_summary`, `confidence`,
  `equity_standard_error`, and `budget_exhausted`: computation details.

For exact results, `samples` counts enumerated outcomes and sampling error is
zero, conditional on the supplied ranges. Monte Carlo error describes sampling
uncertainty only; it does not establish that the range model is correct.
Seeded runs reproduce results when the sample target is reached before the
wall-clock deadline. `samples`, `max_attempts`, and `time_limit` bound simulation;
incompatible ranges fail within those budgets. Partial Monte Carlo runs report
their actual sample count and `budget_exhausted=True`. Exact enumeration raises
on timeout rather than returning a biased partial enumeration.

The live strategy uses up to 500 draws and a 0.5-second evaluator budget, with
exact heads-up work capped at 5,000 outcomes. Invalid ranges/timeouts use the
documented check-if-free/fold-otherwise fallback. The older float-returning
`estimate_equity` delegates postflop work to this shared evaluator. Strategy
still chooses check/call/fold from pot odds and the existing safety margin;
raising and side-pot eligibility adjustments remain unimplemented; action-based
range updates come from the new opponent model described below.

Tests compare exact flop/turn/river results with independent enumeration,
sampled estimates with exact results, and multiway collision sampling with a
known conditional distribution. Sanitized actual server snapshots for all
three streets are stored in `tests/fixtures/postflop_server_states.json`.
They use the same deterministic deal as the preflop fixture, with players
checking/calling until river; opponent cards remain masked throughout.

## Opponent model integration after merging main

The bot uses main's neural action-likelihood model and Bayesian tracker in
`feature/opponent_model/hand_range_inference/`. Our preflop foundation, verified
showdown scorer, shared postflop equity evaluator, comments, and tests remain.

Normal bot startup uses the new opponent model. One switch controls inference:

| Setting | Effect |
|---|---|
| `RANGE_MODEL=off` | No predictor is constructed; equity uses uniform legal ranges. Logging and historical statistics remain active. |
| `RANGE_MODEL=shadow` | Main's checkpoint predicts and records ranges; predictions do not affect decisions. |
| `RANGE_MODEL=on` (default) | Specific-combination weights feed postflop equity. Preflop uses main's group-based call-margin adjustment when historical stats are available. |

```sh
RANGE_MODEL=off .venv/bin/python j_poker_bot/bot_client.py
RANGE_MODEL=shadow .venv/bin/python j_poker_bot/bot_client.py
RANGE_MODEL=on .venv/bin/python j_poker_bot/bot_client.py
```

Use `RANGE_MODEL_PATH` to select another compatible checkpoint. PyTorch and NumPy
are installed in the local environment; after recreating the server environment,
install these additional dependencies to test neural inference:

```sh
.venv/bin/python -m pip install 'torch>=2.15.0' 'numpy>=2.5.5'
```

`OpponentTracker.ranges` retains main's live predictor object. Its new
`equity_ranges()` adapter returns copies of weighted internal-card combinations
only in on mode. `LiveRangeTracker.weighted_ranges()` exposes the underlying
specific holdings; ten starting-hand group totals alone would lose information
needed for blockers and showdown equity. Players without learned weights use
uniform priors. Learned ranges and the group-margin correction are not both
applied postflop, avoiding counting the same range information twice.

Action likelihoods use the board before the action. New public board blockers
are then applied to every opponent. Opponents' hidden/showdown cards do not
enter online inference. Duplicate/control broadcasts do not replay actions;
older-hand snapshots are ignored. Action extraction uses the server's full
`current_bet` for short blinds, with a fallback for older recordings.

Missing PyTorch/checkpoints leave play functional with uniform ranges. Full
historical statistics are computed at hand boundaries instead of every turn;
raw snapshots are retained for export, so memory and boundary processing costs
still grow with session length. Prediction logs accumulate under
`hand_range_inference/deploy/logs/`. Raw logs remain enabled unless
`RECORD_RAW_LOG=0`; they accumulate under `feature/opponent_model/raw_logs/`.
The summary action/hand CSVs are overwritten at shutdown, so retain raw logs.

Main includes training, held-out-run evaluation, replay and logging tools. Its
README notes only three training runs and no fold examples, so shadow mode is
appropriate for gathering evidence before relying on predictions. More logs
do not train automatically; explicitly retrain/evaluate later. Showdown labels
are a selected sample and do not reveal folded hands.

Run both the local evaluator/client suite and main's model tests:

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest feature.opponent_model.hand_range_inference.tests.test_hand_range_inference feature.opponent_model.hand_range_inference.tests.test_deploy -v
```

Reproduce offline integrated checks (no server process or live actions):

```sh
.venv/bin/python scripts/benchmark_hand_evaluation.py --hands 30 --players 3 --range-mode off
.venv/bin/python scripts/benchmark_hand_evaluation.py --hands 30 --players 3 --range-mode shadow
.venv/bin/python scripts/benchmark_hand_evaluation.py --hands 30 --players 3 --range-mode on
```

`reports/merged_model_*.json` record this integration's timings, accepted actions,
fallbacks and log/engine chip-accounting agreement. Tests/benchmarks preserve
existing gameplay logs and write validation CSVs only to temporary directories.
These scripted opponents and small samples establish functionality, not improved
competitive strength. The bot still uses check/call/fold and simple pot odds;
raising and side-pot adjustments remain unimplemented.
