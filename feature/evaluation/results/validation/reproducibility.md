# Reproducibility check

Checked with `python -m feature.evaluation.check_reproducibility DIR_A DIR_B`, which
compares `config.json` and every row of `games.csv`, `hands.csv`, `decisions.csv` and
`rejections.csv` in order. Only `experiment_id` and the timing columns
(`decision_ms`, `duration_s`) are ignored.

## Same config, same seeds, run twice (2026-11-28)

All 15 configs were run in two separate Python processes, at the same time, into two
empty results folders:

```powershell
foreach ($c in (Get-ChildItem feature\evaluation\configs\*.json).BaseName) {
  & $py -m feature.evaluation.tournament_runner "$c.json" --results-dir $env:TEMP\eval_runs\run1   # and run2
}
& $py -m feature.evaluation.check_reproducibility $env:TEMP\eval_runs\run1\field_staged $env:TEMP\eval_runs\run2\field_staged
```

| experiment | games | hands rows | decisions | rejections | run 1 vs run 2 | stored results vs run 1 |
|---|---|---|---|---|---|---|
| aa_sanity | 40 | 8000 | 32000 | 0 | identical | identical |
| field_baseline | 100 | 25527 | 98696 | 14 | identical | identical |
| field_model | 100 | 25027 | 98844 | 14 | identical | identical |
| field_staged | 100 | 8550 | 33177 | 21 | identical | identical |
| field_staged_no_model | 100 | 9176 | 35234 | 23 | identical | identical |
| field_staged_1000 | 100 | 8498 | 33170 | 23 | identical | identical |
| field_street | 100 | 10439 | 34431 | 48 | identical | identical |
| field_street_no_model | 100 | 10356 | 34146 | 43 | identical | identical |
| head_to_head | 100 | 32723 | 111926 | 0 | identical | identical |
| head_to_head_staged | 100 | 6400 | 22070 | 7 | identical | identical |
| head_to_head_upgrade | 100 | 11384 | 40795 | 3 | identical | identical |
| head_to_head_ai_strategies | 100 | 7009 | 22379 | 20 | identical | identical |
| heads_up_raise_bot | 100 | 12610 | 51035 | 0 | identical | identical |
| heads_up_raise_bot_staged | 100 | 1136 | 4389 | 2 | identical | identical |
| heads_up_raise_bot_street | 100 | 2108 | 5145 | 19 | identical | identical |

The stored results in this folder are run 1, copied in and then checked against it.

### What it took to get there

- The team's evaluators now call `evaluate_postflop` with `seed=None`, so each call
  creates its own unseeded `random.Random`. Per-game re-seeding cannot reach that
  generator: `poker_ai.py`, `strategy.py`, and `j_poker_bot_peter.py` through
  `evaluate_pair.estimate_equity`. The wrappers in `strategies.py` now pass every
  evaluation a seed drawn from the seat's seeded generator. The test
  `test_every_postflop_evaluation_is_seeded` checks that no evaluation is left unseeded.
- The first run of the four `street_bot` experiments was made before its wrapper was
  seeded and did not reproduce (it differed after a few hundred decisions). Those four were
  run again twice with the fix, and only the reruns are used.
- An unseeded evaluation only changes a decision near a threshold, so a short run can
  match by chance: a 30-hand smoke test of the unfixed street bot did. Only full-length
  runs, plus the seed test above, are taken as evidence.

## Interrupted and resumed

`field_model`, `head_to_head` and `heads_up_raise_bot` were cut off in both runs, when the
shell running the batch was aborted. They had between 45 and 87 of their 100 games
written. Each was continued with `--resume`. The resumed runs are identical to each other,
with 100 games each and no game repeated or skipped. All their rows passed the accounting
checks below.

The unit tests also cover the cases a real kill rarely hits: a game half-written when
the process stops (its partial rows are dropped and the game is replayed), and failed
games (re-run on resume, leaving one row each).

## Accounting and rejection checks (both runs, all 15 experiments)

- Every experiment has its configured number of games (seeds x seat rotations), all
  `ok`, with no `errors.log`.
- Every hand's nets sum to zero, `net = end_stack - start_stack`, each hand starts from
  the previous hand's end stack, every game starts at 1000 chips, and the table total
  never changes.
- `games.csv` `hands_played` matches `hands.csv` for every game.
- Every decision the engine refused has exactly one `rejections.csv` row, and every
  fallback was a legal `call`.

## Nondeterminism

- Only timings differ between runs (`decision_ms`, `duration_s`). Decision times were
  measured with up to eight experiments running at once.
- The postflop evaluator also stops at a wall-clock limit: 0.5 s in the bot, 1.0 s through
  `estimate_equity`. All 15 experiments reproduced, so the sample budget was always reached
  first. On a much slower or busier machine, that limit could make results depend on timing.
- In-process results depend on the seed, the strategy code and the engine code. A change to
  any of them, for example a teammate updating `strategy.py`, changes the results, so record
  the commit used for each experiment.
- Live-server games (`live_runner.py`) cannot be seeded and are not reproducible.
- Not checked: the torch-based range model (`RANGE_MODEL=on`), which was not run.
