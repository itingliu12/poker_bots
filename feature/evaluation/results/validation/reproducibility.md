# Reproducibility check

Checked with `python -m feature.evaluation.check_reproducibility DIR_A DIR_B`, which
compares `config.json` and every row of `games.csv`, `hands.csv`, `decisions.csv` and
`rejections.csv` in order. Only `experiment_id` and the timing columns
(`decision_ms`, `duration_s`) are ignored.

## Same config, same seeds, run twice

All five configs were run in two separate Python processes, at the same time, into two
empty results folders:

```powershell
foreach ($c in 'aa_sanity','field_baseline','field_model','head_to_head','heads_up_raise_bot') {
  & $py -m feature.evaluation.tournament_runner "$c.json" --results-dir $env:TEMP\repro\run1   # and run2
}
& $py -m feature.evaluation.check_reproducibility $env:TEMP\repro\run1\field_model $env:TEMP\repro\run2\field_model
```

| experiment | games | hands rows | decisions | rejections | run 1 vs run 2 | stored results vs run 1 |
|---|---|---|---|---|---|---|
| aa_sanity | 40 | 8000 | 32000 | 0 | identical | identical |
| field_baseline | 100 | 25504 | 98474 | 15 | identical | identical |
| field_model | 100 | 24949 | 98301 | 13 | identical | identical |
| head_to_head | 100 | 32856 | 112383 | 0 | identical | identical |
| heads_up_raise_bot | 100 | 12308 | 50093 | 0 | identical | identical |

The stored results in this folder were produced earlier by the previous version of the
code, before `rejections.csv` existed; apart from that file they matched the new runs
row for row. The `rejections.csv` files now stored are copies from run 1.

## Interrupted and resumed

`field_model` was started as a separate process and killed with `Stop-Process -Force`
after 75 s (37 of 100 games written), then continued with `--resume`. The resumed run
started at game 38 and is identical to the uninterrupted run 1: 100 `games.csv` rows,
100 distinct game ids, no duplicated (game, hand, player) rows, and every hand and
decision row equal.

The unit tests also cover the cases a real kill rarely hits: a game half-written when
the process stops (its partial rows are dropped and the game is replayed), and failed
games (re-run on resume, leaving one row each).

## Nondeterminism

- Only timings differ between runs (`decision_ms`, `duration_s`).
- In-process results depend on the seed, the strategy code and the engine code. A
  change to any of them (for example a teammate updating `poker_ai.py`) changes results,
  so record the commit used for each experiment.
- Live-server games (`live_runner.py`) cannot be seeded and are not reproducible.
- Not checked: the torch-based range model (`RANGE_MODEL=on`), which was not run.
