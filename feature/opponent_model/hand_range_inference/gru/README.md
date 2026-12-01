# gru and gru_incl_kpis

A recurrent range model: one GRU layer of 32 hidden units, then one fully
connected layer with 10 outputs, the starting-hand groups 1-10.

```
action 1 -> [GRU, 32 units] -> h1 -> [Linear 32->10] -> P(group | action 1)
action 2 -> [GRU, 32 units] -> h2 -> [Linear 32->10] -> P(group | actions 1-2)
   ...         (h carries the memory from one action to the next)
```

Unlike `neural_network/`, which predicts P(action | holding) and leaves the
range to the Bayesian tracker, the GRU outputs the range directly. So its
inputs can only be what an observer sees; the player's own group and made hand
are what it predicts.

```
gru/
  sequences.py     one sequence per (run, hand, player), one step per action
  model.py         GRURangeModel, checkpoint, GRURangeTracker (live, one action at a time)
  train.py         training CLI -> gru/checkpoints/range_gru.pt
gru_incl_kpis/
  train.py         the same with KPIs -> gru_incl_kpis/checkpoints/range_gru_kpis.pt
../compare_models.py   all four models on the same held-out decision points
```

## Inputs per action

| Positions | Input |
|---|---|
| 0-3 | action taken, one-hot (fold, check, call, raise) |
| 4-7 | street, one-hot |
| 8-10 | players left, to_call / pot, stack in big blinds (scaled as `common/features.state_scalars`) |
| 11-15 | `gru_incl_kpis` only: vpip, pfr, aggression, fold_rate, hands_seen, from hands before this one (`neural_network_incl_kpis/kpis.py`) |

The board cards are not inputs. As a 52-input multi-hot they were memorised:
held-out NLL was best after 2 epochs and reached 5.8 by epoch 300.

## Training

The MLP's strategy: the same run split (seed 0, 20% of runs held out), Adam,
lr 0.01, batches of 256 sequences, at most 300 epochs. The loss is the NLL of
the true group after every action. Added for the GRU: gradient clipping at 1.0
and early stopping on 10% of the **training** runs (`--stop-fraction`,
`--patience 20`), since it overfits within a few dozen epochs. The held-out
runs are never used for training decisions.

```
python -m feature.opponent_model.hand_range_inference.gru.train
python -m feature.opponent_model.hand_range_inference.gru_incl_kpis.train
python -m feature.opponent_model.hand_range_inference.compare_models
python -m unittest feature.opponent_model.hand_range_inference.tests.test_gru -v
```

`--exclude-player ID`, `--train-runs`, `--val-runs`, `--kpi-scope` and
`--kpi-window` work as for the MLPs.

## Results, 2026-11-30

27 held-out runs, 680 showdown hands, 4,262 decision points:

| model | NLL | top1 | top3 | mean p(true group) |
|---|---|---|---|---|
| baseline (no actions) | 2.106 | 0.313 | 0.596 | 0.211 |
| MLP | 1.647 | 0.449 | 0.733 | 0.339 |
| MLP + KPIs | **1.317** | **0.534** | **0.789** | **0.429** |
| GRU | 1.561 | 0.463 | 0.748 | 0.339 |
| GRU + KPIs | 1.334 | 0.519 | 0.770 | 0.412 |

Without KPIs the GRU beats the MLP (NLL -0.086), most on the later streets
(river 1.84 vs 2.10), where its memory of the earlier actions matters. With
KPIs the two are close, the MLP slightly ahead.

### Unseen opponent

Each model retrained with `--exclude-player P`, then scored on P only (NLL):

| left out | baseline | MLP | MLP + KPIs | GRU | GRU + KPIs |
|---|---|---|---|---|---|
| csc4444-bot-j | 2.119 | 4.570 | 5.535 | 3.184 | 4.237 |
| lag-bot-1 | 2.087 | 3.853 | 3.863 | 2.392 | 2.398 |
| loose-passive-bot-1 | 2.444 | 2.977 | 3.087 | 2.603 | 2.855 |
| peter-bot-1 | 2.066 | 1.586 | 1.585 | 1.502 | 1.489 |
| tag-bot-1 | 1.938 | 1.450 | 2.723 | 1.375 | 1.375 |
| tight-passive-bot-1 | 1.958 | 1.891 | 2.813 | 1.693 | 1.867 |
| mean of the 6 | 2.102 | 2.721 | 3.268 | **2.125** | 2.370 |

The GRU generalises best: lowest of the four models for every left-out
player. Still, against an opponent unlike any it trained on (csc4444-bot-j,
lag-bot-1, loose-passive-bot-1) every model is worse than the baseline: six
training opponents are too few to learn styles in general.
