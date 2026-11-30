# neural_network_incl_kpis

A second action model, kept apart from `neural_network/`: the same MLP with the
player's running KPIs added to its input. The original model and the live bot
are not changed by anything here.

```
kpis.py      running KPIs per (run, hand, player), from earlier hands only
model.py     the wider MLP, its checkpoint, KpiModelLikelihood for the tracker
train.py     training CLI -> checkpoints/range_model_kpis.pt
compare.py   original vs. KPI model on the same held-out decision points
sensitivity.py  how many observed hands the KPIs need (history-window sweep)
```

## Inputs

The 27 inputs of the original model (`common/features.py`), then 5 more:

| Position | Input | Value |
|---|---|---|
| 27 | vpip | hands with a preflop raise or call of chips / hands |
| 28 | pfr | hands with a preflop raise / hands |
| 29 | aggression | raises / (raises + calls), i.e. AF / (1 + AF) |
| 30 | fold_rate | folds / actions |
| 31 | hands_seen | hands so far / 200, capped at 1 |

Each is counted from the hands **before** the current one, never `kpis.csv`
(full-run totals would leak hands not yet played). A player with no history
gets all zeros, and `hands_seen` tells the network how far to trust the rest.

`--kpi-scope all` (default) carries the history across runs in timestamp order;
`--kpi-scope run` starts every run from zero.

## Commands (from the repo root)

```
# train both with the same defaults, so they hold out the same runs
python -m feature.opponent_model.hand_range_inference.neural_network.train
python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.train

# compare them
python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.compare
```

`compare` refuses checkpoints that held out different runs. Options:
`--player ID` scores only that player, `--all-runs` scores every run
(in-sample), `--original PATH` / `--kpi PATH` pick other checkpoints.

### Unseen-opponent test

Train both without one player, then score only that player:

```
python -m feature.opponent_model.hand_range_inference.neural_network.train \
    --exclude-player tag-bot-1 --out /tmp/orig_tag.pt
python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.train \
    --exclude-player tag-bot-1 --out /tmp/kpi_tag.pt
python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.compare \
    --original /tmp/orig_tag.pt --kpi /tmp/kpi_tag.pt --player tag-bot-1
```

## Results, 2026-11-29

137 runs of csc4444-bot-j, lag-bot-1, loose-passive-bot-1, peter-bot-1,
tag-bot-1, tight-passive-bot-1; 110 train, 27 held out (seed 0).

| | action loss | action acc | range NLL | top1 | top3 |
|---|---|---|---|---|---|
| baseline (no actions) | | | 2.106 | 0.313 | 0.596 |
| original | 0.496 | 0.767 | 1.647 | 0.449 | 0.733 |
| with KPIs, scope all | 0.299 | 0.872 | 1.317 | 0.534 | 0.789 |
| with KPIs, scope run | 0.443 | 0.802 | 1.604 | 0.469 | 0.743 |

Against opponents it trained on, the KPI model is much better. Against an
opponent left out of training, it is not: its range NLL was worse than the
original for 4 of the 6 players and about equal for the other 2. With only six
opponents, the KPIs mostly tell the network which bot it is facing rather than
teaching it how a style maps to hands.

## Sensitivity: how many observed hands?

```
python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.sensitivity
python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.sensitivity --unseen tag-bot-1
```

For each window N the KPIs use only the player's last N hands; a KPI model is
trained per N and scored against the original on the same held-out points
(about 3.5 minutes). Results go to `sensitivity_results.csv`. Single
models can also be trained with `train.py --kpi-window N`.

Results, 2026-11-29 (range NLL of the original: 1.647):

| hands observed | 0 | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 500 | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| range NLL | 1.628 | 1.633 | 1.629 | 1.594 | 1.563 | 1.501 | 1.429 | 1.382 | 1.339 | 1.325 | 1.317 |
| vs original | -0.019 | -0.014 | -0.018 | -0.053 | -0.084 | -0.146 | -0.219 | -0.265 | -0.309 | -0.323 | -0.331 |

N = 0 (all-zero KPIs) is the control: its -0.019 is training noise, not
information. Up to 2 hands the KPIs add nothing; from about 5 they help, by 20
they give 44% of the full gain, by 50 about two thirds, and the gain levels off
around 200 hands.
