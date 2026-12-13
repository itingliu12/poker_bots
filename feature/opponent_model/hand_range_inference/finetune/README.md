# finetune: pretrain on simulated runs, fine-tune on class games

All four range models (MLP, MLP + KPIs, GRU, GRU + KPIs) are trained in two
stages, and each result goes to `<model folder>/checkpoints/model_org_debug/`:

| file | stage |
|---|---|
| `pretrained_<name>.pt` | stage 1: simulated runs only |
| `<name>.pt` | stage 2: pretrained weights fine-tuned on real class games |
| `<stem>_mix25.pt` | stage 2 with 25% simulated sequences mixed into each epoch |

The original (`checkpoints/<name>.pt`) and `model_debug` checkpoints are not
changed, and the live bot does not use these.

```
python -m feature.opponent_model.hand_range_inference.finetune.train      # about 1.5 minutes
python -m feature.opponent_model.hand_range_inference.finetune.evaluate   # about 2 minutes -> results.txt
python -m unittest feature.opponent_model.hand_range_inference.tests.test_finetune -v
```

## Setup

| | Pretraining (simulated) | Fine-tuning (real) |
|---|---|---|
| Data | `player_logs/`, the creating_bot runs; every bot logs its own cards, folds included | `player_logs_class/`, the class games; cards only at showdown |
| Runs | 99 train / 11 validation / 27 test (the originals' held-out runs) | 5 train / 2 validation (165903, 170851) / 2 test (170327, 171159) |
| Inputs | the model's usual features | the same features and encoding |
| Label | group of the bot's logged cards (GRU) or its action (MLP) | group of the revealed showdown cards (GRU) or the action (MLP) |
| Start | random weights | the saved pretrained weights, all layers trainable |
| Optimizer | Adam, lr 0.001, batch 256 | fresh Adam, lr 0.0001, batch 32 |
| Kept | lowest simulated-validation loss | lowest real-validation loss |

Both stages stop after 20 epochs without improvement (300 at most). The loss
is averaged over each opponent-hand sequence's prediction points, then over
sequences, so long hands don't count more. The MLPs learn P(action | holding)
and become a range through the Bayesian tracker, so their label is the action,
each row weighted 1 / (actions in its sequence). Only players whose cards are
known are used.

## Results, 2026-11-30

Group NLL (lower is better) on the untouched test sets. The real test set is
110 player-hands, so differences under about 0.1 are noise. "fold" and
"played" split the simulated test set by how the hand ended.

| model | version | real test | real ECE | sim test | sim fold | sim played |
|---|---|---|---|---|---|---|
| | baseline | 2.214 | 0.257 | 2.106 | 1.455 | 2.510 |
| MLP | original | 2.750 | 0.147 | 1.647 | 1.132 | 1.966 |
| MLP | model_debug | 2.362 | 0.255 | 2.182 | 1.503 | 2.603 |
| MLP | pretrained | 2.521 | 0.138 | 1.651 | 1.152 | 1.960 |
| MLP | fine-tuned | 2.147 | 0.217 | 2.033 | 1.401 | 2.425 |
| MLP | fine-tuned mix25 | **2.031** | 0.113 | 1.787 | 1.230 | 2.132 |
| MLP + KPIs | original | 4.977 | 0.298 | 1.317 | 0.956 | 1.540 |
| MLP + KPIs | model_debug | 2.384 | 0.254 | 2.240 | 1.495 | 2.701 |
| MLP + KPIs | pretrained | 4.008 | 0.306 | 1.335 | 0.962 | 1.567 |
| MLP + KPIs | fine-tuned | 2.275 | 0.236 | 2.051 | 1.552 | 2.360 |
| MLP + KPIs | fine-tuned mix25 | 2.226 | 0.175 | 1.594 | 1.070 | 1.919 |
| GRU | original | 2.595 | 0.109 | 1.561 | 1.118 | 1.836 |
| GRU | model_debug | 2.026 | 0.052 | 1.939 | 1.729 | 2.070 |
| GRU | pretrained | 2.604 | 0.113 | 1.571 | 1.122 | 1.849 |
| GRU | fine-tuned | 2.033 | 0.041 | 1.746 | 1.226 | 2.068 |
| GRU | fine-tuned mix25 | 2.031 | **0.036** | 1.708 | 1.189 | 2.030 |
| GRU + KPIs | original | 4.032 | 0.300 | 1.334 | 0.962 | 1.565 |
| GRU + KPIs | model_debug | **2.019** | 0.044 | 1.912 | 1.689 | 2.051 |
| GRU + KPIs | pretrained | 4.073 | 0.349 | 1.340 | 0.958 | 1.576 |
| GRU + KPIs | fine-tuned | 2.195 | 0.114 | 1.738 | 1.152 | 2.100 |
| GRU + KPIs | fine-tuned mix25 | 2.212 | 0.115 | 1.625 | 1.070 | 1.969 |

Per-street NLL and the mean predicted group are in `results.txt`.

## Stratified test set (class-game mix of hand endings)

```
python -m feature.opponent_model.hand_range_inference.finetune.stratified_test \
    --shares "34, 15, 11.6, 7.8, 31.6"     # preflop, flop, turn, river, showdown (%)
```

Builds a test set from held-out hands only (the 27 simulated test runs and
class games 170327, 171159) whose hands end on each street in the given
proportions (default: the average of class games 164923, 165338, 165903,
170327, 171159). Class hands that ended in a fold have no revealed cards, so
fold-ended hands come from the simulated runs; showdown hands use every class
showdown first. Flop hands are the scarcest (36), which caps the set at 243
hands: 83 preflop, 36 flop, 28 turn, 19 river, 77 showdown (54 class, 23
simulated). The hand list is saved to `stratified_test_set.csv` and the
results to `stratified_results.txt`. A "reweighted" score uses all 894
held-out hands at the same mix, each hand weighted equally.

Results, 2026-12-01 (NLL, lower is better):

| model | original | model_debug | pretrained | fine-tuned | mix25 |
|---|---|---|---|---|---|
| MLP | 1.851 | 2.099 | 1.810 | 1.898 | 1.739 |
| MLP + KPIs | 2.248 | 2.125 | 1.996 | 2.006 | 1.690 |
| GRU | 1.766 | 1.902 | 1.764 | 1.710 | 1.685 |
| GRU + KPIs | 2.019 | 1.878 | 2.021 | 1.744 | **1.680** |

Baseline 2.009. The reweighted scores agree that the mix25 fine-tune is the
best version of every model (GRU + KPIs 1.498, MLP + KPIs 1.531, GRU 1.535,
MLP 1.575, baseline 1.872).

## Stratified validation (`--val-mode stratified`)

```
python -m feature.opponent_model.hand_range_inference.finetune.train --val-mode stratified --reuse-pretrained
```

Picks the fine-tuning checkpoint on a validation set built like the stratified
test, but from the validation runs only (11 simulated, 2 class games): 106
hands, 36 preflop / 16 flop / 12 turn / 8 river / 34 showdown (all class).
Saves `<stem>_sval.pt` and `<stem>_mix25_sval.pt`; the class-validated
checkpoints are kept.

Stratified-test NLL, mean of seeds 0-4 (lower is better; baseline 1.998):

| model | fine-tuned | fine-tuned sval | mix25 | mix25 sval |
|---|---|---|---|---|
| MLP | 1.877 | 1.779 | **1.717** | 1.775 |
| MLP + KPIs | 1.986 | 1.897 | **1.671** | 1.885 |
| GRU | 1.709 | 1.696 | 1.685 | **1.682** |
| GRU + KPIs | 1.722 | 1.721 | 1.661 | **1.660** |

- GRUs: slightly better on every seed (the GRU's validation loss is the same
  group NLL the test measures), but by under 0.015.
- GRU + KPIs: the same; both runs train to the 300-epoch cap either way.
- MLPs: worse. Their validation loss is action prediction, which on this set
  is best right after pretraining, so they stop at epoch 3-4 and keep the
  pretrained model's weakness on class showdowns.

## Action GRUs (2026-12-01)

`gru_action` and `gru_action_kpis` (see `gru_action/README.md`): the MLPs'
inputs and action output with a GRU(32) in place of the hidden layer, ranges
from the Bayesian tracker. Trained with the same splits as every model here
(original, model_debug, and model_org_debug's pretrained / finetuned / mix25
/ *_sval). The four earlier models score exactly as before.

Stratified test, mean NLL over seeds 0-4 (sd 0.02-0.07), lower is better:

| version | mlp | gru_action | mlp_kpis | gru_action_kpis | gru | gru_kpis |
|---|---|---|---|---|---|---|
| original | 1.854 | 1.836 | 2.256 | 1.900 | 1.774 | 2.018 |
| model_debug | 2.058 | 1.937 | 2.075 | 1.944 | 1.903 | 1.878 |
| pretrained | 1.806 | 1.850 | 1.992 | 2.019 | 1.778 | 2.023 |
| finetuned | 1.877 | 1.907 | 1.986 | 2.009 | 1.709 | 1.722 |
| **mix25** | **1.717** | **1.770** | **1.671** | **1.707** | **1.685** | **1.661** |

Baseline 1.998. mix25 is again the best version of both action GRUs, but
each is worse than the MLP it replaces (1.770 vs 1.717, 1.707 vs 1.671), and
both stay behind the group GRUs. On the 2 class test games: gru_action mix25
2.189, finetuned 2.151 vs mlp mix25 2.031. Memory helps only on simulated
bots seen in training (sim test, original: gru_action 1.631 vs mlp 1.647).
The real-only fine-tunes stopped at the 300-epoch cap still improving, but
those versions are not the best ones.

### With the previous action as an input (2026-12-02)

`gru_action_prev` / `gru_action_prev_kpis`: the action GRUs plus a one-hot of
the player's previous action in the hand (none, fold, check, call, raise).
Stratified mean NLL, seeds 0-4:

| version | mlp | gru_action | **gru_action_prev** | mlp_kpis | gru_action_kpis | **gru_action_prev_kpis** | gru | gru_kpis |
|---|---|---|---|---|---|---|---|---|
| original | 1.854 | 1.836 | 1.759 | 2.256 | 1.900 | 1.816 | 1.774 | 2.018 |
| mix25 | 1.717 | 1.770 | **1.704** | 1.671 | 1.707 | **1.683** | 1.685 | 1.661 |

The previous action helps every version (mix25: -0.067 and -0.025, better on
all 5 seeds). gru_action_prev mix25 beats the MLP on all 5 seeds (1.704 vs
1.717) and is the best model on the 2 class test games (2.019 vs 2.031 for
mlp and gru mix25). The KPI variant is still behind mlp_kpis (1.683 vs
1.671), and both stay behind the group GRUs (gru_kpis 1.661, gru 1.685).
