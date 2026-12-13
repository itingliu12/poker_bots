# gru_action and gru_action_incl_kpis

The neural network's inputs and output with a GRU in place of its hidden
layer: P(action | candidate holding, this state, the earlier states of the
hand), read through the same Bayesian tracker.

```
neural_network/   27 inputs -> Linear(32) + ReLU -> Linear(4 actions)      no memory
gru_action/       27 inputs -> GRU(32)           -> Linear(4 actions)      memory per holding
gru/              11 inputs -> GRU(32)           -> Linear(10 groups)      range directly
```

Same 27 inputs (group one-hot, made-hand category on the board, street,
players left, to_call/pot, stack in big blinds; 32 with the KPIs), same
legal-action mask, same 4 outputs, same training rows. During tracking every
candidate holding (~1,200) gets its own 32-unit hidden state, which advances
with each of the opponent's actions and is dropped with the holding when a
board card rules it out. The tracker multiplies each holding's weight by
P(observed action), exactly as with the MLP, so weighted_ranges() has the
per-holding, board-aware detail the group GRU lacks.

```
gru_action/
  sequences.py   the MLP's rows grouped into one sequence per (run, hand, player)
  model.py       GRUActionModel, checkpoint, GRUActionLikelihood, GRUActionRangeTracker
  train.py       original / model_debug CLI -> checkpoints/range_gru_action.pt
gru_action_incl_kpis/
  train.py       the same with KPIs -> checkpoints/range_gru_action_kpis.pt
```

Versions, trained like every other model:

```bash
# original: simulated runs, 80/20 run split, early stop on 10% of training runs
python -m feature.opponent_model.hand_range_inference.gru_action.train
python -m feature.opponent_model.hand_range_inference.gru_action_incl_kpis.train

# model_debug: the 7 class games, 170327 and 171159 held out
TR="20261130_164229 20261130_164431 20261130_164923 20261130_165338 20261130_165903 20261130_170851 20261130_171438"
python -m feature.opponent_model.hand_range_inference.gru_action.train feature/opponent_model/player_logs_class \
    --train-runs $TR --val-runs 20261130_170327 20261130_171159 \
    --out feature/opponent_model/hand_range_inference/gru_action/checkpoints/model_debug/range_gru_action.pt
#   (same with gru_action_incl_kpis and .../model_debug/range_gru_action_kpis.pt)

# model_org_debug: pretrain on sims, fine-tune on class games (real only and 25% sim mix)
python -m feature.opponent_model.hand_range_inference.finetune.train --kinds gru_action gru_action_kpis
python -m feature.opponent_model.hand_range_inference.finetune.train --kinds gru_action gru_action_kpis \
    --val-mode stratified --reuse-pretrained
```

`--prev-action` (kinds gru_action_prev, gru_action_prev_kpis in finetune/) adds the
player's previous action in the hand as a 5-way one-hot input.

Not wired into the live bot (deploy/live.py loads the MLP or group-GRU pairs).
Results: finetune/README.md, "Action GRUs".
