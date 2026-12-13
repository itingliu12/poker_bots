# train.py
"""
Train the action GRU with player KPIs and save a checkpoint.

    python -m feature.opponent_model.hand_range_inference.gru_action_incl_kpis.train [RUN_DIR_OR_PARENT ...]
        [--kpi-scope all|run] [--kpi-window N] [--train-runs RUN ...] [--val-runs RUN ...]
        [--out PATH] [--epochs N] [--exclude-player ID ...] [--include-inferred]

The same model, data and training as gru_action/train.py, on the inputs of
neural_network_incl_kpis/ (the 27 inputs + vpip, pfr, aggression, fold_rate,
hands_seen from hands before the current one).
"""

from pathlib import Path

from feature.opponent_model.hand_range_inference.gru_action import train as gru_action_train

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "range_gru_action_kpis.pt"


def main(argv=None):
    gru_action_train.main(argv, use_kpis=True, default_out=DEFAULT_CHECKPOINT, description=__doc__)


if __name__ == "__main__":
    main()
