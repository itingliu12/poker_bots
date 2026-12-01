# train.py
"""
Train the GRU range model with player KPIs and save a checkpoint.

    python -m feature.opponent_model.hand_range_inference.gru_incl_kpis.train [RUN_DIR_OR_PARENT ...]
        [--kpi-scope all|run] [--kpi-window N] [--train-runs RUN ...] [--val-runs RUN ...]
        [--out PATH] [--epochs N] [--exclude-player ID ...] [--include-inferred]

The same model, data and training as gru/train.py, with the 5 running KPIs of
neural_network_incl_kpis/kpis.py (vpip, pfr, aggression, fold_rate,
hands_seen, from hands before the current one) appended to every action step.
"""

from pathlib import Path

from feature.opponent_model.hand_range_inference.gru import train as gru_train

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "range_gru_kpis.pt"


def main(argv=None):
    gru_train.main(argv, use_kpis=True, default_out=DEFAULT_CHECKPOINT, description=__doc__)


if __name__ == "__main__":
    main()
