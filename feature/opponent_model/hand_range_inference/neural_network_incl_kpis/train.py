# train.py
"""
Train the KPI action model and save a checkpoint.

    python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.train [RUN_DIR_OR_PARENT ...]
        [--kpi-scope all|run] [--kpi-window N] [--train-runs RUN ...] [--val-runs RUN ...]
        [--out PATH] [--epochs N] [--exclude-player ID ...] [--include-inferred]

Same data, options, run split and training loop as neural_network/train.py, so
with the same options both models train and validate on exactly the same runs.
The only difference is the 5 KPI inputs (see kpis.py).

--kpi-scope all (default) builds each player's KPIs from every earlier hand,
across runs in timestamp order; --kpi-scope run restarts them at every run.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from feature.opponent_model.extract_player_stats import ACTIONS
from feature.opponent_model.hand_range_inference.common.data import (
    find_run_dirs,
    load_examples,
    select_runs,
    split_runs,
)
from feature.opponent_model.hand_range_inference.neural_network.train import parse_run_list
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import (
    NUM_KPIS,
    SCOPES,
    kpi_table,
)
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import (
    encode_with_kpis,
    new_model,
    save_checkpoint,
)

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "range_model_kpis.pt"


def kpi_tensor(ex, table):
    """[len(ex), NUM_KPIS], one row per example, looked up by (run, hand, player)."""
    rows = [table.get((r, h, p), [0.0] * NUM_KPIS) for r, h, p in zip(ex.runs, ex.hands, ex.players)]
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, NUM_KPIS)


def features(ex, table):
    return encode_with_kpis(ex.groups, ex.categories, ex.streets, ex.scalars, kpi_tensor(ex, table))


def evaluate_loss(model, ex, table):
    """(mean cross-entropy, accuracy) under the legal-action mask."""
    if not len(ex):
        return float("nan"), float("nan")
    with torch.no_grad():
        logits = model(features(ex, table), ex.masks)
        return F.cross_entropy(logits, ex.labels).item(), (logits.argmax(1) == ex.labels).float().mean().item()


def train(train_ex, table, epochs=300, lr=0.01, batch_size=256, seed=0, log=print):
    """The loop of neural_network/train.py, on the wider input."""
    torch.manual_seed(seed)
    model = new_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, mask, y = features(train_ex, table), train_ex.masks, train_ex.labels
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(y))
        for i in range(0, len(y), batch_size):
            b = order[i:i + batch_size]
            opt.zero_grad()
            F.cross_entropy(model(x[b], mask[b]), y[b]).backward()
            opt.step()
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            loss, acc = evaluate_loss(model, train_ex, table)
            log(f"  epoch {epoch:>4}  train loss {loss:.4f}  acc {acc:.3f}")
    model.eval()
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="run folders, or folders containing them")
    ap.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--kpi-scope", choices=SCOPES, default="all")
    ap.add_argument("--kpi-window", type=int, default=None, metavar="N",
                    help="KPIs from each player's last N hands only (default: all earlier hands)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--train-runs", nargs="+", metavar="RUNS")
    ap.add_argument("--val-runs", nargs="*", metavar="RUNS")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-player", action="append", default=[], metavar="ID")
    ap.add_argument("--include-inferred", action="store_true")
    args = ap.parse_args(argv)
    if args.val_runs is not None and not args.train_runs:
        ap.error("--val-runs needs --train-runs")

    run_dirs = find_run_dirs(args.paths or None)
    examples, report = load_examples(run_dirs, args.include_inferred, tuple(args.exclude_player))
    if not len(examples):
        raise SystemExit(f"no usable examples; dropped: {report['dropped']}")
    # KPIs come from every player's every action, showdown or not
    table = kpi_table(run_dirs, args.kpi_scope, args.kpi_window)

    if args.train_runs:
        held_out = None if args.val_runs is None else parse_run_list(args.val_runs)
        try:
            train_runs, val_runs = select_runs(examples.runs, parse_run_list(args.train_runs), held_out)
        except ValueError as exc:
            raise SystemExit(str(exc))
    else:
        train_runs, val_runs = split_runs(examples.runs, args.val_fraction, args.seed)
    train_ex, val_ex = examples.subset(train_runs), examples.subset(val_runs)

    print(f"rows read {report['rows_read']}, dropped {report['dropped']}")
    print(f"KPI scope: {args.kpi_scope}, window: {args.kpi_window or 'all hands'}")
    for name, ex in (("all", examples), ("train", train_ex), ("validation", val_ex)):
        s = ex.summary()
        print(f"{name:<10} runs {s['runs']}  hands {s['hands']}  rows {s['rows']}  per action {s['per_action']}")
    if not val_runs:
        print("NOTE: no runs held out, so validation is not possible.")

    model = train(train_ex, table, args.epochs, args.lr, seed=args.seed)
    loss, acc = evaluate_loss(model, train_ex, table)
    print(f"final train  loss {loss:.4f}  acc {acc:.3f}")
    if val_runs:
        loss, acc = evaluate_loss(model, val_ex, table)
        print(f"final val    loss {loss:.4f}  acc {acc:.3f}  (held-out runs {len(val_runs)})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        args.out, model, args.kpi_scope, args.kpi_window,
        train_counts=[train_ex.counts()[a] for a in ACTIONS],
        train_runs=train_runs, val_runs=val_runs,
        include_inferred=args.include_inferred, exclude_players=list(args.exclude_player),
        epochs=args.epochs, seed=args.seed,
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
