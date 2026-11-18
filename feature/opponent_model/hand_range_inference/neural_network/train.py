# train.py
"""
Train the action model and save a checkpoint.

    python -m feature.opponent_model.hand_range_inference.neural_network.train [RUN_DIR_OR_PARENT ...]
        [--train-runs RUN ...] [--val-runs RUN ...]
        [--out PATH] [--epochs N] [--exclude-player ID ...] [--include-inferred]

With no paths it reads every run folder in feature/opponent_model/player_logs.
Whole runs are held out for validation when there are at least 3 of them.

--train-runs picks the training runs by folder name instead, as a quoted list:
    --train-runs "[20261108_224820, 20261116_131254]"
(the quotes stop the shell from reading the brackets). Every other run is then held out for validation, unless --val-runs names them
(runs on neither list are left unused).
"""

import argparse
import re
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
from feature.opponent_model.hand_range_inference.neural_network.model import ActionModel, save_checkpoint

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "range_model.pt"


def parse_run_list(values):
    """Run names from the command line: a list like "[a, b]" or separate words."""
    return [v for v in re.split(r"[\s,\[\]'\"]+", " ".join(values)) if v]


def evaluate_loss(model, ex):
    """(mean cross-entropy, accuracy) under the legal-action mask."""
    if not len(ex):
        return float("nan"), float("nan")
    with torch.no_grad():
        logits = model(ex.features(), ex.masks)
        return F.cross_entropy(logits, ex.labels).item(), (logits.argmax(1) == ex.labels).float().mean().item()


def train(train_ex, epochs=300, lr=0.01, batch_size=256, seed=0, log=print):
    torch.manual_seed(seed)
    model = ActionModel()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, mask, y = train_ex.features(), train_ex.masks, train_ex.labels
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(y))
        for i in range(0, len(y), batch_size):
            b = order[i:i + batch_size]
            opt.zero_grad()
            F.cross_entropy(model(x[b], mask[b]), y[b]).backward()
            opt.step()
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            loss, acc = evaluate_loss(model, train_ex)
            log(f"  epoch {epoch:>4}  train loss {loss:.4f}  acc {acc:.3f}")
    model.eval()
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="run folders, or folders containing them")
    ap.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--train-runs", nargs="+", metavar="RUNS",
                    help='train on exactly these player_logs run folders, e.g. "[20261108_224820, 20261116_131254]"')
    ap.add_argument("--val-runs", nargs="*", metavar="RUNS",
                    help="with --train-runs: validate on these, same format (default: every other run)")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-player", action="append", default=[], metavar="ID")
    ap.add_argument("--include-inferred", action="store_true",
                    help="keep the rebuilt hand-ending actions (dropped by default)")
    args = ap.parse_args(argv)
    if args.val_runs is not None and not args.train_runs:
        ap.error("--val-runs needs --train-runs")

    run_dirs = find_run_dirs(args.paths or None)
    examples, report = load_examples(run_dirs, args.include_inferred, tuple(args.exclude_player))
    if not len(examples):
        raise SystemExit(f"no usable examples; dropped: {report['dropped']}")

    if args.train_runs:
        chosen = parse_run_list(args.train_runs)
        held_out = None if args.val_runs is None else parse_run_list(args.val_runs)
        if not chosen:
            raise SystemExit("--train-runs lists no runs")
        try:
            train_runs, val_runs = select_runs(examples.runs, chosen, held_out)
        except ValueError as exc:
            raise SystemExit(str(exc))
    else:
        train_runs, val_runs = split_runs(examples.runs, args.val_fraction, args.seed)
    train_ex, val_ex = examples.subset(train_runs), examples.subset(val_runs)

    print(f"rows read {report['rows_read']}, dropped {report['dropped']}")
    if report["hand_group_mismatch"]:
        print(f"WARNING: {report['hand_group_mismatch']} rows where hand_group disagrees with the hole cards")
    for name, ex in (("all", examples), ("train", train_ex), ("validation", val_ex)):
        s = ex.summary()
        print(f"{name:<10} runs {s['runs']}  hands {s['hands']}  rows {s['rows']}  per action {s['per_action']}")
    missing = [a for a, n in train_ex.counts().items() if n == 0]
    if missing:
        print(f"WARNING: no training examples for {missing}. The tracker skips the update for "
              "an observed action of a missing class (it carries no learned information).")
    if not val_runs:
        print("NOTE: no runs held out, so validation is not possible.")

    model = train(train_ex, args.epochs, args.lr, seed=args.seed)
    loss, acc = evaluate_loss(model, train_ex)
    print(f"final train  loss {loss:.4f}  acc {acc:.3f}")
    if val_runs:
        loss, acc = evaluate_loss(model, val_ex)
        print(f"final val    loss {loss:.4f}  acc {acc:.3f}  (held-out runs {val_runs})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        args.out, model,
        train_counts=[train_ex.counts()[a] for a in ACTIONS],
        train_runs=train_runs, val_runs=val_runs,
        include_inferred=args.include_inferred, exclude_players=list(args.exclude_player),
        epochs=args.epochs, seed=args.seed,
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
