# train.py
"""
Train the GRU range model and save a checkpoint.

    python -m feature.opponent_model.hand_range_inference.gru.train [RUN_DIR_OR_PARENT ...]
        [--train-runs RUN ...] [--val-runs RUN ...]
        [--out PATH] [--epochs N] [--stop-fraction F] [--patience N]
        [--exclude-player ID ...] [--include-inferred]

The same strategy as neural_network/train.py: the same run split (whole runs,
val_fraction 0.2, seed 0, or --train-runs/--val-runs), Adam, lr 0.01, at most
300 epochs, batches of 256 (here 256 sequences, one per player per hand). The
loss is the cross-entropy of the true group after every action, averaged over
the actions: the per-decision-point NLL that bayesian/evaluate.py reports.

One addition, early stopping: the GRU overfits within a few dozen epochs where
the MLP did not. 10% of the TRAINING runs (--stop-fraction) are set aside, the
weights with the lowest NLL on them are kept, and training stops after
--patience epochs without improvement. The held-out validation runs are never
used for this, so their score stays honest.

gru_incl_kpis/train.py runs this same code with the KPI inputs.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from feature.opponent_model.hand_range_inference.common.data import find_run_dirs, select_runs, split_runs
from feature.opponent_model.hand_range_inference.gru.model import GRURangeModel, save_checkpoint
from feature.opponent_model.hand_range_inference.gru.sequences import load_sequences, step_dim
from feature.opponent_model.hand_range_inference.neural_network.train import parse_run_list
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import SCOPES, kpi_table

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "range_gru.pt"
GRAD_CLIP = 1.0  # recurrent nets can take one huge step; the MLP did not need this


def masked_loss(model, x, mask, y):
    """(mean NLL over real steps, top-1 accuracy over real steps)."""
    logits, _ = model(x)
    nll = F.cross_entropy(logits[mask], y[mask])
    acc = (logits[mask].argmax(1) == y[mask]).float().mean()
    return nll, acc


def evaluate_loss(model, seqs):
    if not len(seqs):
        return float("nan"), float("nan")
    with torch.no_grad():
        nll, acc = masked_loss(model, *seqs.padded())
    return nll.item(), acc.item()


def train(train_seqs, epochs=300, lr=0.01, batch_size=256, seed=0, val_seqs=None, stop_seqs=None,
          patience=20, log=print):
    """Train on train_seqs. With stop_seqs, keep the epoch with the lowest NLL on
    them and stop after `patience` epochs without improvement."""
    torch.manual_seed(seed)
    model = GRURangeModel(train_seqs.steps[0].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, mask, y = train_seqs.padded()
    best, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_seqs))
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            t = int(mask[b].sum(1).max())  # trim padding to the longest sequence in the batch
            opt.zero_grad()
            loss, _ = masked_loss(model, x[b, :t], mask[b, :t], y[b, :t])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        model.eval()
        stop_nll = evaluate_loss(model, stop_seqs)[0] if stop_seqs is not None and len(stop_seqs) else None
        improved = stop_nll is not None and stop_nll < best
        if improved:
            best, best_epoch = stop_nll, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        done = stop_nll is not None and epoch - best_epoch >= patience
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs or done:
            loss, acc = evaluate_loss(model, train_seqs)
            line = f"  epoch {epoch:>4}  train NLL {loss:.4f}  top1 {acc:.3f}"
            if stop_nll is not None:
                line += f"   stop-set NLL {stop_nll:.4f}"
            if val_seqs is not None and len(val_seqs):
                vl, va = evaluate_loss(model, val_seqs)
                line += f"   val NLL {vl:.4f}  top1 {va:.3f}"
            log(line)
        if done:
            log(f"  early stop: no stop-set improvement for {patience} epochs")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"  kept epoch {best_epoch} (stop-set NLL {best:.4f})")
    model.eval()
    model.best_epoch = best_epoch
    return model


def main(argv=None, use_kpis=False, default_out=DEFAULT_CHECKPOINT, description=__doc__):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="run folders, or folders containing them")
    ap.add_argument("--out", type=Path, default=default_out)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--train-runs", nargs="+", metavar="RUNS")
    ap.add_argument("--val-runs", nargs="*", metavar="RUNS")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-player", action="append", default=[], metavar="ID")
    ap.add_argument("--include-inferred", action="store_true")
    ap.add_argument("--stop-fraction", type=float, default=0.1,
                    help="share of the training runs used only for early stopping (0: none, train all epochs)")
    ap.add_argument("--patience", type=int, default=20)
    if use_kpis:
        ap.add_argument("--kpi-scope", choices=SCOPES, default="all")
        ap.add_argument("--kpi-window", type=int, default=None, metavar="N")
    args = ap.parse_args(argv)
    if args.val_runs is not None and not args.train_runs:
        ap.error("--val-runs needs --train-runs")

    run_dirs = find_run_dirs(args.paths or None)
    kpis = {"scope": args.kpi_scope, "window": args.kpi_window} if use_kpis else None
    table = kpi_table(run_dirs, kpis["scope"], kpis["window"]) if use_kpis else None
    seqs = load_sequences(run_dirs, table, args.include_inferred, tuple(args.exclude_player))
    if not len(seqs):
        raise SystemExit("no sequences with known hole cards")

    if args.train_runs:
        held_out = None if args.val_runs is None else parse_run_list(args.val_runs)
        try:
            train_runs, val_runs = select_runs(seqs.runs, parse_run_list(args.train_runs), held_out)
        except ValueError as exc:
            raise SystemExit(str(exc))
    else:
        train_runs, val_runs = split_runs(seqs.runs, args.val_fraction, args.seed)
    train_seqs, val_seqs = seqs.subset(set(train_runs)), seqs.subset(set(val_runs))
    fit_runs, stop_runs = (split_runs(train_runs, args.stop_fraction, args.seed)
                           if args.stop_fraction > 0 else (train_runs, []))
    fit_seqs, stop_seqs = seqs.subset(set(fit_runs)), seqs.subset(set(stop_runs))

    print(f"GRU, {step_dim(use_kpis)} inputs per action"
          + (f", KPI scope {kpis['scope']}, window {kpis['window'] or 'all hands'}" if use_kpis else ", no KPIs"))
    for name, s in (("all", seqs), ("train", train_seqs), ("  fit", fit_seqs), ("  stop", stop_seqs),
                    ("validation", val_seqs)):
        d = s.summary()
        print(f"{name:<10} runs {d['runs']}  hands {d['hands']}  sequences {d['sequences']}  actions {d['steps']}")
    if not val_runs:
        print("NOTE: no runs held out, so validation is not possible.")

    model = train(fit_seqs, args.epochs, args.lr, seed=args.seed, val_seqs=val_seqs,
                  stop_seqs=stop_seqs if stop_runs else None, patience=args.patience)
    loss, acc = evaluate_loss(model, fit_seqs)
    print(f"final train  NLL {loss:.4f}  top1 {acc:.3f}")
    if val_runs:
        loss, acc = evaluate_loss(model, val_seqs)
        print(f"final val    NLL {loss:.4f}  top1 {acc:.3f}  (held-out runs {len(val_runs)})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.out, model, kpis, train_runs=train_runs, val_runs=val_runs,
                    include_inferred=args.include_inferred, exclude_players=list(args.exclude_player),
                    stop_runs=stop_runs, best_epoch=model.best_epoch, epochs=args.epochs, seed=args.seed)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
