# sensitivity.py
"""
How many observed hands do the KPIs need before they help?

    python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.sensitivity [RUN_DIR_OR_PARENT ...]
        [--windows "[0, 1, 2, 5, 10, 20, 50, 100, 200, all]"] [--kpi-scope all|run]
        [--unseen PLAYER] [--epochs N] [--seed N] [--out CSV]

For each window N, the KPIs of every decision are built from at most the
player's last N hands (kpis.kpi_table(window=N)), a KPI model is trained on
those, and it is scored against the original model on the same held-out
decision points. N = 0 gives all-zero KPIs, so that row should match the
original: it is the control. The first N where the KPI model's range NLL drops
clearly below the original's is how many hands the bot should observe before
it switches the KPIs on.

--unseen PLAYER trains every model (the original too) without that player and
scores only that player: the same curve for an opponent never trained on.

Nothing here touches the saved checkpoints. Results go to --out (default
sensitivity_results.csv in this folder) as well as the screen.
"""

import argparse
import csv
import math
import re
from pathlib import Path

from feature.opponent_model.hand_range_inference.bayesian.evaluate import score_rows
from feature.opponent_model.hand_range_inference.bayesian.tracker import ModelLikelihood
from feature.opponent_model.hand_range_inference.common.data import (
    find_run_dirs,
    load_examples,
    load_rows,
    split_runs,
)
from feature.opponent_model.hand_range_inference.neural_network import train as original
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis import train as with_kpis
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import SCOPES, kpi_table, run_table
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import KpiModelLikelihood

DEFAULT_WINDOWS = "[0, 1, 2, 5, 10, 20, 50, 100, 200, 500, all]"
DEFAULT_OUT = Path(__file__).resolve().parent / "sensitivity_results.csv"
FIELDS = ["window", "action_loss", "action_acc", "range_nll", "top1", "top3", "mean_p",
          "nll_vs_original", "beats_original_points", "points"]


def parse_windows(text):
    out = []
    for w in (w for w in re.split(r"[\s,\[\]'\"]+", text) if w):
        out.append(None if w.lower() == "all" else int(w))
    return out


def range_scores(rows_by_run, likelihood, table=None):
    points = []
    for run, rows in rows_by_run.items():
        if table is not None:
            likelihood.kpis = run_table(table, run)
        points += score_rows(rows, likelihood)
    return points


def summarize(points):
    n = len(points)
    return {"range_nll": sum(p[1] for p in points) / n, "top1": sum(p[6] == 1 for p in points) / n,
            "top3": sum(p[6] <= 3 for p in points) / n, "mean_p": sum(math.exp(-p[1]) for p in points) / n,
            "points": n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--windows", default=DEFAULT_WINDOWS)
    ap.add_argument("--kpi-scope", choices=SCOPES, default="all")
    ap.add_argument("--unseen", metavar="PLAYER")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    windows = parse_windows(args.windows)

    run_dirs = find_run_dirs(args.paths or None)
    exclude = (args.unseen,) if args.unseen else ()
    train_pool, _ = load_examples(run_dirs, exclude_players=exclude)
    everyone, _ = load_examples(run_dirs)
    train_runs, val_runs = split_runs(everyone.runs, seed=args.seed)
    train_ex = train_pool.subset(train_runs)
    val_ex = everyone.subset(val_runs)
    if args.unseen:
        keep = [i for i, p in enumerate(val_ex.players) if p == args.unseen]
        val_ex = _take(val_ex, keep)
    rows_by_run = {d.name: [r for r in load_rows(d) if not args.unseen or r["player"] == args.unseen]
                   for d in run_dirs if d.name in val_runs}

    quiet = lambda *_: None
    print(f"train runs {len(train_runs)}, held-out runs {len(val_runs)}, KPI scope {args.kpi_scope}"
          + (f", unseen player {args.unseen}" if args.unseen else ""))
    model = original.train(train_ex, args.epochs, seed=args.seed, log=quiet)
    loss, acc = original.evaluate_loss(model, val_ex)
    base_points = range_scores(rows_by_run, ModelLikelihood(model, list(train_ex.counts().values())))
    base = summarize(base_points)
    results = [{"window": "original", "action_loss": loss, "action_acc": acc, **base,
                "nll_vs_original": 0.0, "beats_original_points": 0}]
    baseline_nll = sum(p[2] for p in base_points) / len(base_points)
    print(f"no-information baseline range NLL {baseline_nll:.4f}")
    _print_header()
    _print(results[0])

    for w in windows:
        table = kpi_table(run_dirs, args.kpi_scope, w)
        model = with_kpis.train(train_ex, table, args.epochs, seed=args.seed, log=quiet)
        loss, acc = with_kpis.evaluate_loss(model, val_ex, table)
        pts = range_scores(rows_by_run, KpiModelLikelihood(model, list(train_ex.counts().values())), table)
        s = summarize(pts)
        row = {"window": "all" if w is None else w, "action_loss": loss, "action_acc": acc, **s,
               "nll_vs_original": s["range_nll"] - base["range_nll"],
               "beats_original_points": sum(b[1] < a[1] for a, b in zip(base_points, pts))}
        results.append(row)
        _print(row)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"saved {args.out}")


def _take(ex, idx):
    import torch
    from feature.opponent_model.hand_range_inference.common.data import Examples
    t = torch.tensor(idx, dtype=torch.long)
    return Examples(ex.groups[t], ex.categories[t], ex.streets[t], ex.scalars[t], ex.masks[t], ex.labels[t],
                    [ex.runs[i] for i in idx], [ex.hands[i] for i in idx], [ex.players[i] for i in idx])


def _print_header():
    print(f"  {'window':>8}{'act_loss':>10}{'act_acc':>9}{'range_nll':>11}{'vs_orig':>9}{'top1':>7}{'top3':>7}"
          f"{'beats_orig':>12}")


def _print(r):
    print(f"  {str(r['window']):>8}{r['action_loss']:>10.4f}{r['action_acc']:>9.3f}{r['range_nll']:>11.4f}"
          f"{r['nll_vs_original']:>+9.4f}{r['top1']:>7.3f}{r['top3']:>7.3f}"
          f"{r['beats_original_points']:>7}/{r['points']:<5}")


if __name__ == "__main__":
    main()
