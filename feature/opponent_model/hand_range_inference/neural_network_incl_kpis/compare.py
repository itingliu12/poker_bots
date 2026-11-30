# compare.py
"""
Original model vs. KPI model, on exactly the same decision points.

    python -m feature.opponent_model.hand_range_inference.neural_network_incl_kpis.compare [RUN_DIR_OR_PARENT ...]
        [--original PATH] [--kpi PATH] [--all-runs] [--player ID ...] [--include-inferred]

By default it scores the runs both checkpoints held out in training, and stops
if those differ (the comparison would not be fair). Two levels are reported:

    action prediction   cross-entropy and accuracy of P(action | true hand, state)
                        on the held-out actions, what the network is trained on
    range estimate      the Bayesian tracker's posterior on the true group after
                        each action (as bayesian/evaluate.py), for both models
                        and the no-information baseline

--player restricts the scoring to those players, e.g. for a model trained with
--exclude-player to see how it reads an opponent it never trained on.
"""

import argparse
import math
from pathlib import Path

import torch

from feature.opponent_model.hand_range_inference.bayesian.evaluate import score_rows
from feature.opponent_model.hand_range_inference.bayesian.tracker import ModelLikelihood
from feature.opponent_model.hand_range_inference.common.data import Examples, find_run_dirs, load_examples, load_rows
from feature.opponent_model.hand_range_inference.neural_network.train import (
    DEFAULT_CHECKPOINT as ORIGINAL_CHECKPOINT,
)
from feature.opponent_model.hand_range_inference.neural_network.train import evaluate_loss as original_loss
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import kpi_table, run_table
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import KpiModelLikelihood
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.train import (
    DEFAULT_CHECKPOINT as KPI_CHECKPOINT,
)
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.train import evaluate_loss as kpi_loss

STREET_ORDER = ("PREFLOP", "FLOP", "TURN", "RIVER")


def stats(points):
    """(n, mean NLL, top1, top3, mean p) for score_rows points."""
    n = len(points)
    return (n, sum(p[1] for p in points) / n, sum(p[6] == 1 for p in points) / n,
            sum(p[6] <= 3 for p in points) / n, sum(math.exp(-p[1]) for p in points) / n)


def base_stats(points):
    n = len(points)
    return (n, sum(p[2] for p in points) / n, sum(p[7] == 1 for p in points) / n,
            sum(p[7] <= 3 for p in points) / n, sum(math.exp(-p[2]) for p in points) / n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--original", type=Path, default=ORIGINAL_CHECKPOINT)
    ap.add_argument("--kpi", type=Path, default=KPI_CHECKPOINT)
    ap.add_argument("--all-runs", action="store_true")
    ap.add_argument("--player", action="append", default=[], metavar="ID")
    ap.add_argument("--include-inferred", action="store_true")
    args = ap.parse_args(argv)

    orig, orig_ckpt = ModelLikelihood.from_checkpoint(args.original)
    kpi, kpi_ckpt = KpiModelLikelihood.from_checkpoint(args.kpi)
    scope, window = kpi_ckpt["features"]["kpis"]["scope"], kpi_ckpt["features"]["kpis"].get("window")
    val_o, val_k = sorted(orig_ckpt["meta"].get("val_runs", [])), sorted(kpi_ckpt["meta"].get("val_runs", []))
    if not args.all_runs and val_o != val_k:
        raise SystemExit("the two checkpoints held out different runs; retrain one with the same "
                         "--seed/--train-runs, or pass --all-runs")
    for name, ck in (("original", orig_ckpt), ("kpi", kpi_ckpt)):
        if ck["meta"].get("exclude_players"):
            print(f"NOTE: {name} model was trained without {ck['meta']['exclude_players']}")

    all_dirs = find_run_dirs(args.paths or None)
    table = kpi_table(all_dirs, scope, window)  # history needs the earlier runs too
    run_dirs = all_dirs if args.all_runs or not val_k else [d for d in all_dirs if d.name in val_k]
    players = set(args.player)

    # action prediction on the same held-out examples
    ex, _ = load_examples(run_dirs, args.include_inferred)
    if players:
        idx = [i for i, p in enumerate(ex.players) if p in players]
        t = torch.tensor(idx, dtype=torch.long)
        ex = Examples(ex.groups[t], ex.categories[t], ex.streets[t], ex.scalars[t], ex.masks[t], ex.labels[t],
                      [ex.runs[i] for i in idx], [ex.hands[i] for i in idx], [ex.players[i] for i in idx])
    lo, ao = original_loss(orig.model, ex)
    lk, ak = kpi_loss(kpi.model, ex, table)

    # range estimate: both trackers replay the same rows in the same order
    po, pk = [], []
    for d in run_dirs:
        rows = [r for r in load_rows(d) if not players or r["player"] in players]
        kpi.kpis = run_table(table, d.name)
        po += score_rows(rows, orig, args.include_inferred)
        pk += score_rows(rows, kpi, args.include_inferred)
    if not po:
        raise SystemExit("no decision points with known hole cards in the selected runs")
    assert [p[3:6] for p in po] == [p[3:6] for p in pk]

    print(f"validation type: {'in-sample (includes training runs)' if args.all_runs else 'held-out'}"
          f", runs: {len(run_dirs)}, KPI scope: {scope}, window: {window or 'all hands'}")
    print(f"\naction prediction ({len(ex)} actions, lower loss / higher accuracy is better)")
    print(f"  original  loss {lo:.4f}  acc {ao:.3f}")
    print(f"  with KPIs loss {lk:.4f}  acc {ak:.3f}   change: loss {lk - lo:+.4f}, acc {ak - ao:+.3f}")

    n = len(po)
    print(f"\nrange estimate ({len({(p[3], p[4]) for p in po})} showdown hands, {n} decision points)")
    head = f"  {'':<22}{'points':>7}{'NLL':>9}{'top1':>8}{'top3':>8}{'mean_p':>9}"
    print(head)
    for name, s in (("baseline", base_stats(po)), ("original", stats(po)), ("with KPIs", stats(pk))):
        print(f"  {name:<22}{s[0]:>7}{s[1]:>9.4f}{s[2]:>8.3f}{s[3]:>8.3f}{s[4]:>9.3f}")
    so, sk, sb = stats(po), stats(pk), base_stats(po)
    print(f"  KPI model vs original: NLL {sk[1] - so[1]:+.4f}  top1 {sk[2] - so[2]:+.3f}  "
          f"top3 {sk[3] - so[3]:+.3f}  mean_p {sk[4] - so[4]:+.3f}")
    gain_o, gain_k = sb[1] - so[1], sb[1] - sk[1]
    print(f"  NLL gained over baseline: original {gain_o:.4f}, with KPIs {gain_k:.4f}"
          f" ({(gain_k / gain_o - 1) * 100:+.1f}%)" if gain_o > 0 else "")
    print(f"  decision points where the KPI model beats the original: "
          f"{sum(b[1] < a[1] for a, b in zip(po, pk))} of {n}")

    def breakdown(title, key, order):
        print(f"\nby {title}: NLL baseline / original / with KPIs (change), top1 original / with KPIs")
        for k in order:
            idx = [i for i, p in enumerate(po) if key(p) == k]
            if not idx:
                continue
            a, b = stats([po[i] for i in idx]), stats([pk[i] for i in idx])
            base = base_stats([po[i] for i in idx])
            print(f"  {k:<20}{a[0]:>6}  {base[1]:.4f} / {a[1]:.4f} / {b[1]:.4f} ({b[1] - a[1]:+.4f})"
                  f"   {a[2]:.3f} / {b[2]:.3f}")

    breakdown("street", lambda p: p[0], STREET_ORDER)
    breakdown("player", lambda p: p[5], sorted({p[5] for p in po}))


if __name__ == "__main__":
    main()
