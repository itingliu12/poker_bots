# compare_models.py
"""
All four range models side by side, on exactly the same decision points.

    python -m feature.opponent_model.hand_range_inference.compare_models [RUN_DIR_OR_PARENT ...]
        [--mlp PATH] [--mlp-kpis PATH] [--gru PATH] [--gru-kpis PATH]
        [--player ID ...] [--all-runs]

    mlp        neural_network/        P(action | holding) MLP + Bayesian tracker
    mlp_kpis   neural_network_incl_kpis/  the same with 5 player KPIs
    gru        gru/                   GRU(32) -> 10 groups, read off directly
    gru_kpis   gru_incl_kpis/         the same with 5 player KPIs

Every model is scored after each action of every held-out hand whose hole
cards are known, by the probability it gives the true starting-hand group
(NLL = -ln p, lower is better), next to the no-information baseline (legal
card combinations per group). By default only the runs all four checkpoints
held out; it stops if they held out different runs.
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import torch

from feature.opponent_model.hand_range_inference.bayesian.evaluate import score_rows
from feature.opponent_model.hand_range_inference.bayesian.tracker import ModelLikelihood
from feature.opponent_model.hand_range_inference.common.data import find_run_dirs, load_rows
from feature.opponent_model.hand_range_inference.gru import train as gru_train
from feature.opponent_model.hand_range_inference.gru.model import load_checkpoint as load_gru
from feature.opponent_model.hand_range_inference.gru.sequences import build_sequences
from feature.opponent_model.hand_range_inference.gru_incl_kpis import train as gru_kpis_train
from feature.opponent_model.hand_range_inference.neural_network import train as mlp_train
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis import train as mlp_kpis_train
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import kpi_table, run_table
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import KpiModelLikelihood

MODELS = ("baseline", "mlp", "mlp_kpis", "gru", "gru_kpis")
STREET_ORDER = ("PREFLOP", "FLOP", "TURN", "RIVER")


def mlp_points(rows_by_run, likelihood, table=None):
    """{(run, hand, player): [(street, nll, baseline_nll, rank), ...]} in seq order."""
    out = defaultdict(list)
    for run, rows in rows_by_run.items():
        if table is not None:
            likelihood.kpis = run_table(table, run)
        for p in score_rows(rows, likelihood):
            out[(p[3], p[4], p[5])].append((p[0], p[1], p[2], p[6], p[7]))
    return out


@torch.no_grad()
def gru_points(rows, model, table=None):
    """{(run, hand, player): [nll, ...], ...} and ranks, one per action in seq order."""
    seqs = build_sequences(rows, table)
    x, mask, y = seqs.padded()
    logp = torch.log_softmax(model(x)[0], dim=2)
    nll = -logp.gather(2, y[..., None])[..., 0]
    rank = (logp > logp.gather(2, y[..., None])).sum(2) + 1
    return {k: list(zip(nll[i, :len(s)].tolist(), rank[i, :len(s)].tolist()))
            for i, (k, s) in enumerate(zip(seqs.keys, seqs.steps))}


def stats(points):
    n = len(points)
    return {"points": n, "nll": sum(p[0] for p in points) / n, "top1": sum(p[1] == 1 for p in points) / n,
            "top3": sum(p[1] <= 3 for p in points) / n, "mean_p": sum(math.exp(-p[0]) for p in points) / n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--mlp", type=Path, default=mlp_train.DEFAULT_CHECKPOINT)
    ap.add_argument("--mlp-kpis", type=Path, default=mlp_kpis_train.DEFAULT_CHECKPOINT)
    ap.add_argument("--gru", type=Path, default=gru_train.DEFAULT_CHECKPOINT)
    ap.add_argument("--gru-kpis", type=Path, default=gru_kpis_train.DEFAULT_CHECKPOINT)
    ap.add_argument("--player", action="append", default=[], metavar="ID")
    ap.add_argument("--all-runs", action="store_true")
    args = ap.parse_args(argv)

    mlp, mlp_ck = ModelLikelihood.from_checkpoint(args.mlp)
    mlpk, mlpk_ck = KpiModelLikelihood.from_checkpoint(args.mlp_kpis)
    gru, gru_ck = load_gru(args.gru)
    gruk, gruk_ck = load_gru(args.gru_kpis)
    cks = {"mlp": mlp_ck, "mlp_kpis": mlpk_ck, "gru": gru_ck, "gru_kpis": gruk_ck}
    vals = {name: sorted(ck["meta"].get("val_runs", [])) for name, ck in cks.items()}
    if not args.all_runs and len({tuple(v) for v in vals.values()}) != 1:
        raise SystemExit(f"the checkpoints held out different runs: { {k: len(v) for k, v in vals.items()} }; "
                         "retrain with the same --seed/--train-runs, or pass --all-runs")
    for name, ck in cks.items():
        if ck["meta"].get("exclude_players"):
            print(f"NOTE: {name} was trained without {ck['meta']['exclude_players']}")

    all_dirs = find_run_dirs(args.paths or None)
    val = vals["mlp"]
    run_dirs = all_dirs if args.all_runs or not val else [d for d in all_dirs if d.name in val]
    rows_by_run = {d.name: [r for r in load_rows(d) if not args.player or r["player"] in args.player]
                   for d in run_dirs}
    rows = [r for rs in rows_by_run.values() for r in rs]

    def table_for(ck_kpis):  # KPI history needs every run, not only the scored ones
        return kpi_table(all_dirs, ck_kpis["scope"], ck_kpis.get("window"))

    mk = mlpk_ck["features"]["kpis"]
    gk = gruk_ck["features"]["kpis"]
    pm = mlp_points(rows_by_run, mlp)
    pmk = mlp_points(rows_by_run, mlpk, table_for(mk))
    pg = gru_points(rows, gru)
    pgk = gru_points(rows, gruk, table_for(gk))

    # one record per decision point, every model on the same point
    points = []
    for key, steps in pm.items():
        if not (len(steps) == len(pmk[key]) == len(pg[key]) == len(pgk[key])):
            raise SystemExit(f"decision points do not line up for {key}")
        for i, (street, nll, base, rank, base_rank) in enumerate(steps):
            points.append({"key": key, "street": street,
                           "baseline": (base, base_rank), "mlp": (nll, rank),
                           "mlp_kpis": (pmk[key][i][1], pmk[key][i][3]),
                           "gru": pg[key][i], "gru_kpis": pgk[key][i]})
    if not points:
        raise SystemExit("no decision points with known hole cards in the selected runs")

    print(f"validation type: {'in-sample (includes training runs)' if args.all_runs else 'held-out'}"
          f", runs: {len(run_dirs)}, showdown hands: {len({p['key'][:2] for p in points})}"
          f", decision points: {len(points)}")
    print("\nrange estimate of the true starting-hand group (NLL lower is better)")
    print(f"  {'model':<10}{'NLL':>9}{'vs mlp':>9}{'top1':>8}{'top3':>8}{'mean_p':>9}")
    ref = stats([p["mlp"] for p in points])["nll"]
    for m in MODELS:
        s = stats([p[m] for p in points])
        print(f"  {m:<10}{s['nll']:>9.4f}{s['nll'] - ref:>+9.4f}{s['top1']:>8.3f}{s['top3']:>8.3f}{s['mean_p']:>9.3f}")

    def breakdown(title, key, order):
        print(f"\nNLL by {title}")
        print(f"  {'':<21}{'points':>7}" + "".join(f"{m:>10}" for m in MODELS))
        for k in order:
            sub = [p for p in points if key(p) == k]
            if sub:
                print(f"  {k:<21}{len(sub):>7}" + "".join(f"{stats([p[m] for p in sub])['nll']:>10.4f}" for m in MODELS))

    breakdown("street", lambda p: p["street"], STREET_ORDER)
    breakdown("player", lambda p: p["key"][2], sorted({p["key"][2] for p in points}))


if __name__ == "__main__":
    main()
