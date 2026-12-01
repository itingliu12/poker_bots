# compare_model_sets.py
"""
Cross comparison of two sets of the four range models, e.g. the originals
(trained on the creating_bot runs) against the model_debug set (trained on
the 2026-11-30 class-game runs), on exactly the same decision points.

    python -m feature.opponent_model.hand_range_inference.compare_model_sets
        [--debug-dir model_debug] [--player ID ...]

Each set is scored on three test sets:

    debug held-out     the runs the model_debug checkpoints held out
                       (unseen by both sets)
    all class games    every 2026-11-30 class-game run (the originals never
                       saw them; the debug set trained on most of them)
    original held-out  the runs the original checkpoints held out (unseen
                       by both sets)

Like compare_models.py: NLL = -ln p(true starting-hand group), lower is
better; baseline = card combinations per group, no actions used. KPI
history for the KPI models is built from every run of the test set's data
folder, in time order, as in training.
"""

import argparse
from pathlib import Path

from feature.opponent_model.hand_range_inference.bayesian.tracker import ModelLikelihood
from feature.opponent_model.hand_range_inference.common.data import DEFAULT_LOG_DIR, find_run_dirs, load_rows
from feature.opponent_model.hand_range_inference.compare_models import STREET_ORDER, gru_points, mlp_points, stats
from feature.opponent_model.hand_range_inference.gru import train as gru_train
from feature.opponent_model.hand_range_inference.gru.model import load_checkpoint as load_gru
from feature.opponent_model.hand_range_inference.gru_incl_kpis import train as gru_kpis_train
from feature.opponent_model.hand_range_inference.neural_network import train as mlp_train
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis import train as mlp_kpis_train
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import kpi_table
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import KpiModelLikelihood

KINDS = ("mlp", "mlp_kpis", "gru", "gru_kpis")
DEFAULTS = {"mlp": mlp_train.DEFAULT_CHECKPOINT, "mlp_kpis": mlp_kpis_train.DEFAULT_CHECKPOINT,
            "gru": gru_train.DEFAULT_CHECKPOINT, "gru_kpis": gru_kpis_train.DEFAULT_CHECKPOINT}
CLASS_GAME_PREFIX = "20261130_1"  # the 2026-11-30 afternoon class games (16:42-17:16)


def load_set(paths):
    """{kind: (model, checkpoint)} for one set of four checkpoints."""
    return {"mlp": ModelLikelihood.from_checkpoint(paths["mlp"]),
            "mlp_kpis": KpiModelLikelihood.from_checkpoint(paths["mlp_kpis"]),
            "gru": load_gru(paths["gru"]),
            "gru_kpis": load_gru(paths["gru_kpis"])}


def score_set(models, rows_by_run, history_dirs):
    """{(run, hand, player): {kind: [(nll, rank), ...]}} plus baseline and street."""
    rows = [r for rs in rows_by_run.values() for r in rs]
    tables = {}

    def table(kind):
        k = models[kind][1]["features"]["kpis"]
        key = (k["scope"], k.get("window"))
        if key not in tables:
            tables[key] = kpi_table(history_dirs, *key)
        return tables[key]

    pm = mlp_points(rows_by_run, models["mlp"][0])
    pmk = mlp_points(rows_by_run, models["mlp_kpis"][0], table("mlp_kpis"))
    pg = gru_points(rows, models["gru"][0])
    pgk = gru_points(rows, models["gru_kpis"][0], table("gru_kpis"))
    out = {}
    for key, steps in pm.items():
        if not (len(steps) == len(pmk[key]) == len(pg[key]) == len(pgk[key])):
            raise SystemExit(f"decision points do not line up for {key}")
        out[key] = {"street": [s[0] for s in steps], "baseline": [(s[2], s[4]) for s in steps],
                    "mlp": [(s[1], s[3]) for s in steps], "mlp_kpis": [(s[1], s[3]) for s in pmk[key]],
                    "gru": pg[key], "gru_kpis": pgk[key]}
    return out


def report(title, run_dirs, history_dirs, sets, players):
    rows_by_run = {d.name: [r for r in load_rows(d) if not players or r["player"] in players] for d in run_dirs}
    scored = {name: score_set(models, rows_by_run, history_dirs) for name, models in sets.items()}
    first = next(iter(scored.values()))
    columns = [("baseline", "baseline", "baseline")] + [
        (f"{name}:{kind}", name, kind) for name in sets for kind in KINDS]

    points = []  # one dict per decision point, every column on it
    for key, d in first.items():
        for i, street in enumerate(d["street"]):
            p = {"player": key[2], "street": street, "baseline": d["baseline"][i]}
            for col, name, kind in columns[1:]:
                p[col] = scored[name][key][kind][i]
            points.append(p)
    if not points:
        print(f"\n### {title}: no decision points with known hole cards")
        return

    print(f"\n### {title}")
    print(f"runs: {len(run_dirs)}, showdown hands: {len({k[:2] for k in first})}, decision points: {len(points)}")
    print(f"  {'model':<22}{'NLL':>8}{'vs base':>9}{'top1':>7}{'top3':>7}{'mean_p':>8}")
    base = stats([p["baseline"] for p in points])["nll"]
    for col, _, _ in columns:
        s = stats([p[col] for p in points])
        print(f"  {col:<22}{s['nll']:>8.3f}{s['nll'] - base:>+9.3f}{s['top1']:>7.3f}{s['top3']:>7.3f}{s['mean_p']:>8.3f}")

    short = [c[0].replace("original:", "o:").replace("model_debug:", "d:") for c in columns]

    def breakdown(label, key, order, min_points=1):
        print(f"\n  NLL by {label}")
        print(f"  {'':<20}{'points':>7}" + "".join(f"{s:>12}" for s in short))
        for k in order:
            sub = [p for p in points if key(p) == k]
            if len(sub) >= min_points:
                print(f"  {k:<20}{len(sub):>7}" + "".join(f"{stats([p[c[0]] for p in sub])['nll']:>12.3f}" for c in columns))

    breakdown("street", lambda p: p["street"], STREET_ORDER)
    breakdown("player (10+ points)", lambda p: p["player"], sorted({p["player"] for p in points}), 10)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--debug-dir", default="model_debug", help="checkpoints/<this>/ holds the second set")
    ap.add_argument("--player", action="append", default=[], metavar="ID")
    args = ap.parse_args(argv)

    paths = {"original": DEFAULTS,
             args.debug_dir: {k: Path(p).parent / args.debug_dir / Path(p).name for k, p in DEFAULTS.items()}}
    sets = {name: load_set(p) for name, p in paths.items()}
    sets = {"original" if n == "original" else "model_debug": m for n, m in sets.items()}

    all_dirs = find_run_dirs([DEFAULT_LOG_DIR])
    class_dirs = [d for d in all_dirs if d.name.startswith(CLASS_GAME_PREFIX)]
    other_dirs = [d for d in all_dirs if not d.name.startswith(CLASS_GAME_PREFIX)]
    debug_val = set(sets["model_debug"]["mlp"][1]["meta"]["val_runs"])
    orig_val = set(sets["original"]["mlp"][1]["meta"]["val_runs"])
    for name, models in sets.items():
        vals = {tuple(sorted(ck["meta"].get("val_runs", []))) for _, ck in models.values()}
        if len(vals) != 1:
            raise SystemExit(f"the {name} checkpoints held out different runs; retrain them with the same --seed")

    print("original    trained on", len(sets["original"]["mlp"][1]["meta"]["train_runs"]), "runs,",
          "held out", len(orig_val))
    print("model_debug trained on", sets["model_debug"]["mlp"][1]["meta"]["train_runs"],
          "held out", sorted(debug_val))

    report("debug held-out (unseen by both sets)",
           [d for d in class_dirs if d.name in debug_val], class_dirs, sets, args.player)
    report("all class games (originals: unseen; debug: mostly training data)",
           class_dirs, class_dirs, sets, args.player)
    report("original held-out (unseen by both sets)",
           [d for d in other_dirs if d.name in orig_val], other_dirs, sets, args.player)


if __name__ == "__main__":
    main()
