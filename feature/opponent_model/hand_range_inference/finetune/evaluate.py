# evaluate.py
"""
Does fine-tuning help? Every version of each of the four models on the same
untouched test sets.

    python -m feature.opponent_model.hand_range_inference.finetune.evaluate
        [--kinds mlp ... gru_action_prev gru_action_prev_kpis] [--out results.txt]

Versions per model (checkpoints/ of each model folder):
    original     checkpoints/<name>.pt             trained on the simulated runs only
    model_debug  checkpoints/model_debug/<name>.pt trained on 7 class games only
    pretrained   model_org_debug/pretrained_<name>.pt  stage 1 of finetune/train.py
    finetuned    model_org_debug/<name>.pt         stage 2, real data only
    mix25        model_org_debug/<stem>_mix25.pt   stage 2, 75% real / 25% simulated
    *_sval       the same two, checkpoint picked on the stratified validation set
                 (train.py --val-mode stratified)

Test sets:
    real test    the 2 class games no version trained or validated on
                 (170327, 171159); cards known only at showdown
    sim test     the 27 simulated runs no version trained on; every card is
                 known, so it is split into hands the player folded and
                 hands they played to the end: showdown labels alone hide how
                 a model reads the hands that fold

Measures, per decision point (after each action), on the true group:
    NLL          -ln p(true group), lower is better
    top1         the true group is the most likely one
    ECE          expected calibration error of the top-1 probability (10 bins):
                 0 means "70% sure" is right 70% of the time
    E[g] / true  mean predicted group (sum g * p_g) against the mean true
                 group: a predicted mean well below the true one means the
                 model expects stronger hands than players hold
"""

import argparse
import io
import math
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import torch

from feature.opponent_model.hand_range_inference.bayesian.tracker import ModelLikelihood, RangeTracker, event_from_row
from feature.opponent_model.hand_range_inference.common.data import DEFAULT_LOG_DIR, find_run_dirs, load_rows
from feature.opponent_model.hand_range_inference.common.features import holding_group, parse_card
from feature.opponent_model.hand_range_inference.compare_models import STREET_ORDER
from feature.opponent_model.hand_range_inference.finetune.train import (
    ACTION_KINDS,
    CLASS_LOG_DIR,
    DEFAULT_CHECKPOINTS,
    KINDS,
    OUT_DIR_NAME,
)
from feature.opponent_model.hand_range_inference.gru.model import load_checkpoint as load_gru
from feature.opponent_model.hand_range_inference.gru.sequences import build_sequences
from feature.opponent_model.hand_range_inference.gru_action.model import GRUActionLikelihood
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import kpi_table, run_table
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import KpiModelLikelihood

VERSIONS = ("original", "model_debug", "pretrained", "finetuned", "mix25", "finetuned_sval", "mix25_sval")
DEFAULT_OUT = Path(__file__).resolve().parent / "results.txt"
GROUPS = torch.arange(1, 11, dtype=torch.float64)


def version_paths(kind):
    base = Path(DEFAULT_CHECKPOINTS[kind])
    d = base.parent
    return {"original": base, "model_debug": d / "model_debug" / base.name,
            "pretrained": d / OUT_DIR_NAME / f"pretrained_{base.name}",
            "finetuned": d / OUT_DIR_NAME / base.name, "mix25": d / OUT_DIR_NAME / f"{base.stem}_mix25.pt",
            "finetuned_sval": d / OUT_DIR_NAME / f"{base.stem}_sval.pt",
            "mix25_sval": d / OUT_DIR_NAME / f"{base.stem}_mix25_sval.pt"}


def load(kind, path):
    if kind == "mlp":
        return ModelLikelihood.from_checkpoint(path)
    if kind == "mlp_kpis":
        return KpiModelLikelihood.from_checkpoint(path)
    if kind.startswith("gru_action"):
        return GRUActionLikelihood.from_checkpoint(path)
    return load_gru(path)


def test_sequences(run_dirs):
    """{(run, hand, player): (scored rows, folded)} for players with known cards,
    in key order; scored rows skip the rebuilt hand-ending actions."""
    out = {}
    by_key = defaultdict(list)
    for d in run_dirs:
        for r in load_rows(d):
            if r["hole_cards"]:
                by_key[(r["run"], r["hand_number"], r["player"])].append(r)
    for key in sorted(by_key):
        rows = sorted(by_key[key], key=lambda r: r["seq"])
        scored = [r for r in rows if not r["inferred"]]
        if scored:
            out[key] = (scored, any(r["action"] == "fold" for r in rows))
    return out


def mlp_probs(likelihood, seqs, table=None):
    """{key: ([10 probs] per step, [10 baseline probs] per step)} from the Bayesian tracker;
    an action GRU (new_tracker) keeps its hidden states across the player's actions."""
    out = {}
    for key, (rows, _) in seqs.items():
        if table is not None:
            likelihood.kpis = {(key[1], key[2]): table.get(key, [0.0] * 5)}
        tracker = likelihood.new_tracker() if hasattr(likelihood, "new_tracker") else RangeTracker(likelihood)
        steps, base = [], []
        for r in rows:
            tracker.observe(event_from_row(r))
            steps.append(list(tracker.group_probabilities().values()))
            base.append(list(tracker.baseline_group_probabilities().values()))
        out[key] = (steps, base)
    return out


@torch.no_grad()
def gru_probs(model, seqs, table=None):
    rows = [r for rs, _ in seqs.values() for r in rs]
    s = build_sequences(rows, table)
    assert s.keys == list(seqs), "GRU sequences do not line up with the test sequences"
    x, mask, _ = s.padded()
    p = torch.softmax(model(x)[0], dim=2)
    return {k: p[i, :len(st)].tolist() for i, (k, st) in enumerate(zip(s.keys, s.steps))}


def metrics(points):
    """points: [(probs[10], true group 1-10)] -> dict of measures."""
    n = len(points)
    nll = top1 = eg = tg = 0.0
    bins = [[0, 0.0, 0.0] for _ in range(10)]  # count, confidence, correct
    for probs, g in points:
        p = torch.tensor(probs, dtype=torch.float64)
        p = p / p.sum()
        nll += -math.log(max(p[g - 1].item(), 1e-12))
        conf, pred = p.max(0)
        correct = pred.item() == g - 1
        top1 += correct
        b = bins[min(int(conf.item() * 10), 9)]
        b[0] += 1
        b[1] += conf.item()
        b[2] += correct
        eg += (p * GROUPS).sum().item()
        tg += g
    ece = sum(abs(b[2] - b[1]) for b in bins if b[0]) / n
    return {"n": n, "nll": nll / n, "top1": top1 / n, "ece": ece, "eg": eg / n, "tg": tg / n}


def evaluate_set(title, run_dirs, history_dirs, kinds, sim_split):
    seqs = test_sequences(run_dirs)
    truth = {k: holding_group(tuple(parse_card(c) for c in rows[0]["hole_cards"])) + 1
             for k, (rows, _) in seqs.items()}
    n_points = sum(len(rows) for rows, _ in seqs.values())
    folded = sum(f for _, f in seqs.values())
    print(f"\n### {title}")
    print(f"runs {len(run_dirs)}, player-hands {len(seqs)} ({folded} folded, {len(seqs) - folded} played out),"
          f" decision points {n_points}")
    table_cache = {}

    def table(spec):
        key = (spec["scope"], spec.get("window"))
        if key not in table_cache:
            table_cache[key] = kpi_table(history_dirs, *key)
        return table_cache[key]

    baseline = None
    results = {}
    for kind in kinds:
        for version, path in version_paths(kind).items():
            if not path.exists():
                print(f"  (missing {path}, skipped)")
                continue
            model, ckpt = load(kind, path)
            kp = ckpt["features"].get("kpis")
            t = table(kp) if kp else None
            if kind in ACTION_KINDS:
                probs = mlp_probs(model, seqs, t)
                if baseline is None:
                    baseline = {k: b for k, (_, b) in probs.items()}
                probs = {k: s for k, (s, _) in probs.items()}
            else:
                probs = gru_probs(model, seqs, t)
            results[(kind, version)] = probs
    if baseline is None:  # only GRUs asked for: baseline from any MLP replay
        likelihood, _ = ModelLikelihood.from_checkpoint(DEFAULT_CHECKPOINTS["mlp"])
        baseline = {k: b for k, (_, b) in mlp_probs(likelihood, seqs).items()}

    def pts(probs, keep=lambda key, i: True):
        return [(probs[k][i], truth[k]) for k in seqs for i in range(len(seqs[k][0])) if keep(k, i)]

    street = {k: [r["street"] for r in rows] for k, (rows, _) in seqs.items()}
    cols = ["NLL", "top1", "ECE", "E[g]", "true g"] + [s[:4] for s in STREET_ORDER]
    if sim_split:
        cols += ["fold", "played"]
    print(f"  {'model':<21}{'version':<13}" + "".join(f"{c:>8}" for c in cols))
    rows_out = [("", "baseline", baseline)] + [(kind, v, results[(kind, v)])
                                                for kind in kinds for v in VERSIONS if (kind, v) in results]
    for kind, version, probs in rows_out:
        m = metrics(pts(probs))
        vals = [m["nll"], m["top1"], m["ece"], m["eg"], m["tg"]]
        for s in STREET_ORDER:
            sub = pts(probs, lambda k, i, s=s: street[k][i] == s)
            vals.append(metrics(sub)["nll"] if sub else float("nan"))
        if sim_split:
            vals.append(metrics(pts(probs, lambda k, i: seqs[k][1]))["nll"])
            vals.append(metrics(pts(probs, lambda k, i: not seqs[k][1]))["nll"])
        print(f"  {kind:<21}{version:<13}" + "".join(f"{v:>8.3f}" for v in vals))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    _, ck = load("gru", version_paths("gru")["finetuned"])
    meta = ck["meta"]
    real_dirs = find_run_dirs([CLASS_LOG_DIR])
    sim_dirs = find_run_dirs([DEFAULT_LOG_DIR])
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"real test runs {meta['real_test_runs']} (fine-tuning trained on {meta['real_train_runs']},"
              f" validated on {meta['real_val_runs']})")
        print(f"sim test runs: {len(meta['sim_test_runs'])} (held out by the originals and the pretraining)")
        evaluate_set("real test: 2 untouched class games (showdown labels only)",
                     [d for d in real_dirs if d.name in meta["real_test_runs"]], real_dirs, args.kinds, False)
        evaluate_set("sim test: 27 untouched simulated runs (every hand labelled)",
                     [d for d in sim_dirs if d.name in meta["sim_test_runs"]], sim_dirs, args.kinds, True)
    print(buf.getvalue(), end="")
    args.out.write_text(buf.getvalue())
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
