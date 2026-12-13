# stratified_test.py
"""
A test set whose hands end on each street in the same proportions as a class
game, drawn from both data sets, and every model version scored on it.

    python -m feature.opponent_model.hand_range_inference.finetune.stratified_test
        [--shares "34, 15, 11.6, 7.8, 31.6"] [--seed 0] [--kinds ...]

--shares are the target percentages of hands ending preflop, on the flop, the
turn, the river, and at showdown (default: the average of class games 164923,
165338, 165903, 170327, 171159).

Only held-out hands are used: the 27 simulated test runs and the 2 class test
games (170327, 171159), which no model version trained or validated on. A
class hand that ended in a fold has no revealed cards, so it cannot be scored:
the preflop, flop, turn and river hands all come from the simulated runs,
where every bot logged its cards. Showdown hands come from both, every class
showdown first (real opponents are the scarce data), simulated ones filling
the rest.

The set is as large as the scarcest category allows: every hand of that
category is used, and the others are sampled at random (seeded). It is saved
to stratified_test_set.csv. Every labelled player in a chosen hand is scored,
after each of their actions, as in evaluate.py.

Because the sampled set is small, a second score uses ALL held-out hands,
weighted so each (ending, source) cell carries the same share of hands as in
the sampled set ("reweighted"): the same mix with less noise. It weights
hands equally (a hand's weight is split over its decision points), while
'set' and the per-ending columns average decision points, so showdown hands,
which have more actions, count more there.
"""

import argparse
import csv
import io
import math
import random
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import torch

from feature.opponent_model.extract_game_log import extract_game_log
from feature.opponent_model.extract_player_stats import load_states
from feature.opponent_model.hand_range_inference.common.data import DEFAULT_LOG_DIR, find_run_dirs
from feature.opponent_model.hand_range_inference.common.features import holding_group, parse_card
from feature.opponent_model.hand_range_inference.finetune.evaluate import (
    VERSIONS,
    gru_probs,
    load,
    mlp_probs,
    test_sequences,
    version_paths,
)
from feature.opponent_model.hand_range_inference.finetune.train import ACTION_KINDS, CLASS_LOG_DIR, KINDS, REAL_TEST
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import kpi_table

ENDINGS = ("PREFLOP", "FLOP", "TURN", "RIVER", "SHOWDOWN")
DEFAULT_SHARES = "34, 15, 11.6, 7.8, 31.6"
SIM_RAW_DIR = DEFAULT_LOG_DIR.parent / "raw_logs"
CLASS_RAW_DIR = DEFAULT_LOG_DIR.parent / "Debugging_Session_Test_Run"
HERE = Path(__file__).resolve().parent
DEFAULT_SET = HERE / "stratified_test_set.csv"
DEFAULT_OUT = HERE / "stratified_results.txt"


def hand_endings(raw_dir, runs):
    """{(run, hand_number): ending} from the raw logs: SHOWDOWN if cards were
    shown, else the street of the last action (the last fold)."""
    out = {}
    for run in runs:
        for h in extract_game_log(load_states(Path(raw_dir) / f"raw_log_{run}.csv")):
            out[(run, h["hand_number"])] = ("SHOWDOWN" if h["showdown"]
                                            else h["actions"][-1]["street"] if h["actions"] else "PREFLOP")
    return out


def allocate(total, shares):
    """Hands per category summing to total, by largest remainder."""
    raw = [total * s / sum(shares) for s in shares]
    counts = [math.floor(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)[:total - sum(counts)]:
        counts[i] += 1
    return counts


def build_test_set(pools, shares, seed):
    """pools: {ending: {"class": [hand keys], "sim": [hand keys]}} -> [(key, source, ending)]."""
    avail = {e: len(pools[e]["class"]) + len(pools[e]["sim"]) for e in ENDINGS}
    total = 0
    while True:  # the largest set every category can fill at the target shares
        counts = allocate(total + 1, shares)
        if any(c > avail[e] for c, e in zip(counts, ENDINGS)):
            break
        total += 1
    rng = random.Random(seed)
    chosen = []
    for e, n in zip(ENDINGS, allocate(total, shares)):
        cls, sim = sorted(pools[e]["class"]), sorted(pools[e]["sim"])
        take_cls = cls if len(cls) <= n else rng.sample(cls, n)
        take_sim = rng.sample(sim, n - len(take_cls))
        chosen += [(k, "class", e) for k in take_cls] + [(k, "sim", e) for k in take_sim]
    return sorted(chosen)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shares", default=DEFAULT_SHARES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    ap.add_argument("--set-out", type=Path, default=DEFAULT_SET)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    shares = [float(s) for s in args.shares.replace("[", "").replace("]", "").split(",")]
    if len(shares) != len(ENDINGS):
        raise SystemExit(f"--shares needs {len(ENDINGS)} numbers: {', '.join(ENDINGS).lower()}")

    meta = torch.load(version_paths("gru")["finetuned"], weights_only=True)["meta"]
    sim_runs = meta["sim_test_runs"]
    sim_all, class_all = find_run_dirs([DEFAULT_LOG_DIR]), find_run_dirs([CLASS_LOG_DIR])
    sim_dirs = [d for d in sim_all if d.name in sim_runs]
    class_dirs = [d for d in class_all if d.name in REAL_TEST]
    endings = {**hand_endings(SIM_RAW_DIR, sim_runs), **hand_endings(CLASS_RAW_DIR, REAL_TEST)}
    seqs_all = {**test_sequences(sim_dirs), **test_sequences(class_dirs)}
    seqs_all = dict(sorted(seqs_all.items()))
    source = {d.name: "sim" for d in sim_dirs} | {d.name: "class" for d in class_dirs}

    pools = {e: {"class": [], "sim": []} for e in ENDINGS}
    for hand in sorted({k[:2] for k in seqs_all}):  # hands with at least one labelled player
        pools[endings[hand]][source[hand[0]]].append(hand)
    chosen = build_test_set(pools, shares, args.seed)
    with open(args.set_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "hand_number", "source", "ended"])
        for (run, hand), src, e in chosen:
            w.writerow([run, hand, src, e])
    chosen_hands = {k for k, _, _ in chosen}
    ended = {k: e for k, _, e in chosen}

    # reweighting over every held-out hand: the sampled set's share of each
    # (ending, source) cell divided by that cell's share of all held-out hands
    pool_n = Counter((endings[h], source[h[0]]) for h in {k[:2] for k in seqs_all})
    set_n = Counter((e, src) for _, src, e in chosen)
    hand_w = {c: (set_n[c] / len(chosen)) / (pool_n[c] / sum(pool_n.values())) for c in pool_n}

    tables = {**kpi_table(sim_all, "all", None), **kpi_table(class_all, "all", None)}
    truth = {k: holding_group(tuple(parse_card(c) for c in rows[0]["hole_cards"])) + 1
             for k, (rows, _) in seqs_all.items()}

    buf = io.StringIO()
    with redirect_stdout(buf):
        n_hands = Counter((e, s) for _, s, e in chosen)
        print(f"target shares (preflop, flop, turn, river, showdown): {args.shares}")
        print(f"test set: {len(chosen)} hands, seed {args.seed} -> {args.set_out.name}")
        print(f"  {'ended':<10}{'hands':>7}{'share':>8}{'class':>7}{'sim':>6}{'player-hands':>14}{'points':>8}")
        for e in ENDINGS:
            keys = [k for k in seqs_all if k[:2] in chosen_hands and ended[k[:2]] == e]
            n = n_hands[(e, "class")] + n_hands[(e, "sim")]
            print(f"  {e:<10}{n:>7}{n / len(chosen):>8.1%}{n_hands[(e, 'class')]:>7}{n_hands[(e, 'sim')]:>6}"
                  f"{len(keys):>14}{sum(len(seqs_all[k][0]) for k in keys):>8}")
        print("\nNLL of the true group, lower is better. Columns per ending are the sampled set;"
              "\n'set' averages its decision points; 'reweighted' uses all held-out hands, each hand equal,"
              "\nat the set's mix of endings and sources.")
        print(f"  {'model':<21}{'version':<13}{'set':>8}{'top1':>7}" + "".join(f"{e[:5]:>8}" for e in ENDINGS)
              + f"{'reweighted':>12}")

        def report(kind, version, probs):
            def pts(keep):
                return [(probs[k][i], truth[k], k) for k in seqs_all if keep(k) for i in range(len(seqs_all[k][0]))]

            def nll(points, weight=lambda k: 1.0):
                w = sum(weight(k) for _, _, k in points)
                return sum(weight(k) * -math.log(max(p[g - 1] / sum(p), 1e-12)) for p, g, k in points) / w

            sample = pts(lambda k: k[:2] in chosen_hands)
            top1 = sum(max(range(10), key=lambda j: p[j]) == g - 1 for p, g, _ in sample) / len(sample)
            by_end = [nll(pts(lambda k, e=e: k[:2] in chosen_hands and ended[k[:2]] == e)) for e in ENDINGS]
            # every hand carries its ending's weight, split over its decision points
            pts_per_hand = defaultdict(int)
            for k, (rows, _) in seqs_all.items():
                pts_per_hand[k[:2]] += len(rows)
            rew = nll(pts(lambda k: True), lambda k: hand_w[(endings[k[:2]], source[k[0]])] / pts_per_hand[k[:2]])
            print(f"  {kind:<21}{version:<13}{nll(sample):>8.3f}{top1:>7.3f}"
                  + "".join(f"{v:>8.3f}" for v in by_end) + f"{rew:>12.3f}")

        baseline_done = False
        for kind in args.kinds:
            for version in VERSIONS:
                path = version_paths(kind)[version]
                if not path.exists():
                    continue
                model, ckpt = load(kind, path)
                t = tables if ckpt["features"].get("kpis") else None
                if kind in ACTION_KINDS:
                    both = mlp_probs(model, seqs_all, t)
                    if not baseline_done:
                        report("", "baseline", {k: b for k, (_, b) in both.items()})
                        baseline_done = True
                    probs = {k: s for k, (s, _) in both.items()}
                else:
                    probs = gru_probs(model, seqs_all, t)
                report(kind, version, probs)
    print(buf.getvalue(), end="")
    args.out.write_text(buf.getvalue())
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
