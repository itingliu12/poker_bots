# train.py
"""
Pretrain on the simulated (creating_bot) runs, then fine-tune on the real
class games, for every range model. Results go to
<model folder>/checkpoints/model_org_debug/.

    python -m feature.opponent_model.hand_range_inference.finetune.train
        [--kinds mlp mlp_kpis gru gru_kpis gru_action gru_action_kpis gru_action_prev gru_action_prev_kpis]
        [--pretrain-lr 0.001] [--finetune-lr 0.0001]
        [--real-val-runs "[...]"] [--real-test-runs "[...]"] [--sim-mix 0.25] [--seed 0]

Data, all split by whole runs:

    simulated  player_logs/        every bot logs its own cards, folds included
               99 pretrain / 11 validation / 27 test: the original checkpoints'
               split (seed 0), so the 27 test runs are unseen by everything
    real       player_logs_class/  cards known only at showdown
               5 train / 2 validation (165903, 170851) / 2 test (170327,
               171159, the runs model_debug held out)

Stage 1, pretraining: random init, Adam lr 0.001, at most 300 epochs; the
weights with the lowest simulated-validation loss are kept (early stop after
20 epochs without improvement) and saved as pretrained_<name>.pt.

Stage 2, fine-tuning: the same architecture with those weights restored, a
fresh Adam at lr 0.0001, every layer trainable, batches of 32 (the real
training set is only ~310 sequences); the weights with the lowest
real-validation loss are kept and saved as <name>.pt. A second fine-tune
mixes simulated training sequences in, 25% of each epoch by default, and is
saved as <stem>_mix25.pt.

Loss: averaged over the prediction points of each opponent-hand sequence,
then over sequences, so long hands do not count more. For the GRUs the label
is the starting-hand group after every action. For the MLPs (P(action |
holding), read through the Bayesian tracker) it is the action, each row
weighted 1 / (actions in its sequence). Only players whose cards are known
are used.

The action GRUs (gru_action, gru_action_kpis) have the MLPs' inputs and
output, so they are trained like the MLPs: the label is the action, each
step weighted 1 / (actions in its sequence), and the range comes from the
Bayesian tracker. gru_action_prev / gru_action_prev_kpis add the player's
previous action in the hand as an input.
"""

import argparse
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from feature.opponent_model.extract_player_stats import ACTIONS
from feature.opponent_model.hand_range_inference.common.data import (
    DEFAULT_LOG_DIR,
    find_run_dirs,
    load_examples,
    split_runs,
)
from feature.opponent_model.hand_range_inference.common.features import INPUT_DIM
from feature.opponent_model.hand_range_inference.gru import train as gru_train
from feature.opponent_model.hand_range_inference.gru.model import GRURangeModel
from feature.opponent_model.hand_range_inference.gru.model import save_checkpoint as save_gru
from feature.opponent_model.hand_range_inference.gru.sequences import load_sequences, step_dim
from feature.opponent_model.hand_range_inference.gru_action import train as gru_action_train
from feature.opponent_model.hand_range_inference.gru_action.model import GRUActionModel
from feature.opponent_model.hand_range_inference.gru_action.model import save_checkpoint as save_gru_action
from feature.opponent_model.hand_range_inference.gru_action.sequences import PREV_DIM, load_action_sequences
from feature.opponent_model.hand_range_inference.gru_action_incl_kpis import train as gru_action_kpis_train
from feature.opponent_model.hand_range_inference.gru_incl_kpis import train as gru_kpis_train
from feature.opponent_model.hand_range_inference.neural_network import train as mlp_train
from feature.opponent_model.hand_range_inference.neural_network.model import HIDDEN, ActionModel
from feature.opponent_model.hand_range_inference.neural_network.model import save_checkpoint as save_mlp
from feature.opponent_model.hand_range_inference.neural_network.train import parse_run_list
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis import train as mlp_kpis_train
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import kpi_table
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import KPI_INPUT_DIM
from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import (
    save_checkpoint as save_mlp_kpis,
)

KINDS = ("mlp", "mlp_kpis", "gru", "gru_kpis", "gru_action", "gru_action_kpis", "gru_action_prev",
         "gru_action_prev_kpis")
# kinds that predict the action and give ranges through the Bayesian tracker
ACTION_KINDS = ("mlp", "mlp_kpis", "gru_action", "gru_action_kpis", "gru_action_prev", "gru_action_prev_kpis")
SEQUENCE_KINDS = ("gru", "gru_action")  # Data.kind of the recurrent models: one item per sequence
DEFAULT_CHECKPOINTS = {"mlp": mlp_train.DEFAULT_CHECKPOINT, "mlp_kpis": mlp_kpis_train.DEFAULT_CHECKPOINT,
                       "gru": gru_train.DEFAULT_CHECKPOINT, "gru_kpis": gru_kpis_train.DEFAULT_CHECKPOINT,
                       "gru_action": gru_action_train.DEFAULT_CHECKPOINT,
                       "gru_action_kpis": gru_action_kpis_train.DEFAULT_CHECKPOINT,
                       "gru_action_prev": gru_action_train.DEFAULT_CHECKPOINT.with_name("range_gru_action_prev.pt"),
                       "gru_action_prev_kpis": gru_action_kpis_train.DEFAULT_CHECKPOINT.with_name(
                           "range_gru_action_kpis_prev.pt")}
OUT_DIR_NAME = "model_org_debug"
CLASS_LOG_DIR = DEFAULT_LOG_DIR.parent / "player_logs_class"
REAL_VAL = ["20261130_165903", "20261130_170851"]
REAL_TEST = ["20261130_170327", "20261130_171159"]
KPI_SPEC = {"scope": "all", "window": None}
GRAD_CLIP = 1.0


def out_paths(kind, mix):
    base = Path(DEFAULT_CHECKPOINTS[kind])
    d = base.parent / OUT_DIR_NAME
    mixed = f"{base.stem}_mix{round(mix * 100)}"
    return {"pretrained": d / f"pretrained_{base.name}", "finetuned": d / base.name,
            "mixed": d / f"{mixed}.pt",
            # the same fine-tunes with checkpoints picked on the stratified validation set
            "finetuned_sval": d / f"{base.stem}_sval.pt", "mixed_sval": d / f"{mixed}_sval.pt"}


def sim_splits(sim_runs, seed):
    """(pretrain, validation, test): test is the originals' held-out 20%,
    validation 10% of the rest, exactly as gru/train.py splits fit/stop."""
    train, test = split_runs(sim_runs, 0.2, seed)
    fit, val = split_runs(train, 0.1, seed)
    return fit, val, test


# --------------------------------------------------------------------------- data

class Data:
    """One dataset as flat tensors, with a sequence id per item.

    MLP: an item is an action row (x [N, D], mask [N, 4], y [N] action).
    GRU: an item is a sequence (x [N, T, D], mask [N, T], y [N, T] group).
    gru_action: an item is a sequence (x [N, T, D], mask [N, T, 4] legal
    actions, all False on padding, y [N, T] action).
    """

    def __init__(self, kind, x, mask, y, seq, runs, hands):
        self.kind, self.x, self.mask, self.y, self.seq, self.runs = kind, x, mask, y, seq, runs
        self.hands = hands  # (run, hand_number) per item

    def take(self, idx):
        t = torch.as_tensor(idx, dtype=torch.long)
        i = t.tolist()
        return Data(self.kind, self.x[t], self.mask[t], self.y[t], self.seq[t],
                    [self.runs[j] for j in i], [self.hands[j] for j in i])

    def of_runs(self, runs):
        runs = set(runs)
        return self.take([i for i, r in enumerate(self.runs) if r in runs])

    def of_hands(self, hands):
        hands = set(hands)
        return self.take([i for i, h in enumerate(self.hands) if h in hands])

    def __len__(self):
        return len(self.y)

    def n_sequences(self):
        return len(set(self.seq.tolist()))


def mlp_data(run_dirs, table, id_offset=0):
    ex, _ = load_examples(run_dirs)
    keys = list(zip(ex.runs, ex.hands, ex.players))
    ids = {k: i + id_offset for i, k in enumerate(dict.fromkeys(keys))}
    x = ex.features() if table is None else mlp_kpis_train.features(ex, table)
    return (Data("mlp", x, ex.masks, ex.labels, torch.tensor([ids[k] for k in keys]), list(ex.runs),
                 list(zip(ex.runs, ex.hands))), ex.counts())


def gru_data(run_dirs, table, id_offset=0):
    s = load_sequences(run_dirs, table)
    x, mask, y = s.padded()
    return Data("gru", x, mask, y, torch.arange(len(s)) + id_offset, s.runs, [k[:2] for k in s.keys]), None


def gru_action_data(run_dirs, table, id_offset=0, prev_action=False):
    s = load_action_sequences(run_dirs, table, prev_action=prev_action)
    return (Data("gru_action", s.x, s.legal, s.y, torch.arange(len(s)) + id_offset, s.runs,
                 [k[:2] for k in s.keys]), s.counts())


def action_counts(d):
    """{action: labelled steps} of an action-labelled dataset (padding skipped)."""
    y = d.y[d.mask.any(-1)] if d.kind == "gru_action" else d.y
    return {a: int((y == i).sum()) for i, a in enumerate(ACTIONS)}


def concat(a, b):
    """Two datasets as one; GRU sequences re-padded to the longer length."""
    if a.kind in SEQUENCE_KINDS and a.x.shape[1] != b.x.shape[1]:
        t = max(a.x.shape[1], b.x.shape[1])

        def pad(d):
            extra = t - d.x.shape[1]
            mask_pad = (0, 0, 0, extra) if d.mask.dim() == 3 else (0, extra)
            return (F.pad(d.x, (0, 0, 0, extra)), F.pad(d.mask, mask_pad),
                    F.pad(d.y, (0, extra)))
        (ax, am, ay), (bx, bm, by) = pad(a), pad(b)
    else:
        ax, am, ay, bx, bm, by = a.x, a.mask, a.y, b.x, b.mask, b.y
    return Data(a.kind, torch.cat([ax, bx]), torch.cat([am, bm]), torch.cat([ay, by]),
                torch.cat([a.seq, b.seq]), a.runs + b.runs, a.hands + b.hands)


# --------------------------------------------------------------------------- loss

def sequence_loss(model, d):
    """Mean over sequences of the mean loss over each sequence's prediction points."""
    if d.kind == "gru":
        t = int(d.mask.sum(1).max())
        logits, _ = model(d.x[:, :t])
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), d.y[:, :t].reshape(-1),
                              reduction="none").reshape(d.y.shape[0], t)
        m = d.mask[:, :t].float()
        return ((nll * m).sum(1) / m.sum(1)).mean()
    if d.kind == "gru_action":
        steps = d.mask.any(-1)
        t = int(steps.sum(1).max())
        logits, _ = model(d.x[:, :t], d.mask[:, :t])
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), d.y[:, :t].reshape(-1),
                             reduction="none").reshape(d.y.shape[0], t)
        m = steps[:, :t].float()
        return ((ce * m).sum(1) / m.sum(1)).mean()
    ce = F.cross_entropy(model(d.x, d.mask), d.y, reduction="none")
    _, inverse, counts = torch.unique(d.seq, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse].float()
    return (ce * w).sum() / w.sum()


def evaluate(model, d):
    model.eval()
    with torch.no_grad():
        return sequence_loss(model, d).item() if len(d) else float("nan")


# --------------------------------------------------------------------------- training

def new_model(kind):
    return {"mlp": lambda: ActionModel(INPUT_DIM, HIDDEN), "mlp_kpis": lambda: ActionModel(KPI_INPUT_DIM, HIDDEN),
            "gru": lambda: GRURangeModel(step_dim(False)), "gru_kpis": lambda: GRURangeModel(step_dim(True)),
            "gru_action": lambda: GRUActionModel(INPUT_DIM), "gru_action_kpis": lambda: GRUActionModel(KPI_INPUT_DIM),
            "gru_action_prev": lambda: GRUActionModel(INPUT_DIM + PREV_DIM),
            "gru_action_prev_kpis": lambda: GRUActionModel(KPI_INPUT_DIM + PREV_DIM),
            }[kind]()


def batches(d, batch_size, gen):
    """Mini-batches of whole sequences: every row of a sequence lands in one batch."""
    if d.kind in SEQUENCE_KINDS:
        order = torch.randperm(len(d), generator=gen)
        return [d.take(order[i:i + batch_size]) for i in range(0, len(d), batch_size)]
    seqs = torch.unique(d.seq)
    seqs = seqs[torch.randperm(len(seqs), generator=gen)]
    rows_of = {}
    for i, s in enumerate(d.seq.tolist()):
        rows_of.setdefault(s, []).append(i)
    per_batch = max(1, batch_size // 2)  # about 2 rows per sequence on average
    out = []
    for i in range(0, len(seqs), per_batch):
        out.append(d.take([r for s in seqs[i:i + per_batch].tolist() for r in rows_of[s]]))
    return out


def fit(model, train_d, val_d, lr, batch_size, epochs=300, patience=20, seed=0, extra=None, extra_share=0.0,
        log=print, label=""):
    """
    Adam on sequence_loss; keeps the weights with the lowest val_d loss and
    stops after `patience` epochs without improvement. With `extra` (simulated
    sequences) each epoch adds a fresh random sample of them, sized so they are
    `extra_share` of that epoch's sequences.
    """
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_epoch = evaluate(model, val_d), 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    log(f"  {label} epoch    0  val loss {best:.4f}")
    extra_rows = {}
    if extra is not None:
        for i, s in enumerate(extra.seq.tolist()):
            extra_rows.setdefault(s, []).append(i)
        n_extra = round(train_d.n_sequences() * extra_share / (1 - extra_share))
    for epoch in range(1, epochs + 1):
        d = train_d
        if extra is not None:
            pick = rng.sample(sorted(extra_rows), min(n_extra, len(extra_rows)))
            d = concat(train_d, extra.take([r for s in pick for r in extra_rows[s]]))
        model.train()
        for b in batches(d, batch_size, gen):
            opt.zero_grad()
            sequence_loss(model, b).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        v = evaluate(model, val_d)
        if v < best:
            best, best_epoch = v, epoch
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        if epoch % 10 == 0 or epoch - best_epoch >= patience:
            log(f"  {label} epoch {epoch:>4}  train loss {evaluate(model, train_d):.4f}  val loss {v:.4f}"
                f"  (best {best:.4f} at {best_epoch})")
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best, best_epoch


def save(kind, path, model, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "mlp":
        save_mlp(path, model, **meta)
    elif kind == "mlp_kpis":
        save_mlp_kpis(path, model, KPI_SPEC["scope"], KPI_SPEC["window"], **meta)
    elif kind.startswith("gru_action"):
        save_gru_action(path, model, KPI_SPEC if kind.endswith("_kpis") else None, "_prev" in kind, **meta)
    else:
        save_gru(path, model, KPI_SPEC if kind == "gru_kpis" else None, **meta)


def stratified_val_hands(sim_dirs, real_dirs, sim_val, real_val, shares, seed, log=print):
    """Validation hands whose endings follow `shares` (preflop, flop, turn, river,
    showdown %), built like stratified_test.py but from the VALIDATION runs only:
    fold-ended hands from the simulated validation runs, showdowns from the class
    validation games first. Returns {(run, hand_number), ...}."""
    from feature.opponent_model.hand_range_inference.finetune.evaluate import test_sequences
    from feature.opponent_model.hand_range_inference.finetune.stratified_test import (
        CLASS_RAW_DIR, ENDINGS, SIM_RAW_DIR, build_test_set, hand_endings)

    endings = {**hand_endings(SIM_RAW_DIR, sim_val), **hand_endings(CLASS_RAW_DIR, real_val)}
    labelled = {k[:2] for k in {**test_sequences([d for d in sim_dirs if d.name in sim_val]),
                                **test_sequences([d for d in real_dirs if d.name in real_val])}}
    pools = {e: {"class": [], "sim": []} for e in ENDINGS}
    for h in sorted(labelled):
        pools[endings[h]]["class" if h[0] in real_val else "sim"].append(h)
    chosen = build_test_set(pools, shares, seed)
    c = Counter((e, src) for _, src, e in chosen)
    log(f"stratified validation set: {len(chosen)} hands -- " + ", ".join(
        f"{e.lower()} {c[(e, 'sim')] + c[(e, 'class')]} ({c[(e, 'class')]} class)" for e in ENDINGS))
    return {k for k, _, _ in chosen}


def run_kind(kind, sim_dirs, real_dirs, splits, args, tables, log=print, val_hands=None):
    uses_kpis = kind.endswith("_kpis")
    if kind.startswith("gru_action"):
        def build(dirs, table, id_offset=0):
            return gru_action_data(dirs, table, id_offset, prev_action="_prev" in kind)
    else:
        build = mlp_data if kind.startswith("mlp") else gru_data
    sim, sim_counts = build(sim_dirs, tables["sim"] if uses_kpis else None)
    real, real_counts = build(real_dirs, tables["real"] if uses_kpis else None, id_offset=10 ** 6)
    sim_fit, sim_val, sim_test = splits["sim"]
    real_train, real_val, real_test = splits["real"]
    paths = out_paths(kind, args.sim_mix)
    common = {"sim_fit_runs": sim_fit, "sim_val_runs": sim_val, "sim_test_runs": sim_test,
              "real_train_runs": real_train, "real_val_runs": real_val, "real_test_runs": real_test,
              "seed": args.seed, "include_inferred": False, "exclude_players": []}

    def counts(*cs):  # action counts seen in training, for the tracker's missing-class rule
        return [sum(c[a] for c in cs if c) for a in ACTIONS] if kind in ACTION_KINDS else None

    sim_fit_counts = None
    if kind in ACTION_KINDS:
        sim_fit_counts = action_counts(sim.of_runs(sim_fit))
    if args.reuse_pretrained and paths["pretrained"].exists():
        ck = torch.load(paths["pretrained"], weights_only=True)
        if ck["meta"].get("sim_fit_runs") != sim_fit:
            raise SystemExit(f"{paths['pretrained']} was pretrained on a different split; drop --reuse-pretrained")
        pretrained_state = ck["state_dict"]
        log(f"\n=== {kind}: reusing {paths['pretrained']} (epoch {ck['meta']['best_epoch']})")
    else:
        log(f"\n=== {kind}: pretraining on {len(sim_fit)} simulated runs (val {len(sim_val)}), lr {args.pretrain_lr}")
        torch.manual_seed(args.seed)
        t0 = time.time()
        model, best, ep = fit(new_model(kind), sim.of_runs(sim_fit), sim.of_runs(sim_val), args.pretrain_lr,
                              256, seed=args.seed, log=log, label="pre")
        meta = dict(common, stage="pretrained", lr=args.pretrain_lr, best_epoch=ep, best_val_loss=best,
                    train_runs=sim_fit, val_runs=sim_test)
        if kind in ACTION_KINDS:
            meta["train_counts"] = counts(sim_fit_counts)
        save(kind, paths["pretrained"], model, **meta)
        log(f"  kept epoch {ep} (sim val loss {best:.4f}), {time.time() - t0:.0f}s -> {paths['pretrained']}")
        pretrained_state = {k: v.clone() for k, v in model.state_dict().items()}

    if val_hands is None:  # the class validation games (showdown hands only)
        val_d, suffix, val_name = real.of_runs(real_val), "", "real val"
    else:  # fold-ended hands from the simulated validation runs + class showdowns
        val_d = concat(sim.of_runs(sim_val).of_hands(val_hands), real.of_runs(real_val).of_hands(val_hands))
        suffix, val_name = "_sval", "stratified val"

    real_train_counts = None
    if kind in ACTION_KINDS:
        real_train_counts = action_counts(real.of_runs(real_train))
    for name, extra in (("finetuned", None), ("mixed", sim.of_runs(sim_fit))):
        what = "real only" if extra is None else f"{round((1 - args.sim_mix) * 100)}% real / {round(args.sim_mix * 100)}% simulated"
        log(f"--- {kind}: fine-tuning ({what}) on {len(real_train)} real runs (val {len(real_val)}), lr {args.finetune_lr}")
        model = new_model(kind)
        model.load_state_dict(pretrained_state)
        model, best, ep = fit(model, real.of_runs(real_train), val_d, args.finetune_lr,
                              args.finetune_batch, seed=args.seed, extra=extra, extra_share=args.sim_mix,
                              log=log, label="ft ")
        meta = dict(common, stage=name, lr=args.finetune_lr, best_epoch=ep, best_val_loss=best,
                    sim_mix=0.0 if extra is None else args.sim_mix,
                    pretrained_from=str(paths["pretrained"].name),
                    train_runs=real_train, val_runs=real_test, val_mode=args.val_mode,
                    val_shares=args.val_shares if val_hands is not None else None)
        if kind in ACTION_KINDS:
            meta["train_counts"] = counts(sim_fit_counts, real_train_counts)
        save(kind, paths[name + suffix], model, **meta)
        log(f"  kept epoch {ep} ({val_name} loss {best:.4f}) -> {paths[name + suffix]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    ap.add_argument("--pretrain-lr", type=float, default=0.001)
    ap.add_argument("--finetune-lr", type=float, default=0.0001)
    ap.add_argument("--finetune-batch", type=int, default=32)
    ap.add_argument("--sim-mix", type=float, default=0.25, help="simulated share of each mixed fine-tuning epoch")
    ap.add_argument("--real-val-runs", nargs="+", default=REAL_VAL)
    ap.add_argument("--real-test-runs", nargs="+", default=REAL_TEST)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-mode", choices=("class", "stratified"), default="class",
                    help="fine-tuning checkpoint chosen on the class validation games (showdowns only), or on a "
                         "validation set whose hand endings follow --val-shares; stratified saves *_sval.pt")
    ap.add_argument("--val-shares", default="34, 15, 11.6, 7.8, 31.6",
                    help="with --val-mode stratified: %% of hands ending preflop, flop, turn, river, showdown")
    ap.add_argument("--reuse-pretrained", action="store_true",
                    help="load the saved pretrained_*.pt instead of pretraining again")
    args = ap.parse_args(argv)

    sim_dirs = find_run_dirs([DEFAULT_LOG_DIR])
    real_dirs = find_run_dirs([CLASS_LOG_DIR])
    real_val, real_test = parse_run_list(args.real_val_runs), parse_run_list(args.real_test_runs)
    real_all = [d.name for d in real_dirs]
    unknown = sorted(set(real_val + real_test) - set(real_all))
    if unknown or set(real_val) & set(real_test):
        raise SystemExit(f"bad real split: unknown {unknown}, overlap {sorted(set(real_val) & set(real_test))}")
    real_train = [r for r in real_all if r not in real_val + real_test]
    splits = {"sim": sim_splits([d.name for d in sim_dirs], args.seed), "real": (real_train, real_val, real_test)}
    print(f"simulated: {len(splits['sim'][0])} pretrain / {len(splits['sim'][1])} val / {len(splits['sim'][2])} test runs")
    print(f"real:      train {real_train}\n           val {real_val}\n           test {real_test}")

    tables = {"sim": kpi_table(sim_dirs, **KPI_SPEC), "real": kpi_table(real_dirs, **KPI_SPEC)}
    val_hands = None
    if args.val_mode == "stratified":
        shares = [float(x) for x in args.val_shares.replace("[", "").replace("]", "").split(",")]
        val_hands = stratified_val_hands(sim_dirs, real_dirs, splits["sim"][1], real_val, shares, args.seed)
    for kind in args.kinds:
        run_kind(kind, sim_dirs, real_dirs, splits, args, tables, val_hands=val_hands)


if __name__ == "__main__":
    main()
