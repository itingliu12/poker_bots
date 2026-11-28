# report.py
"""
Build results/REPORT.md from recorded experiments only.

    python -m feature.evaluation.report [EXPERIMENT_ID ...]

With no ids, every results/<id>/ that has a config.json (tournaments) is
included, plus results/live_logs if analyze_logs has been run, plus every
results/comparisons/*.csv. Run generate_charts and compare_strategies first so
the tables, charts and comparisons exist. Every number in the generated
sections is read from those files; regenerate the report after re-running
experiments.

results/conclusions.md, if present, is appended as written. It is the human
interpretation of a specific run and must be revised when results change.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from feature.evaluation.collect_statistics import RESULTS_DIR, load_experiment, summarize
from feature.evaluation.compare_strategies import describe
from feature.evaluation.generate_charts import markdown_table
from feature.evaluation.strategies import STRATEGIES

CHARTS = [
    ("bb100_chart.png", "BB/100"),
    ("chip_profit_chart.png", "Average chip profit per game"),
    ("win_rate_chart.png", "Win rates"),
    ("trend_chart.png", "BB/100 trend"),
]
TABLE_COLUMNS = ["strategy", "games", "hands", "bb_per_100", "bb_per_100_ci95",
                 "avg_net_per_game", "hand_win_rate", "game_win_rate",
                 "showdown_rate", "showdown_win_rate", "avg_decision_ms", "invalid_actions"]


def _pct(x):
    return f"{x:.1%}"


def action_mix(decisions):
    """Share of each action per strategy."""
    if decisions.empty:
        return pd.DataFrame()
    mix = pd.crosstab(decisions["strategy"], decisions["action"], normalize="index")
    for a in ("fold", "check", "call", "raise"):
        if a not in mix.columns:
            mix[a] = 0.0
    mix = mix[["fold", "check", "call", "raise"]]
    mix.insert(0, "decisions", decisions.groupby("strategy").size())
    return mix.reset_index()


def observations(table, mix):
    """Factual bullet points read off the tables, one strategy at a time."""
    lines = []
    mix = mix.set_index("strategy") if not mix.empty else mix
    for _, r in table.iterrows():
        s = r["strategy"]
        lo, hi = r["bb_per_100"] - r["bb_per_100_ci95"], r["bb_per_100"] + r["bb_per_100_ci95"]
        if pd.isna(r["bb_per_100_ci95"]):
            verdict = "too few independent games for a confidence interval"
        elif lo > 0:
            verdict = "a winning result (95% CI above 0)"
        elif hi < 0:
            verdict = "a losing result (95% CI below 0)"
        else:
            verdict = "not distinguishable from break-even (95% CI includes 0)"
        text = (f"**{s}**: {r['bb_per_100']:+.1f} BB/100 (95% CI {lo:+.1f} to {hi:+.1f}), "
                f"{verdict}. Reached showdown in {_pct(r['showdown_rate'])} of hands")
        if r["showdowns"]:
            text += f" and won {_pct(r['showdown_win_rate'])} of those showdowns"
        text += "."
        if not isinstance(mix, pd.DataFrame) or s not in mix.index:
            lines.append(f"- {text}")
            continue
        m = mix.loc[s]
        text += (f" Actions: fold {_pct(m['fold'])}, check {_pct(m['check'])}, "
                 f"call {_pct(m['call'])}, raise {_pct(m['raise'])} of {int(m['decisions'])} decisions.")
        if m["raise"] == 0:
            text += " It never raised."
        n_bad = int(r.get("invalid_actions", 0) or 0)
        if n_bad:
            text += f" {n_bad} action{' was' if n_bad == 1 else 's were'} rejected by the engine."
        lines.append(f"- {text}")
    return lines


def experiment_section(exp_dir):
    cfg = json.loads((exp_dir / "config.json").read_text())
    hands, decisions, games = load_experiment(exp_dir)
    ok = games[games["status"] == "ok"]
    hands = hands[hands["game_id"].isin(set(ok["game_id"]))]
    decisions = decisions[decisions["game_id"].isin(set(ok["game_id"]))]
    table = summarize(hands, decisions).sort_values("bb_per_100", ascending=False)
    mix = action_mix(decisions)
    rotations = len(cfg["seats"]) if cfg["rotate_seats"] else 1

    out = [f"### {cfg['experiment_id']}", "", cfg.get("description", ""), ""]
    seats = ", ".join(
        (s.get("label") or s["strategy"]) + (f" ({s['strategy']}, {s['params']})" if s.get("params") else "")
        for s in cfg["seats"])
    out += [
        f"- Seats: {seats}",
        f"- {cfg['num_seeds']} seeds (from {cfg['base_seed']}) x {rotations} seat rotation(s) = "
        f"{len(games)} games; {len(ok)} completed, {len(games) - len(ok)} failed",
        f"- Up to {cfg['hands_per_game']} hands per game (a game stops early when only one "
        f"player has chips); {ok['hands_played'].sum()} hands played, "
        f"{ok['hands_played'].mean():.1f} per game on average",
        f"- Starting stack {cfg['starting_stack']}, blinds {cfg['small_blind']}/{cfg['big_blind']}",
        "",
        markdown_table(table[[c for c in TABLE_COLUMNS if c in table.columns]].round(3)),
    ]
    if not mix.empty:
        out += ["Action mix:", "", markdown_table(mix.round(3))]
    out += ["Observations:", ""] + observations(table, mix) + [""]
    for name, title in CHARTS:
        if (exp_dir / name).exists():
            out.append(f"![{title} - {cfg['experiment_id']}]({exp_dir.name}/{name})")
    out.append("")
    return out, table


def live_section(exp_dir):
    hands, _, games = load_experiment(exp_dir)
    table = summarize(hands, by="player").sort_values("bb_per_100", ascending=False)
    cols = ["player", "games", "hands", "total_net", "bb_per_100", "hand_win_rate",
            "showdowns", "showdown_win_rate"]
    return [
        "## Recorded live-server games",
        "",
        f"From the raw logs in feature/opponent_model/raw_logs ({len(games)} sessions, "
        f"{hands.groupby('game_id')['hand_number'].nunique().sum()} complete hands). "
        "Too few hands for conclusions; listed as a record of real server play.",
        "",
        markdown_table(table[cols].round(3)),
    ]


def comparisons_section(comp_dir):
    files = sorted(comp_dir.glob("*.csv"))
    if not files:
        return []
    out = ["## Baseline vs improved (paired comparisons)", "",
           "Each row pairs the two strategies on the same seeds. Pairs combine all seat "
           "rotations of a seed unless pair_by says game. Difference = candidate - baseline.", ""]
    for f in files:
        t = pd.read_csv(f)
        out.append(f"**{f.stem}** ({t['baseline_experiment'][0]} vs {t['candidate_experiment'][0]})")
        out.append("")
        out += [f"- {describe(r)}" for _, r in t.iterrows()]
        out.append("")
    return out


METHOD = """\
## Methodology

- **Engine.** Games run on the course server's own rules engine (`app/engine.py`,
  imported unchanged) inside one Python process, driven exactly as `app/server.py`
  drives it: each seat receives the same state snapshot a websocket bot would (its own
  hole cards only) and acts on its turn. Teammates' strategies are called unchanged.
- **Reproducibility.** Each game has a seed. The deck is shuffled by a random generator
  seeded with it, so a seed deals the same cards whatever the strategies do; Python's
  global random is re-seeded per game; strategy-specific randomness, including the seed
  of every postflop Monte Carlo evaluation made by the Team J strategies, comes from a
  generator seeded per seat.
- **Seat rotation.** Each seed is played once per seating, shifting every strategy one
  seat each time, so all strategies play all seats with the same cards.
- **Games.** Every game starts with fresh stacks; the dealer button moves every hand.
  A game ends after the configured number of hands or when one player has all the chips.
- **Metrics.** net = chips after the hand minus chips before; BB/100 = big blinds won per
  100 hands dealt, pooled over all hands; game win = finishing with the most chips
  (shared on ties); showdown = more than one player left when the pot is paid.
  Decision time is wall-clock time of the strategy's decision function.
- **Uncertainty.** BB/100 intervals use a ratio estimator with each seed (all its seat
  rotations together) as one independent unit. Baseline-vs-improved comparisons are
  paired per seed and use a paired t interval; a difference is called significant when
  its 95% interval excludes zero.
- **Method check.** `aa_sanity` seats two identical strategies; with seat rotation their
  difference must be exactly zero, which verifies the seeding and rotation.
"""

LIMITATIONS = """\
## Limitations

- The opponents available today are simple scripted bots (call station, random raiser,
  random actions). Results show how strategies do against these bots, not against
  strong or adaptive players.
- In-process games use `ai-poker-server-master`. The recorded live logs come from a newer
  server build that broadcasts differently (a separate SHOWDOWN snapshot, payout `pot`
  without the uncalled bet). Net chips and showdowns were checked against both builds
  (`validation/findings.md`), but other rule differences between them were not checked.
- Results are reproducible for a given seed, strategy code and engine code
  (`validation/reproducibility.md`); a change to any of them changes the results.
- Stacks carry over within a game, so busted players play fewer hands and BB/100 is per
  hand actually dealt.
- When several comparisons are reported, a borderline "significant" result can occur
  by chance; look for the same direction across experiments.
- The hand-range model (RANGE_MODEL=on, the live bot's default) was not tested: it
  needs torch and its trained checkpoint, and torch is not installed in this
  environment. Every Team J strategy here plays with uniform opponent ranges, which is
  what the live bot also does when the model cannot load.
- The live bot leaves its postflop Monte Carlo unseeded; here each evaluation gets a
  seed from the seat's generator. The sampling is the same, only reproducible.
- Decision times are measured on one machine, with several experiments running at
  once, and include Python overhead; treat them as relative, not absolute.
"""

RECOMMENDATIONS = """\
## Recommendations

- Re-run the same configs whenever a strategy changes (`--experiment-id` with a new name)
  and compare with `compare_strategies` against the stored baseline.
- Add stronger opponents to `strategies.py` so the comparisons are less one-sided;
  today the strongest opponents are the team's own bots.
- Use more seeds when a paired interval is close to zero; the interval narrows roughly
  with the square root of the number of seeds.
- Validate in-process results with a few live-server games (`live_runner.py`).
"""


def build(experiments=None, results_dir=RESULTS_DIR):
    root = Path(results_dir)
    if not experiments:
        experiments = sorted(p.name for p in root.iterdir() if (p / "config.json").exists())
    lines = [
        "# Evaluation & Experiments Report",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m feature.evaluation.report` "
        "from the CSV files in this folder. Every number below comes from recorded games.",
        "",
        METHOD,
        "## Strategies tested",
        "",
    ]
    seen = set()
    for exp in experiments:
        cfg = json.loads((root / exp / "config.json").read_text())
        seen |= {s["strategy"] for s in cfg["seats"]}
    lines += [f"- `{s}`: {STRATEGIES[s].description}" for s in sorted(seen) if s in STRATEGIES]
    lines += ["", "## Results by experiment", ""]
    for exp in experiments:
        section, _ = experiment_section(root / exp)
        lines += section
    lines += comparisons_section(root / "comparisons")
    if (root / "live_logs" / "hands.csv").exists():
        lines += live_section(root / "live_logs")
    conclusions = root / "conclusions.md"
    if conclusions.exists():
        lines += ["", conclusions.read_text(encoding="utf-8")]
    lines += [LIMITATIONS, RECOMMENDATIONS]
    path = root / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write results/REPORT.md from recorded data.")
    parser.add_argument("experiments", nargs="*", help="default: every experiment in results/")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)
    print("Saved", build(args.experiments, args.results_dir))


if __name__ == "__main__":
    main()
