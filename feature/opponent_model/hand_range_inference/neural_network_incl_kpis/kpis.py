# kpis.py
"""
Running player KPIs, as known BEFORE a hand starts.

kpis.csv holds whole-run totals, so feeding it to the model would leak hands
that had not been played yet. Here every (run, hand, player) gets the player's
KPIs from earlier hands only; the current hand and everything after it are
never counted. This is what a live bot could know at that moment.

The KPIs follow extract_player_stats.py:
    vpip               share of hands with a preflop raise or a call of chips
    pfr                share of hands with a preflop raise
    aggression         raises / (raises + calls), i.e. AF / (1 + AF), in 0..1
    fold_rate          folds / all actions
    hands_seen         hands counted so far / HANDS_SEEN_CAP, capped at 1
hands_seen tells the model how far to trust the other four: after 2 hands
they are noise, after 200 they are a reliable read.

A hand counts for a player when they took at least one action in it (a player
whose big blind is walked has no row in the logs). Every action counts,
including the rebuilt hand-ending ones that training drops as labels: they
still happened, and a live bot sees the chips move.

window=N keeps only each player's last N hands, which is how the sensitivity
test (sensitivity.py) asks how many observed hands the KPIs need.

scope "all" carries the history across runs in timestamp order (the same
opponents meet again in the next run); scope "run" starts every run from zero.
"""

import csv
from collections import defaultdict
from pathlib import Path

KPI_NAMES = ("vpip", "pfr", "aggression", "fold_rate", "hands_seen")
NUM_KPIS = len(KPI_NAMES)
HANDS_SEEN_CAP = 200.0
SCOPES = ("all", "run")


class PlayerHistory:
    """One player's finished hands; KPIs over the last `window` of them."""

    def __init__(self):
        # running totals of (vpip, pfr, raises, calls, folds, actions) after 0, 1, 2, ... hands
        self.totals = [(0,) * 6]

    def vector(self, window=None):
        n = len(self.totals) - 1
        h = n if window is None else min(window, n)
        now, then = self.totals[n], self.totals[n - h]
        vpip, pfr, raises, calls, folds, actions = (x - y for x, y in zip(now, then))
        rc = raises + calls
        return [
            vpip / h if h else 0.0,
            pfr / h if h else 0.0,
            raises / rc if rc else 0.0,
            folds / actions if actions else 0.0,
            min(h, HANDS_SEEN_CAP) / HANDS_SEEN_CAP,
        ]

    def add_hand(self, actions):
        """actions: [(street, action, amount)] the player took in one hand."""
        if not actions:
            return
        pre = [(a, amt) for st, a, amt in actions if st == "PREFLOP"]
        hand = (
            int(any(a == "raise" or (a == "call" and amt > 0) for a, amt in pre)),
            int(any(a == "raise" for a, _ in pre)),
            sum(a == "raise" for _, a, _ in actions),
            sum(a == "call" for _, a, _ in actions),
            sum(a == "fold" for _, a, _ in actions),
            len(actions),
        )
        self.totals.append(tuple(x + y for x, y in zip(self.totals[-1], hand)))


def load_hand_actions(run_dir):
    """{hand_number: {player: [(street, action, amount), ...]}} for one run."""
    hands = defaultdict(lambda: defaultdict(list))
    for path in sorted(Path(run_dir).glob("*.csv")):
        if path.name == "kpis.csv":
            continue
        with open(path, newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: (int(r["hand_number"]), int(r["seq"])))
        for r in rows:
            hands[int(r["hand_number"])][path.stem].append(
                (r["street"], r["action"], float(r["amount"] or 0)))
    return hands


def kpi_table(run_dirs, scope="all", window=None):
    """
    {(run, hand_number, player): [NUM_KPIS floats]} for every player who acted
    in that hand, from hands strictly before it. Runs are processed in name
    (timestamp) order. window=N uses only the player's last N hands (0: none,
    so every KPI is 0); None uses all of them.
    """
    if window is not None and window < 0:
        raise ValueError("window must be >= 0")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, not {scope!r}")
    table = {}
    history = defaultdict(PlayerHistory)
    for run_dir in sorted(map(Path, run_dirs), key=lambda p: p.name):
        if scope == "run":
            history = defaultdict(PlayerHistory)
        hands = load_hand_actions(run_dir)
        for hand_number in sorted(hands):
            for player in hands[hand_number]:
                table[(run_dir.name, hand_number, player)] = history[player].vector(window)
            for player, actions in hands[hand_number].items():
                history[player].add_hand(actions)
    return table


def run_table(table, run):
    """The part of kpi_table for one run, keyed (hand_number, player)."""
    return {(h, p): v for (r, h, p), v in table.items() if r == run}
