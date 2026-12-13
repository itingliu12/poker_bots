# live.py
"""
Live range tracking for the running bot. Feed it every state broadcast; it
turns each new opponent action into an ActionEvent (from the snapshot before it
and the one after it, with the same build_action used on the logs) and updates
that opponent's range for the current hand.

    ranges = LiveRangeTracker.from_env("csc4444-bot-j")   # None unless RANGE_MODEL=shadow
    ...
    ranges.update(state)          # on every state message; never raises
    ranges.probabilities()        # {player_id: {1..10: probability}} for this hand

Environment:
    RANGE_MODEL        "off" (default), "shadow" or "on". Both record the 10
                       probabilities after every opponent action to deploy/logs/.
                       Shadow changes nothing about how the bot plays; "on" also
                       lets the bot's strategy read the ranges (see
                       j_poker_bot/opponent_model.py).
    RANGE_MODEL_ARCH   "gru" (default) or "mlp": which pair of models.
                       gru: the GRUs pretrained on the creating_bot runs and
                       fine-tuned on the class games with 25% simulated hands
                       (checkpoints/model_org_debug/range_gru_mix25.pt and
                       range_gru_kpis_mix25.pt; see gru_live.py and
                       finetune/). mlp: the original Bayesian-tracker models,
                       neural_network/ and neural_network_incl_kpis/.
    RANGE_MODEL_INPUTS "auto" (default), "base" or "kpis": which model of the
                       pair reads opponents' actions. base has no KPIs; kpis
                       adds the player's running vpip, pfr, aggression,
                       fold_rate, hands_seen. auto loads both and picks one
                       per hand, at its start: kpis once EVERY opponent dealt
                       into the hand has more than AUTO_MIN_HANDS finished
                       hands of history, base otherwise.
    RANGE_MODEL_PATH   one checkpoint to load (no auto); overrides
                       RANGE_MODEL_ARCH and RANGE_MODEL_INPUTS. Its kind (GRU or
                       MLP, with or without KPIs) is read from the checkpoint.

With the KPI model, each opponent's KPIs are counted live from the hands this
bot has watched, finished hands only (as in training: never the current hand),
with the same extract_game_log that wrote the training player logs. History
starts empty when the bot starts, i.e. like training's --kpi-scope run.
"""

import csv
import os
from collections import defaultdict
import time
from datetime import datetime
from pathlib import Path

from feature.opponent_model.extract_game_log import HandNumbering, build_action, extract_game_log
from feature.opponent_model.extract_player_stats import ACTIONS
from feature.opponent_model.hand_range_inference.bayesian.tracker import (
    ActionEvent,
    HandRangeTracker,
    ModelLikelihood,
)
from feature.opponent_model.hand_range_inference.deploy.gru_live import GRUHandRanges, GRUModel
from feature.opponent_model.hand_range_inference.neural_network.train import DEFAULT_CHECKPOINT

_RANGE_DIR = Path(__file__).resolve().parent.parent
ARCHS = ("gru", "mlp")
# The deployed GRU pair: fine-tuned on class games with 25% simulated hands
GRU_CHECKPOINT = _RANGE_DIR / "gru" / "checkpoints" / "model_org_debug" / "range_gru_mix25.pt"
GRU_KPI_CHECKPOINT = _RANGE_DIR / "gru_incl_kpis" / "checkpoints" / "model_org_debug" / "range_gru_kpis_mix25.pt"

LOG_DIR = Path(__file__).resolve().parent / "logs"
INPUTS = ("auto", "base", "kpis")
# auto: the KPI model plays a hand only if every opponent in it has MORE than
# this many finished hands (a hand counts once the player acted in it)
AUTO_MIN_HANDS = 20
LOG_FIELDS = ["hand_number", "seq", "player", "street", "action", "ms"] + [f"g{g}" for g in range(1, 11)] + ["model"]


class LiveRangeTracker:
    def __init__(self, our_id, likelihood=None, checkpoint=None, log_dir=None, kpi_likelihood=None):
        """
        our_id: our player id (our own actions are not tracked, and our hole
        cards are excluded from every opponent's range). likelihood: an object
        like ModelLikelihood (one with a `kpis` attribute counts as a KPI
        model); kpi_likelihood: a KPI model next to it, which makes this auto.
        By default the models are loaded as RANGE_MODEL_INPUTS says.
        log_dir: where to write the shadow log (None writes nothing).
        """
        self.our_id = our_id
        self.mode = "shadow"
        self.enabled = False
        self.base = None   # likelihood of the base model, if loaded
        self.kpis = None   # LiveKpis (KPI history + KPI model), if loaded
        if likelihood is None and kpi_likelihood is None:
            try:
                self._load(checkpoint or os.getenv("RANGE_MODEL_PATH"))
            except Exception as exc:  # no model must never stop the bot from playing
                print(f"Range model disabled, could not load it: {exc}")
                return
        else:
            if hasattr(likelihood, "kpis"):
                likelihood, kpi_likelihood = None, likelihood
            self.base = likelihood
            self.kpis = LiveKpis(kpi_likelihood) if kpi_likelihood is not None else None
        self.auto = self.base is not None and self.kpis is not None
        self.likelihood = self.base if self.base is not None else self.kpis.likelihood
        self.enabled = True
        self.log_dir = Path(log_dir) if log_dir else None
        self.log_path = None
        self.updates = 0
        self.last_ms = 0.0
        self._prev = None
        self._last_key = None
        self._hand = None
        self._seq = 0
        self._ranges = None
        # continuous across match restarts; a no-op on states OpponentTracker numbered already
        self.numbering = HandNumbering()

    def _load(self, path):
        if path:
            likelihood, ckpt = load_likelihood(Path(path))
            if ckpt["features"].get("kpis"):
                self.kpis = LiveKpis(likelihood, ckpt["features"]["kpis"].get("window"))
            else:
                self.base = likelihood
            print(f"Range model: {Path(path).name} ({self.inputs} inputs)")
            return
        inputs = os.getenv("RANGE_MODEL_INPUTS", "auto").lower()
        if inputs not in INPUTS:
            raise ValueError(f"RANGE_MODEL_INPUTS must be one of {INPUTS}, not {inputs!r}")
        arch = os.getenv("RANGE_MODEL_ARCH", "gru").lower()
        if arch not in ARCHS:
            raise ValueError(f"RANGE_MODEL_ARCH must be one of {ARCHS}, not {arch!r}")
        if arch == "gru":
            base_path, kpi_path = GRU_CHECKPOINT, GRU_KPI_CHECKPOINT
        else:
            from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.train import (
                DEFAULT_CHECKPOINT as KPI_CHECKPOINT,
            )
            base_path, kpi_path = DEFAULT_CHECKPOINT, KPI_CHECKPOINT
        if inputs in ("auto", "base"):
            self.base, _ = load_likelihood(base_path)
        if inputs in ("auto", "kpis"):
            try:
                likelihood, ckpt = load_likelihood(kpi_path)
                self.kpis = LiveKpis(likelihood, ckpt["features"]["kpis"].get("window"))
            except Exception as exc:
                if inputs == "kpis":
                    raise
                print("KPI model unavailable, using the base model only:", exc)
        print(f"Range model: {arch.upper()}, {self.inputs} inputs"
              + (f" (kpis once every opponent has > {AUTO_MIN_HANDS} hands)" if self.inputs == "auto" else ""))

    @property
    def inputs(self):
        """auto, base or kpis: what this tracker was set up with."""
        if self.base is not None and self.kpis is not None:
            return "auto"
        return "kpis" if self.kpis is not None else "base"

    @property
    def active(self):
        """base or kpis: the model reading actions in the current hand."""
        return "kpis" if self.kpis is not None and self.likelihood is self.kpis.likelihood else "base"

    def _choose_model(self, state):
        """auto: at the start of a hand, kpis if every opponent in it has more
        than AUTO_MIN_HANDS finished hands, else base. Fixed for the hand."""
        if not self.auto:
            return
        opponents = [p["id"] for p in state["players"] if p["id"] != self.our_id
                     and (p["stack"] > 0 or p["bet"] > 0 or p.get("all_in"))]
        ready = bool(opponents) and all(self.kpis.hands(p) > AUTO_MIN_HANDS for p in opponents)
        before = self.active
        self.likelihood = self.kpis.likelihood if ready else self.base
        if self.active != before:
            print(f"Range model: hand {state['hand_number']} switches to {self.active}")

    @classmethod
    def from_env(cls, our_id):
        """A tracker if RANGE_MODEL is "shadow" or "on", else None."""
        mode = os.getenv("RANGE_MODEL", "off").lower()
        if mode not in ("shadow", "on"):
            return None
        tracker = cls(our_id, log_dir=LOG_DIR)
        tracker.mode = mode
        return tracker if tracker.enabled else None

    def update(self, state):
        """Fold one state broadcast in. Returns {player: probabilities} for the
        opponent whose action it was, or {} if it carried none. Never raises."""
        if not self.enabled:
            return {}
        try:
            return self._update(self.numbering.apply(state))
        except Exception as exc:  # a tracking error must never cost us a turn
            print("Range tracking failed:", exc)
            return {}

    def probabilities(self):
        """Current {player_id: {1..10: probability}} for the hand in progress."""
        if not self.enabled or self._ranges is None:
            return {}
        return {p: r.group_probabilities() for p, r in self._ranges.ranges.items()}

    def weighted_ranges(self):
        """Specific internal-card combinations for the showdown equity API.

        Group summaries alone cannot describe blockers or legal multiway draws.
        Return copies so downstream evaluation cannot mutate the learned state.
        """
        if not self.enabled or self._ranges is None:
            return {}
        return {
            pid: {tuple(sorted(holding)): float(weight)
                  for holding, weight in zip(tracker.holdings, tracker.weights.tolist()) if weight > 0}
            for pid, tracker in self._ranges.ranges.items()
        }

    def _public_board(self, state):
        # Apply new blockers to EVERY opponent, including someone who has not
        # acted this street. Never consume opponents' hidden/revealed hole cards.
        if self._ranges is not None:
            board = tuple(card["label"] for card in state["community_cards"])
            for tracker in self._ranges.ranges.values():
                tracker.set_board(board)

    def _update(self, state):
        if self._hand is not None and state["hand_number"] < self._hand:
            return {}  # Ignore replayed older hands rather than importing future knowledge.
        if self.kpis is not None:
            self.kpis.record(state)
        # Back-to-back identical broadcasts carry no new action (same rule as
        # extract_game_log.iter_unique_states)
        key = (
            state["hand_number"], state["phase"], state["pot"], state["current_turn"],
            repr(state["last_action"]),
            tuple((p["id"], p["bet"], p["stack"]) for p in state["players"]),
        )
        if key == self._last_key:
            return {}
        self._last_key = key
        prev, self._prev = self._prev, state

        if state["hand_number"] != self._hand:
            self._hand, self._seq, self._ranges = state["hand_number"], 0, None
            self._choose_model(state)
        action = state["last_action"] or {}
        if action.get("type") not in ACTIONS or prev is None or prev["hand_number"] != self._hand:
            self._public_board(state)
            return {}
        # Controls/connections can rebroadcast the previous action. That is not
        # a new betting event; use its predecessor's turn where it is available.
        if action == prev["last_action"] or prev.get("current_turn") not in (None, action["player"]):
            self._public_board(state)
            return {}
        seq, self._seq = self._seq, self._seq + 1
        if action["player"] == self.our_id:
            self._public_board(state)
            return {}

        started = time.perf_counter()
        if self._ranges is None:
            ranges = GRUHandRanges if isinstance(self.likelihood, GRUModel) else HandRangeTracker
            self._ranges = ranges(self.likelihood, self._our_cards(prev))
        a = build_action(prev, state, action, seq)
        self._ranges.observe(ActionEvent(
            hand_number=self._hand, seq=seq, street=a["street"], action=a["action"],
            to_call=a["to_call"], pot_before=a["pot_before"], stack_before=a["stack_before"],
            players_left=a["players_left"], big_blind=state["big_blind"],
            board=tuple(a["board"]), player=a["player"],
        ))
        self.last_ms = (time.perf_counter() - started) * 1000
        self.updates += 1
        probs = self._ranges.group_probabilities(a["player"])
        self._log(a, probs)
        # The likelihood above uses the PREVIOUS board. Only after evaluating
        # that action may next-street cards prune ranges for the next decision.
        self._public_board(state)
        return {a["player"]: probs}

    def _our_cards(self, state):
        me = next((p for p in state["players"] if p["id"] == self.our_id), None)
        cards = me["hole_cards"] if me else []
        return tuple(c["label"] for c in cards if c.get("rank") != "?")

    def _log(self, a, probs):
        if not self.log_dir:
            return
        if self.log_path is None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            tag = "" if self.inputs == "base" else f"_{self.inputs}"
            self.log_path = self.log_dir / f"range_shadow{tag}_{datetime.now():%Y%m%d_%H%M%S}.csv"
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(LOG_FIELDS)
        row = [self._hand, a["seq"], a["player"], a["street"], a["action"], f"{self.last_ms:.1f}"]
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow(row + [f"{probs[g]:.4f}" for g in range(1, 11)] + [self.active])


def load_likelihood(path):
    """(likelihood, checkpoint) for any of the four models, told apart by its
    feature spec: a GRUModel for a GRU, else a Bayesian-tracker likelihood."""
    import torch
    features = torch.load(path, weights_only=True)["features"]
    if features.get("arch") == "gru":
        return GRUModel.from_checkpoint(path)
    if "kpis" in features:
        from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.model import (
            KpiModelLikelihood,
        )
        return KpiModelLikelihood.from_checkpoint(path)
    return ModelLikelihood.from_checkpoint(path)


class LiveKpis:
    """
    Running KPIs for the KPI model, from finished hands only. Buffers the
    current hand's broadcasts; when the next hand starts, rebuilds the finished
    hand's actions with extract_game_log (including the inferred hand-ending
    action, as the training player logs do), adds them to each player's
    history, and gives the likelihood every player's KPIs for the new hand.
    """

    def __init__(self, likelihood, window=None):
        from feature.opponent_model.hand_range_inference.neural_network_incl_kpis.kpis import PlayerHistory
        self.likelihood = likelihood
        self.window = window
        self.history = defaultdict(PlayerHistory)
        self._hand = None
        self._states = []

    def record(self, state):
        if state["hand_number"] != self._hand:
            self._finish_hand()
            self._hand, self._states = state["hand_number"], []
            self.likelihood.kpis = {(self._hand, p): h.vector(self.window) for p, h in self.history.items()}
        self._states.append(state)

    def hands(self, player):
        """Finished hands this player has acted in."""
        history = self.history.get(player)
        return len(history.totals) - 1 if history else 0

    def vector(self, player):
        """The KPIs the model sees for this player in the current hand."""
        return self.likelihood.kpis.get((self._hand, player))

    def _finish_hand(self):
        if not self._states:
            return
        try:
            hands = extract_game_log(self._states)
        except Exception as exc:  # a parsing quirk costs one hand of history, never a turn
            print("KPI history skipped a hand:", exc)
            return
        by_player = defaultdict(list)
        for hand in hands:
            for a in hand["actions"]:
                by_player[a["player"]].append((a["street"], a["action"], float(a["amount"] or 0)))
        for player, actions in by_player.items():
            self.history[player].add_hand(actions)
