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
    RANGE_MODEL_PATH   checkpoint to load (default: the trained model in
                       neural_network/checkpoints/)
"""

import csv
import os
import time
from datetime import datetime
from pathlib import Path

from feature.opponent_model.extract_game_log import build_action
from feature.opponent_model.extract_player_stats import ACTIONS
from feature.opponent_model.hand_range_inference.bayesian.tracker import (
    ActionEvent,
    HandRangeTracker,
    ModelLikelihood,
)
from feature.opponent_model.hand_range_inference.neural_network.train import DEFAULT_CHECKPOINT

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_FIELDS = ["hand_number", "seq", "player", "street", "action", "ms"] + [f"g{g}" for g in range(1, 11)]


class LiveRangeTracker:
    def __init__(self, our_id, likelihood=None, checkpoint=None, log_dir=None):
        """
        our_id: our player id (our own actions are not tracked, and our hole
        cards are excluded from every opponent's range). likelihood: an object
        like ModelLikelihood; by default one is loaded from the checkpoint.
        log_dir: where to write the shadow log (None writes nothing).
        """
        self.our_id = our_id
        self.mode = "shadow"
        self.enabled = False
        if likelihood is None:
            path = Path(checkpoint or os.getenv("RANGE_MODEL_PATH") or DEFAULT_CHECKPOINT)
            try:
                likelihood, _ = ModelLikelihood.from_checkpoint(path)
            except Exception as exc:  # no model must never stop the bot from playing
                print(f"Range model disabled, could not load {path}: {exc}")
                return
        self.likelihood = likelihood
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
            return self._update(state)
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
            self._ranges = HandRangeTracker(self.likelihood, self._our_cards(prev))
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
            self.log_path = self.log_dir / f"range_shadow_{datetime.now():%Y%m%d_%H%M%S}.csv"
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(LOG_FIELDS)
        row = [self._hand, a["seq"], a["player"], a["street"], a["action"], f"{self.last_ms:.1f}"]
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow(row + [f"{probs[g]:.4f}" for g in range(1, 11)])
