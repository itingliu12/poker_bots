# opponent_model.py

import sys
from pathlib import Path

# The feature package lives at the repo root, one level above this folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from feature.opponent_model.extract_game_log import (  # noqa: E402
    extract_actions,
    extract_actions_by_player,
    extract_game_log,
    extract_showdowns,
    iter_unique_states,
)
from feature.opponent_model.extract_player_stats import (  # noqa: E402
    extract_player_stats,
    stats_from_hands,
)
from feature.opponent_model.record_raw_log import (  # noqa: E402
    RAW_LOG_DIR,
    load_raw_log,
    record as record_raw_log,
)
from feature.opponent_model.write_game_log_csv import (  # noqa: E402
    write_game_log_csv,
)

# Range model (feature/opponent_model/hand_range_inference/deploy). Imported
# defensively: without torch or a checkpoint the bot just plays without it.
try:
    from feature.opponent_model.hand_range_inference.deploy.live import (  # noqa: E402
        LiveRangeTracker,
    )
except Exception as exc:
    LiveRangeTracker = None
    print("Range model unavailable:", exc)

# Strategy from the range model. RANGE_MODEL=on lets it move the call margin;
# "shadow" only records the ranges and "off" (default) does neither.
# These constants are a first guess, not tuned on data.
STRONG_GROUPS = 3  # starting-hand groups 1..3 count as a strong holding
RANGE_NEUTRAL = 0.18  # P(strong) that changes nothing (about the prior)
RANGE_SLOPE = 0.4  # margin added per unit of P(strong) above neutral
RANGE_MARGIN_MIN, RANGE_MARGIN_MAX = -0.05, 0.10


def range_margin(group_probs):
    """
    Extra equity required to call a bettor, from the 10 starting-hand group
    probabilities of their range. A range that has become mostly strong hands
    raises the bar (they probably have it); one that is still mostly weak hands
    lowers it a little. poker_ai.choose_action adds this to the call margin.
    """
    strong = sum(group_probs[g] for g in range(1, STRONG_GROUPS + 1))
    margin = (strong - RANGE_NEUTRAL) * RANGE_SLOPE
    return max(RANGE_MARGIN_MIN, min(RANGE_MARGIN_MAX, margin))


class OpponentTracker:
    """Collects every state broadcast and turns it into per-player stats, and
    (when RANGE_MODEL is on or shadow) tracks each opponent's hand range."""

    def __init__(self, player_id=None):
        self._states = []
        self._cache = ({}, 0)  # (stats, number of states they were built from)
        self.ranges = None
        if player_id and LiveRangeTracker is not None:
            try:
                self.ranges = LiveRangeTracker.from_env(player_id)
            except Exception as exc:
                print("Range model failed to start:", exc)

    def record(self, state):
        self._states.append(state)
        if self.ranges:
            self.ranges.update(state)  # never raises

    def stats(self):
        """{player_id: stats}, rebuilt only when new states have arrived."""
        cached, size = self._cache
        if size != len(self._states):
            try:
                cached = extract_player_stats(self._states)
            except Exception as exc:  # a parsing quirk must never cost us a turn
                print("Opponent model failed:", exc)
            self._cache = (cached, len(self._states))
        return self._with_range_margins(cached)

    def _with_range_margins(self, stats):
        """Add range_margin to the stats of opponents who have acted this hand,
        only when RANGE_MODEL=on."""
        if not self.ranges or self.ranges.mode != "on":
            return stats
        probs = self.ranges.probabilities()
        return {
            pid: {**s, "range_margin": range_margin(probs[pid])} if pid in probs else s
            for pid, s in stats.items()
        }

    def save_csv(self, output_dir=None):
        """Write action_log.csv and hand_log.csv for everything recorded so far.

        Defaults to feature/evaluation/output."""
        try:
            if output_dir is None:
                return write_game_log_csv(self._states)
            return write_game_log_csv(self._states, output_dir)
        except Exception as exc:  # logging must never crash the bot
            print("Saving opponent log failed:", exc)
