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


class OpponentTracker:
    """Collects every state broadcast and turns it into per-player stats."""

    def __init__(self):
        self._states = []
        self._cache = ({}, 0)  # (stats, number of states they were built from)

    def record(self, state):
        self._states.append(state)

    def stats(self):
        """{player_id: stats}, rebuilt only when new states have arrived."""
        cached, size = self._cache
        if size != len(self._states):
            try:
                cached = extract_player_stats(self._states)
            except Exception as exc:  # a parsing quirk must never cost us a turn
                print("Opponent model failed:", exc)
            self._cache = (cached, len(self._states))
        return cached

    def save_csv(self, output_dir=None):
        """Write action_log.csv and hand_log.csv for everything recorded so far.

        Defaults to feature/evaluation/output."""
        try:
            if output_dir is None:
                return write_game_log_csv(self._states)
            return write_game_log_csv(self._states, output_dir)
        except Exception as exc:  # logging must never crash the bot
            print("Saving opponent log failed:", exc)
