# simulate.py
"""
Dry run of the live path with no server: feed a recorded raw log through
LiveRangeTracker one state at a time, as the bot would receive them.

    python -m feature.opponent_model.hand_range_inference.deploy.simulate RAW_LOG.csv
        [--our-id csc4444-bot-j] [--checkpoint PATH] [--log-dir DIR]

Checks that the live path sees the same opponent actions as the offline logs
(it cannot see the hand-ending action, which the server never broadcasts) and
reports the time each update takes.
"""

import argparse
from pathlib import Path

from feature.opponent_model.extract_game_log import extract_game_log
from feature.opponent_model.extract_player_stats import load_states
from feature.opponent_model.hand_range_inference.deploy.live import LOG_DIR, LiveRangeTracker


def simulate(raw_path, our_id, checkpoint=None, log_dir=None):
    """(tracker, expected) after replaying the run. expected is the number of
    opponent actions the offline log says the live path should have seen."""
    states = load_states(raw_path)
    tracker = LiveRangeTracker(our_id, checkpoint=checkpoint, log_dir=log_dir)
    if not tracker.enabled:
        raise SystemExit("model failed to load")
    times = []
    for state in (s["payload"] for s in states):
        before = tracker.updates
        tracker.update(state)
        if tracker.updates > before:
            times.append(tracker.last_ms)
    expected = sum(
        1 for h in extract_game_log(states) for a in h["actions"]
        if not a["inferred"] and a["player"] != our_id
    )
    return tracker, expected, times


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_log", type=Path)
    ap.add_argument("--our-id", default="csc4444-bot-j")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = ap.parse_args(argv)

    tracker, expected, times = simulate(args.raw_log, args.our_id, args.checkpoint, args.log_dir)
    print(f"opponent actions tracked live {tracker.updates}, offline log expects {expected}"
          f"  -> {'MATCH' if tracker.updates == expected else 'MISMATCH'}")
    if times:
        print(f"update time ms: mean {sum(times) / len(times):.1f}  max {max(times):.1f}")
    print(f"shadow log: {tracker.log_path}")


if __name__ == "__main__":
    main()
