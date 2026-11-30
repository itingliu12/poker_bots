# record_hole_cards.py
"""
Save a bot's own hole cards every hand, folded hands included, as a CSV in
hole_card_logs/.

record_raw_log.py watches as an observer, and the server shows an observer
hole cards only at showdown, so a hand that ends in a fold has no cards in the
raw log. Each bot does see its own two cards on every hand. A bot that keeps a
HoleCardRecorder writes them down:

    cards = HoleCardRecorder("tag-bot-1")
    cards.record(state)            # on every state message; never raises

extract_player_stats.py then reads them back with load_hole_cards, so the
player_logs/ rows of that bot carry hole cards on every action, including its
folds. A row is matched to a raw log by hand number and by time: only rows
written while that raw log was recording are used.
"""

import csv
from datetime import datetime, timedelta
from pathlib import Path

from feature.opponent_model.extract_game_log import HandNumbering

HOLE_CARD_DIR = Path(__file__).resolve().parent / "hole_card_logs"

FIELDS = ["received_at", "hand_number", "player", "hole_cards"]

MATCH_MARGIN = timedelta(seconds=1)  # bot and observer get each broadcast within milliseconds of each other


class HoleCardRecorder:
    def __init__(self, player_id, directory=HOLE_CARD_DIR):
        self.player_id = player_id
        self.directory = Path(directory)
        self.path = None
        self._last_hand = None
        # the same continuous numbering extract_game_log gives the raw log, so
        # rows still match their hands after a match restart
        self.numbering = HandNumbering()

    def record(self, state):
        """Write this bot's hole cards the first time they appear in a hand."""
        try:
            self._record(state)
        except Exception as exc:  # logging must never cost the bot a turn
            print("Hole card recording failed:", exc)

    def _record(self, state):
        hand = self.numbering.number(state["hand_number"])
        if hand == self._last_hand:
            return
        me = next((p for p in state["players"] if p["id"] == self.player_id), None)
        cards = me["hole_cards"] if me else []
        if len(cards) != 2 or any(c.get("rank") in (None, "?") for c in cards):
            return
        if self.path is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.path = self.directory / f"hole_cards_{datetime.now():%Y%m%d_%H%M%S}_{self.player_id}.csv"
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(FIELDS)
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([
                datetime.now().isoformat(timespec="milliseconds"), hand, self.player_id,
                " ".join(c["label"] for c in cards),
            ])
        self._last_hand = hand


def _raw_log_span(raw_path):
    """(first, last) received_at of a raw log, or None if it has no rows."""
    with open(raw_path, newline="") as f:
        stamps = [row["received_at"] for row in csv.DictReader(f) if row["received_at"]]
    if not stamps:
        return None
    return datetime.fromisoformat(stamps[0]), datetime.fromisoformat(stamps[-1])


def load_hole_cards(raw_path, directory=HOLE_CARD_DIR):
    """
    {(hand_number, player): [card labels]} from every hole_card_logs/ CSV row
    written while raw_path was recording. Empty if there are none.
    """
    directory = Path(directory)
    span = _raw_log_span(raw_path)
    if span is None or not directory.exists():
        return {}
    start, end = span[0] - MATCH_MARGIN, span[1] + MATCH_MARGIN
    cards = {}
    for path in sorted(directory.glob("hole_cards_*.csv")):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if start <= datetime.fromisoformat(row["received_at"]) <= end:
                    cards.setdefault((int(row["hand_number"]), row["player"]), row["hole_cards"].split())
    return cards
