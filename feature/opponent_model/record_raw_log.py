# record_raw_log.py
"""
Save everything the poker server broadcasts to an observer, as a CSV in
raw_logs/. It only watches: it never takes a seat and needs no server changes.

    python record_raw_log.py [--url ws://127.0.0.1:8000/ws] [--start]

--start also sends the instructor "resume" (the Start button). Stop with
Ctrl+C. Each row is one broadcast message. The readable columns are a summary;
the `message` column holds the full original JSON, so load_raw_log can hand the
states straight to extract_game_log. Observers never see hole cards before
showdown.
"""

import argparse
import asyncio
import csv
import json
from datetime import datetime
from pathlib import Path

import websockets

RAW_LOG_DIR = Path(__file__).resolve().parent / "raw_logs"

FIELDS = [
    "received_at", "type", "hand_number", "phase", "pot", "current_turn", "dealer",
    "small_blind_player", "big_blind_player",
    "last_action", "last_action_player", "last_action_amount", "last_action_target",
    "timeout", "community_cards", "players", "message",
]


def _players_summary(players):
    """Every field of every player, e.g.
    id=demo-bot-2 | name=Demo Bot 2 | stack=1000 | bet=0 | folded=False |
    all_in=False | hole_cards=  (players separated by ' ; ')."""
    parts = []
    for p in players:
        cards = " ".join(c["label"] for c in p["hole_cards"])
        parts.append(
            f"id={p['id']} | name={p['name']} | stack={p['stack']} | bet={p['bet']} | "
            f"folded={p['folded']} | all_in={p['all_in']} | "
            f"hole_cards={cards}"
        )
    return " ; ".join(parts)


def message_to_row(message, received_at=None):
    """Flatten one server message into a CSV row (full JSON kept in `message`)."""
    row = dict.fromkeys(FIELDS, "")
    row["received_at"] = received_at or message.get("received_at", "")
    row["type"] = message.get("type", "")
    message = {k: v for k, v in message.items() if k != "received_at"}
    row["message"] = json.dumps(message)
    if message.get("type") == "state":
        s = message["payload"]
        action = s.get("last_action") or {}
        row.update(
            hand_number=s["hand_number"], phase=s["phase"], pot=s["pot"],
            current_turn=s["current_turn"] or "", dealer=s["dealer"] or "",
            small_blind_player=s.get("small_blind_player") or "",
            big_blind_player=s.get("big_blind_player") or "",
            last_action=action.get("type", ""),
            last_action_player=action.get("player", ""),
            last_action_amount=action.get("amount", ""),
            last_action_target=action.get("target", ""),
            timeout=(action.get("timeout") or {}).get("action", ""),
            community_cards=" ".join(c["label"] for c in s["community_cards"]),
            players=_players_summary(s["players"]),
        )
        if action.get("type") == "payout":
            row["last_action_player"] = " ".join(action["winners"])
            row["last_action_amount"] = action["pot"]
    return row


def load_raw_log(path):
    """Read a recorded CSV back as a list of state messages."""
    with open(path, newline="") as f:
        messages = (json.loads(row["message"]) for row in csv.DictReader(f))
        return [m for m in messages if m.get("type") == "state"]


def rebuild_csv(csv_path):
    """Rewrite a recording so the readable columns match the current format.
    Everything is rebuilt from the `message` column, so nothing is lost."""
    with open(csv_path, newline="") as f:
        old = list(csv.DictReader(f))
    with open(csv_path, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for row in old:
            writer.writerow(message_to_row(json.loads(row["message"]), row["received_at"]))


def jsonl_to_csv(jsonl_path, csv_path):
    """Convert an older .jsonl recording to the CSV format."""
    with open(jsonl_path) as src, open(csv_path, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for line in src:
            writer.writerow(message_to_row(json.loads(line)))


async def record(url, start, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"raw_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    count = 0
    with open(path, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        out.flush()
        print(f"Recording {url} to {path}", flush=True)
        try:
            async with websockets.connect(url) as ws:
                await ws.send(json.dumps({"type": "observe"}))
                if start:
                    await ws.send(json.dumps({"type": "resume"}))
                async for raw in ws:
                    stamp = datetime.now().isoformat(timespec="milliseconds")
                    writer.writerow(message_to_row(json.loads(raw), stamp))
                    out.flush()
                    count += 1
        finally:
            print(f"Saved {count} messages to {path}", flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record the poker server's broadcasts.")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--start", action="store_true", help="also press Start for the table")
    parser.add_argument("--dir", default=str(RAW_LOG_DIR), help="output folder")
    args = parser.parse_args()
    try:
        asyncio.run(record(args.url, args.start, args.dir))
    except KeyboardInterrupt:
        pass
