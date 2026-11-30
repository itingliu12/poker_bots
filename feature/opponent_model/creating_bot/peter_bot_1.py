# peter_bot_1.py
"""
A second bot that plays feature/ai_strategy/j_poker_bot_peter.py, set up like
j_poker_bot/bot_client.py. Run it at the same table as csc4444-bot-j and the
demo bots to give the opponent model another card-dependent player.

    python feature/opponent_model/creating_bot/peter_bot_1.py [PLAYER_ID]

Environment:
    POKER_WS_URL     server (default ws://localhost:8000/ws)
    RANGE_MODEL      off | shadow | on (default on), as in bot_client.py
    RECORD_RAW_LOG   default 0 (off). bot_client.py already records the table,
                     and a second recording of the same game would count every
                     hand twice in player_logs/. Set 1 only when this bot plays
                     without csc4444-bot-j.
    RECORD_HOLE_CARDS default 1 (on): save our own hole cards every hand,
                     folds included, to hole_card_logs/ (record_hole_cards.py)

Stop with Ctrl+C. On exit the game log is written to
feature/evaluation/output/<PLAYER_ID>/, so it does not overwrite bot_client.py's.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import websockets

# Make the repo root importable from any working directory
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from feature.ai_strategy.j_poker_bot_peter import choose_action  # noqa: E402
from feature.opponent_model.record_hole_cards import HoleCardRecorder  # noqa: E402
from j_poker_bot.opponent_model import RAW_LOG_DIR, OpponentTracker, record_raw_log  # noqa: E402

PLAYER_ID = sys.argv[1] if len(sys.argv) > 1 else "peter-bot-1"
PLAYER_NAME = PLAYER_ID.replace("-", " ").title()

SERVER_URL = os.getenv("POKER_WS_URL", "ws://localhost:8000/ws")

RECORD_RAW_LOG = os.getenv("RECORD_RAW_LOG", "0") != "0"

# Save our own hole cards every hand (folds included) to hole_card_logs/
RECORD_HOLE_CARDS = os.getenv("RECORD_HOLE_CARDS", "1") != "0"

RANGE_MODEL = os.getenv("RANGE_MODEL", "on").lower()

OUTPUT_DIR = ROOT / "feature" / "evaluation" / "output" / PLAYER_ID


async def record_raw_log_quietly():
    """Save the server's broadcasts to raw_logs/ while the bot runs. A recording
    problem must never stop the bot from playing."""
    try:
        await record_raw_log(SERVER_URL, False, RAW_LOG_DIR)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        print("Raw log recording stopped:", exc)


async def run_bot():

    print(f"Connecting to {SERVER_URL} as {PLAYER_ID}")

    tracker = OpponentTracker(PLAYER_ID, range_mode=RANGE_MODEL)
    print("Opponent model:", RANGE_MODEL, "(unavailable; uniform fallback)" if RANGE_MODEL != "off" and tracker.ranges is None else "")
    last_decision = None
    last_sent = None
    recorder = asyncio.create_task(record_raw_log_quietly()) if RECORD_RAW_LOG else None
    cards = HoleCardRecorder(PLAYER_ID) if RECORD_HOLE_CARDS else None

    try:
        async with websockets.connect(SERVER_URL) as ws:
            # Join the poker table
            join_message = {"type": "join", "name": PLAYER_NAME, "player_id": PLAYER_ID}

            await ws.send(json.dumps(join_message))

            print(f"{PLAYER_NAME} connected")

            while True:
                raw_message = await ws.recv()
                message = json.loads(raw_message)
                message_type = message.get("type")

                if message_type == "state":
                    state = message["payload"]
                    tracker.record(state)
                    if cards:
                        cards.record(state)

                    # Only act when it is our turn
                    if state.get("current_turn") != PLAYER_ID:
                        continue

                    # Repeated server snapshots must not produce duplicate bets.
                    # This key uses only public betting state, never hidden cards.
                    decision = (
                        state["hand_number"], state["phase"], state["current_turn"],
                        state["current_bet"], state["pot"],
                        tuple((p["id"], p["bet"], p["stack"], p["folded"])
                              for p in state["players"]),
                    )
                    if decision == last_decision:
                        continue
                    last_decision = decision
                    # j_poker_bot_peter reads OpponentTracker.stats(), with
                    # range_margin added when RANGE_MODEL=on
                    action, amount = choose_action(state, PLAYER_ID, tracker.historical_stats())

                    action_message = {"type": "action", "action": action}
                    if action == "raise":
                        action_message["amount"] = amount

                    await ws.send(json.dumps(action_message))
                    last_sent = action

                    print(f"Sent action: {action}" + (f" {amount}" if amount else ""))

                elif message_type == "action_result":
                    result = message["payload"]
                    if not result.get("ok"):
                        print("Action rejected:", result)
                        # Still our turn: fall back once to a safe call/check
                        # rather than wait out the timeout, which folds us
                        if last_sent not in ("call", "check"):
                            last_sent = "call" if last_sent == "raise" else "check"
                            await ws.send(json.dumps({"type": "action", "action": last_sent}))
                            print("Fallback action:", last_sent)

                elif message_type == "error":
                    print("Server error:", message.get("message"))
    finally:
        # Runs on disconnect, errors and Ctrl+C so the log is never lost
        paths = tracker.save_csv(OUTPUT_DIR)
        if paths:
            print("Opponent log saved:", *paths)
        if recorder:
            recorder.cancel()
            await asyncio.gather(recorder, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        print("Bot stopped")
