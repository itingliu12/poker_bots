# bot_client.py

import asyncio
import json
import os
import sys
from pathlib import Path
import websockets

# Package imports support offline tests; script imports keep the terminal command.
if __package__:
    from .opponent_model import RAW_LOG_DIR, OpponentTracker, record_raw_log
else:
    from opponent_model import RAW_LOG_DIR, OpponentTracker, record_raw_log

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Apply leak guards around the staged policy.
from feature.ai_strategy.leak_guard import make_decision, reset_player


PLAYER_ID = "Lao of Probabilities"
PLAYER_NAME = "Lao of Probabilities"

# Live server: ws://18.220.254.140:8000/ws (set POKER_WS_URL to use it)
SERVER_URL = os.getenv("POKER_WS_URL", "ws://localhost:8000/ws")

# Set RECORD_RAW_LOG=0 to run the bot without saving the server's broadcasts
RECORD_RAW_LOG = os.getenv("RECORD_RAW_LOG", "1") != "0"

# Use main's opponent model during normal play. Shadow records predictions
# without using them for decisions; off explicitly selects uniform ranges.
RANGE_MODEL = os.getenv("RANGE_MODEL", "on").lower()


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

    print(f"Connecting to {SERVER_URL}")

    reset_player(PLAYER_ID)
    tracker = OpponentTracker(PLAYER_ID, range_mode=RANGE_MODEL)
    print(
        "Opponent model:",
        RANGE_MODEL,
        "(unavailable; uniform fallback)"
        if RANGE_MODEL != "off" and tracker.ranges is None
        else "",
    )
    last_decision = None
    recorder = asyncio.create_task(record_raw_log_quietly()) if RECORD_RAW_LOG else None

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

                    # Only act when it is our turn
                    if state.get("current_turn") != PLAYER_ID:
                        continue

                    # Repeated server snapshots must not produce duplicate bets.
                    # This key uses only public betting state, never hidden cards.
                    decision = (
                        state["hand_number"],
                        state["phase"],
                        state["current_turn"],
                        state["current_bet"],
                        state["pot"],
                        tuple(
                            (p["id"], p["bet"], p["stack"], p["folded"])
                            for p in state["players"]
                        ),
                    )
                    if decision == last_decision:
                        continue
                    last_decision = decision
                    policy_decision = make_decision(
                        state,
                        PLAYER_ID,
                        tracker.historical_stats(),
                        opponent_ranges=tracker.equity_ranges(),
                    )
                    print(
                        "Policy decision:",
                        json.dumps(policy_decision.to_payload(), sort_keys=True),
                    )

                    action_message = {
                        "type": "action",
                        "action": policy_decision.action,
                        "amount": policy_decision.raise_target,
                    }

                    await ws.send(json.dumps(action_message))

                    print(
                        f"Sent action: {policy_decision.action}"
                        + (
                            f" {policy_decision.raise_target}"
                            if policy_decision.raise_target
                            else ""
                        )
                    )

                elif message_type == "action_result":
                    result = message["payload"]
                    if not result.get("ok"):
                        print("Action rejected:", result)

                elif message_type == "error":
                    print("Server error:", message.get("message"))
    finally:
        # Runs on disconnect, errors and Ctrl+C so the log is never lost
        paths = tracker.save_csv()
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
