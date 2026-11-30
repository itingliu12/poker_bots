# raise_bot.py
"""
A test opponent that raises. It joins the table and, on each of its turns,
raises with probability RAISE_CHANCE when a legal raise exists, otherwise
checks or calls. Use it to generate raise data (last_action_target, raise
sizes, aggression stats) for the opponent model.

    python feature/opponent_model/creating_bot/raise_bot.py [PLAYER_ID] [--url ws://127.0.0.1:8000/ws]
        [--raise-chance 0.5] [--seed 1]

Run one or more of these alongside the demo bots. Stop with Ctrl+C.
"""

import argparse
import asyncio
import json
import random

import websockets


def choose_action(state, player_id, raise_chance, rng):
    """Return a legal (action, amount). Raises to the minimum legal target, plus
    a random number of extra big blinds, or all-in if that is all it can do."""
    me = next(p for p in state["players"] if p["id"] == player_id)
    highest = state["current_bet"]
    to_call = highest - me["bet"]
    max_target = me["bet"] + me["stack"]  # raising to this is all-in
    min_target = highest + state["minimum_raise"]

    if max_target > highest and rng.random() < raise_chance:
        if max_target >= min_target:
            extra = rng.randint(0, 3) * state["big_blind"]
            return "raise", min(min_target + extra, max_target)
        # Can only go all-in for less than a full raise, which is still legal
        return "raise", max_target
    return ("call" if to_call > 0 else "check"), 0


async def run_bot(player_id, url, raise_chance, seed):
    rng = random.Random(seed)
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"type": "join", "player_id": player_id, "name": player_id}))
        print(f"{player_id} connected", flush=True)
        pending, last_turn, last_sent = False, None, None
        async for raw in ws:
            message = json.loads(raw)
            if message["type"] == "error":
                print("Server error:", message["message"], flush=True)
                pending = False
            elif message["type"] == "action_result":
                pending = False
                result = message["payload"]
                if not result["ok"]:
                    print("Rejected:", result["error"], flush=True)
                    # Still our turn: fall back once to a safe call/check
                    if last_sent not in ("call", "check"):
                        safe = "call" if last_sent == "raise" else "check"
                        last_sent = safe
                        await ws.send(json.dumps({"type": "action", "action": safe}))
                        pending = True
            elif message["type"] == "state":
                state = message["payload"]
                if pending or state["current_turn"] != player_id:
                    continue
                # Repeated broadcasts are not necessarily new turns
                turn = (state["hand_number"], state["phase"], state["current_bet"],
                        tuple((p["id"], p["bet"], p["folded"], p["all_in"]) for p in state["players"]))
                if turn == last_turn:
                    continue
                action, amount = choose_action(state, player_id, raise_chance, rng)
                last_sent = action
                await ws.send(json.dumps({"type": "action", "action": action, "amount": amount}))
                pending, last_turn = True, turn
                print(f"{player_id}: {action} {amount or ''}".rstrip(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A test opponent that raises.")
    parser.add_argument("player_id", nargs="?", default="raise-bot")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--raise-chance", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    try:
        asyncio.run(run_bot(args.player_id, args.url, args.raise_chance, args.seed))
    except KeyboardInterrupt:
        print("\nBot stopped")
