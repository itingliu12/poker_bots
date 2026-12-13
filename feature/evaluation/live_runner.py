# live_runner.py
"""
Play a session on the running poker server over websockets, then record it in
the same format as the in-process tournaments.

    python -m feature.evaluation.live_runner CONFIG.json [--hands N]
        [--url ws://localhost:8000/ws] [--external PLAYER_ID ...]

Start the server first (see run_poker_simulation.txt). This runner:
  1. connects as an observer (like the instructor browser) and records every
     broadcast to results/<experiment_id>/raw_logs/, in record_raw_log's format;
  2. connects one websocket client per seat in the config, each driven by the
     strategy registry (strategies.py), timing every decision;
  3. starts hands one at a time as the observer, waiting for each payout,
     until the configured number of hands is played;
  4. turns the raw log into hands.csv rows with analyze_logs and appends the
     decisions and a games.csv row.

--external lists player ids of bots you start yourself (e.g. the real
j_poker_bot/bot_client.py, which joins as "Lao of Probabilities"); the runner waits for
them to join and records their results, but cannot time their decisions.

Limits of live play: the server shuffles with its own unseeded random, so
sessions are not reproducible, and a player id keeps its stack for as long as
the server runs (restart the server between sessions for fresh stacks).
Configs are reused from the tournaments; seeds and rotation are ignored.
"""

import argparse
import asyncio
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import websockets

from feature.evaluation import strategies
from feature.evaluation.analyze_logs import rows_from_states
from feature.evaluation.collect_statistics import (
    DECISION_FIELDS,
    GAME_FIELDS,
    HAND_FIELDS,
    REJECTION_FIELDS,
    RESULTS_DIR,
    append_rows,
)
from feature.evaluation.experiment_config import ExperimentConfig
from feature.opponent_model.record_raw_log import FIELDS as RAW_FIELDS
from feature.opponent_model.record_raw_log import load_raw_log, message_to_row

STALL_SECONDS = 60  # no broadcast for this long ends the session as an error


def with_betting_fields(state):
    """Older server builds do not broadcast current_bet / minimum_raise, which
    raise_bot needs. current_bet is the highest bet on the table; when the
    minimum raise is unknown, the big blind is used (the engine's floor)."""
    if "current_bet" not in state:
        state = {**state, "current_bet": max((p["bet"] for p in state["players"]), default=0)}
    if "minimum_raise" not in state:
        state = {**state, "minimum_raise": state["big_blind"]}
    return state


def turn_key(state):
    """Identifies one decision point; the server can repeat a broadcast."""
    return (state["hand_number"], state["phase"], state["pot"], state["current_turn"],
            tuple((p["id"], p["bet"], p["folded"]) for p in state["players"]))


async def play_seat(url, player_id, strategy, group, decisions, rejections, stop):
    """One websocket bot driven by a registry strategy. A rejected action is
    recorded in `rejections` and replaced by check, else call, else fold;
    the row's fallback_action is the one the server finally accepted."""
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"type": "join", "player_id": player_id, "name": player_id}))
        last_turn, pending, fallback, mine, rejected, sent = None, False, [], None, None, None
        while not stop.is_set():
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1)
            except asyncio.TimeoutError:
                continue
            msg = json.loads(raw)
            if msg["type"] == "action_result":
                pending = False
                result = msg["payload"]
                if result.get("ok"):
                    if rejected is not None:
                        rejected["fallback_action"] = sent
                        rejected = None
                    continue
                if rejected is None:  # the strategy's own action was refused
                    mine["valid"] = False
                    rejected = {
                        "hand_number": mine["hand_number"], "player": player_id,
                        "strategy": group, "street": mine["street"],
                        "attempted_action": mine["action"], "attempted_amount": mine["amount"],
                        "reason": result.get("error", ""), "fallback_action": "",
                    }
                    rejections.append(rejected)
                if fallback:
                    sent = fallback.pop(0)
                    await ws.send(json.dumps({"type": "action", "action": sent}))
                    pending = True
                continue
            if msg["type"] != "state":
                continue
            state = with_betting_fields(msg["payload"])
            strategy.observe(state)
            if pending or state.get("current_turn") != player_id or turn_key(state) == last_turn:
                continue
            last_turn = turn_key(state)
            t0 = time.perf_counter()
            action, amount = strategy.act(state)
            ms = (time.perf_counter() - t0) * 1000
            mine = {
                "hand_number": state["hand_number"], "player": player_id, "strategy": group,
                "street": state["phase"], "action": action, "amount": amount,
                "decision_ms": round(ms, 3), "valid": True,
            }
            decisions.append(mine)
            fallback, rejected = ["check", "call", "fold"], None
            await ws.send(json.dumps({"type": "action", "action": action, "amount": int(amount or 0)}))
            pending = True


async def observe_and_deal(url, players, hands, raw_path, stop):
    """Record every broadcast and start hands one at a time. Returns the
    number of hands completed."""
    completed, started = 0, None
    with open(raw_path, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=RAW_FIELDS)
        writer.writeheader()
        async with websockets.connect(url) as ws:
            await ws.send(json.dumps({"type": "observe"}))
            while completed < hands:
                raw = await asyncio.wait_for(ws.recv(), timeout=STALL_SECONDS)
                msg = json.loads(raw)
                writer.writerow(message_to_row(msg, datetime.now().isoformat(timespec="milliseconds")))
                out.flush()
                if msg["type"] != "state":
                    continue
                s = msg["payload"]
                action = s.get("last_action") or {}
                if started is not None and s["hand_number"] == started and \
                        action.get("type") == "payout" and s["phase"] == "WAITING":
                    completed += 1
                    started = None
                seated = {p["id"] for p in s["players"] if p.get("connected", True) and p["stack"] > 0}
                if started is None and completed < hands and s["phase"] == "WAITING":
                    if not set(players) <= seated:
                        if completed:  # someone busted or left: the session is over
                            break
                        continue  # still waiting for everyone to join
                    if s.get("can_start", True):
                        started = s["hand_number"] + 1
                        await ws.send(json.dumps({"type": "start_hand"}))
    stop.set()
    return completed


async def run_session(config, url, external, out):
    game_id = datetime.now().strftime("live_%Y%m%d_%H%M%S")
    raw_dir = out / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"raw_log_{game_id}.csv"

    seats = list(zip(config.player_ids(), config.seats))
    players = [pid for pid, _ in seats] + list(external)
    decisions, rejections, stop = [], [], asyncio.Event()
    clients = []
    for pid, seat in seats:
        bot = strategies.create(seat.strategy, **seat.params)
        bot.start_game(pid, pid)
        clients.append(asyncio.create_task(
            play_seat(url, pid, bot, seat.group, decisions, rejections, stop)))

    t0 = time.perf_counter()
    status, error, completed = "ok", "", 0
    try:
        completed = await observe_and_deal(url, players, config.hands_per_game, raw_path, stop)
    except Exception as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
    finally:
        stop.set()
        results = await asyncio.gather(*clients, return_exceptions=True)
    for r in results:
        if isinstance(r, Exception) and status == "ok":
            status, error = "error", f"seat client: {type(r).__name__}: {r}"

    rows = rows_from_states(load_raw_log(raw_path), config.experiment_id, game_id)
    groups = dict(zip(config.player_ids(), (s.group for s in config.seats)))
    for r in rows:
        r["strategy"] = groups.get(r["player"], r["strategy"])
    base = {"experiment_id": config.experiment_id, "game_id": game_id}
    append_rows(out / "hands.csv", HAND_FIELDS, rows)
    append_rows(out / "decisions.csv", DECISION_FIELDS, [{**base, **d} for d in decisions])
    append_rows(out / "rejections.csv", REJECTION_FIELDS, [{**base, **r} for r in rejections])
    append_rows(out / "games.csv", GAME_FIELDS, [{
        **base, "seed": "", "rotation": "", "seat_order": " ".join(players),
        "hands_played": len({r["hand_number"] for r in rows}), "status": status,
        "error": error, "duration_s": round(time.perf_counter() - t0, 2),
    }])
    print(f"{game_id}: {status} {error} ({completed} hands); raw log {raw_path}".replace("  ", " "))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Play a recorded session on the live server.")
    parser.add_argument("config", help="experiment JSON (seats and hands_per_game are used)")
    parser.add_argument("--url", default="ws://localhost:8000/ws")
    parser.add_argument("--hands", type=int, help="override hands_per_game")
    parser.add_argument("--experiment-id", help="default: <config experiment_id>_live")
    parser.add_argument("--external", nargs="*", default=[], help="ids of bots you start yourself")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    config = ExperimentConfig.load(args.config)
    config.experiment_id = args.experiment_id or f"{config.experiment_id}_live"
    if args.hands:
        config.hands_per_game = args.hands
    config.validate(strategies.STRATEGIES)
    out = Path(args.results_dir) / config.experiment_id
    out.mkdir(parents=True, exist_ok=True)
    # Not config.json: that name marks seeded in-process tournaments for report.py
    (out / "live_config.json").write_text(json.dumps(config.to_dict(), indent=2))
    asyncio.run(run_session(config, args.url, args.external, out))


if __name__ == "__main__":
    main()
