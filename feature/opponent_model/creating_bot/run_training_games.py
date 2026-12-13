# run_training_games.py
"""
Play long training runs for the opponent model: our bots and the four style
bots at one table, recorded to raw_logs/ for the usual pipeline.

    .venv/bin/python feature/opponent_model/creating_bot/run_training_games.py
        [--runs 4] [--hands 1000] [--port 8765]

Seats: Lao of Probabilities (j_poker_bot/bot_client.py, the strategy.py bot),
peter-bot-1, lag-bot-1, tag-bot-1, loose-passive-bot-1, tight-passive-bot-1.

The server plays matches of max_hands hands (config.toml, 100 by default).
When one finishes, the runner sends restart_match: every bot keeps its seat
and its socket, stacks are reset, and the server's hand_number starts again
at 1. The bots and the raw log keep one continuous hand count across the
restart (extract_game_log.HandNumbering), so a bot's history and KPIs carry
on. Within a match the server has no rebuys: a busted player sits out until
the match restarts.
So a run is played as segments. Each segment starts a private server on
--port (not the docker one on 8000), seats all six bots with fresh stacks, and
deals hands one at a time. A busted bot sits out (the server has no rebuys);
the segment ends when fewer than MIN_PLAYERS bots have chips before the
match is over, or the run has its hands. Every
segment is its own raw log (hand numbers restart with the server), and
segments are spaced apart in time so the bots' hole_card_logs/ rows can only
match their own segment (record_hole_cards.MATCH_MARGIN).

The runner is the only recorder: bot_client.py runs with RECORD_RAW_LOG=0.
raw_logs/training_runs.csv lists which raw logs belong to which run. Process
output goes to creating_bot/run_logs/. Stop with Ctrl+C; finished segments
are kept.
"""

import argparse
import asyncio
import csv
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from feature.opponent_model.record_hole_cards import MATCH_MARGIN  # noqa: E402
from feature.opponent_model.record_raw_log import FIELDS, RAW_LOG_DIR, message_to_row  # noqa: E402

HERE = Path(__file__).resolve().parent
SERVER_DIR = ROOT / "ai-poker-server"
RUN_LOG_DIR = HERE / "run_logs"
MANIFEST = RAW_LOG_DIR / "training_runs.csv"
MANIFEST_FIELDS = ["run", "segment", "raw_log", "hands", "ended_by", "started_at"]

# (player id, script, working directory, extra environment). Our bots read the
# server from POKER_WS_URL; the style bots take the id and --url on the command line.
OUR_BOTS = [
    ("Lao of Probabilities", "j_poker_bot/bot_client.py", ROOT / "j_poker_bot", {"RECORD_RAW_LOG": "0"}),
    ("peter-bot-1", "feature/opponent_model/creating_bot/peter_bot_1.py", ROOT, {}),
]
STYLE_BOTS = [
    ("lag-bot-1", "feature/opponent_model/creating_bot/lag_bot.py"),
    ("tag-bot-1", "feature/opponent_model/creating_bot/tag_bot.py"),
    ("loose-passive-bot-1", "feature/opponent_model/creating_bot/loose_passive_bot.py"),
    ("tight-passive-bot-1", "feature/opponent_model/creating_bot/tight_passive_bot.py"),
]
PLAYERS = [b[0] for b in OUR_BOTS + STYLE_BOTS]

JOIN_TIMEOUT = 90  # seconds for every bot to join (bot_client loads the range model)
STALL_SECONDS = 60  # no broadcast for this long ends the segment
MIN_PLAYERS = 4  # a segment ends when fewer bots than this still have chips
SEGMENT_GAP = MATCH_MARGIN.total_seconds() * 2  # keeps hole card time windows apart


def start_process(command, cwd, env, log_path):
    log = open(log_path, "a")
    return subprocess.Popen(command, cwd=cwd, env={**os.environ, **env},
                            stdout=log, stderr=subprocess.STDOUT)


def stop_process(proc, timeout=15):
    """Ctrl+C first, so bots run their exit code (bot_client saves its log)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        proc.terminate()                 # Windows subprocesses can't receive SIGINT
    else:
        proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def wait_for_server(port, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return True
        except Exception:
            time.sleep(0.3)
    return False


async def observe_and_deal(url, players, hands, raw_path):
    """
    Record every broadcast and deal hands one at a time until `hands` are
    played or fewer than MIN_PLAYERS have chips. Returns (hands completed,
    how it ended).
    Like feature/evaluation/live_runner.observe_and_deal.
    """
    completed, started, joined_by = 0, None, time.time() + JOIN_TIMEOUT
    restarting, matches = False, 1
    with open(raw_path, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        async with websockets.connect(url, max_size=None) as ws:
            await ws.send(json.dumps({"type": "observe"}))
            await ws.send(json.dumps({"type": "set_speed", "action_delay": 0, "showdown_reveal": 0.2}))
            while completed < hands:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=STALL_SECONDS)
                except asyncio.TimeoutError:
                    return completed, "stalled"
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
                    if completed % 50 == 0:
                        print(f"    {completed} hands", flush=True)
                if restarting:
                    if s.get("match_complete"):
                        continue  # wait for the new match's first broadcast
                    restarting, matches = False, matches + 1
                    print(f"    match {matches} starts after {completed} hands", flush=True)
                if started is None and s["phase"] == "WAITING" and completed < hands and s.get("match_complete"):
                    # hand limit reached: same seats, fresh stacks, hand_number restarts at 1
                    restarting = True
                    await ws.send(json.dumps({"type": "restart_match"}))
                    continue
                seated = {p["id"] for p in s["players"] if p.get("connected", True) and p["stack"] > 0}
                if started is None and s["phase"] == "WAITING" and completed < hands:
                    if not completed and not set(players) <= seated:
                        if time.time() > joined_by:
                            return completed, "join timeout: " + " ".join(sorted(set(players) - seated))
                        continue  # still waiting for everyone to join
                    if len(set(players) & seated) < MIN_PLAYERS:
                        return completed, "busted: " + " ".join(sorted(set(players) - seated))
                    started = s["hand_number"] + 1
                    await ws.send(json.dumps({"type": "start_hand"}))
    return completed, "hands reached"


def play_segment(run, segment, hands_left, port, seed):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    RAW_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_prefix = RUN_LOG_DIR / f"run{run}_seg{segment}_{stamp}"
    url = f"ws://127.0.0.1:{port}/ws"

    server = start_process([sys.executable, "-m", "uvicorn", "app.server:app", "--host", "127.0.0.1",
                            "--port", str(port)], SERVER_DIR, {}, f"{log_prefix}_server.log")
    bots = []
    try:
        if not wait_for_server(port):
            raise RuntimeError(f"server did not start; see {log_prefix}_server.log")
        for pid, script, cwd, env in OUR_BOTS:
            bots.append(start_process([sys.executable, str(ROOT / script)], cwd,
                                      {**env, "POKER_WS_URL": url}, f"{log_prefix}_{pid}.log"))
        for i, (pid, script) in enumerate(STYLE_BOTS):
            bots.append(start_process([sys.executable, str(ROOT / script), pid, "--url", url, "--seed", str(seed + i)],
                                      ROOT, {}, f"{log_prefix}_{pid}.log"))
        raw_path = RAW_LOG_DIR / f"raw_log_{stamp}.csv"
        completed, ended_by = asyncio.run(observe_and_deal(url, PLAYERS, hands_left, raw_path))
    finally:
        for proc in bots:
            stop_process(proc)
        stop_process(server)

    if completed == 0:
        raw_path.unlink(missing_ok=True)
    else:
        new = not MANIFEST.exists()
        with open(MANIFEST, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            if new:
                writer.writeheader()
            writer.writerow({"run": run, "segment": segment, "raw_log": raw_path.name,
                             "hands": completed, "ended_by": ended_by, "started_at": stamp})
    return completed, ended_by, raw_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--hands", type=int, default=1000, help="hands per run")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)

    seed = int(time.time())
    for run in range(1, args.runs + 1):
        played, segment = 0, 0
        print(f"run {run}: {args.hands} hands", flush=True)
        while played < args.hands:
            segment += 1
            seed += len(STYLE_BOTS)
            completed, ended_by, raw_path = play_segment(run, segment, args.hands - played, args.port, seed)
            played += completed
            print(f"  segment {segment}: {completed} hands ({ended_by}) -> {raw_path.name if completed else 'nothing saved'}"
                  f"  [run total {played}]", flush=True)
            if completed == 0:
                raise SystemExit(f"segment played no hands ({ended_by}); see {RUN_LOG_DIR}")
            time.sleep(SEGMENT_GAP)
        print(f"run {run} done: {played} hands in {segment} segments", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped; finished segments are listed in", MANIFEST)
