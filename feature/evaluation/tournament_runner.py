# tournament_runner.py
"""
Automated tournaments on the real poker engine, run in-process.

    python -m feature.evaluation.tournament_runner CONFIG.json [--resume]
        [--num-seeds N] [--hands N] [--experiment-id NAME] [--server-dir PATH]

The server's PokerEngine (app/engine.py) is imported unchanged and driven the
same way app/server.py drives it: each seat gets engine.snapshot(seat), acts
when it is current_turn, and every seat sees the snapshot after every action.
Running in-process (no websocket) is what makes games reproducible and fast:

  * the deck is shuffled by a per-game random.Random(seed) owned by the engine,
    so a seed deals the same cards whatever the strategies do;
  * Python's global `random` (used by the team's equity simulation) is
    re-seeded at the start of every game;
  * each game starts with fresh stacks; with rotate_seats every seating is
    played on every seed.

Results go to results/<experiment_id>/: config.json, games.csv, hands.csv,
decisions.csv, rejections.csv, errors.log and summary_by_strategy.csv /
summary_by_player.csv. Each game is appended as soon as it finishes, so a
crash or Ctrl+C keeps every completed game; --resume skips games already
recorded and replays any game whose rows were only partly written.

The engine is looked for in POKER_SERVER_DIR, then ai-poker-server/, then
ai-poker-server-master/ at the repo root.
"""

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

from feature.evaluation import strategies
from feature.evaluation.collect_statistics import (
    DECISION_FIELDS,
    GAME_FIELDS,
    HAND_FIELDS,
    REJECTION_FIELDS,
    RESULTS_DIR,
    append_rows,
    keep_rows,
    load_csv,
    summarize,
)
from feature.evaluation.experiment_config import ExperimentConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIRS = ("ai-poker-server", "ai-poker-server-master")
MAX_ACTIONS_PER_HAND = 1000  # far above any legal hand; stops a stuck loop


def find_server_dir(server_dir=None):
    candidates = [server_dir, os.getenv("POKER_SERVER_DIR")] + [REPO_ROOT / d for d in SERVER_DIRS]
    for c in candidates:
        if c and (Path(c) / "app" / "engine.py").exists():
            return Path(c)
    raise FileNotFoundError(
        "Poker server not found. Set POKER_SERVER_DIR or pass --server-dir to the folder "
        "containing app/engine.py."
    )


def load_engine(server_dir=None):
    """The server's PokerEngine, with only the deck shuffle made seedable."""
    path = str(find_server_dir(server_dir))
    if path not in sys.path:
        sys.path.insert(0, path)
    from app.engine import Card, PokerEngine, Suit

    class SeededEngine(PokerEngine):
        def __init__(self, *args, deck_seed=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.deck_rng = random.Random(deck_seed)

        def _build_deck(self):
            deck = [Card(rank, suit) for suit in Suit for rank in range(2, 15)]
            self.deck_rng.shuffle(deck)
            return deck

    return SeededEngine


def table_state(engine, player_id, match_total_hands=None):
    """What the server would send this seat. current_bet and minimum_raise are
    added because the newer server broadcasts them and raise_bot relies on
    them; the engine tracks both."""
    state = engine.snapshot(player_id)
    state["current_bet"] = engine.current_bet
    state["minimum_raise"] = engine.minimum_raise
    if match_total_hands is not None:
        state["match_total_hands"] = match_total_hands
    return state


class GameError(Exception):
    pass


FALLBACKS = ("check", "call", "fold")


def _safe_fallback(engine, player_id):
    """Apply the first legal action of check, call, fold and return it."""
    for action in FALLBACKS:
        if engine.place_action(player_id, action, 0)["ok"]:
            return action
    raise GameError(f"{player_id} has no legal action")


def play_game(config, game_id, seed, rotation, engine_cls, on_broadcast=None):
    """Play one game. Returns (hand_rows, decision_rows, rejection_rows).
    Raises on any strategy or engine failure so a broken game is never
    half-recorded. on_broadcast(engine), if given, is called whenever the
    server would broadcast (after each deal and action)."""
    seating = config.seating(rotation)
    group = {pid: seat.group for pid, seat in seating}
    seat_no = {pid: i for i, (pid, _) in enumerate(seating)}

    random.seed(seed)
    engine = engine_cls(config.starting_stack, config.small_blind, config.big_blind, deck_seed=seed)
    bots = {}
    for pid, seat in seating:
        engine.add_player(pid, pid)
        bot = strategies.create(seat.strategy, **seat.params)
        bot.start_game(pid, f"{seed}-{pid}")
        bots[pid] = bot

    def broadcast():
        for pid, bot in bots.items():
            bot.observe(table_state(engine, pid, config.hands_per_game))
        if on_broadcast:
            on_broadcast(engine)

    hand_rows, decision_rows, rejection_rows = [], [], []
    base = {"experiment_id": config.experiment_id, "game_id": game_id}

    for _ in range(config.hands_per_game):
        if not engine.can_start_hand():
            break  # fewer than two players have chips left
        starts = {pid: p.stack for pid, p in engine.players.items()}
        engine.start_hand()
        hand_number = engine.hand_number
        broadcast()

        for _ in range(MAX_ACTIONS_PER_HAND):
            if engine.phase == "SHOWDOWN":
                # The live server waits for its reveal timer; offline play can
                # finalize after broadcast() has exposed the showdown snapshot.
                engine.finalize_showdown()
                broadcast()
            if engine.phase == "WAITING":
                break
            pid = engine.current_turn
            if pid is None:
                raise GameError(f"hand {hand_number}: phase {engine.phase} but nobody to act")
            state = table_state(engine, pid, config.hands_per_game)
            t0 = time.perf_counter()
            action, amount = bots[pid].act(state)
            ms = (time.perf_counter() - t0) * 1000
            result = engine.place_action(pid, action, int(amount or 0))
            valid = result["ok"]
            if not valid:
                rejection_rows.append({
                    **base, "hand_number": hand_number, "player": pid, "strategy": group[pid],
                    "street": state["phase"], "attempted_action": action,
                    "attempted_amount": amount, "reason": result.get("error", ""),
                    "fallback_action": _safe_fallback(engine, pid),
                })
            decision_rows.append({
                **base, "hand_number": hand_number, "player": pid, "strategy": group[pid],
                "street": state["phase"], "action": action, "amount": amount,
                "decision_ms": round(ms, 3), "valid": valid,
            })
            broadcast()
        else:
            raise GameError(f"hand {hand_number} did not finish in {MAX_ACTIONS_PER_HAND} actions")

        payout = engine.last_action or {}
        if payout.get("type") != "payout":
            raise GameError(f"hand {hand_number} ended without a payout: {payout}")
        dealt = [pid for pid, p in engine.players.items() if p.hole_cards]
        contenders = [pid for pid in dealt if not engine.players[pid].folded]
        at_showdown = len(contenders) > 1
        for pid in dealt:
            end = engine.players[pid].stack
            showdown = at_showdown and pid in contenders
            hand_rows.append({
                **base, "seed": seed, "hand_number": hand_number, "player": pid,
                "strategy": group[pid], "seat": seat_no[pid], "start_stack": starts[pid],
                "end_stack": end, "net": end - starts[pid], "big_blind": config.big_blind,
                "won": pid in payout["winners"], "showdown": showdown,
                "showdown_won": showdown and pid in payout["winners"],
                "ended_by": "showdown" if at_showdown else "fold",
            })
        if sum(r["net"] for r in hand_rows if r["hand_number"] == hand_number) != 0:
            raise GameError(f"hand {hand_number}: chips were created or lost")

    return hand_rows, decision_rows, rejection_rows


RESULT_FILES = (("hands.csv", HAND_FIELDS), ("decisions.csv", DECISION_FIELDS),
                ("rejections.csv", REJECTION_FIELDS))


def _repair_for_resume(out, log):
    """Make the results folder consistent before resuming. A game counts as
    done only once its games.csv row says ok (that row is written last), so
    rows of any other game are leftovers of an interrupted write: they are
    removed and the game is played again. Failed games' rows are removed from
    games.csv too (their tracebacks stay in errors.log). Returns the ids of the
    finished games."""
    dropped = keep_rows(out / "games.csv", GAME_FIELDS, lambda r: r["status"] == "ok")
    games = load_csv(out / "games.csv", GAME_FIELDS)
    done = set(games["game_id"]) if not games.empty else set()
    for name, fields in RESULT_FILES:
        dropped += keep_rows(out / name, fields, lambda r: r["game_id"] in done)
    if dropped:
        log(f"Resume: removed {dropped} rows of unfinished or failed games")
    return done


def run_experiment(config, results_dir=RESULTS_DIR, resume=False, server_dir=None, log=print):
    """Play every game of `config`, appending results as each game finishes.
    Returns the experiment's results folder."""
    config.validate(strategies.STRATEGIES)
    out = Path(results_dir) / config.experiment_id
    config_path = out / "config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if not resume:
            raise FileExistsError(f"{out} already has results; use --resume or a new experiment_id")
        if saved != config.to_dict():
            raise ValueError(f"{config_path} differs from this config; use a new experiment_id")
    out.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config.to_dict(), indent=2))

    engine_cls = load_engine(server_dir)
    done = _repair_for_resume(out, log) if resume else set()
    all_games = list(config.games())
    log(f"{config.experiment_id}: {len(all_games)} games of up to {config.hands_per_game} hands"
        + (f", {len(done)} already done" if done else ""))

    for i, (game_id, seed, rotation) in enumerate(all_games, 1):
        if game_id in done:
            continue
        seating = [pid for pid, _ in config.seating(rotation)]
        t0 = time.perf_counter()
        status, error = "ok", ""
        try:
            rows = play_game(config, game_id, seed, rotation, engine_cls)
        except KeyboardInterrupt:
            log("Stopped; completed games are saved. Re-run with --resume to continue.")
            raise
        except Exception as exc:
            rows = ([], [], [])
            status, error = "error", f"{type(exc).__name__}: {exc}"
            with open(out / "errors.log", "a") as f:
                f.write(f"--- {game_id} ---\n{traceback.format_exc()}\n")
        duration = time.perf_counter() - t0
        hands = rows[0]
        # The games.csv row goes last: a game only counts as done once all its rows are on disk.
        for (name, fields), data in zip(RESULT_FILES, rows):
            append_rows(out / name, fields, data)
        append_rows(out / "games.csv", GAME_FIELDS, [{
            "experiment_id": config.experiment_id, "game_id": game_id, "seed": seed,
            "rotation": rotation, "seat_order": " ".join(seating),
            "hands_played": len({h["hand_number"] for h in hands}),
            "status": status, "error": error, "duration_s": round(duration, 2),
        }])
        hands_played = len({h["hand_number"] for h in hands})
        log(f"[{i}/{len(all_games)}] {game_id}: {status} {error}".rstrip()
            + f" ({hands_played} hands, {duration:.1f}s)")

    write_summaries(out)
    log(f"Results written to {out}")
    return out


def write_summaries(out):
    hands = load_csv(out / "hands.csv", HAND_FIELDS)
    decisions = load_csv(out / "decisions.csv", DECISION_FIELDS)
    for by in ("strategy", "player"):
        summarize(hands, decisions, by=by).to_csv(out / f"summary_by_{by}.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run an automated poker tournament.")
    parser.add_argument("config", help="experiment JSON (path, or a name in feature/evaluation/configs)")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted experiment")
    parser.add_argument("--num-seeds", type=int, help="override num_seeds")
    parser.add_argument("--hands", type=int, help="override hands_per_game")
    parser.add_argument("--experiment-id", help="override experiment_id")
    parser.add_argument("--server-dir", help="folder containing app/engine.py")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    config = ExperimentConfig.load(args.config)
    if args.num_seeds:
        config.num_seeds = args.num_seeds
    if args.hands:
        config.hands_per_game = args.hands
    if args.experiment_id:
        config.experiment_id = args.experiment_id
    try:
        run_experiment(config, args.results_dir, args.resume, args.server_dir)
    except KeyboardInterrupt:
        sys.exit(1)


if __name__ == "__main__":
    main()
