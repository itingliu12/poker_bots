"""Offline end-to-end validation against the adjacent server's rules engine.

No sockets or existing gameplay logs are used. Exported validation logs go to a
temporary directory. Win rate versus these scripted opponents is descriptive,
not evidence of a stronger competitive bot. Run from the repository root:
  .venv/bin/python scripts/benchmark_hand_evaluation.py --hands 50 --players 3
"""
import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from j_poker_bot.opponent_model import OpponentTracker
from j_poker_bot import poker_ai


def benchmark(hands, players, seed, server_repo, range_mode="off"):
    # Load a real package namespace so engine-relative imports (such as .pots)
    # resolve. Isolate each selected server from any app module already imported.
    server_repo = Path(server_repo).resolve()
    package_name = "benchmark_server_" + hashlib.sha256(str(server_repo).encode()).hexdigest()[:12]
    package_spec = importlib.util.spec_from_file_location(
        package_name, server_repo / "app/__init__.py",
        submodule_search_locations=[str(server_repo / "app")],
    )
    package = importlib.util.module_from_spec(package_spec)
    sys.modules[package_name] = package
    package_spec.loader.exec_module(package)
    spec = importlib.util.spec_from_file_location(
        package_name + ".engine", server_repo / "app/engine.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    rng = random.Random(seed)
    # Explicitly select main's model mode; validation must not create live logs.
    tracker = OpponentTracker("hero", range_mode=range_mode, log_ranges=False)
    if range_mode != "off" and tracker.ranges is None:
        raise RuntimeError("Requested opponent model could not load")
    timings, observations, streets = [], [], {}
    failures = updates = 0
    actual_net = {}
    original_evaluate = poker_ai.evaluate_postflop

    def seeded_evaluate(*args, **kwargs):
        return original_evaluate(*args, **kwargs, seed=seed + len(timings))

    poker_ai.evaluate_postflop = seeded_evaluate
    try:
        for number in range(hands):
            # Independent fresh stacks avoid early elimination truncating the
            # workload. Hand numbers and tracker history persist for profiling.
            engine = module.PokerEngine()
            engine.hand_number = number
            engine.dealer_index = number % players - 1
            for player in range(players):
                identity = "hero" if player == 0 else f"opponent-{player}"
                engine.add_player(identity, identity)
            def deck():
                result = [module.Card(rank, suit) for suit in module.Suit for rank in range(2, 15)]
                rng.shuffle(result)
                return result
            engine._build_deck = deck
            engine.start_hand()
            raised = set()
            while engine.phase not in ("WAITING", "SHOWDOWN"):
                state = engine.snapshot("hero")
                output = io.StringIO()
                started = perf_counter()
                before = tracker.ranges.updates if tracker.ranges else 0
                with redirect_stdout(output):
                    tracker.record(state)
                observations.append(perf_counter() - started)
                updates += max(0, tracker.ranges.updates - before) if tracker.ranges else 0
                actor = engine.current_turn
                amount = 0
                if actor == "hero":
                    with redirect_stdout(output):
                        action = poker_ai.choose_action(state, "hero", tracker.historical_stats(),
                                                       opponent_ranges=tracker.equity_ranges())
                    elapsed = perf_counter() - started
                    timings.append(elapsed)
                    streets.setdefault(state["phase"], []).append(elapsed)
                else:
                    player = engine.players[actor]
                    action = "call" if player.bet < engine.current_bet else "check"
                    if (engine.phase not in raised and rng.random() < .15
                            and any(pid != actor and engine._can_act(pid) for pid in engine.player_order)):
                        target = engine.current_bet + engine.minimum_raise
                        if target <= player.bet + player.stack:
                            action, amount = "raise", target
                            raised.add(engine.phase)
                if any(text in output.getvalue() for text in ("unavailable", "Range tracking failed")):
                    failures += 1
                result = engine.place_action(actor, action, amount)
                if not result["ok"]:
                    raise AssertionError(result)
            tracker.record(engine.snapshot("hero"))
            if engine.phase == "SHOWDOWN":
                engine.finalize_showdown()
                tracker.record(engine.snapshot("hero"))
            actual_net[number + 1] = engine.players["hero"].stack - 1000
    finally:
        poker_ai.evaluate_postflop = original_evaluate

    # Verify the actual CSV schema before deriving run outcomes from its rows.
    # Compare exported net chips with the rules engine's ground truth per hand.
    with tempfile.TemporaryDirectory() as directory:
        action_path, hand_path = tracker.save_csv(directory)
        with action_path.open() as source:
            reader = csv.DictReader(source)
            action_columns = reader.fieldnames
            action_rows = list(reader)
        with hand_path.open() as source:
            reader = csv.DictReader(source)
            hand_columns = reader.fieldnames
            hero_rows = [row for row in reader if row["player"] == "hero"]
    if len(hero_rows) != hands:
        raise AssertionError("Missing hero hand rows")
    for row in hero_rows:
        if int(row["net"]) != actual_net[int(row["hand_number"])]:
            raise AssertionError(("CSV net does not match engine", row))
    ordered = sorted(timings)
    return {
        "hands": hands, "players": players, "seed": seed,
        "range_mode": range_mode, "opponent_model": "main neural/Bayesian model" if range_mode != "off" else "uniform ranges",
        "server_engine_sha256": hashlib.sha256((server_repo / "app/engine.py").read_bytes()).hexdigest(),
        "hero_decisions": len(timings), "range_updates": updates,
        "rejected_actions": 0, "evaluation_or_model_fallbacks": failures,
        "max_decision_seconds": max(timings),
        "p95_decision_seconds": ordered[int(.95 * (len(ordered) - 1))],
        "mean_decision_seconds": sum(timings) / len(timings),
        "max_observation_seconds": max(observations),
        "street_decisions": {street: len(values) for street, values in streets.items()},
        "log_rows": {"actions": len(action_rows), "hero_hands": len(hero_rows)},
        "csv_net_matches_engine": True,
        "scripted_opponent_hand_win_rate": sum(row["won"] == "True" for row in hero_rows) / hands,
        "hero_net_chips": sum(int(row["net"]) for row in hero_rows),
        "action_columns": action_columns, "hand_columns": hand_columns,
        "limitation": "Limited-data learned ranges or uniform baseline against scripted opponents; no competitive-strength claim. Fresh stacks each hand.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=50)
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    default_server = ROOT / "ai-poker-server"
    if not (default_server / "app/engine.py").exists():
        default_server = ROOT.parent / "ai-poker-server"
    parser.add_argument("--server-repo", type=Path, default=default_server)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--range-mode", choices=("off", "shadow", "on"), default="off")
    args = parser.parse_args()
    if args.hands < 1 or not 2 <= args.players <= 10:
        parser.error("Use at least one hand and 2–10 players")
    result = benchmark(args.hands, args.players, args.seed, args.server_repo, args.range_mode)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered)
