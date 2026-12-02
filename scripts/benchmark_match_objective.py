"""Compare deadline-aware and ordinary policy on paired offline 100-hand games.

No live actions or gameplay logs are used. Scripted-opponent results are smoke
checks, not evidence that a policy is optimal against the competition field.
"""
from collections import Counter
from contextlib import redirect_stdout
import argparse
import io
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feature.ai_strategy import strategy
from feature.evaluation.experiment_config import ExperimentConfig
from feature.evaluation.tournament_runner import load_engine, play_game


def benchmark(num_seeds=4, base_seed=6001, samples=500):
    engine_class = load_engine()
    results = []
    for horizon in (None, 100):
        mode = "baseline" if horizon is None else "match_first"
        config = ExperimentConfig.from_dict({
            "experiment_id": mode,
            "seats": [
                {"strategy": "staged_bot", "label": "hero",
                 "params": {"match_hands": horizon, "samples": samples}},
                {"strategy": "call_station"},
                {"strategy": "raise_bot", "params": {"raise_chance": .5}},
                {"strategy": "random"},
            ],
            "num_seeds": num_seeds, "base_seed": base_seed,
            "hands_per_game": 100, "rotate_seats": True,
        })
        for game_id, seed, rotation in config.games():
            reasons = Counter()
            original = strategy.make_decision

            def record(*args, **kwargs):
                decision = original(*args, **kwargs)
                reasons[decision.reason_code] += 1
                return decision

            started = perf_counter()
            # Capture library startup chatter but show one progress line per game.
            with patch.object(strategy, "make_decision", record), redirect_stdout(io.StringIO()):
                hands, decisions, rejections = play_game(config, game_id, seed, rotation, engine_class)
            final = {row["player"]: row["end_stack"] for row in hands}
            best = max(final.values())
            leaders = [pid for pid, stack in final.items() if stack == best]
            results.append({
                "mode": mode, "game_id": game_id, "seed": seed, "rotation": rotation,
                "final_stacks": final,
                "sole_first": leaders == ["hero"],
                "first_share": 1 / len(leaders) if "hero" in leaders else 0,
                "hands": len({row["hand_number"] for row in hands}),
                "hero_invalid_actions": sum(row["player"] == "hero" for row in rejections),
                "reason_counts": dict(reasons),
                "duration_seconds": round(perf_counter() - started, 3),
            })
            assert sum(final.values()) == 4000, "Chip conservation failed"
            assert results[-1]["hero_invalid_actions"] == 0, "Policy emitted an illegal action"
            print(f"{mode} {game_id}: {final['hero']} chips; first={results[-1]['sole_first']}", flush=True)
    summaries = {}
    for mode in ("baseline", "match_first"):
        rows = [row for row in results if row["mode"] == mode]
        totals = Counter()
        for row in rows:
            totals.update(row["reason_counts"])
        summaries[mode] = {
            "games": len(rows),
            "sole_first_rate": sum(row["sole_first"] for row in rows) / len(rows),
            "shared_first_rate": sum(row["first_share"] for row in rows) / len(rows),
            "average_final_chips": sum(row["final_stacks"]["hero"] for row in rows) / len(rows),
            "hero_invalid_actions": sum(row["hero_invalid_actions"] for row in rows),
            "reason_counts": dict(totals),
        }
    return {
        "description": "Paired fixed-blind 100-hand smoke comparison; no parameter tuning",
        "num_seeds": num_seeds, "base_seed": base_seed, "rotations": 4, "samples": samples,
        "range_model": "off; historical opponent statistics enabled",
        "caveat": "Small scripted field; outcomes do not establish general competitive improvement.",
        "summaries": summaries, "games": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/match_objective_100.json")
    args = parser.parse_args()
    if args.seeds < 1 or args.samples < 1:
        parser.error("--seeds and --samples must be positive")
    report = benchmark(args.seeds, samples=args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summaries"], indent=2))
    print(f"Report written to {args.output}")
