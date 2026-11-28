"""Tournament logic on the real server engine.

    python -m unittest feature.evaluation.tests.test_tournament

Needs the poker server folder (ai-poker-server/ or ai-poker-server-master/, or
POKER_SERVER_DIR); the tests are skipped without it.
"""

import json
import tempfile
import unittest
from pathlib import Path

from feature.evaluation import strategies, tournament_runner
from feature.evaluation.check_reproducibility import compare_runs, identical
from feature.evaluation.collect_statistics import REJECTION_FIELDS, load_csv, load_experiment
from feature.evaluation.experiment_config import ExperimentConfig
from feature.evaluation.tournament_runner import find_server_dir, load_engine, run_experiment

try:
    find_server_dir()
    HAVE_SERVER = True
except FileNotFoundError:
    HAVE_SERVER = False


@strategies.register("test_illegal", "Always attempts an illegal raise (test only).")
class Illegal(strategies.Strategy):
    def act(self, state):
        return "raise", 1


@strategies.register("test_crash", "Raises an exception on its first decision (test only).")
class Crash(strategies.Strategy):
    def act(self, state):
        raise RuntimeError("deliberate test failure")


def config(**overrides):
    data = {
        "experiment_id": "t",
        "seats": [{"strategy": "call_station"}, {"strategy": "raise_bot"}, {"strategy": "random"}],
        "num_seeds": 2, "hands_per_game": 15,
    }
    data.update(overrides)
    return ExperimentConfig.from_dict(data)


def quiet(*_):
    pass


@unittest.skipUnless(HAVE_SERVER, "poker server folder not found")
class Tournament(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cfg(self, cfg, **kw):
        return load_experiment(run_experiment(cfg, self.tmp, log=quiet, **kw))

    def test_chips_conserved_and_stacks_chain(self):
        hands, _, games = self.run_cfg(config())
        self.assertTrue((games["status"] == "ok").all())
        self.assertTrue((hands.groupby(["game_id", "hand_number"])["net"].sum() == 0).all())
        h = hands.sort_values(["game_id", "player", "hand_number"])
        nxt = h.groupby(["game_id", "player"])["start_stack"].shift(-1)
        self.assertTrue(((nxt == h["end_stack"]) | nxt.isna()).all())
        first = h.groupby(["game_id", "player"])["start_stack"].first()
        self.assertTrue((first == 1000).all())  # every game starts with fresh stacks

    def test_same_seed_same_results(self):
        a, _, _ = self.run_cfg(config(experiment_id="a"))
        b, _, _ = self.run_cfg(config(experiment_id="b"))
        cols = ["game_id", "hand_number", "player", "net", "showdown", "won"]
        self.assertTrue(a[cols].equals(b[cols]))

    def test_seed_fixes_the_deck(self):
        engine_cls = load_engine()

        def deal(seed):
            e = engine_cls(1000, 10, 20, deck_seed=seed)
            for pid in ("p1", "p2", "p3"):
                e.add_player(pid, pid)
            e.start_hand()
            return [str(c) for p in e.players.values() for c in p.hole_cards]

        self.assertEqual(deal(7), deal(7))
        self.assertNotEqual(deal(7), deal(8))

    def test_rotation_puts_everyone_in_every_seat(self):
        hands, _, games = self.run_cfg(config(num_seeds=1))
        self.assertEqual(len(games), 3)  # one game per seating
        seats = hands.groupby("player")["seat"].unique()
        for player in seats.index:
            self.assertEqual(sorted(seats[player]), [0, 1, 2])

    def test_no_rotation(self):
        _, _, games = self.run_cfg(config(rotate_seats=False))
        self.assertEqual(list(games["game_id"]), ["s1-r0", "s2-r0"])

    def test_illegal_action_falls_back(self):
        cfg = config(seats=[{"strategy": "test_illegal"}, {"strategy": "call_station"}], num_seeds=1)
        hands, decisions, games = self.run_cfg(cfg)
        self.assertTrue((games["status"] == "ok").all())
        bad = decisions[decisions["strategy"] == "test_illegal"]
        self.assertGreater(len(bad), 0)
        self.assertFalse(bad["valid"].any())
        self.assertTrue((hands.groupby(["game_id", "hand_number"])["net"].sum() == 0).all())

        # Each refusal is recorded once, with the engine's reason and the fallback applied
        rej = load_csv(self.tmp / "t" / "rejections.csv", REJECTION_FIELDS)
        self.assertEqual(len(rej), len(bad))
        self.assertTrue((rej["attempted_action"] == "raise").all())
        self.assertTrue((rej["attempted_amount"] == 1).all())
        # Preflop a raise to 1 is below the big blind; later streets start at 0,
        # so it is below the minimum raise instead
        reasons = dict(zip(rej["street"], rej["reason"]))
        self.assertEqual(reasons["PREFLOP"], "Raise target must exceed the current bet")
        self.assertEqual(reasons["FLOP"], "Raise must increase the bet by at least 20")
        # check when there is nothing to call (always after the flop), else call
        self.assertEqual(set(rej.loc[rej["street"] != "PREFLOP", "fallback_action"]), {"check"})
        self.assertEqual(set(rej["fallback_action"]), {"check", "call"})

    def test_short_all_in_rejection_is_recorded(self):
        # raise_bot ignores the "short all-in does not reopen raising" rule; the
        # field config's seeds are known to produce such refusals. Other seats
        # can be refused for other reasons, so only raise_bot's are looked at.
        cfg = config(seats=[{"strategy": "team_bot_no_model"}, {"strategy": "call_station"},
                            {"strategy": "raise_bot"}, {"strategy": "random"}],
                     num_seeds=25, base_seed=1000, hands_per_game=100)
        engine_cls = load_engine()
        from feature.evaluation.tournament_runner import play_game
        found = []
        for game_id, seed, rotation in cfg.games():
            found += [r for r in play_game(cfg, game_id, seed, rotation, engine_cls)[2]
                      if r["strategy"] == "raise_bot"]
            if found:
                break
        self.assertTrue(found, "no rejection found in the field config")
        r = found[0]
        self.assertEqual(r["strategy"], "raise_bot")
        self.assertEqual(r["reason"], "A short all-in did not reopen raising")
        self.assertEqual(r["fallback_action"], "call")

    def test_nothing_written_to_bot_output_dir(self):
        # feature/evaluation/output/ is overwritten by bot_client.py
        output = Path(tournament_runner.__file__).parent / "output"
        listing = lambda: sorted((p, p.stat().st_mtime_ns) for p in output.rglob("*")) if output.exists() else []
        before = listing()
        self.run_cfg(config(seats=[{"strategy": "team_bot"}, {"strategy": "call_station"}], num_seeds=1))
        self.assertEqual(listing(), before)

    def test_log_analyzer_matches_engine_without_showdown_snapshot(self):
        # This engine goes straight to WAITING after the payout (no SHOWDOWN
        # snapshot); analyze_logs must still get nets and showdowns right.
        from feature.evaluation.analyze_logs import rows_from_states
        from feature.evaluation.tournament_runner import play_game
        cfg = config(hands_per_game=40)
        game_id, seed, rotation = next(cfg.games())
        stream = []
        truth, _, _ = play_game(cfg, game_id, seed, rotation, load_engine(),
                                on_broadcast=lambda e: stream.append(e.snapshot()))
        key = lambda rows: sorted((r["hand_number"], r["player"], r["net"], r["showdown"]) for r in rows)
        self.assertTrue(any(r["showdown"] for r in truth))
        self.assertEqual(key(rows_from_states(stream, "t", game_id)), key(truth))

    def test_resume_after_interruption_matches_uninterrupted_run(self):
        full = run_experiment(config(experiment_id="full"), self.tmp, log=quiet)
        real_play = tournament_runner.play_game
        calls = []

        def interrupt_on_fourth(*args):
            calls.append(args[1])
            if len(calls) == 4:
                raise KeyboardInterrupt
            return real_play(*args)

        tournament_runner.play_game = interrupt_on_fourth
        try:
            with self.assertRaises(KeyboardInterrupt):
                run_experiment(config(experiment_id="cut"), self.tmp, log=quiet)
        finally:
            tournament_runner.play_game = real_play
        _, _, games = load_experiment(self.tmp / "cut")
        self.assertEqual(len(games), 3)  # three games finished before the interruption

        run_experiment(config(experiment_id="cut"), self.tmp, resume=True, log=quiet)
        _, _, games = load_experiment(self.tmp / "cut")
        self.assertEqual(games["game_id"].is_unique, True)
        self.assertTrue(identical(compare_runs(full, self.tmp / "cut")))

    def test_resume_drops_partly_written_game(self):
        full = run_experiment(config(experiment_id="full", num_seeds=1), self.tmp, log=quiet)
        cut = self.tmp / "cut"
        run_experiment(config(experiment_id="cut", num_seeds=1), self.tmp, log=quiet)
        # Simulate a crash while the last game was being written: its games.csv
        # row is missing and decisions.csv ends in a cut-off line.
        lines = (cut / "games.csv").read_text().splitlines(keepends=True)
        (cut / "games.csv").write_text("".join(lines[:-1]))
        with open(cut / "decisions.csv", "a") as f:
            f.write("cut,s1-r2,7,rand")
        run_experiment(config(experiment_id="cut", num_seeds=1), self.tmp, resume=True, log=quiet)
        report = compare_runs(full, cut)
        self.assertTrue(identical(report), report)

    def test_failed_games_are_retried_on_resume(self):
        cfg = config(seats=[{"strategy": "test_crash"}, {"strategy": "call_station"}], num_seeds=1)
        self.run_cfg(cfg)
        _, _, games = self.run_cfg(cfg, resume=True)  # still failing: one row per game, not two
        self.assertEqual(list(games["game_id"]), ["s1-r0", "s1-r1"])
        self.assertEqual(list(games["status"]), ["error", "error"])

    def test_two_runs_same_seeds_are_identical(self):
        cfg = dict(seats=[{"strategy": "team_bot"}, {"strategy": "raise_bot"},
                          {"strategy": "random"}], num_seeds=1, hands_per_game=20)
        a = run_experiment(config(experiment_id="a", **cfg), self.tmp, log=quiet)
        b = run_experiment(config(experiment_id="b", **cfg), self.tmp, log=quiet)
        report = compare_runs(a, b)
        self.assertTrue(identical(report), report)
        c = run_experiment(config(experiment_id="c", **dict(cfg, base_seed=2)), self.tmp, log=quiet)
        self.assertFalse(identical(compare_runs(a, c)))  # the checker does see differences

    def test_crashing_strategy_does_not_lose_other_games(self):
        cfg = config(seats=[{"strategy": "test_crash"}, {"strategy": "call_station"}],
                     num_seeds=1, rotate_seats=True)
        hands, _, games = self.run_cfg(cfg)
        self.assertEqual(list(games["status"]), ["error", "error"])
        self.assertIn("deliberate test failure", games["error"].iloc[0])
        self.assertTrue(hands.empty)  # nothing half-recorded
        self.assertIn("deliberate test failure", (self.tmp / "t" / "errors.log").read_text())

    def test_resume_and_overwrite_protection(self):
        cfg = config(num_seeds=1)
        self.run_cfg(cfg)
        with self.assertRaises(FileExistsError):
            self.run_cfg(cfg)
        hands, _, games = self.run_cfg(cfg, resume=True)
        self.assertEqual(len(games), 3)  # nothing replayed
        changed = config(num_seeds=1, hands_per_game=5)
        with self.assertRaises(ValueError):
            self.run_cfg(changed, resume=True)
        saved = json.loads((self.tmp / "t" / "config.json").read_text())
        self.assertEqual(saved["hands_per_game"], 15)

    def test_team_bot_plays_legal_actions(self):
        cfg = config(seats=[{"strategy": "team_bot"}, {"strategy": "team_bot_no_model"},
                            {"strategy": "raise_bot"}], num_seeds=1, hands_per_game=10)
        _, decisions, games = self.run_cfg(cfg)
        self.assertTrue((games["status"] == "ok").all())
        team = decisions[decisions["strategy"].str.startswith("team_bot")]
        self.assertGreater(len(team), 0)
        self.assertTrue(team["valid"].all())
        self.assertTrue(set(team["action"]) <= {"fold", "check", "call"})

    def test_raising_strategies_play_and_raise(self):
        for bot in ("staged_bot", "street_bot"):
            with self.subTest(bot=bot):
                cfg = config(experiment_id=bot, seats=[{"strategy": bot}, {"strategy": f"{bot}_no_model"},
                                                       {"strategy": "call_station"}],
                             num_seeds=1, hands_per_game=30)
                _, decisions, games = self.run_cfg(cfg)
                self.assertTrue((games["status"] == "ok").all())
                mine = decisions[decisions["strategy"].str.startswith(bot)]
                self.assertIn("raise", set(mine["action"]))
                raises = mine[mine["action"] == "raise"]
                self.assertTrue((raises["amount"] > 0).all())

    def test_raising_strategies_are_reproducible(self):
        cfg = dict(seats=[{"strategy": "staged_bot"}, {"strategy": "street_bot"},
                          {"strategy": "raise_bot"}], num_seeds=1, hands_per_game=20)
        a = run_experiment(config(experiment_id="a", **cfg), self.tmp, log=quiet)
        b = run_experiment(config(experiment_id="b", **cfg), self.tmp, log=quiet)
        report = compare_runs(a, b)
        self.assertTrue(identical(report), report)

    def test_every_postflop_evaluation_is_seeded(self):
        # An unseeded evaluation only changes a decision near a threshold, so
        # short reproducibility runs can miss it; check the seeds directly.
        from unittest.mock import patch
        from feature.ai_strategy import strategy
        from feature.evaluate_hand import postflop_evaluator
        poker_ai, _ = strategies._import_team_bot()
        real, seeds = postflop_evaluator.evaluate_postflop, []

        def spy(*args, **kwargs):
            seeds.append(kwargs.get("seed"))
            return real(*args, **kwargs)

        with patch.object(postflop_evaluator, "evaluate_postflop", spy), \
                patch.object(poker_ai, "evaluate_postflop", spy), \
                patch.object(strategy, "evaluate_postflop", spy):
            for bot in ("team_bot", "staged_bot", "street_bot"):
                with self.subTest(bot=bot):
                    seeds.clear()
                    cfg = config(experiment_id=bot, seats=[{"strategy": bot}, {"strategy": "call_station"}],
                                 num_seeds=1, hands_per_game=10, rotate_seats=False)
                    self.run_cfg(cfg)
                    self.assertGreater(len(seeds), 0)
                    self.assertNotIn(None, seeds)

    def test_seeded_postflop_restores_the_evaluator(self):
        poker_ai, _ = strategies._import_team_bot()
        original = poker_ai.evaluate_postflop
        bot = strategies.create("team_bot")
        bot.start_game("p", 1)
        with self.assertRaises(RuntimeError), strategies._seeded_postflop(poker_ai, bot.rng):
            self.assertIsNot(poker_ai.evaluate_postflop, original)
            raise RuntimeError
        self.assertIs(poker_ai.evaluate_postflop, original)


class Config(unittest.TestCase):
    def test_validation(self):
        bad = config(seats=[{"strategy": "nope"}], small_blind=50, big_blind=20)
        with self.assertRaises(ValueError) as ctx:
            bad.validate(strategies.STRATEGIES)
        msg = str(ctx.exception)
        for part in ("two seats", "small_blind", "unknown strategy 'nope'"):
            self.assertIn(part, msg)
        config().validate(strategies.STRATEGIES)

    def test_duplicate_seats_get_unique_ids(self):
        cfg = config(seats=[{"strategy": "call_station"}, {"strategy": "call_station"},
                            {"strategy": "raise_bot", "label": "aggro"}])
        self.assertEqual(cfg.player_ids(), ["call_station", "call_station-2", "aggro"])
        self.assertEqual([s.group for s in cfg.seats], ["call_station", "call_station", "aggro"])

    def test_seating_rotates(self):
        cfg = config()
        self.assertEqual([p for p, _ in cfg.seating(1)], ["raise_bot", "random", "call_station"])
        self.assertEqual(len(list(cfg.games())), 2 * 3)


if __name__ == "__main__":
    unittest.main()
