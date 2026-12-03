# tests/test_leak_guard.py — run from repo root: python -m unittest tests.test_leak_guard -v
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from feature.ai_strategy import leak_guard as lg
from feature.ai_strategy import strategy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ai-poker-server"))
from app.engine import PokerEngine  # noqa: E402

H = [{"rank": "?", "suit": "?", "label": "??"}] * 2
R = {"A": 14, "K": 13, "Q": 12, "J": 11, "T": 10}
S = {"s": "spades", "h": "hearts", "d": "diamonds", "c": "clubs"}
def C(*labels):
    return [{"rank": R.get(l[0], int(l[0]) if l[0].isdigit() else 0), "suit": S[l[1]], "label": l} for l in labels]

LAG = {"hands_dealt": 30, "vpip": 0.6, "pfr": 0.45, "fold_rate": 0.3, "aggression_factor": 3.0}
TP = {"hands_dealt": 30, "vpip": 0.1, "pfr": 0.07, "fold_rate": 0.7, "aggression_factor": 1.0}


def state(hero_cards, board=(), *, players, dealer, sb, bb, current_bet, pot, min_raise=20, hand=7):
    ps = [{"id": pid, "name": pid, "stack": stack, "bet": bet, "folded": folded, "all_in": False,
           "connected": True, "hole_cards": hero_cards if pid == "hero" else H} for pid, bet, stack, folded in players]
    return {"phase": "PREFLOP" if not board else {3: "FLOP", 4: "TURN", 5: "RIVER"}[len(board)],
            "pot": pot, "community_cards": list(board), "players": ps, "current_turn": "hero", "dealer": dealer,
            "small_blind_player": sb, "big_blind_player": bb, "hand_number": hand, "last_action": None,
            "small_blind": 10, "big_blind": 20, "current_bet": current_bet, "minimum_raise": min_raise}


def decide(st, stats=None):
    with redirect_stdout(io.StringIO()):
        return lg.make_decision(st, "hero", stats or {}, seed=42).as_tuple()


def base(st, stats=None):
    with redirect_stdout(io.StringIO()):
        return strategy.make_decision(st, "hero", stats or {}, seed=42).as_tuple()


class NoLimp(unittest.TestCase):
    """Hero on the button, blinds posted, unraised: base limps with many hands."""
    def btn(self, cards):
        return state(cards, players=[("hero", 0, 1000, False), ("a", 10, 990, False), ("b", 20, 980, False)],
                     dealer="hero", sb="a", bb="b", current_bet=20, pot=30)

    def test_base_never_opens_and_guard_opens_instead(self):
        st = self.btn(C("Kh", "Jd"))                         # KJo: top ~20%, inside BTN gate
        self.assertIn(base(st)[0], ("call", "fold"))         # the leak: base limps or folds, never opens
        self.assertEqual(decide(st), ("raise", 60))          # guard: open 3 BB

    def test_junk_folds_instead_of_limping(self):
        st = self.btn(C("9h", "4d"))
        if base(st)[0] == "call":
            self.assertEqual(decide(st), ("fold", 0))

    def test_adds_one_bb_per_limper(self):
        st = state(C("Kh", "Jd"), players=[("hero", 0, 1000, False), ("l", 20, 980, False), ("a", 10, 990, False), ("b", 20, 980, False)],
                   dealer="hero", sb="a", bb="b", current_bet=20, pot=50)
        self.assertEqual(decide(st), ("raise", 80))

    def test_bb_free_check_untouched(self):
        st = state(C("9h", "4d"), players=[("hero", 20, 980, False), ("a", 20, 980, False), ("b", 10, 990, True)],
                   dealer="a", sb="b", bb="hero", current_bet=20, pot=50)
        self.assertEqual(decide(st)[0], "check")

    def test_early_position_gate_is_tighter(self):
        st = state(C("Kh", "Jd"), players=[("hero", 0, 1000, False), ("x", 0, 1000, False), ("y", 0, 1000, False),
                                           ("btn", 0, 1000, False), ("a", 10, 990, False), ("b", 20, 980, False)],
                   dealer="btn", sb="a", bb="b", current_bet=20, pot=30)
        self.assertEqual(lg._position(st, "hero"), "EP")
        self.assertEqual(decide(st), ("fold", 0))            # KJo not inside EP 12%


class DefendBlinds(unittest.TestCase):
    def bb_vs_open(self, cards, raise_to=60, raiser_stats=None):
        st = state(cards, players=[("hero", 20, 980, False), ("r", raise_to, 1000 - raise_to, False), ("a", 10, 990, True)],
                   dealer="r", sb="a", bb="hero", current_bet=raise_to, pot=raise_to + 30)
        return st, {"r": raiser_stats or LAG}

    def test_playable_hand_defends(self):
        st, stats = self.bb_vs_open(C("Jh", "Td"))          # JTo: top ~30%, inside BB 40%
        self.assertEqual(decide(st, stats), ("call", 0))

    def test_base_calls_junk_vs_lag_and_guard_folds(self):
        st, stats = self.bb_vs_open(C("8h", "3d"))
        self.assertEqual(base(st, stats)[0], "call")         # the leak: margin -> 1% vs a LAG
        self.assertEqual(decide(st, stats), ("fold", 0))

    def test_vs_tight_raiser_playable_hand_defends(self):
        st, stats = self.bb_vs_open(C("Jh", "Td"), raiser_stats=TP)
        self.assertEqual(decide(st, stats), ("call", 0))

    def test_big_raise_left_to_base(self):
        st, stats = self.bb_vs_open(C("Jh", "Td"), raise_to=200)
        self.assertEqual(decide(st, stats), base(st, stats))

    def test_sb_gate_tighter_than_bb(self):
        st = state(C("Jh", "Td"), players=[("hero", 10, 990, False), ("r", 60, 940, False), ("b", 20, 980, True)],
                   dealer="r", sb="hero", bb="b", current_bet=60, pot=90)
        self.assertEqual(decide(st, {"r": LAG})[0], "fold")  # JTo outside SB 25%


class ContinueCheck(unittest.TestCase):
    def facing(self, cards, board, bet=60, pot=120, stats=None):
        st = state(cards, board, players=[("hero", 0, 900, False), ("a", bet, 900 - bet, False), ("b", 0, 1000, True)],
                   dealer="a", sb="a", bb="hero", current_bet=bet, pot=pot + bet)
        return st, stats or {"a": LAG}

    def test_base_calls_with_air_and_guard_folds(self):
        st, stats = self.facing(C("Qh", "8d"), C("Kc", "7s", "2d"))      # queen-high, no draw
        if base(st, stats)[0] == "call":
            self.assertEqual(decide(st, stats), ("fold", 0))

    def test_top_pair_continues(self):
        st, stats = self.facing(C("Kh", "8d"), C("Kc", "7s", "2d"))
        self.assertEqual(decide(st, stats)[0], base(st, stats)[0])
        self.assertIn(decide(st, stats)[0], ("call", "raise"))

    def test_flush_draw_continues(self):
        st, stats = self.facing(C("Ah", "5h"), C("Kh", "7h", "2d"))
        self.assertGreaterEqual(lg.draw_outs(lg.Ctx(st, "hero", stats)), 9)
        self.assertIn(decide(st, stats)[0], ("call", "raise"))

    def test_bottom_pair_vs_lag_is_not_decent(self):
        st, stats = self.facing(C("2h", "5d"), C("Kc", "9s", "2d"))
        ctx = lg.Ctx(st, "hero", stats)
        self.assertFalse(lg.pair_is_decent(ctx))

    def test_river_untouched(self):
        st, stats = self.facing(C("Qh", "8d"), C("Kc", "7s", "2d", "4c", "9h"))
        self.assertEqual(decide(st, stats), base(st, stats))


class ThreeBet(unittest.TestCase):
    def setUp(self):
        lg._MEMORY.clear()

    def bb_vs_open(self, cards, raiser_stats, raise_to=60, callers=0):
        players = [("hero", 20, 980, False), ("r", raise_to, 1000 - raise_to, False), ("a", 10, 990, True)]
        for i in range(callers):
            players.append((f"c{i}", raise_to, 1000 - raise_to, False))
        st = state(cards, players=players, dealer="r", sb="a", bb="hero", current_bet=raise_to,
                   pot=raise_to * (1 + callers) + 30)
        return st, {"r": raiser_stats}

    def test_3bets_premium_vs_tight_at_150_percent(self):
        st, stats = self.bb_vs_open(C("Ad", "Kc"), TP)
        self.assertEqual(decide(st, stats), ("raise", 150))          # 60 + 1.5*60 (premium)

    def test_non_premium_vs_unknown_raiser_at_125_percent(self):
        unknown = {"hands_dealt": 3, "vpip": 0.3, "pfr": 0.2, "fold_rate": 0.4, "aggression_factor": 1.0}
        st, stats = self.bb_vs_open(C("Jd", "Jc"), unknown)         # JJ: in unknown range, not premium
        self.assertEqual(decide(st, stats), ("raise", 135))          # 60 + 1.25*60

    def test_wider_vs_loose_raiser(self):
        st, stats = self.bb_vs_open(C("Ah", "Jh"), LAG)               # AJs: in loose range only
        self.assertEqual(decide(st, stats), ("raise", 150))          # loose raiser -> 1.5
        lg._MEMORY.clear()                                           # new hand
        st, stats = self.bb_vs_open(C("Ah", "Jh"), TP)
        self.assertEqual(decide(st, stats)[0], "call")               # defend range, not 3-bet range

    def test_squeeze_adds_one_bb_per_extra_player(self):
        st, stats = self.bb_vs_open(C("Kd", "Kc"), LAG, callers=2)
        self.assertEqual(decide(st, stats), ("raise", 150 + 40))     # 60+1.5*60 + 2 others x 20

    def test_no_3bet_in_3bet_pot_or_vs_shove(self):
        st, stats = self.bb_vs_open(C("Ad", "Kc"), LAG, raise_to=200)   # 10 BB open: guard steps aside
        self.assertEqual(decide(st, stats), base(st, stats))

    def test_4bet_defense(self):
        # we 3-bet earlier this hand (memory), now facing a 4-bet: continue QQ+/AK only
        st, stats = self.bb_vs_open(C("Ah", "Jh"), LAG, raise_to=540)
        lg.Ctx(st, "hero", stats).mem.update(raised_pre=True, three_bet_to=180)
        self.assertEqual(decide(st, stats), ("fold", 0))
        st, stats = self.bb_vs_open(C("Ah", "Ad"), LAG, raise_to=540)
        lg.Ctx(st, "hero", stats).mem.update(raised_pre=True, three_bet_to=180)
        self.assertEqual(decide(st, stats), ("call", 0))

    def test_engine_accepts_3bet(self):
        g = PokerEngine(1000, 10, 20)
        for pid in ("a", "b", "hero"): g.add_player(pid, pid)
        g.start_hand(); g.place_action("a", "raise", 60); g.place_action("b", "fold")
        snap = g.snapshot("hero"); next(p for p in snap["players"] if p["id"] == "hero")["hole_cards"] = C("Kd", "Kc")
        d = decide(snap, {"a": LAG})
        self.assertEqual(d, ("raise", 150)); self.assertTrue(g.place_action("hero", "raise", d[1])["ok"])


class RaiseHistory(unittest.TestCase):
    def setUp(self):
        lg.reset_player("hero")

    def test_opening_raise_does_not_activate_four_bet_defense(self):
        opening = NoLimp().btn(C("Kh", "Jd"))
        self.assertEqual(decide(opening, {"a": LAG}), ("raise", 60))
        self.assertTrue(lg._MEMORY["hero"]["raised_pre"])
        self.assertIsNone(lg._MEMORY["hero"]["three_bet_to"])
        response = state(
            C("Kh", "Jd"),
            players=[("hero", 60, 940, False), ("a", 140, 860, False), ("b", 20, 980, True)],
            dealer="hero", sb="a", bb="b", current_bet=140, pot=220,
        )
        # The base policy handles three-bet pots. The restricted FOUR_BET_CALL
        # range must not override it merely because hero previously opened.
        self.assertEqual(base(response, {"a": LAG})[0], "call")
        self.assertEqual(decide(response, {"a": LAG}), base(response, {"a": LAG}))

    def test_hero_contribution_prevents_reclassifying_a_reraise_as_an_open(self):
        st = state(
            C("Ah", "Jh"),
            players=[("hero", 60, 940, False), ("a", 90, 910, False), ("b", 20, 980, True)],
            dealer="hero", sb="a", bb="b", current_bet=90, pot=170,
        )
        ctx = lg.Ctx(st, "hero", {"a": LAG})
        self.assertFalse(lg.single_raise_spot(ctx))
        self.assertEqual(lg.guard_three_bet(ctx, ("call", 0)), ("call", 0))

    def test_actual_three_bet_target_is_recorded_and_reset_next_hand(self):
        st, stats = ThreeBet().bb_vs_open(C("Ah", "Jh"), LAG)
        self.assertEqual(decide(st, stats), ("raise", 150))
        self.assertEqual(lg._MEMORY["hero"]["three_bet_to"], 150)
        reraised = state(
            C("Ah", "Jh"),
            players=[("hero", 150, 850, False), ("r", 400, 600, False), ("a", 10, 990, True)],
            dealer="r", sb="a", bb="hero", current_bet=400, pot=560,
        )
        self.assertEqual(decide(reraised, stats), ("fold", 0))
        reraised["hand_number"] += 1
        ctx = lg.Ctx(reraised, "hero", stats)
        self.assertFalse(ctx.mem["raised_pre"])
        self.assertIsNone(ctx.mem["three_bet_to"])


class ShoveCap(unittest.TestCase):
    def test_caps_all_in_on_paired_flushy_board_without_nuts(self):
        # Trips on 7s3s7c4s: base (equity >= .85 vs random) shoves; guard caps to pot
        st = state(C("7h", "Ad"), C("7s", "3s", "7c", "4s"), players=[("hero", 0, 2800, False), ("a", 0, 2800, False)],
                   dealer="a", sb="a", bb="hero", current_bet=0, pot=160)
        b = base(st)
        if b[0] == "raise" and b[1] == 2800:
            d = decide(st)
            self.assertEqual(d[0], "raise"); self.assertLess(d[1], 2800)

    def test_full_house_still_shoves(self):
        st = state(C("7h", "4d"), C("7s", "3s", "7c", "4s"), players=[("hero", 0, 2800, False), ("a", 0, 2800, False)],
                   dealer="a", sb="a", bb="hero", current_bet=0, pot=160)
        self.assertEqual(decide(st), base(st))

    def test_dry_board_untouched(self):
        st = state(C("Ah", "Ad"), C("Kc", "7s", "2d"), players=[("hero", 0, 900, False), ("a", 0, 900, False)],
                   dealer="a", sb="a", bb="hero", current_bet=0, pot=120)
        self.assertEqual(decide(st), base(st))


class SafetyAndEngine(unittest.TestCase):
    def test_guard_exception_falls_back_to_base(self):
        st = state(C("Kh", "Jd"), players=[("hero", 0, 1000, False), ("a", 10, 990, False), ("b", 20, 980, False)],
                   dealer="hero", sb="a", bb="b", current_bet=20, pot=30)
        with patch.object(lg, "guard_open_or_fold", side_effect=RuntimeError("boom")):
            self.assertEqual(decide(st), base(st))

    def test_engine_accepts_open_and_defense(self):
        g = PokerEngine(1000, 10, 20)
        for pid in ("hero", "a", "b"): g.add_player(pid, pid)
        g.start_hand()                                   # hero = BTN acts first
        snap = g.snapshot("hero"); snap["players"][0]["hole_cards"] = C("Ah", "Qd")
        d = decide(snap, {"a": TP, "b": TP})
        self.assertEqual(d[0], "raise"); self.assertTrue(g.place_action("hero", "raise", d[1])["ok"])
        # BB defense: new game, a opens, b folds, hero in BB
        lg._MEMORY.clear()                               # separate game, same hand_number 1
        g2 = PokerEngine(1000, 10, 20)
        for pid in ("a", "b", "hero"): g2.add_player(pid, pid)
        g2.start_hand(); g2.place_action("a", "raise", 60); g2.place_action("b", "fold")
        snap = g2.snapshot("hero"); next(p for p in snap["players"] if p["id"] == "hero")["hole_cards"] = C("Jh", "Td")
        d = decide(snap, {"a": LAG})
        self.assertEqual(d, ("call", 0)); self.assertTrue(g2.place_action("hero", "call")["ok"])


class StructuredIntegration(unittest.TestCase):
    def setUp(self):
        lg.reset_player("hero")

    def test_override_retains_evaluation_and_explains_changed_action(self):
        st = NoLimp().btn(C("Kh", "Jd"))
        original = strategy.make_decision(st, "hero", seed=42)
        result = lg.make_decision(st, "hero", seed=42)
        self.assertIsInstance(result, strategy.Decision)
        self.assertEqual(result.as_tuple(), ("raise", 60))
        self.assertEqual(result.evaluation, original.evaluation)
        self.assertEqual(result.reason_code, "leak_guard_override")
        self.assertEqual(result.diagnostics["leak_guard"]["base_reason_code"], original.reason_code)
        self.assertTrue(result.diagnostics["position_modeled"])

    def test_match_decisions_bypass_guards(self):
        from test_match_objective import final_table, weights
        cases = [
            (final_table(hero_stack=2200, leader_stack=1300, hand_number=95), weights(4, 1)),
            (final_table(), weights(4, 1)),
            (final_table(hero_stack=500, leader_stack=600), weights(1, 3)),
        ]
        for st, ranges in cases:
            with self.subTest(stacks=[p["stack"] for p in st["players"]]):
                original = strategy.make_decision(st, "hero", opponent_ranges=ranges, seed=42)
                with patch.object(lg.Ctx, "__init__", side_effect=AssertionError("must bypass")) as context:
                    result = lg.make_decision(st, "hero", opponent_ranges=ranges, seed=42)
                context.assert_not_called()
                self.assertEqual(result, original)

    def test_evaluation_failure_cannot_be_overridden(self):
        st = NoLimp().btn(C("Kh", "Jd"))
        with patch.object(strategy, "evaluate_preflop_data", side_effect=ValueError("invalid table")), \
                patch.object(lg, "guard_open_or_fold") as guard:
            result = lg.make_decision(st, "hero")
        guard.assert_not_called()
        self.assertEqual(result.reason_code, "evaluation_error")
        self.assertEqual(result.action, "fold")

    def test_illegal_override_keeps_legal_base_action(self):
        st = NoLimp().btn(C("Kh", "Jd"))
        st["legal_actions"] = {"actions": ["fold", "call"],
                               "min_raise_target": None, "max_raise_target": None}
        original = strategy.make_decision(st, "hero", seed=42)
        def illegal_override(ctx, current):
            return "raise", 60

        with patch.object(lg, "guard_open_or_fold", new=illegal_override):
            result = lg.make_decision(st, "hero", seed=42)
        self.assertEqual(result.as_tuple(), original.as_tuple())
        self.assertEqual(result.diagnostics["leak_guard"]["status"], "rejected")
        self.assertIn("unavailable action", result.diagnostics["leak_guard"]["error"])

    def test_guard_reuses_range_equity_and_seed_without_second_simulation(self):
        from types import SimpleNamespace
        st, stats = ContinueCheck().facing(C("Qh", "8d"), C("Kc", "7s", "2d"))
        evaluation = SimpleNamespace(to_strategy_payload=lambda: {"showdown_equity": .65})
        ranges = {"a": {((14, 0), (14, 1)): 1}}
        with patch.object(strategy, "evaluate_postflop", return_value=evaluation) as evaluator:
            result = lg.make_decision(st, "hero", stats, opponent_ranges=ranges, seed=123)
        evaluator.assert_called_once()
        self.assertEqual(evaluator.call_args.kwargs["seed"], 123)
        self.assertEqual(evaluator.call_args.kwargs["opponent_ranges"], [ranges["a"]])
        self.assertEqual(result.action, "call")

    def test_reset_player_clears_guard_memory(self):
        lg._MEMORY["hero"] = {"hand": 1, "called": set(), "raised_pre": True}
        lg.reset_player("hero")
        self.assertNotIn("hero", lg._MEMORY)

    def test_staged_bot_plays_without_guards(self):
        # The live client and its offline mirror use the base strategy directly.
        from feature.ai_strategy import strategy
        from feature.evaluation.strategies import create
        from j_poker_bot import bot_client
        bot = create("staged_bot", use_opponent_model=False)
        self.assertIs(bot._decide, strategy.make_decision)
        self.assertIs(bot_client.make_decision, strategy.make_decision)


if __name__ == "__main__":
    unittest.main()
