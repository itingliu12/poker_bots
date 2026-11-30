# test_deploy.py
"""
    python -m unittest feature.opponent_model.hand_range_inference.tests.test_deploy -v
"""

import copy
import os
import unittest
from unittest import mock

import torch

from feature.opponent_model.hand_range_inference.deploy.live import LiveRangeTracker

ONES = lambda holdings, groups, board, event: torch.ones(len(holdings), dtype=torch.float64)


def card(label):
    return {"label": label, "rank": label[:-1], "suit": label[-1]}


def state(hand, action, bets, our_cards=("AS", "AH"), pot=30, phase="PREFLOP", board=()):
    players = [
        {"id": pid, "bet": bet, "stack": 1000 - bet, "folded": False, "all_in": False,
         "hole_cards": [card(c) for c in our_cards] if pid == "us" else []}
        for pid, bet in bets.items()
    ]
    return {"hand_number": hand, "phase": phase, "pot": pot, "current_turn": None,
            "last_action": action, "players": players, "small_blind": 10, "big_blind": 20,
            "community_cards": [card(c) for c in board]}


class Live(unittest.TestCase):
    def setUp(self):
        self.live = LiveRangeTracker("us", likelihood=ONES)
        self.deal = state(1, {"type": "deal"}, {"a": 10, "b": 20, "us": 0})
        self.a_raises = state(1, {"type": "raise", "player": "a", "amount": 60, "target": 60},
                              {"a": 60, "b": 20, "us": 0}, pot=90)

    def test_opponent_action_updates_that_opponents_range(self):
        self.live.update(self.deal)
        out = self.live.update(self.a_raises)
        self.assertEqual(list(out), ["a"])
        self.assertAlmostEqual(sum(out["a"].values()), 1.0)
        # our two hole cards are out of the range: 50 cards left, C(50, 2) holdings
        self.assertEqual(len(self.live._ranges.ranges["a"].holdings), 50 * 49 // 2)

    def test_repeated_broadcast_is_not_counted_twice(self):
        self.live.update(self.deal)
        self.assertTrue(self.live.update(self.a_raises))
        self.assertEqual(self.live.update(copy.deepcopy(self.a_raises)), {})
        self.assertEqual(self.live.updates, 1)

    def test_our_own_action_is_not_tracked(self):
        self.live.update(self.deal)
        self.live.update(self.a_raises)
        ours = state(1, {"type": "call", "player": "us", "amount": 60}, {"a": 60, "b": 20, "us": 60}, pot=150)
        self.assertEqual(self.live.update(ours), {})
        self.assertEqual(list(self.live.probabilities()), ["a"])

    def test_new_hand_starts_fresh_ranges(self):
        self.live.update(self.deal)
        self.live.update(self.a_raises)
        self.live.update(state(2, {"type": "deal"}, {"a": 10, "b": 20, "us": 0}))
        b_acts = state(2, {"type": "call", "player": "b", "amount": 0}, {"a": 10, "b": 20, "us": 0})
        b_acts["last_action"] = {"type": "check", "player": "b"}
        self.live.update(b_acts)
        self.assertEqual(list(self.live.probabilities()), ["b"])

    def test_bad_state_never_raises(self):
        self.assertEqual(self.live.update({"hand_number": 1}), {})

    def test_missing_checkpoint_disables_instead_of_crashing(self):
        live = LiveRangeTracker("us", checkpoint="/nonexistent/model.pt")
        self.assertFalse(live.enabled)
        self.assertEqual(live.update(self.deal), {})
        self.assertEqual(live.probabilities(), {})

    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RANGE_MODEL", None)
            self.assertIsNone(LiveRangeTracker.from_env("us"))


class KpiInputs(unittest.TestCase):
    """RANGE_MODEL_INPUTS=kpis: the KPI model gets KPIs from finished hands only."""

    def likelihood(self):
        like = lambda holdings, groups, board, event: torch.ones(len(holdings), dtype=torch.float64)
        holder = type("L", (), {"kpis": {}, "__call__": lambda self, *a: like(*a)})()
        return holder

    def play_hand(self, live, n):
        live.update(state(n, {"type": "deal", "dealer": "us", "small_blind": "a", "big_blind": "b"},
                          {"a": 10, "b": 20, "us": 0}))
        raised = state(n, {"type": "raise", "player": "a", "amount": 50, "target": 60},
                       {"a": 60, "b": 20, "us": 0}, pot=80)
        raised["current_turn"] = "b"
        prev = state(n, {"type": "deal", "dealer": "us", "small_blind": "a", "big_blind": "b"},
                     {"a": 10, "b": 20, "us": 0})
        prev["current_turn"] = "a"
        live.update(prev)
        live.update(raised)

    def test_kpis_count_earlier_hands_only(self):
        live = LiveRangeTracker("us", likelihood=self.likelihood())
        self.assertEqual(live.inputs, "kpis")
        self.play_hand(live, 1)
        self.assertIsNone(live.kpis.vector("a"))  # nothing known during hand 1
        self.play_hand(live, 2)
        vpip, pfr, aggression, fold_rate, hands_seen = live.kpis.vector("a")
        self.assertEqual((vpip, pfr, aggression, fold_rate), (1.0, 1.0, 1.0, 0.0))
        self.assertAlmostEqual(hands_seen, 1 / 200)

    def test_base_model_has_no_kpis(self):
        self.assertEqual(LiveRangeTracker("us", likelihood=ONES).inputs, "base")

    def test_inputs_env_loads_the_models(self):
        for inputs in ("auto", "base", "kpis"):
            with mock.patch.dict(os.environ, {"RANGE_MODEL_INPUTS": inputs}):
                os.environ.pop("RANGE_MODEL_PATH", None)
                self.assertEqual(LiveRangeTracker("us").inputs, inputs)
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("RANGE_MODEL_INPUTS", None)
            os.environ.pop("RANGE_MODEL_PATH", None)
            self.assertEqual(LiveRangeTracker("us").inputs, "auto")  # the default
        with mock.patch.dict(os.environ, {"RANGE_MODEL_INPUTS": "nope"}):
            live = LiveRangeTracker("us")  # a bad setting disables, never crashes
            self.assertFalse(live.enabled)

    def test_auto_switches_once_every_opponent_has_more_than_20_hands(self):
        from feature.opponent_model.hand_range_inference.deploy.live import AUTO_MIN_HANDS
        live = LiveRangeTracker("us", likelihood=ONES, kpi_likelihood=self.likelihood())
        self.assertEqual(live.inputs, "auto")
        # in play_hand only "a" acts; "b" (the big blind) never does, so it has no history
        for n in range(1, AUTO_MIN_HANDS + 3):
            self.play_hand(live, n)
            self.assertEqual(live.active, "base")
        # once b sits out (no chips), every opponent left has > 20 hands
        sat_out = state(AUTO_MIN_HANDS + 3, {"type": "deal"}, {"a": 10, "b": 0, "us": 20})
        next(p for p in sat_out["players"] if p["id"] == "b")["stack"] = 0
        live.update(sat_out)
        self.assertEqual(live.kpis.hands("a"), AUTO_MIN_HANDS + 2)
        self.assertEqual(live.active, "kpis")

    def test_auto_waits_for_more_than_20(self):
        from feature.opponent_model.hand_range_inference.deploy.live import AUTO_MIN_HANDS
        live = LiveRangeTracker("us", likelihood=ONES, kpi_likelihood=self.likelihood())
        for n in range(1, AUTO_MIN_HANDS + 2):
            self.play_hand_heads_up(live, n)
        # hand 21 started with exactly 20 finished hands of "a": not yet
        self.assertEqual(live.kpis.hands("a"), AUTO_MIN_HANDS)
        self.assertEqual(live.active, "base")
        self.play_hand_heads_up(live, AUTO_MIN_HANDS + 2)
        self.assertEqual(live.kpis.hands("a"), AUTO_MIN_HANDS + 1)  # 21 finished: kpis
        self.assertEqual(live.active, "kpis")

    def play_hand_heads_up(self, live, n):
        deal = state(n, {"type": "deal", "dealer": "us", "small_blind": "a", "big_blind": "us"},
                     {"a": 10, "us": 20})
        deal["current_turn"] = "a"
        live.update(deal)
        raised = state(n, {"type": "raise", "player": "a", "amount": 50, "target": 60},
                       {"a": 60, "us": 20}, pot=80)
        raised["current_turn"] = "us"
        live.update(raised)


class MatchRestart(unittest.TestCase):
    """The server restarts hand_number every max_hands hands; ids stay the same."""

    def test_numbering_continues_after_a_restart(self):
        from feature.opponent_model.extract_game_log import HandNumbering
        n = HandNumbering()
        raw = [0, 1, 2, 100, 0, 1, 2, 100, 1, 2]  # last restart skips the hand-0 broadcast
        self.assertEqual([n.number(h) for h in raw], [0, 1, 2, 100, 100, 101, 102, 200, 201, 202])
        self.assertEqual(n.matches, 3)

    def test_stale_older_hand_is_not_a_restart(self):
        from feature.opponent_model.extract_game_log import HandNumbering
        n = HandNumbering()
        self.assertEqual([n.number(h) for h in (5, 6, 4, 6, 7)], [5, 6, 4, 6, 7])
        self.assertEqual(n.matches, 1)

    def test_numbering_twice_is_numbering_once(self):
        from feature.opponent_model.extract_game_log import HandNumbering
        once, twice = HandNumbering(), HandNumbering()
        first = [once.number(h) for h in (1, 2, 3, 0, 1, 2)]
        self.assertEqual([twice.number(h) for h in first], first)

    def play_hand(self, live, raw_hand):
        deal = state(raw_hand, {"type": "deal", "dealer": "us", "small_blind": "a", "big_blind": "us"},
                     {"a": 10, "us": 20})
        deal["current_turn"] = "a"
        live.update(deal)
        raised = state(raw_hand, {"type": "raise", "player": "a", "amount": 50, "target": 60},
                       {"a": 60, "us": 20}, pot=80)
        raised["current_turn"] = "us"
        return live.update(raised)

    def test_ranges_and_kpis_keep_going_after_a_restart(self):
        like = type("L", (), {"kpis": {}, "__call__": lambda self, h, *a: torch.ones(len(h), dtype=torch.float64)})()
        live = LiveRangeTracker("us", likelihood=ONES, kpi_likelihood=like)
        for h in (1, 2, 3):
            self.play_hand(live, h)
        live.update(state(0, None, {"a": 0, "us": 0}))  # restart broadcast: new match, hand 0
        out = self.play_hand(live, 1)  # the server's hand 1 again
        self.assertEqual(list(out), ["a"])  # still tracked, not dropped as an old hand
        self.assertEqual(live._hand, 4)
        self.assertEqual(live.kpis.hands("a"), 3)  # match 1's hands carried over

    def test_opponent_tracker_records_across_a_restart(self):
        from j_poker_bot.opponent_model import OpponentTracker
        t = OpponentTracker("us", range_mode="off")
        for h in (1, 2):
            t.record(state(h, {"type": "deal"}, {"a": 10, "us": 20}))
        t.record(state(0, None, {"a": 0, "us": 0}))
        t.record(state(1, {"type": "deal"}, {"a": 10, "us": 20}))
        self.assertEqual([s["hand_number"] for s in t._states], [1, 2, 2, 3])


class Strategy(unittest.TestCase):
    """range_margin and OpponentTracker in j_poker_bot/opponent_model.py."""

    def setUp(self):
        from j_poker_bot import opponent_model
        self.om = opponent_model

    def probs(self, strong):
        """10 group probabilities with `strong` spread over groups 1-3."""
        p = {g: (1 - strong) / 7 for g in range(1, 11)}
        p.update({g: strong / 3 for g in (1, 2, 3)})
        return p

    def test_strong_range_raises_the_margin_and_weak_lowers_it(self):
        self.assertAlmostEqual(self.om.range_margin(self.probs(1.0)), self.om.RANGE_MARGIN_MAX)
        self.assertAlmostEqual(self.om.range_margin(self.probs(0.0)), self.om.RANGE_MARGIN_MIN)
        self.assertAlmostEqual(self.om.range_margin(self.probs(self.om.RANGE_NEUTRAL)), 0.0)

    def test_tracker_without_the_flag_adds_nothing(self):
        with mock.patch.dict(os.environ, {"RANGE_MODEL": "off"}):
            t = self.om.OpponentTracker("us")
        self.assertIsNone(t.ranges)
        self.assertEqual(t._with_range_margins({"a": {"vpip": 0.3}}), {"a": {"vpip": 0.3}})

    def test_margin_is_added_only_in_on_mode_and_only_for_players_with_a_range(self):
        t = self.om.OpponentTracker()
        t.ranges = LiveRangeTracker("us", likelihood=ONES)
        t.ranges._ranges = type("R", (), {"ranges": {"a": type("T", (), {
            "group_probabilities": lambda self: Strategy.probs(None, 1.0)})()}})()
        stats = {"a": {"vpip": 0.3}, "b": {"vpip": 0.5}}
        t.ranges.mode = "shadow"
        self.assertEqual(t._with_range_margins(stats), stats)
        t.ranges.mode = "on"
        out = t._with_range_margins(stats)
        self.assertAlmostEqual(out["a"]["range_margin"], self.om.RANGE_MARGIN_MAX)
        self.assertEqual(out["b"], {"vpip": 0.5})


if __name__ == "__main__":
    unittest.main()
