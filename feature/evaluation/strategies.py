# strategies.py
"""
Every strategy a tournament can seat, behind one small interface.

A strategy sees exactly what a websocket bot would: the state snapshot the
server sends that seat (its own hole cards only). Teammates' code is imported
and called as-is; nothing here changes how their bots decide.

Adding a strategy:

    @register("my_bot", "one-line description")
    class MyBot(Strategy):
        def act(self, state):
            return "call", 0          # (action, raise target); amount only for "raise"

then use "strategy": "my_bot" in an experiment config. Constructor keyword
arguments come from the seat's "params" in the config.
"""

import contextlib
import io
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

STRATEGIES = {}


def register(name, description):
    def wrap(cls):
        cls.name, cls.description = name, description
        STRATEGIES[name] = cls
        return cls
    return wrap


def create(name, **params):
    if name not in STRATEGIES:
        raise KeyError(f"Unknown strategy {name!r}; known: {', '.join(sorted(STRATEGIES))}")
    return STRATEGIES[name](**params)


class Strategy:
    """Base class. The runner calls start_game once per game, observe with
    every snapshot this seat receives, and act when it is this seat's turn."""

    name = "base"
    description = ""

    def start_game(self, player_id, seed):
        self.player_id = player_id
        self.rng = random.Random(seed)

    def observe(self, state):
        pass

    def act(self, state):
        raise NotImplementedError


def _me(state, player_id):
    return next(p for p in state["players"] if p["id"] == player_id)


def _to_call(state, player_id):
    return max(p["bet"] for p in state["players"]) - _me(state, player_id)["bet"]


@register("call_station", "Calls any bet, otherwise checks (the server's demo bot).")
class CallStation(Strategy):
    def act(self, state):
        return ("call" if _to_call(state, self.player_id) > 0 else "check"), 0


@register("random", "Uniformly random legal action; raises are minimum raises.")
class RandomBot(Strategy):
    def act(self, state):
        me = _me(state, self.player_id)
        to_call = _to_call(state, self.player_id)
        highest = max(p["bet"] for p in state["players"])
        options = [("call", 0), ("fold", 0)] if to_call > 0 else [("check", 0)]
        max_target = me["bet"] + me["stack"]
        if max_target > highest:
            options.append(("raise", min(highest + state.get("minimum_raise", state["big_blind"]), max_target)))
        return self.rng.choice(options)


@register("raise_bot", "Teammate raise bot (feature/opponent_model/raise_bot.py).")
class RaiseBot(Strategy):
    def __init__(self, raise_chance=0.5):
        from feature.opponent_model import raise_bot
        self._choose = raise_bot.choose_action
        self.raise_chance = raise_chance

    def act(self, state):
        return self._choose(state, self.player_id, self.raise_chance, self.rng)


def _import_team_bot():
    """Import j_poker_bot the way bot_client.py does (its modules import each
    other as top-level names), with their start-up prints silenced."""
    bot_dir = str(REPO_ROOT / "j_poker_bot")
    if bot_dir not in sys.path:
        sys.path.insert(0, bot_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        import opponent_model
        import poker_ai
    return poker_ai, opponent_model


@register("team_bot", "Team J bot: equity vs pot odds, call margin from opponent stats.")
class TeamBot(Strategy):
    """j_poker_bot/poker_ai.choose_action with an OpponentTracker, as in
    bot_client.py. use_opponent_model=False passes no opponent stats, leaving
    the plain equity-vs-pot-odds rule (the baseline). range_model=True lets the
    tracker start the hand-range model, which then follows the RANGE_MODEL
    environment variable exactly as in bot_client.py (needs torch)."""

    def __init__(self, use_opponent_model=True, range_model=False):
        self.poker_ai, self.opponent_model = _import_team_bot()
        self.use_opponent_model = use_opponent_model
        self.range_model = range_model

    def start_game(self, player_id, seed):
        super().start_game(player_id, seed)
        with contextlib.redirect_stdout(io.StringIO()):
            self.tracker = self.opponent_model.OpponentTracker(player_id if self.range_model else None)

    def observe(self, state):
        if self.use_opponent_model:
            self.tracker.record(state)

    def act(self, state):
        with contextlib.redirect_stdout(io.StringIO()):  # choose_action prints every decision
            stats = self.tracker.stats() if self.use_opponent_model else {}
            return self.poker_ai.choose_action(state, self.player_id, stats), 0


@register("team_bot_no_model", "Team J bot with opponent stats switched off (baseline).")
class TeamBotNoModel(TeamBot):
    def __init__(self):
        super().__init__(use_opponent_model=False)
