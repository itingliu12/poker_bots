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

from dataclasses import replace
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


@register("raise_bot", "Teammate raise bot (feature/opponent_model/creating_bot/raise_bot.py).")
class RaiseBot(Strategy):
    def __init__(self, raise_chance=0.5):
        from feature.opponent_model.creating_bot import raise_bot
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


@contextlib.contextmanager
def _seeded_postflop(module, rng):
    """Give module.evaluate_postflop a seed drawn from `rng` while a decision
    is made. poker_ai and evaluate_pair.estimate_equity call it with
    seed=None, which makes the evaluator use an unseeded random.Random of its
    own that per-game re-seeding cannot reach. The sampling is unchanged; only
    its seed becomes reproducible."""
    original = module.evaluate_postflop

    def seeded(*args, **kwargs):
        if kwargs.get("seed") is None:
            kwargs["seed"] = rng.getrandbits(32)
        return original(*args, **kwargs)

    module.evaluate_postflop = seeded
    try:
        yield
    finally:
        module.evaluate_postflop = original


class _TrackedBot(Strategy):
    """Shared set-up for the Team J strategies: an OpponentTracker fed every
    snapshot, and the opponent inputs bot_client.py passes to its policy
    (historical_stats() and equity_ranges()). use_opponent_model=False passes
    no stats and no ranges. range_model=True lets the tracker start the
    hand-range model, which then follows the RANGE_MODEL environment variable
    exactly as in bot_client.py (needs torch); its range logs are not written,
    so nothing is added to the teammates' deploy/logs folder."""

    def __init__(self, use_opponent_model=True, range_model=False):
        _, self.opponent_model = _import_team_bot()
        self.use_opponent_model = use_opponent_model
        self.range_model = range_model

    def start_game(self, player_id, seed):
        super().start_game(player_id, seed)
        with contextlib.redirect_stdout(io.StringIO()):
            self.tracker = self.opponent_model.OpponentTracker(
                player_id if self.range_model else None, log_ranges=False)

    def observe(self, state):
        if self.use_opponent_model:
            self.tracker.record(state)

    def opponent_inputs(self):
        if not self.use_opponent_model:
            return {}, None
        return self.tracker.historical_stats(), self.tracker.equity_ranges()


@register("team_bot", "Team J baseline (j_poker_bot/poker_ai.py): equity vs pot odds, "
                      "call margin from opponent stats, never raises.")
class TeamBot(_TrackedBot):
    """j_poker_bot/poker_ai.choose_action, the README's "existing baseline".
    It only checks, calls or folds. Its postflop equity samples are seeded from
    this seat's rng (see _seeded_postflop)."""

    def __init__(self, use_opponent_model=True, range_model=False):
        super().__init__(use_opponent_model, range_model)
        self.poker_ai, _ = _import_team_bot()

    def act(self, state):
        stats, ranges = self.opponent_inputs()
        with _seeded_postflop(self.poker_ai, self.rng), \
                contextlib.redirect_stdout(io.StringIO()):  # choose_action prints every decision
            return self.poker_ai.choose_action(state, self.player_id, stats, opponent_ranges=ranges), 0


@register("team_bot_no_model", "Team J baseline with opponent stats switched off.")
class TeamBotNoModel(TeamBot):
    def __init__(self):
        super().__init__(use_opponent_model=False)


@register("staged_bot", "Live bot policy (feature/ai_strategy/strategy.py): separate "
                        "preflop/flop/turn/river rules with sized raises, opponent stats.")
class StagedBot(_TrackedBot):
    """feature/ai_strategy/leak_guard.make_decision, the policy bot_client.py
    plays with, called with the same inputs. `samples` is the postflop Monte
    Carlo budget (the bot's default is 500); each decision's seed comes from
    this seat's rng."""

    def __init__(self, use_opponent_model=True, range_model=False, samples=500, match_hands=100):
        super().__init__(use_opponent_model, range_model)
        from feature.ai_strategy import leak_guard, strategy
        self._decide = leak_guard.make_decision
        self.config = replace(strategy.DEFAULT_CONFIG, match_hands=match_hands)
        self.samples = samples

    def start_game(self, player_id, seed):
        super().start_game(player_id, seed)
        from feature.ai_strategy.leak_guard import reset_player
        reset_player(player_id)

    def act(self, state):
        stats, ranges = self.opponent_inputs()
        return self._decide(state, self.player_id, stats, opponent_ranges=ranges,
                            samples=self.samples, seed=self.rng.getrandbits(32),
                            config=self.config).as_tuple()


@register("staged_bot_no_model", "Live bot policy with opponent stats switched off.")
class StagedBotNoModel(StagedBot):
    def __init__(self, samples=500, match_hands=100):
        super().__init__(use_opponent_model=False, samples=samples, match_hands=match_hands)


@register("street_bot", "Street-by-street rule bot (feature/ai_strategy/j_poker_bot_peter.py): "
                        "hand groups preflop, value bets and semi-bluffs, opponent stats.")
class StreetBot(_TrackedBot):
    """feature/ai_strategy/j_poker_bot_peter.choose_action. It takes opponent
    stats but no ranges. Its postflop equity (estimate_equity, which imports
    evaluate_postflop from postflop_evaluator on every call) is seeded from
    this seat's rng."""

    def __init__(self, use_opponent_model=True, range_model=False):
        super().__init__(use_opponent_model, range_model)
        from feature.ai_strategy import j_poker_bot_peter
        from feature.evaluate_hand import postflop_evaluator
        self._choose = j_poker_bot_peter.choose_action
        self._evaluator = postflop_evaluator

    def act(self, state):
        stats, _ = self.opponent_inputs()
        with _seeded_postflop(self._evaluator, self.rng), \
                contextlib.redirect_stdout(io.StringIO()):  # choose_action prints every decision
            return self._choose(state, self.player_id, stats)


@register("street_bot_no_model", "Street-by-street rule bot with opponent stats switched off.")
class StreetBotNoModel(StreetBot):
    def __init__(self):
        super().__init__(use_opponent_model=False)
