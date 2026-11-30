# style_bot.py
"""
Test opponents with a fixed playing style, to give the opponent model players
whose actions depend on their cards (unlike the demo bots and raise_bot.py).

    LAG             loose aggressive: plays many hands, bets and raises often
    TAG             tight aggressive: few hands, played hard; c-bets, likes position
    LOOSE_PASSIVE   calling station: plays many hands, mostly checks and calls
    TIGHT_PASSIVE   nit: plays very few hands, rarely bets; a bet means a real hand

Each style is a Style: a preflop range by starting-hand group (1 strongest ..
10 weakest, poker_hand_groups.json) and postflop equity thresholds. Run one
with its launcher in this folder, e.g.

    python feature/opponent_model/creating_bot/lag_bot.py [PLAYER_ID]
        [--url ws://127.0.0.1:8000/ws] [--seed 1]

Like raise_bot.py these bots do not record the table: run them alongside a bot
that does (j_poker_bot/bot_client.py). Each one does save its own hole cards to
hole_card_logs/ (record_hole_cards.py), so its folded hands can be used for
training; set RECORD_HOLE_CARDS=0 to turn that off. Stop with Ctrl+C.
"""

import argparse
import asyncio
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import websockets

# Make the repo root importable from any working directory
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from feature.evaluate_hand.evaluate_pair import estimate_equity, preflop_class  # noqa: E402
from feature.opponent_model.extract_player_stats import HAND_GROUPS  # noqa: E402
from feature.opponent_model.record_hole_cards import HoleCardRecorder  # noqa: E402


@dataclass(frozen=True)
class Style:
    """All groups are starting-hand groups; 0 means never."""
    name: str
    # Preflop
    play_group: int  # enter the pot (call or raise) with groups 1..play_group
    open_group: int  # raise an unopened pot with groups 1..open_group
    reraise_group: int  # 3-bet a raise with groups 1..reraise_group
    call_raise_group: int  # call a raise with groups 1..call_raise_group
    position_bonus: int  # extra groups played when we are the dealer
    open_bb: float  # open-raise size in big blinds
    # Postflop (equity vs the live opponents, Monte Carlo)
    value_equity: float  # bet when checked to at or above this
    raise_equity: float  # raise a bet at or above this
    call_slack: float  # call when equity + call_slack >= pot odds
    bluff_chance: float  # bet anyway when checked to
    cbet_chance: float  # bet the flop after raising preflop
    bet_fraction: float  # bet size, as a fraction of the pot
    simulations: int = 200


LAG = Style("LAG", play_group=8, open_group=8, reraise_group=3, call_raise_group=6,
            position_bonus=1, open_bb=3.0, value_equity=0.55, raise_equity=0.65,
            call_slack=0.05, bluff_chance=0.30, cbet_chance=0.75, bet_fraction=0.75)
TAG = Style("TAG", play_group=4, open_group=4, reraise_group=1, call_raise_group=3,
            position_bonus=1, open_bb=3.0, value_equity=0.60, raise_equity=0.72,
            call_slack=0.0, bluff_chance=0.08, cbet_chance=0.80, bet_fraction=0.60)
LOOSE_PASSIVE = Style("LOOSE_PASSIVE", play_group=9, open_group=0, reraise_group=0, call_raise_group=9,
                      position_bonus=0, open_bb=0.0, value_equity=0.80, raise_equity=0.90,
                      call_slack=0.15, bluff_chance=0.0, cbet_chance=0.0, bet_fraction=0.50)
TIGHT_PASSIVE = Style("TIGHT_PASSIVE", play_group=2, open_group=1, reraise_group=1, call_raise_group=2,
                      position_bonus=0, open_bb=2.5, value_equity=0.80, raise_equity=0.88,
                      call_slack=-0.05, bluff_chance=0.0, cbet_chance=0.0, bet_fraction=0.50)

STYLES = {s.name: s for s in (LAG, TAG, LOOSE_PASSIVE, TIGHT_PASSIVE)}


def choose_action(state, player_id, style, rng, memory):
    """
    Return a legal (action, amount); amount is the raise target. `memory` is a
    dict the caller keeps between turns: the streets we have raised on this
    hand. It is used for the flop c-bet and to raise at most once per street:
    a hand strong enough to raise again calls instead, so two bots cannot keep
    re-raising each other until one is all-in.
    """
    if memory.get("hand") != state["hand_number"]:
        memory.update(hand=state["hand_number"], raised_streets=set())
    action = _decide(state, player_id, style, rng, "PREFLOP" in memory["raised_streets"])
    if action[0] == "raise":
        if state["phase"] in memory["raised_streets"]:
            me = next(p for p in state["players"] if p["id"] == player_id)
            return ("call", 0) if state["current_bet"] > me["bet"] else ("check", 0)
        memory["raised_streets"].add(state["phase"])
    return action


def _decide(state, player_id, style, rng, raised_preflop):
    me = next(p for p in state["players"] if p["id"] == player_id)
    highest = state["current_bet"]
    to_call = max(0, highest - me["bet"])
    big_blind, pot = state["big_blind"], state["pot"]
    max_target = me["bet"] + me["stack"]  # raising to this is all-in
    min_target = highest + state["minimum_raise"]
    passive = ("call", 0) if to_call else ("check", 0)

    def raise_to(target):
        if max_target <= highest:
            return passive
        return "raise", min(max(int(target), min_target), max_target)

    def bet_pot(fraction):
        return raise_to(me["bet"] + to_call + fraction * (pot + to_call))

    if state["phase"] == "PREFLOP":
        group = HAND_GROUPS.get(preflop_class(me["hole_cards"]), 10)
        bonus = style.position_bonus if state.get("dealer") == player_id else 0
        if highest > big_blind:  # facing a raise
            # A raise that costs a third of our stack or more (e.g. an all-in)
            # is only called with the strongest hands
            call_group = style.call_raise_group + bonus
            if to_call >= me["stack"] / 3:
                call_group = min(call_group, max(style.reraise_group, 2))
            if group <= style.reraise_group:
                action = raise_to(3 * highest)
            elif group <= call_group:
                action = passive
            else:
                action = ("fold", 0) if to_call else ("check", 0)
        elif group <= style.open_group + bonus:
            action = raise_to(style.open_bb * big_blind)
        elif group <= style.play_group + bonus or to_call == 0:
            action = passive
        else:
            action = ("fold", 0)
        return action

    opponents = [p for p in state["players"] if p["id"] != player_id and not p["folded"]]
    n = max(1, len(opponents))
    equity = estimate_equity(me["hole_cards"], state["community_cards"],
                             opponents=n, simulations=style.simulations)
    # Equity is split between more opponents, so the bar drops with field size
    scale = 1 + 0.25 * (n - 1)
    if to_call == 0:
        if equity >= style.value_equity / scale:
            return bet_pot(style.bet_fraction)
        if state["phase"] == "FLOP" and raised_preflop and rng.random() < style.cbet_chance:
            return bet_pot(style.bet_fraction)
        if rng.random() < style.bluff_chance:
            return bet_pot(style.bet_fraction)
        return "check", 0
    if equity >= style.raise_equity / scale:
        return bet_pot(style.bet_fraction)
    if equity + style.call_slack >= to_call / (pot + to_call):
        return "call", 0
    return "fold", 0


async def run_bot(player_id, url, style, seed=None):
    rng = random.Random(seed)
    memory = {}
    cards = HoleCardRecorder(player_id) if os.getenv("RECORD_HOLE_CARDS", "1") != "0" else None
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"type": "join", "player_id": player_id, "name": player_id}))
        print(f"{player_id} ({style.name}) connected", flush=True)
        pending, last_turn, last_sent = False, None, None
        async for raw in ws:
            message = json.loads(raw)
            if message["type"] == "error":
                print("Server error:", message["message"], flush=True)
                pending = False
            elif message["type"] == "action_result":
                pending = False
                result = message["payload"]
                if not result["ok"]:
                    print("Rejected:", result["error"], flush=True)
                    # Still our turn: fall back once to a safe call/check
                    if last_sent not in ("call", "check"):
                        safe = "call" if last_sent == "raise" else "check"
                        last_sent = safe
                        await ws.send(json.dumps({"type": "action", "action": safe}))
                        pending = True
            elif message["type"] == "state":
                state = message["payload"]
                if cards:
                    cards.record(state)
                if pending or state["current_turn"] != player_id:
                    continue
                # Repeated broadcasts are not necessarily new turns
                turn = (state["hand_number"], state["phase"], state["current_bet"],
                        tuple((p["id"], p["bet"], p["folded"], p["all_in"]) for p in state["players"]))
                if turn == last_turn:
                    continue
                action, amount = choose_action(state, player_id, style, rng, memory)
                last_sent = action
                await ws.send(json.dumps({"type": "action", "action": action, "amount": amount}))
                pending, last_turn = True, turn
                print(f"{player_id}: {action} {amount or ''}".rstrip(), flush=True)


def main(style, default_id):
    """Command line for one style's launcher."""
    parser = argparse.ArgumentParser(description=f"A {style.name} test opponent.")
    parser.add_argument("player_id", nargs="?", default=default_id)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    try:
        asyncio.run(run_bot(args.player_id, args.url, style, args.seed))
    except KeyboardInterrupt:
        print("\nBot stopped")
