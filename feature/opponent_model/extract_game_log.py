# extract_game_log.py

STREETS = ("PREFLOP", "FLOP", "TURN", "RIVER")
ACTIONS = ("fold", "check", "call", "raise")
BOARD_STREET = {3: "FLOP", 4: "TURN", 5: "RIVER"}


class HandNumbering:
    """
    Continuous hand numbers across match restarts.

    The server plays a match of max_hands hands (100 by default); a restart
    keeps every seat and socket but starts a new engine whose hand_number
    begins again at 0, then 1. Player ids do not change, so to keep counting
    one player's hands across the restart, every later hand is numbered after
    the previous match's last hand: match 2's hand 1 becomes 101.

        numbering = HandNumbering()
        state = numbering.apply(state)   # a copy with the continuous number

    A restart is a drop to hand 0 or 1. Any other lower number is a stale
    broadcast of an older hand and keeps its old numbering (callers already
    ignore those). On a single match it changes nothing, and running it twice
    is the same as once, so already-numbered states pass through unchanged.
    """

    def __init__(self):
        self.offset = 0
        self.last = None  # last raw hand number of the current match
        self.matches = 1

    def number(self, raw):
        if self.last is not None and raw < self.last and raw <= 1:
            self.offset += self.last
            self.matches += 1
            self.last = raw
        elif self.last is None or raw >= self.last:
            self.last = raw
        return raw + self.offset

    def apply(self, state):
        n = self.number(state["hand_number"])
        return state if n == state["hand_number"] else {**state, "hand_number": n}


def iter_unique_states(states):
    """Unwrap full messages, number hands continuously across match restarts
    (HandNumbering) and drop back-to-back duplicate broadcasts."""
    last_key = None
    numbering = HandNumbering()
    for state in states:
        if state.get("type") == "state":
            state = state["payload"]
        state = numbering.apply(state)
        key = (
            state["hand_number"],
            state["phase"],
            state["pot"],
            state["current_turn"],
            repr(state["last_action"]),
            tuple((p["id"], p["bet"], p["stack"]) for p in state["players"]),
        )
        if key != last_key:
            last_key = key
            yield state


def extract_game_log(states):
    """
    Record every transaction of the run, hand by hand.

    Returns a list of hand dicts in play order:
      hand_number, dealer, small_blind, big_blind, small_blind_amount,
      big_blind_amount (table sizes), small_blind_posted, big_blind_posted
      (chips actually posted), small_blind_short, big_blind_short (posted less
      than the table size, i.e. all-in on the blind), players (id -> start_stack, before blinds), board
      (street -> card labels), actions, showdown (id -> hole card labels),
      winners, payouts, pot, ended_by ("fold" | "showdown"), net (id -> chips).

    Each action carries its context before it was taken: seq (position in the
    hand, from 0), street, street_seq (position within that street, from 0,
    counting every player's actions), player_street_seq (the same, counting
    only this player's actions: 1 or more means they acted again), player,
    action, amount (chips added), target (new round bet), to_call, pot_before,
    pot_after, stack_before, stack_after, board, players_left, inferred (True
    for the hand-ending action, which the server never broadcasts directly).
    """
    hands, hand, prev = [], None, None

    for state in iter_unique_states(states):
        num = state["hand_number"]
        action = state["last_action"] or {}
        kind = action.get("type")

        if kind == "deal" and (prev is None or prev["hand_number"] != num):
            bets = {p["id"]: p["bet"] for p in state["players"]}
            hand = {
                "hand_number": num,
                "dealer": action["dealer"],
                "small_blind": action["small_blind"],
                "big_blind": action["big_blind"],
                "small_blind_amount": state["small_blind"],
                "big_blind_amount": state["big_blind"],
                "small_blind_posted": bets[action["small_blind"]],
                "big_blind_posted": bets[action["big_blind"]],
                "small_blind_short": bets[action["small_blind"]] < state["small_blind"],
                "big_blind_short": bets[action["big_blind"]] < state["big_blind"],
                "players": {
                    p["id"]: p["stack"] + p["bet"]
                    for p in state["players"]
                    if p["stack"] > 0 or p["bet"] > 0 or p["all_in"]
                },
                "board": {},
                "actions": [],
                "showdown": {},
                "winners": [],
                "payouts": {},
                "pot": 0,
                "ended_by": None,
                "net": {},
            }
            hands.append(hand)

        elif hand is not None and hand["hand_number"] == num:
            if kind in ACTIONS and prev is not None and prev["hand_number"] == num:
                # The street is the previous snapshot's phase: it has already
                # advanced if this action closed the round.
                _record(hand, prev, state, action)

            elif kind == "payout" and not hand["payouts"]:
                # The action that ends a hand never gets its own snapshot: the
                # server overwrites last_action with the payout. Rebuild it
                # from the player whose turn it was.
                if prev is not None and prev["hand_number"] == num and prev["current_turn"]:
                    closing = _infer_closing_action(prev, state)
                    if closing:
                        _record(hand, prev, state, closing, inferred=True)
                winners = action["winners"]
                hand["winners"] = list(winners)
                hand["pot"] = action["pot"]
                hand["payouts"] = dict(
                    action.get("payouts") or {winners[0]: action["pot"]}
                )
                hand["ended_by"] = "showdown" if state["phase"] == "SHOWDOWN" else "fold"
                _set_net(hand)

            # Board reveals, one entry per street (an all-in run-out can skip
            # straight from the flop to the river, so go by card count)
            street = BOARD_STREET.get(len(state["community_cards"]))
            if street and street not in hand["board"]:
                hand["board"][street] = [c["label"] for c in state["community_cards"]]

            # Showdown reveals the hole cards of everyone who did not fold
            if state["phase"] == "SHOWDOWN" and not hand["showdown"]:
                hand["showdown"] = {
                    p["id"]: [c["label"] for c in p["hole_cards"]]
                    for p in state["players"]
                    if not p["folded"] and p["hole_cards"] and p["hole_cards"][0]["rank"] != "?"
                }

        prev = state

    return hands


def build_action(prev, state, action, seq=0, inferred=False):
    """
    One action record (the fields listed in extract_game_log) from the snapshot
    before the action (prev), the one after it (state) and the action itself.
    Shared with live use, where the stream arrives one snapshot at a time.
    """
    pid = action["player"]
    before = next(p for p in prev["players"] if p["id"] == pid)
    after = next(p for p in state["players"] if p["id"] == pid)
    # A short big blind may post less than the server's full bring-in.
    # Older recordings lack current_bet, so retain their reconstruction fallback.
    highest = prev.get("current_bet", max(p["bet"] for p in prev["players"]))
    kind = action["type"]
    if "target" in action:
        target = action["target"]
    elif kind == "call":
        target = highest  # state bets are already reset if the round closed
    else:
        target = before["bet"]
    return {
        "seq": seq,
        "street": prev["phase"],
        "player": pid,
        "action": kind,
        "amount": action.get("amount", 0),
        "target": target,
        "to_call": highest - before["bet"],
        "pot_before": prev["pot"],
        "pot_after": state["pot"],
        "stack_before": before["stack"],
        "stack_after": after["stack"],
        "board": [c["label"] for c in prev["community_cards"]],
        "players_left": sum(not p["folded"] for p in prev["players"]),
        "inferred": inferred,
    }


def _record(hand, prev, state, action, inferred=False):
    a = build_action(prev, state, action, len(hand["actions"]), inferred)
    same_street = [b for b in hand["actions"] if b["street"] == a["street"]]
    a["street_seq"] = len(same_street)
    a["player_street_seq"] = sum(b["player"] == a["player"] for b in same_street)
    hand["actions"].append(a)


def _infer_closing_action(prev, state):
    pid = prev["current_turn"]
    before = next(p for p in prev["players"] if p["id"] == pid)
    after = next(p for p in state["players"] if p["id"] == pid)
    if after["folded"] and not before["folded"]:
        return {"type": "fold", "player": pid}
    paid = before["stack"] - after["stack"]
    if paid > 0:
        highest = prev.get("current_bet", max(p["bet"] for p in prev["players"]))
        if after["bet"] > highest:
            return {"type": "raise", "player": pid, "amount": paid, "target": after["bet"]}
        return {"type": "call", "player": pid, "amount": paid}
    if state["phase"] == "SHOWDOWN":
        return {"type": "check", "player": pid}
    return None


def _set_net(hand):
    """Chips won minus chips put in, from the actions and blinds posted."""
    put_in = dict.fromkeys(hand["players"], 0)
    put_in[hand["small_blind"]] = hand["small_blind_posted"]
    put_in[hand["big_blind"]] = hand["big_blind_posted"]
    for a in hand["actions"]:
        put_in[a["player"]] += a["amount"]
    hand["net"] = {
        pid: hand["payouts"].get(pid, 0) - put_in.get(pid, 0) for pid in hand["players"]
    }


def extract_actions(hands):
    """Flat list of every action across all hands, tagged with its hand_number."""
    return [dict(a, hand_number=h["hand_number"]) for h in hands for a in h["actions"]]


def extract_showdowns(hands):
    """One record per showdown: hand_number, board, hole cards, winners."""
    return [
        {
            "hand_number": h["hand_number"],
            "board": h["board"].get("RIVER") or list(h["board"].values())[-1:] or [],
            "cards": h["showdown"],
            "winners": h["winners"],
        }
        for h in hands
        if h["showdown"]
    ]


def extract_actions_by_player(hands):
    """{player_id: [action, ...]} for per-opponent modeling."""
    out = {}
    for a in extract_actions(hands):
        out.setdefault(a["player"], []).append(a)
    return out
