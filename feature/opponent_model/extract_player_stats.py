# extract_player_stats.py

from feature.opponent_model.extract_game_log import extract_game_log

ACTIONS = ("fold", "check", "call", "raise")
STREETS = ("PREFLOP", "FLOP", "TURN", "RIVER")


def _new_player(name):
    return {
        "name": name,
        "hands_dealt": 0,
        "vpip_hands": 0,
        "pfr_hands": 0,
        "actions": {s: dict.fromkeys(ACTIONS, 0) for s in STREETS},
        "raise_targets": [],  # (street, target, big_blind)
        "showdowns": 0,
        "showdown_wins": 0,
        "showdown_cards": [],  # (hand_number, [labels])
        "chips_won": 0,
        "hands_won": 0,
    }


def extract_player_stats(states):
    """
    Per-player stats for the run, built from extract_game_log.

    `states` is the full ordered stream of server state snapshots (payloads or
    full messages). Returns {player_id: stats}. Raw counts are kept, plus
    derived rates: vpip, pfr, aggression_factor, fold_rate, wtsd,
    showdown_win_rate, avg_raise_bb.
    """
    return stats_from_hands(extract_game_log(states))


def stats_from_hands(hands):
    players = {}
    for hand in hands:
        for pid in hand["players"]:
            players.setdefault(pid, _new_player(pid))["hands_dealt"] += 1

        voluntary, raised = set(), set()
        for a in hand["actions"]:
            s = players[a["player"]]
            s["actions"][a["street"]][a["action"]] += 1
            if a["action"] == "raise":
                s["raise_targets"].append((a["street"], a["target"], hand["big_blind_amount"]))
            if a["street"] == "PREFLOP":
                if a["action"] == "raise":
                    raised.add(a["player"])
                if a["action"] == "raise" or (a["action"] == "call" and a["amount"] > 0):
                    voluntary.add(a["player"])
        for pid in voluntary:
            players[pid]["vpip_hands"] += 1
        for pid in raised:
            players[pid]["pfr_hands"] += 1

        for pid, cards in hand["showdown"].items():
            s = players[pid]
            s["showdowns"] += 1
            s["showdown_wins"] += pid in hand["winners"]
            s["showdown_cards"].append((hand["hand_number"], cards))
        for pid, chips in hand["payouts"].items():
            players[pid]["chips_won"] += chips
            players[pid]["hands_won"] += 1

    for s in players.values():
        _add_rates(s)
    return players


def _add_rates(s):
    totals = {a: sum(s["actions"][st][a] for st in STREETS) for a in ACTIONS}
    acted = sum(totals.values())
    dealt = s["hands_dealt"]
    s["totals"] = totals
    s["vpip"] = s["vpip_hands"] / dealt if dealt else 0.0
    s["pfr"] = s["pfr_hands"] / dealt if dealt else 0.0
    s["aggression_factor"] = (
        totals["raise"] / totals["call"] if totals["call"] else float(totals["raise"])
    )
    s["fold_rate"] = totals["fold"] / acted if acted else 0.0
    s["wtsd"] = s["showdowns"] / dealt if dealt else 0.0
    s["showdown_win_rate"] = (
        s["showdown_wins"] / s["showdowns"] if s["showdowns"] else 0.0
    )
    s["avg_raise_bb"] = (
        sum(t / bb for _, t, bb in s["raise_targets"]) / len(s["raise_targets"])
        if s["raise_targets"]
        else 0.0
    )
