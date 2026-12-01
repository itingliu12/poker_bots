# feature/ai_strategy/leak_guard.py
"""
Leak guard: a wrapper around strategy.make_decision that closes three leaks seen
in the 2026-11-30 practice run, without changing strategy.py.

    from feature.ai_strategy.leak_guard import make_decision   # same signature

1. OPEN OR FOLD (preflop, unraised pot).  The base policy either limps (calls
   the blind) or folds, depending on random-hand equity against EVERY un-folded
   seat — so it limps junk short-handed and folds good hands at a full table,
   and never open-raises. Guard: if the hand is inside the position's open
   range, raise (3 BB + 1 BB per limper); otherwise fold. Never limp. From the
   big blind a free check is still a check.

2. FACING A RAISE (preflop).  Against a loose/aggressive raiser the base margin
   drops to 1% and random-hand equity calls almost anything (8-3 offsuit calls
   a 3x open); against a tight raiser it folds everything. Guard: facing ONE
   normal-sized raise, call only with a hand inside the position's defend range
   and fold the rest; the base's own 3-bets (top 8%) are left alone.

3. CALL-THEN-FOLD (flop/turn).  The base policy calls a bet whenever random-hand
   equity clears pot odds + 5%, then folds the next street. Guard: only call a
   flop or turn bet with something that can continue — a decent made hand, a
   real draw (8+ clean outs), or equity well above the price. Otherwise fold now
   and keep the chips.

5. THREE-BET (preflop).  Facing one raise with a hand in the 3-bet range for
   the raiser's type, re-raise to  raise + (1.25 or 1.5) x raise  plus 1 BB for
   every other player still in besides the raiser (team spec). 1.5 when the
   raiser is loose/aggressive, a caller is already in, or we hold QQ+/AK;
   1.25 otherwise. If we get 4-bet, continue only with FOUR_BET_CALL hands.

4. SHOVE CAP (optional).  The base policy shoves all-in at equity >= 0.85 even
   on paired / three-flush boards; the two biggest losses of the practice run
   (-2108, -1590) were exactly that. Guard: on a dangerous board, without a full
   house or the nut flush, cap the raise at pot size instead of all-in.

Guards operate on action tuples internally; the public interface returns the
same structured Decision as strategy.make_decision. Match safeguards, evaluator
fallbacks and legal-action bounds take priority. Set a flag to False to switch
a guard off. All upstream thresholds remain first guesses.
"""
from dataclasses import replace

from feature.ai_strategy import strategy
from feature.evaluate_hand.count_suits import FULL_DECK
from feature.evaluate_hand.hand_score import best_score, card_key
from feature.evaluate_hand.preflop_evaluator import hand_key, rank_hands

# ---- switches --------------------------------------------------------------
NO_LIMP = True
DEFEND_BLINDS = True
CONTINUE_CHECK = True
SHOVE_CAP = True
THREE_BET = True

# ---- preflop tunables ------------------------------------------------------
OPEN_GATE = {"EP": 0.12, "MP": 0.20, "CO": 0.28, "BTN": 0.38, "SB": 0.30}   # top X% of 169
OPEN_BB = 3.0                     # + 1 BB per limper
DEFEND_GATE = {"BB": 0.40, "SB": 0.25, "BTN": 0.25, "CO": 0.20, "MP": 0.15, "EP": 0.12}
DEFEND_MAX_RAISE_BB = 4.5         # only defend vs a normal open, not a shove
DEFEND_MAX_CALL_BB = 3.5
# 3-bet ranges by raiser type (169-class keys). Loose/aggressive raisers open
# wide, so we 3-bet wider for value; vs a tight opener only premiums.
THREE_BET_RANGE = {
    "loose":   {"AA", "KK", "QQ", "JJ", "TT", "AKs", "AKo", "AQs", "AQo", "AJs", "KQs"},
    "tight":   {"AA", "KK", "QQ", "AKs", "AKo"},
    "unknown": {"AA", "KK", "QQ", "JJ", "AKs", "AKo", "AQs"},
}
LOOSE_VPIP, LOOSE_AF = 0.45, 2.5
THREE_BET_ADD = 1.25             # re-raise to raise + THREE_BET_ADD x raise ...
THREE_BET_ADD_STRONG = 1.5       # ... or this, when loose raiser / caller in / premium hand
THREE_BET_EXTRA_BB = 1.0         # + this many BB per other player still in (beyond the raiser)
PREMIUM_3BET = {"AA", "KK", "QQ", "AKs", "AKo"}
FOUR_BET_CALL = {"AA", "KK", "QQ", "AKs", "AKo"}   # continue vs a 4-bet only with these

# ---- postflop tunables -----------------------------------------------------
CONTINUE_MARGIN = 0.30            # equity must beat pot odds by this much to call "on equity alone"
AGGRESSOR_EXTRA = 0.05            # ...more if the bettor is aggressive
MIN_DRAW_OUTS = 8
AGGRESSIVE_AF = 2.5
MIN_HANDS = 10

# Track opening raises separately from the target of an actual three-bet.
_MEMORY = {}


def reset_player(player_id):
    """Clear per-hand guard memory when a client or offline match starts."""
    _MEMORY.pop(player_id, None)


# ---------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, state, player_id, stats, *, legal_actions=None,
                 equity=None, required_equity=None):
        self.state, self.pid, self.stats = state, player_id, stats or {}
        self.legal = legal_actions if legal_actions is not None else state.get("legal_actions")
        self.equity = equity
        self.required_equity = required_equity
        ps = state["players"]
        self.me = next(p for p in ps if p["id"] == player_id)
        self.hole = [card_key(c) for c in self.me["hole_cards"]]
        self.board = [card_key(c) for c in state["community_cards"]]
        self.street = {0: "PREFLOP", 3: "FLOP", 4: "TURN", 5: "RIVER"}[len(self.board)]
        self.opps = [p for p in ps if p["id"] != player_id and not p["folded"] and len(p["hole_cards"]) == 2]
        self.bb = state["big_blind"]
        self.pot = state["pot"]
        self.current_bet = state.get("current_bet", max(p["bet"] for p in ps))
        self.min_raise = state.get("minimum_raise", self.bb)
        self.to_call = max(0, self.current_bet - self.me["bet"])
        self.max_to = self.me["bet"] + self.me["stack"]
        self.position = _position(state, player_id)
        self.mem = _MEMORY.setdefault(player_id, {
            "hand": None, "called": set(), "raised_pre": False, "three_bet_to": None,
        })
        if self.mem["hand"] != state.get("hand_number"):
            self.mem.update(hand=state.get("hand_number"), called=set(),
                            raised_pre=False, three_bet_to=None)
        self._rank = None

    @property
    def rank_fraction(self):
        if self._rank is None:
            key = hand_key(*self.me["hole_cards"])
            n = min(9, max(1, len(self.opps)))
            ranked = rank_hands(n)
            self._rank = next(i for i, (k, _) in enumerate(ranked, 1) if k == key) / len(ranked)
        return self._rank

    @property
    def hand_key(self):
        return hand_key(*self.me["hole_cards"])

    def raiser_type(self):
        """'loose' / 'tight' / 'unknown' for the raiser in front of us. With
        callers in, the raiser is unknowable from the snapshot alone; use the
        first opponent at the top bet (seat order ~ action order preflop)."""
        at_top = [p for p in self.opps if p["bet"] == self.current_bet]
        if not at_top:
            return "unknown"
        s = self.stats.get(at_top[0]["id"]) or {}
        if s.get("hands_dealt", 0) < MIN_HANDS:
            return "unknown"
        if s.get("vpip", 0) >= LOOSE_VPIP or s.get("aggression_factor", 0) >= LOOSE_AF:
            return "loose"
        if s.get("vpip", 1) < 0.25:
            return "tight"
        return "unknown"

    def can_raise(self):
        if self.legal is not None:
            return "raise" in self.legal["actions"]
        return self.max_to > self.current_bet and any(not p["all_in"] for p in self.opps)

    def raise_to(self, target):
        if self.legal is not None:
            return int(min(max(target, self.legal["min_raise_target"]),
                           self.legal["max_raise_target"]))
        return int(min(max(target, self.current_bet + self.min_raise), self.max_to))

    def bettor_stats(self):
        if not self.opps:
            return {}
        b = max(self.opps, key=lambda p: p["bet"])
        s = self.stats.get(b["id"]) or {}
        return s if s.get("hands_dealt", 0) >= MIN_HANDS else {}


def _position(state, pid):
    if state.get("big_blind_player") == pid:
        return "BB"
    if state.get("small_blind_player") == pid:
        return "SB"
    if state.get("dealer") == pid:
        return "BTN"
    dealt = [p["id"] for p in state["players"] if len(p["hole_cards"]) == 2]
    if pid not in dealt or state.get("dealer") not in dealt:
        return "MP"
    n, d, i = len(dealt), dealt.index(state["dealer"]), dealt.index(pid)
    before = (d - i) % n          # 1 = cutoff
    if before == 1:
        return "CO"
    return "EP" if before >= n - 3 else "MP"


# ---------------------------------------------------------------------------- hand helpers
def made_category(ctx):
    return best_score(ctx.hole + ctx.board)[0] if len(ctx.board) >= 3 else 0


def pair_is_decent(ctx):
    """One pair that is top pair, second pair, or an overpair / pocket pair above
    the second-highest board card."""
    score = best_score(ctx.hole + ctx.board)
    if score[0] != 1:
        return False
    pair = score[1][0]
    ranks = sorted({r for r, _ in ctx.board}, reverse=True)
    second = ranks[1] if len(ranks) > 1 else ranks[0]
    return pair >= second


def draw_outs(ctx):
    """Deck cards that give us a straight or flush that the board alone does not."""
    if len(ctx.board) >= 5:
        return 0
    known = set(ctx.hole + ctx.board)
    have = best_score(ctx.hole + ctx.board)[0] >= 4
    if have:
        return 0
    outs = 0
    for c in FULL_DECK:
        if c in known:
            continue
        mine = best_score(ctx.hole + ctx.board + [c])[0]
        if mine in (4, 5, 8) and (len(ctx.board) + 1 < 5 or best_score(ctx.board + [c])[0] < mine):
            outs += 1
    return outs


def dangerous_board(ctx):
    ranks = [r for r, _ in ctx.board]
    suits = [s for _, s in ctx.board]
    paired = len(set(ranks)) < len(ranks)
    flushy = max(suits.count(s) for s in set(suits)) >= 3 if suits else False
    return paired or flushy


def we_have_the_nuts_ish(ctx):
    score = best_score(ctx.hole + ctx.board)
    if score[0] >= 6:                                   # full house or better
        return True
    if score[0] == 5:                                   # flush: nut if we hold the ace of that suit
        suit = next(s for _, s in ctx.hole + ctx.board if sum(1 for _, x in ctx.hole + ctx.board if x == s) >= 5)
        return any(r == 14 and s == suit for r, s in ctx.hole)
    return False


def single_raise_spot(ctx):
    """Exactly one raise so far: the top bet exceeds the blind and no opponent
    sits at a bet level strictly between the blind and the top bet (that would
    mean someone raised and was re-raised). Callers of the raise are allowed."""
    # Hero's own contribution also matters: having already called or opened
    # above the blind means a later increase is not the first raise we face.
    if ctx.me["bet"] > ctx.bb:
        return False
    if ctx.current_bet <= ctx.bb or ctx.current_bet > DEFEND_MAX_RAISE_BB * ctx.bb:
        return False
    return not any(ctx.bb < p["bet"] < ctx.current_bet for p in ctx.opps)


# ---------------------------------------------------------------------------- guards
def guard_open_or_fold(ctx, base):
    """Unraised pot, we have to put chips in: raise if in range, else fold. Never limp."""
    if not NO_LIMP or ctx.current_bet != ctx.bb or ctx.to_call == 0 or ctx.position == "BB":
        return base
    if base[0] == "raise":
        return base                                      # base already opens (top 8%)
    if ctx.rank_fraction <= OPEN_GATE.get(ctx.position, 0.20) and ctx.can_raise():
        limpers = sum(1 for p in ctx.opps if p["bet"] == ctx.bb and p["id"] not in
                      (ctx.state.get("small_blind_player"), ctx.state.get("big_blind_player")))
        return "raise", ctx.raise_to(round(ctx.bb * (OPEN_BB + limpers)))
    return "fold", 0


def guard_three_bet(ctx, base):
    """One raise in front of us and our hand is in the 3-bet range for that
    raiser's type: re-raise to raise + 1.25x/1.5x raise, +1 BB per other player in."""
    if not THREE_BET or ctx.to_call == 0 or ctx.mem["raised_pre"] or not ctx.can_raise():
        return base
    if not single_raise_spot(ctx):
        return base                                      # already 3-bet / shove: not our spot
    if ctx.hand_key not in THREE_BET_RANGE[ctx.raiser_type()]:
        # Our range says no 3-bet; do not let the base's small top-8% re-raise through.
        return ("call", 0) if base[0] == "raise" else base
    others = len(ctx.opps) - 1                           # everyone still in besides the raiser
    callers = sum(1 for p in ctx.opps if p["bet"] == ctx.current_bet) - 1
    strong = ctx.raiser_type() == "loose" or callers > 0 or ctx.hand_key in PREMIUM_3BET
    add = THREE_BET_ADD_STRONG if strong else THREE_BET_ADD
    target = ctx.current_bet * (1 + add) + ctx.bb * THREE_BET_EXTRA_BB * others
    return "raise", ctx.raise_to(round(target))


def guard_facing_raise(ctx, base):
    """One normal-sized raise in front of us: call inside the defend range, fold outside.
    After our own 3-bet, a re-raise is answered only with FOUR_BET_CALL hands."""
    if not DEFEND_BLINDS or ctx.to_call == 0:
        return base
    three_bet_to = ctx.mem.get("three_bet_to")
    if three_bet_to is not None and ctx.current_bet > three_bet_to:
        return ("call", 0) if ctx.hand_key in FOUR_BET_CALL else ("fold", 0)
    if not single_raise_spot(ctx):
        return base                                      # 3-bet pots / shoves: leave to base
    if base[0] == "raise":
        return base                                      # our 3-bet guard already decided
    gate = DEFEND_GATE.get(ctx.position, 0.15)
    if ctx.rank_fraction <= gate and ctx.to_call <= DEFEND_MAX_CALL_BB * ctx.bb and ctx.to_call < ctx.me["stack"]:
        return "call", 0
    return "fold", 0


def guard_continue(ctx, base):
    """Base wants to call a flop/turn bet: only if we can realistically continue."""
    if not CONTINUE_CHECK or base[0] != "call" or ctx.street not in ("FLOP", "TURN") or ctx.to_call == 0:
        return base
    cat = made_category(ctx)
    if cat >= 2 or (cat == 1 and pair_is_decent(ctx)):
        return base
    if draw_outs(ctx) >= MIN_DRAW_OUTS:
        return base
    # Weak holding: demand a big equity cushion, bigger vs an aggressive bettor.
    bs = ctx.bettor_stats()
    extra = AGGRESSOR_EXTRA if bs.get("aggression_factor", 0) >= AGGRESSIVE_AF else 0.0
    # Reuse the base evaluation: keep supplied ranges, side-pot accounting and
    # the caller's sampling seed instead of running a second uniform simulation.
    required = ctx.required_equity
    if required is None:
        required = ctx.to_call / (ctx.pot + ctx.to_call)
    equity = ctx.equity
    if equity is not None and equity >= required + CONTINUE_MARGIN + extra:
        return base
    return "fold", 0


def guard_shove_cap(ctx, base):
    """Base shoves on a paired / three-flush board without the goods: cap at pot."""
    if not SHOVE_CAP or base[0] != "raise" or ctx.street == "PREFLOP":
        return base
    amount = base[1]
    if amount < ctx.max_to or not dangerous_board(ctx) or we_have_the_nuts_ish(ctx):
        return base
    pot_raise = ctx.raise_to(ctx.current_bet + ctx.pot + ctx.to_call)
    if pot_raise >= ctx.max_to:
        return base                                      # pot-sized is all-in anyway
    return "raise", pot_raise



# ---------------------------------------------------------------------------- entry point
def make_decision(state, player_id, opponent_stats=None, *, opponent_ranges=None, **kwargs):
    """Apply upstream guards while preserving the structured Decision contract.

    Match-objective overrides and evaluator fallbacks remain authoritative.
    Guards work on action tuples internally; callers always receive a Decision
    retaining the base evaluation, uncertainty, and diagnostic information.
    """
    base = strategy.make_decision(
        state, player_id, opponent_stats, opponent_ranges=opponent_ranges, **kwargs
    )
    if base.reason_code in {
        "secured_match_lead", "terminal_match_call", "terminal_match_fold",
        "evaluation_error", "no_opponents",
    }:
        return base
    try:
        ctx = Ctx(
            state, player_id, opponent_stats,
            legal_actions=base.diagnostics["legal_actions"],
            equity=base.diagnostics.get("policy_equity"),
            required_equity=base.diagnostics.get("required_equity"),
        )
    except Exception:
        return base
    if not ctx.opps:
        return base

    final = base.as_tuple()
    changes = []
    try:
        guards = ((guard_open_or_fold, guard_three_bet, guard_facing_raise)
                  if ctx.street == "PREFLOP" else (guard_continue, guard_shove_cap))
        for guard in guards:
            updated = guard(ctx, final)
            if updated != final:
                changes.append({"guard": guard.__name__, "before": list(final),
                                "after": list(updated)})
            final = updated
        action, target = final
        # A new heuristic must not bypass closed raising rights or stack bounds.
        if action not in ctx.legal["actions"]:
            raise ValueError(f"Guard proposed unavailable action: {action}")
        if action == "raise" and (
            type(target) is not int
            or not ctx.legal["min_raise_target"] <= target <= ctx.legal["max_raise_target"]
        ):
            raise ValueError("Guard proposed a raise outside legal bounds")
        if action != "raise" and target != 0:
            raise ValueError("Only raise actions accept a target")
    except Exception as exc:
        print("leak_guard error:", exc)
        return replace(base, diagnostics={
            **base.diagnostics,
            "leak_guard": {"status": "rejected", "error": str(exc)},
        })

    if final[0] == "call":
        ctx.mem["called"].add(ctx.street)
    if final[0] == "raise" and ctx.street == "PREFLOP":
        if not ctx.mem["raised_pre"] and single_raise_spot(ctx):
            ctx.mem["three_bet_to"] = final[1]
        ctx.mem["raised_pre"] = True
    if final == base.as_tuple():
        return base
    print(f"leak_guard: {ctx.street} {ctx.position} {base.as_tuple()} -> {final}")
    return replace(
        base, action=final[0], raise_target=final[1], reason_code="leak_guard_override",
        diagnostics={
            **base.diagnostics,
            "position_modeled": ctx.street == "PREFLOP",
            "leak_guard": {"status": "applied", "position": ctx.position,
                           "base_reason_code": base.reason_code, "changes": changes},
        },
    )
