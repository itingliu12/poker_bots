# j_poker_bot/evaluate_hand.py — thin re-export so poker_ai.py keeps its import.
# Makes the repo root importable whether you run `python bot_client.py` from this
# folder or `python -m j_poker_bot.bot_client` from the root.
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from feature.evaluate_hand.hand_score import card_key, card_label, best_score, score_five, hand_name  # noqa: E402,F401
from feature.evaluate_hand.count_suits import count_suits, count_ranks, flush_info, remaining_deck  # noqa: E402,F401
from feature.evaluate_hand.evaluate_pair import preflop_class, preflop_equity, evaluate_pair, estimate_equity  # noqa: E402,F401

# Structured preflop results for strategy; existing float-returning APIs remain available.
from feature.evaluate_hand.preflop_evaluator import strategy_handoff  # noqa: E402,F401

# One shared range-aware evaluator covers flop, turn, and river.
from feature.evaluate_hand.postflop_evaluator import evaluate_postflop  # noqa: E402,F401
