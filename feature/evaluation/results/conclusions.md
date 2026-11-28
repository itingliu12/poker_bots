## Conclusions

*Written from the experiments run on 2026-11-28 (15 configs in `feature/evaluation/configs/`,
code as merged up to PR #20). Every figure below is taken from the tables and comparisons
above; revise this section if the experiments are re-run or strategies change.*

**The method works as intended.** In `aa_sanity`, two identical bots finished exactly
level on every one of the 20 seeds, and every experiment was reproduced row for row in a
second, separate run (`validation/reproducibility.md`).

### How to read BB/100 here

The raising strategies take whole stacks quickly, so their games end early: about 30 hands
per game in `field_staged` and 43 in `field_street`, against 97 for the non-raising baseline
in `field_baseline`. BB/100 divides by hands played, so for a strategy that ends games fast it
is large and not comparable across experiments. **Chips won per game** (paired by seed) and
**game win rate** compare like with like, and the conclusions below rely on them first.

### Main result: the raising policy is a large, consistent improvement

The live bot's policy (`staged_bot`, `feature/ai_strategy/strategy.py`) against the old
non-raising baseline (`poker_ai`), same seeds, seats and opponents:

- **Four-player field** (`field_staged` vs `field_baseline`): +1,784 chips per game
  (95% CI +1,438 to +2,129), better on all 25 seeds; it finished chip leader in 83% of games
  against 30% for the baseline (+0.53, CI +0.41 to +0.65). Against the baseline with
  opponent stats on (`field_model`) the gain is the same size (+1,711 chips per game).
- **Same table** (`head_to_head_upgrade`): +3,292 chips per game (CI +2,933 to +3,651),
  better on all 25 seeds; chip leader in 87% of games, the old bot in 4%. The old bot is
  profitable in every experiment without a raising Team J bot, but lost here (-104 BB/100,
  CI -132 to -76).
- **Heads-up against the raise bot** (`heads_up_raise_bot_staged` vs `heads_up_raise_bot`):
  +203 chips per game (CI +64 to +341). The game win rate rose from 79% to 86%, which is
  not significant (+0.07, CI -0.02 to +0.16).

The raising policy raised in about 13% of its decisions. In the field experiments it folded
more than the baseline (18% to 20% vs 11% to 14% of decisions) and went to showdown less
often (39% to 42% vs 54% to 59% of hands)
and won a similar or slightly higher share of those showdowns (57% to 60% vs 55%). It wins more pots before showdown and
bigger pots when it is ahead, which is the gap the previous report identified ("it never
raised").

### The two raising strategies

The street-by-street bot (`street_bot`, `feature/ai_strategy/j_poker_bot_peter.py`) also
clearly beats the old baseline in the field (+1,254 chips per game, CI +908 to +1,600,
better on 24 of 25 seeds). It loses to the staged policy in both direct tests:

- same seeds, separate fields (`field_street` vs `field_staged`): -529 chips per game
  (CI -892 to -166), better on only 3 of 25 seeds;
- same table (`head_to_head_ai_strategies`): -1,000 chips per game (CI -1,674 to -326),
  chip leader in 35% of games against 60% for the staged policy.

Heads-up against the raise bot it beat the old baseline on BB/100 but not on chips per game
(+23, CI -127 to +172). It is also about four times slower (54 to 74 ms per decision against
14 to 17 ms) and was refused more often (24 to 26 short all-in raises per field experiment, vs
6 to 9 for the staged policy). **The staged policy, which `bot_client.py` already uses, is the
better of the two.**

### Opponent model

- **Old baseline:** with the current code, opponent stats no longer give a significant gain:
  +3.6 BB/100 in the field (CI -4.5 to +11.7) and +2.2 at the same table (CI -7.2 to +11.5).
  The 2026-11-16 report measured +7.9 (significant). The bot has changed since: it now uses
  the shared postflop evaluator, and the stats are frozen at the start of each hand
  (`historical_stats()`, as `bot_client.py` passes them). Both changes come from teammates'
  updates, so the earlier figure no longer describes the current bot.
- **Staged policy:** in the field the difference is not significant (+38 chips per game,
  CI -150 to +226). At the same table (`head_to_head_staged`), the version with stats won
  480 more chips per game (CI +32 to +928) and was chip leader 12 points more often
  (CI +1 to +23), both just significant.
- **Street bot:** not significant (+132 chips per game, CI -84 to +349).

The model's effect is small and only clearly visible when both versions share a table.
Its size is far below the effect of raising.

### Monte Carlo sample budget

Raising the staged policy's postflop samples from 500 to 1,000 (`field_staged_1000`, the
change suggested in `feature/monte_carlo/README.md`) made no significant difference in play
(+9.6 BB/100, CI -28.1 to +47.2; chips per game -78, CI -193 to +37). Decision time rose
from about 15 ms to 24 ms. The extra precision measured by the Monte Carlo benchmark does
not show up in results against these opponents, so **500 samples is sufficient**.

### Opponents

- **raise_bot** wins the most hands (48% to 80%), because opponents often fold to its
  raises, but loses in every experiment with a raising Team J bot and wins only 42% to 51%
  of its showdowns.
- **call_station** reaches showdown in almost every hand; roughly break-even against the
  old baseline, clearly losing once a raising bot is at the table.
- **random** is the weakest strategy in every experiment (-106 to -217 BB/100).

### Live server

- **Recorded team logs:** 144 complete hands in four sessions. The team bot (`csc4444-bot-j`)
  was at +31.9 BB/100, with a 95% interval of ±138.8: far too few hands for a conclusion.
- **Live WebSocket runs** with the evaluation framework against the course server
  (Docker image of `ai-poker-server-master`) worked end to end. The staged policy played,
  raised with legal amounts, and every hand's chips balanced (`field_staged_ws`). The
  session lasted 5 hands, because the raise bot lost its stack and a player keeps its chips
  on the server between sessions.
- **The real `bot_client.py` could not play against this server build:** it stops on its
  first turn with `KeyError: 'current_bet'`, because this build does not broadcast that
  field (`field_staged_live`). The newer server build that the recorded logs come from does
  send it.

### Measurement checks

- **Reproducibility:** all 15 experiments were run twice in separate processes and matched
  in every game, hand, decision and rejection row. Three of them were interrupted and
  resumed, and still matched.
- **Chip accounting:** in every experiment, every hand conserved chips and stacks carried
  over correctly. `analyze_logs` was right in every hand checked: 141 live-log hands and
  1,941 engine-replay hands. The team parser `extract_game_log` was wrong in 4 and 341 of
  them, for the reasons in `validation/findings.md`.
- **Rejected actions:** every refused action was recorded once and replaced by a legal call.
  There were two causes: raising after a short all-in (all raising bots) and an engine quirk
  with a short big blind ("Cannot check while facing a bet", any bot in the small blind).

### Main recommendations

1. Keep `strategy.py` (the staged policy) as the live policy; it is the strongest strategy
   tested.
2. Leave the Monte Carlo budget at 500 samples.
3. Fix `bot_client.py` so it works without `current_bet` (fall back to the highest player
   bet), or always play on the newer server build.
4. Test the hand-range model (`RANGE_MODEL=on`) once `torch` is available. Every result here
   uses uniform opponent ranges.
5. Add stronger, adaptive opponents. Against these scripted bots, the raising policy's margin
   is very large.
