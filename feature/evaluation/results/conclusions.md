## Conclusions

*Written from the experiments run on 2026-11-16 (configs in `feature/evaluation/configs/`).
Every figure below is taken from the tables above; revise this section if the
experiments are re-run or strategies change.*

**The method works as intended.** In `aa_sanity`, two identical bots finished exactly
level on every one of the 20 seeds, which confirms that a seed deals the same cards
regardless of the strategies and that seat rotation cancels card luck.

**Opponent statistics give the Team J bot a modest, consistent gain against these
opponents.** With everything else fixed, turning the opponent model on improved the
bot by +7.9 BB/100 (95% CI +1.2 to +14.6, better on 19 of 25 seeds) in the four-player
field, and by +10.2 BB/100 (95% CI -0.4 to +20.7, better on 16 of 25 seeds) when both
versions sat at the same table. The first result is significant, the second just misses,
and both point the same way. The likely size of the gain is roughly +8 to +10 BB/100.
The model did not significantly change how often the bot finished a game as chip leader.

In the field experiments the model version folded less (11.3% vs 13.6% of decisions),
called more (33.6% vs 31.6%) and reached showdown more often (59.6% vs 54.2% of hands),
which fits its design (a lower call margin against loose or aggressive bettors such as
the call station and the raise bot). The head-to-head experiment did not show the same
shift, so this explanation is plausible but not confirmed.

### Strengths and weaknesses

- **team_bot / team_bot_no_model.** Profitable in every experiment: +12.3 to +39.8 BB/100,
  every 95% interval above zero. Heads-up it beat the raise bot by +39.8 BB/100 (CI +30.7
  to +48.9) and finished chip leader in 75% of games. It also had the highest showdown
  win rates (49% to 60%): it reaches showdown with stronger hands than its opponents.
  Weakness: **it never raised** in about 148,000 decisions. `poker_ai.choose_action`
  only returns check, call or fold, so the bot cannot bet its strong hands for value,
  bluff or protect a hand; against a call station that never folds, value betting is the
  main way to win, and the bot does not use it. The opponent model costs time: about
  5.0 to 5.4 ms per decision against 1.5 ms without it, because the statistics are rebuilt
  from the whole game history on every decision. That is still far below any time limit.
- **raise_bot.** Wins the most hands (48% to 58%), because opponents often check or fold to
  its raises, but has a low showdown win rate (42% to 45%). Results range from about
  break-even (field) to clearly losing (-32.5 BB/100 head-to-head, -39.8 heads-up). Its
  raises were rejected 27 times in total, every time by the server's rule that a short
  all-in does not reopen raising; it then falls back to calling, as it does on the live
  server.
- **call_station.** Reaches showdown in almost every hand and wins 43% to 46% of them. About
  break-even in the field experiments (CIs include 0), losing (-19.1 BB/100) at the table
  with both team bots.
- **random.** The weakest strategy in every experiment it played (-99.6 to -112.6 BB/100).
  It is useful only as a floor.

### Live-server data

The three recorded live sessions hold only 44 complete hands, too few for any conclusion.
They do confirm that the statistics pipeline handles real server logs. Analysing them
also found that `extract_game_log`'s `net` misses uncalled bets returned to the raiser
(5 of 44 hands), and an engine replay found that on `ai-poker-server-master`, which sends
no SHOWDOWN snapshot, it misses the closing call of hands that reach showdown (336 of
1922 hands). `analyze_logs.py` instead reads the stacks the server reports and was right
in every hand checked against independent truth (`validation/findings.md`).

### Measurement checks

- **Reproducibility.** Every config was run twice in separate processes: all games,
  hands, decisions and rejections were identical, and identical to the stored results.
  A run killed after 37 of 100 games and resumed matched an uninterrupted run, with no
  game duplicated or skipped (`validation/reproducibility.md`).
- **Rejected actions.** 28 actions were refused by the engine in the field experiments,
  all "A short all-in did not reopen raising" (27 by raise_bot, 1 by random), and each
  was replaced by a call. They are listed in each experiment's `rejections.csv`.

### Main recommendation

The clearest improvement to test next is letting the Team J bot raise (value bets when
its equity is high, at least against players the opponent model marks as loose). The
opponent model's effect is real but small next to that missing capability. The same
configs can measure any new version against the stored `field_baseline` and
`head_to_head` results.
