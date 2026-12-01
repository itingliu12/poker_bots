# Staged decision policy

`strategy.py` supplies the core policy. The live client and offline `staged_bot`
both call `leak_guard.make_decision`, which applies the guards brought in from
`main` and returns the same structured `Decision`.
`make_decision` owns the complete decision pipeline for all four stages:
it identifies the stage, collects context and legal actions, selects the evaluator,
applies configured rules, and returns a `Decision`. Evaluators supply numerical
data only. There are no separate per-stage decision functions or alternate
return-format wrappers.
`j_poker_bot_peter.py` and the older `j_poker_bot/poker_ai.py` are separate policies.

## Interfaces

```python
from feature.ai_strategy.leak_guard import make_decision

result = make_decision(state, player_id, opponent_stats,
                       opponent_ranges=ranges, samples=500, seed=42)
print(result.action, result.raise_target)
print(result.reason_code)
print(result.to_payload())

# Only consumers requiring a tuple (such as the evaluation runner) convert it:
action, raise_target = result.as_tuple()
```

`raise_target` is the total street bet, not extra chips. `make_decision` always
returns a `Decision`; the former `make_decision_result`, `choose_action`, `decide`,
and `detailed` option have been removed. Callers now use the single interface.

The client prints a JSON decision record containing the reason, policy name,
evaluation metadata, and diagnostics before submitting an action. Existing raw
broadcast CSVs are unchanged. Evaluator failures also produce logger warnings.

`StrategyConfig` and `StageConfig` are frozen configuration objects. Pass a
configuration using `config=...`; use `dataclasses.replace(DEFAULT_CONFIG, ...)`
to derive one. Defaults retain the existing thresholds and sizing settings.
A configuration name is recorded with each decision for reproducibility.

## Guards merged from main

The upstream guard layer adds position-dependent preflop opening and defense,
three-bet/four-bet rules, flop/turn continuation checks, and a dangerous-board
shove cap. Its tuning constants remain the upstream first guesses.

The merge adaptation preserves structured decisions and checks every proposed
action against the base policy's legal contract. Guards cannot override secured
match leads, terminal match decisions, or evaluator-error fallbacks. Continuation
checks reuse the base equity, supplied ranges, side-pot price, and sampling seed;
there is no second uniform-range evaluation. Changed decisions retain their base
evaluation and record the responsible guards in `diagnostics.leak_guard`.
Per-player guard memory is cleared when a client or offline match starts.
Opening raises and actual three-bet targets are tracked separately, so an
opponent's response to an opening raise does not activate four-bet defense.
Single-raise detection also accounts for hero's already committed street bet.

## Fixed 100-hand match objective

The default policy is `staged_v3_match_first`: maximize the chance of sole first
place at the end of hand 100. This is different from maximizing average chips.
`StrategyConfig.match_hands` defaults to 100. Explicit snapshot metadata
`match_total_hands` supplies the actual match limit (the offline runner adds it).
Set `match_hands=None` to disable the deadline rules for knockout play or a
baseline comparison. Missing or out-of-range hand numbers disable match rules
rather than treating an unknown snapshot as the final hand.

Two bounded improvements supplement the ordinary policy:

1. **Secured lead:** reserve one big blind per remaining hand, assume every
   currently committed chip is lost, and check whether the remaining stack is
   still strictly greater than all other chips combined. If so, checking when
   free and otherwise folding secures first place under this repository's fixed
   blinds, no-ante, no-rebuy rules. A small current lead does not qualify. The
   guarantee does not apply to escalating blinds, antes, new chip injections,
   or a different stopping rule.
2. **Closed final-hand call/fold:** if calling ends all betting and raising is
   unavailable, score both alternatives against the same simulated opponent
   hands and runouts. Rebuild each action's side pots, apply integer payouts
   including odd-chip order, and compare final stacks against *every* player,
   including folded players. Prefer sole-first probability, then shared-first
   equity, then expected final chips. Exact enumeration has no sampling error;
   sampled comparisons use paired uncertainty and a conservative bounded metric
   margin. If folding cannot produce sole first and a sampled call can, the
   call provides a positive winning chance under the supplied ranges. Ambiguous
   sampled comparisons retain the base policy.

The terminal path requires contribution totals and `payout_order`. It supports
preflop all-ins by sampling full boards instead of using the starting-hand table.
Ordinary preflop decisions still use the table. All-in opponents can be detected
from public stacks; the engine's optional `call_ends_hand` flag also identifies
closed calls. Raises and open betting sequences retain the ordinary rules:
no fold-equity or future opponent-response probabilities have been invented.

Match diagnostics record the deadline, remaining hands, public stacks, protected
stack bound, and any terminal outcome estimates. Reason codes include
`secured_match_lead`, `terminal_match_call`, and `terminal_match_fold`.
These targeted changes are not a complete finite-horizon poker solver.

## Adding future betting value later

A continuation-value implementation would evaluate each legal action and a
small set of raise sizes by simulating opponent responses, future board cards,
and subsequent decisions. It would score terminal match states with 1 for sole
first and 0 otherwise, keeping a separate tie rule. A bounded rollout search or
trained value model could estimate unfinished branches. Opponent response
probabilities and a validated continuation policy are necessary; showdown equity
alone cannot supply those values. Validate on held-out 100-hand matches and
report first-place rate separately from average final chips and bust rate.

## Public engine contract

The local server snapshot now contains:

- Each player's `hand_contribution`: total chips committed during the hand.
- `pots`: layers with integer `amount` and `eligible_player_ids`.
- `legal_actions`: `actions`, `min_raise_target`, and `max_raise_target`, for
  the current actor. Bounds include a legal short all-in when applicable.
- `legal_actions.call_ends_hand`: whether calling guarantees settlement without
  another betting decision (a conservative public guarantee).
- `payout_order`: player IDs clockwise from the dealer, for exact odd-chip payouts.

The engine accounts for raising reopening rights and whether an opponent can
still act. The bot respects this contract instead of reconstructing those rights.
Validation rejects malformed state rather than disguising it as an evaluator error.

The engine is a separate nested Git repository at `ai-poker-server`. Its engine
and pot helper changes must accompany the bot changes to provide the new fields.
The required changes are also bundled in [the server patch](../../patches/README.md).
The server's dependency-free pot helper mirrors `feature/evaluate_hand/pots.py`
so the server can still run independently.

When total contributions are present, strategy projects hero's immediate call
and rebuilds the pot layers. Folded contributions remain in the amounts but
folded players cannot win. Pots hero cannot win are excluded from the call
comparison. No future opponent contributions are assumed.

Postflop, each joint opponent-hand/runout sample is scored separately for each
pot. Opponents outside a given pot are still sampled as card blockers. Results
include `pot_equities`, `expected_payout`, and `payout_standard_error`; showdown
win/tie/loss statistics continue to describe the full opponent field. Payouts
use fractional expected shares. Terminal match outcome metrics separately use
integer payouts and the engine's deterministic odd-chip rule.

Outside the closed final-hand path, preflop remains a random-hand table approximation: each pot's equity uses its
eligible opponent count. It does not condition on supplied opponent ranges or
cards held by ineligible opponents. That method is labeled in the payload.

Old snapshots still work. Missing legal contracts use `legacy_approximation`;
missing total contributions use `legacy_single_pot`. Explicit pots without
contributions are supported only for a free decision, since an accurate call
projection requires contribution totals. Partial or inconsistent contributions
raise errors rather than silently falling back.

## Evaluation and limitations

`evaluate_preflop_data` is the new action-free interface. The historical
`evaluate_preflop` / `strategy_handoff` advice interfaces remain available to
legacy callers; the staged policy does not use their suggested actions.

Exact/sampled method, sample counts, sampling error, and budget exhaustion are
preserved in detailed postflop results. Sampling error does not quantify the
accuracy of an opponent range. A fixed seed reproduces sampling when the sample
budget completes before the wall-clock deadline. No unvalidated confidence
threshold has been added to the action policy.

Position and future betting sequences remain outside the ordinary policy. Side-pot
accounting improves the immediate call comparison; it does not simulate the
expected value of raises or subsequent betting. Existing thresholds have not
been optimized, and these changes do not establish improved competitive results.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s feature/evaluation/tests
```

Regression coverage includes folded contributions, unequal all-ins, per-pot
ties, blocker collisions, legal short raises, betting that has not reopened,
timeouts, metadata preservation, and engine acceptance of advertised actions.

Reproduce the paired 100-hand smoke comparison (scripted field, no live server):

```sh
.venv/bin/python scripts/benchmark_match_objective.py --seeds 4
```

The pre-guard-merge artifact `reports/match_objective_100.json` records 16 games per policy on four fresh seeds
and all seat rotations. Both modes finished first in 14/16 games, with zero
illegal hero actions. Deadline mode used the secured-lead rule 854 times and
finished with fewer average chips, illustrating that first place and chip
expectation differ. This small field did not establish an improved win rate.
The separate terminal-call regressions verify objective changes analytically.
