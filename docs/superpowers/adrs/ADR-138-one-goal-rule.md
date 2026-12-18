# ADR-138: One goal rule, with one home and a gate

| Field | Value |
|---|---|
| **Date** | 2026-12-01 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner); refactor cycle 6 (PR-S216), spec r6 and plan r9 with their addenda |
| **Review record** | independent reviews A, B and C of the spec, the plan and the implementation |
| **Amends** | ADR-018 (an own goal counts by its result) |

## Context

Each reader of a goal kept its own copy of the goal rule. The copies differed on penalties, direct free kicks, own goals
and the shoot-out, so each difference moved a model's training targets.

## Decision

1. **The home** is `silly_kicks/spadl/_goals.py`. `goal_mask`: a `shot`, `shot_penalty` or `shot_freekick` row with
   result `success` (it reads `type_id`, else `type_name`, and `result_id`, else `result_name`; a missing result is no
   goal). `owngoal_mask`: any row whose result is `owngoal`, with no type gate. `match_goal_counts`: the goals per team
   of one match; a team spelled two ways is one team (ADR-019). `scoring_team_keys`: the team each row's goal counts
   for, which `match_goal_counts` and the ghost score lookup read.
2. **The match rows.** `in_match_mask` and `SHOOTOUT_PERIOD`: a row is in the match when its period is present and is
   not the shoot-out (period 5). The game state, `goalscore` and its atomic twin, the match outcome and the
   win-probability state and fit read it; a shoot-out row holds the end state of the match.
   The Gradient Sports converter writes period 5 for a shoot-out; `to_spadl_ltr` turns period-5 rows by role, by type.
3. **Missing ids** (owner rulings 134, 135, 143 and 144): a goal on a row with no team counts for no team; a row with no
   period is out of the match; a row with no team has no side, so its game state and its `goalscore` values are missing.
4. **Two named narrowings** (ruling 3) stay as named filters on the rule: the reference xT counts open-play shot goals
   (`xthreat/_grid.py`), and defensive credit's goal is an open-play shot goal (`defensive_credit/_orchestration.py`).
5. **The shot rules of defensive credit** (ruling 4) apply to the shot class only (`_is_shot`).
6. **A script** imports the masks from `silly_kicks.spadl._goals`; the gate scans `scripts/` as it scans the library.
7. **The ELASTIC goal event** is off (owner ruling 139); a goal's end frame comes after the solve (ADR-093).
8. **The gate**, `tests/spadl/test_goals.py`: `test_the_goal_rule_has_one_home` fails on a private copy of the goal or
   own-goal rule in `silly_kicks/` or `scripts/`, and `test_the_shootout_rule_has_one_home` fails on a private
   shoot-out test. Each stated exception names its reason and covers one expression (path, function, expression): a
   converter makes the own-goal rows (ADR-001); the atomic encoding reads the goal atoms that the conversion makes from
   the home.
9. **The match-context lookups** (owner rulings, 2026-12-01). The ghost-GK and ghost-outfield models and the causal
   census read the score and the phase per `(game_id, period_id, time_seconds)`: a goal of an earlier period counts,
   one of the same period counts from its time, one of a later period does not, and a shoot-out row is no goal.
   Each goal counts for the team that `scoring_team_keys` names (item 1): a row with no team counts for no team, and
   a goal of any team other than the home team counts against it. Games are keyed by `canonical_id`. The two
   models declare `match_context_revision` (`REVISION_CONTRACT_KEYS`, ADR-050 amendment);
   `tests/tracking/test_match_context_revision_gate.py` pins the lookups' outputs per revision. xCross kept
   a lookup with no period, `_build_score_lookup_v1`, until its own refit: on 7 IDSSE matches the new lookup moved its
   default bundle's predictions by up to 0.037 (99th percentile 0.012; base rate 0.038). That refit came with 4.159.0
   (ADR-146). Since then xCross reads `_build_score_lookup` in training and in serving, its fits declare
   `match_context_revision`, and the old lookup is gone. Its score was wrong at 54,782 of 115,618 possessions (47%)
   of 108 SkillCorner matches: it counted a goal of one half in the other too, and it read goals of the type `shot`
   alone, so no penalty and no free-kick goal.

## Alternatives considered

| Option | Why not |
|---|---|
| A goal column from the converters | Every converter and every stored table changes; the masks need no new column |
| A gate on the name columns only | Most readers use the id columns (`type_id`, `result_id`) |

## Consequences

- Not byte-identical: the game state, `goalscore`, the VAEP values and labels change in a match with an own goal, a
  shoot-out or a row with no team; a VAEP model fitted with `goalscore` must be fitted again; the win-probability and
  match-outcome models are refit in the same release.
- The ghost-GK and ghost-outfield models are refit in the same release, on the data they were fitted on (item 9);
  4.144.0's "Retrains owed" stays open for them and xCross. A ghost artifact fitted before item 9 refuses to load.

## Limits

The gate does not see an integer literal for a result or a type, a goal decided across two functions, the result alone
standing for a goal, a column name built at run time, or a rule written inside a pandas `query` or `eval` string (none
exists in `silly_kicks/` or `scripts/` today). The revision gate's probe holds no scored row with no team or of a
third team; the lookups' rule tests hold both.
