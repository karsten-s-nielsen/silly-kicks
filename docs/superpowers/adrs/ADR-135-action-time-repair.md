# ADR-135: Each action time is the action's moment, or the row says it is not

| Field | Value |
|---|---|
| **Date** | 2026-11-18 (recorded at `d6bb375b`); rebuilt on `main` in the 4.144.0 release refit, 2026-11-30 |
| **Status** | Accepted; decisions 5 and 9 superseded by ADR-138, decision 4 partly; decision 6 and decision 4's order-only lookup filter dropped at the merge of `main` 4.150.0 (see the amendment at the end) |
| **Deciders** | Karsten Nielsen (owner): rulings R29-R64 of the action-time repair directive (`2026-11-18-action-time-repair-supervisor-directive-C.md` in the owner's shared reviews folder) and the later rulings R83-R107 of that cycle; scope and design delegated to the supervisor. The rebuild on `main` adds the owner rulings of the refit's execution that touch this record (refit spec `docs/superpowers/specs/2026-11-20-release-refit-4144-design.md`, section 14: rulings 99, 103 and 104) |
| **Review record** | independent reviews A and B of the spec (six rounds), the plan, and the implementation (`2026-11-18-action-time-repair-*` in the owner's shared reviews folder); the refit's A, B and C reviews of the rebuild (`2026-11-2*-refit-4144-*` in the same folder) |
| **Amends** | ADR-133 (decision 6, the SkillCorner restart rows), ADR-132 (item 6, the wheel ship rule), ADR-031 (the DFL parser port), ADR-050 (the declared-constant registries), ADR-130 (the SkillCorner stoppage spans) |

## Context

The 4.144.0 release refit (PR-S209) trains xShot, xCross, ghost-GK, ghost-outfield and the corner models on the
staged GS, SkillCorner and idsse actions. Its supervisor found that many staged action times were not the moment of
the action, and that nothing in a row said so:

- A SkillCorner restart was typed onto the first possession after it (51,874 rows in 879 matches); 4.144.0 (ADR-133
  decision 6) moved that row to the end of the possession. A restart whose first possession is the other side's gave
  no row at all (42 % of the corners). The time, the place and the team of these rows were the receiver's.
- idsse event times are the annotators' clock, not the tracking frame; ELASTIC alignment was available and unused.
- The score and phase inputs of the ghost and xCross features keyed on `time_seconds` only, which is
  period-relative, so a first-half goal or set piece reached a second-half query at a smaller clock time.
- Each reader of the score kept its own copy of the goal rule, and the copies differed.

The first implementation (`d6bb375b`) was not merged. The refit rebuilt it on `main`, after 4.145.0 shipped without
it, so the library texts that name the last release without the repair name 4.145.0.

## Decision

1. **`time_source`** is a SPADL column (`object`, never missing) with the closed vocabulary `TIME_SOURCE_VALUES`:
   `"event"` (the provider's event time), `"tracking"` (a frame time: SkillCorner, Gradient Sports), `"elastic"`
   (an idsse event time aligned by ELASTIC), `"kick"` (a SkillCorner restart or penalty with the kick measured in the
   tracking), `"placeholder"` (a derived restart whose time is the receiver's reception minus 0.02 s), `"order_only"`
   (a derived restart with no first possession: its time keeps the row order only) and `"derived"` (a dribble
   between two rows). `is_order_only` and `is_time_unmeasured` (`placeholder` or `order_only`) are the predicates.
   `_finalize_output` refuses a missing or unknown value.
2. **SkillCorner restart and penalty rows.** Each restart of the four types (corner, free kick, goal kick,
   throw-in) and each penalty is a derived row of its own, for the side the marker names, with no player (R40); the
   first possession keeps the type of its own action. The row's place is the rule point of its type, its end the
   first possession's start, its result whether that possession is the taker's side. The stable key of a SkillCorner
   row is `(game_id, original_event_id, action_provenance, restart_kind(type_id))` (spec section 4.18).
3. **`sync_action_times`** is the time step that the loader runs once per match with frames: ELASTIC on the
   `"event"` rows; the corner and penalty kick inside its restart gap (`restart_gaps`) from the ball's rest and
   release; the dribble midpoint; a chronological sort and renumbering. The events-only build is the full build
   before the step (spec section 4.10).
4. **The score and phase lookups take the period** (R51): their callback is `(game_id, period_id, time_seconds)`.
   An `"order_only"` row opens no phase window and ends none (R50).
5. **One goal rule** (R52), `spadl._goals.goal_mask` / `owngoal_mask`: a successful shot, penalty or direct free
   kick, and an own goal on any type (for the other team). The VAEP labels, the win-probability state and the score
   lookup read it; a shoot-out row (period 5) is no goal of the score. The readers that R83, R88, R92 and R95 add:
   `add_game_state`, the `goalscore` feature and its atomic twin, the VAEP formula, the coordination event windows,
   the atomic conversion and the match-outcome census. The ELASTIC goal termination that R98 woke is off for every
   goal (owner ruling 139): its end frame came seconds late, so `tracking/_elastic_sync.py` reads no goal rule until
   a measured repair makes that frame right. The Gradient Sports
   converter puts the shoot-out in period 5, with no location (R89, R93). R99-R107 move five scripts onto the shared
   rule and make a period-5 row no part of the match in `compute_match_outcome` (shots, goals, team count) and in the
   win-probability fit and state (score, cards, clock); a shoot-out row holds the end state of the match with a
   leverage of 0. The per-match goal count `spadl._goals.match_goal_counts` counts a team spelled two ways (366 and
   `"366"`, ADR-019) as one team, under its first spelling; the win-probability and match-outcome training records
   of 4.149.0 read it. The shoot-out rule has one home, `spadl._goals.in_match_mask` and `SHOOTOUT_PERIOD`: every
   reader uses them, and `tests/spadl/test_goals.py::test_the_shootout_rule_has_one_home` fails on a private copy. A
   row with a missing period is out of the match (owner ruling 135), and a goal on a row with no team counts for no
   team (owner ruling 134).
6. **The SkillCorner running score** (R56): where the provider's `team_score` / `opponent_team_score` are on the
   native rows (the converter's `preserve_native` list), the score lookup reads them, with the new score in effect
   from the native row after the first higher one; a decrease or a missing value falls back to the goal rows.
7. **The penalty and direct free-kick shot rows** (R57, R58; owner rulings 103 and 104): the idsse `Penalty` event
   is a `shot_penalty` row typed from its nested shot, and an idsse `FreeKick` event whose nested `ShotAtGoal` holds
   an outcome is a `shot_freekick` row with the shot's result. The DFL parser reads the outcome under
   `Penalty > ShotAtGoal` and `FreeKick > ShotAtGoal` (R63, widened by ruling 104 to
   `event_type in ("Penalty", "FreeKick")`; an owner-ruled exception to the no-touch rule of the event block; the
   parser now differs from the luxury-lakehouse parser at `0efac60` here). A `Penalty` or `FreeKick` with a nested
   shot and no outcome (bronze from a parser of silly-kicks 4.145.0 or earlier) keeps its old reading: the penalty is
   excluded with a warning, the free kick keeps its type and warns with its event ids.
8. **Readers of an action's time** take no window at an `"order_only"` row (R54: the VAEP `"time"` labels,
   `retains`, the turnover anchor, packing, the team-metrics spells, the possession carve-out, the coordination
   windows) and no frame at an unmeasured shot (R58). The producer `run_tracking_features` drops the frame pointer of
   an unmeasured row and blanks every family column on it (R45, R50). The library xG's tracking scene
   (`silly_kicks/xg/_scene.py`, `shot_scenes_from_frames` and `shot_frames`; ADR-136) is a reader too: it reads the
   last frame at or before the action's own time, within `XGConfig.link_tolerance_s` (owner ruling 99), and none at a
   shot whose time is unmeasured (R58; found by the release sweep, W8 Task 8.1 Step 4b).
9. **A pre-repair artifact warns** (R55): the ghost-GK, ghost-outfield and xCross contracts declare
   `match_context_revision = 1.0` from a third registry, `REVISION_CONTRACT_KEYS`; an artifact without it loads with
   `PredatesDeclaredConstantWarning`. The tag is bumped by hand. The gate
   `tests/tracking/test_match_context_revision_gate.py` pins the lookups' outputs on a fixed probe per revision (R67),
   so a change of those rules fails CI until the tag and its pin move.
10. **The wheel xShot and xCross ship the public arm** (R38, R49): the campaign's `ship_variant` forces it; the
    paired rule's own verdict is recorded as `rule_verdict` / `rule_why` and reported at adoption (bar A17).

## Alternatives considered

| Option | Why not |
|---|---|
| Keep the restart on the first possession, with its time moved to the reception | The place and the team stay the receiver's; 42 % of corners still give no row |
| Infer the taker from the tracking (R40) | The tracking gives no reliable taker in this cycle; a wrong taker is worse than none |
| A per-row confidence instead of a closed vocabulary | A reader needs a rule it can test (`is_order_only`), not a threshold it must choose |
| Keep each reader's goal rule | The copies disagreed on penalties, direct free kicks and own goals |

## Consequences

- Not byte-identical: `score_differential`, `score_diff` and `phase` change on every provider (R51, R52); the
  SkillCorner and idsse action tables change rows and times; the 15 ghost-GK, ghost-outfield and xCross artifacts and
  the corner models are refit (refit spec section 6).
- The bronze of an idsse match with a penalty or a direct free-kick shot gains the outcome columns, which changes its
  column order; every caller of `parse_dfl_events`, the lakehouse bronze among them, sees it at its next upgrade.
  Stored bronze keeps its old rows and warns at conversion.
- A pre-repair ghost-GK, ghost-outfield or xCross bundle warns at load until it is refit.
- The `ragnarok` working tree rewrites the parser's nested-child loop; its rebase must carry the R63 rule as ruling 104
  widened it.

## Limits

The limits of the action-time spec, section 9: SkillCorner kicks are measured for corners and penalties only; the
place of an unmeasured restart is a rule point; restart rows have no taker; a restart that a goal follows with no
possession between has no shot row; on SkillCorner a direct free-kick shot has no row (on idsse it is a
`shot_freekick` row, rulings 103 and 104); the gradientsports throw-in time is not measured; the running score lags
the kick-off reception (median 1.5 s); the revision tag is bumped by hand.

## Amendment (2026-12-03): the merge of `main` 4.150.0 (ADR-138)

Status stays **Accepted** for decisions 1-3, 7, 8 and 10. The merge of `main` at `eed73ced` (silly-kicks 4.150.0,
PR-S216) brings ADR-138, which holds decisions 5 and 9 and most of decision 4 in its own form. The owner's direction
for the merge: one form of each thing, and `main`'s form stands where `main` holds the part. Two parts `main` does not
hold: the owner left them out until a stage carries their columns (relayed by the supervisor, 2026-12-01). They are
dropped at the merge, recoverable at `93e3d38b`, and their destination is the re-stage and refit cycle.

- **Decision 4 (the lookups take the period)**: ADR-138 item 9. The lookups take `(game_id, period_id,
  time_seconds)` as decided here. The `"order_only"` filter inside the phase lookup is dropped: ADR-138 left it out,
  because the stages of `a65f102f` have no column for it (recoverable at `93e3d38b`; destination: the re-stage and
  refit cycle). The order-only rule of the other readers (decision 8) stands.
- **Decision 5 (one goal rule)**: ADR-138, `spadl._goals` with `scoring_team_keys`. A goal on a row with no team
  counts for no team in every reader, and the own-goal flip reads the teams through `_id_keys`. The Gradient Sports
  shoot-out rule is ADR-138's: every row after the last period's `END` is period 5, and only a position equal to the
  `END` row's is no position. This branch's rule (a penalty kick after the period-4 `END` moves the rows) is
  recoverable at `93e3d38b`. It is not taken over: the owner kept ADR-138's rule (2026-12-04, the converter cycle), and
  the two rules give the same rows on all 64 Gradient Sports matches (measured from code).
- **Decision 6 (the SkillCorner running score)**: dropped. ADR-138 left the running-score path out of the lookups
  (recoverable at `93e3d38b`, `_running_score_changes`; destination: the re-stage and refit cycle). The converter
  still carries `team_score` / `opponent_team_score` on the native rows (`preserve_native`), and the pining build
  keeps them in the stage, so that cycle can read them.
- **Decision 9 (a pre-repair artifact warns)**: ADR-138 and the ADR-050 amendment of 4.150.0. An artifact without a
  declared revision key refuses; `legacy_override=True` loads it with `PredatesDeclaredConstantWarning`. xCross
  declares no revision key: it keeps its trained lookup (`_build_score_lookup_v1`) until its own refit.
