# ADR-147: The DFL action times from the tracking

| Field | Value |
|---|---|
| **Date** | 2026-12-19 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): the time step on the DFL actions, in the DFL reader. The supervisor of the cycle: the rule of the frames that do not cover a row, and no repair of the one episode in this release. |
| **Amends** | ADR-145 (the bridge gives the DFL actions); ADR-141 (an action that the frames do not cover); ADR-065 (the order of `action_id` after the step) |

## Context

The DFL events file and the DFL tracking keep two clocks. The time of an event is not the time of the frame that
shows it. The event time of a shot lies a median 0.8 s after the strike that the provider's own `CalculatedFrame`
marks, and no one shift of a period fits all families of actions.

Up to 4.159.0, the DFL actions kept the event clock. A feature that reads the frame at the time of an action read the
wrong moment of play. On the 7 DFL matches of the standing sample, 34 of the 155 shots with a `CalculatedFrame` lay
within 0.5 s of the frame of their `CalculatedFrame`.

SkillCorner and Gradient Sports do not have this fault. Their action times are native kick times (ADR-133). The
Gradient Sports times are the provider's own frame sync, within 0.067 s.

## Decision

The DFL branch of `bridge.to_actions(tables, frames)` sets the time of each DFL action from the frame that ELASTIC
aligns it to, and marks each row with the source of its time. The step is private to that branch.

### The step

`sync_action_times(actions, frames)` (`silly_kicks/tracking/_action_time.py`, not exported) has three rules:

1. ELASTIC (`align_events_to_frames`) runs once, on all rows of the match. A row with `time_source` `"event"` and a
   start frame takes the time of that frame, and its mark becomes `"elastic"`. A row with no start frame keeps its time
   and `"event"`.
2. A synthetic dribble (`"derived"`) takes the mean time of the rows before and after it.
3. The rows are sorted by period and time, ties by the old `action_id` (ADR-065), and `action_id` counts the rows
   again.

### The mark

`time_source` joins `SPORTEC_SPADL_COLUMNS`. The DFL converter sets `"event"` on each row before `_add_dribbles`, so a
dribble gets `"derived"`. After the step a row says `"elastic"`, `"event"` or `"derived"`.

### Where the step runs

- `to_actions(tables, frames)` returns the actions after the step. `to_actions(tables)` stays on the event clock.
- The events-only actions equal the full build's actions before the step. The full build's actions equal the step
  applied to them. One test pins both.
- The branch applies `on_pitch_view(frames, tables)` (ADR-148) to the frames that the caller gives. The seam is
  idempotent, so the times do not depend on whether the caller applied it.
- The step reads `x` and `y`. Smoothed frames give the same times, because `smooth_frames` writes additive columns.
- The loader passes the frames before the cap and before its preprocess. So a capped load gives the times of the full
  match.
- The SkillCorner and Gradient Sports branches do not call the step. A test pins that the frames do not move their
  times.

### The frames that do not cover a row

An action with no frame of its game and period within 1.0 s of its time is no event of the alignment. It gets no frame,
and it is no neighbour of the others. This holds in `align_events_to_frames`, `add_elastic_sync` and
`link_actions_to_frames_elastic`. In the step, such a row keeps its time and `"event"`, and it moves no other row.

- The bound is a private constant, `_COVER_SECONDS = 1.0` in `silly_kicks/tracking/_elastic_sync.py`. It is no field of
  the public `ElasticSyncParams`.
- The basis of the 1.0 s was fixed before any form was built. On the full frames of the 48 items of the standing
  sample, no DFL or SkillCorner action lies farther than 1.0 s from a frame of its period. 21 Gradient Sports actions
  do, each outside the frames and none linked.
- In the linker, an action that the frames do not cover keeps its `n_candidate_frames`. An action with no time keeps
  the rule of ADR-141.
- The cover reads the nearest frame time with `pd.merge_asof` per game and period. Frames with no `time_seconds` give
  `frame_id / rate`, the fallback of the alignment itself.

### The cases of the step

| Case | Result |
|---|---|
| The frames hold the match | rules 1 to 3 |
| The frames are given and hold no row of the match (another id form, or another match) | `ValueError` that names the game ids of both sides |
| `frames` is empty | `ValueError`: frames were given and hold no row of the match |
| A row has no start frame | its time and `"event"` |
| The frames do not cover a row | its time and `"event"`; it moves no other row |
| The actions hold more than one game | `ValueError`: the step reads one match |
| No frames (`to_actions(tables)`) | the event clock, each row `"event"` or `"derived"` |

The game ids are compared through `id_compat.canonical_id_series`, so 7 and "7" are one game. "DFL-MAT-J03WMX" and
"J03WMX" are not one game. The bridge gives the DFL `game_id` in the form of the typed tables, "DFL-MAT-...", for the
actions and the frames (ADR-146).

## Measured

The 7 DFL matches of the standing sample (8,575 actions):

- Marks: `"elastic"` 7,915, `"derived"` 569, `"event"` 91. 8,483 rows get a new time; 43 rows get a new place in the
  order.
- Shots with a `CalculatedFrame`, within 0.5 s of its frame: 34 of 155 on the event clock, 148 after the step. Within
  0.2 s: 20 on the event clock; after the step, 144 shots lie less than 0.2 s from the frame, and 1 shot lies exactly
  0.2 s from it (5 frames at 25 Hz). The library compares two times in whole microseconds (ADR-146), and there that
  shot lies on the bound.
- 175 of the 7,915 links lie more than 5 s from the event time, the largest 21.801 s. With the dribbles, 182 rows move
  more than 5 s. These are no defect of the step: of the 8 shot links that lie more than 5 s from the event time, 7
  lie within 0.5 s of the `CalculatedFrame` of the shot.
- The rule of the frames that do not cover a row, on the full frames of the 48 items, measured on the code of the
  step with and without the rule (before the other repairs of this release): 0 links go, 0 are new and 0 change (DFL
  7,915, SkillCorner 32,945, Gradient Sports 11,206 links). With the frames of this release, 7,915, 32,934 and 11,198
  actions take a link. On the 7 DFL matches with each period cut at
  its middle: before the rule, 801 of 3,823 rows after the cut took a frame; with the rule, 0. Before the rule, 78 of
  4,006 rows before the cut differed from the full frames (the largest by 75.4 s); with the rule, 0.

## Limits

- **The edge of the frames.** Within 30 s of an edge of the frames, a time can still differ from the time on the full
  frames. On the 7 cut DFL matches, 2 of the 177 rows within 30 s of the cut differ, the largest by 1.48 s (before the
  rule: 68 rows, the largest 55.8 s).
- **A period with no in-play state is one episode.** ELASTIC makes its episodes from the runs of frames whose
  `ball_state` is `"alive"`. An action of a period with no such run gets episode 0. The typed tables of SkillCorner and
  Gradient Sports hold no ball state, and the bridge makes none, so each of their periods is one episode. The stored
  frames of 4.157.0 said `"alive"` on each row, so there too each period was one run. On the full frames of this
  release on the standing sample, 1,762 of the 44,132 links of these two providers lie more than 5 s from the
  provider's own time: SkillCorner 996 of 32,934 (the largest 404.8 s), Gradient Sports 766 of 11,198 (the largest
  174.875 s). (Note 2026-12-22: 8 of the SkillCorner links lie at 5.0 s exactly, where the rounding of the clock decides.
  A rerun gives 992 without them, so 1,758 in the sum.) No code of
  the library reads these links except `align_events_to_frames` and `add_elastic_sync`, and the step does not run on
  these providers. This release builds no repair. A repair is open for the owner's word.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. A public step for any table of actions | one function for every provider | it would give SkillCorner and Gradient Sports ELASTIC times where their native times are better; on the standing sample, with the frames of this release, ELASTIC agrees with the native time within 0.2 s on 27,718 of 32,934 SkillCorner links and on 5,914 of 11,198 Gradient Sports links | the DFL time base is a provider difference, so it is solved once in the DFL reader |
| B. One shift of each period, fitted on the kicks | no frames needed after the fit | the read of the clock by family of actions found no one shift of a period that fits all families | a shift moves each row of a period by one value, and the families need different values |
| C. The bound of the cover as a public field of `ElasticSyncParams` | a caller can change it | a new public name with one measured basis and no measured use | the bound is a rule of coverage, as `_WINDOW_MARGIN_SECONDS` beside it |
| D. The private step in the DFL branch of `to_actions` (chosen) | one place; the events-only actions stay on the event clock; the times come with a mark | a caller who wants the event clock with frames calls `to_actions(tables)` | — |

## Consequences

### Positive

- A DFL feature that reads the frame at the time of an action reads the moment of play that the action names.
- Each DFL time says where it comes from. No time changes without a mark.
- Frames that end early move only the rows that they show.

### Negative

- The DFL actions with frames differ from the DFL actions of 4.159.0: a new column, new times, a new `action_id` order.
  A store of the old actions must be built again.
- The training rows of the models that name DFL change. The models are fitted again on the new times.

### Neutral

- The DFL actions now carry `time_source`, so `identify_corners` reads the column as the sign of SkillCorner's own
  corner rows only where `provider` is `"skillcorner"`. Without this repair it raised `ValueError` when `gi` was given
  for DFL actions with the column.

## Related

- **Specs:** `docs/superpowers/specs/2026-12-18-bridge-repairs-actions-times-design.md`
- **ADRs:** ADR-065, ADR-133, ADR-141, ADR-145, ADR-146, ADR-148
- **Code:** `silly_kicks/tracking/_action_time.py`, `silly_kicks/bridge.py` (`to_actions`),
  `silly_kicks/tracking/_elastic_sync.py` (`_COVER_SECONDS`)
- **Tests:** `tests/test_bridge_actions.py`, `tests/tracking/test_elastic_linker_contract.py`,
  `tests/scripts/test_loader_typed_frames.py`, `tests/scripts/test_loader_pining_events_only.py`
