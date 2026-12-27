# ADR-141: One reading of a missing period or time value

| Field | Value |
|---|---|
| **Date** | 2026-12-07 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner rulings 2026-12-07: the full form of the corner lookup, the flag read at build, the refusal of a corner with no period, and the split of the data repairs into L1a and L1b; 2026-12-08: the ghost-GK coordinates and velocities read through this reader, and the corner index built only when a corner needs it); Supervisor C; reviewers A and B |
| **Amended by** | ADR-146 (2026-12-17): a time can also be a limit. A reader of the moment takes it as missing |

## Context

A period or time column can spell a missing value five ways: NaN in a `float64` column, None or NaN in an `object`
column, `pd.NA` in an extension dtype (`Int64`, `Float64`, `string`), and `pd.NA` in an `object` column. The library
read these columns with `float(...)`, `int(...)`, `.astype(...)` and comparisons, so each spelling gave its own answer.

Measured at the corner lookup on 4.153.0 (the corner run encoder's nearest-frame search):
- a frame whose rows all miss their time was picked as the nearest frame for float NaN and `Float64` `NA`, and the
  search raised for `object` `pd.NA`;
- a row that misses its time changed the answer by its position in the frame;
- a row with a missing period raised for `Int64` `NA` and was left out for the other spellings;
- a missing query time gave the team's first frame for float NaN and `object` NaN, and raised at `float()` for the
  other three spellings;
- a corner with a missing period raised in every spelling, with three exception classes in `identify_corners` and two
  in `compute_corner_run_encoding`.

## Decision

A missing period or time value has one meaning in every spelling. One reader holds it:
`silly_kicks._missing.float_values(values: pd.Series) -> np.ndarray`. It reads a period or time column as `float64`,
with each missing spelling as NaN. Numeric text (`"1"`, `"98.0"`) reads as its number, as `pd.to_numeric` reads it.
A present value that is not numeric raises `ValueError`. A `float64` column comes back as its values, so the clean
path pays one dtype check. This follows the one flag reader (ADR-139).

**Scope.** In data-repairs L1a the rule holds at the corner lookup's places (`FrameSnapshots`, its build and `nearest`;
`compute_corner_run_encoding`; the refusal in `identify_corners`) and at the ghost-GK build's reads of `x`, `y`, `vx`
and `vy` (`extract_ghost_gk_features` and its batch build, the keeper's meta row included; the owner's ruling,
2026-12-08). The build reads each of those columns once, so a missing coordinate gives NaN features in every spelling,
numeric text reads as its number, and a text with no number in it is refused, also in a row that the build does not
use. Every other function keeps its 4.153.0 behaviour for a missing value. The ghost-GK build holds two rules until
L1b: its time read keeps 4.153.0's outcome for each spelling (a `Float64` `NA` raises `TypeError`), because a NaN time
would enter the score and phase lookups as if it were present, and L1b puts that place to the owner. From L1b on, the
rule holds across the library, and L1b amends this ADR.

The corner lookup's answers, the same for all five spellings:
- a row with a missing period is in no snapshot;
- a row with a missing time stays in its frame's snapshot, but the search by time never uses it;
- a frame whose rows all miss their time is never the nearest frame;
- a missing query time gives no snapshot (`nearest` returns None), so the corner's encoding row is NaN;
- a frame row with a missing `frame_id` is in no frame, and a nearest row without one gives no snapshot (as on
  4.153.0);
- a corner with a missing period is refused: `identify_corners` raises
  `ValueError("identify_corners: a corner action has no period_id")` before its sort, and
  `compute_corner_run_encoding` raises `ValueError("compute_corner_run_encoding: a corner row has no period_id")`.

Read once per column, for every corner row: `compute_corner_run_encoding` reads `period_id`, `t_init` and `t_target`
of every corner row, short and unclear corners included. So such a row with a missing period raises the named
`ValueError`, and such a row with a non-numeric time raises `ValueError`; 4.153.0 gave it a NaN row without a read.
A table with no `t_target` column raises `KeyError`. A table with no `t_init` column raises `KeyError('t_init')` for
a corner that is not from SB360, as 4.153.0 did; an absent column is not a missing value. Frames with numeric text in
`period_id` or `time_seconds` now encode (4.153.0 gave a NaN row or raised `TypeError`).

Read once per column, for every frame row: `FrameSnapshots` reads the period and the time of every player row at its
build. So a text with no number in it is refused with `ValueError`, also in a row that the encoding never uses (the
other team's rows, a far frame), where 4.153.0 encoded the corner; such a text in the rows that it uses raised
`TypeError` on 4.153.0 and raises `ValueError` now. The encoding builds the index only when a corner needs the lookup
(one that is neither short nor unclear; the owner's ruling, 2026-12-08): with short or unclear corners only, it reads
no frames and gives their NaN rows, as 4.153.0 did.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Keep each place's own cast | No change | Five spellings, up to five answers at one place | The owner ruled one meaning (2026-12-07) |
| B. Read each scalar time through a scalar reader | About +8 / −6 library lines | Wraps each scalar in a Series, against the rule of reading a column once | The owner took the column form at its measured price |
| C. One column reader, the corner lookup's answers as above | One rule; each place reads its column once | +13 / −10 library lines at the corner lookup | Chosen |

## Consequences

### Positive

- The corner run encoding gives one answer for every spelling of a missing frame time, frame period or corner time.
- A corner with no period fails with one exception class and a message that names the column.

### Negative

- A caller whose corner table holds a missing period now gets a named `ValueError` where it got another exception
  class before.
- A caller who relied on the first-frame answer for a NaN query time now gets a NaN encoding row.

### Neutral

- Data with no missing period or time gives the same values as before (the two-tree proof of L1a, row 7, on 179
  staged matches).

## The gates

- `tests/test_missing.py`: the reader on the five spellings, present values, a non-numeric value, a `float64` column,
  a `float32` column (the tracking storage) and an empty column.
- `tests/tracking/test_ghost_gk_array_form.py`: the four missing spellings at the ball's `x` and `vx` (both entries)
  and at a keeper's `x` in the batch's meta row give the float-NaN outcome; numeric text reads as its number and a text
  with no number raises `ValueError`; the time read keeps 4.153.0's `TypeError`
  (`test_a_masked_missing_time_raises_as_on_4_153_0`). On the tree before the ruling, 9 of the 20 spelling cases are red.
- `tests/corners/test_nan_safe_frames.py`: the corner lookup's answers through `compute_corner_run_encoding`, the
  direct calls of `nearest` with a missing query time, and the two refusals. On 4.153.0: of the 36 missing-value cases
  (with the flag case of `tests/corners/test_encode_flags.py`), 28 are red and 8 green (the spellings that already
  answered right); the 3 direct calls and the 10 refusals are red; the 5 cases of a missing `frame_id` and the 3 of an
  absent `t_init` column hold 4.153.0's answers and are green there.

## Amendment (4.155.0, PR-S221) — the rule across the library (data repairs, part L1b)

**Deciders of the amendment.** The owner's rulings: 2026-12-08, an action with no period stays, for the whole corner
chain ("Keep, whole corner chain"), which replaces his answer of 2026-12-07 (the corner refusal); 2026-12-09, "1+2 as
recommended" (no rule for a value of another row in this cycle: L2 brings it); 2026-12-09, "Option 2" (the duel form
and the turnover form land now; the score, the phase and the two labels stay as released until L2); 2026-12-09, "As
released until L2 is fine" (the default label mode); 2026-12-10, "option 1" (every built item of this cycle ships);
2026-12-11, "Yes", twice (the six places named under the exceptions below ship as they are, and a record with no
period or no time is settled at ingestion in the format cycle); 2026-12-11, "B if they are already build" (the
built repairs ship: a bool or integer feature of a previous state is `float64` in every table, with `team_<i>` in
the same form; the credit of an action that a rule cannot decide is missing; the lightgbm adapter takes lightgbm 4.
The four inputs that the credit reads as values and the atomic catboost fit below ship as named limits).

**Scope.** From 4.155.0 the rule is shown at each public entry that the missing-value gate calls: 310 of the 457
entries of its population. The 147 entries that the gate does not call as built are not shown; they are listed in
`tests/id_gate/missing_value_not_called.txt`. The known exceptions are named below ("The exceptions to line B that
stay in this cycle"). The paragraph "Scope" above described L1a; its sentence "From L1b on, the rule holds across
the library" holds at this reach only. The ghost-GK build's
time read follows the rule: a `Float64` `NA` time is a missing time, so a frame whose rows hold no time serves no
frame (4.153.0 and 4.154.0 raised `TypeError`), and a frame takes its time from any of its rows.

**The reader's forms** (`silly_kicks._missing`). Each reads every spelling of a missing value as NaN and numeric text
as its number, exactly on both pandas majors:
- `float_values(values)`: a column as a read-only `float64` array. A present `time_seconds` outside −86,400 to
  86,400 s is refused with a `ValueError` that names the column, the value and its row: a caller builds no grid,
  window or index from it. A period is not checked.
- `float_columns(table, *columns)`: the table with those columns read once. A batch function reads a column once at
  its entry, and a loop over games, periods, windows or pairs takes its rows of the values read there
  (`tests/test_scale_guards.py::test_the_reader_reads_each_column_once_whatever_the_loop_size`, ADR-073); the scalar
  form `float_value(value)` is for one frame or one value, at named places only.
- `numeric_key(values)` and `by_number`: the key of a sort, a grid or a join by a numbered column. Numeric text sorts
  and compares as its number.
- `missing_rows`, `with_values` and `warn_left_out`: the rows with a missing value; the rows with values; and one
  warning that counts the rows that a function leaves out. The warning names the first line outside the library.
- `frame_key`, `frame_time` and its table form `frame_times`: a frame's game, period and time from any of its rows.

**One answer.** Let R be a row whose period or time is missing.
- **A. R stays** in each result that holds one row per input row.
- **B. R's own outputs** that need the missing value are missing; its other outputs are computed as for every other
  row. R's own rows are the row for R, a row that the function derives from R, and a row that it derives from rows of
  R's table (a duel, a span, a corner row, an anchor). A window or a span whose edge is R has no such edge: no edge,
  no window. A frame row and a training sample are other rows.
- **C1. A place that orders rows by time, or groups rows by period:** R has no place in the order and is in no group.
  The one exception is a goal in the score: from 4.159.0 it counts from the place of its row (ADR-146, point 3).
- **C2. A place that reads the caller's row order:** R keeps its row in the caller's table.
- **D. A value over many rows** (a team figure, a fitted model) is a value of other rows; a report of the function
  counts R.
- **E. A value of another row** that R's missing value can change: L2's line (see "The limit until L2" below).
- **Part 1, a frame row.** (1a) A frame row with no period is in no frame. (1b) A frame row with no time stays in its
  frame, and its frame keeps the time that its other rows hold, wherever the row sits in the frame (`frame_times`).
  A function that reads a window or a track by the frame's time gives the row its frame's time: the window of
  `slice_around_event`, the off-ball runs, `detect_off_ball_runs`, the positioning sample and the stoppage state. A
  function that reads the time of each row uses the row in no search by time and as no sample of a series over time:
  it leaves the row out and counts it (`detect_ball_contacts`; `link_actions_to_frames` in its report). (1c) A frame
  whose rows all have no time is no link candidate and no sample of a signal. (1d) A function that returns the frame
  rows keeps R (A), with each output that needs the missing value missing (B).
- **Part 2, an action with no time.** (2a) Its row stays. (2b) It links to no frame and has no window. (2c) It has no
  place in a time order: it is not the previous or the next action of another row, and it is the edge of no interval.
  (2d) A report counts it.
- **Part 3, an action with no period.** (3a) Its row stays; each output that needs its period is missing; it counts
  in no period. Where a function reads the caller's row order, the row is a boundary on both sides: the game-state
  builder holds this now (the action has no previous state, so each feature of its previous states is missing,
  standard and atomic; a row after it keeps its own previous states), and the other readers of the row order hold
  it from L2 (below). Each bool or integer feature of a previous state is `float64` in every table, so its dtype does
  not depend on the rows and the features of two games join with one dtype. A catboost fit on the atomic features of
  a table that holds such an action fails, because the categorical features of its previous states are missing
  there; 4.154.0 ran this fit. The owner's word of 2026-12-11 ships it as a named limit of 4.155.0. (3b) It stays,
  in every spelling, at the 14 places that build a table from actions (the seven converters, `convert_to_atomic`,
  `compute_win_probability`, `goal_leverage`, `identify_corners`, `add_corner_windows`,
  `compute_corner_run_encoding`, `compute_corner_chance_quality`). Its period is missing; each value that needs the
  period is missing; every other row equals the result without that row. A row that a
  converter derives or synthesizes from the event itself (an interception from its start, a keeper's distribution)
  keeps the event's missing period or time; a row read from two events next to each other in time order (a
  SkillCorner keeper save) is not formed with an event that has no place in that order. The result's
  `period_id` is `Int64` only for an input with a missing period. No error tells the caller: the missing period is
  the mark. This replaces the corner refusal of the Decision above (its two `ValueError` texts are gone):
  `identify_corners` keeps the corner last in its game with `period_id` `<NA>`; `compute_corner_run_encoding` gives
  it a NaN row; `add_corner_windows` gives it no window; `compute_corner_chance_quality` gives it `<NA>` counts and
  NaN xG.
- **The mark.** The missing output marks R's own row. A function with a source column gives R its "not computed"
  token. A function that returns a report counts R, a frame row in no frame included; a function with no report
  counts the rows that it leaves out in one warning.
- **The sound refusal.** A call refuses its input in three cases only, with one named exception class in every
  spelling: the result is one object that needs a usable row (a fitted model, one number) and no row holds the
  value; the call's tables are not one input; or a present `time_seconds` is outside ±86,400 s (the reader's
  domain, a `ValueError` that names the column, the value and its row). Until L2 one more refusal stays: `run_tracking_features`,
  `add_defensive_credit` and `add_off_ball_run_values` refuse a frames table in which no row has a time, with a
  named `ValueError`.

**Defensive credit: a rule that cannot decide.** A credit is R's own output (B), and `add_defensive_credit` (standard
and atomic) reads four missing inputs of a rule in the same way: the aggregate of an action (net, plus, minus and
`n_defensive_credits`) is missing when a rule can give the action a row and cannot decide it because one of these inputs
is missing. The action passes each gate of the rule that reads events only, and then the input is missing: the linked
frame, the point at which the rule reads the defenders, the line-break signal of the through-ball rule (only when a shot
follows the pass in its possession), or the on-target state of an open-play shot that is not a goal. An action with no
time or no period also has a missing aggregate, whether or not a rule can credit it: the rollup sets its four values
missing because the action has no place in its game. The missing inputs that the exceptions below name are read as
values, so where a rule reads one of them, the action keeps a number with no mark. Each rule records the case where it
reads the input (`RuleContext.defenders`, the through-ball rule, `_on_target_state`), and one rollup
(`_rollup_defending_aggregate`) sets the four values missing, standard and atomic. In 4.155.0 the long form does not change.

**The exceptions to line B that stay in this cycle.**
- Each case that `tests/id_gate/missing_value_line_b.txt` declares, with its reason. The gate fails when a
  declared case holds line B, so a row leaves the list when its case is repaired.
- `add_defensive_credit` reads four other missing inputs as values, with no mark (the owner's word of 2026-12-11
  ships them as named limits of 4.155.0): a missing blocked flag reads as "not blocked" (the two pressure rules,
  `shot_block` and the blocker row of `failed_cross_block`); an action whose direction is unresolved gets 0.0 and 0;
  a defending row with a missing xG or xT adds 0.0 to the credit and 1 to the count; and `beaten_1v1` gives no row for
  a shot with a missing xG. The CHANGELOG of 4.155.0 gives their counts.
- Two outputs that the gate does not reach, held at their values by `tests/id_gate/test_line_b_exceptions.py`: for
  an action with no time, `gk_distribution_mask` gives False (a `bool` mask holds no missing value), and
  `add_pre_shot_gk_context` gives `gk_was_distributing` False, `gk_was_engaged` False and
  `gk_actions_in_possession` 0. Each needs the keeper at the action's time.
- `VAEP.rate` and `AtomicVAEP.rate` give an action with no period a rating, made from its own features and the
  missing features of its previous states, as released.
- `with_stoppage_state` and `smooth_frames` give a frame row with no period a stoppage state and a smoothed
  position.
- `silly_kicks.tracking.skillcorner.convert_to_frames` raises `IntCastingNaNError` for a bronze row with no
  period (the `int64` cast of `period_id`), as released. The gate does not call it.

The six places of the last four items (`gk_distribution_mask`, `add_pre_shot_gk_context`, `VAEP.rate` and
`AtomicVAEP.rate`, `with_stoppage_state` and `smooth_frames`, and the SkillCorner tracking adapter) ship as they are
by the owner's word of 2026-12-11; a record with no period or no time is settled at ingestion, in the format cycle.

**The limit until L2** (the owner's word of 2026-12-09, "1+2 as recommended"). No rule for a value of another row
lands in this cycle. A value of another row that R's missing value can change (a label whose window can hold R, a
state that counts R's goal, a team figure, a fitted model) keeps the value that the released reads give, with no mark.
In particular:
- at a place that reads the caller's row order, R is read at its row, so a row with no period is not yet a boundary
  on both sides there;
- R's own action-window label is computed at the row where the table holds R;
- in the default label mode R stays a training example ("As released until L2 is fine"); in the time-window mode the
  fit leaves R out and counts it;
- `extract_duels` and `EmpiricalTurnoverValue.fit` leave a row with no period or no time out, with one warning
  ("Option 2").

L2 brings line E: a value of another row is certain (equal for every value that R's missing field can take, bounded
where the table's order places R) or missing with the function's mark; a fit leaves out each training row that line E
sets missing, and counts it.

**The gates.**
- `tests/id_gate/test_missing_value_gate.py`: each public entry that reads a period or a time, called with the five
  spellings of a missing value, gives one result (equal values, index, dtypes and warning classes, or one exception
  class). Its row control and its line-B check test the answer above for every case, with each case that does not
  hold line B declared, with its reason, in `tests/id_gate/missing_value_line_b.txt`. Its reach is the calls that it
  makes; a read that no gate call executes is outside it.
- `tests/id_gate/test_numeric_text_gate.py` and `tests/id_gate/test_key_spelling_gate.py`: numeric text, and a key
  spelled two ways across two tables, give the `float64` result.
- `tests/test_missing.py`, `tests/test_missing_contract.py`, `tests/test_reader_domain.py`: the reader's forms and its
  domain. `tests/test_missing_scalar_places.py`: the scalar form at its named places only.
- `tests/test_report_counts.py`, `tests/tracking/test_count_left_out.py`, `tests/test_missing_places_part1.py`: the
  reports and the warnings count each row that a function leaves out.
- `tests/id_gate/test_line_b_exceptions.py`: the named exceptions that the gate does not reach, at their values.

## Related

- ADR-139 (one reading of a flag column), ADR-003 (a missing value is no raise; its amendment of 4.152.0 keeps a
  row with no period), ADR-019 (one id, two spellings), ADR-068 (index once, no rescan in a loop), ADR-138 (one goal
  rule: a row with no period is out of the match).
- `docs/context/conventions-core.md` (the reader), `docs/context/corners.md` (`FrameSnapshots`).

## Amendment (2026-12-19): an action whose direction does not resolve

The exception of 4.155.0 that an action whose direction is unresolved gets 0.0 and 0 in `add_defensive_credit` is
repaired. Such an action takes the route of an action with no linked frame: its context gets no frame rows and
`linked=False`, and its rows keep the `frame_id` of the linked frame. On the standing sample 145 actions have a direction
that does not resolve, all Gradient Sports. The three other missing inputs of that bullet stay as named limits.

The same release adds a fifth missing input to the four of "a rule that cannot decide": the position of an opponent
that the rule reads (ADR-143 point 7, ADR-148). The long form then changes too: `compute_defensive_credits` gives no row
for that rule, where 4.159.0 could name a defender from the other opponents.

## Amendment (2026-12-26): an action with no time has a place in the order

**What goes.** Point 2c of the amendment of 4.155.0 says that an action with no time "has no place in a time order".
The SkillCorner converter gives such an action its place now (ADR-146), so that ground is gone. "The limit until L2" goes with
it. The text above stays as the record. An action with no period keeps the answers of part 3: no action of the
sample has no period (0 of 193,017), and no frame row has no period or no time (0 of 97,524,082).

**Line E, the rule for the values of other rows.** R is an action with no time. Its time lies between the last time
before it and the next time after it, in its game and period (`_missing.time_range`). A value is kept when each place of
R in that range gives it. Another value is missing, with the mark of its function. A place is read in one of four forms:

| Form | The value reads | How |
|---|---|---|
| Order | the place of R and no time | R keeps its place, and nothing goes missing |
| Window at a row | the rows in a window that starts at an action | the shortest and the longest time between two rows; the scan holds each answer that is still possible |
| Moment of a frame | the actions before a frame | each R is before, after or open for the frame |
| Gap | if a gap reaches a limit | the shortest and the longest gap |

- R is an action like another one where a function reads the order. It is the next touch, it counts in a look-back, and
  it has a possession where the order or the gap decides it. A game with no time at all has no possession.
- **Numbers are names.** `possession_id`, `window_id` and `corner_id` count each action at its place. A number is
  equal only within one call.
- **R's own row keeps line B.** An output that is the same at each place of R does not need the time, so R has it:
  its `game_state`, its possession, its labels, its off-ball runs, and the 0 of its credit where no rule can credit it
  (the text of 4.155.0 above set that credit missing). No frame of R is sure, so a value that is read in the linked
  frame stays missing, and so does the credit that a rule needs that frame for. `n_candidate_frames` is missing for an
  action that no frame was searched for, and not 0.
- **A figure of a whole match keeps a value** (the owner, 2026-12-26). R stands in the middle of its range, a new column
  counts what is open, and `with_range=True` gives the lowest and the highest value of each figure that can differ
  (`silly_kicks/_open_figures.py`).
- **A training row with an open score, phase or label is left out and counted.** No server gives a value for such a row,
  so no fit learns from it.

**What the rule does not promise.** It keeps no value that a place of R changes, with these limits:
- An event whose own file has no time has no known place. Its converter puts it last in its period
  (`spadl.base._run_ordered`), and the rule reads that place, so a value beside the true one has no mark. No such action
  is known: each R of the sample is a SkillCorner row at its place.
- `extract_duels` and the roster path of `resolve_keeper_identities` read the times and not the place of R. They leave R
  out and count it. No case is known where that changes their answer.
- The elastic alignment is read at three places of R. They show agreement at three places and prove no more.
- Several R are read as if each one moved alone, so a value can go missing that is certain. The same holds for a
  possession that more than one row with no number can join.
- `add_defensive_credit` gives its four columns or none, so a `defensive_credit_plus` that is 0 at each place can be
  missing (3 R and 7 other actions of the sample). `event_stoppage_spans` marks the whole span beside R `unknown`, also
  a frame that is dead at each place of R (2,997 of 180,119).
- A goal or a red card with no time that ends a period has no latest minute. The fit of the win probability then leaves
  the later minutes of that match out too, though the next period comes after it (0 of the 101).
- With R in two gaps near each other, the range of a figure of a whole match can be narrower than the true one, and a
  figure can be open with no entry in the range. The docstrings name the cases.

**The gate.** `tests/invariants/test_action_with_no_time.py` holds a table for each function and compares its answer
with a sweep over the places of R. The rows of `tests/id_gate/missing_value_line_b.txt` that wait for a cycle are gone:
a repaired case left the file, and each other row has a reason of its own (`test_no_declared_reason_names_a_cycle`).
Of the two exceptions that the gate does not reach, the one of `add_pre_shot_gk_context` is repaired: a value that hangs
on the time of the shot is missing. The one of `gk_distribution_mask` stays.
