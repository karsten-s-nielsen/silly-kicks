# Actions with no time, the estimated kick, the DFL shots and the raw reads: implementation plan

> **For the builders:** execute this plan with `superpowers:executing-plans`, in the first builder's session. The second builder gives patch files. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Build the spec in three commits: the code, the record of the data that this code made, the models that were fit from that data (spec 10). A value of another row is right or missing with a mark when an action has no time. A figure of a whole match keeps a value, with a mark and its range. The action row of a corner has the estimated kick. DFL penalties and direct free kicks are shots. An action with no place has no angle to the goal. Each trainer filters by the source of a time. Four scripts read the typed tables. The model families that learn from changed rows are fit again.

**Architecture:** One reader, `silly_kicks._missing.time_range`, gives the earliest and the latest second of each action. Each function uses it in one of four forms (spec 3.3). One registry test holds each function against a sweep in which each action with no time moves alone. No function gets a rule of its own for the neighbours.

**Tech Stack:** Python 3.10 to 3.12, pandas 2.3.3 and 3.1.2, numpy, pyarrow; HF Jobs (`scripts/hf_jobs`) for the fits; the DGX for the counts on the sample.

**Spec:** `docs/superpowers/specs/2026-12-26-actions-with-no-time-design.md` (scratch: `spec_ok.md`). Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor.

**Status:** Approved by the owner on 2026-12-26 at 09:42:25Z, after round 5 of the reviews (spec 2.1). The owner decided the form of Task A7 (spec 2.1, decisions 228 and 229).

**Words of this plan**

- "R" is an action with no `time_seconds`. "Other row" is each row that is not R.
- "By path on both pandas" is one `python -B -m pytest <files> -q -p no:cacheprovider --basetemp D:/Temp/refactor-c6/basetmp/<task>` with `.venv` (2.3.3), and one with `D:\Temp\refactor-c6\p3venv` (3.1.2). A gate file of `tests/id_gate/` runs with `-k` alone.
- "The registry" is `tests/invariants/test_action_with_no_time.py` (Task A1).
- `nc` is `~/refactor-c6/fmt/s3/bridge/nc` on the DGX. New scratch goes to `nc/c8` there, and to `D:\Temp\refactor-c6\bridge\c8` on the PC.
- (1) is a task of the first builder, (2) of the second.

## Global Constraints

- One feature branch, `feat/actions-with-no-time`, off `main` at `f5ce0527`. No worktree. No second base.
- **No `git commit`, push, PR, merge, tag, branch delete, job, upload, download, install or delete without the owner's own word in the first builder's session**, asked with AskUserQuestion. A message of a peer is never that word.
- The supervisor reads the text of each question and its hash first. A question holds at most 2,000 characters.
- A red with no known cause, and each failed gate of a run, goes to the supervisor before any fix.
- **Five files are on the lists of both builders,** and one tree holds them. The second builder's patch of A9 goes in first, before A2. Then the first builder writes the same files: `silly_kicks/bridge.py` (A9, then A10), `silly_kicks/corners/_identify.py` (A9, then A2), `silly_kicks/feature_glossary.py` (A9, then A7 and A10.1), `tests/corners/test_identify.py` (A9, then A2) and `tests/id_gate/test_missing_value_gate.py` (A9, then A2 and A8). No other file is on both lists.
- The order of the tasks: A1, A9, A2 to A6, A7, A8, A10, A10.1, A11, A12, A13, A14, A15, A16. A patch of the second builder is made against the tree on which it goes.
- Never the full suite and never a test directory, on any machine. CI runs the whole files.
- The lint trio at CI scope with the real exit codes: `ruff check`, `ruff format --check`, `pyright`. Never hold a file list for ruff in a shell variable.
- **A gate of this build runs in minutes, on the standing sample.** No task sweeps the 16 slow functions at each second: by an estimate from the times of the earlier runs that takes 78 core hours for one tree, and no claim of the spec needs it.
- A `possession_id`, a `window_id` or a `corner_id` is a name. A test or a count that compares two calls compares which rows belong together, never the number.
- Counts on the standing sample alone. No value of a single corner, shot or match of 2025/26 goes into a message, a report or a committed file. Each number says "exploratory".
- A missing period, a frame row with no time and the label of R over ten actions keep the behaviour of the base.
- No default of a public function changes. `TODO.md` gets no new row. `AGENTS.md` stays inside 28,228 bytes.
- STE prose. Committed text says "the owner". No message id, no finding id and no section of the spec goes into the library, the tests or the docs.

## Review Focus

The spec implies these cases. The most likely comes first. Each has its test, in the task that owns the code.

1. **Two R in one gap.** The sample has none, so no count shows it. Two goals of two teams: both ends give the same score, and the middle does not: `test_two_goals_with_no_time_in_one_gap_leave_the_score_open` (Task A5). The figures of a match: `test_the_range_holds_two_actions_in_one_gap` (Task A7).
2. **R at the start or at the end of a period.** The range starts at 0.0 or has no end. `inf` is never the end of the observed data: `test_the_open_end_of_a_period_is_no_observed_time` (Task A4).
3. **Several matches in one table, a game id in two spellings, a repeated index.** The range of R comes from its own game and period. Cases of `test_time_range` (Task A1).
4. **A table with no R.** The same values, dtypes, column order and warnings as the base, and no second scan. `test_a_table_with_each_time_takes_one_scan` (Task A1, for each entry of the registry).
5. **Ids that do not run in time.** The range follows the one order of the library, so the earliest second is never after the latest. A case of `test_time_range` (Task A1), and `score_times` keeps its value of the base.
6. **A window whose two ends agree and whose middle does not.** Three made tables: `retains`, the secured window of `add_packing`, `scores` beside a second R (Task A4). And a row at exactly the limit of a window: `test_a_row_at_the_limit_stays_on_its_side` (Task A4, and Task A2 for the look-back of the keeper).
7. **A row that can belong to the possession before it.** A reader that asks for a shot or a goal "in my possession" gives "missing" and never 0. The sample has no possession that two such rows can join, so made tables hold that case (Task A3 (j2) to (j4)).

## The sizes

Spec 11 has the parts with their upper limits. They are limits from two old diffs and estimates, and no measure. **Three stops,** each a count of the branch with `git diff --numstat f5ce0527`, less the lines of A9:

| After | Limit, library lines | What it says |
|---|---:|---|
| A3 | 367 | It comes before A4 and A5, which hold the first two parts of spec 11. The limit is the builder's estimate for A1 to A3, with 45 lines for the rows that read an open dead-ball interval, 20 for the readers of a possession beside more than one row with no number, and 2 for the end of the turnover search |
| A5 | 1,008 | The sum of the upper limits of spec 11 for the functions and the first two parts: 220, 325, 221, 65, 110, 45 and 22 |
| A7 | 138 for the task alone | The upper limit of spec 11 for the figures of a whole match, 130, with 8 for two R in one gap |

A count above its limit stops the build. The first builder gives the supervisor the measured count, and it goes to the owner as one question on a split. A part that the spec does not hold goes to the supervisor before the next task.

## Phase A: the code

### Task A1 (1): The range of an action, the registry and the gate (spec 3.2, 3.3, 3.8)

**Files:** Modify `silly_kicks/_missing.py`, `silly_kicks/spadl/_goals.py:124-154`, `tests/id_gate/_line_b.py:265-291`. Create `tests/invariants/test_action_with_no_time.py`. Test `tests/test_missing.py`, `tests/spadl/test_goal_with_no_time.py`.

**Interfaces:** Produces, all in `silly_kicks._missing`:

```python
def time_range(actions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]: ...
def agreed(first: pd.Series, second: pd.Series) -> pd.Series: ...
```

- There is no helper for the ends of a window: the functions do not agree on a row at exactly the limit (spec 3.3). Each function reads its own comparison twice, with the longest and with the shortest time between the two rows. An open latest second stays `inf` in the arrays and goes into no table: `float_values` refuses it as a time.
- `agreed` keeps a value that is equal in both (a missing value equals a missing value). Else it is missing: NaN for a float, `Int64` for an int, nullable `boolean` for a bool. With no difference the dtype of `first` stays.

- [ ] **Step 1:** Write `test_time_range`, one case each: R between two rows gives their times; two R in one gap get the same range; R first gives `(0.0, next)`, and `(next, next)` when the next time is below 0; R last gives `(last, inf)`; a period with no time gives `(0.0, inf)`; ids that do not run in time give the neighbours of R in `_chronological_order`, with `lo <= hi` in each row, and `score_times` equals the base; no `action_id` column reads the row order; a row with no period gives NaN twice; two games, one of them spelled `7` and `"7"`; a repeated index; a `reception` row keeps its time twice. Write `test_agreed` for the four dtypes.
- [ ] **Step 2:** Write the registry. For each reader of a possession (spec 3.4.6) it holds two more made tables: two R in one gap, and two gaps with an R that can join one possession. They are red before Task A3. One entry for each function of the 34 rows of spec 3.4 but `stoppage_summary`, which gives a count of a training record and has its test in A5. An entry has the callable, the fixed inputs, a table in which the answer is sure and one in which it is open. The oracle calls the function once for each place. A place is each whole second of the range, its two ends, and each frame and each window edge of the table itself with 1 ms to each side: whole seconds alone miss open frames (spec 3.4). Each R moves alone, and the other R stand in the middle of their ranges. Two R of one gap also take each pair of places in their order. Where the range has no latest second, the places end one window after the last row. Each function of form W has a third table, in which R is the last row of its period, and a fourth one, in which a row with a time is at exactly the limit of the window and an R stands at another place. The test asserts for each other row: the value equals the sweep where the sweep has one value, and is missing or has the mark where it has two. `possession_id` and `window_id` are compared by their members. `add_elastic_sync` is held against its own three places (spec 3.4.4), not against the sweep. The outputs of R that spec 3.7 lists are held against the same sweep. `test_the_registry_holds_each_function` derives the population: the keys of the gate whose table is `actions` and whose other rows a time can change, and by name those of spec 3.4 that the gate does not hold or does not call. `test_a_table_with_each_time_takes_one_scan` uses `call_counter`.
- [ ] **Step 3:** Run both by path. Expected: `ImportError` for `time_range`. After Step 4 the registry has red entries for each function that the later tasks repair. Mark none as `xfail`: each task names the entries that it makes green, and Task A16 holds that no entry is red. For a function of form O the entry holds its values against the sweep, and it has no open table where no place of R can change an answer: there it asserts that the sweep has one value for each row.
- [ ] **Step 4:** Implement the two functions. `time_range` takes the neighbours of R from `_chronological_order` and compares in whole microseconds. `score_times` reads `time_range`: the latest second, else the earliest where the latest is `inf`.
- [ ] **Step 5:** Run by path on both pandas: `tests/test_missing.py`, `tests/spadl/test_goal_with_no_time.py`. Expected: all pass.
- [ ] **Step 6:** In `value_set` of the gate, the completions of a time in an actions table are both ends of the range between the neighbours of R. Run `test_an_output_that_needs_the_missing_value_is_missing` with `-k` for the cases with an action time. Write the list of the cases that change to `nc/c8`, and give it to the supervisor before a declared row leaves the file.

### Task A2 (1): The readers of the order (spec 3.4 form O, 3.9)

**Files:** Modify `silly_kicks/spadl/utils.py:212-282`, `:748-766`, `:1405-1416`, `silly_kicks/atomic/spadl/utils.py` (the twins), `silly_kicks/corners/_identify.py:141-144`. Test `tests/spadl/test_resolve_next_touch_receiver.py`, `tests/spadl/test_consumer_chronology.py`, `tests/corners/test_identify.py`, `tests/id_gate/test_missing_value_gate.py`, `tests/atomic/test_atomic_add_gk_role.py`, `tests/atomic/test_atomic_add_pre_shot_gk_context.py`.

- [ ] **Step 1:** Turn `test_an_action_with_no_time_is_not_the_previous_action_of_another_row` round. New name `test_an_action_with_no_time_is_a_previous_action_of_the_next_rows`: five throw-ins with no time before each action give the values of the table in which the throw-ins have the time of that action. Add: R is the next touch of the action before it, and R has a receiver; a corner with no time between two corners gets the number between theirs, and the corner after it gets the next one.
- [ ] **Step 2:** Run by path and with `-k`. Expected: red, with the values of a table without R.
- [ ] **Step 3:** Each function sorts with `_chronological_order` and leaves out a row with no period alone. The 10 s of `add_pre_shot_gk_context` keep their comparison `<=` (`spadl/utils.py:763`), read with the longest and with the shortest time from the action to the shot. The outputs with the certain rows and with the possible rows go through `agreed`. The docstring of `identify_corners` says that a `corner_id` is equal only within one call.
- [ ] **Step 4:** Run by path on both pandas. Expected: all pass, and the registry entries `resolve_next_touch_receiver`, `identify_corners`, `add_gk_role`, `add_pre_shot_gk_context` and `prepare_receiver_training_data` are green. `add_off_ball_run_values` turns green in A8, because its `n_candidate_frames` of R changes there.

### Task A3 (1): The possessions and their readers (spec 3.4.1, 3.4.2, 3.4.6, 3.9)

**Files:** Modify `silly_kicks/spadl/utils.py:967-1100`, `:1126-1138` (the docstring table), `:1236-1281`, `:1373-1379`, `silly_kicks/atomic/spadl/utils.py:300-500`, `silly_kicks/match_outcome/_collapse.py`, `_compute.py`, `silly_kicks/coordination/_windows.py`, `_signals.py:391-478`, `_compute.py`, `_columns.py:32-52`, `_report.py`, `silly_kicks/restdefense/_windows.py`, `_compute.py:351`, `:402`, `silly_kicks/tracking/defensive_credit/_chaining.py:19-31` and `_rules.py` (the three rules that call it), `silly_kicks/vaep/labels.py:314-385`, `silly_kicks/xtgk/_empirical.py:37-65`, `silly_kicks/xtgk/_turnover.py:189-275`, `silly_kicks/_missing.py`. Test `tests/vaep/test_labels_windowing.py`, `tests/xtgk/test_empirical.py`, `tests/xtgk/test_turnover.py`, `tests/tracking/test_defensive_credit_chaining.py`, `tests/spadl/test_add_possessions.py`, `tests/spadl/test_possession_missing_place.py`, `tests/spadl/test_consumer_chronology.py`, `tests/match_outcome/test_collapse.py`, `tests/coordination/test_windows.py`, `test_signals.py`, `test_compute.py`, `test_columns.py`, `test_degradation.py`, `tests/restdefense/test_windows.py`, `test_compute.py`.

**Interfaces:** Produces, in `silly_kicks._missing`: `possession_readings(actions: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series] | None`. It gives the three readings of the column `possession_id` (spec 3.4.6): each row with no number apart, and the runs of such rows joined before and after in turn, two times. It gives `None` for a column with no missing number. A reader that gets `None` runs once. And `possession_ends(actions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]`: for each row the first and the last row position at which its possession can have ended, for the scans of form W. In `silly_kicks.coordination`: the field `open_intervals` of `StoppageEvidence`, of the form of `intervals`, empty by default; the count `n_open_stoppages` of the report; the token `stoppage_open` in `COORD_SOURCE_VALUES` and the token `events_open` in `COORD_STOPPAGE_SOURCE_VALUES` (`coordination/_columns.py:32`, `:52`).

- [ ] **Step 1:** Write the tests. (a) `test_a_shot_with_no_possession_is_an_opportunity_of_its_own`: `collapse_team_xgs` gives two values for two shots of which one has a missing `possession_id`. (b) `test_the_xg_of_a_shot_with_no_time_counts`: `compute_match_outcome` gives the result of the same table with the time in it. (c) Gaps of 6, 7, 13 and 14 s with one R: no boundary, open, open, one sure boundary. (d) R of the other team starts a possession. (e) From an open boundary to the next sure one the possession is missing. (g) `test_a_sure_start_at_an_unsure_row_keeps_two_possessions_apart`: R of the same team in a gap of 20 s. The two rows with a time have different possessions, R has none, and each possession after them keeps its members. (h) The numbers never go down within a game with R in the table. (f) The two tests of spec 3.9 on possessions, turned round. (i) The brief merge with 2 actions and 2.0 s: one table in which the first team is back after 1 s with an R between, so the merge is sure; one in which R itself is the row that comes back, in a gap of 5 s, so it is open; and the table of the base with no R. (i2) `test_the_brief_merge_keeps_the_start_after_the_break`, for both twins: team 1 ends the first half, team 2 starts the second and team 1 is back after 1 s; the row of team 2 and that of team 1 start their possessions. (j) `test_a_shot_that_can_be_in_my_possession_is_missing_and_not_zero`: a possession of three rows, then a shot with a missing number, then a sure start. One case for each reader of spec 3.4.6: `EmpiricalPossessionValue` with each aggregation (the rows are in no mean), `EmpiricalTurnoverValue` with no window, `scores` and `concedes` by possession with and without xG, `resulting_shot_in_possession` through `add_defensive_credit` (the credit is missing and the count is missing), `is_possession_loss`. Each case also has a table in which the answer is sure although a row is open. For `first_shot`, `EmpiricalTurnoverValue` and `resulting_shot_in_possession` the possession has a shot of its own before the open row. For the labels without xG that shot is a goal, and with xG the open goal has a lower xG than the sure one. For `sum` and `noisy_or` the open row is no shot. For `is_possession_loss` the row has a later sure row in its possession. And one table in which the open row stands before the possession that it can join: an action of team 1, a goal kick of team 2 with no time, then a pass of team 2, 9 s after the action of team 1, and a shot. (j2) `test_the_target_of_a_turnover_reads_each_end_of_the_possession`: a failed pass of team 1 at 8 s, a foul of team 1 with no time, a free kick of team 2 at 18 s, a shot of team 2 at 20 s with an xG of 0.3, a pass of team 1 at 40 s. The target of the failed pass is missing, and it is in no mean. (j3) `test_two_open_actions_beside_one_possession`: a pass of team 1 at 0 s, a goal kick of team 2 with no time, passes of team 2 at 9 and 12 s, a pass of team 2 with no time, a goal of team 2 at 20 s, an action at 40 s. For the goal kick `scores` by possession, the outcome with each aggregation and the shot of its chain are open. `is_possession_loss` is missing for each row of the possession in the middle. (j4) Each reader of spec 3.4.6 on drawn tables with an R in one gap and in two, against a sweep of each place (the form of `readings3.py`): no kept value is wrong. (j5) `test_a_turnover_search_ends_with_the_period`: a turnover late in the first half, a shot of the other team early in the second. The target is 0. (k) A decided possession of R with no start time stands between its neighbours in the windows. (l) `boundary_metrics` with a missing number gives the figures of the pairs without it. (m) `test_a_dead_ball_interval_at_an_action_with_no_time_is_open`, for `resolve_stoppages` with `mode="events"`: such an interval stands in `open_intervals` from its earliest start to its latest end and not in `intervals`; one whose longest length is below the limit stands in neither; with no R `open_intervals` is empty and the rest is the evidence of the base. (n) `test_a_row_that_reads_a_segment_an_open_interval_can_cut_has_no_score`, on a made match with one R at a stoppage, and the same with the stop and its restart both R, and five windows: one holds the interval; one stands before it in the same segment; one reads a segment that is equal in both sets and keeps its values; one reads a segment with the same edges whose player has another run, and loses its score; one has no score, keeps its token and loses its three counts. The scores of the first two and of the row with the same edges are missing with `stoppage_open`, and `coord_stoppage_source` says `events_open` in all but the row that keeps its values. `test_every_source_token_reachable` holds the new token.
- [ ] **Step 2:** Run by path. Expected: (a) gives one value; (b) differs in `n_opportunities` and the probabilities; (i2) gives one possession for the two rows; (j), (j2) and (j3) give 0; (j5) gives the xG of the shot; (k) gives the order of the first seconds; (l) raises `TypeError`; the others give missing possessions of R.
- [ ] **Step 3:** `_compute_possession_boundaries` reads the table with R in its place. Between two rows with a time the number goes up by the least number of starts that each place of R gives (form G). If one place gives no start and another gives one, the possession is missing until the next sure start. A start that is sure for the gap and not for one row counts too: counting only the rows that start a possession at each place makes one possession of two, and 76 of 48,938 rows of the sample get other members (`l2_numbers.out`, `404333f19fc889bb`). The brief merge follows spec 3.3: a start is sure if the gap makes it, or if the team changes and no merge can take it away; it is possible if the gap can make it, or if the team changes and no merge takes it away for certain. A merge starts only at a row that has a row before it in its game and period: the repair of spec 3.3, in both twins. The outcomes, the labels, the shot of a chain and `is_possession_loss` run on the three readings and join with `agreed`; the credits use the way `undetermined`. `is_possession_loss` is also missing for the rows of a possession that more than one row with no number can join, and for these rows. `EmpiricalTurnoverValue` holds one answer for each row at which the possession can have ended (`possession_ends`): in this task with no window, and in A4 with the window beside it. Its scan ends with the period. Three texts of `xtgk/_turnover.py` call the match the only limit of the scan and change with it: the docstring of the class (`:173-174`), the message for a missing `game_id` (`:199-200`) and the docstring of `_opp_first_shot_after_turnover`. The guard itself stays. The docstrings of `summarize_rest_defense` (`by="possession"`) and of the scan say what spec 3.4.6 says of them. The windows sort by the number. `is_possession_loss` is nullable `boolean` with an open value, also in `compute_rest_defense`: its cast to `bool` at `_compute.py:351` raises for a missing value. The sum `n_losses` at `:402` leaves a missing value out, so from this task on it counts an open row as a loss, and it stays the number of today. The docstrings of `add_possessions`, its atomic twin and `possession_windows_from_actions` say that a number is equal only within one call. The table in the docstring of `add_possessions` gets the sentence of spec 3.3: it was measured before the repair of the brief merge.
  The dead-ball intervals follow the four points of spec 3.4. The parts of the second set are made for a period with an open interval alone, by the functions that make the first ones (`_resample_runs`, `_segments_with_count`), so a period with no open interval has the work of today. The docstring of `compute_spectral` gets one sentence: the signal `possession` holds the last team across a possession window that an open edge takes out, so its row for a window of a half can hold the wrong team for that time (spec 2.3).
- [ ] **Step 4:** `collapse_team_xgs` gives each shot with a missing possession its own group. An open shot gets its value, mark and range in Task A7, which computes the figures from a table in which each R has a time. No comparison of the two groupings goes in here.
- [ ] **Step 5:** Run by path on both pandas. Expected: all pass, and the registry entries of `add_possessions`, `possession_windows_from_actions`, `compute_team_coordination`, `compute_rest_defense`, `compute_defensive_credits`, `EmpiricalPossessionValue.fit`, `EmpiricalTurnoverValue.fit` with no window, `boundary_metrics` and the VAEP labels by possession are green. `add_defensive_credit` turns green in A8, because its `n_candidate_frames` of R changes there.
- [ ] **Step 6:** The first stop of the sizes. **It comes before A4 and A5, the two old parts.**

### Task A4 (1): The windows that start at a row (spec 3.3 form W)

**Files:** Modify `silly_kicks/vaep/labels.py:388-547`, `silly_kicks/xtgk/_retention_labels.py`, `silly_kicks/xtgk/_turnover.py:42-88`, `silly_kicks/vaep/formula.py:32-41`, `silly_kicks/tracking/_packing.py`, `silly_kicks/tracking/_ball_contact.py:883-930`, `silly_kicks/corners/_effectiveness.py:60-90`, `silly_kicks/xg/_features.py:80-82`. Test `tests/vaep/test_labels_windowing.py`, `tests/vaep/test_formula_no_time.py`, `tests/xtgk/test_retention_labels.py`, `tests/tracking/test_first_contact_no_place.py`, `tests/corners/test_effectiveness.py`, `tests/xg/test_xg.py`, `tests/xtgk/test_turnover.py`, `tests/tracking/test_packing_secured.py`.

- [ ] **Step 1:** Write `test_a_place_between_the_two_ends_can_decide`, three made tables on which both ends agree: `retains` on the table of spec 3.3; the secured window of `add_packing` on the same form with 3 s; `scores` with 10 s for an R beside a second R, with a goal after them. Each value is missing. Write `test_a_table_with_its_own_possessions`: `retains` gets a `possession_id` with a missing number at the row that decides, and gives no 1 there (the trainer's path, `scripts/train_gk_retention.py:127`). Write `EmpiricalTurnoverValue(window_seconds=10.0)`: an opponent's shot whose longest time from the turnover is above 10 s and whose shortest is below it leaves the turnover out of the mean. Write `test_the_open_end_of_a_period_is_no_observed_time`: the last action of a period is R; `retains` does not read `inf` as a window that was observed. Write for `value`, for the row right after one R: a gap of 4 s and one of 10 s keep the value; gaps of 16 s, 20.001 s and 60 s leave it missing. Two R in a gap of 16 s: the second R has no value, although both stand at the same second at each end of the range. A corner and a penalty right after an R keep their `offensive_value`. R last in the first half: the row after the break has the value that it has with any time for R, and this is not the value of the base, which reads the gap to a missing time as no gap. R first in the second half: the row after it follows the rule of a gap from 0 to `g`. R in the first row of the table, with more than 10 s to the next action: it has a value. Write for `xg_features`: a shot 5 s after a free kick with no time, and an earlier free kick 60 s before. Write `test_a_row_at_the_limit_stays_on_its_side`, one case for each function of the table in spec 3.3: a row at exactly the limit and an R at another place give the value of the base. Write `test_a_label_with_xg_compares_the_two_largest`: a pass at 0 s, a goal at 5 s with an xG of 0.1, an R that is a goal with 0.5, the next action at 30 s, and 10 s: the label of the pass is missing, and with an R of 0.05 it is 0.1. An R that is a goal has the label of a goal in both forms.
- [ ] **Step 2:** Run by path. Expected: red; the value is there where it is open.
- [ ] **Step 3:** Each scan reads its own comparison twice (spec 3.3): a row is in the window for certain by the longest time from the start, and it can be in it by the shortest. It goes over the rows from the start to the last row that can be in the window, and holds the set of the answers that are still possible. Where a row can be in the window and is not for certain, the window can stop before it, so the answer "nothing up to here" goes into the set there. Two rows are in different possessions for certain, possibly or not: from the starts of `_compute_possession_boundaries` where the function makes the possessions, and from `possession_ends` of A3 where the table brings them. One answer is kept, more than one is missing. The labels without a possession need no set. Without an xG a goal among the certain rows gives 1, and one among the possible rows alone gives missing. With an xG the largest one of the certain rows is compared with the largest one of the possible rows, and an unequal pair gives missing. The event of the row itself counts at each place, so it goes into both. `_too_long` reads `time_range` and gives two masks, for the shortest and for the longest gap to the row before. For the ranges `[a, b]` of the row before and `[c, d]` of the row they are `max(0, c - b, a - d)` and `max(d - a, b - c)`. The first row of the table has the gap 0, as on the base (`_prev`). The value is computed with each mask and joined with `agreed`. A table with each R at an end of its range is not enough here: two R in one gap stand together in it. A row with a time and no period keeps its own time as both ends, and a row with neither keeps no value, as on the base. `add_ball_contacts`: a contact or a gap in the ball before the latest second of the next R gives the state `not_known`.
- [ ] **Step 4:** Run by path on both pandas. Expected: all pass, and these registry entries are green: `scores`, `concedes`, `retains`, `value`, `offensive_value`, `defensive_value`, `add_ball_contacts`, `compute_corner_chance_quality`, `xg_features` and `EmpiricalTurnoverValue.fit` with a window. `add_packing` turns green in A8, because its `n_candidate_frames` of R changes there.

### Task A5 (1): The moment of a frame (spec 3.3 form F, 3.4.3)

**Files:** Modify `silly_kicks/tracking/_ghost_gk.py:604-690` with its samples, server and `GHOST_GK_SOURCE_VALUES`, `_ghost_outfield.py`, `features.py:5252-5262` and `:5348-5362`, `_occurrence_labels.py`, `_xshot_occurrence.py`, `_xcross_attempt.py`, `_stoppages.py:126-200`, `:353-410`, `silly_kicks/causal/opportunities.py:400-487`, `silly_kicks/win_probability/_model.py:95-160`, `_state.py:76-86`. Test `tests/tracking/test_match_context_lookups.py`, `test_occurrence_labels.py`, `test_stoppages.py`, `test_ghost_gk.py`, `test_ghost_outfield_model.py`, `test_xcross_attempt.py`, `test_frame_key_any_row.py`, `tests/scripts/test_trainer_stoppage.py`, `tests/test_numeric_text_sites.py`, `tests/causal/test_opportunities.py`, `tests/win_probability/` (the files of the fit and of the states, by path).

**Interfaces:** `prepare_ghost_gk_training_data`, `prepare_ghost_outfield_training_data`, `prepare_xshot_training_data` and `prepare_xcross_training_data` get the keyword `return_left_out: bool = False`. With `True` the last element of the result is a `dict[str, int]`: the rows left out by the cause `score`, `phase` or `label`, counted after each other filter of the function. A row with two causes counts under the first of them. So a trainer reads the counts with no private name. `_build_score_lookup` gives NaN for an open score, and `_build_phase_lookup` gives NaN for an open phase. Produces the token `GHOST_GK_CONTEXT_UNKNOWN = "score_or_phase_unknown"`.

- [ ] **Step 1:** Write `test_two_goals_with_no_time_in_one_gap_leave_the_score_open`, and one test each: an R goal is open for `earliest <= t < latest` and sure at `latest`; the phase with one R corner in a gap of 4 s and of 40 s; a label 0 whose window can hold R is NaN, and a label 1 stays; a training call leaves such samples out in one warning with their count, and `return_left_out=True` gives the same count by cause; both ghosts serve NaN with the new token; `compute_xcross_attempt` gives NaN and counts the frame in its warning, and a call with no actions equals the base; `add_ghost_gk` gives the new token and never `no_keeper` for such an action, and the closed set of `test_serve_source_vocab_is_closed` holds it; a stoppage span whose edge is R is `unknown` between the limits; a label with no time is in `labels_no_time` and not in `labels_in_dropped`; a red card with no time in the fit of the win probability; R whose two ends lie in one interval of the win probability has its probabilities, and R whose ends lie in two has none; a label function that gets the whole table and one that gets the shots alone differ (spec 6), so both read `time_range` before their filter by type.
- [ ] **Step 2:** Run by path. Expected: red, with 0, a number or `dead` where the answer is open.
- [ ] **Step 3:** Implement form F. The derived results of the tree of 2026-12-09 may give lines where their rule is that of the spec. Read each hunk against spec 3.3 first: that form left R open over its whole period.
- [ ] **Step 4:** Run by path on both pandas. Expected: all pass, and each entry of form F in the registry is green but three: `compute_win_probability`, `goal_leverage` and `WinProbabilityModel.fit` need the token of A7 and turn green there.
- [ ] **Step 5:** The second stop of the sizes.

### Task A6 (1): The alignment (spec 3.4.4)

**Files:** Modify `silly_kicks/tracking/_elastic_sync.py`. Test `tests/tracking/test_elastic_sync.py`, `test_elastic_linker_contract.py`.

- [ ] **Step 1:** Write a test with one R in a period of six events: the rows on which three places agree equal the alignment with the time in the table; a row on which they differ has no frame and a missing confidence. Write the comparison with a sweep of each second on that table.
- [ ] **Step 2:** Run by path. Expected: red.
- [ ] **Step 3:** A period with R is aligned at the earliest second, in the middle and at the latest. `link_actions_to_frames_elastic` reads the same result. The docstring names the limit.
- [ ] **Step 4:** Run by path on both pandas, and time the call on one public DFL match with one time taken out. Expected: about three times the base for that period, and the base for each other one. The registry entry `add_elastic_sync` is green.

### Task A7 (1): The figures of a whole match (spec 12)

**Files:** `silly_kicks/_missing.py`, `silly_kicks/team_metrics/_compute.py`, `_columns.py`, `_report.py`, `silly_kicks/match_outcome/_compute.py`, `_columns.py`, `_report.py`, `silly_kicks/restdefense/_compute.py:395-403`, `silly_kicks/win_probability/_compute.py`, `_columns.py`, `_state.py:76-86`, `silly_kicks/metric_contracts.py`, `silly_kicks/feature_glossary.py`. Test `tests/test_missing.py`, `tests/team_metrics/test_compute.py`, `test_report.py`, `tests/match_outcome/test_compute.py`, `test_config.py`, `tests/restdefense/test_compute.py`, `tests/win_probability/test_compute.py`, `test_config.py`, `tests/test_metric_contracts.py`, `tests/invariants/glossary_emitted_columns.py`.

**Interfaces:** Produces, in `silly_kicks._missing`:

```python
class OpenFigure(NamedTuple):
    game_id: Any
    team_id: Any
    figure: str
    lowest: float
    highest: float
    can_be_missing: bool

def in_the_middle(actions: pd.DataFrame) -> pd.DataFrame: ...
def figures_over_range(
    actions: pd.DataFrame, figures: Callable[[pd.DataFrame], pd.DataFrame], limits: Collection[float]
) -> tuple[OpenFigure, ...]: ...
```

- `in_the_middle` gives `actions` with each R in the middle of its range, and at its earliest second where the range has no end. A table with no R comes back as it is.
- `limits` holds 0 s beside the limits of the function. For two R in one gap the distance between them has the same limits (spec 12.2).
- `figures` takes a table of many matches and gives one row for each `(game_id, team_id)`. `figures_over_range` gives it each table of spec 12.2 as a match of its own, so one call computes them all.
- `compute_team_kpis(..., with_range=False)` and `compute_match_outcome(..., with_range=False)`. `report.open_figures` is `None` without the range.
- New columns: `n_open_spells`, `n_open_shots`, `n_losses_open`. New token of `win_prob_source`: `scored_end_unknown`.

- [ ] **Step 1:** Write the tests on made matches whose figures are known by hand. (a) One R between two spells: the value is that of the table with R in the middle, `n_open_spells` is 2, and with the range the lowest and the highest value of each open figure stand against a sweep of 10 ms that also holds each place of the range. The tolerance of (a) and (b2), whose gaps are at most 10 s long: a count is equal; another figure is inside the sweep by at most 0.01 % of the value (`rtol=1e-4`, spec 12.2), and never outside it. (b) `test_the_range_holds_two_actions_in_one_gap`: ten rows at the seconds 2, 6, 10, 16, R1, R2, 43, 49, 53, 54; the teams 2, 1, 1, 1, 1, 1, 2, 1, 2, 2; clearance, pass, foul, clearance, interception, shot, tackle, throw-in, clearance, pass; `start_x` 53, 84, 11, 26, 12, 36, 37, 20, 13, 94; each end at its start, `y` 34. The sweep holds each pair of whole seconds and, from each whole second, the other R at 0, 5, 7 and 10 s with 1 ms to each side: 702 tables (`sweep_fixed.out`). None of its values lies outside the range by more than 0.01 % of the value; the range may be wider. The lowest `pass_tempo` of team 1 is 60 / 23.998, with R1 at 22.999 s and R2 at 29.998 s: the second is just inside 7 s after the first. Places without the distance of the two give 60 / 20.001 there, so the test is red without it. (b1) Two R and `time_to_defensive_action_s`: both on one second, and the second directly after the first. And a team whose whole time in possession hangs on one R: `can_be_missing` is true for its `pass_tempo`, and the docstring says that `highest` has no meaning there. (b2) Three tables against a sweep of 10 ms that also holds each limit itself: two limits that fall on one second, a limit on an end of the range, and a figure that has a value at one place and none at another (`can_be_missing` is true, and the lowest and the highest value are those of the other places). (b3) `test_each_value_of_the_range_is_a_possible_one`: three gaps with an R and a mean, two gaps with an R in one possession and a count, and an R in each of two gaps that are 13 s apart (eight rows: the seconds 1, 4, R1, 14, 27, R2, 37, 40; the teams 2, 1, 2, 2, 1, 1, 1, 2; short free kick, tackle, foul, foul, pass, shot, pass, short free kick; `start_x` 53, 32, 56, 23, 39, 74, 52, 42). There `buildup_opp_won_own_half` of team 2 is 1 with R1 at 4 s and R2 at 34 s, and the range gives no open figure for it. Each value of the range is a value that a table of the sweep gives. The range can be narrower than the sweep there, and the docstring names the cases of spec 12.2. (c) R last in its period. (d) No R: the frame of the base with the new column 0, `open_figures` `()`, and one call of the figures (`call_counter`). (e) `n_losses` less `n_losses_open` is the lowest number of losses, and `n_losses` is the number of the base. (f) R after the last row with a time: the probabilities of the base, with `scored_end_unknown`.
- [ ] **Step 2:** Run by path. Expected: red, `ImportError` for `figures_over_range` and `KeyError` for the columns.
- [ ] **Step 3:** Implement. Each new column has its row in the metric contract and in the glossary, last in its table. `n_open_spells` and `n_open_shots` stay out of the two `*_METRIC_COLUMNS`.
- [ ] **Step 4:** Run by path on both pandas. Expected: all pass, and the registry entries `compute_team_kpis`, `compute_match_outcome`, `compute_win_probability`, `goal_leverage` and `WinProbabilityModel.fit` are green. Then the third stop of the sizes.
- [ ] **Step 5:** On the sample, with the actions of the base tree given to the built functions: 58 of 60 rows with an open figure, 297 open pairs, 187 open spells, 2 open shots, 34 open losses in 26 of the 60 rows (`l2_rest_price2.out`). The time: one process on one core of the DGX with no other run of ours, for each of the 30 matches the least of 7 calls of each tree in turn, and the ratio of the two. The middle ratio of the 30 is at most 1.10 for `compute_team_kpis` with the mark. The measure behind the spec gave 1.043 in the middle and 1.075 at most, and two equal runs on that computer differ by 3 to 7 %. Another number goes to the supervisor. The range of a match takes 12.0 s in the middle and 57.1 s at most (`kpi_zero.out`), so the 30 matches take minutes.

### Task A8 (1): R's own row, the declared rows and the records (spec 3.7, 3.8)

**Files:** Modify `silly_kicks/tracking/utils.py:476`, `:540-627`, `:836-864`, the docstrings at `silly_kicks/tracking/features.py:555`, `:755`, `:1032` and `silly_kicks/atomic/tracking/features.py:925`, `tests/id_gate/_line_b.py:23`, `:409`, `tests/tracking/test_elastic_linker_contract.py:118`, `:217`, `:219`, `tests/tracking/test_tracking_utils_link_multigame.py:248`, `silly_kicks/tracking/_packing.py`, `silly_kicks/spadl/utils.py:2165-2170`, `silly_kicks/tracking/_off_ball_runs.py:120-200`, `tests/id_gate/missing_value_line_b.txt`, `tests/id_gate/missing_value_other_rows.txt`, `tests/id_gate/_row_control.py:34`, `tests/id_gate/test_missing_value_gate.py`. Test `tests/tracking/test_link_no_time.py` (create it if no file holds the case), `tests/spadl/test_game_state_no_place.py`, `tests/tracking/test_off_ball_runs.py`.

- [ ] **Step 1:** Write the tests. `link_actions_to_frames`: `n_candidate_frames` is missing for R and for a row with the mark `reception`, and the column is `Int64`; an action with a time and no frame in the tolerance has 0; a table with neither has `int64`. The elastic linker: missing for R, with a player and without one; a `reception` row with a player has the count of its candidates, and one without a player has 0. Turn the time half of `test_a_row_with_no_period_or_time_has_no_game_state` round: R has the state at its place, and the period half stays. Hold each value of R in the table of spec 3.7 in the registry of A1. `add_off_ball_runs`: R has its runs where each moment of its range gives the same, and they are missing where a run starts or ends inside the range. Write `test_no_declared_reason_names_a_cycle`: no reason in the two files matches a cycle name or "owes".
- [ ] **Step 2:** Run by path and with `-k`. Expected: red, and the second test names 67 rows.
- [ ] **Step 3:** Repair the two linkers: the casts at `:609` and `:856` are the two places that stop a missing count. The places that join the column need no change of their code (`l2_candidate_joins.md` lists them: 16 by `append_pointer_columns`, `add_obso` and `add_space_creation` by the values, 2 atomic ones by `.array`; the atomic `add_defensive_credit` joins as the 16 do). `link_actions_to_frames` gives a missing count to R and to a row with the mark `reception`, the elastic linker to R alone. Two counts of 0 stay in the elastic linker for a row with a time: no player, and a player who is in no candidate frame. Its docstring says that a 0 does not mean "no frame". Give R its `game_state` and its off-ball runs. Take the repaired cases out of the files. Give the rows of a missing period and of a frame row the count of the sample as their reason.
- [ ] **Step 4:** Run the line-B test, the test of the other rows and the two tests of the lists with `-k`, in parts, on both pandas. Expected: all pass, and the registry entries `add_packing`, `add_defensive_credit` and `add_off_ball_run_values` are green: each joins `n_candidate_frames`. After this task the registry has no red entry.

### Task A9 (2): The kick in the action row (spec 4)

**Files:** Modify `silly_kicks/corners/_keeper.py` (the docstring), `silly_kicks/spadl/_restart_kicks.py`, `silly_kicks/spadl/skillcorner.py:349-353`, `silly_kicks/bridge.py`, `silly_kicks/corners/_identify.py`, `silly_kicks/spadl/schema.py:72,122`, `silly_kicks/feature_glossary.py`, and the test files that spec 4 lists, with the three lines of `tests/id_gate/` that name a removed function (`_inputs.py:278`, `test_id_gate.py:79`, `test_missing_value_gate.py:222-243`). The patch goes in after A1 and before A2. It leaves the number of a corner with no time (`corners/_identify.py:141-149`) to A2.

**Interfaces:** `restart_kicks(restarts, frames)` keeps its signature. After the search on detected frames it searches the corners with no kick on each ball row and marks them `kick_estimated`. Removes `bridge.to_estimated_corner_kicks` and `identify_corners(estimated_kicks=)`.

- [ ] **Step 1:** Move the cases of the second search in `tests/spadl/test_restart_kicks.py` to the row of `to_actions`. Add: the corner table with `possessions` equals the expected table that the base gives with `estimated_kicks` (write the expected values into the test first, from the base); without `possessions` the first touch is missing.
- [ ] **Step 2:** Run by path. Expected: red, `reception` in place of `kick_estimated`.
- [ ] **Step 3:** Implement. Remove the two names with their entries in the gates and their pins. The docstrings of `identify_corners` and `add_corner_gk` get the sentences of spec 4.
- [ ] **Step 4:** Run by path on both pandas.
- [ ] **Step 5:** On the sample, the actions of the built `to_actions` equal the table "whole row" of the count behind spec 4 cell by cell, on 30 of 30 matches: 33 of 275 corner rows change (31 and 2) and the time of 3 made dribbles, no row changes its place, no type changes. A difference goes to the supervisor.

### Task A10 (1): The DFL shots (spec 5)

**Files:** `silly_kicks/bridge.py`, `silly_kicks/providers/sportec/parse.py`, `silly_kicks/spadl/sportec.py`, and the tests of the patch.

- [ ] **Step 1:** Apply the test part of `l2_dfl_shots_r2.patch` (`4f466a845db63b81`). Run by path. Expected: four red tests.
- [ ] **Step 2:** Apply the library part. Run by path on both pandas.
- [ ] **Step 3:** Count on the 7 public matches: 3 `shot_penalty`, 4 `shot_freekick`, 19 of 19 goals in the actions. Count the changed rows of each reader that spec 5 names.

### Task A10.1 (1): The angle of an action with no place (spec 4.1)

**Files:** Modify `silly_kicks/vaep/features/spatial.py:104`, `:137`, `silly_kicks/atomic/vaep/features.py:255`, the two entries in `silly_kicks/feature_glossary.py:285`, `:297` (one sentence on a missing place). Test `tests/vaep/test_features.py`, `tests/atomic/test_atomic_features.py`.

- [ ] **Step 1:** Write `test_an_action_with_no_place_has_no_angle_to_the_goal`, for `startpolar` and `endpolar`, and the same for the atomic `polar`. Five rows: no y, no x, the centre of the goal, the goal line beside the centre, and a place in the field. Expected: missing, missing, `0.0`, `np.pi / 2`, and `np.arctan(dy / dx)` with `==`.
- [ ] **Step 2:** Run by path. Expected: red, with `0.0` in the first two rows. The three other rows are right on the base.
- [ ] **Step 3:** The angle is missing where `dx` or `dy` is missing; `np.nan_to_num` stays for 0 / 0.
- [ ] **Step 4:** Run by path on both pandas, with `tests/invariants/test_vaep_geometric_sanity.py`. No stored baseline is made again: the search of spec 4.1 found none.

### Task A11 (2): The sources of a trainer (spec 6)

**Files:** Create `scripts/_time_sources.py`. Modify `scripts/hf_jobs/registry.py`, the 12 `scripts/train_*.py`, `scripts/_two_arm_trainer.py:683`, `scripts/_toy_corpora.py` (its SkillCorner and DFL toys get `time_source`; the corner toy has it, `:1227`), the scaffold template. Test `tests/scripts/hf_jobs/test_plug_and_play.py`, `test_scaffold.py`, `test_headtohead_vintage.py`, one new file `tests/scripts/test_trainer_time_sources.py`.

**Interfaces:** Produces `only_named_times(actions, time_sources, *, provider) -> tuple[pd.DataFrame, dict[str, int]]`: `time_seconds` is missing for each action whose mark is not in `time_sources`, an action with no mark keeps its time, and the second value counts the actions by mark. It raises `ValueError` for a SkillCorner or DFL table with no column `time_source`. DFL is `idsse` in the name of a staged file and `sportec` in `source_provider`, so the helper refuses under both names. It imports no private name of the library.

- [ ] **Step 1:** Write the tests: an adapter with no `time_sources` is refused; `test_a_declaration_blanks_no_action_of_the_base`, one case for each of the six trainers: a table with the marks `event`, `derived`, `kick`, `reception` and `elastic` keeps each time under the declaration of the adapter (spec 6); with `("event",)` it blanks a `reception` row and counts it; the refusal; each of the six trainers calls the helper in its extraction, and five of them in their owner evaluation (one toy match each, with a mark left out: the rows of the fit and of the score change together). `corner_routines` has no owner evaluation (`owner_eval=None`); `corner_routines` leaves a `kick_estimated` corner out; `gk_retention` leaves a distribution with no time out although its label is sure; `xshot_occurrence` on a table with passes between the shots gives the open rows of the whole table, not of the shots.
- [ ] **Step 2:** Run by path. Expected: red, `TypeError` for the field and `ModuleNotFoundError` for the helper.
- [ ] **Step 3:** Add the field and the helper. `gk_retention` gets one more condition in its mask (`train_gk_retention.py:67`). `xshot_occurrence` passes the whole table to `prepare_training_data` alone (`:204`, `:222`). `label_times` of `stoppage_side_columns` (`:217-221`) keeps the shots alone, because it counts shots. Each extract stage declares `time_sources` in its token inputs, so another declaration makes new shards (ADR-052). The counts by cause come from `return_left_out` (Task A5). For `ghost_gk` that is the count in the extract, before `_corpus` takes the rows with a seen keeper (`scripts/train_ghost_gk.py:577-578`), and the key in the metrics names it so. The metrics get the actions by mark and the rows left out by cause, and the card of the model takes that count from them.
- [ ] **Step 4:** Run by path on both pandas. The parity test of each changed trainer runs by path on the DGX.
- [ ] **Step 5:** On the sample, with the actions of the base tree, the rows that go: 5,553, 5,934, 6,441, 53, 0, 5 and 0 for the trainers in the order of spec 6. The counts of `corner_routines` run through the helper with its declaration, and not through a filter on the rows: the helper blanks a time, and the row stays in the table. Another number goes to the supervisor. The earlier run took 4 minutes.

### Task A12 (2): The four raw reads (spec 7). One part that comes out in one piece

**Files:** `scripts/_loader_pining.py:637`, `scripts/validate_gk_decision.py:302`, `scripts/stage_corner_gk_inputs.py:38`, `scripts/validate_shape_graph_roles.py:304`. Test `tests/calibration/test_loader_pining.py`, `tests/scripts/test_loader_pining_stoppage.py`, `test_stage_corner_gk_inputs.py`, `test_validate_shape_graph_roles.py`, `test_parity_validate_shape_graph_roles.py`, `test_gk_decision_battery_kernels.py`.

- [ ] **Step 1:** For each read: run the old and the new reader on the DGX, and compare each value. The matches: the standing sample, 20 SkillCorner matches and 10 StatsBomb matches, all from the cache. The 20 are those with `visibility: public` in the stored match list (`nc/vcor/lists/skillcorner/matches.json`: the open data of SkillCorner, revision `4340d274`, MIT licence). The 10 are from the 291 of the open data of StatsBomb in the same store. The supervisor gave the word for these 30 on 2026-12-26. The output holds sums alone. The sample alone is not enough: its SkillCorner events are Parquet files, so it does not check the CSV form, and it holds no StatsBomb match. The record is written before the run. A difference goes to the supervisor before the old reader goes.
- [ ] **Step 2:** Write one test for each on a small typed table with the known answer. Expected: red.
- [ ] **Step 3:** Replace the four readers. Remove what nothing calls after that.
- [ ] **Step 4:** Run by path on both pandas.

### Task A13 (2): The test of the kick search (spec 8)

**Files:** Test `tests/spadl/test_restart_kicks.py`.

- [ ] **Step 1:** Write `test_a_stay_at_the_flag_before_the_kick_leaves_it_to_the_flight` with the frames of `kicktest/probe.py`: the ball at the flag at 12.0 to 15.0 s, not detected until 17.6 s, at the flag for three frames, not detected until 18.4 s, then the flight of a kick at 18.0 s. `abs(t_kick - 18.0) < 0.2` and `time_source == "kick"`. Expected: it passes on the base.
- [ ] **Step 2:** On a scratch copy of the one file, two changes, one at a time. (a) The first stay at the flag is the kick, as before 4.159.0: the test fails with 15.0. (b) The search reads the flight only if no detected ball was at a flag before it: the test fails, and the two tests at `:303` and `:335` pass. Give the output with the patch.

### Task A14 (1): The records and the documents (spec 3.1, 3.9, 4, 5)

**Files:** ADR-141, ADR-146, ADR-137 (dated amendments), `docs/context/corners.md`, `ingest.md`, `providers.md`, `conventions-core.md`, `tracking-metrics.md:12` (the open dead-ball interval), `docs/research/xtgk_possession_value/GATE_FINDINGS.md` (a second paragraph in its dated note, spec 9), `docs/c4/architecture.dsl` with its page, `CHANGELOG.md`, `AGENTS.md` (trade a line for a line), `TODO.md:29`.

- [ ] **Step 1:** Write the amendments. The old text of a record stays.
- [ ] **Step 2:** The CHANGELOG names each breaking change with the change for a caller, the three numbers of spec 3.4.5 with their counts, the sentence on `reception`, the missing `n_candidate_frames` with its two counts (101 and 1,812 of the 49,039 rows of the sample; the elastic linker 101), the repair of the brief merge as a fix with its count (5 starts in 30 matches, `brief.out`), the end of the turnover search at the end of a period as a fix with its count (0 of 8,124 turnovers of the 47 matches, `half.out`), the cases in which the range on request can be narrower than the true one or has no highest value (spec 12.2), the two new tokens of the coordination tables (`stoppage_open`, `events_open`) with `open_intervals` and `n_open_stoppages`, and the certain values that go missing (spec 3.4.8).
- [ ] **Step 3:** The text of `TODO.md:29` that names this landing changes only with the owner's word.
- [ ] **Step 4:** Run `tests/test_agents_md_budget.py`, the format test of `TODO.md` and the C4 pin test by path.

### Task A15 (2): The count of the built tree (spec 3.4)

- [ ] **Step 1:** Write the record before the run. Both trees, the base and the built one, get the actions of the base. So the counts compare with the table of spec 3.4, and no DFL shot is a difference. The parts of spec 4 and 5 have their own counts in A9 step 5 and A10 step 3.
- [ ] **Step 2:** The oracle is the base tree with R at places in its range. Three kinds:

| Functions | The oracle | Time of the earlier run on the DGX |
|---|---|---|
| Those that spec 3.4 counted at each whole second, and the readers of spec 3.4.6 | Each whole second, the two ends, and 1 ms to each side of each limit of the function | 8, 5, 2.5 and 1 minutes (`l2_rule`, `l2_seven_xt`, `l2_turn`, `l2_turn_atomic`) |
| Those that spec 3.4 names as counted at three places | The two ends and the middle | 12 minutes (`l2_seven`) |
| A value at a frame | The closed form of spec 3.3, because a sweep misses open frames | 4 minutes (`l2_open_rows`) |

- [ ] **Step 3:** The gate. Where the oracle has one value, the built tree gives it. Where it has more, the built tree gives a missing value or its mark. For the figures of spec 12 the built range holds each value of the oracle. `possession_id` and `window_id` are compared by their members.
- [ ] **Step 4:** A value that is missing in the built tree and the same at three places is right or wrong, and three places do not show which. For each such value a search looks for a witness in the gap of its own R: each whole second and each limit of the function. One place with another value makes the missing value right. With no witness the gate is red. Spec 3.4.8 counts the values with no witness that are known: 1 of `is_possession_loss` in the table of `compute_rest_defense`, 5 in the table of `select_rest_defense_samples`, 2 of `scores`, and for R itself 24 of `is_possession_loss` in the second table, 2 of `EmpiricalPossessionValue.fit` and 1 of `retains`. Another count is red. `add_elastic_sync` has no search: its rule is the three places (spec 3.4.4). `compute_team_coordination` has the check of `coord_rule5.py` in place of a search, 3 minutes with 15 workers: no row is kept that changes at one of the nine places, and 612 rows with a score go missing, 2 of them the same at the nine places. A count that a row with no score loses needs no witness.
- [ ] **Step 5:** The control: on the DFL and Gradient Sports matches, which hold no R, and on the 30 matches with each R taken out, each cell of the two trees is equal, except the angle of spec 4.1.
- [ ] **Step 6:** Count the numbers that differ from the base: `possession_id` (14,841, 42,569 and 6,718), `corner_id` (21) and `window_id`, which has no count yet. The CHANGELOG gets the count of `window_id`.
- [ ] **Step 7:** Compare the counts with the table of spec 3.4. They were partly made at three places, so they can differ. Each difference has its cause in the record, and it goes to the supervisor before the reviews.

### Task A16 (1): The checks and the reviews

- [ ] **Step 1:** The lint trio at CI scope. The changed test files by path on both pandas. The registry of A1 has no red entry and no `xfail`.
- [ ] **Step 2:** The scale guards of the functions with a new scan, by path.
- [ ] **Step 3:** The guards of the repository, once, by path, on both pandas: the list comes from the command in `docs/context/ci.md:72`, and the list and its output go into the record.
- [ ] **Step 4:** The reviews of A, B and the supervisor. One answers file for each. The first builder answers each finding.
- [ ] **Step 5:** One full CI run on a throwaway branch. **Owner's gate.**
- [ ] **Step 6:** `/final-review` and `/c4` with a written record.
- [ ] **Step 7:** Commit 1 of three, the code. **Owner's gate**, with the lines by group. The question names the count, three, and the ground of the two others (spec 10). Then the push with a draft pull request to `main`. **Owner's gate.** CI runs for a pull request to `main` and for a push to `main` alone, so commit 2 needs this pull request for its own CI run.

## Phase B: the fits

### Task B1 (1): The data of commit 1 and commit 2 (spec 9, 10)

- [ ] **Step 1:** Make `tc3`, `xshot115` and `xshot17` on the DGX from commit 1, in disjoint workers, after its push. The last run took 29 minutes for the three. `corners` and `xcross_probe` are not made new (spec 9). Compare the counts of matches and rows with the old sets.
- [ ] **Step 2:** Count for each fit the training rows that the rule of spec 6 takes out (for `ghost_gk` in the extract, and among the rows with a seen keeper), and the training rows of `gk_retention` on the 108 matches that get another label or feature. With 0 changed rows there is no fourth fit. The owner hears these counts before the launch.
- [ ] **Step 3:** Write the campaign file: the ghosts, xShot and xCross, with the gates of their last fits, and `gk_retention`, variant `skillcorner`, if its count is above 0.
- [ ] **Step 4:** The upload of the three sets. **Owner's gate.** Then `datasets record` writes `scripts/hf_jobs/datasets.lock.json`.
- [ ] **Step 5:** The comment above `[datasets.corners]` in `scripts/hf_jobs/datasets.toml` (spec 9): what the set does not hold, with its counts. The comment in `scripts/_toy_corpora.py:37-38`: the dates of the staging. The CHANGELOG entry.
- [ ] **Step 6:** Run by path: `tests/scripts/hf_jobs/test_datasets_lock.py`, `test_hf_per_model_characterization.py` and the test of the campaign files. Expected: all pass, with the pins of the new lock.
- [ ] **Step 7:** One full CI run on a throwaway branch. **Owner's gate.**
- [ ] **Step 8:** `/final-review` and `/c4` with a written record. The supervisor reads it against the final diff.
- [ ] **Step 9:** Commit 2 of three, the record of the data. **Owner's gate.** Then the push. **Owner's gate.** The draft pull request of A16 gives the pushed commit its CI run (`.github/workflows/ci.yml:3-7`). That is the green run that the launch needs.

### Task B2 (1): The fits and commit 3 (spec 9, 10)

- [ ] **Step 1:** The preflight, the launch and the retrieve, from commit 2. **Each an owner's gate.** A failed check or job stops there, and its log goes to the supervisor.
- [ ] **Step 2:** Adopt the models that pass. Run the changed test files by path. A model that fails a gate does not ship: the run stops, the shipped model stays, and the failure goes to the owner. No second fit with a changed gate.
- [ ] **Step 3:** The reviews of the fitted part by A, B and the supervisor.
- [ ] **Step 4:** The upload of the nine models of the Hub with their cards. **Owner's gate.** Then their nine new commit ids go into `silly_kicks/_hub_revisions.py`, so commit 3 holds them (ADR-149; `docs/howto/hf-jobs-training.md`, steps 10 to 12).
- [ ] **Step 5:** One full CI run on a throwaway branch. **Owner's gate.**
- [ ] **Step 6:** `/final-review` and `/c4` with a written record. The supervisor reads it against the final diff.
- [ ] **Step 7:** Commit 3 of three, the models. **Owner's gate.** Then the push. **Owner's gate.**

## Phase C: the release

- [ ] **Step 1:** The end of the draft state of the pull request of A16 with its merge, the tag and the release, each on the owner's word, the tag after a green CI of `main`.
- [ ] **Step 2:** The check of the Hub on the released commit (`docs/howto/hf-jobs-training.md`, step 12), on the owner's word. The approved plan had the upload of the models here. ADR-149 puts it before the commit that holds the new ids, so it is Step 4 of Task B2 (1).

## Self-check of this plan against the spec

| Spec | Task |
|---|---|
| 3.2, 3.3 | A1 |
| 3.4, form O | A2 |
| 3.4, form G: the readers of a possession, 3.4.1, 3.4.2, 3.4.6 | A3 |
| 3.4, form G: `value` | A4 |
| 3.4, form W | A4 |
| 3.4, form F; 3.4.3, 3.4.7 | A5 |
| 3.4, the open dead-ball intervals | A3 (m), (n), A14, A15 |
| 3.4.8 | A14 (the CHANGELOG), A15, step 4 |
| 3.4.4 | A6 |
| 3.4.5 | A3, A2 (`corner_id`), A14 (the CHANGELOG), A15 (the counts) |
| 3.7, 3.8 | A8, A1 (the registry) |
| 3.9 | A2, A3, A14 |
| 4 | A9 |
| 4.1 | A10.1 |
| 5 | A10 |
| 6 | A11 |
| 7 | A12 |
| 8 | A13 |
| 9, 10 | A16, B1, B2 |
| 12 | A7 |
| 13 | A1 (no R), A15 |
