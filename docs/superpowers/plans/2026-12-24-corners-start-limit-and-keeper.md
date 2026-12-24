# Corner cycle implementation plan

> **For the builders:** execute this plan with `superpowers:executing-plans`, in the first builder's session. The second builder gives patch files. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Build the spec of the corner cycle in two commits. A run vector gets a limit in time at its start and a mark for each place. The corner table names the source of its kick and leads back to its action. An estimated kick is an option with its own mark. `add_corner_gk` describes the keeper. The two corner models are fitted again in the form that the owner chooses.

**Architecture:** The converter's reading of the possessions becomes two private functions, and the converter and two new bridge functions read them. `identify_corners` takes the two tables of those functions as optional arguments. The keeper is a new pure module of `silly_kicks/corners/`. No action table, no frame and no stored data set changes. The weights are their own commit, because they name the commit that made them.

**Tech Stack:** Python 3.10 to 3.12 (local 3.12.14), pandas 2.3.3 and 3.1.2, numpy, pyarrow, scikit-learn (the fit alone); HF Jobs (`scripts/hf_jobs`); the DGX for the sample run, the comparison and the memo.

**Spec:** `docs/superpowers/specs/2026-12-24-corners-start-limit-and-keeper-design.md`, r8, sha256 `2288c821168252b6` (first 16). Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor.

**Status:** r5: r4 with the tests that the reviews of the built tree asked for, and one more value of the fit record. The owner said on 2026-12-24 that the spec and this plan go into commit 1.

**Words of this plan**

- "The draft" is `D:\Temp\refactor-c6\bridge\c5\first_builder_r2.patch`, sha256 `59d2dbe76ff3579c`, on `5da2fe22`: the 25 files of the first builder with +1020 -100, the shared lines and the six glossary entries joined. A task takes a file or a function from it only after its tests are red on the tree.
- "By path on both pandas" is one `python -B -m pytest <files> -q -p no:cacheprovider --basetemp D:/Temp/refactor-c6/basetmp/<task>` with `.venv` (2.3.3), and one with `D:\Temp\refactor-c6\p3venv` (3.1.2).
- "The patch" in Tasks A4 to A6 is the end state of the second builder's ten files, `D:\Temp\sk-extra\corner_extra_end_state_r4.patch`, sha256 `6f6e53e70eb3fd45`, on `5da2fe22`. One path comes out of it with `git -c core.autocrlf=true apply --include=<path>`, after `--check` gave rc 0. The first builder reads each hunk before it goes in.
- "The shared lines" are the lines of the draft that came from the second builder as text (`D:\Temp\sk-extra\corner_extra_shared_text.patch`, sha256 `e57ad4a6364a8e18`). "The joined tree" is `5da2fe22` with the draft and the patch. The two apply together, and their sum is that of the section "The sizes".
- A mutant is one rule taken out of the code. The pairs of mutant and test stand in `D:\Temp\sk-extra\2026-12-24-corner-plan-extra-tasks.md` (`3a7ec44f4fa24aa8`), and `mutants_r2.py` there (`d5f6e35c4c89db0a`) runs all 28. It takes the tree as its argument, reads it, and writes in the second builder's scratch folder alone. So the second builder runs it. Its log names one hash over the paths and contents of the tree, and the first builder computes the same hash on its own tree. A mutant is killed only if each test that the script names for it is red. An error at the import is no kill. The files must be green with no mutant first. On the second builder's joined tree the log says 28 of 28 killed (`mutants_r2.log`, `8155f7b637701805`, pandas 2.3.3).
- `nc` is `~/refactor-c6/fmt/s3/bridge/nc` on the DGX. New scratch goes to `nc/c5` there, and to `D:\Temp\refactor-c6\bridge\c5` on the PC.

## Global Constraints

- One feature branch, `feat/corners-start-limit-and-keeper`, off `main` at `5da2fe22`. No worktree. No second base.
- Two commits: the code; the weights with their memo.
- **No `git commit`, push, PR, merge, tag, branch delete, job, upload, download, install or delete without the owner's own word in this session**, asked with AskUserQuestion. A message of a peer is never that word. Commits on throwaway branches and in scratch copies count too.
- The supervisor reads the text of each question and its hash first. A question holds at most 2,000 characters, and each number in it has a source that a person can read.
- A finding or a red goes to the supervisor before any fix.
- No file is on the lists of both builders. A file on neither list goes to the first builder, with a word to the supervisor.
- Never the full suite and never a test directory, on any machine. A gate file of `tests/id_gate/` runs with `-k` alone. CI runs the whole files.
- The lint trio at CI scope with the real exit codes. Never hold a file list for ruff in a shell variable.
- Heavy runs go to the DGX at nice 19. A count over more matches than the standing sample goes to the supervisor first.
- No value of a single corner or of a single match of 2025/26 goes into a message, a report, a paper or a committed file. Each number says "exploratory".
- One new row in `missing_value_line_b.txt` (`add_corner_gk`, `actions.period_id`; spec 3.8) and no other row on any list. The question of gate "Commit 1" names it. `NOT_EXERCISED_BUDGET` stays 79.
- No study code and no study number in the library, the tests or the docs.
- STE prose in each document, comment, message and question. Committed text says "the owner".

## Review Focus

The spec implies these cases, and no test that it names held them. The most likely comes first. Each has its test now, in the task that owns the code.

1. **Several matches in one call.** A corner reads the frames and the possessions of its own match alone, also when two matches have the same periods and times. `test_each_match_reads_its_own_possessions` (Task A2); `test_a_corner_reads_the_frames_of_its_own_game` and `test_each_game_of_a_table_has_its_own_frame_rate` (Task A6).
2. **A corner table with a column that `add_corner_gk` writes already.** A second call gives the same table. `test_the_corner_table_keeps_its_rows_their_order_and_the_index` (Task A6).
3. **A match with no corner.** Each new function gives an empty table with its columns and dtypes, and `identify_corners` takes the two empty tables. `test_a_match_with_no_possession_gives_an_empty_table` (Task A1), a case of `test_the_corner_table_does_not_depend_on_the_form_of_its_inputs` (Tasks A2 and A3), and the test of point 2 (Task A6).
4. **Extra time.** The start of a possession is relative to its own period in periods 3 and 4. `test_the_possession_starts_are_relative_to_each_period` (Task A1).
5. **A corner table that a caller filtered or sorted.** `add_corner_gk` keeps the order and the index of its input. The test of point 2 (Task A6).

## The sizes

The sum of the final drafts, by group. The supervisor set the line limit of the cycle from it: library net 977, scripts net 25. The limit is hard. A need above it goes to the supervisor with its cause before the lines are written, and the owner decides. On 2026-12-24 the owner chose the repair of the coded place with a gate (spec 3.6), so the limit of the scripts is net 35. A changed line with net 0 is inside. No test is cut for a limit: the supervisor sets the limit of the tests once, from the final count, with the question of commit 1.

Counted by file on one scratch tree against `5da2fe22`: both drafts joined, and the six glossary entries of Tasks A2 and A6 written. The draft and the patch together give the same sum. The command is `sum_size.py` (`ce11c3013f601f5f`), its output `sum_size_r3.log` (`87306604ad1626ee`), in `D:\Temp\refactor-c6\bridge\c5`. Without the six entries the second builder's script gives the same rows (`joined_size.log`, `0e9dfef772ebbc65`). Section 6 of the spec points here.

| Group | Added and removed | Net |
|---|---|---|
| Library | +1038 -61 | 977, the limit of the cycle |
| Scripts | +51 -26 | 25, the limit of the cycle before the repair of the coded place. The built tree has +64 -29, net 35 |
| Tests | +873 -57 | 816 |
| Generated, `behaviour_matrix.md` (the first builder's count alone) | +104 -24 | 80 |

Not in it: the ten tests that no draft holds (last section; not written), the purity entry of the bridge (Task A3; not written), one changed line of `tests/id_gate/still_red.txt` (Task A7), the documents of Task A10 (not written), the version (one changed line), and the new weights of commit 2.

## The gates

| Gate | Task | The question covers |
|---|---|---|
| Comparison | A9 | the two full fits on the DGX. A second question: do the spec and this plan go into commit 1 |
| Form | A9 | which form becomes the default of `--places`. The run names no form; the owner chooses |
| CI of commit 1 | A12 | one throwaway branch: a commit, a push, a draft PR |
| Commit 1 | A13 | the commit |
| Push 1 | A13 | the push of the branch, and its draft PR |
| Preflight, launch, retrieve | B1 | one dialog: the report of the preflight, 13 jobs, the download of the results |
| Memo run | B2 | the run on the DGX |
| CI of commit 2 | B4 | one throwaway branch |
| Commit 2, push 2 | B5 | the commit; the push |
| Merge | C1 | the PR into `main` |
| Release | C1 | the tag with the release, and the check of the wheel |
| Cleanup | C2 | the scratch folders and the throwaway branches |

---

## Phase A: commit 1, the code

### Task A1: One reader of the possessions, and `to_possession_starts` (spec 3.3)

**Files:**
- Modify: `silly_kicks/spadl/skillcorner.py`, `silly_kicks/bridge.py`
- Test: `tests/spadl/test_restart_kicks.py`, `tests/test_bridge_actions.py`

**Interfaces:**
- Produces in `silly_kicks/spadl/skillcorner.py`: `_possessions(events: pd.DataFrame) -> pd.DataFrame` (columns of the file, plus `start_seconds` and `time_seconds`, both relative to the period; in the order of the start) and `_places(pp, pitch_length: float, pitch_width: float) -> pd.DataFrame` (what `infer_restarts` reads).
- Produces in `silly_kicks/bridge.py`: `_skillcorner_events(tables, meta) -> pd.DataFrame`, `_skillcorner_possessions(tables, reader: str) -> pd.DataFrame` (with `game_id`), and in `__all__`: `to_possession_starts(tables) -> pd.DataFrame` with `game_id`, `original_event_id`, `period_id`, `time_seconds`.

- [ ] **Step 1:** Write `_tables(possessions, **meta)` in `tests/spadl/test_restart_kicks.py`: the typed tables `metadata`, `events`, `events_skillcorner` and `left_out` of made possessions.
- [ ] **Step 2: Write the failing tests.**
  - `test_the_possession_starts_are_those_of_the_native_rows`: the ids equal those of the native action rows in order; the times are `[0.0, 20.0]` for `_GAP`.
  - `test_the_possession_starts_are_relative_to_each_period`: possessions in periods 1 to 4 that each start 5 s after the start of the period; the times are `[5.0, 5.0, 5.0, 5.0]`.
  - `test_only_a_possession_with_a_player_gives_a_start`: rows of another event type and a possession with no player stand in the made file, and none of them gives a row;
  - `test_the_possession_starts_of_the_typed_match_are_its_native_rows` in `tests/test_bridge_actions.py`, on `tables("skillcorner")`: ids and periods equal those of the native rows of `to_actions`, in order. Each time equals the `timestamp` of the typed event, because the native row has the time of the end;
  - `test_the_readers_of_the_possessions_refuse_another_provider`: `ValueError` with `to_possession_starts has no rule for the provider 'dfl'; it reads ['skillcorner']`.
  - `test_a_match_with_no_possession_gives_an_empty_table`: the four columns, no row.
- [ ] **Step 3:** Run the file by path. Expected: `ImportError` for `to_possession_starts`.
- [ ] **Step 4:** Take `_possessions` and `_places` from the draft into the converter, and the bridge functions. The comments of the moved lines move with them.
- [ ] **Step 5:** Run by path on both pandas: `tests/spadl/test_restart_kicks.py`, `tests/test_bridge_actions.py`, `tests/test_public_api_examples.py`, `tests/spadl/test_skillcorner.py`, `tests/spadl/test_skillcorner_restarts.py`, `tests/spadl/test_skillcorner_kick_point.py`, `tests/spadl/test_skillcorner_obe_order_insensitive.py`, `tests/spadl/test_skillcorner_inference_perf.py`. Expected: all pass, and no old test changes.

### Task A2: The columns, the bounds and the first touch of the corner table (spec 3.3)

**Files:**
- Modify: `silly_kicks/corners/_identify.py`, `silly_kicks/corners/_columns.py`, `silly_kicks/feature_glossary.py`, `silly_kicks/corners/_reflect.py`
- Test: `tests/spadl/test_restart_kicks.py`, `tests/corners/test_identify.py`, `tests/invariants/glossary_emitted_columns.py`

**Interfaces:**
- Consumes: `to_possession_starts` of Task A1.
- Produces: `identify_corners(actions, *, provider, gi=None, possessions=None) -> pd.DataFrame` with the columns `kick_time_source`, `t_kick_earliest`, `t_kick_latest`, `action_id`, `original_event_id`, `action_provenance`, `source_provider`, `touch_x`, `touch_y`.

- [ ] **Step 1: Write the failing tests** (names of the draft, and new ones):
  - each value of `kick_time_source` with its two bounds;
  - `test_the_start_of_the_possession_gives_the_first_touch_after_a_kick`;
  - `test_a_corner_with_no_touch_of_its_own_has_no_first_touch`;
  - `test_the_first_touch_is_where_the_possession_starts`: a possession that starts at (95, 40) and ends at (60, 10) gives `touch_x`, `touch_y` of 95 and 40;
  - `test_the_corner_table_does_not_depend_on_the_form_of_its_inputs` (`turned`, `two matches`, `number ids`);
  - `test_actions_with_no_order_or_no_provenance_give_no_lower_bound`; the same test asserts that `action_provenance` is missing there (the draft writes `native`, and the spec wins);
  - `test_a_table_for_restart_rows_is_refused_with_other_actions` for `possessions`;
  - `test_each_match_reads_its_own_possessions`: two matches with equal event ids and other times;
  - `test_the_possessions_change_the_latest_kick_alone`: with and without `possessions`, only `t_kick_latest` of a corner with a detected kick differs, and it does differ.
- [ ] **Step 2:** Run by path. Expected: each fails on a missing column or an unknown argument.
- [ ] **Step 3:** Take the parts of `_identify.py` from the draft, without `estimated_kicks`. Add `touch_x` and `touch_y` from the end of the corner's own row (`_first_touch` of the draft). `_reflect.py` learns the two as an x and a y of the pitch.
- [ ] **Step 4: The glossary.** `tests/invariants/glossary_emitted_columns.py` names the five columns first that the table derives: `kick_time_source`, `t_kick_earliest`, `t_kick_latest`, `touch_x`, `touch_y`. Run `tests/test_feature_glossary_coverage.py` by path. Expected: `test_no_undocumented_columns` is red and names the five. The text of the list says in one sentence why these have an entry and the older window and identify columns have none. That test compares the list with the glossary. `tests/invariants/test_glossary_emitted_columns.py` does not, and it stays green. Then one entry for each of the five. The other four new columns are copies of the action row or of an argument, and the glossary holds derived columns alone. Run the files of this task, the coverage file, `tests/corners/test_corner_orientation_invariance.py`, `tests/corners/test_reflect.py` and `tests/corners/test_columns.py` by path on both pandas. Expected: all pass.

### Task A3: The estimated kick (spec 3.4)

**Files:**
- Modify: `silly_kicks/bridge.py`, `silly_kicks/corners/_identify.py`, `silly_kicks/feature_glossary.py`
- Test: `tests/spadl/test_restart_kicks.py`, `tests/corners/test_identify.py`, `tests/id_gate/_inputs.py`, `tests/id_gate/test_id_gate.py`, `tests/id_gate/test_missing_value_gate.py`, `tests/test_add_star_purity.py`, `tests/test_public_api_examples.py`

**Interfaces:**
- Consumes: `_skillcorner_possessions`, `_places`.
- Produces: `to_estimated_corner_kicks(tables, frames: pd.DataFrame) -> pd.DataFrame` with `game_id`, `original_event_id`, `period_id`, `time_seconds`, `start_y`; `identify_corners(..., estimated_kicks=None)`; the value `kick_estimated`.

- [ ] **Step 1: Write the failing tests** of spec section 8, part 3.4, with the names of the draft. New: `test_the_key_names_the_same_corners_with_an_estimated_kick`, on a made match where `corner_id` changes: the key of spec 3.3 finds the same corners with `estimated_kicks` and without it, and `corner_id` does not. New, in `tests/corners/test_identify.py`, because that file has no failed import: `test_no_script_gives_an_estimated_kick`, with the mark `repo_guard`. It reads each `identify_corners` call under `scripts/` with `ast`, asserts that there are three, and that none has the keyword `estimated_kicks`.
- [ ] **Step 2:** Run by path. Expected: `ImportError` in `test_restart_kicks.py`. In `test_identify.py` the test of the scripts passes, and a mutant that adds the keyword to one call makes it fail.
- [ ] **Step 3:** Take the function and the argument from the draft. The docstring has the limit of the accuracy from spec 3.4.
- [ ] **Step 4:** Give the gates their inputs (`_inputs.py`: the made match of `test_restart_kicks.py` with an estimated rest, because the committed SkillCorner match has no estimated kick; `test_id_gate.py`: the function joins the contract entry of `on_pitch_view`; `OPTIONAL_TABLES`: `possessions` and `estimated_kicks`). `tests/test_add_star_purity.py` gets an entry for `to_estimated_corner_kicks` alone (spec 3.8 has the reason). Run `tests/test_add_star_purity.py` with `-k bridge` and `tests/test_public_api_examples.py`. Expected: all pass. Run the gate files with `-k "identify_corners or to_estimated_corner_kicks or to_actions"`. Expected: no red but the two pins. They change once, in Task A7.

### Task A4: The limit of the start of a run (spec 3.1): the second builder's files

**Files:**
- Modify: `silly_kicks/corners/_encode.py`, `scripts/validate_corners.py`
- Shared, by the first builder: `silly_kicks/corners/_columns.py` (`CORNER_ENCODING_MARKS`, and its place in the encoding schema), `silly_kicks/feature_glossary.py` (the three marks), `tests/invariants/glossary_emitted_columns.py`
- Test: `tests/corners/test_encode.py`, `tests/scripts/test_validate_corners.py`

**Interfaces:**
- Produces: `compute_corner_run_encoding` with `init_frame_time`, `init_detected_share`, `target_detected_share` after its two keys; `FrameSnapshots.shown(period, t, team_id) -> tuple[float, float]`; `FrameSnapshots.canonical` gives `None` for a frame more than 0.2 s from the time, and else a table with the column `detected`; `canonical_pair` gives `detected_i` and `detected_t`.
- `FrameSnapshots.nearest` has no limit, as before. It reads the detection mark too, so SkillCorner or Gradient Sports frames with no `visibility` value raise.

- [ ] **Step 1:** Put the shared lines of this task in: the three marks alone. Each other shared line goes in with the task that step 4c of Task A6 or the table of Task A7 names for its file.
- [ ] **Step 2: Take the two test files** from the patch with `--include`.
- [ ] **Step 3:** Run them by path. Expected: 8 failed, 37 passed.
  - `test_a_frame_more_than_0_2_s_from_the_time_gives_no_run_vector`, four cases: `assert np.False_` (the base gives a vector for a frame 0.201 s away).
  - `test_the_marks_say_what_the_camera_saw_at_each_end`: `KeyError`, no `init_frame_time`.
  - `test_direct_corner_encodes_short_is_nan` and `test_empty_corners_returns_empty_schema`: the list of the columns lacks the marks.
  - `test_a_row_made_before_the_limit_of_the_start_is_never_read_again`: the two old names of the row schemas are still there.
- [ ] **Step 4: Take `_encode.py` and `validate_corners.py`** from the patch.
- [ ] **Step 5:** Run by path on both pandas: the two files, `tests/corners/test_columns.py`, `tests/test_feature_glossary_coverage.py`. Expected: all pass; the two files give 45 passed.
- [ ] **Step 6: The mutants of this task.** `_encode.py` holds the code of A4 and of A5, so these take the place of a first red for each rule. There are 5. They run in Task A6, step 5b, because the script needs the four test files of Tasks A4 to A6:

  The rules: no limit; the limit at 0.3 s; 0.2 s lies outside; the share is always 1.0; the old name of a row schema.

**Done** shows: 45 passed in the two files. The mutants of the list die in Task A6.

### Task A5: The marks, the option and the record of the fit (spec 3.2, 3.6): the second builder's files

**Files:**
- Modify: `scripts/train_corner_routines.py` (`_encode.py` has its part since Task A4)
- Test: `tests/scripts/test_train_corner_routines.py`

**Interfaces:**
- Consumes: `FrameSnapshots.canonical` with `detected` (Task A4).
- Produces: `--places all|detected`, default `all`; `fit_models(..., places="all")`; `cross_validate(..., places=...)`; the row schema `corner-snapshots-5` with the column `detected`; the stage `fit` with `params=("places",)`; in `metrics.json` the values `n_places_estimated`, `n_places_left_out`, `fit_on_detected_places_alone`, `cv.zone_loglik_detected` and `cv.narrowest_zone_m`, and the third gate `no_zone_is_a_point`.

- [ ] **Step 1: Take the test file** from the patch.
- [ ] **Step 2:** Run it by path. Expected: 5 failed, 36 passed.
  - `test_emitted_shard_columns_declared`: the rows have no `detected`.
  - `test_a_fit_on_detected_places_leaves_the_estimated_ones_out_and_says_so`: `TypeError: fit_models() got an unexpected keyword argument 'places'`.
  - `test_the_two_forms_of_a_fit_share_the_places_and_not_the_result`: the two `fit` keys are equal.
  - `test_a_shard_made_before_the_direction_repair_is_never_resumed`: the schema is still `corner-snapshots-4`.
  - `test_the_default_of_the_places_is_one_choice`: `KeyError: 'places'`, because the trainer has no such option.
  - `test_a_corner_with_no_start_frame_keeps_its_end_places` (two cases) is green here, because Task A4 made it so. Without the code of A4 its case 98.3 fails with `{'init': 2, 'target': 2} == {'target': 2}`. The first mutant of A4 shows the same.
- [ ] **Step 3: Take `train_corner_routines.py`** from the patch.
- [ ] **Step 4:** Run the file by path on both pandas. Expected: 41 passed.
- [ ] **Step 5: The mutants of this task.** There are 4. They run in Task A6, step 5b:

  The rules: mark always true; no params on the fit; the record lies; old shard schema.

The default of `--places` changes at the gate "Form" (Task A9) and not here. The places are the third value of `Param("places", str, "all", ...)` and the default of `fit_models` and `cross_validate`. The default of `_moments` is no part of the choice (Task A9, step 6). The parity test runs in Task A8.

**Done** shows: 41 passed. The mutants of the list die in Task A6.

### Task A6: The kick of the ball in the window table, and the keeper at corners (spec 3.5)

**Files, first builder:** `silly_kicks/corners/_windows.py`, `silly_kicks/corners/_columns.py`, `silly_kicks/feature_glossary.py`, `tests/corners/test_windows.py`.
**Files, second builder:** `silly_kicks/corners/_keeper.py`, `_config.py`, `tests/corners/test_keeper.py`, `tests/corners/test_corner_column_liveness.py`, from its end state.

**Interfaces:** `add_corner_windows` gives one more column, `t_kick_ball` (`float64`): the kick that the ball shows, missing where the ball shows none. `add_corner_gk` reads it first, else `t_kick`.
- Consumes: the columns of `identify_corners` (Task A2) with `t_kick_latest`, `touch_x`, `touch_y`, `original_event_id`, `source_provider`; the columns `first_contact_time`, `t_outcome`, `t_kick_ball` of `add_corner_windows`. It works without each of them: the reading that needs it is then missing.
- Produces: `add_corner_gk(corners, frames, *, actions=None, params=None) -> pd.DataFrame`, `compute_corner_gk_coverage(keeper, *, min_fraction=0.5) -> pd.DataFrame`, `CornerKeeperParams`, `CORNER_GK_COLUMNS`, `CORNER_GK_COVERAGE_COLUMNS`, `CORNER_GK_COVERAGE_KEYS`, `CORNER_GK_COVERAGE_METRIC_COLUMNS`.

- [ ] **Step 1: Write the failing test.** `test_the_window_of_a_dfl_corner_starts_at_the_kick_of_the_ball` gets one assertion: `t_kick_ball` is the kick of the ball, and `t_kick` stays the time of the event.
- [ ] **Step 2:** Run it by path. Expected: `KeyError: 't_kick_ball'`.
- [ ] **Step 3:** Add the column. The list of emitted columns names it, and the glossary gets its entry, as in Task A2. Run `tests/test_feature_glossary_coverage.py`, `tests/corners/test_windows.py`, `test_columns.py`, `test_purity.py` and `test_corner_column_liveness.py` on both pandas. Expected: all pass.
- [ ] **Step 4a: Take the two test files** from the patch.
- [ ] **Step 4b:** Run them by path. Expected: two errors at the import, `cannot import name 'CORNER_GK_COLUMNS'` and `cannot import name 'add_corner_gk'`. `test_corner_column_liveness.py` comes in here and not in Task A4, because it imports the keeper. It also holds the liveness of the three marks of Task A4.
- [ ] **Step 4c:** Put the shared lines of the library in (`corners/__init__.py`, `_columns.py`, `feature_glossary.py`, `metric_contracts.py`) and those of `tests/invariants/glossary_emitted_columns.py`. The shared lines of all other test files wait for Task A7. Then take `_config.py` and `_keeper.py` from the patch.
- [ ] **Step 5a:** Run by path on both pandas: `tests/corners/test_keeper.py` and `tests/corners/test_corner_column_liveness.py`. Expected: 43 passed. Then `tests/test_feature_glossary_coverage.py`. Expected: all pass.
- [ ] **Step 5b: The mutants.** One run of the script on a copy of the branch tree, for the 28 of Tasks A4, A5 and A6 (about 12 minutes). Expected: 119 passed with no mutant, then 28 killed and exit code 0. The 19 of this task:

  The rules: needs one frame; estimated places count; own keeper; no turn of x and y; touch place not turned; no upper bound; no clamp; event time of the kick; no fallback of the window; share over shown frames; window not cut; row time not repaired; games mixed; types lost; none for each provider; own team counts; last intervention; picture gives a bound; index lost.

### Task A7: The shared gates and registers (spec 3.8)

- [ ] **Step 1:** Each row of the table of spec 3.8 has one task:

| File | Task | What proves it, by path |
|---|---|---|
| `feature_glossary.py`, `tests/invariants/glossary_emitted_columns.py` | A2, A4, A6 | `tests/test_feature_glossary_coverage.py` passes |
| `corners/_reflect.py` | A2 | `tests/corners/test_corner_orientation_invariance.py` and `tests/corners/test_reflect.py` pass; without the two entries the first one is red |
| `tests/id_gate/_inputs.py`, `test_id_gate.py`, `test_missing_value_gate.py` for the corner table and the estimated kick | A3 | the gate files with the `-k` of Task A3 |
| `tests/id_gate/_inputs.py` and `missing_value_line_b.txt` for the keeper | A7 | the gate files with `-k "corner_gk or declared or exceptions"`; without the row one case is red |
| `tests/id_gate/still_red.txt`, line 8 | A7 | it names the line of the sort and the line of the group by `game_id` in `identify_corners` (145 and 149 on the built tree; 81 and 85 name two lines of the docstring on the base). No test reads the numbers. One changed line |
| `metric_contracts.py` (A6), `tests/test_metric_contracts.py` | A7 | the file passes; without the entry of the new family 5 of its tests are red (measured) |
| `tests/test_add_star_purity.py`, `add_corner_gk` | A7 | the file passes; without the entry `test_meta_registration_complete_per_package` is red (measured) |
| `tests/test_add_star_purity.py`, `to_estimated_corner_kicks` | A3 | one entry beside `bridge:on_pitch_view`, which no draft holds. No test asks for it. A mutant of `to_estimated_corner_kicks` that writes in `frames` makes its case red |
| `tests/test_public_api_examples.py` | A7 | one entry, for the module `corners/_keeper.py`; without it `test_derived_surface_is_fully_accounted_for` is red (measured). The module of the bridge is on the list today, and its functions need an example in the docstring: the file runs in A1 and A3 too |
| `tests/_scale_guarded.py`, `tests/test_scale_guards.py` | A7 | `tests/test_scale_guard_registry.py` passes; without the entry `test_registry_is_superset_of_group_rows_callers` is red (measured). `tests/test_scale_guards.py` with `-k corner_gk` passes |
| `tests/sb360/` | A7 | Step 3 |
| the three pins | A7 | Step 2 |

- [ ] **Step 2:** The pins get the numbers that the gates give. Expected with all parts: 920, 11 and 646, 9, as measured on the joined scratch tree. The third pin is `PICKED_COUNT` in `tests/id_gate/test_flag_gate.py`: 178, because two new functions read a flag column. Another number goes to the supervisor with its cause.
- [ ] **Step 3:** `scripts/render_sb360_matrix.py` makes `behaviour_matrix.md` on the final tree. `test_registry_surface.py` passes with the budget 79.

### Task A8: The sample run and the guards on the built tree

- [ ] **Step 1:** One new clone on the DGX, `nc/c5/final`, from `nc/c4/repo` (nothing is downloaded; `nc/c5/repo` holds the first draft and stays as it is). It gets the diff of the tree with `git apply --index`, and `git write-tree` equals the hash of the PC.
- [ ] **Step 2:** `one_reader.py` on the 30 matches. Expected: 30 of 30 action tables equal; 113, 21, 20 and 1 corners by source; 150 first touches; 0 tables that depend on the row order.
- [ ] **Step 3:** The counts of the keeper on this tree, with the scripts of the second builder. Expected: the counts of spec 3.4 and 3.5. A count that differs goes to the supervisor with its cause. The parity test `tests/scripts/test_parity_corner_routines.py` runs here by path, because it needs a git checkout. Expected: pass.
- [ ] **Step 4:** The guards once by the command of `docs/context/ci.md`, on both pandas. The files of `tests/sb360/` once, by path (about 2 minutes). The files of `tests/id_gate/` with `-k` for the changed functions alone, on both pandas: `-k "corner or to_actions or possession or declared or exceptions or pinned or population or picked or lists or rule_3 or subset or order_gate or keyed"`. These are 254 cases on the joined scratch tree: each function that the cycle adds or changes and that the gates can call, the pins and the lists. The whole files have more than 4,000 cases and take about 84 minutes in one process, so CI alone runs them (Task A12). The cost: a red of a case outside this selection shows first in CI, and then a new tree hash and one more CI run follow. The lint trio: `python -m ruff check silly_kicks/ tests/ scripts/`, `python -m ruff format --check silly_kicks/ tests/ scripts/`, and `pyright` with no path.

### Task A9: The comparison and the choice (spec 3.6)

The run names no form. No step before the gate "Comparison" gives a score of the two forms on real places.

- [ ] **Step 1:** The two commands of the trainer run on made rows. Expected: two `fit` keys and one `snapshots` key, so the two forms read the same rows.
- [ ] **Step 2:** Write the report script in `nc/c5` (scratch, no part of the repository). It reads the two fitted pairs and the two records. It draws the zones of both forms on the pitch. It gives the table by the seven areas of spec 3.6 (their limits are fixed there, before a zone is seen), the number of zones, and the distance of each zone centre from the nearest one of the other form. Two checks with a known answer come first. (a) A pair against itself gives distances of 0 m. (b) Made zone centres: one inside each of the seven areas, and one on each side of each limit of the list in spec 3.6, for corners from both sides of the pitch. Expected: each centre goes to the area that its place was chosen for, and no centre goes to two. Then it runs on the two made pairs of Step 1.
- [ ] **Step 3: Gate "Comparison".** The question says what is shown already, what the run adds (whether each form passes its gates on all matches with the new limit, before commit 1, and how far the two forms lie apart), what its answer changes (the default, only if the owner says so), and that it is two fits with a time that is not measured. It also says that more pairs of the made test named `detected`, and that no number shows `all` to be better either. The run stands first. Its "no" is: no comparison; `all` stays the default, and `detected` is an option. It names what a "no" loses: the spread between the DGX fit and the Hugging Face fit (not measured then), and the first full run of the changed trainer before commit 1, so that a failed gate of `all` shows only after the commit is pushed. A "no" settles the default, so the gate "Form" does not come after it, and the question says so.
  This dialog holds two questions. The answer to the first covers the two fits and nothing else. The second asks if the spec and this plan go into commit 1, and it names the sentence of spec 5.1, point 5. Its answer covers these two files alone, and it is no word to commit. It comes here, so the documents (Task A10), the records and the reviews (Task A11), CI and commit 1 all name one tree.
- [ ] **Step 4:** Both fits on `nc/c4/stage_corners/out`, with `--allow-dirty`, one after the other or side by side by the measured memory. The time of the first one goes into the report. A failed acceptance gate goes to the supervisor before any other step.
- [ ] **Step 5:** The report: the table of spec 3.6 with one sentence in football words for each area, each command, and the hash of the tree and of each output. It goes to the supervisor at once. No value of a single match of 2025/26.
- [ ] **Step 6: Gate "Form".** The question repeats the recommendation that the spec fixed before the run, and the sentence that more pairs of the made test named `detected`. The answer sets the default of `--places`: the third value of `Param("places", ...)`, the defaults of `fit_models` and `cross_validate`, and the one word in `test_the_default_of_the_places_is_one_choice`, which is changed first and is then red. The default of `_moments` stays `all` in each case, because `cross_validate` reads the held-out places with it, and spec 3.6 takes `zone_loglik` on all places. If the default changes: `tests/scripts/test_train_corner_routines.py` by path on both pandas, and the parity test by path on the DGX, before Task A10.
- [ ] **Step 7: The coded place** (spec 3.6), after the owner's choice of the repair with a gate. The tests go in first and are red. Then `scripts/train_corner_routines.py` changes. Both fits run again on the new tree, and the report goes to the supervisor first, with the number of places that the rule took, by provider, as totals. A failed gate goes to the supervisor before any other step.

### Task A10: The documents (spec 9)

- [ ] **Step 1:** ADR-151 (the keeper at corners) and the amendment of ADR-146, with what spec 9 names for each. "A default of the library; no published source" stands beside each setting that has no source.
- [ ] **Step 2:** `docs/context/corners.md`, with the new key in place of the old one, `docs/context/ingest.md`, `docs/context/gk-metrics.md`. `docs/research/corner_routines/` gets the note of the comparison with the sentences of spec 3.6. The numbers of the new pair come with commit 2.
- [ ] **Step 3:** `AGENTS.md`: the corner line and the ingest line name the new functions, and words go out of the same two lines. The file stays at or below 28,228 bytes. `TODO.md`: the keeper part of the TF-46 row goes out; line 28 says 14 cases, 9 functions and 7 places, by the owner's word at the gate of commit 1.
- [ ] **Step 4:** `docs/c4/`: the text of the corner container, the relations of the bridge, the two counts.
- [ ] **Step 5:** `CHANGELOG.md` with the changes of spec section 4, and `silly_kicks/_version.py`. The number is the next free one, read at this step. The heading has the day of the planned tag.
- [ ] **Step 6:** If the answer of Task A9 is yes, the spec and this plan join the tree here, with their final text. Run by path: `tests/test_agents_md_budget.py`, `tests/test_todo_md_format.py`, `tests/test_howto_links_wired.py`, `tests/test_version_single_source.py`, `tests/test_c4_aggregator_count.py`, `tests/test_c4_feature_column_count.py`, `tests/test_c4_dsl_description_cap.py`, `tests/test_c4_import_edges.py`, `tests/test_feature_glossary_notice_linkage.py`. Expected: all pass. A search of the diff for a study name, a study number, a finding id and a message id gives 0 hits.

### Task A11: The records and the reviews

- [ ] `/final-review` and `/c4`, each with a written record that names the tree hash.
- [ ] The mutants on the final tree: one for each rule of spec 3.3 and 3.4 by the first builder, and the 28 of the second builder's files by its script, on both pandas. The record names the hash of the tree, and it lists each mutant with the rule of the spec that it stands for. A mutant counts as killed only if each test that the list names for it is red.
- [ ] A and B read the working tree. No open finding.

### Task A12: CI of commit 1 (gate "CI of commit 1")

- [ ] **Step 1:** The supervisor reads the two records of Task A11.
- [ ] **Step 2: The gate.** One question: a commit on a throwaway branch, its push and a draft PR, for the one tree hash. That is the hash that the records of Task A11 name. The spec and this plan are in that tree or not, by the answer of Task A9.
- [ ] **Step 3:** CI on all legs of the real `ci.yml`. A red goes to the supervisor before a fix. A fix of the tree makes a new hash, and the CI run starts again.

### Task A13: Commit 1 and its push (two gates)

- [ ] **Step 1: Gate "Commit 1".** The tree hash is that of the green CI run. The question names the lines added and removed by group, and these facts: the declared row with the owner's word of 2026-12-09 and L2 (spec 3.8), the new column `t_kick_ball` of a released function, the run vectors that become missing (1,341 of 3,196 in 467 SkillCorner matches, which the owner chose), the denominator of `gk_detected_fraction`, the three released functions that refuse SkillCorner or Gradient Sports frames with no `visibility` value, the numbers of the three pins on the final tree, the version, the correction of `TODO.md` line 28, and what is not measured. If the spec is in the tree, the question also has the sentence of spec 5.1, point 5. It says that the commit adds no action column and changes no stored data.
- [ ] **Step 2: Gate "Push 1".** The push of the branch and its draft PR. CI green on commit 1.

## Phase B: commit 2, the weights

### Task B1: The one fit (spec 3.7; one dialog with three questions)

- [ ] **Step 1:** Read `docs/howto/hf-jobs-training.md`. `status` and `launch --dry-run` of `cycle6_refit.toml --jobs corner_routines` from commit 1. Expected: 13 jobs, no model but the corner pair, and the default of `--places` that the owner chose.
- [ ] **Step 2: Gates "Preflight", "Launch", "Retrieve".** After the yes: the preflight. A failed check stops here. Then the launch, `status` until each unit is done, and `retrieve` with its checksums. A failed unit goes to the supervisor before a second try.

### Task B2: `verify`, the spread, the memo run

- [ ] **Step 1:** `verify` in refit mode. Expected: the three acceptance gates pass. The comparison with the released pair goes into the record and does not gate.
- [ ] **Step 2:** The spread between the DGX fit and the Hugging Face fit of the chosen form: each number that both `metrics.json` hold, and the largest difference of each weight array. The DGX record is older than `n_places_left_out` and has no such key; for `all` the new record must say 0. If the owner chose no comparison, there is no DGX fit, and the memo says that the spread is not measured.
- [ ] **Step 3: Gate "Memo run".** Then `scripts/validate_corners.py` on the DGX with the new pair and with the released pair, 8 workers each, from a clean clone of commit 1. The clone comes from `nc/c4/repo` and gets commit 1 by a `git bundle` from this PC, so nothing comes from GitHub. The form is `nc/vcor/run_vcor.sh` with new folders, on the files of the keep list: `vcor/raw`, `vcor/lists`, `fit/corner_roster.json`. No download. The two row schemas are `corner-validity-7` and `corner-divergence-3`.

### Task B3: `adopt`, the memo, the cards and the documents

- [ ] **Step 1:** `adopt` for the two artifacts `corners_run_zone` and `corners_routine`. It stops before a commit. The two weight folders change (five files each), and `docs/artifacts/observed.json`.
- [ ] **Step 2:** `docs/artifacts/manifest.toml`: the training commit by `adopt`, a new `refit_event` by hand. Each number of a card is read against `metrics.json`.
- [ ] **Step 3:** The memo in `docs/research/corner_routines/`, `docs/context/corners.md` and `CHANGELOG.md` name each new number, marked "exploratory". If the number of zones or routines changes, the CHANGELOG says that a stored vector has another width.
- [ ] **Step 4:** Run by path on both pandas: `tests/corners/test_bundled_weights.py`, `tests/corners/test_routine_model.py`, `tests/corners/test_routines.py`, `tests/corners/test_corner_column_liveness.py`, `tests/test_bundled_card_citations.py`, `tests/test_artifact_manifest.py`, `tests/test_public_api_examples.py`, `tests/tracking/test_probe_hash_invariance.py`, `tests/scripts/hf_jobs/test_adopt_folders.py`, `tests/scripts/hf_jobs/test_registry.py`. Then the guards and the lint trio, as in Task A8.
- [ ] **Step 5:** `/final-review` and `/c4`, each with a written record that names the tree hash. A and B review the diff, each alone. The supervisor reads the record. No open finding.

### Task B4: CI of commit 2 (gate "CI of commit 2")

- [ ] As Task A12, for the tree of commit 2.

### Task B5: Commit 2 and its push (two gates)

- [ ] **Step 1: Gate "Commit 2".** The question names the held-out numbers of the new and of the released pair, the form, the three gates, the spread, the lines by group, and the CI run.
- [ ] **Step 2: Gate "Push 2".** CI green on commit 2. There is no upload to the Hub: the pair ships in the wheel.

## Phase C: the end

### Task C1: The merge and the release (two gates)

The merge is a merge commit, as in each earlier cycle, because the records of the weights name commit 1.

- [ ] **Step 1:** The heading of the CHANGELOG has the day of the tag. If the day has changed, the change goes to the owner before the merge.
- [ ] **Step 2: Gate "Merge".** The draft PR becomes ready, then the merge. CI green on `main`.
- [ ] **Step 3: Gate "Release".** The tag and the release. Then the check of the wheel in a new environment under `D:\Temp\refactor-c6\`: its version, the hashes of the new pair, and one call each of `add_corner_gk` and `to_possession_starts`. The question names the download and the install.

### Task C2: The wrap-up (gate "Cleanup")

- [ ] **Step 1:** The state note, the release register and the memory.
- [ ] **Step 2: The gate.** The keep list ends with the supervisor's word that the second builder is done. The question lists each scratch folder with its size and each throwaway branch. The session looks at each target again before the delete, and lists before and after. No folder of another project or of the second builder is on the list.

---

## Where this plan adds to the spec

1. **The sizes** stand here alone, and section 6 of the spec points to them.
2. **Ten tests** that no draft holds: `test_the_first_touch_is_where_the_possession_starts`, `test_only_a_possession_with_a_player_gives_a_start`, `test_the_possession_starts_of_the_typed_match_are_its_native_rows`, `test_the_possessions_change_the_latest_kick_alone`, `test_the_key_names_the_same_corners_with_an_estimated_kick`, `test_the_possession_starts_are_relative_to_each_period`, `test_a_match_with_no_possession_gives_an_empty_table`, `test_each_match_reads_its_own_possessions`, `test_a_corner_with_no_touch_of_its_own_has_no_first_touch`, `test_no_script_gives_an_estimated_kick`.
3. **The end state of the second builder** takes the place of its chain of patches. A task takes its test files first, and then its code.
4. **A made run of the two fit commands and of the report script** (Task A9, steps 1 and 2) comes before the gate "Comparison". It reads no real place.
5. **A search of the diff** for a study name, a finding id and a message id (Task A10, step 6).
