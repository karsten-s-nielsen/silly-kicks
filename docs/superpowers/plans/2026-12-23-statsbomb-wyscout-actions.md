# Bridge cycle 4 implementation plan

> **For the builder:** execute this plan in this session with `superpowers:executing-plans`. The owner's standing rule bans subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Build the spec of bridge cycle 4 in three commits. The StatsBomb and Wyscout actions come from the bridge at every site. `sb360`, `corners` and the World Cup 2018 test file are made again. Seven defects on `main` are repaired. Six models are fitted and compared. The floor of the goalkeeper decision is measured with the weights that ship.

**Architecture:** The converters keep all rules. Two new functions in `silly_kicks/bridge.py` give them the facts of the typed tables, and each loader and script takes its actions from `to_actions`. The record of the data and the weights are their own commits. A campaign reads the data revisions from its own commit, and the weights name the commit that made them.

**Tech Stack:** Python 3.10 to 3.12 (local 3.12.14), pandas 2.3.3 and 3.1.2, numpy, pyarrow, PyTables 3.11.1 (the World Cup file alone); HF Jobs (`scripts/hf_jobs`); the DGX for sample runs and the staging.

**Spec:** `docs/superpowers/specs/2026-12-23-statsbomb-wyscout-actions-design.md`, approved by A, B and C, sha256 `37b8fc0ed54d2aa0`. Read the spec section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to C.

**Status:** r6 of the plan. A, B and C approved r1, and r2 holds their notes. r3 adds Task A8a and what follows from it, by the owner's decision 147. It also names a second file with pinned scores (Tasks C5 and C6). r4 adds Task C4a and what follows from it, by the owner's decision 148. r5 says which step sets the day in the heading of the release. A, B and C approved r3, r4 and r5. r6 changes this paragraph alone. Not a part of a commit unless the owner says so (Task A14).

**Words of this plan**

- "The draft" is `D:\Temp\refactor-c6\bridge\nx\sp\cycle4_draft.patch` (`f187483db852b118`) on `56fdfa19`, plus the made World Cup file (`540fd28b9a537d98`).
- "Take a file from the draft" is `git apply --include=<path>` with that patch. The filter reads the new name of a moved file.
- "Row n" is row n of the table in spec 3.11: the changes of the build against the draft.
- "By path on both pandas" is one `python -B -m pytest <files> -q -p no:cacheprovider --basetemp D:/Temp/refactor-c6/basetmp/<task>` with `.venv` (2.3.3), and one with `D:\Temp\refactor-c6\p3venv` (3.1.2). The second has no `huggingface_hub` and no `statsbombpy`. So the four `bootstrap_observed` tests of `test_adopt.py` are red there on `main` too, and the tests that need `statsbombpy` are skipped. `.venv` and CI run them.
- "The final tree" is the working tree at the end of Task A8a, and after each later change of a file.
- `nc` is `~/refactor-c6/fmt/s3/bridge/nc` on the DGX. New scratch goes to `nc/c4` there, and to `D:\Temp\refactor-c6\bridge\c4` on the PC.
- `nx/sp`, `b3` and `c4` with no `nc` before them are folders of `D:\Temp\refactor-c6\bridge` on the PC.

## Global Constraints

- One feature branch, `refactor/bridge-statsbomb-wyscout-actions`, off `main` at `56fdfa19`. No worktree. No second base. No copy of the library for a single item.
- Three commits (the owner's decision 75): the code; the record of the data; the weights. No other commit on the branch.
- **No `git commit`, push, PR, merge, tag, branch delete, job, upload, download, install or delete without the owner's own word in this session**, asked with AskUserQuestion. A message of A, B or C is never that word. Commits on throwaway branches and in scratch copies count too. The table "The gates" lists each question.
- C reads the text of each question and its hash first. A question holds at most 2,000 characters. Each number in it has a source that a person can read. After a yes the session runs the action itself.
- A finding or a red goes to C before any fix. A finding that the spec does not cover stops that item.
- A read from the network that writes a file is named in the same message. A run that tries to fetch when it must not is a finding.
- Never the full suite and never a test directory, on any machine. CI is the full-suite gate. A gate file of `tests/id_gate/` runs with `-k` alone.
- The lint trio at CI scope, with the real exit codes: `ruff check silly_kicks/ tests/ scripts/`, `ruff format --check silly_kicks/ tests/ scripts/` (0.15.7), and bare `pyright` 1.1.409 with pandas-stubs 2.3.3.260113 on the DGX (`nc/pyci`). Never hold a file list for ruff in a shell variable.
- Heavy runs go to the DGX at nice 19. A count over more matches than the standing sample (spec 3.10) goes to C first. C allowed the full count of Task A11 part c and group B of Task C4.
- No value of a single 2025/26 corner or of a single licensed match goes into a message, a report, a paper or a committed file. Counts and pooled numbers only.
- Private HF storage goes to `karstenskyt`, never to the `silly-kicks` org.
- No release number in the spec or in this plan. Task A14 reads the next free number.
- STE prose in each document, comment, message and question. Committed text says "the owner", and holds no detail of the owner's PC.
- `date -u` runs alone, right before each message. Each message ends with "This message is no approval to commit or push."

## Review Focus

The spec implies these five cases, and no test that it names holds them. The most likely comes first. Each has its test in the task that owns the code.

1. **A Wyscout folder with no `players.json`, `teams.json` or `competitions.json`.** The driver stops, and the error names the missing file. Task A4: `test_a_wyscout_folder_with_a_missing_file_names_the_file`.
2. **The same command after a failed match.** It tries that match again on the same store, and the fit ends. Task A7: `test_the_same_command_reads_a_repaired_match_again_and_the_fit_ends`.
3. **A Wyscout match with extra time and a shoot-out.** The actions equal those of the converter but for the ids. Task A1: `test_a_wyscout_match_with_extra_time_and_a_shootout_equals_the_converter`.
4. **Frames given to `to_actions` for StatsBomb 360.** The actions are the same with the frames and without them. Task A1: `test_statsbomb_actions_do_not_depend_on_the_frames`.
5. **A Wyscout player with events and with no record in `players.json`.** The action keeps the id as text. Task A1: `test_a_wyscout_player_with_no_record_keeps_the_text_id`.

## The gates

Each line is one question to the owner. C reads its text first. A stop of a run is a further question (Task C4), and so is a floor that does not hold (Task C4a). The spec calls the gates of commit 1 and commit 3 "gate 1" and "gate 3".

| Gate | Task | The question covers |
|---|---|---|
| CI of commit 1 | A14 | two throwaway branches: two commits, two pushes, two draft PRs. And if the spec and this plan go into commit 1 |
| Commit 1 | A15 | the commit |
| Push 1 | A15 | the push of the branch, and its draft PR |
| Staging | B2 | `sb360` and `corners` on the DGX |
| Uploads | B3 | the two private repositories |
| CI of commit 2 | B4 | one throwaway branch: a commit, a push, a draft PR |
| Commit 2 | B5 | the commit |
| Push 2 | B5 | the push |
| Preflight | C1 | the two preflights (each uploads a report) |
| Launch | C2 | the six fits |
| Retrieve | C3 | the results, and three open matches for `verify` (downloads) |
| CI of commit 3 | C6 | one throwaway branch, as for commit 2 |
| Commit 3 | C7 | the commit |
| Push 3 | C7 | the push |
| Hub upload | C7, C8 | the upload to `silly-kicks/xsuccess-v1`, and runs 1 and 2 of `scripts/validate_hub_variants.py` (downloads). The model with its card if expected success changes, and the card alone if not (Task A8a) |
| Merge | C8 | the PR into `main` |
| Release | C8 | the tag with the release, the check of the wheel, and run 3 of `scripts/validate_hub_variants.py` (the last two download) |
| Cleanup | C9 | the scratch folders, the throwaway branches, their PRs |

**An answer holds for one state.** Two questions stand before their action: the retrieve (Task C3) and the Hub upload (Task C7). Each text names the time of the action, and the state that the answer is for. A change of that state before the action ends the answer. The question then goes to the owner again.

**The day of the release.** The heading of the release in `CHANGELOG.md` holds the day of the tag, in the owner's local time. Commit 1 writes the day of its own tree. Step 4 of Task C6 sets the day of the planned tag, so that CI and commit 3 hold it. The questions of commit 3, of the merge and of the release each give this day. If there is no commit 3, commit 2 is the last commit before the merge. A wrong day is then a question of its own, before the merge.

**The records of a commit** are those of `/final-review` and `/c4`, and for commit 1 that of the mutants. Each record names the tree hash that it covers, from `git write-tree` with an own index file. At the gate of a commit, each record names the tree of that commit. After a later change of a file:

- **`/final-review` and `/c4`:** the record gets an addition. It reads the diff between the two trees, names each file of the diff, and gives the new tree hash. C reads the addition before the gate.
- **The mutants:** all run again on the new tree, if the diff names a file in `silly_kicks/`, `scripts/` or `tests/` other than `silly_kicks/_version.py`. If not, an addition to the record gives the new tree hash and the files of the diff.

## The trees of this cycle

- **The main folder** holds the branch, each edit and each commit. At commit 2 it is also the controller of the campaigns, with its own `.venv-hfjobs`. So no second clone runs a campaign, no wrapper changes the interpreter of `verify`, and no file is carried between trees.
  - The price: no edit in this folder from the launch until `adopt` ends. The longest fit takes 172 minutes (spec 6). Drafts of documents wait in `D:\Temp\refactor-c6\bridge\c4`.
  - `adopt` refuses a tree with an untracked file. If the owner keeps the spec and this plan out of commit 1, both files go into the same scratch folder directly after commit 1. So each later check of `git status --short` can hold.
- **One clone on the DGX,** `nc/c4/repo`. It is made from the clone `nc/hv3/repo`, which is there, so nothing is downloaded. Nobody edits in it.
  - In phase A it holds `56fdfa19` and the diff of the main folder. `nc/c4/sync.sh` resets it to `56fdfa19`, applies the diff with `git apply --index --binary`, and compares `git write-tree` with the tree hash of the main folder.
  - Then it goes to commit 1 (the staging), to commit 3 and to the released commit (Task C8). Each commit comes from the PC as a `git bundle`.
- **Plain folder copies on the DGX,** `nc/c4/mut`, for the mutants. They have no repository.

---

## Phase A: commit 1, the code

### Task A1: The library (spec 3.1, 3.4; row 6)

**Files:**
- Modify: `silly_kicks/bridge.py`
- Create: `tests/_sb_raw.py` (the old `scripts/_sb_raw.py` stays until Task A3)
- Test: `tests/test_bridge_actions.py`

**Interfaces:**
- Produces: `to_actions(tables: Mapping[str, pa.Table], frames: pd.DataFrame | None = None) -> pd.DataFrame` for `"statsbomb"` and `"wyscout"`, with ids as text (dtype `object`).
- Produces in `silly_kicks/bridge.py`: `_statsbomb_actions(tables, meta, frames)`, `_wyscout_actions(tables, meta, frames)`, `_with_typed_ids(actions, tables, meta, kinds)` in place of `_gs_with_typed_ids`, and `_EVENT_ID_KINDS`.
- Produces in `tests/_sb_raw.py`: `flatten_events(events, match_id, *, surface_native=())`, `parse_metadata(raw) -> dict`, and `with_a_made_shot(events: list[dict]) -> list[dict]`. The last one adds a shot with the id `made-shot` and the xG 0.1 at the end.

- [ ] **Step 1:** Write `tests/_sb_raw.py` with the content of the draft and `with_a_made_shot`. Take `tests/test_bridge_actions.py` from the draft.
- [ ] **Step 2: Add the tests that spec 8 marks "new in the build".**
  - `test_statsbomb_actions_equal_the_converter_on_the_providers_own_file` gets two more changes of the file: `_with_a_stated_shot_fidelity` (the match file states `shot_fidelity_version` "2" alone, for the away shot with a height) and `_with_two_passes_at_one_time`. It compares each match two times: as read, and with the rows of each table turned (`_turned(given)`).
  - `test_a_statsbomb_event_that_the_tables_leave_out_gives_no_action`, for `{"type": {"id": 999, "name": "New"}}` and for `{"period": None}`. It asserts `given["left_out"].num_rows == 1`, and actions equal to those of the file without that event.
  - `test_wyscout_actions_equal_the_converter_on_the_providers_own_file` gets two events with one `eventSec`, and the turned tables.
  - `test_a_wyscout_event_that_the_tables_leave_out_gives_no_action`, for `{"eventId": 99, "subEventId": 990}` and for `{"matchPeriod": None}`, with the same two assertions.
- [ ] **Step 3: Add the tests of Review Focus 3 to 5.**
  - Shoot-out: made events in `1H`, `2H`, `E1`, `E2` and `P`, with `duration` "Penalties". Assert `set(actions["period_id"]) == {1, 2, 3, 4, 5}` and equality with the converter but for the ids. `_wy_from_the_file` gets the codes `E1` 3, `E2` 4 and `P` 5.
  - Frames: `assert_frame_equal(to_actions(given, to_frames(given)), to_actions(given), check_exact=True)` for `tables("statsbomb")`.
  - No record: remove the player 201 from the players file. Assert that `"201"` is in the `player_id` of the actions.
- [ ] **Step 4:** Run the file by path on both pandas. Expected: each new test of the two providers fails with `to_actions has no rule for the provider`, and each test of DFL, Gradient Sports and SkillCorner passes.
- [ ] **Step 5:** Take `silly_kicks/bridge.py` from the draft. Rename `_SB_ID_KINDS` to `_EVENT_ID_KINDS` (three places). Add to the docstring, at `tables`: "A StatsBomb or Wyscout event of ``left_out`` gives no action (ADR-142)."
- [ ] **Step 6:** Run the file again. Expected: all pass. If a test of step 2 or 3 fails, the draft has a defect: stop, C.

### Task A2: The World Cup 2018 test file (spec 3.5; rows 4 and 5)

**Files:**
- Modify: `scripts/build_worldcup_fixture.py`, `tests/id_gate/_inputs.py`, `tests/datasets/statsbomb/README.md`, `tests/datasets/statsbomb/spadl-WorldCup-2018.h5` (binary; not in the patch)
- Test: `tests/scripts/test_worldcup_fixture.py` (create)

**Interfaces:**
- Consumes: `to_actions` of Task A1.
- Produces: `builder._convert_match(match, cache_dir, *, no_cache, verbose, quiet) -> tuple[int, pd.DataFrame]` with integer ids, flags as `float64`, and the column `possession`.

- [ ] **Step 1:** Take the test file from the draft. Run it by path on pandas 2. Expected: `test_the_worldcup_file_holds_what_the_converter_gives` fails on the file of `main`. The other three fail too, because the script of `main` does not have the names that they read.
- [ ] **Step 2:** Take the script, `_inputs.py` and the README from the draft. Run the test file. Expected: the first test fails, three pass.
- [ ] **Step 3: The match list has no age (row 4).** Write `test_the_script_reads_a_stored_match_list_of_any_age`. The stored list gets the time 0 (`os.utime`), and `builder._fetch_url` is removed (`monkeypatch.delattr`). Assert that `builder._fetch_manifest(cache, no_cache=False, verbose=False, quiet=True)` returns the stored list. It fails with `NameError`. Then remove `_MANIFEST_CACHE_MAX_AGE_SECONDS` and the age branch. The test passes.
- [ ] **Step 4:** Make the file: `.venv/Scripts/python.exe -B scripts/build_worldcup_fixture.py --quiet --cache-dir D:/Temp/refactor-c6/bridge/nx/sp/raw_cache`. After step 3 it reads stored files alone. Expected: sha256 `540fd28b9a537d98…`, 5,634,132 bytes. Run the test file on both pandas. Expected: five pass.
- [ ] **Step 5: The README (row 5)** names the integer ids, the flags as numbers, and the extra column `possession` with its 2,090 empty values, all dribbles.
- [ ] **Step 6:** Run the readers of the file by path on both pandas, on the DGX in `nc/c4/repo` after `sync.sh`. They are the 21 files that `nc/nx/sp/readers_cy.sh` names, and the four id-gate files with the `-k` text of `nc/nx/sp/gate_cy.sh`. Expected for the 21: 403 passed on each version. These are the 401 of the draft, the new test of step 3, and `test_parse_roster_lineups_shape`, which goes in Task A3. For the id gate: 1,138 on pandas 2 and 1,136 on pandas 3 (spec 8).

### Task A3: The StatsBomb loaders; the raw helper goes to the tests (spec 3.2, 3.3; rows 3, 7 and 8)

**Files:**
- Modify: `scripts/_loader_pining.py`, `scripts/_sb_open_data.py`, `scripts/_typed_store.py`, `scripts/build_sb360_coverage.py`, `scripts/validate_sb360_licensed_corpus.py`
- Delete: `scripts/_sb_raw.py`, `scripts/_sb_roster.py`, `tests/scripts/test_sb_roster.py`
- Test: `tests/scripts/_frozen_loader_4ac26d0.py`, `tests/scripts/test_build_sb360_coverage.py`, `tests/scripts/test_loader_pining_events_only.py`, `tests/scripts/test_loader_statsbomb.py`, `tests/scripts/test_loader_typed_frames.py`, `tests/scripts/test_sb_open_data.py`, `tests/scripts/test_sb_open_data_refs.py`, `tests/scripts/test_sb360_open_e2e.py`, `tests/scripts/test_sb_raw.py`, `tests/restdefense/test_e2e_method.py`, `tests/test_bridge_released_frames.py`
- Test, the import line alone: `tests/duels/test_e2e.py`, `tests/invariants/_loaders.py`, `tests/spadl/test_add_possessions.py`, `tests/spadl/test_cross_blocked_unchanged.py`, `tests/spadl/test_cross_provider_parity.py`, `tests/spadl/test_statsbomb.py`, `tests/territory/test_counterfactual_e2e.py`, `tests/territory/test_e2e.py`, `tests/test_bridge_statsbomb.py`, `tests/test_xthreat_statsbomb_e2e.py`

**Interfaces:**
- Consumes: `to_actions`, `tests._sb_raw` (Task A1).
- Produces: `build_statsbomb_match(paths)` (no `match_id`), `_statsbomb_actions(tables) -> (actions, home_team_id)`, `FRAMES_FORM = "typed-4"` in `scripts/_loader_pining.py`.
- Produces: `load_open_data_match(ref, *, preserve_native=(), cache_dir=None) -> LoadedMatch` with text ids and a text `home_team_id`; `OpenDataRef.home_team_id` stays an integer.

- [ ] **Step 1:** Take the test files from the draft. Run the changed ones by path. Expected red:
  - `test_load_open_data_matches_wrapper_is_4ac26d0_with_text_ids`: integer ids on `main`.
  - `test_statsbomb_events_only_actions_are_byte_identical_to_the_full_build`, and each loader test that calls `build_statsbomb_match(paths)`: the function of `main` wants a `match_id`.
  - `test_a_keeper_who_claims_is_on_the_acting_side_in_a_picture_of_the_cross_too`: the item of the coverage study has four parts. And the pin `sb360-coverage-5`.
  - `test_the_counts_above_are_the_counts_of_one_form`: the pin `typed-4`.
- [ ] **Step 2:** Take the five scripts from the draft. Delete the three files. `git grep -n "scripts._sb_raw\|_sb_roster" -- scripts tests` gives no line. Run the files again. Expected: all pass.
- [ ] **Step 3: Two writers of one cache file, and the note of the atomic writer (row 3).** In `test_sb_open_data_refs.py`:
  - `test_two_loads_may_write_one_match_list_at_the_same_time`: a patched `os.replace` runs a second `_cached_json` between the write and the rename of the first. Both return the payload. Red on the draft: `FileNotFoundError`.
  - `test_a_load_with_no_cache_folder_leaves_no_file_to_confirm`: `_write_confirm.clear()`, a load with no cache folder, then `_write_confirm.confirm_writes(settle_s=0) == 0`.
  - The code: `_cached_json` writes with `scripts._driver._write_bytes_atomically(path, json.dumps(payload).encode("utf-8"))` and then calls `scripts._write_confirm.forget(path)`. The second test is red without the call of `forget`.
- [ ] **Step 4: One event id two times (row 8).** `test_a_file_that_holds_one_shot_two_times_loads`, in `test_sb_open_data_refs.py` and in `test_loader_statsbomb.py`. The events file holds the made shot two times (an exact copy). Assert two actions with the id `made-shot`, both with the xG 0.1 and the player name. Red on the draft: `InvalidIndexError`. The code: `drop_duplicates("event_id")` before `set_index("event_id")` at the three calls (the xG of the stored loader; `native` and `players` of the open-data loader).
- [ ] **Step 5: The outputs that no test held.** These are green at once. Task A9 shows with a mutant that each can fail.
  - `test_build_statsbomb_match_gives_the_provider_xg`: `{"made-shot": 0.1}` is the whole xG of the match.
  - `test_build_statsbomb_match_attaches_roster_identity`: the positions are `{"Midfield"}` and the jerseys `{1}`.
  - `test_load_open_data_match_is_event_only_with_names_and_xg`: with `preserve_native=("possession",)` the column holds the values of the file.
  - `test_a_shot_with_no_xg_and_a_player_with_no_name`, for both loaders: three shots with the xG 0.1, `null` and no such field give `[0.1, nan, nan]`. One player with the name `null` has no name, and the others have one.
- [ ] **Step 6 (row 7):** `tests/scripts/test_sb_open_data.py:54` becomes `assert home in set(actions["team_id"])`. It is an end-to-end test: Task A11 part d runs it.
- [ ] **Step 7:** Run the files of this task by path on both pandas, without the end-to-end marks. Expected: all pass.

### Task A4: The Wyscout driver (spec 3.4)

**Files:**
- Modify: `scripts/validate_team_kpi_reliability.py`
- Test: `tests/scripts/test_team_kpi_reliability.py`

**Interfaces:**
- Consumes: `to_actions`; `silly_kicks.ingest.wyscout.read_wyscout_matches`, which is a generator.
- Produces: `_load_wyscout_pappalardo_matches(wyscout_dir, match_ids=None, *, max_matches=None)`, which gives `(match_id, actions)` in the order of the matches file; the shard version `team-kpi-4`.

- [ ] **Step 1:** Take the test file from the draft. Expected red: `test_the_wyscout_matches_come_in_file_order_with_the_actions_of_the_bridge`.
- [ ] **Step 2 (Review Focus 1):** Add `test_a_wyscout_folder_with_a_missing_file_names_the_file[players.json | teams.json | competitions.json]`. The folder of `_wyscout_dir(folder)` loses that file. Assert `FileNotFoundError` with `Path(e.value.filename) == folder / name`. Red on `main`, which reads the folder without a word.
- [ ] **Step 3:** Take the script from the draft. Run the file by path on both pandas. Expected: all pass. If the missing file gives another error, stop: C.

### Task A5: The keys of the stored results (spec 3.6; defect 4)

**Files:**
- Modify, the form of a load: `scripts/_events_admission.py`, `scripts/_item_outcome.py` (docstring), `scripts/_xt_corpus.py`, `scripts/_pass_completion_pining.py`, `scripts/build_skillcorner_s1_event_validity.py`, `scripts/build_tf56_positioning_validity.py`, `scripts/build_tf60_layer3_arm_values.py`, `scripts/calibrate_tracking_defaults.py`, `scripts/calibrate_xt_bandwidth.py`, `scripts/measure_cover_shadow_argmax_agreement.py`, `scripts/measure_gs_shot_distribution.py`
- Modify, a version by hand: `scripts/build_cross_definition.py`, `scripts/build_territory_ranking_census.py`, `scripts/evolve_xsuccess_features.py`, `scripts/validate_match_outcome_calibration.py`, `scripts/validate_territory_counterfactual.py`, `scripts/train_match_outcome_dependence.py`, `scripts/train_win_probability.py`, and the version lines alone of `scripts/train_xsuccess.py` (two) and `scripts/train_pass_completion.py` (one)
- Test: `tests/scripts/test_frames_form.py`, `tests/scripts/test_xt_corpus.py`, `tests/scripts/test_build_tf56_positioning_validity.py`

**Interfaces:**
- Consumes: `FRAMES_FORM` (Task A3).
- Produces: `events_only_loader(...)` returns `Load(load, FRAMES_FORM)`. `xt_count_pass(load_actions=)` takes a `Load[pd.DataFrame]` and passes its form on.

- [ ] **Step 1:** Take the three test files from the draft. Expected red: `test_an_events_only_load_has_the_form_too`, `test_a_count_pass_must_name_the_form_of_its_load`, `test_each_driver_that_gets_frames_names_the_form_in_each_token`.
- [ ] **Step 2:** Take the scripts from the draft, but not the two success trainers. Edit the three version lines of those two by hand: `xsuccess-shard-2`, `pass-completion-shard-2`.
- [ ] **Step 3:** Run the three files by path on both pandas. Expected: all pass.
- [ ] **Step 4:** Compare the new versions with the list of spec 3.6. `git grep -nE '"(xsuccess-shard|pass-completion-shard|match-outcome-shard|win-probability-shard|cross-def-sb|census-fit|census-score|xsuccess-evolve-shard|match-outcome-calibration|match-outcome-calibration-stats)-1"|sb360-coverage-4|team-kpi-3' -- scripts` gives no line.

### Task A6: The acceptance gates, the campaign files and the corner number (spec 3.8, 3.9; defects 1 to 3)

The owner approved the gates of the three trainers on 2026-12-23, before this task ("Yes, all three (Recommended)", decision 146).

**Files:**
- Modify: `scripts/_open_data_stages.py`, `silly_kicks/xsuccess/_training.py`, `scripts/train_receiver_model.py`, `scripts/train_corner_routines.py`, `scripts/hf_jobs/identity.py`, `scripts/hf_jobs/campaigns/cycle1.toml`, `scripts/hf_jobs/campaigns/cycle6_refit.toml`, and the line `"acceptance": od.acceptance(metrics),` alone of `scripts/train_xsuccess.py` and `scripts/train_pass_completion.py`
- Test: `tests/scripts/_xsuccess_fit_oracle.py`, `tests/scripts/test_train_pass_completion.py`, `tests/scripts/test_train_receiver_model.py`, `tests/scripts/test_parity_pass_completion.py`, `tests/scripts/test_parity_receiver_model.py`, `tests/scripts/test_parity_xsuccess.py`, and in `tests/scripts/hf_jobs/`: `test_adopt.py`, `test_adopt_folders.py`, `test_campaign_cycle1.py`, `test_floor.py`, `test_hf_per_model_characterization.py`, `test_identity.py`, `test_registry.py`

**Interfaces:**
- Produces: `_open_data_stages.acceptance(metrics: Mapping[str, Any]) -> dict[str, bool]` with `brier_beats_base_rate` and `ece_within_max` (at most `WinProbabilityParams.default().ece_max`, 0.10).
- Produces: `train_receiver_model.acceptance(rows, top1) -> dict[str, bool]` with `top1_beats_random_choice`. The chance is the mean over the passes of 1 / the number of candidates.
- Produces: the metrics of expected success hold `ece`; `delta=0.0` for the corner pair; `cross_commit_differences` reads each folder below; the campaign jobs of spec 3.8.

- [ ] **Step 1:** Take the test files from the draft. Expected red: the two acceptance tests, `test_a_rematerialize_of_the_bundled_pair_stops_on_the_smallest_loss`, `test_the_files_of_every_bundle_of_a_job_are_compared`, `test_cycle1_covers_the_spec_job_set`, and the pins of the two campaign files. The three parity tests run on the DGX in `nc/c4/repo` before step 2. Expected red: `KeyError: 'acceptance'`, because the three trainers write no gate on `main`.
- [ ] **Step 2:** Take the seven code files from the draft. Write the acceptance line into the two success trainers by hand. Expected: the two trainers equal the files of the draft (`git diff --no-index` with the tree `nx/cy`, line ends aside).
- [ ] **Step 3:** Run the test files by path on both pandas, without the three parity tests. Expected: all pass. The three parity tests run again on the DGX. Expected: all pass.

### Task A7: A failed match stops the fit (defect 5; row 1)

**Files:**
- Modify: `scripts/train_match_outcome_dependence.py`, `scripts/train_pass_completion.py`, `scripts/train_receiver_model.py`, `scripts/train_win_probability.py`, `scripts/train_xsuccess.py`, `scripts/train_ghost_outfield.py`
- Test: `tests/scripts/test_a_failed_match_stops_the_fit.py` (create), `tests/scripts/test_compute_contract.py:158`

**Interfaces:**
- Consumes: `run_in_process(pipeline, args, *, store, data_root, prov=None)` (`tests/scripts/_stage_harness.py`), `StageIncompleteError`; the toy corpora of `scripts/_toy_corpora.py`. The file imports `LoadedMatch` at its head, so no test needs the mark `repo_guard`.

- [ ] **Step 1: Write the test, one case for each of the eight places.** One unit of a made corpus is damaged. The run raises `StageIncompleteError` with `<stage>: 1 unit(s) failed (tolerance 0): ['<key>']`. So the stage that reads these rows does not start. For seven places that is the fit. The stage `deploy` of the receiver runs after the fit, and there it is `assemble`.
  - The four open-data trainers, stage `extract`: the seams of `scripts._sb_open_data` as in `_patch_open_data` of `test_train_pass_completion.py`, with a load that raises for one match.
  - The receiver (stages `extract`, `pool`, `deploy`) and the outfield ghost (stage `extract`): a staged corpus with one damaged frame file. It holds the column `source_provider` alone.
- [ ] **Step 2:** `test_member_declares_a_valid_pipeline` asserts for each trainer and driver that each stage has `max_failures == 0`. The census is the one named exception, with its reason: its own check refuses a failed match before `adopt` (`fresh_zero`, `scripts/hf_jobs/registry.py:140`).
- [ ] **Step 3 (Review Focus 2):** `test_the_same_command_reads_a_repaired_match_again_and_the_fit_ends`, `@pytest.mark.slow` with its reason (ADR-023). The real command of `scripts.train_pass_completion` runs on a served toy of the open data, with one events file taken away. The toy and its server are `build_open_data` and `serve_open_data` of `scripts/_toy_corpora.py`. The command runs through `cli` of `tests/scripts/_parity.py`.
  - First run: exit 3, and `incomplete: 0 pending, 1 failed (tolerance 0)` in stderr.
  - The file comes back, and the same command runs again: exit 0, and `metrics.json` with `n_attempted` 4 and `n_failed` 0.
  - The test needs `statsbombpy` and a git tree. So it runs on the DGX and in the `slow` job of CI.
- [ ] **Step 4:** Run both files, and the slow test on the DGX. Expected: each of the eight cases fails, with `DID NOT RAISE` or with the error of a later stage. The static test fails for each of the six trainers. The slow test fails at its first run, which ends with exit 0.
- [ ] **Step 5:** Remove the eight lines `max_failures=None`. The default of `scripts/_stages.py` is 0. In the receiver remove the branch that counts failed matches (`:395-397` on `main`): nothing reaches it, and nothing reads `n_failed_matches`. Run both files on both pandas, and the slow test on the DGX. Expected: all pass.

### Task A8: The tool that compares two receivers (defect 6; row 2)

**Files:**
- Modify: `scripts/train_receiver_model.py` (`_owner_eval_receiver`)
- Test: `tests/scripts/test_train_receiver_model.py`

- [ ] **Step 1:** Write `test_the_comparison_tool_gives_the_rows_of_the_trainer[statsbomb | gradientsports]`. The same staged files go through the stage `extract` of the trainer and through `build_eval("receiver_model", <folder>, certification="owner")`. Assert `rows["label"].sum() > 0` and `assert_frame_equal(rows, ctx.upstream("extract"), check_dtype=False)`.
  - StatsBomb: the match of `_traj_match(receiver_on_ray=True)`, whose receiver has no row in the frame. The toy of the receiver holds the real ids, so with it the test would pass on `main`.
  - Gradient Sports: `_gs_match(1)`, with player ids in the frames.
- [ ] **Step 2:** Run it. Expected: the StatsBomb case fails with `EvalDataUnavailableError`, the other passes.
- [ ] **Step 3:** The tool takes the rule of the trainer: `labeling_strategy=labeling_strategy_for_provider(f.stem.partition("__")[0])`. Run the file on both pandas. Expected: all pass.

### Task A8a: The card of a model follows its fit (defect 7; the owner's decision 147)

Three shipped cards name a commit that did not make their weights: pass completion, expected success and the receiver. The spec does not hold this defect. The owner put it into commit 1.

- **The cause of the first two.** The fit writes its own `MODEL_CARD.md`, and `_bundle` in `scripts/hf_jobs/adopt.py` does not take it. So the old card stays in the wheel.
- **The receiver** has no card writer. Its text repeats fields of `metrics.json` by hand, and four places are wrong:
  - It calls its 30 matches "open-data matches" with `corpus_visibility: public`. The record says `restricted`, and the matches are licensed (spec 3.7).
  - It says 7,229 passes, and the record says 7,230.
  - It names the commit of an older fit.
  - Its command has two options that the trainer does not have.

**Files:**
- Modify: `scripts/hf_jobs/adopt.py` (`_bundle`), the first line of `scripts/train_receiver_model.py`, and three cards: `silly_kicks/expected_passing/weights/MODEL_CARD.md`, `silly_kicks/xsuccess/weights/MODEL_CARD.md`, `silly_kicks/tracking/_receiver_weights/default/MODEL_CARD.md`
- Test: `tests/test_bundled_card_citations.py`, `tests/test_model_cards_match_bundles.py`, `tests/scripts/hf_jobs/test_adopt.py`

- [ ] **Step 1: The commits.** `test_a_card_names_no_commit_but_its_own`, one case for each of the eight cards in the wheel.
  - A commit in a card is a name of 40 digits, or the 7 digits after `_commit=`. Each one must be the `training_commit` or `run_commit` of the `metrics.json` beside the card, or its start.
  - `test_a_card_with_the_commit_of_another_fit_fails`: a made card with a foreign commit in each of the two forms. Both are found, and its own commit is not.
  - The cards of the Hub are not in this rule. Five of them name an older fit or an older Hub version on purpose.
- [ ] **Step 2: The class of the data.** `test_a_card_calls_its_data_open_exactly_for_a_public_model`, one case for each of the 18 entries of `docs/artifacts/manifest.toml` that have a card. The card holds `open data`, `open-data`, `statsbomb-open` or `corpus_visibility: public` if the `tier` of the entry is `public`, and only then. The entry is the record: for the receiver it also holds `corpus_visibility` = `restricted`, and a present test compares that with `metrics.json`.
- [ ] **Step 3: The tool.** `test_adopt_takes_the_card_that_the_fit_wrote`. A fit with a card gives the wheel its text, and `_bundle` names the file in its answer. The line ends of the wheel's file stay. A fit without a card leaves the card.
- [ ] **Step 4:** Run the three files by path on both pandas. Expected red: the commit test for the three cards; the class test for the receiver alone; the test of the tool. The made card of step 1 passes at once, because it tests the reader of the test file.
- [ ] **Step 5: The code and the cards.**
  - `_bundle` writes the card of the fit with `_write_text_keep_eol`, if there is one. Its docstring says so.
  - Pass completion and expected success: the text of `render_model_card` on the shipped `metrics.json`. Changed: the commit, the command of pass completion, and one new line in each card with the count and the hash of the matches.
  - Receiver, by hand from `metrics.json` and the trainer. The data: "30 licensed StatsBomb 360 matches, which cannot be redistributed (`corpus_visibility: restricted`)". The count: 7230. The commit stands in the generated line alone. The heading above that line names no release (today it says 4.140.0). The command: `python -m scripts.train_receiver_model --dataset sb360 --pool-dataset tc3 --pool-provider gradientsports --corpus-visibility restricted --corpus-n-matches 30 --run-all`, with `--store`, `--data-root` and `--out`.
  - The first line of `scripts/train_receiver_model.py` calls the matches licensed.
- [ ] **Step 6:** Run the three files again, and the four other files that read one of these cards: `tests/scripts/hf_jobs/test_corpus_scope_gate.py`, `tests/scripts/test_tf54b_drivers.py`, `tests/test_card_regions.py`, `tests/test_artifact_manifest.py`. Expected: all pass on both pandas, but for the four `bootstrap_observed` tests that `p3venv` cannot run.

**What follows from this task**

- The card of expected success now differs from the card on the Hub. So `silly-kicks/xsuccess-v1` gets an upload in each case (Tasks C7 and C8).
- `adopt` takes the card of each model whose fit writes one. A note by hand goes into such a card after `adopt`, and the how-to says so (Task A12).
- The question of the gate of commit 1 gives the counted lines of this task. The owner had an estimate for decision 147.

### Task A9: The mutants (spec 8)

Each mutant is one changed place in a copy of the final tree on the DGX (`nc/c4/mut`). The named test files run, and at least one test must fail. A mutant with no red test is a finding: C.

- [ ] **Step 1:** The 38 of the draft again, with the scripts `sb_mut.sh`, `sb_mut2.sh`, `wy_mut.sh` and `wc1.sh`. By part: library 6, stored loader 2, open-data loader 4, form 4, HF tools 5, Wyscout 10, World Cup 7. The xG of the stored loader changes on its one line.
- [ ] **Step 2:** The five other gaps of the draft (`sb_mut3.sh`, `sb_mut4.sh`):
  - the shot fidelity not given
  - the StatsBomb rows not sorted, and the Wyscout rows not sorted (two)
  - position and jersey exchanged
  - a column of `preserve_native` always missing
- [ ] **Step 3: The new ones:**

| Mutant | Must fail |
|---|---|
| the records of `left_out` go to the converter too, one mutant for each provider | `test_a_statsbomb_event_that_the_tables_leave_out_gives_no_action`; `test_a_wyscout_event_that_the_tables_leave_out_gives_no_action` |
| `max_failures=None` back, one mutant for each of the eight places | its case of Task A7, and the static test |
| `labeling_strategy="id"` back in the tool | the StatsBomb case of Task A8 |
| one fixed temporary name for a cache file; and no call of `forget` | the two tests of Task A3 step 3 |
| a missing xG read as 0; a missing name read as the text "None". Each in the two loaders | `test_a_shot_with_no_xg_and_a_player_with_no_name` |
| the age rule back | `test_the_script_reads_a_stored_match_list_of_any_age` |
| each of the three `drop_duplicates` away | `test_a_file_that_holds_one_shot_two_times_loads` |
| `_bundle` does not take the card of the fit | `test_adopt_takes_the_card_that_the_fit_wrote` |
| an old commit back in a card | its case of `test_a_card_names_no_commit_but_its_own` |
| the old sentence on the data back in the card of the receiver | its case of `test_a_card_calls_its_data_open_exactly_for_a_public_model` |

- [ ] **Step 4:** The record `nc/c4/mutants.txt`: number, file, changed line, the tests that fail. The counts of this file go into the text of the gate of commit 1.

### Task A10: Verification of the code

- [ ] **Step 1: The tree on the DGX.** `sync.sh` brings `nc/c4/repo` to the final tree. No commit. Its tree hash equals that of the main folder, which `git write-tree` gives there with an own index file.
- [ ] **Step 2:** Each changed and new test file by path there, with `-m "not e2e"` and its exit code, on pandas 2.3.3 (`nc/fit/venv`) and 3.1.2 (`~/refactor-c6/ci-p3-sbp`). Both hold `statsbombpy` and `xgboost`.
  - These run there too: the five parity files of the open-data trainers and the receiver, the slow test of Task A7 step 3, `test_train_ghost_outfield.py` and `test_parity_ghost_outfield.py`. They need a git tree.
  - The open data comes from a local server. The proxy variables send each other address to a closed port, so nothing is downloaded.
- [ ] **Step 3:** A table of the changed and new tests that this run does not execute: by mark, by `-k`, or by a skip (`-rs` gives the reason). It names the place where each runs: CI by the name of the job, or Task A11 part d. "No run" is a finding. The counts come from `--collect-only -q`, file by file.
- [ ] **Step 4:** The lint trio, with the exit codes.
- [ ] **Step 5:** The repository guards by path, with the command of `docs/context/ci.md:72-73` (145 files today). Expected: exit 0. `tests/test_ci_durations_coverage_wired.py` collects the whole suite, so CI runs it.
- [ ] **Step 6:** A script (`D:\Temp\refactor-c6\bridge\c4\draft_diff.py`) compares the final tree with the draft, file by file. It lists each file that differs, with the row of spec 3.11 or the task that explains it. A difference with no reason is a finding. It lists the tests of `main` that are gone: the nine of spec 8, and no other. It also gives the lines by group for the gate of commit 1.

### Task A11: The runs on the final tree (step 3 of spec 7, parts a to f)

Each run writes into a new folder under `nc/c4/`. Each result file has a sha256 in the cycle record. A number that is not the expected one stops the task: C gets the number and the cause.

- [ ] **Part a, the standing sample.** The released tree `nc/hv3/repo` against `nc/c4/repo`, with the scripts of the draft's runs in `nc/nx`:
  - 86 open matches: the form of `sample86.sh` (`od_dump_ids.py` on both trees, then `od_cmp.py`).
  - 10 stored matches: `draft_dump.py` on both trees, then `draft_cmp.py`. They compare each column of the stored loader.
  - Ten matches of `sb360`: `idform_frames.py`, the rows of the receiver trainer and of the corner trainer with the frames.
  - 70 Wyscout matches: `wy_driver_cmp.py`.
  - Expected: 0 different values but those of spec 4, that is 55 times and 435 players of Wyscout.
- [ ] **Part b, the World Cup file.** `scripts/build_worldcup_fixture.py` on the stored raw files `nc/nx/sp/raw_cache`, with `--output` in the new folder. Expected: the bytes of the file in the tree.
- [ ] **Part c, the full count.** `full_count.py` on the 3,961 open matches with 12 workers. The new version also keeps, for each match, `match_shard(...)`, `pass_rows_for_match(...)` and `onball_rows_for_match(...)` of the three trainers, in three files. Its control runs first. Expected: 0 matches refused, 0 events in `left_out`, 0 values not equal, 7,964,268 actions. The text of the gate of commit 1 gives the hash of the file list.
- [ ] **Part d, the end-to-end files.** The eight files of `e2esb.sh` on the stored snapshot, on both pandas, with no network. First the stand-in for `statsbombpy` gives the lineups in the shape of the real package. Its `_by` does not unwrap a list of pairs today. Expected: each test of the eight files runs and passes.
- [ ] **Part e, the six fits on sample data.** `run_local_e2e` of `scripts/hf_jobs/dgx_e2e.py`, with the data of spec 7. The ten units of `sb360` and the ten of `corners` come from `scripts/materialize_tc3_frames.py` in `nc/c4/repo`, with `--allow-dirty`: these units judge nothing and go nowhere. The pool of the receiver is ten Gradient Sports units of `tc3`, as links to the files of the live revision (`nc/rs/tc3/out`). Expected: each stage ends. The record holds the seconds and the peak memory of the heaviest stage of each fit.
- [ ] **Part f, the two comparison scripts,** on the data of spec 7.
  - `cmp_public.py`: Brier, ECE and AUC, and the split of the pass rows by the old and the new rule.
  - `cmp_receiver.py`: top-1, with `build_eval`.
  - Each gives for group A and for group B: both models on the same rows, the difference, and its 95 % range. The range comes from 2,000 draws of matches with the seed 20261223.
  - Each proves itself first: a model against itself gives 0, and a planted difference is counted. The numbers of this run judge no model.

### Task A12: The documents (spec 9)

**Files:** `docs/superpowers/adrs/ADR-150-the-statsbomb-and-wyscout-actions-through-the-bridge.md` (create; check first that the number is still free), ADR-062, ADR-128, ADR-130, ADR-145, ADR-146 (dated amendments), `AGENTS.md` (the Ingest bullet, and line 141 with the text of spec 3.3), `docs/context/ingest.md`, `docs/context/corpus-drivers.md` (lines 16 and 25), `docs/howto/hf-jobs-training.md` (the comparison of a job with more than one bundle; in step 8, that `adopt` takes the card of the fit; and in step 10, that a repository with no pin can go up after the commit), `docs/howto/compute-pipelines.md:49`, `docs/c4/architecture.dsl:46` with `architecture.html`, `CHANGELOG.md`.

- [ ] **Step 1:** ADR-150 with the five subjects of spec 9, then the five amendments. Each amendment has the date, and names what changed and why. That of ADR-128 also holds the rule of Task A8a. It says that the card hashes in `docs/artifacts/observed.json` are those of the adoption, so a later edit of a card leaves them.
- [ ] **Step 2:** `AGENTS.md`: `tests/test_agents_md_budget.py` by path. `tests/fixtures/agents_md_invariant_inventory.json` keeps its tokens.
- [ ] **Step 3:** The CHANGELOG: the ten changes of spec 4, each with its count, and the three cards of Task A8a. The models that change come with commit 3.
- [ ] **Step 4:** `git grep -n` for each live sentence that the change makes false. The subjects: the StatsBomb actions from the converter; their integer ids; `typed-3`; `scripts/_sb_raw.py`; "three providers" of `to_actions`. A closed record (an old ADR text, an old CHANGELOG entry, a study) stays.
- [ ] **Step 5:** The document guards by path: the budget file, the four `tests/test_c4_*.py`, `tests/test_todo_md_format.py`, `tests/test_howto_links_wired.py`, `tests/test_card_regions.py`. Then ruff on each changed Python file.

### Task A13: The records and the reviews of commit 1

- [ ] **Step 1:** The complete `/final-review` and `/c4`, each with a written record under `D:\Temp\refactor-c6\bridge\c4\`. If the C4 model has no change of a box or an edge, the record says "no change of the architecture".
- [ ] **Step 2:** C gets both records with their hashes, and reads them before the gate of commit 1. After step 4, and after steps 1 and 2 of Task A14, the records follow the tree (section "The gates").
- [ ] **Step 3:** The diff is made with `git diff --text`, because `.gitattributes` marks the card of expected success as binary. The World Cup file is not in the text. It stands beside the diff with its hash. A and B get one text, each alone. It names the diff with its hash, the spec, this plan, the changed test files, and the results of Tasks A9 to A11. It states the rule "tests by path only".
- [ ] **Step 4:** Each finding goes to C before a fix. Each reviewer gets one answers file. After a fix, the files that it touches run again by path, with the lint trio and the guards. If a fix changes a file of the load path of part c, C hears of it.

### Task A14: CI first (gate: CI of commit 1)

- [ ] **Step 1:** Read the next free release number and PR number: the tags, `main`, the open PRs, the release register. Write it into `silly_kicks/_version.py` and the CHANGELOG. Task A15 checks that it is still free.
- [ ] **Step 2: The gate.** The question names two branches:
  - (i) the finished tree;
  - (ii) the same tree with the edits of commit 2 that need no new data. They are the changed assertion of Task B4 and the id form `"str"` for StatsBomb. The form stands in `PROVIDER_ID_KIND` (`scripts/_toy_corpora.py:46`) and in `provider_id_kinds` of `sb360` and `corners` (`scripts/hf_jobs/datasets.lock.json`).
  - Each branch needs a draft PR, because `ci.yml` runs on a pull request to `main`. Neither branch is merged.
  - The question also asks if the spec and this plan go into commit 1. So CI reads the tree that is committed.
- [ ] **Step 3:** After the yes: the form of `D:\Temp\refactor-c6\bridge\b3\ci_c3.sh`. It writes the tree with an own index file, and compares the tree hash with the reviewed one. Then it commits with `git commit-tree`, pushes the branch and opens the draft PR. The feature branch does not move.
- [ ] **Step 4:** Both runs green on all legs. A red goes to C first. The run ids go into the record.

### Task A15: Commit 1 (gates: Commit 1, Push 1)

- [ ] **Step 1:** C reads the records and the final diff. Each of the three records names the tree of the commit.
- [ ] **Step 2: The gate of the commit.** The question gives:
  - the lines added and removed by group: library, scripts, tests, documents, one binary file
  - the World Cup part against question 144, and the rest against question 143
  - the new keys and the first six defects, which no question named, and decision 146
  - the seventh defect (decision 147) with its counted lines
  - both CI runs, the reviews, and the counts of Tasks A9 and A11
  - where the other facts stand: one paper, with its path and its hash. It holds the other facts of spec 5.1, the limits of spec 3.8 and the expectation for step 17
- [ ] **Step 3:** After the yes: one commit with the message in the form of the repository, ending with the attribution line.
- [ ] **Step 4: The gate of the push.** After the yes: the push of the branch and a draft PR. CI is green on commit 1 before Phase B starts.

---

## Phase B: commit 2, the record of the data

### Task B1: The clean checkout, the policy check and the smokes (step 9)

- [ ] **Step 1:** `nc/c4/repo` goes to commit 1, from a `git bundle` of the branch. `git status --short` is empty. The clone stays there until the staging ends.
- [ ] **Step 2:** The policy check of `datasets record` on the real unit lists: `arm_policy.check_provenance(name, datasets.declared()[name], units)` and `arm_policy.public_ids(units)`, with `units` from the two rosters (30 and 1,229). It writes nothing. A refusal goes to C.
- [ ] **Step 3:** One match of each provider (DFL, SkillCorner, StatsBomb with its 360 records) through `scripts/materialize_tc3_frames.py` into a new folder. Record the seconds and the bytes for the next gate.

### Task B2: The staging (gate: Staging; step 10)

- [ ] **Step 1: The gate.** The question names both data sets, their units, the DGX and the new folders. It gives the time of the last cycle (2,064 s for `corners`) and the numbers of the smoke. It says that nothing is uploaded or deleted.
- [ ] **Step 2:** After the yes: the form of `nc/rs/rs_corners.sh`, started detached. New raw folders hold links to the stored raw files without `typed_tables*`. Ten disjoint workers write one generation, and one last pass with the same arguments follows. Then `sb360` with its roster of 30. The log ends with the counts and an end file.
- [ ] **Step 3: The check of spec 3.7,** by a script (`check_units.py`) that prints counts, column names and unit ids alone.
  - `corners` against the live files `nc/rs/corners/out`: the 902 units of SkillCorner and DFL are equal in each value and type. The 327 StatsBomb units are equal after the ids are read as text, and `game_id`, `team_id` and `player_id` are the only columns with another type.
  - `sb360`: the same 30 units, and a table of the differences from the live revision, each with its cause.
  - The script proves itself first on a planted difference of a value, of a type and of a unit.
- [ ] **Step 4:** C reads the tables before the gate of the uploads. A unit that breaks a rule stops the upload.

### Task B3: The two uploads (gate: Uploads; step 11)

- [ ] **Step 1:** Read the live revisions (expected `44b89fdd` and `139f1d27`), the visibility (private) and the free storage of `karstenskyt`.
- [ ] **Step 2: The gate.** The question names both repositories, the files, the bytes, the storage after the upload, and that the old revisions stay readable.
- [ ] **Step 3:** After the yes: the form of `nc/rs/upload_corners.py`, first without `--go`, then with it. One commit for each repository brings the new files and takes the old ones away. Then each remote file is compared with the local sha256.

### Task B4: The record, the toys and the reviews of commit 2 (gate: CI of commit 2; step 12)

**Files (closed list; each other file needs a word to C first):** `scripts/hf_jobs/datasets.lock.json`, `scripts/_toy_corpora.py`, `tests/scripts/hf_jobs/test_datasets_lock.py`, `CHANGELOG.md`, and `tests/scripts/hf_jobs/test_hf_per_model_characterization.py`.

- **The last file is not on the list of the spec.** Its two pins of `cycle1.toml` and `cycle6_refit.toml` are digests of the instances. An instance holds the revision of its data set. So both pins move with the record (measured: each text holds the live revision). Without the edit CI is red. C's word on this plan is the word for this file.
- **The spec allows a document that names a data revision.** One does: `docs/howto/hf-jobs-training.md:250` says that `44b89fdd` is the copy of an older revision. That stays true, so the file does not change.

- [ ] **Step 1:** `python -m scripts.hf_jobs datasets record sb360`, then `… record corners`. Expected in the lock: the new revisions, 30 and 1,229 units, and `"statsbomb": "str"` in both `provider_id_kinds`.
- [ ] **Step 2:** Run `test_datasets_lock.py` and `test_hf_per_model_characterization.py`. Expected red: `test_the_toy_id_profile_matches_every_staged_provider`, and `test_the_campaign_instances_are_pinned` for `cycle1.toml` and `cycle6_refit.toml` alone.
- [ ] **Step 3:** `PROVIDER_ID_KIND["statsbomb"]` becomes `"str"`, with its comments. The last assertion of the first red test becomes: each staged provider gives text ids. `tests/scripts/test_combine_frames.py` keeps the case of mixed ids. The two pins take the new digests. A print of the instances before and after shows the revision as the only difference.
- [ ] **Step 4:** Run by path on both pandas 17 test files and the characterization file. The 17 read a toy with a StatsBomb unit, or the record. They hold 366 tests (spec 7); `nx/sp/toy17.txt` (`a1c91b522565bda3`) lists them. On the draft they took 191 s on pandas 2 and 178 s on pandas 3 on the DGX. `git status --short` shows the closed list alone. Then the lint trio and the guards.
- [ ] **Step 5:** A and B review this diff, each alone. The spec table does not name this review. The owner's rule of two reviewers for each implementation does.
- [ ] **Step 6:** `/final-review` and `/c4`, each with a written record. C reads the record and the diff.
- [ ] **Step 7: The gate:** the throwaway branch with its draft PR, in the form of Task A14. CI green on all legs.

### Task B5: Commit 2 (gates: Commit 2, Push 2; step 13)

- [ ] **Step 1: The gate of the commit:** the file list, the lines by group, the two new revisions with their checks, the CI run, the reviews. It says that no library file changes: `git diff --stat <commit 1> -- silly_kicks/` is empty.
- [ ] **Step 2: The gate of the push.** CI is green on commit 2 before Task C1.

---

## Phase C: the six fits and commit 3, the weights

The controller is the main folder at commit 2, with `.venv-hfjobs` (section "The trees of this cycle"). `git status --short` is empty before each command of this phase until `adopt` ends.

The two selections (`<refit>` and `<remake>` below):

| Campaign file | `--jobs` | Mode |
|---|---|---|
| `scripts/hf_jobs/campaigns/cycle6_refit.toml` | `xsuccess,pass_completion,receiver_model` | refit |
| `scripts/hf_jobs/campaigns/cycle1.toml` | `win_probability,match_outcome_dependence,corner_routines` | rematerialize |

### Task C1: The preflights (gate: Preflight; step 14)

- [ ] **Step 1: The gate.** After the yes: `python -m scripts.hf_jobs campaign <file> preflight --jobs <names>` for both, with `.venv-hfjobs`. Expected: seven checks pass, two times.

### Task C2: The launch (gate: Launch; step 15)

- [ ] **Step 1:** `launch --dry-run` for both, a read. Expected: six instances, no fatal line.
- [ ] **Step 2: The gate.** The question gives:
  - the six fits, 110 jobs, 8.92 job hours, $0.27
  - the seconds and the peak memory of Task A11 part e, named as numbers of the sample
  - the limits 0.088013, 0.006758 and 0.499691, by the owner's ruling for a retrain
  - the expectation: no stop for the two success models, not known for the receiver
- [ ] **Step 3:** After the yes: `launch` for both, detached. From here on the main folder gets no edit until `adopt` ends. A stuck unit or a fatal line goes to C with its log.

### Task C3: The retrieve (gate: Retrieve; step 16)

- [ ] **Step 1: The gate** can stand in one dialog with that of the launch, as a question of its own. It covers the results of the six instances. It also covers three open matches of the World Cup 2022 and their match list, from our stored snapshot. The text names the six instances and the commit. It gives the time of the action: after the last job ends, about three hours after the launch. A new launch of an instance or another commit ends the answer.
- [ ] **Step 2:** After the jobs end: `retrieve --staging` into two new folders, `c4/staging_refit` and `c4/staging_remake`. Check the checksums.

### Task C4: The judgment (step 17; spec 3.8)

- [ ] **Step 1: The matches of each fit,** by the table of spec 3.8. Another number stops the run: C.
  - expected success, pass completion, win probability: 3,961 attempted, 0 failed, 0 excluded
  - match outcome: 3,961; receiver: 30, and its pool stage done
  - corner pair: 1,229 attempted, 0 failed, 0 excluded, 1,229 games
- [ ] **Step 2: `compare`** for both. The baseline is a copy of the shipped files at `56fdfa19`, in the form `<folder>/<campaign>-<commit7>-<job>-<tier>/<variant>/`. It comes from the git objects (`git show 56fdfa19:<path>`), and each file agrees with its line in `SHA256SUMS`. The working files do not serve: `silly_kicks/expected_passing/weights/model.json` has CRLF there, and `compare` reads it byte for byte. Then read the parameter files of spec 3.8, point 2. Equal parameters: no file of that model changes.
- [ ] **Step 3: `verify`** for both.
  - A stop of the corner pair or of win probability goes by spec 3.8. For win probability with equal parameters, the pass with text ids and the pass with integer ids run on the kept rows, on the DGX.
  - Other parameters of win probability, match outcome or the corner pair: C, before any `adopt`.
  - A receiver that keeps the pool stops the run with one question to the owner.
- [ ] **Step 4: The comparisons on equal rows,** `cmp_public.py` and `cmp_receiver.py`, each with its control first. They run on the DGX, on a copy of the retrieved weights.
  - Group A of the public models: the kept rows of Task A11 part c. Group B: the 36 licensed stored matches, through the stored loader.
  - Group A of the receiver: the 30 units of the new `sb360`. Group B: the 297 StatsBomb units of the new `corners` outside them.
- [ ] **Step 5: The limits,** read by me from the numbers:

| Model | Stop number | Shipped | Stop if |
|---|---|---|---|
| receiver | `top1_cv` | 0.509691 | below 0.499691 |
| expected success | `brier` | 0.083822 | above 0.088013 |
| pass completion | `ece` | 0.006436 | above 0.006758 |
| the two public models, the pair of `verify` | `ece` on three open matches | the shipped model on the same rows | worse by more than 0.01 |

- [ ] **Step 6: The report goes to C at once,** before `adopt`. The run does not wait for an answer. The report holds:
  - each number of steps 1 to 5, and the held-out numbers of the three refit models
  - both groups with their row counts and ranges
  - for expected success the part from the dribble rows (0.000107), and that group B is the score to read
- [ ] **Step 7:** A number beyond its limit stops the run before any `adopt`. The owner gets one question on all three models, with the content of spec 3.8, point 4. C reads its text first.

### Task C4a: The floor of the goalkeeper decision (the owner's decision 148)

`GkDecisionParams.reachability_min_xpass` is 0.85. A teammate is a real alternative only if the pass-completion model gives the pass at least this value. The number comes from one sweep of 4.113.0 on 60 StatsBomb matches, with the weights of 4.112.0. The study, the CHANGELOG, ADR-092 and ADR-099 name no sweep with the weights of today, and commit 3 can change them again. This task measures the floor. It changes no code. It starts after Task C3, beside step 4 of Task C4, and it does not hold `adopt`.

- [ ] **Step 1: The script.** A scratch script of about 40 lines in `nc/c4`, not committed. It runs in the clone on the DGX, with no network and ten processes. For each set of weights it calls `_recon_option_rows` and then `reachability_sweep` of `scripts/validate_gk_decision.py`. The sets are:
  - 4.112.0, from the git objects of `v4.112.0`
  - today, from the git objects of `56fdfa19`
  - the new fit, from the copy of `c4/staging_refit`. If its parameters equal those of today, there are two sets, and the record says so.

  `PassCompletionModel.load` reads each set with its checks and with no override. The files of 4.112.0 pass these checks with the code of today (tried).
- [ ] **Step 2: Three controls.** The record holds the output of each. If a control cannot run as written, the task stops, and C hears it before another form takes its place.
  - The driver: on the ten stored StatsBomb matches of the standing sample, with the weights of today, the script gives the numbers of `_reconstruction_verdicts`.
  - The weights: on the same ten matches the rows of the sets differ in `completion` alone.
  - The range: the function that draws it gives a known result. The input is 300 matches with the value 0 or 1, half of each. Each end of the range is at most two matches of 300 away from the binomial distribution. The same matches with ten equal decisions each give the same range, because whole matches are drawn.
- [ ] **Step 3: The paragraph before the run,** in `c4/records/GK_FLOOR_RECORD.md`: the question, the data, the rule of step 5 with the seed and the kind of range, and the count of usable units. A usable unit is a stored match with at least one decision that the driver scores at the limit 0. The script counts them first and prints no score. C gets the hash of the paragraph. The record also holds the command of each run of this task, and the place and the hash of the script. A copy of the script stands beside the record, because A and B read it there.
- [ ] **Step 4: The sweep** over the 327 stored StatsBomb matches, at the limits 0, 0.5, 0.7, 0.85, 0.9 and 0.95 of the old sweep. C's word for a run over more than the standing sample is there.
- [ ] **Step 5: The rule, fixed before the run.** 0.85 holds for a set of weights if two things are true:
  - 0.85 is the lowest of the six limits at which the mean of `decision_pct` is above 0.5 (the rule of the driver)
  - at 0.85 the lower end of the 95 % range of that mean is above 0.5. The range goes from the 2.5 % point to the 97.5 % point of that mean over 2,000 draws of whole matches, with the seed 20261223.
- [ ] **Step 6: The table.** For each set and each limit: the mean of `decision_pct` with its range and its t against 0.5, the mean of `sel_efficiency`, and the count of decisions. Each number says "exploratory", with which weights and on which tree. The table says that its rows are the 327 matches, and not the 60 of the old sweep. It says that the pictures changed in 4.159.0. The comparison with the native tier in the study (Spearman 0.247 and 0.238) has the weights of 4.112.0. This task does not measure it again, and the table says so. Pooled numbers only. C gets the record with its hash.
- [ ] **Step 7: The result, for the weights that ship.** These are the new fit if `adopt` takes it, and those of today if not.
  - 0.85 holds: the default stays, and the texts follow (Task C6 step 3). With no commit 3, C hears first where these lines land.
  - 0.85 does not hold: no change of the default. C asks the owner one question with the table, after A and B read the record. The three sentences wait for the answer.

### Task C5: `adopt` (step 18)

`adopt` ends with a local run of the whole suite. The owner bans that run, and CI is the gate. So a short script calls `adopt(..., gate=False)`, in the form that the last cycle used (`b3/c3run/adopt_nogate3.py`).

- [ ] **Step 1: The models that change, alone.** `adopt` takes each row of `verify.json`. If one of the three refit models has equal parameters, make a copy of `c4/staging_refit` and run `verify --staging <copy> --jobs <the models that change>` on it. The open matches of the first `verify` are in the copy, so nothing is downloaded.
- [ ] **Step 2:** Run `adopt` in the main folder at commit 2. Its answer lists the files that it wrote. `git status --short` shows these files alone: the model files, `metrics.json`, `SHA256SUMS` and the card of each bundle; `docs/artifacts/manifest.toml`; `docs/artifacts/observed.json`.
- [ ] **Step 3:** A model of `<remake>` that changes went to C before this task (Task C4 step 3). `adopt` refuses a tree with an edit, so the message to C also gives the form of a second `adopt`.
- [ ] **Step 4: The tests of the changed weights,** by path on both pandas. The 41 files of `c4/weight_tests.txt` (`79940eb8dc1eba3c`) read one of the three models, a card, the manifest or the Hub ids. They hold 937 tests. No run of them is measured, so the first run records its time. After ten minutes it stops and goes to C. A text search made the list, so it can miss a file. CI runs all. `tests/id_gate/test_id_gate.py` runs with a `-k` text for the three models. Two reds are expected: `test_the_scorer_output_is_pinned`, for a model whose value on the toy bundle moves; and `test_a_bundle_metrics_is_its_committed_cv_record` (`tests/scripts/hf_jobs/test_adopt.py`), which holds five rounded scores of the two success models. Each other red goes to C.
- [ ] **Step 5: If the owner says no to a model after this task.** The later edits go to a patch file. `git checkout HEAD --` takes back the files that `adopt` wrote. Then steps 1, 2 and 4 run again without that model.

### Task C6: The documents, the reviews and CI of commit 3 (gate: CI of commit 3; step 19)

- [ ] **Step 1: The manifest.** One event of this cycle, `[events.bridge_actions]`, with the release number and ADR-150. Each entry of a changed model that has a `refit_event` names it (`receiver_default`, `hub_xsuccess`). `[events.launch7]` leaves the file when no entry names it, because `tests/test_artifact_manifest.py` demands that each event is used. Then the card of each changed model:
  - Expected success and pass completion: `adopt` has written the card of the fit (Task A8a). No number and no commit is copied by hand.
  - Receiver: `render_card` (`scripts/hf_jobs/manifest.py`) for the generated line. Each hand-written fact that repeats a field of `metrics.json` follows the new file: the scores and the counts.
  - Check: the two card tests of Task A8a pass. Each number of a card is read against `metrics.json`.
- [ ] **Step 2: The pins.** `_SCORER` in `test_hf_per_model_characterization.py` takes the new values of the changed models, and its docstring names them. The five rounded scores in `test_adopt.py` follow the new `metrics.json`.
- [ ] **Step 3:** `docs/context/event-metrics.md` line 7 (pass completion). Line 15 gives win probability an ECE of 0.017 and a slope of 0.991, and the shipped record says 0.0146 and 0.988. Correct it if it names no older fit. Then the floor of the goalkeeper decision, if Task C4a says that 0.85 holds. Three sentences call the weights "the bundled WC2022 xPass", and that is wrong for the weights of today. They name the weights of each number: `silly_kicks/gk_decision/_config.py:25`, `silly_kicks/gk_decision/_reconstruct.py:69` and `docs/context/gk-metrics.md:7`. `docs/research/gk_decision_construct_validity/findings.md` gets a dated note with the table. ADR-092 and the old text of the study are records of 4.113.0, and they stay. About 15 lines, and no value of the library changes. One test file reads the docstrings that hold two of these lines: `tests/test_public_api_examples.py`. It runs by path on both pandas.
- [ ] **Step 4:** The CHANGELOG: who reads the three models, and the shift of the held-out numbers of each, with the numbers on equal rows. The heading of the release gets the day of the planned tag (section "The gates"). The row "The stored StatsBomb 360 data set holds the frames of 4.157.0" leaves `TODO.md`.
- [ ] **Step 5:** The tests of Task C5 step 4, the document guards, the lint trio, the guards.
- [ ] **Step 6:** A and B review the diff, each alone. It is made with `git diff --text`, because `.gitattributes` marks the card of expected success as binary. The paper names each file of a possible Hub upload with its hash. The record of Task C4a goes with it. A and B read it before a number of it stands in a commit or goes to the owner. Then `/final-review` and `/c4`, each with a written record, and C's read of both.
- [ ] **Step 7: The gate:** the throwaway branch with its draft PR. CI green on all legs.

If all six fits are equal, there is no commit 3. The record of the fits then goes into the PR, and C gets the row of `TODO.md` as a question. The question of the Hub upload (the card alone) then comes after CI is green on the last commit. Task C8 reads that commit for commit 3.

### Task C7: Commit 3 (gates: Commit 3, Push 3; step 20)

- [ ] **Step 1: The gate of the commit.** The question gives for each refit model the held-out numbers, and both groups on equal rows with their ranges. For expected success it gives the part from the dribble rows. It names the result file with its hash, the CI run, the reviews, and `adopt` with no local gate. It gives the result of Task C4a in one line. The full table stands in the paper that the question names.
- [ ] **Step 2: The gate of the Hub upload stands in the same dialog,** as a question of its own. So a no is known before the commit. The upload is needed in each case (Task A8a): the model with its card if expected success changes, and the card alone if not. The card of the weights is also the card of the Hub repository. A no goes to C before the commit, because the two cards would then differ. The text names each file with its hash (the paper of Task C6 step 6), and the tree hash of commit 3. It gives the time of the action: after the push of commit 3 and its CI run. Another file or another commit ends the answer.
- [ ] **Step 3: The gate of the push.** CI green on commit 3.

### Task C8: The upload, the merge and the release (gates: Hub upload, Merge, Release; steps 21 and 22)

**Why the upload comes after commit 3.** The how-to puts an upload before the commit (its step 10, ADR-149). The commit then holds the new Hub ids. That rule is for a repository with a pin. `silly_kicks/_hub_revisions.py` holds no pin for `silly-kicks/xsuccess-v1`, because the library never reads it from the Hub. So commit 3 needs no id of the upload.

**The three runs of `scripts/validate_hub_variants.py`** (step 12 of the how-to). Each run needs a clean checkout. The one clone on the DGX gives it: `git checkout --detach <commit>` in `nc/c4/repo`, then an empty `git status --short`. No worktree and no second clone is needed. The form is `nc/hv3/hv3.sh`: a new `HF_HOME`, no token in the environment, and the output outside the clone.

| Run | When | Commit | Flags |
|---|---|---|---|
| 1 | after the upload | the last release | none |
| 2 | after run 1, before the merge | commit 3 | `--require-mirrors-match-wheel --require-cards-match` |
| 3 | after the release, with an upload or without one | the released commit | the same two |

- [ ] **Step 1:** Each file of the upload against its hash in the question, and commit 3 against its tree hash. Then, with the owner's yes to the Hub upload: `publish --staging <folder> --artifacts hub_xsuccess --i-have-owner-approval silly-kicks/xsuccess-v1`, with its check of the remote files. The staging folder is the one that `adopt` read. If expected success does not change: `scripts/publish_model_card.py --repo-id silly-kicks/xsuccess-v1`, which reads the card back.
- [ ] **Step 2:** Run 1, then run 2. A model that does not load, or a card that differs, goes to C before the merge.
- [ ] **Step 3: The gate of the merge.** The draft PR becomes ready, then the merge. CI green on `main`.
- [ ] **Step 4: The gate of the release:** the tag and the release. Then the check of the wheel: its version, and each model that changed loads. Then run 3.

### Task C9: The wrap-up (gate: Cleanup; step 23)

- [ ] **Step 1:** The state note, the release register and the memory.
- [ ] **Step 2: The gate.** The question lists each scratch folder with its size, the kept rows of part c, the throwaway branches and their PRs. The session looks at each target again before the delete, and lists before and after. No other project's folder and no folder of an earlier cycle is on the list.

---

## Where this plan adds to the spec

1. **The review of commit 2 by A and B** (Task B4 step 5). The step table of the spec names their review for commits 1 and 3.
2. **The controller is the main folder** (section "The trees of this cycle"). The last cycle used run clones, so that its documents could change while the jobs ran. `adopt` runs with `gate=False`, as in the last cycle.
3. **The World Cup task comes before the loaders.** Its script is one of the four that read `scripts/_sb_raw.py`. So that file can go only after both tasks.
4. **The release number is written before the CI run** of Task A14, so that CI reads the tree that is committed.
5. **Five tests of the Review Focus.** Spec 8 does not name them.
6. **A fifth file of commit 2** (Task B4): the pins of the two campaign files.
7. **The question of the Hub upload stands beside that of commit 3** (Task C7). The upload itself stays at step 21 of the spec.
8. **The static rule on failed matches** (Task A7 step 2) covers each trainer and each corpus driver. The spec names the six trainers.
9. **Three runs of test files that do not change** (Task A2 step 6, Task B4 step 4, Task C5 step 4). Each one is the reader set of a changed data file.
10. **Three questions for the five gates of steps 21 and 22 of the spec:** the Hub upload with runs 1 and 2; the merge; the release with the check of the wheel and run 3.
11. **A paper beside the question of commit 1** (Task A15 step 2). It holds the facts of spec 5.1 that do not fit the dialog.
12. **A seventh defect** (Task A8a), by the owner's decision 147. Three shipped cards name a wrong commit, and one of them calls licensed data open. Here the plan differs from step 21 of the spec, which has the Hub upload only if the model changes. The card alone goes up if it does not.
13. **The floor of the goalkeeper decision** (Task C4a), by the owner's decision 148. The spec does not name it. It is a measure and about 15 lines of text, and no value of the library changes.
