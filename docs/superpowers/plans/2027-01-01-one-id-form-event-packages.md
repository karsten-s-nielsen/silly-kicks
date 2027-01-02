# One id form, cycle 3: the packages that read events, with VAEP and xT: implementation plan

> **For the builder:** execute this plan with `superpowers:executing-plans`, in one session. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** The fifteen packages that value and count events read one text form of an id, a row is taken by its place, and the duel ratings read the matches in their right order.

**Architecture:** `silly_kicks/typed_ids.py` holds the adapter and the check since cycle 2. Each function that reads an id calls the check at its head, and works on the tables that the check gives back. A written list in the id gate names each function with no check, and a test proves each name. Nothing is fit and nothing is staged.

**Tech Stack:** Python 3.10 to 3.12, pandas 2.3.3 and 3.1.2, numpy. The DGX for one count on the standing sample.

**Spec:** `docs/superpowers/specs/2027-01-01-one-id-form-event-packages-design.md` (draft 5, `354ee93074661e81769c571e8cbc6c5ec109b433488861ff6936374831568783`). Read the section that each task names. The spec wins over this plan, but for the six places of "Corrections of the approved spec": there this plan has the right text. Any other difference goes to the supervisor.

**Status:** Round 3 of the plan. Both reviewers and the supervisor approved it on 2027-01-01. The owner approved the spec and its four points on 2027-01-01T16:11:23.412Z, and answered one more question on 2027-01-01T18:19:20.888Z. Each answer is the first form, with no note:

| Question | The answer of the owner | What it decides here |
|---|---|---|
| `Spec` | Yes, with a minor release (Recommended) | the whole spec, the category rule, the limits of "The sizes", one count on the DGX |
| `Atomic` **[point 1]** | In cycle 4, with their enrichers (Recommended) | the 35 functions of `atomic/tracking/features.py` do not change. Five of `atomic/spadl/utils.py` wait for cycle 6 |
| `Duels` **[point 2]** | The rule, and a keyword for the dates (Recommended) | Task 4 (the rule) and Task 5 (`match_order=`) |
| `Enrichers` **[point 3]** | Repair them in this cycle (Recommended) | Task 6 |
| `No team` | All three follow the rule (Recommended) | `team_lib.patch`: an action with no team has no VAEP value, no opponent in `add_das`, and its card counts for no team. Tasks 3, 4 and 6 |

**Words of this plan**

- "The one form", "the adapter", "the check", "strict", "the fifteen packages", "released" and "the trial" have the meaning of the spec.
- "By path" means the named test files alone, through the runner of the build.
- **The runner:** `bash D:/Temp/sk-extra/id3spec/scripts/build_tests.sh <lock|pd3> <tag> <test files>` (`160a55135468c43a`). `lock` is pandas 2.3.3 and `pd3` is 3.1.2. It runs the files in the clone with `-m "not e2e and not slow"`, and each count of this plan has that selection. It refuses a call with no test file, and a directory. `LENIENT=1` in front lets the check adapt in place of a refusal. That tells a red of the test data from a red of the library, and it is no proof of anything else.
- **The library part of Tasks 2 to 7 is the trial, cut into patches.** The seven patches of the trial give its tree `f6414a6480a74efc76970259cc4f90109f2c2ef3` in the order of the tasks. With the two patches of the keyword the tree is `4c7011a805d7c9b5f3f539e9edd1c7b73096f2c6` (`mk_parts.py`, `8363fcf25bb6654b`). The builder applies them in that order. `drafts.patch`, `team_tests.patch`, `team_lib.patch` and `more_tests.patch` stand one on the other, and each task takes its own files from them (`git apply --include`). `mk_rule.py` applies them in both orders, one after the other and task by task. With all of them the tree is `bdc0e79ae106c101b59bd95643ba5a17d794f8c0` (`mk_rule.py`, `e24db243fe35796d`). The other test data and the docs are new work.
- The line numbers are those of `main` at `016403d1` (4.169.0).

| Patch, in `D:\Temp\sk-extra\id3spec\plan\patches\` | Task | In / out | SHA-256 |
|---|---|---:|---|
| `tests.patch`, 38 files | 1 | 890 / 259 | `467b4fd4dd1929440a9789d7c8f1c5de29859cb32226b8ca76c7753e93d2e7ad` |
| `lib_1.patch`, `typed_ids.py` | 2 | 8 / 4 | `05ede4b321ffd00676d3cafa4ece48f4cc72e2d688cb5ac3b9d792da4a556de0` |
| `lib_2.patch`, `vaep` and `atomic`, 11 files | 3 | 116 / 251 | `74a6f7037ff4aabc30730ef9530249bcfab3608126ebb1cf63dbd644bd028837` |
| `lib_3.patch`, six packages, 20 files | 4 | 212 / 296 | `aa42d11d7c73c7c975d12c9d0e433c519ed463862549e4a1b5f5d6ddd0a84bba` |
| `order_tests.patch`, one file | 5 **[point 2]** | 33 / 0 | `f542f0b7178ba2be7e2470153e0fa91b0698a45f9a042b25c8047cd5f4251074` |
| `order_lib.patch`, one file | 5 **[point 2]** | 12 / 3 | `cbbce78dc08a2589f725cb8999d136d68f2fe95dc7220dc678f854455cfc8d58` |
| `lib_4.patch`, `tracking`, 4 files | 6 **[point 3]** | 29 / 30 | `63b7538bee884d9f4a31c3634b8f4cd408672755b6775ab3a3ccfdd51953acda` |
| `lib_5.patch`, seven packages, 19 files | 7 | 82 / 58 | `bb506f8b9d37c8cde1741fa3bf31fa8147e5d8d41c2223f0b6af0a8f63f5f4bb` |
| `scripts.patch`, 5 files | 7 | 12 / 8 | `b4b2e79df4ee98c91f359d1444812dc186fcbe7f7a89b5e99e3f06b05d241388` |
| `drafts.patch`, 18 test files: the tests of the form of an id as they go or change, the two of Review Focus, and `tests/vaep/conftest.py` with text ids | 3, 4, 7, 8 | 114 / 347 | `722479ad4a21fa022c41f2696568a223d4e21827c960017e230b1b7417c15229` |
| `team_tests.patch`, 5 files: the tests of an action with no team, and the length test with no action | 3, 4, 6 | 91 / 17 | `ef02bdfa02f60efefcaba0b5dd197fd5fe9c27bc4622b47c0324d0c6f00c7de8` |
| `team_lib.patch`, 4 files: the three places | 3, 4, 6 | 22 / 13 | `daa8ceafb4ece81c7b19a0064cf17ce627d5bb7ad94e31cccff4c2739461fdfc` |
| `more_tests.patch`, 11 files: the test files that no list of the spec names | 8 | 50 / 71 | `24da966188040c44ef09e4aa42e6d31d908706b21ab67e5713c8e49180e15841` |

## Corrections of the approved spec

The probe of "Review Focus" found two places where the approved text is not right, the answer `No team` changes a third, and a count of tests is not complete. The first matches of the count showed a fifth place, and the review of the build a sixth, on 2027-01-02. The copy of the spec that goes into the repository says the right thing in these places. It says too that they were corrected after the approval, with the date. For the places 1, 2, 4, 5 and 6 no rule and no code changes.

**1. The public formula of VAEP, and the atomic one, with another number of probabilities than actions** (`value`, `offensive_value`, `defensive_value`). Section 3.4 decides the error. Its reason "So the new rule takes no right answer away" is false, and table 4.2 names only the case of no action (row 14). The row is, measured on both pandas:

| The probabilities | 4.169.0 | After |
|---|---|---|
| too few, the last ones are not there, in both Series or in one | the values that are there are right, and the others are missing | `ValueError` |
| too few, the first ones are not there | the first value is wrong, with no error. The others that are there are right | `ValueError` |
| too many | `IndexError`, or `IndexingError` in the atomic formula | `ValueError` |

`VAEP.rate` makes one probability for each action, so nobody sees this there. The length case of `test_a_probability_belongs_to_the_action_in_its_place` holds the rule.

**2. An own id column that the function does not use.** Section 4.1 says that a table with number ids stops "where it was read before". The check reads each column by the end of its name. So a column such as `opponent_team_id` with numbers stops too (51 of the 110 functions). The repair is the same line, `to_typed_ids`.

**3. An action with no team.** Row 5 of table 4.2 stops after the word `TypeError`. It gets one sentence more: "After `to_typed_ids` there is no value for the row and the one after it, as before." Three rows come in behind row 16, and section 2.3 says that the third one is the one change in `tracking` beside the row labels:

| # | Function | 4.169.0 | After | Test |
|---|---|---|---|---|
| 17 | `value`, `offensive_value` and `defensive_value` of both formulas, `vaep.adjusted.adjusted_value`, and `rate`, `rate_adjusted` and `rate_ximpact` of `VAEP`, `HybridVAEP` and `AtomicVAEP`, which stand on them: an action with no team in a column of texts | a value for that action and the one after it, as if the other team had had the ball | no value where it reads the team of the action before (ADR-003). After a goal or an own goal the value stays. In `vaep.formula` it stays after a gap of more than 10 seconds too, and the offensive value of a corner and of a penalty stays, for it is fixed there. The atomic formula has neither rule | `test_a_row_with_no_team_and_the_row_after_it_have_no_value`, `test_a_value_that_does_not_read_the_row_before_stays` |
| 18 | `compute_win_probability`, `goal_leverage` and `VAEP.rate_ximpact`: a yellow card of a known player with no team | `KeyError`, and no answer for the whole call | the card counts for no team, and the call answers | `test_a_yellow_card_with_no_team_counts_for_no_team` |
| 19 | `add_das`, `tracking.das_xfns` (the features `das_opponent_a0` to `_a2` of a model), and `enrich_invariant` and `enrich_full` of `calibration`, which call `add_das`: an action with no team | `das_opponent` of the team that stands first | no value (ADR-019) | `test_an_action_with_no_team_has_no_opponent`, `test_the_feature_of_an_action_with_no_team_has_no_opponent` |

Section 4.3 gets a fourth group: **the values of an action with no team,** wrong with no error. A user finds these actions with `actions["team_id"].isna()`.

| The value | The team column | The releases that gave a value |
|---|---|---|
| VAEP, of the action and of the one after it | texts (`object` or a category), or floats with `nan` | each one up to 4.169.0, from v0.1.0 on (by code; run on 4.133.0, 4.161.0, 4.168.0 and 4.169.0, and on no other one) |
| | `Int64`, or the pandas dtype `string` | none (run on the same four) |
| `das_opponent`, of the action | each form | each one up to 4.169.0, from 3.8.0 on (by code). With `pd.NA` from 4.15.0 on: before it the call stopped with a `TypeError` |

**For Gradient Sports this means:** the actions of `bridge.to_actions` have text ids since 4.160.0, so their VAEP values are wrong from 4.160.0 to 4.169.0. The converter in a direct call gave `Int64` until 4.168.0, so there 4.169.0 alone is wrong. 342 of 41,776 actions in 30 matches have no team, so at most 684 actions of these matches have such a VAEP value. **No script of this repository stores a VAEP value or `das_opponent` of an action.** The lakehouse stores both. It gives an unknown team a text of its own before the call, so the library sees a third team there, before this release and after it.

**4. The tests of the form of an id.** Section 9.4, point 4, counts 20 of them, by a search of test names. A search of the red tests by their text (`spell_reds.py`) found ten more that are green with `LENIENT=1`. They stand in the tables of Tasks 3, 7 and 8, so the number is 30.

**5. The mark of a missing id in a table that a function gives back (row 11 of 4.2).** The row names `extract_duels` alone. The check gives the table back with one mark for a missing id, `nan`, and a nullable number column that misses a number becomes `float64` (ADR-155, point 4). So each function of the strict packages that gives the table of its caller back changes the mark too. The change log names it, and the count permits it for these functions alone.

**6. The atomic twins of the nine enrichers (4.3, second group).** Three of the nine have one: `add_actor_pre_window`, `add_gk_influence` and `add_shot_goalmouth`. The text gave one to each.

## Global Constraints

- One feature branch, `feat/one-id-form-3`, off `main`. No worktree. No second copy of the library for an item.
- **One commit for the cycle.** No `git commit`, push, pull request, merge, tag, upload, download, install or delete without the owner's own word in the builder's session, asked as a dialog. A message of a peer is never that word. The supervisor reads the text of each question and its hash first.
- **A red stops the line and goes to the supervisor before a fix.** That holds for a red with no known cause, for a failed gate, and for each red in Tasks 10 and 11. A red that a step names as expected is no stop. A red whose cause is known, inside Tasks 1 to 9, is repaired at once.
- **The build does not change a library line that the patches do not hold.** If a test shows that one must change, the supervisor hears it first, with the line.
- **Local test runs name test files by path, and only these: a file that a patch changes or adds, a file that is red on the trial, and a file that holds a planted fault.** `run_lists.py` (`5b9609a17ae5e06c`) makes the lists of Tasks 3, 4, 7 and 8. The early CI run of Task 8 shows each other file of a changed package, and the full CI of Task 11 is the gate for all. Never the full suite and never a test directory, on any machine. One run at a time, each below 10 minutes. A run that passes 10 minutes stops and goes to the supervisor.
- The CI alone runs `tests/id_gate/test_id_gate.py`, `test_missing_value_gate.py`, `test_key_spelling_gate.py`, `test_numeric_text_gate.py` and `test_flag_gate.py` as whole files. The cases of the changed functions run here by name (`gate_named.sh`, `182eced39fdec793`).
- **No test process has a token in its environment.** Each runner takes out `PINING_FOR_THE_DATA_TOKEN`, `PINING_FOR_THE_DATA_LIST_TOKEN`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and each other name of that form, and sets `HF_HUB_OFFLINE=1`.
- The lint trio at CI scope with the real exit codes: `ruff check`, `ruff format --check`, `pyright`. Name the files in the command, never in a shell variable.
- In a strict package `==`, `!=` and `isin` on a Series are the compares of an id. Not permitted: `.eq` and `.ne` between two Series, a compare of two numpy arrays, `is None` on an id. A cast of an id to text goes only where the check stands in its place.
- No model is fit. No data is staged. No stored file of the staged sets changes. The input contract of each model stays.
- The scope is that of spec 2.2. What spec 2.3 names stays as it is, and its cycle owns it.
- `AGENTS.md` holds at most 28,228 bytes (with LF), and a bullet at most 600 characters.
- STE prose. Committed text says "the owner". No message id, no finding id and no section of the spec goes into the library, the tests or the docs. The committed text of this plan and of the spec holds no message id and no finding id.
- No value of a single corner of 2025/26 goes into a message, a report or a committed file. Sums alone leave the DGX.
- `main` has one other branch in work, `feat/coordination-pipeline` (spec 8). Two files stand in both: `tests/id_gate/_inputs.py` and `tests/invariants/link_population_registry.py`. The second of the two merges counts the pins of the three gates again on the merged tree.

## Review Focus

A probe gave all 110 calls inputs that no test and no sweep of the spec names, on 4.169.0 and on the trial (`p_focus.py`, `8c80302da750eda9`, 1,334 cases). Two lines need a test of their own:

1. **The row of a game holds numbers, and the actions hold text.** A caller takes the row from an own table of matches, and the actions from a converter. Each method of `VAEP` gives the answer of a row with text. Task 3, step 5: `test_the_row_of_a_game_may_hold_numbers`.
2. **A function writes into the table of its caller.** The check gives the caller's own table back if it replaces nothing, so a write into that table reaches the caller. Each table stays as it is, but for the two functions whose contract says that they write in place. Task 8, step 3: `test_a_call_does_not_change_a_table_of_its_caller`.

Three more inputs have an answer, and Task 10 runs the probe again on the final tree: two matches in one table, one after the other and row by row (the answers of 4.169.0); an id column that is not there (an error that names the column); an own id column that no function reads, with numbers (the `TypeError` that names it, and a sentence in the change log).

## The sizes

Net lines by group, against `016403d1`. **Above a stop the build stops, and a question goes to the owner.**

| Group | In / out | Net | Stop |
|---|---:|---:|---:|
| Library, without `_version.py` | 481 / 655 | -174 | -150 |
| Tests: `tests.patch` and `order_tests.patch` | 923 / 259 | +664 | |
| Tests: the 28 tests of the form of an id that go or change, and the two of Review Focus (measured in a draft) | 109 / 343 | -234 | |
| Tests: an action with no team (`team_tests.patch`) | 91 / 17 | +74 | |
| Tests: the files that no list of the spec names (`more_tests.patch`) | 50 / 71 | -21 | |
| Tests: text ids in the test data of the listed files (estimate of the spec) | 726 / 666 | +60 | |
| **Tests, sum** (the spec expected +552) | | **+543** | **+605** |
| Scripts | 12 / 8 | +4 | +10 |
| Docs, without the spec and this plan (estimate) | 160 / 50 | +110 | +150 |
| The spec and this plan | 1,188 / 0 | | +1,200 |

The tests grow by what no test named before (spec 11). No check is cut and no two checks are merged to hold a stop.

## The reds of the changed tests on the released library

Measured on pandas 2.3.3: the 38 files of `tests.patch` on the library of 4.169.0 (`plan_reds.sh`, `7efe383e52d4d270`). A test with no red there holds a behaviour that 4.169.0 has too.

| Files | Passed | Failed | The failed ones |
|---|---:|---:|---|
| 24 files of the packages, with `tests/test_typed_ids.py` and `tests/test_xthreat_eval.py` | 413 | 21 | `calibration/test_xt.py`: `test_a_row_with_no_match_counts_and_has_no_name_in_the_record` 3; `duels/test_compute_duel_ratings.py`: `test_the_order_of_the_matches` 5; `duels/test_extract.py`: `test_a_missing_team_has_one_mark` 2; `shot_stopping/test_compute.py`: `test_a_keeper_column_that_the_caller_names_is_text_and_may_be_a_category`; `team_metrics/test_compute.py`: `test_the_rows_with_no_match_are_one_match_in_the_report`; `test_typed_ids.py`: `test_the_check_gives_the_tables_back_with_one_mark_and_with_numbers`, `test_each_id_name_of_a_strict_package_is_read_or_is_no_id_of_a_caller`, `test_each_function_of_a_strict_package_that_a_caller_reaches_calls_the_check`; `test_xthreat_eval.py`: `test_a_column_that_the_caller_names_is_text_and_may_be_a_category`, `test_a_named_period_may_be_a_number_or_its_text`, `test_the_rows_with_no_match_are_one_match`; `win_probability/test_compute.py`: `test_a_match_with_no_home_team_has_no_value` 2; `xg/test_xg.py`: `test_an_out_of_fold_value_does_not_read_the_goals_of_its_own_match` |
| the 4 files of Task 6 | 225 | 53 | `tracking/test_frame_aware_xfns_dup_action_id.py`: `test_a_state_function_takes_a_row_by_its_place` 8; `tracking/test_row_labels_of_enrichers.py`: `test_an_enricher_takes_a_row_by_its_place` 45 |
| `tests/id_gate/test_row_labels.py` | 449 | 106 | `test_a_row_is_taken_by_its_place_and_not_by_its_label` 4, `test_an_id_column_may_be_a_category_that_names_an_id_with_no_row` 8, `test_one_id_column_of_numbers_is_refused` 51, `test_a_step_with_a_check_of_its_own_refuses_one_id_column_of_numbers` 28, `test_a_step_that_takes_match_ids_refuses_a_number` 4, `test_a_period_or_a_frame_as_text_is_its_number` 3, `test_a_player_of_a_frame_with_no_team_has_one_answer_for_each_mark` 2, `test_a_probability_belongs_to_the_action_in_its_place` 6 |

## The planted faults

Each fault goes into the library, the named test runs, and the file goes back byte for byte (`plant4.py <tree>`, `4a39605ceb99bf09`). On the last tree 20 of 20 are red as named, and each is green with no fault. The build plants them again, each at the end of its task.

| Task | Fault | Test | With the fault |
|---|---|---|---|
| 2 | a category stays a category | `tests/test_typed_ids.py`, `test_the_check_gives_the_tables_back` | 1 failed, 25 deselected |
| 2 | the team of the frames becomes plain text | `tests/test_typed_ids.py`, `test_the_check_gives_the_tables_back` | 1 failed, 25 deselected |
| 3 | the formula matches the probabilities by the label | `tests/id_gate/test_row_labels.py`, `test_a_probability_belongs_to_the_action_in_its_place` | 6 failed, 698 deselected |
| 3 | `player_possession_time` joins by the label | `tests/id_gate/test_row_labels.py`, `test_a_row_is_taken and player_possession_time` | 1 failed, 1 passed, 702 deselected |
| 3 | no check in `gamestates` | `tests/test_typed_ids.py`, `test_each_function_of_a_strict_package` | 1 failed, 25 deselected |
| 3 | an action with no team never has a value | `tests/vaep/test_formula_same_team.py`, `does_not_read_the_row_before` | 6 failed, 6 passed, 20 deselected |
| 3 | the same in the atomic formula | `tests/vaep/test_formula_same_team.py`, `does_not_read_the_row_before and atomic` | 2 failed, 4 passed, 26 deselected |
| 3 | an action with no team is one of the other team | `tests/vaep/test_formula_same_team.py`, `a_row_with_no_team` | 18 failed, 14 deselected |
| 4 | `window` of the duels keeps the mark of the caller | `tests/duels/test_compute_duel_ratings.py`, `test_a_missing_match_in_the_window` | 2 failed, 1 passed, 43 deselected |
| 4 | `window` of the territory keeps the mark of the caller | `tests/territory/test_compute.py`, `test_a_missing_match_in_the_window` | 2 failed, 1 passed, 15 deselected |
| 4 | a home team that is missing as `nan` has values | `tests/win_probability/test_compute.py`, `test_a_match_with_no_home_team_has_no_value` | 3 failed, 14 deselected |
| 4 | a call of the check drops its tables | `tests/test_typed_ids.py`, `test_no_call_of_the_check_drops_the_tables` | 1 failed, 25 deselected |
| 4 | a card with no team counts for a team | `tests/win_probability/test_state.py`, `yellow_card_with_no_team` | 3 failed, 11 deselected |
| 6 | an action with no team has an opponent | `tests/tracking/test_das.py`, `has_no_opponent` | 4 failed, 39 deselected |
| 6 | `_put` writes by the label | `tests/tracking/test_row_labels_of_enrichers.py`, `add_team_shape and not atomic` | 2 failed, 144 deselected |
| 6 | the rows of the window before an action come back by the label | `tests/tracking/test_row_labels_of_enrichers.py`, `add_actor_pre_window and not atomic` | 1 failed, 145 deselected |
| 6 | the shots keep the labels of the caller | `tests/tracking/test_row_labels_of_enrichers.py`, `compute_shot_goalmouth` | 1 failed, 145 deselected |
| 7 | a missing id in `exclude_match_ids` keeps its mark | `tests/calibration/test_xt.py`, `test_a_row_with_no_match_counts` | 2 failed, 1 passed, 7 deselected |
| 7 | the key of `holdout_split` comes from the checked table | `tests/test_xthreat_eval.py`, `test_a_named_period` | 1 failed, 6 deselected |
| 7 | a stored cohort comes back with no adapter | `tests/scripts/test_driver.py`, `test_a_cohort_that_an_older_release_stored` | 1 failed, 67 deselected |

Two scripts hold more faults, and both ran for the spec: `lost_check3.py` takes the check out of each of the 17 private steps (32 of 32 cases red; 14 of 14 with a check of the first column alone), and `planted_order.py <tree>` (`50d9a5bb56d6939d`) has the seven faults of the order of the matches (7 of 7 seen). In the build each script gets the clone as its tree.

## The rule for the test data

The check refuses a number, so a test with number ids is red after its package moved. Tasks 3, 4, 7 and 8 use this rule, and each of them names its files.

1. Run the files of the task's list by path, strict. Run each red file again with `LENIENT=1`.
2. **Green with `LENIENT=1`: the red comes from the test data, or the test is about the form of an id.** It is such a test if its name, its docstring or a case names a dtype or a spelling of an id, or if it asserts one. Text makes it empty or doubles its cases. Each one that is known stands in the table of its task. **A new one stops the line:** the supervisor hears it with the test that holds its point after. In each other test a whole number becomes its text in the rows and in each assert on an id. Where a helper makes the table for three or more tests, the helper gives it through `to_typed_ids`, in one line.
3. **Red in both: read it.** It is an assert that reads an id of the output as a number (point 2 repairs it), a test of two spellings (the table in its task), a test that asks for the refusal, a register of function names, or a fault. A fault stops the line.
4. **Then search for an assertion that passes for no reason:** `git grep -nE "(assert|not) .*\b[0-9]+ not in|!= ?[0-9]+\b|isin\(\[[0-9]" -- <each changed test file>`. A line that compares an id with a number becomes text.
5. A number stays where the function under test takes each spelling by contract: `tracking`, `spadl`, `keeper_identity` and `id_compat`, and a converter.

## Phase A: the code

### Task 0: The start

- [ ] **Step 1:** `git ls-remote origin main` and `git status --short`. Expected: `016403d1`, and no output. If `main` moved, the supervisor hears it with the list of its files, and a fetch is a question to the owner.
- [ ] **Step 2: `git apply --check`** of each patch against its own base: all 13 patches in the order of the table, in one index outside the clone (`mk_rule.py` does it in its bare repository). Expected: the trees of "Words of this plan".
- [ ] **Step 3: The answers of the release.** They are made, on both pandas: `out/sweep_base_*.json`, with the hash of the library of 4.169.0 beside each part. `lib_hash.py` on `main` gives the same hash. Nothing runs again for the release, unless `silly_kicks/` of `main` moved.
- [ ] **Step 4:** Make the branch `feat/one-id-form-3`. Copy the spec and this plan to `docs/superpowers/specs/` and `docs/superpowers/plans/`. The status of the spec says "Approved by the owner on 2027-01-01", and the places of "Corrections of the approved spec" get their right text. The status of this plan names its three approvals. Nothing else differs from the approved files. The record holds both hashes of each.

### Task 1: The tests go in, and they are red

**Files:** the 38 files of `tests.patch`.

**Interfaces:** Produces, in `tests/id_gate/_population.py`:

```python
STRICT_PACKAGES: tuple[str, ...]      # 23 names: the eight of today, fourteen packages and atomic.vaep
STRICT_FUNCTIONS: tuple[str, ...]     # bridge.on_pitch_view and two functions of atomic.spadl.utils
NO_CHECK: dict[str, str]              # "they read no id", "they give the table to a function that checks it", "they are protocols with no code"
IDS_ALONE: tuple[str, ...]            # xg._model.out_of_fold_xg: its ids are no table
def refuses(key: str) -> bool: ...    # a function of a strict package that reads an id
```

- [ ] **Step 1:** Apply `tests.patch`.
- [ ] **Step 2:** Run by path the rows of "The reds of the changed tests". Expected: the counts of that table. Each red has one of these causes: no `TypeError` where the test asks for one; another answer in a row of spec 4.2; a list that names the check of a package that has none yet.
- [ ] **Step 3:** The four gate files, `tests/id_gate/still_red.txt` (28 rows, its ceiling 28) and the two files of `tests/invariants/` have no run here. Their cases run in Task 8.

### Task 2: The category rule (spec 3.1)

**Files:** Modify `silly_kicks/typed_ids.py`.

**Interfaces:** `require_typed_ids(where, /, *tables, **ids)` keeps its signature. Two things change. An id column that is a category of texts comes back as plain text, but the team of a table with `is_ball` stays a category. A keyword `action_id`, `frame_id` or `period_id` may hold numbers.

- [ ] **Step 1:** Apply `lib_1.patch`.
- [ ] **Step 2:** Run `tests/test_typed_ids.py`, and `tests/id_gate/test_row_labels.py -k "no_row and (gkdv or restdefense)"`. Expected: `test_the_check_gives_the_tables_back_with_one_mark_and_with_numbers` and the cases of `gkdv` and `restdefense` are green now. **Two tests stay red until Task 7, and that is no stop:** `test_each_id_name_of_a_strict_package_is_read_or_is_no_id_of_a_caller` and `test_each_function_of_a_strict_package_that_a_caller_reaches_calls_the_check`. They read all packages.
- [ ] **Step 3:** The planted faults of Task 2.

### Task 3: `vaep` and `atomic` (spec 3.1, 3.2, 3.4)

**Files:** Modify six files of `silly_kicks/vaep/` and five of `silly_kicks/atomic/`. Test: the 23 test files of `plan/run_3.txt` (`863e9c5b7a957490`), of the 53 that the trial ran.

**Interfaces:** Each public function keeps its signature. Produces `vaep.labels._in_the_next_rows(name, actions, nr_actions, xg_column, *, goal, owngoal) -> pd.DataFrame` and `vaep.formula._by_place(actions, scores, concedes) -> tuple[pd.Series, pd.Series, pd.Series]`; the atomic modules use both. `PreparedPass` is not here (Task 7).

- [ ] **Step 1:** Apply `lib_2.patch`. What it decides: the probabilities go to the actions by place, and the labels of the caller stay; `gamestates` checks the actions, and a feature that reads an id checks all states in one call.
- [ ] **Step 2:** The rule for the test data, on the files above. Measured on the trial, pandas 2.3.3: 435 passed, 301 red, in 23 files: `vaep/test_labels_place.py` 72, `atomic/test_atomic_add_gk_distribution_metrics.py` 38, `vaep/test_labels_windowing.py` 38, `vaep/test_features.py` 31, `vaep/test_formula_no_time.py` 21, `vaep/test_labels_null_team_id.py` 17, `vaep/test_labels.py` 16, `atomic/test_atomic_xt_feature.py` 9, `vaep/test_adjusted.py` 9, `atomic/test_atomic_features.py` 7, `vaep/test_labels_windowing_e2e.py` 7, `vaep/test_rate_ximpact.py` 6, `vaep/test_compute_features_frames_kwarg.py` 5, `atomic/test_atomic_labels.py` 4, `vaep/test_fit_missing_label.py` 3, `vaep/test_formula.py` 3, `vaep/test_learners.py` 3, `vaep/test_team_keys.py` 3, `vaep/test_xt_feature.py` 3, `vaep/test_formula_same_team.py` 2, `vaep/test_labels_owngoal.py` 2, `vaep/test_fit_no_copy.py` 1, `vaep/test_vaep.py` 1. With `LENIENT=1` 4 of them stay red: `vaep/test_formula_same_team.py` 2, `vaep/test_team_keys.py` 2.
- [ ] **Step 3: The tests that go or change,** from `drafts.patch` (the files of `tests/vaep/` and `tests/atomic/`).

| Test now | After | What holds its point |
|---|---|---|
| `vaep/test_formula_same_team.py::test_vaep_value_takes_a_missing_team_in_a_string_column` | `test_a_team_column_of_the_string_dtype_is_refused`: `pytest.raises(TypeError, match="team_id")` for the three functions of both formulas. Its second half becomes the test of step 6 | itself (row 5 of spec 4.2) |
| `vaep/test_team_keys.py::test_value_and_its_halves_agree_and_key_a_team_spelled_two_ways_as_one` | `test_value_and_its_halves_agree_and_read_the_team`: the halves equal the public functions, and the fault goes into `_by_place` in the place of `_same_team` | itself |
| `vaep/test_team_keys.py::test_the_atomic_goalscore_keys_a_team_spelled_two_ways_as_one` | goes | `test_one_id_column_of_numbers_is_refused[atomic.vaep.features.goalscore]` |
| `vaep/test_features.py::test_gamestates_reads_one_game_spelled_two_ways_as_one_game` | goes | the same test, `[vaep.feature_framework.gamestates]` |
| `atomic/test_atomic_xt_feature.py::test_a_text_game_id_keys_like_its_int_spelling` | goes | `test_a_step_with_a_check_of_its_own_refuses_one_id_column_of_numbers`, its case for `xt_xfns` |
| `vaep/test_features.py::test_team_is_missing_where_one_of_the_two_team_ids_is_missing` and `atomic/test_atomic_features.py::test_atomic_goalscore_is_missing_on_a_teamless_atom`, a case for each of four dtypes | the same names, with text ids and a case for each mark (`None`, `nan`, `pd.NA`) | themselves; the numbers: the refusal test, `[vaep.features.context.team]` and `[atomic.vaep.features.goalscore]`; the dtype `string`: `tests/test_typed_ids.py::test_the_adapter_makes_the_form_that_the_check_asks_for[string]`, for all functions have the one check |
| `vaep/test_features.py::test_team_is_float64_for_a_plain_int64_team_id` | goes | the test above: its part `complete` has no missing team, and asserts `float64` and the values |
| `vaep/test_labels_null_team_id.py::test_clean_int64_labels_are_UNCHANGED_by_the_na_routing` | goes | the refusal test, `[vaep.labels.scores]` and `[vaep.labels.concedes]` |

- [ ] **Step 4: Two texts.** The register `_READERS` of `tests/spadl/test_goal_with_no_time.py` names private functions of `vaep/labels.py` and `vaep/formula.py`. Each name that the patch takes away leaves it, and the function that calls the goal rule now comes in with the same case. The docstring of `tests/vaep/test_labels_null_team_id.py` says that the labels compare with a raw `==`: it says now that an id is text or missing. Its helper `_actions` makes text ids, and its other tests stay.
- [ ] **Step 5: The test of Review Focus 1,** in `tests/vaep/test_rate_ximpact.py` (`drafts.patch`). It is green at once, so its planted fault is the proof: without `to_typed_ids` around the row in `rate_ximpact` (`vaep/base.py:571`) the case `rate_ximpact` is red.

```python
@pytest.mark.parametrize("method", METHODS)  # compute_features, compute_labels, rate, rate_adjusted, rate_ximpact
def test_the_row_of_a_game_may_hold_numbers(method, fitted_vaep, fitted_xs, fitted_wpm, game, actions):
    text, numbers = (METHODS[method](fitted_vaep, row, actions, fitted_xs, fitted_wpm) for row in (game, game.astype(int)))
    pd.testing.assert_frame_equal(pd.DataFrame(numbers), pd.DataFrame(text))
```

- [ ] **Step 6: An action with no team,** in the two formulas. `test_formula_same_team.py` from `team_tests.patch` first. Expected: 24 failed, 8 passed. Then the two files of `team_lib.patch` in `vaep/` and `atomic/`. Expected: 32 passed. The third part of `_by_place` is a nullable boolean now, and it is missing where one of the two teams is missing. The probabilities go to their places before the team of the row before is read, so a table with no action and some probabilities still gives the `ValueError` of row 14. `test_a_probability_belongs_to_the_action_in_its_place` in `tests/id_gate/test_row_labels.py` gets that case, also from `team_tests.patch`; it is red if the two lines change places.

```python
@pytest.mark.parametrize("rows", [[3], [0], [3, 4]])   # both formulas, and each mark: None, nan, pd.NA
def test_a_row_with_no_team_and_the_row_after_it_have_no_value(module, mark, rows):
    # the rows and the one after each: NaN in all three columns; each other row keeps its value

@pytest.mark.parametrize("row", [5, 6])                # both formulas; row 5 has no team
@pytest.mark.parametrize("why", ["goal", "gap", "corner"])
def test_a_value_that_does_not_read_the_row_before_stays(module, why, row):
    # goal: all three columns stay; gap: all three in vaep.formula, none in the atomic one; corner: the offensive value in vaep.formula
```

- [ ] **Step 7:** All files of this task, green. Then the planted faults of Task 3.

### Task 4: The six packages of matches and teams (spec 3.1, 3.2, 3.3; point 2)

**Files:** Modify 20 files of `duels`, `match_outcome`, `win_probability`, `shot_stopping`, `team_metrics` and `territory`. Test: the 21 test files of `plan/run_4.txt` (`982f3d0b339bb355`), of the 55 that the trial ran.

**Interfaces:** Each public function keeps its signature. `DuelGame` holds its ids as text. `DuelRatingReport.final_ratings` has text keys.

- [ ] **Step 1:** Apply `lib_3.patch`. What it decides: the order of the matches by the rule of spec 3.3; one mark for a missing match in `window`; a match whose home team is missing under any mark has no value.
- [ ] **Step 2:** The rule for the test data, on the files above. Measured on the trial, pandas 2.3.3: 263 passed, 104 red, in 12 files: `match_outcome/test_compute.py` 26, `team_metrics/test_compute.py` 25, `duels/test_extract.py` 14, `shot_stopping/test_compute.py` 11, `territory/test_counterfactual_compute.py` 8, `win_probability/test_compute.py` 8, `match_outcome/test_collapse.py` 3, `duels/test_purity.py` 2, `match_outcome/test_dependence.py` 2, `territory/test_purity.py` 2, `territory/test_reflection_invariance.py` 2, `shot_stopping/test_purity.py` 1. With `LENIENT=1` 38 of them stay red: `team_metrics/test_compute.py` 19, `match_outcome/test_compute.py` 7, `duels/test_extract.py` 3, `win_probability/test_compute.py` 3, `match_outcome/test_dependence.py` 2, `shot_stopping/test_compute.py` 2, `match_outcome/test_collapse.py` 1, `territory/test_counterfactual_compute.py` 1.
- [ ] **Step 3: The tests that go or change,** from `drafts.patch` (the files of the six packages). They compare two spellings of one id, or say that a number works.

| Test now | After | What holds its point |
|---|---|---|
| `win_probability/test_compute.py::test_two_spellings_of_one_team_tally_as_one_team` | `test_goals_and_cards_tally_by_team`: the last assert stays (`[[2, 1, 0], [2, 1, 0]]`) | itself |
| `…::test_two_spellings_of_one_team_give_equal_fit_rows` | `test_the_fit_rows_hold_the_goals_the_strength_and_the_red_card`: the last assert stays (`y1.sum() == 6`, the strength in each row, a red card in some) | itself |
| `…::test_two_spellings_of_one_team_score_as_one_team` | `test_the_strength_reaches_the_score`: the last assert stays | itself |
| `…::test_games_frame_may_spell_the_game_id_another_way`, `…::test_two_spellings_of_one_game_are_one_match_in_the_fit`, `…::test_two_spellings_of_one_game_are_one_game_when_scored`, `…::test_two_spellings_of_one_player_give_one_second_yellow`, `…::test_one_type_ids_fit_by_their_raw_ids`, and `…::test_integer_game_id_works` (its point is that a number works) | go. The helper `_two_spellings` loses its argument `mixed` and becomes `_with_cards` | `test_one_id_column_of_numbers_is_refused` for `compute_win_probability`, `goal_leverage` and `WinProbabilityModel.fit`, each id column alone; the step cases of `_build_interval_training`, `_chronological_strength` and `_attach_strength`. The second yellow: the tally test above |
| `match_outcome/test_compute.py::test_two_spellings_of_one_team_score_as_one_team`, `::test_one_type_ids_compute_no_canonical_key` | go | the same refusal test for `compute_match_outcome`, and the step case of `_match_scorelines` |
| `shot_stopping/test_compute.py::test_mixed_dtype_keeper_id_does_not_fragment_gsaa` | goes | `test_a_keeper_column_that_the_caller_names_is_text_and_may_be_a_category`, same file |
| `team_metrics/test_possession.py::test_id_dtype_invariance_string_team_ids` | goes | the same refusal test for `compute_team_kpis` |

- [ ] **Step 4: A card with no team.** `test_state.py` from `team_tests.patch`. Expected: three red, `KeyError`. Then `win_probability/_state.py` from `team_lib.patch`. Expected: green.
- [ ] **Step 5:** All files of this task, green. Then the planted faults of Task 4, and `planted_order.py` (7 of 7 seen).

### Task 5: The order that a caller gives (spec 3.3, 6; point 2)

**Files:** Modify `silly_kicks/duels/_compute.py`. Test: `tests/duels/test_compute_duel_ratings.py`.

**Interfaces:** Produces the keyword, after `window_stat` and before `params`:

```python
match_order: Sequence[Any] | None = None
# The ids of the matches in the order of their dates: a list, a tuple, an array, a Series or an index.
# It may name matches that the table does not hold. The rows with no match stay the last one, and need no name.
# ValueError: a match with a duel that it does not name, a match that it names two times, a set. TypeError: numbers.
```

- [ ] **Step 1:** Apply `order_tests.patch`: three tests with 17 cases (`test_the_caller_gives_the_order_of_the_matches`, `test_a_row_with_no_match_goes_last_in_the_order_of_the_caller`, `test_an_order_that_does_not_name_each_match_one_time_is_refused`).
- [ ] **Step 2:** Run the file. Expected: 16 of the 17 red. The last one asks for a `TypeError`, and a keyword that does not exist gives one too.
- [ ] **Step 3:** Apply `order_lib.patch`. Run the file on both pandas. Expected: 46 passed on each.
- [ ] **Step 4: Two planted faults,** run here for the first time: the check for a name that stands two times goes (red: the case `["9", "10", "9"]`); the check for a match with no name goes (red: the case `["9"]`).

### Task 6: The enrichers of `tracking` (spec 3.4; point 3)

**Files:** Modify `silly_kicks/tracking/` `_kernels.py`, `_off_ball_runs.py`, `_shot_goalmouth.py`, `features.py`. Test: `tests/tracking/test_row_labels_of_enrichers.py`, `test_frame_aware_xfns_dup_action_id.py`, `test_off_ball_runs.py`, `test_defensive_line_features.py`.

**Interfaces:** Each public function keeps its signature. Produces `tracking.features._put(out, row, column, value) -> None`, which writes by place.

- [ ] **Step 1:** Apply `lib_4.patch`. It comes before `calibration`, which calls these functions.
- [ ] **Step 2:** Run the four files by path. Expected: 278 passed, 0 failed.
- [ ] **Step 3: No opponent for an action with no team.** `tests/tracking/test_das.py` and `tests/test_enrichment_nan_safety.py` from `team_tests.patch`. Expected: the three cases of `test_an_action_with_no_team_has_no_opponent`, `test_the_feature_of_an_action_with_no_team_has_no_opponent` (it calls `das_xfns`) and `test_tracking_helper_nan_safe[add_das]` are red. Then `features.py` from `team_lib.patch`. Expected: these five are green. `test_atomic_helper_nan_safe[add_gk_distribution_metrics]` stays red until Task 8: its test data holds numbers.
- [ ] **Step 4:** The planted faults of Task 6.

### Task 7: The other packages, and the scripts (spec 3.1, 3.5)

**Files:** Modify 19 files of `xg`, `xsuccess`, `expected_passing`, `xtgk`, `xthreat`, `calibration` and `mcp`, and the scripts `_driver.py`, `_loader_databricks.py`, `calibrate_tracking_defaults.py`, `train_win_probability.py` and `evolve_xsuccess_features.py`. Test: the 19 test files of `plan/run_7.txt` (`120e6e208e773e25`), of the 89 that the trial ran.

**Interfaces:** Each public function keeps its signature. `PreparedPass.attacking_team_id` of `calibration` is `str`. `_driver.cohort_cache(path, build)` gives a stored cohort through the adapter.

- [ ] **Step 1:** Apply `lib_5.patch` and `scripts.patch`. What they decide:
  - each cast to text before a split goes, and the one before the list of excluded matches, and the check stands in its place. `lost_check3.py` shows the red for the check of each private step, and `test_one_id_column_of_numbers_is_refused` holds the two public ones, `XtBandwidthObjective` and `fit_frozen_xt`:

    | The cast, at `016403d1` | The check, on the last tree |
    |---|---|
    | `xsuccess/_objective.py:53`, `_cv_splits` | `:55` |
    | `xsuccess/_training.py:86`, `_study_arrays` | `:88` |
    | `xsuccess/_training.py:94`, `_match_folds` | `:96` |
    | `calibration/_xt_bandwidth_objective.py:76`, the folds of the objective | `:67`, and `calibration/_cv.py:58` in `match_cv_splits` |
    | `calibration/_xt.py:154`, `fit_frozen_xt` | `:146` |

    `_cross_val_metrics` of `expected_passing` had no cast, and has the check at `_training.py:61`. `xthreat/_eval.py:47` keeps its cast, which makes the key of a row from several columns, and has the check at `:48`;
  - `holdout_split` and `compute_holdout_nll_per_group` take the key of a row from the caller's column, so a period keeps its key of 4.169.0;
  - a missing id in `exclude_match_ids` names the rows with no match, under each mark.
- [ ] **Step 2:** The rule for the test data, on the files above. Measured on the trial, pandas 2.3.3: 584 passed, 65 red, in 11 files: `xtgk/test_retention_labels.py` 18, `xtgk/test_turnover.py` 12, `xtgk/test_diagnostics.py` 7, `calibration/test_carrier_objective.py` 6, `xtgk/test_turnover_faithful.py` 6, `xtgk/test_retention_loader_domain.py` 5, `xsuccess/test_objective.py` 4, `xtgk/test_empirical.py` 3, `xtgk/test_validate_v2_real_rho.py` 2, `calibration/test_cli_smoke.py` 1, `calibration/test_loader_databricks.py` 1. With `LENIENT=1` 2 of them stay red: `calibration/test_loader_databricks.py` 1, `xtgk/test_retention_loader_domain.py` 1.
- [ ] **Step 3: Two tests with a compare of two forms.** `tests/xtgk/test_retention_loader_domain.py::test_the_rows_hold_the_label_and_the_match_of_each_goal_kick` and `tests/team_metrics/test_compute.py` read an id of the output beside an id of their input. Both sides are text after this task. `calibration/test_carrier_objective.py::test_an_int64_player_id_with_a_carrier_less_action_still_scores_its_hits` goes (`drafts.patch`): `test_a_step_with_a_check_of_its_own_refuses_one_id_column_of_numbers`, its cases for `_prepare_match`, hold that no number gets there.
- [ ] **Step 4:** `tests/test_typed_ids.py` whole. Expected: all green, with the two tests of Task 2.
- [ ] **Step 5:** All files of this task, green. Then the planted faults of Task 7, and `lost_check3.py` (32 of 32 and 14 of 14 red).

### Task 8: The id gate, and the test files outside the packages (spec 7, 9.5)

**Files:** Test: `tests/id_gate/` by the named cases of step 3 and step 4, and the 19 test files of `plan/run_8.txt` (`1b641556e59ca1c8`), of the 35 that the trial ran outside the packages.

- [ ] **Step 1: The pins.** `case_move.py` (`c3d0bf23b6cad94c`) lists the cases of the three gates by function, on the release and on the branch. **Before a new count is pinned, each case that goes is read:** its function refuses a number now, or a test holds its point. A count alone does not show a lost case. Measured on the trial:

| Gate, its pin | On the release | After |
|---|---|---|
| `test_missing_value_gate.py:75` (cases, functions with none) | 962, 16 | the same |
| `test_key_spelling_gate.py:43` (the same two) | 650, 19 | **562, 96.** The gate takes no case from a strict package. `tests.patch` still holds the old pin, so its test is red until this step |
| `test_flag_gate.py:24` (functions) | 188 | the same |

  The 88 cases that go are the `game_id` of 81 functions (`case_held.py`, `2ba58de495384ba7`). 37 of them refuse a number (`test_one_id_column_of_numbers_is_refused`). 43 read no id, and `test_entry` of the id gate asks each for one answer in every spelling. One, `finite_coord_mask` of `xtgk`, reads no id and was read line by line (spec 7).
- [ ] **Step 2: The cases of the changed functions,** by name: `gate_named.sh lock id_a id_b id_c mis_a mis_b key flag`. Expected: no red but the test of a pin that step 1 changes.
- [ ] **Step 3: The test of Review Focus 2,** in `tests/id_gate/test_row_labels.py` (`drafts.patch`). Its planted fault: a line after the check in `compute_team_kpis` writes a column into `actions`. Then the whole file, in two halves. Expected: all green.

```python
IN_PLACE = ("atomic.vaep.features.play_left_to_right", "vaep.features.core.play_left_to_right")  # by contract, ADR-045

@pytest.mark.parametrize("name", [pytest.param(n, marks=_marks(n)) for n in CALLED])
def test_a_call_does_not_change_a_table_of_its_caller(name):
    # one call on fresh copies; then each table of the input against a second copy, values and row labels
    assert unchanged == (name not in IN_PLACE)
```

- [ ] **Step 4:** The rule for the test data, on the files outside the packages. Measured on the trial, pandas 2.3.3: 1170 passed, 141 red, in 13 files: `invariants/test_action_with_no_time.py` 98, `spadl/test_goalscore.py` 13, `scripts/test_train_win_probability.py` 10, `spadl/test_goal_with_no_time.py` 5, `test_scale_guards.py` 3, `test_report_counts.py` 2, `tracking/test_feature_framework.py` 2, `scripts/test_tf54b_drivers.py` 2, `scripts/test_trainer_time_sources.py` 2, `test_numeric_text_sites.py` 1, `tracking/test_structural_pass.py` 1, `test_reflection.py` 1, `scripts/test_train_xg.py` 1. With `LENIENT=1` 7 of them stay red: `scripts/test_train_win_probability.py` 4, `invariants/test_action_with_no_time.py` 2, `spadl/test_goal_with_no_time.py` 1. `tests/scripts/test_train_win_probability.py::test_two_spellings_of_one_team_are_one_team` becomes `test_the_goals_and_the_strength_go_by_team` (`drafts.patch`), with text alone and the same numbers. In `tests/invariants/test_action_with_no_time.py` the helper `_figures` also reads `int(figure.game_id)`: the index that `_named` builds has the match as a number, and a text id there adds a row. Without it two cases are red (`figures of a team-open`, `outcome of a match-open`); with it they have no fault (`scripts/p_dup.py`). `tests/invariants/test_action_with_no_time.py`, `tests/test_link_population.py`, `test_multigame_linking.py`, `test_link_binding.py`, `test_link_recorder.py`, `tests/scripts/test_link_script_joins.py` and `tests/tracking/test_xfn_float_columns.py` read the list of all functions, and they run too. Five more tests of the form of an id, all in `drafts.patch`:

| Test now | After | What holds its point |
|---|---|---|
| `spadl/test_goalscore.py::test_goalscore_sides_of_mixed_id_dtype_are_one_team` | goes | the refusal test, `[vaep.features.context.goalscore]` |
| `…::test_a_teamless_row_is_missing_and_moves_no_side`, a case for each of four dtypes | a case for each mark, with text ids | itself |
| `…::test_an_all_team_table_keeps_its_values_and_int64`, five dtypes | one case, with text ids | itself |
| `invariants/test_action_with_no_time.py::test_a_game_spelled_two_ways_is_one_game`, the cases `turnover` and `retention` | go; the other four cases stay, for their functions take each spelling | the refusal test, `[xtgk._turnover.EmpiricalTurnoverValue.fit]` and `[xtgk._retention_labels.retains]` |
| `atomic/test_atomic_add_gk_distribution_metrics.py::test_xt_delta_with_a_missing_string_game_id` | `test_xt_delta_with_a_missing_game_id`: text ids and the mark `None` | itself; the dtype `string`: `tests/test_typed_ids.py::test_the_adapter_makes_the_form_that_the_check_asks_for[string]`, for all functions have the one check |

- [ ] **Step 5: Thirteen test files that stand in no list of the spec** (`more_tests.patch`). Twelve reach a function with the check: `static_ids2.py` follows the imports of each test file and finds them. `count_rows.py` puts each file that it finds or cannot decide beside all lists (`out/count_rows.txt`). The ones in no list were read: three are gate files, which the CI runs whole, and ten give text ids or reach no check. One, `test_training_interfaces.py`, imports a helper that `drafts.patch` gives another name. Eight files change: `test_enrichment_nan_safety.py`, `test_benchmark.py`, `test_training_interfaces.py`, `invariants/test_play_left_to_right_id_dtype.py`, and in `scripts/` `test_match_outcome_train.py`, `test_train_match_outcome_dependence.py`, `test_train_pass_completion.py` and `test_progress_lines.py`. Five need the repair of a helper alone (`_prod_fixtures.py`, `match_outcome/_helpers.py`, `invariants/glossary_emitted_columns.py`): `test_prod_fixtures.py`, `tracking/test_line_breaking_independence.py`, `scripts/test_match_outcome_calibration.py`, `invariants/test_glossary_emitted_columns.py` and `test_feature_glossary_coverage.py` (the last two: 4 failed, 3 passed before it). One more test of two spellings goes (`test_match_tuples_two_spellings_of_one_team`; `test_match_tuples_extracts_goals_and_xgs` in the same file holds its other point, that an own goal counts for the other team), and the three cases of `play_left_to_right` with numbers become one case with text each. `tests/invariants/test_public_id_scalar_registry.py` and `tests/id_gate/test_row_labels.py` hold the refusal of a number there. Run the thirteen by path on both pandas. Expected: 175 passed and 2 deselected on each. The two are `slow`.
- [ ] **Step 6: Owner's gate: an early CI run.** The library and the listed tests stand now. The question goes to the supervisor first, as a file with its hash. It names each act: the commit on a throwaway branch, its push and the draft pull request. It names each red that is expected (a test that reads a text of Task 9 or the C4 page of Task 11), and it says that no final review stands before it. The run shows the test files of the changed packages that no local run names, on each version of pandas. **Any other red stops the line.** A file that is red for a number id in its data then goes on the list of its task. This run is not the run of Task 11.
- [ ] **Step 7: The six files of end-to-end tests.** The CI leaves them out (`not e2e`), and so does the runner: **nobody runs them in this cycle,** and the commit question says so. Each was read against the new rules:
  - `tests/duels/test_e2e.py:80` splits the matches by the order of the text, and the ratings go by the order of the numbers now. The two are the same only if all ids have one length. The line becomes `sorted(pd.unique(actions["game_id"]), key=int)`.
  - `tests/territory/test_e2e.py` and `test_counterfactual_e2e.py`: the actions come from the converter as text and go on with no change. Nothing to change.
  - `tests/test_xthreat_statsbomb_e2e.py`: the same. Its home team is a number, and `spadl.play_left_to_right` takes each spelling until cycle 6. Nothing to change.
  - `tests/test_xthreat_nll_lakehouse_e2e.py`: `shape_action_values` gives text ids with `scripts.patch`. Nothing to change.
  - `tests/calibration/test_calibration_e2e.py`, three tests: the loader makes actions and frames through the bridge, with text ids. Nothing to change.
- [ ] **Step 8: pandas 3:** the new tests alone: the refusals, the three kinds of row labels, the category, the rows of spec 4.2, `match_order=`. At most 12 minutes, in runs below 10.

### Task 9: The records and the docs (spec 11, 4.3, 4.4)

**Files:** Modify ADR-155, ADR-019; `docs/context/` `id-compat.md`, `event-metrics.md`, `gk-metrics.md`, `vaep.md`, `xt.md`; `docs/howto/` `mcp.md`, `construct-validity.md`, `corpus-drivers-runbook.md`; `docs/PRIVATE_CONSUMERS.md`, `AGENTS.md`, `TODO.md`, `CHANGELOG.md`. The C4 model comes in Task 11.

- [ ] **Step 1: ADR-155.** The text changes at these places:
  - the head: "Status" and "Deciders" get cycle 3, with its date and the five answers of the owner;
  - "Context": the last sentence names the packages that read events too;
  - point 4 gets the sentence of spec 3.1, word for word: "A function that reads no id, or that gives its table to one that checks it, has no line of its own; the guard holds both lists, and a test shows for each name that the list is right.";
  - point 9 gets one sentence: the enrichers of `tracking` and the VAEP formula do so too since cycle 3, and the tests that hold it;
  - "The dtype": a category of texts comes back from the check as plain text, for a group over a category has a row for an id with no row. The team of a table of frames stays a category (ADR-106);
  - "The limit": the packages of cycle 3 have no id in a column with another name;
  - "The cycles": 3 is done. 4 also takes the 35 functions of `atomic/tracking/features.py`. 6 also takes `add_gk_role`, `add_possessions`, `add_pre_shot_gk_context`, `add_names` and `coverage_metrics` of `atomic/spadl/utils.py`, and the new labels that `add_pre_shot_gk_context` of `spadl` gives **[point 1]**;
  - "Consequences": the packages that refuse a number, with `VAEP`; the order of the matches in the duel ratings; the lines of the library;
  - "Related": the spec and the plan of this cycle.
- [ ] **Step 2: ADR-019.** Its row "Amended by" says that since this cycle every package is strict, but for the edges (`ingest`, `providers`), `spadl`, `tracking` and their `atomic` twins.
- [ ] **Step 3: The context files.** `id-compat.md:5`: 22 packages and `atomic.vaep` are strict, and "cycle (4 to 6)". `id-compat.md:9`: the clause on `gamestates` and `_id_keys` goes. `event-metrics.md:5`, `:7`, `:9`, `:11`, `:13`, `:17` and `gk-metrics.md:5`: "imports … `id_compat`" and "grouped on the canonical id" become "ids are text, checked by `require_typed_ids` (ADR-155)". `:11` also gets the order of the matches and `match_order=`. `vaep.md` and `xt.md` get one sentence each: text ids, the error, and that a fitted model keeps its value; `vaep.md` also says that a probability belongs to the action in its place, and that an action with no team and the one after it have no value (ADR-003). ADR-003 and ADR-019 do not change for that: the code says again what they say.
- [ ] **Step 4: The three how-to files.** `mcp.md:66`, `construct-validity.md:74` and `corpus-drivers-runbook.md:132` say "route all ids through `id_compat`; a strict package takes tables of the adapter". The order turns: give each table to `to_typed_ids`; `id_compat` is for the enrichers, models and engines of `tracking` and the core of `spadl`, until their cycle.
- [ ] **Step 5: `PRIVATE_CONSUMERS.md`.** One row in the form of `:42` for the tables of the fifteen packages, and below the table the nine files of spec 4.4 with the place of the adapter in each, the seven that stay on 4.133.0 and the two that take the newest release at their next run. One row for the order of the duel ratings. They are facts. Nothing changes in that repository.
- [ ] **Step 6: `AGENTS.md:97`** becomes (measured: 565 characters, and the file has 28,227 bytes):

```text
- **One id form: text or missing** (ADR-155). An edge makes it (`typed_ids.to_typed_ids`). A STRICT package (`STRICT_PACKAGES`: all but edges, `spadl`, `tracking`, `atomic` twins) refuses another: `frames = require_typed_ids(...)`, then `==` on a Series. Elsewhere never raw `==`/`!=` on ids, an unaligned merge or `astype(str)` keys; use `silly_kicks.id_compat` (`ids_equal`/`ids_match`/`same_id`/`align_join_keys`/`canonical_id[_series]`); guard `validate_id_dtypes`; gated by `PUBLIC_ID_SCALAR_ENTRIES` and the id gate. (ADR-019/043; `docs/context/id-compat.md`)
```

- [ ] **Step 7: `TODO.md`.** Line 5 becomes the summary of this release. Line 28: 5 cases in 5 functions are left (`nan-action` 2, `nan-game` 1, `pdna-player` 1, `pdna-team` 1). Line 61 becomes "**Id cycles 4 to 6**": 22 rows `2-*` are left (13 `2-game`, 5 `2-team`, 4 `2-player`), and cycles 4 and 6 get the functions of step 1.
- [ ] **Step 8: `CHANGELOG.md`.** One entry in the form of 4.169.0, under `### Changed (behaviour notice)`. **Its first paragraph says which stored values can be wrong, and how a user finds out** (spec 4.3), in this order: the silent fault of `VAEP.rate` and of the two formulas; the nine enrichers and the functions beside them; the order of the ids in 4.169.0, with the 16 places; the values of an action with no team, VAEP and `das_opponent`, with each function of the rows 17 and 19 by name, and that a model with `das_xfns` gets other features for such an action: the table of "Corrections of the approved spec", point 3, with the releases of each form of the column, the two cases of Gradient Sports with the bridge by name, how a user finds the actions, and that there is no value now. The rows of spec 4.1 and 4.2 follow, each with what a caller must do, and the four calls of a user of `VAEP` and `xthreat`. The points 1 and 2 of "Corrections of the approved spec" go in beside the rows, and the second one names the repair. The card with no team stands under `### Fixed`, and so does the repair of `das_opponent`, with a word that leads to the first paragraph. One line says that `play_left_to_right` without a column `team_id` gives `KeyError` and no longer `AttributeError`. One line says that `add_pre_shot_gk_context` keeps its new labels until cycle 6. Then `### Added`: `match_order=`. Then `### Fixed`.
- [ ] **Step 9:** Search the living docs for a text that is false now: `git grep -nEi "id_compat|ids_equal|canonical[- ]id|canonical.(player|team|game)|ADR-019|number ids?|cycles? (3 to 6|3)\b|eight packages|seven that read" -- 'docs/*.md' ':!docs/superpowers' ':!docs/research' docs/c4/architecture.dsl docs/examples AGENTS.md TODO.md README.md SECURITY.md`. It finds each place of steps 3 to 7. Each other hit is read. A record of a past cycle stays.
- [ ] **Step 10:** Run `tests/test_agents_md_budget.py`, and search the docstrings of the changed library files for the words of step 9.

## Phase B: the proof

### Task 10: The sweeps and the count (spec 9.2, 9.3, 9.6)

**A red here stops the line.** The scripts stand outside the repository (`id3spec/scripts/`), and they ran for the spec with the hashes of its section 14.

- [ ] **Step 1: One tree.** The scripts read the trial. So the trial gets the patches of the keyword and of an action with no team, and each line that the build changed, and then `silly_kicks/` of both is compared, line ends apart. Expected: no difference.
- [ ] **Step 2: The sweeps,** on both pandas, against the answers of 4.169.0:

| Script | Bar |
|---|---|
| `sweeps.sh <name> <pandas>` (`37392089c32c5b4d`) runs the four sweeps in eight parts on the library of `TREE`. `sweeps_cmp.py` (`094969b5c80a9e3f`) reads the answers of that name and of the release alone, for the same pandas. It stops if a file is missing, or if a part ran on another library than the tree holds now | The counts of the next table. `out/sweeps_list_lock.json` (`618213506177bea9`) and `out/sweeps_list_pd3.json` (`5d3587cd52f25a5e`) name each case with another answer, with the kind of the answer on both sides and the hash of the new value. **A case that is not as in this list is a red** |
| `way_out3.py` | 779 cases, 588 tables, 2 refused (risk 4) |

| Sweep | pandas 2: cases / equal / refused / other | pandas 3 | The other cases |
|---|---|---|---|
| the ids of a table (eq3) | 6,802 / 5,486 / 1,175 / 141 | 6,802 / 5,478 / 1,172 / 152 | 41 in the rows 6, 9, 10, 11, 13, 14, 15 and 16 of spec 4.2, and 100 in the rows 17, 18 and 19, each with a missing team. On pandas 3 row 6 has 12 more, and not its one of pandas 2: there 4.169.0 stops with a `TypeError` for a missing game |
| the ids as an argument (eq_args) | 546 / 497 / 14 / 35 | 546 / 481 / 14 / 51 | pandas 2: the rows 2, 2b, 7 and 9. Pandas 3: 31 more in row 6, and 15 fewer in row 2b: there 4.169.0 gave one match for all marks already |
| a category (eq_cat) | 675 / 671 / 0 / 4 | 675 / 675 / 0 / 0 | row 15. On pandas 3 4.169.0 gives the right answer already |
| the probe (p_focus) | 1,334 / 1,246 / 61 / 27 | 1,334 / 1,246 / 61 / 27 | another number of probabilities than actions in the six functions of the formula: 24 cases of `ValueError` (18 with too few: a value on 4.169.0; 6 with too many: `IndexError` or `IndexingError`); a missing column `team_id` in three `play_left_to_right` (`KeyError` for `AttributeError`). Each refused case is an own id column of numbers |

One answer for each mark of a missing id: 892 of 892 inputs on pandas 2, 892 of 892 on pandas 3.

These counts are from the last tree of the trial. The build runs the side of the new library again, on both pandas, after its last change of a line.

- [ ] **Step 3: The script of the count.** `count_events.py`, on the frame of `count_frames.py` of cycle 2 (`08a1ee2417d8abf2`), with its start script. `run --tree T --out O --workers W --cut K [--only k]` reads the typed tables of a match one time and makes frames and actions through the bridge. `compare --base O1 --new O2` gives sums alone, and for each package the seconds on both trees. It holds the four permitted differences of step 6 as code, and its exit code is 1 for any other one. A test table for each of the four, and one wrong cell beside each, show on the dry run that it sees both. A dry run on the four short matches of `tests/_typed_matches.py` comes first, on this PC.

| Calls | On which rows |
|---|---|
| the public functions of the fifteen packages that take a table (the two lists of spec 3.1), with a made xG, a made xT grid and the bundled models | the actions of a match |
| the functions that read several matches: `compute_duel_ratings`, `compute_team_kpis`, `compute_match_outcome`, `holdout_split`, `out_of_fold_xg`, `match_cv_splits`, `WinProbabilityModel.fit` on few rows | the actions of all matches of one provider in one table |
| the nine enrichers, `add_off_ball_runs`, `compute_shot_goalmouth`, `add_das`, their state functions with `das_xfns`, `run_tracking_features` | K actions of a match, evenly spaced, with all frames |
| the functions of `gkdv` and `restdefense` that `count_frames.py` calls | as there |

- [ ] **Step 4: The matches:** the 47 of `sample_items.txt` (`a57b3b140acd47d7`: 30 SkillCorner, 7 DFL, 10 Gradient Sports) and the 10 StatsBomb matches of `sample_events.json` (`a80552ee7e3b0442`). No other match. The 7 of DFL are the seven public IDSSE matches: their ids are those of `scripts/_corpus.py:54-60`. All folders are there (read on 2027-01-01).
- [ ] **Step 5: The word of the supervisor.** One match of each provider with `--only`, on both trees. The sample holds all seven public IDSSE matches; the supervisor knows it, so the first match of DFL needs no message before it. Then a message: the command, the matches, the time of a first match, the free memory and disk. **The full count waits for the answer.** The owner's yes covers one run, with its copy of the two trees over `ssh` into the new folder `~/sk-extra/idform3/`. No push, no download, no call to a service. The interpreter is the one of the first builder with `-B`, at `nice -n 19`; no file goes into another folder.
- [ ] **Step 6: The count.** Bars, written before the run:
  - 0 refusals of a table of the bridge;
  - 0 different values but for four rows of spec 4, all expected at Gradient Sports alone. For each one the cells that must differ come from the input, and the compare asks for exactly these cells, no more and no fewer:

    | Row | The cells that differ | Every other cell is equal |
    |---|---|---|
    | 17, the VAEP values | a value on 4.169.0 and none after: the action with no team and the one after it in its match. Not where the action before is a goal or an own goal (the first action of a match is its own action before). In `vaep.formula` also not after a gap of more than 10 seconds, and not the offensive value of a corner or a penalty | yes |
    | 18, a yellow card of a known player with no team | the whole call is a `KeyError` on 4.169.0 and an answer after. Each other match has the same answer. The count gives the matches | yes |
    | 19, `das_opponent` (also `_a0` to `_a2`) | a value on 4.169.0 and none after, where the action of that place has no team | yes |
    | 2, the duel ratings | both trees also rate a copy in which each match id has zeros in front up to one length. On it the order of the text is the order of the numbers. The ratings after, on the plain table, equal those of 4.169.0 on the copy | both trees agree on the copy |

    The 10 ids of Gradient Sports have 4 and 5 digits. The ids of each other provider have one length, so there the ratings are equal on the plain table too. The count gives the number of cells for each row. A row with none is named in the report;
  - each call gives a value for at least one match of each provider that can feed it. A call with no value at all is no proof, and the supervisor hears it.

  With no bar: the time of a match on both trees, by package.
- [ ] **Step 7:** The answers hold rows of licensed matches. They stay in `~/sk-extra/idform3/`, and sums alone leave the machine. Their delete is a question to the owner after the release. If a file of `silly_kicks/` changes after the count, the supervisor hears it before the commit gate, with what the change can move.

### Task 11: The guards, the reviews and the CI (spec 10, steps 5 to 9)

- [ ] **Step 1: The other branch.** If `feat/coordination-pipeline` merged first, this cycle makes the join: a fetch is a question to the owner; the whole change stands in one patch file with its hash before the base moves; the three pins are counted again; `tests/id_gate/test_row_labels.py` and `tests/test_typed_ids.py` run again. No stash. A reset or a checkout of a file needs the supervisor's word.
- [ ] **Step 2: The number of the release.** A minor number and the next free `PR-S`. It goes into `silly_kicks/_version.py`, the CHANGELOG, `TODO.md`, and `uv.lock` by its tool. The title is `feat!`.
- [ ] **Step 3:** The lint trio at CI scope. The lines by group with `git diff --numstat` against `main`, beside the stops.
- [ ] **Step 4:** The guards of the repository, once, by path, on both pandas (`build_guards.sh`, `10ab6813ca7af46c`; its list comes from the command in `docs/context/ci.md`).
- [ ] **Step 5: Owner's gate: the first full CI run.** One question names the commit on a throwaway branch, its push and the draft pull request. It is asked beside round 1 of the reviews. A failed test or check stops the line. A failure of a runner with no test result may start again one time, and it is reported.
- [ ] **Step 6: The reviews of A, B and the supervisor,** beside that run. Each reads a frozen diff with its hash. One answers file for each reviewer. A disagreement of A and B goes to the owner.
- [ ] **Step 7: The times file.** The times of the first full run make `.test_durations` new. Before that run the share of known times in each directory is counted; the bar is one half.
- [ ] **Step 8: `/final-review` with its five audits on the change, and `/c4`,** each with a written record that the supervisor reads. They come before the last full CI run. In `docs/c4/architecture.dsl` the lines 177, 181, 183, 186, 194 and 197 lose "canonical id helpers", and the page is made again. A finding in the change is repaired. A finding in older code goes on a list for the owner, and nothing is built for it.
- [ ] **Step 9: Owner's gate: the last full CI run,** on the tree after the last change. The commit never holds a tree that had no full CI run.

## Phase C: the release

### Task 12: The gates (spec 10, steps 10 to 13)

- [ ] **Step 1: Owner's gate: the commit** of the tree that the CI ran on. The question names the lines by group, that the spec and this plan are in it, and that the spec differs from the approved text in the places of "Corrections of the approved spec", and that the six files of end-to-end tests of Task 8 did not run.
- [ ] **Step 2: Owner's gate: the push and the pull request** to `main`.
- [ ] **Step 3: Owner's gate: the merge,** when the CI is green. The draft closes, and the throwaway branch goes with its own word.
- [ ] **Step 4: Owner's gate: the tag,** and with it the release on PyPI, after a green CI of `main`.
- [ ] **Step 5: Owner's gate: the delete** of the answers of the count on the DGX. Then the memory records. The notice to the lakehouse holds the table of spec 4.4, and first the two training scripts that stop at their next run.

An answer is used up by its act.

## Self-check of this plan against the spec

| Spec | Task |
|---|---|
| 1, 2.2 | 1 to 9 |
| 2.3 | Global Constraints; 9 steps 1 and 7 name the later cycle |
| 3.1 | 2 (the category rule), 3, 4, 7; the two lists: 1, 8 |
| 3.2 | 3 (the labels of VAEP), 4, 7 |
| 3.3 | 4 (the rule), 5 (the keyword) |
| 3.4 | 3 (the formula, `player_possession_time`), 6 |
| 3.5 | 7 |
| 4.1, 4.2, and the corrections | 0 step 4; 1 for the tests, 2 to 7 for the code, 9 step 8 for the words |
| The answer `No team` | 3 step 6, 4 step 4, 6 step 3, 9 steps 3 and 8 |
| 4.3 | 9 step 8 |
| 4.4 | 9 step 5, 12 step 5 |
| 5 | no fit and no staging: Global Constraints |
| 6 | the marks **[point N]**; the release: 11 step 2, 12 step 4 |
| 7 | 1, 7 step 4, 8 |
| 8 | Global Constraints, 11 step 1 |
| 9.1, 9.4, 9.5 | 1; the tables of 3 and 4; "The rule for the test data" |
| 9.2, 9.3, 9.6 | 10 |
| 9.7 | Global Constraints; 11 steps 5 and 9 |
| 10 | 0, 11, 12 |
| 11 | "The sizes", 9, 11 steps 3, 7 and 8 |
| 12 | 9 step 8 (risk 1), 1 and 8 (risk 2), 7 step 5 (risk 3), 10 step 2 (risk 4) |
