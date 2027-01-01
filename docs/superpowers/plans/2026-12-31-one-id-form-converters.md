# One id form, cycle 2: the converters and the packages that read frames: implementation plan

> **For the builder:** execute this plan with `superpowers:executing-plans`, in one session. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Each converter, each reader of `providers/` and each frame builder gives one text form of an id, and the seven packages that read frames read that form alone.

**Architecture:** `silly_kicks/typed_ids.py` holds the adapter, the check and one helper for keys. A converter or a reader is an edge: it calls the adapter at its head. A function of a strict package calls the check at its head and works on the tables that the check gives back. The three declared schemas say `object` for an id.

**Tech Stack:** Python 3.10 to 3.12, pandas 2.3.3 and 3.1.2, numpy. The DGX for one count on the standing sample.

**Spec:** `docs/superpowers/specs/2026-12-30-one-id-form-converters-design.md` (round 7, `ab87f55ef8e731c2f4f5abbad61fa5b5811a6f201fab33bab67df729991a0fcb`). Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor.

**Status:** Round 2. The owner approved the spec and answered its points. Form A holds at each point, and no answer has a note:

| Point of spec 6 | The answer of the owner | Time (UTC) |
|---|---|---|
| the spec, with 4 and 5 | Yes, with the check in one place (Recommended) | 2026-12-31T10:49:55.245Z |
| 1 | It takes numbers and text, and always gives text (Recommended) | 2026-12-31T10:49:55.245Z |
| 2 | A missing player (Recommended) | 2026-12-31T10:49:55.245Z |
| 3 | A minor release with a notice of each changed behaviour (Recommended) | 2026-12-31T10:49:55.245Z |
| 6 | In this cycle (Recommended) | 2026-12-31T10:59:03.549Z |
| 7 | The right answer, and the row labels stay (Recommended) | 2026-12-31T10:59:03.549Z |

The mark **[point N]** shows which step rests on which answer.

**Words of this plan**

- "The one form", "the adapter", "the check", "strict", "an edge", "GS", "the seven packages" and "the trial" have the meaning of the spec.
- "The doubled-code cycle" is the cycle of the first builder (spec 8).
- "By path" means the named test files alone, through the runner of the build, on pandas 2.3.3 (`lock`) and on pandas 3.1.2 (`pd3`).
- **The runner:** `bash D:/Temp/sk-extra/id2spec/scripts/build_tests.sh <lock|pd3> <tag> <test files>` (`356d9094861cb6da`). It runs the files in the clone with `-m "not e2e and not slow"`, and each count of this plan has that selection. It refuses a call with no test file, and a directory. The scripts of Task 9 run through `run.sh` (`df3e536811690077`).
- **The build of Tasks 1 to 7 is the trial, as patches on the new `main`.** The builder applies them in the order of the tasks. The tests go in first, and their red is seen. A line that differs from the patches is reported with its ground. So the sizes below are those of the build. Task 8 is new text, and its size is an estimate.
- The line numbers are those of `dd206275`. `main` at `cceb5d94` differs from it in `uv.lock` alone.

| Patch, in `D:\Temp\sk-extra\id2spec\plan\patches\` | Task | SHA-256 |
|---|---|---|
| `tests.patch` | 1 | `28e45fe45ee5ec4ae9267f966030ba0401249ab892b8f3c83be48177e9105533` |
| `lib_1.patch` | 2 | `3ecdcdfd0af0c80c49ab8a3ba375ced1c761ebb312bb22fa8b51822ae19c8198` |
| `lib_2.patch` | 3 | `088058c17f471df1d2e92159e657aee45f3305ebd627bfb8ed98f52179af88dc` |
| `lib_3.patch` | 4 | `2f7ce7fd71c2d74f1eb7d1fb073e9be2baaa12cd5f19639142373583a62eef5f` |
| `lib_4.patch` | 5 | `d206b57b9e35aa779197dc398174420efeba7cf0f478274f6cc5c37dfefa32b1` |
| `lib_5.patch` | 6 | `80598400ef556ddaadada1f6ab218c8de1fad1e155510a033ffeaa7fe3127ff0` |
| `readme.patch` | 7 | `00416d0697b25565e0503e15789afffc49fde3c4802b2093d11ffd403d2f648b` |
| `security.patch` | 7 | `db1249746016b4869015c7cd6f1898a94ef80da742bf86165c017cc7e210cc7b` |
| `scripts.patch` | 7 | `808aec5e4283bec95f290d76efe3397e7356789321fd743fbc0dda9adef4088b` |
| `lib_6.patch` | 7 **[point 6]** | `8c0c539fe2b716922fddfa15b964100e4eeea51bfba36218f65700ce407dd64c` |
| `tests_7.patch` | 6 **[point 7]** | `7fe36348c46ebd7dd5dadaa42295578fdcea38f6d67dca8c84c88f779a324d43` |
| `lib_7.patch` | 6 **[point 7]**, after `lib_5` | `2c11783711fe7195958b37dbf8377a512c886297cb83a4e27deacbdd9dd479d7` |

## Global Constraints

- One feature branch, `feat/one-id-form-2`, off `main`. No worktree. No second copy of the library for an item.
- **One commit for the cycle.** No `git commit`, push, pull request, merge, tag, upload, download, install or delete without the owner's own word in the builder's session, asked as a dialog. A message of a peer is never that word. The supervisor reads the text of each question and its hash first.
- **A red stops the line and goes to the supervisor before a fix.** That holds for a red with no known cause, for a failed gate, and for each red in Tasks 9 to 12. A red that a step names as expected is no stop.
- **Local test runs name the changed and the new test files alone, by path** (spec 9). The full CI of Task 11 is the gate for each other file. Never the full suite and never a test directory, on any machine. One run at a time, each below 10 minutes. A run that passes 10 minutes stops and goes to the supervisor.
- These changed files run in the CI alone: `positioning/test_probe.py`, `causal/test_opportunities_perf.py`, `positioning/test_positioning_perf_budget.py`. Of `id_gate/test_id_gate.py`, `test_key_spelling_gate.py` and `test_missing_value_gate.py` the cases of the changed functions run here by name (`p_named.sh`, `p_named2.sh`), and the CI runs the files whole.
- **No test process has a token in its environment.** Both runners take out `PINING_FOR_THE_DATA_TOKEN`, `PINING_FOR_THE_DATA_LIST_TOKEN`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and each other name of that form, and they set `HF_HUB_OFFLINE=1`. `count_run.sh` does the same on the DGX.
- The lint trio at CI scope with the real exit codes: `ruff check`, `ruff format --check`, `pyright`. Name the files in the command, never in a shell variable.
- In a strict package, `==`, `!=` and `isin` on a Series are the compares of an id. A compare of two single ids reads a missing one first. A key of a set or of a dictionary comes from `row_keys`. Not permitted: `.eq` and `.ne` between two Series, a compare of two numpy arrays, `is None` on an id.
- A function that builds a table from rows gives it through `to_typed_ids`.
- No model is fit. No data is staged. No stored file of the staged sets changes. The input contract of each model stays.
- The scope is that of spec 2.2. What spec 2.3 names stays as it is, and its cycle owns it.
- `AGENTS.md` holds at most 28,228 bytes (with LF), and a bullet at most 600 characters.
- STE prose. Committed text says "the owner". No message id, no finding id and no section of the spec goes into the library, the tests or the docs. The committed text of this plan and of the spec holds no message id and no finding id.
- No value of a single corner of 2025/26 goes into a message, a report or a committed file. Sums alone leave the DGX.

## Review Focus

The spec implies these inputs and names no test for them. The most likely comes first. Each has its test in the task that owns the code.

1. **A caller reads a stored table, and its ids are numbers again** (a CSV file). A strict package refuses it, and the error names the adapter. A converter takes it. Task 2: `test_typed_ids.py::test_a_number_is_refused_in_each_id_column_and_in_a_list_of_ids`.
2. **Two matches joined with no new row labels** (a plain `pd.concat`). No id moves to another row. Task 2: `test_typed_ids.py::test_a_row_label_that_stands_two_times_moves_no_id`, for the adapter, the check and `row_keys`. **[point 7]** The values are those of a table with a label for each row, and the labels of the caller stay. Task 6: `id_gate/test_row_labels.py`, for each call of a strict package.
3. **Ids that a Parquet file gives as text of `pyarrow`, or as a category.** The actions are the same. Task 3: `test_bridge_actions.py::test_ids_of_a_stored_dtype_give_the_same_actions`, for seven converters.
4. **A category that names an id with no row** (one match cut out of a table). No row and no period comes for that id. Task 6: `coordination/test_windows.py::test_period_windows_ignore_an_unused_categorical_id`. The other calls give the answer of 4.167.0 (`p_focus.py`, 65 tables on both pandas).
5. **A keeper that the caller names in another spelling, and an event with no player.** The keeper is found, and nobody else becomes one. Task 3: the two tests of `spadl/test_sportec.py` and `spadl/test_metrica.py` in the table of Task 1.

## The files

| Files | What changes | Task |
|---|---|---|
| `silly_kicks/typed_ids.py` | `to_typed_id`, `row_keys`, three endings; the check gives the tables back **[point 4]** | 2 |
| `silly_kicks/corners/`, six files | the tables come back from the check, in ten lines **[point 4]** | 2 |
| `silly_kicks/spadl/`, 13 files; `silly_kicks/atomic/spadl/` `base.py`, `schema.py` | text at the head of each converter; the schemas; the player `0` of Wyscout **[points 1, 2]** | 3 |
| `silly_kicks/bridge.py` | the step from text to number and back goes; `on_pitch_view` calls the check **[points 1, 4]** | 3 |
| `silly_kicks/tracking/` `schema.py`, `_snapshot.py`, `gradientsports.py`, `kloppy.py` | text ids in the frames | 4 |
| `silly_kicks/providers/`, seven files | text ids from the keeper readers and the option reader | 5 |
| the seven packages, 37 files | the check at the head, plain compares, keys from `row_keys` **[point 4]** | 6 |
| six of them: `gkdv` and `restdefense` `_probe.py`, `gkdv/_engine.py`, `restdefense/_counterfactual.py`, `positioning` `_objectives.py` and `_optimizer.py` | a row is taken by its place, and the caller's row labels stay **[point 7]** | 6 |
| `silly_kicks/tracking/utils.py:588` | one line for one line **[point 6]** | 7 |
| `README.md`, `SECURITY.md`, `scripts/validate_xs_probe.py`, `scripts/regenerate_gs_et_native_gk.py` | spec 3.8 and 5 | 7 |
| 119 files under `tests/` | text ids in the made tables, the new tests, the gate | 1 |
| ADR-155 and the docs of Task 8 | | 8 |

**The files that the doubled-code cycle changes too** (spec 8): `corners/_encode.py`, `_identify.py`, `_routines.py`; `tests/id_gate/_inputs.py`, `test_id_gate.py`, `test_key_spelling_gate.py`, `test_missing_value_gate.py`; `tests/invariants/link_population_registry.py`, `test_action_with_no_time.py`; `tests/test_scale_guards.py`; `SECURITY.md`; `_version.py`, `uv.lock`, `CHANGELOG.md`, `TODO.md`, `AGENTS.md` and some context files. The cycle that merges second makes the join (Task 11).

## The sizes

Net lines by group. **Above a stop the build stops, and a question goes to the owner [point 5].**

| Group | In / out | Net | Stop |
|---|---:|---:|---:|
| Library, without `_version.py` | 824 / 1218 | -394 | -355 |
| Tests | 1365 / 1249 | +116 | +120 |
| Scripts | 4 / 2 (estimate) | +2 | +10 |
| Docs, without the spec and this plan | 181 / 83 (estimate; `README.md` and `SECURITY.md` 51 / 24 measured) | +98 | +140 |
| Point 7 **[point 7]**: its lines in the library; its test file. They stand beside the two sums above and the stop of the tests | 27 / 18; 143 / 0 | +9; +143 | the stop of the tests goes up by the lines of the test file |
| The spec and this plan | 1,157 / 0 | | +1,300 |

**One difference to the numbers of the spec.** The spec says 36 files in the seven packages, and 820 lines in and 1,214 out for the library. Here it is 37 files, 824 in and 1,218 out, and the net is the same. The cause: four comments would be false after this cycle, because they name `id_compat` or the tolerance of ADR-019 (`restdefense/_counterfactual.py:10`, `restdefense/_probe.py:13`, `coordination/_columns.py:5`, `gkdv/_probe.py:70`). `lib_5.patch` changes them. No line of code differs: the syntax trees without docstrings are equal (`p_texts.py`). The spec does not change.

No check is cut and no two checks are merged to hold a stop.

## The test files that a task runs

A state is the library with the parts that are built so far, and with all changed tests. The counts come from pandas 2.3.3: the named files on the released library, and then on each state. Rows 1 and 5 were run on one real tree that took the patches in the order of this plan (`rehearse.sh`). Rows 2 to 4 were run with the parts of the state (`p_state.py`). Round 1 gave row 1 as 23 passed and 3 failed. That was a run of `p_state.py`, which loads the modules of the state while guard 2 reads the source files of the release, so guard 2 was red there and is green on a real tree. Row 6 is the finished trial. In the fourth column the test of the README reads the new README.

| State | Task | Files | On the released library | On this state |
|---|---|---|---|---|
| 1 | 2 | `tests/test_typed_ids.py` (1 file) | 1 file with no import | 24 passed, 2 failed |
| 2 | 3 | `tests/atomic/`, `tests/spadl/`; `test_bridge_actions.py`, `test_bridge_on_pitch_view.py`, `test_numeric_text_sites.py`, `test_visible_area_game_split.py` (16 files) | 709 passed, 74 failed; 1 file with no import | 859 passed |
| 3 | 4 | `tests/tracking/`; `test_tracking_schema.py`, `test_frame_convention.py`, `sb360/test_fixture.py` (11 files) | 164 passed, 10 failed | 174 passed |
| 4 | 5 | `tests/providers/` (4 files) | 15 passed, 9 failed | 24 passed |
| 5 | 6 | the other changed test files, one time each (64 files) | 990 passed, 16 failed, 1 skipped; 1 file with no import | 1226 passed, 1 skipped |
| 6 | 7 | `tests/test_readme_examples.py` (1 file) | 3 passed, 1 failed | 4 passed |

**The two that fail in state 1 are red until Task 6 is done,** and that is no stop: `test_each_id_name_of_a_strict_package_is_read_or_is_no_id_of_a_caller` and `test_each_function_of_a_strict_package_that_a_caller_reaches_calls_the_check`. They read the seven packages. Guard 2 (`test_no_call_of_the_check_drops_the_tables_that_come_back`) is green from Task 2 on, because no other package has a call of the check yet.

## The planted faults

Each fault goes into the library, the named test runs, and the file goes back (`p_plant.py`, pandas 2.3.3). All 20 were red in the trial, and the build plants them again. Nine of them are for point 7 **[point 7]**: six lose the labels of the caller, one gives a caller's objective new labels, and two break the list of the read functions.

| Task | Fault | Test | With the fault |
|---|---|---|---|
| 2 | the check gives the caller's own tables back | `tests/test_typed_ids.py::test_the_check_gives_the_tables_back_with_one_mark_and_with_numbers` | 1 failed |
| 2 | a call in `corners` drops its tables | `tests/test_typed_ids.py::test_no_call_of_the_check_drops_the_tables_that_come_back` | 1 failed |
| 3 | the keeper set of Metrica keeps `None` | `tests/spadl/test_metrica.py::test_an_event_with_no_player_is_no_act_of_a_keeper` | 1 failed, 4 passed |
| 3 | the keeper set of Sportec keeps `None` | `tests/spadl/test_sportec.py::test_an_event_with_no_player_is_no_act_of_a_keeper` | 5 failed |
| 3 | no adapter in `_finalize_output` | `tests/test_bridge_actions.py::test_gradientsports_actions_equal_the_converter_on_the_providers_own_file` | 1 failed |
| 3 | the player `0` of Wyscout stays | `tests/spadl/test_wyscout.py::test_the_player_zero_is_a_missing_player` | 3 failed, 1 passed |
| 4 | no adapter for the snapshot | `tests/tracking/test_snapshot_id_dtype_across_pandas.py::test_an_id_is_text_on_each_pandas` | 1 failed |
| 6 | no check in `join_layer2_confounders` | `tests/causal/test_confounders.py::test_the_join_refuses_a_table_with_number_ids` | 3 failed |
| 6 | no check in `join_layer2_confounders` | `tests/test_typed_ids.py::test_each_function_of_a_strict_package_that_a_caller_reaches_calls_the_check` | 1 failed |
| 6 | `summarize_rest_defense` gives its table with no adapter | `tests/restdefense/test_compute.py::test_a_summary_with_no_id_in_a_column_is_in_the_one_id_form` | 2 failed |
| 6 | a missing home team of another mark than `None` gives a score | `tests/causal/test_opportunities.py::test_score_differential_populated` | 1 failed |
| 6 | the dose of `gkdv` loses the labels of the caller | `tests/id_gate/test_row_labels.py -k "gkdv._probe.impose_defending_keeper_dose"` | 1 failed |
| 6 | the controls of `gkdv` lose them | `tests/id_gate/test_row_labels.py -k "gkdv._probe.paired_vector_controls"` | 1 failed |
| 6 | `build_ghost_frames` loses them | `tests/id_gate/test_row_labels.py -k "gkdv._engine.build_ghost_frames"` | 1 failed |
| 6 | the dose of `restdefense` loses them | `tests/id_gate/test_row_labels.py -k "restdefense._probe.impose_rearguard_dose"` | 1 failed |
| 6 | the controls of `restdefense` lose them | `tests/id_gate/test_row_labels.py -k "restdefense._probe.paired_vector_controls"` | 1 failed |
| 6 | `build_restdefense_ghost_frames` loses them | `tests/id_gate/test_row_labels.py -k "restdefense._counterfactual.build_restdefense_ghost_frames"` | 1 failed |
| 6 | the search gives an objective of the caller new labels | `tests/id_gate/test_row_labels.py -k "get_its_labels"` | 2 failed |
| 6 | a function that a caller reaches has no call and was not read | `tests/id_gate/test_row_labels.py -k "summarize_gk_decision or was_read"` | 1 failed, 1 passed |
| 6 | a function with a call stands on the list too | `tests/id_gate/test_row_labels.py -k "was_read"` | 1 failed |

## Phase A: the code

### Task 0: The start

- [ ] **Step 1: Owner's gate: the build.** One question asks for the build after this plan. It names the plan with its hash, the lines by group with their stops, and the new branch `feat/one-id-form-2` off `main`. If `main` moved, the same question names the fetch and the fast-forward. If the fast-forward does not apply clean, stop: no stash, no reset, no checkout of a file.
- [ ] **Step 2: Read the diff from `dd206275` to `main`.** Expected: `uv.lock` alone. If the doubled-code cycle merged first, the join of Task 11 step 1 is done here, on the patches, before the first change. If it merges later, the rule of that step holds. Each other file goes to the supervisor.
- [ ] **Step 3: `git apply --check`** for each patch of the table above. `lib_7.patch` starts from the files that `lib_5.patch` makes, so these two go into one check: `cat lib_5.patch lib_7.patch | git apply --check -`. Expected: no output. A patch that does not apply goes to the supervisor.
- [ ] **Step 4: The answers of the release.** The proof scripts of Task 9 run on the clean base with `base`, on both pandas. Their counts must be those of the spec: 24 tables of the bridge and the converters, 97 tables of the seven packages.
- [ ] **Step 5:** Make the branch (the yes of step 1). Copy the spec and this plan to `docs/superpowers/specs/` and `docs/superpowers/plans/`. One line of the committed spec differs from the approved file: its status says "Approved by the owner on 2026-12-31" and gives the hash of the approved file. The record holds both hashes of each.

### Task 1: The tests go in, and they are red

**Files:** each file of `tests.patch`.

**Interfaces:** Consumes the names that Tasks 2 to 7 produce. Produces, in `tests/id_gate/_population.py`:

```python
STRICT_PACKAGES: tuple[str, ...]  # corners and the seven packages
STRICT_FUNCTIONS = ("silly_kicks.bridge.on_pitch_view",)  # a strict function of another package
def is_strict(key: str) -> bool: ...
```

The new tests, each with the point that it holds. 43 new test functions come, and this table holds 32 of them. The other 11 take the place of a test that goes (Task 6), or are named in "Review Focus".

| Test | It holds |
|---|---|
| `test_bridge_actions.py::test_a_missing_id_of_an_event_has_one_answer_for_each_mark` | seven converters, a missing player and a missing team, in one event and in all, five marks **[point 1]** |
| `test_bridge_actions.py::test_ids_of_a_stored_dtype_give_the_same_actions` | seven converters, each id column as a category and as text of `pyarrow` |
| `spadl/test_wyscout.py::test_the_player_zero_is_a_missing_player` | the player `0` of the provider **[point 2]** |
| `causal/test_opportunities.py::test_score_differential_populated` (one more assertion) | a home team that is missing with another mark than `None` gives no score |
| `spadl/test_wyscout.py::test_a_touch_is_a_pass_if_the_next_player_is_another_one` | two touches in a row: one player, two players, no player **[point 2]** |
| `spadl/test_sportec.py`, `test_metrica.py`: `test_a_keeper_is_found_in_each_spelling_of_the_id`, `test_an_event_with_no_player_is_no_act_of_a_keeper` | the keepers that a caller names |
| `spadl/test_gradientsports.py::test_a_team_and_a_player_are_text`, `atomic/test_atomic_spadl.py::test_an_atomic_id_is_text`, `tracking/test_snapshot_id_dtype_across_pandas.py::test_an_id_is_text_on_each_pandas`, `test_tracking_schema.py::test_kloppy_frames_have_the_one_schema` | the schemas |
| `test_bridge_on_pitch_view.py::test_the_view_refuses_a_number_as_an_id` | the view of the bridge |
| `test_typed_ids.py::test_the_check_gives_the_tables_back_with_one_mark_and_with_numbers` | the check **[point 4]** |
| `test_typed_ids.py::test_each_function_of_a_strict_package_that_a_caller_reaches_calls_the_check` | guard 1 |
| `test_typed_ids.py::test_no_call_of_the_check_drops_the_tables_that_come_back` | guard 2 **[point 4]** |
| `causal/test_confounders.py::test_the_join_refuses_a_table_with_number_ids`, `restdefense/test_arms.py::test_an_arm_and_the_merge_refuse_number_ids`, `gk_decision/test_compute.py::test_a_keeper_that_is_a_number_is_refused` | a refusal where the gate has no input builder |
| `test_a_table_with_no_id_in_a_column_is_in_the_one_id_form` in `gk_decision` and `territorial_defense` `test_compute.py`; `test_a_summary_with_no_id_in_a_column_is_in_the_one_id_form` in `positioning` and `restdefense` `test_compute.py` | the way out: the check takes each table that a package gives |
| `id_gate/test_key_spelling_gate.py::test_each_tolerant_function_reads_a_number_id_in_each_table` | each function that takes each spelling gets a number id in each of its tables. `TEXT_ALONE` names the seven that do not, each with its ground. The list can only get shorter |
| `test_readme_examples.py::test_an_example_runs_from_its_first_line`, `::test_one_example_shows_tracking_data` | each example of the README runs from its first line **[point 6]**, and one reads tracking data |
| `spadl/test_sportec.py::test_a_foul_and_a_card_that_name_no_player_are_no_pair` | a missing player pairs with nobody |
| `providers/sportec/test_appearances.py::test_number_ids_in_the_events_are_the_text_ids_of_the_match_info` | the keeper reader compares both sides as text |
| `test_typed_ids.py::test_one_missing_id_is_none_for_each_mark` | `to_typed_id`, for each mark of a missing id |
| `id_gate/test_row_labels.py`, three tests: `test_a_row_label_that_stands_two_times_names_no_other_row`, `test_an_objective_and_a_constraint_of_the_caller_get_its_labels`, `test_each_function_that_a_caller_reaches_has_a_call_here_or_was_read` | the row labels **[point 7]**. They come in Task 6 |

- [ ] **Step 1:** Apply `tests.patch`.
- [ ] **Step 2:** Run by path, in groups, the files of "The test files that a task runs". Expected, on the released library: 110 tests fail and 1881 pass in 97 files, and three files do not import (`test_typed_ids.py`, `test_bridge_actions.py`, `invariants/test_action_with_no_time.py`). 33 of the files have a red. Each red has one of these causes: the import of a name that Task 2 makes; a number id where the test asks for text (a false assertion, a row or a key that is not found, or the check of the release that refuses a table of a package); no `TypeError` where the test asks for one; another answer in a row of the tables of spec 4; an example of the README. **One count differs in the build:** the trial had the new README already. With the old one, `test_readme_examples.py` has 4 failed and 1 passed, three of them with a `NameError`, and not 1 failed and 3 passed.
- [ ] **Step 3: Search for a negative assertion with a number id.** `git grep -nE "(assert|not) .*\b[0-9]+ not in|!= ?[0-9]+\b|isin\(\[[0-9]" -- <each changed test file>`. A line that compares an id with a number passes for no reason once the ids are text. The trial changed each one that it found. A new one goes to text.

### Task 2: The check, the adapter for one id, and `corners` (spec 3.6, 3.7; point 4)

**Files:** Modify `silly_kicks/typed_ids.py`, `silly_kicks/corners/` `_effectiveness.py`, `_encode.py`, `_identify.py`, `_keeper.py`, `_routines.py`, `_windows.py`.

**Interfaces:** Produces:

```python
__all__ = ["TEXT_ID_ENDINGS", "require_typed_ids", "to_typed_id", "to_typed_ids"]
TEXT_ID_ENDINGS = ("game_id", "team_id", "player_id", "original_event_id", "possessor_id", "keeper_id", "possessing_team")
NUMBER_IDS = ("action_id", "frame_id", "period_id")
def to_typed_id(value: Any) -> str | None: ...
def row_keys(table: pd.DataFrame, columns: Sequence[str]) -> list[tuple]: ...
def require_typed_ids(where: str, /, *tables: pd.DataFrame | None, **ids: Any): ...
# no table: None. One table: the table. More: a tuple in the order of the call. Four overloads carry the types.
```

- [ ] **Step 1:** Apply `lib_1.patch`. What it decides:
  - the check writes `nan`, one object, for each missing id of an `object` column, and numbers for numeric text in a column of `NUMBER_IDS`. A table with nothing to change comes back as itself, and the caller's table never changes;
  - `to_typed_id` gives `None` for `None`, `nan`, `pd.NA`, `NaT` and a `Decimal` NaN;
  - `to_typed_ids` reads each id one time (`pd.factorize`).
- [ ] **Step 2:** Run by path the files of row 1 of the states table. Expected: the counts of that row.
- [ ] **Step 3: Planted faults,** each taken out again: the check gives the caller's own table back (red: `test_the_check_gives_the_tables_back_with_one_mark_and_with_numbers`); a call of `corners` drops its tables (red: guard 2).

### Task 3: The action converters, the schemas and the bridge (spec 3.1 to 3.3; points 1 and 2)

**Files:** Modify the 13 files of `silly_kicks/spadl/`, the two of `silly_kicks/atomic/spadl/`, and `silly_kicks/bridge.py`.

**Interfaces:** Consumes `to_typed_ids`, `to_typed_id`, `require_typed_ids`. Produces: `home_team_id: int | str`, `goalkeeper_ids: Iterable[int | str] | None` in the converters of Opta, StatsBomb and Wyscout; `KLOPPY_SPADL_COLUMNS is SPADL_COLUMNS`; each id column of a converter as text in an `object` column.

- [ ] **Step 1:** Apply `lib_2.patch`. What it decides:
  - `spadl.utils._finalize_output` calls the adapter, so no converter can give another form;
  - Wyscout: the player `"0"` is missing, and two touches with no player are one touch of one player **[point 2]**;
  - Metrica and Sportec: a missing player pairs with nobody and is no keeper;
  - the bridge loses `_with_typed_ids`, `_typed_id_map`, the two maps of the kinds and the list of nullable ids, and two errors go with them.
- [ ] **Step 2:** Run by path the files of row 2. Expected: the counts of that row.
- [ ] **Step 3: Planted faults:** the adapter goes out of `_finalize_output` (red: `test_gradientsports_actions_equal_the_converter_on_the_providers_own_file`); the line for the player `"0"` goes (red: `test_the_player_zero_is_a_missing_player`); the keeper set keeps `None` (red: `test_an_event_with_no_player_is_no_act_of_a_keeper`).

### Task 4: The frames (spec 3.1, 3.4)

**Files:** Modify `silly_kicks/tracking/` `schema.py`, `_snapshot.py`, `gradientsports.py`, `kloppy.py`.

**Interfaces:** Produces `TRACKING_FRAMES_COLUMNS` with `object` for the game and the player and `category` for the team; `KLOPPY_TRACKING_FRAMES_COLUMNS is TRACKING_FRAMES_COLUMNS`; `ResolutionReport.unmatched_jerseys` as pairs of two texts.

- [ ] **Step 1:** Apply `lib_3.patch`. `snapshot_to_tracking_frames` gives its two tables to the adapter before the ball row joins, because the ball row makes a float of a whole number. `_cast_to_declared_schema` goes.
- [ ] **Step 2:** Run by path the files of row 3. Expected: the counts of that row.
- [ ] **Step 3: Planted fault,** taken out again: no adapter for the snapshot (red: `test_an_id_is_text_on_each_pandas`).

### Task 5: The readers of `providers/` (spec 3.5)

**Files:** Modify `silly_kicks/providers/`: `gradientsports/__init__.py`, `gradientsports/appearances.py`, `skillcorner/appearances.py`, `skillcorner/gi.py`, `sportec/appearances.py`, `sportec/parse.py`, `statsbomb/appearances.py`.

**Interfaces:** Produces text in each id column of the keeper readers and of `parse_passing_options`.

- [ ] **Step 1:** Apply `lib_4.patch`. The two readers of Sportec read both sides of a compare through `to_typed_id`.
- [ ] **Step 2:** Run by path the files of row 4. Expected: the counts of that row.

### Task 6: The seven packages (spec 3.6, 4.2, 7; point 4)

**Files:** Modify the 37 files of `causal`, `coordination`, `gk_decision`, `gkdv`, `positioning`, `restdefense` and `territorial_defense`.

**Interfaces:** Consumes `require_typed_ids`, `row_keys`, `to_typed_ids`. Each function that a caller reaches keeps its signature.

- [ ] **Step 1:** Apply `lib_5.patch`. It has 41 calls of the check in the seven packages. `summarize_rest_defense`, `summarize_positioning_gap`, `compute_gk_decision_value`, `summarize_gk_decision` and `compute_territorial_defense` give their tables through the adapter.
- [ ] **Step 2:** Run by path the files of row 5. Expected: 1226 passed, 1 skipped. The three files of the id gate run by named cases beside them (step 3). `tests/test_readme_examples.py` waits for Task 7: with the old README it has 4 failed and 1 passed, and that is no stop.
- [ ] **Step 3: The id gate.** `still_red.txt` has 47 rows and its ceiling is 47. The counts of the two spelling gates, counted from their inputs with no run (`p_gate_counts.py`, both pandas): `test_missing_value_gate.py` 946 cases and 14 entries with none, as before; `test_key_spelling_gate.py` 640 cases and 17 entries with none, from 659 and 15. **Before a new count is pinned, compare the cases by function on both trees** (`p_case_move.py`): each case that goes has a function that refuses a number now, or a test that holds its point (spec 7). A count alone does not show a lost case.
- [ ] **Step 4 [point 7]: The row labels.** The test takes its functions from `reached_functions()` of `tests/test_typed_ids.py`, which guard 1 reads too. A function has a call with doubled labels, or stands on the list `READ`. Apply `tests_7.patch`, and run `id_gate/test_row_labels.py` by path. Expected with the runner of the build: 14 failed, 17 passed and 1 deselected. The red ones are 13 of the fourteen functions that 4.2 of the spec names (twelve that a caller reaches, and two probes of `restdefense` that tests alone call), and the test of the labels that an objective and a constraint of the caller get. The fourteenth is `compute_positioning_gap`. It has the marker `slow`, so the runner leaves it out, and the CI runs it. With the marker it is red too (15 and 17, measured for the spec). Then apply `lib_7.patch`. It takes a row by its place, and each output that carries the caller's labels keeps them. Run the file again. Expected: 31 passed and 1 deselected. Then run the changed files of the three packages. Expected: no red.
- [ ] **Step 5: Planted faults:** the check goes out of `join_layer2_confounders` (red: guard 1 and its own refusal test); `summarize_rest_defense` gives its table with no adapter (red: `test_a_summary_with_no_id_in_a_column_is_in_the_one_id_form`); a missing home team gives a score (red: `test_score_differential_populated`); **[point 7]** the nine of the table above.

**The tests that go.** The trial takes 31 test functions out. Each asks for the old tolerance.

| Test that goes | What holds its point after |
|---|---|
| `atomic/test_atomic_spadl.py::test_an_atomic_id_keeps_its_input_dtype` | `test_an_atomic_id_is_text`, same file |
| `causal/test_confounders.py::test_defending_team_is_resolved_dtype_safely` | `test_defending_team_is_the_team_without_the_ball`, `test_the_join_refuses_a_table_with_number_ids`, same file |
| `coordination/test_compute.py::test_attacking_defending_maps_a_drifted_window_id_to_the_frame_team_objects` | `test_attacking_defending_gives_the_attacker_first`, same file |
| `coordination/test_compute.py::test_cross_variable_binding_survives_attacking_team_id_dtype_drift` | `test_cross_variable_binding_gives_the_frame_team_ids`, same file |
| `coordination/test_id_dtype_invariance.py::test_metric_columns_and_keys_invariant_to_id_dtype` | `test_metric_columns_and_keys_are_the_same_for_a_category`, same file |
| `coordination/test_windows.py::test_links_override_action_times_across_id_dtypes` | `test_links_with_action_and_frame_ids_as_text_override_action_times`, same file |
| `gk_decision/test_compute.py::test_keeper_id_dtype_invariance_and_nan_safety` | `test_a_decision_with_no_keeper_is_scored`, `test_a_keeper_that_is_a_number_is_refused`, same file |
| `gkdv/test_engine.py::test_a_carrier_key_spelled_as_text_names_the_same_frame` | `test_a_carrier_number_spelled_as_text_names_the_same_frame`, same file |
| `restdefense/test_counterfactual.py::test_a_carrier_key_in_another_spelling_keeps_the_frames_key_dtypes` | `test_a_carrier_number_spelled_as_text_gives_the_same_ghost`, same file |
| `spadl/test_gradientsports.py::test_team_id_and_player_id_dtype_nullable_int64` | `test_a_team_and_a_player_are_text`, same file |
| `test_bridge_on_pitch_view.py::test_the_view_reads_any_id_form` | `test_the_view_refuses_a_number_as_an_id`, same file |
| `test_tracking_schema.py::test_kloppy_variant_overrides_game_and_player_id_to_object` | `test_kloppy_frames_have_the_one_schema`, same file |
| `test_typed_ids.py::test_each_id_name_of_a_strict_package_is_read_or_is_a_number` | `test_each_id_name_of_a_strict_package_is_read_or_is_no_id_of_a_caller`, same file |
| `tracking/test_snapshot_id_dtype_across_pandas.py`: `test_a_string_game_id_is_KEPT_not_cast_to_the_numeric_base`, `test_the_id_dtype_no_longer_depends_on_the_pandas_MAJOR` | `test_an_id_is_text_on_each_pandas`, same file |
| `coordination/test_compute.py::test_surrogate_draws_are_keyed_on_the_canonical_game_id`; both tests of `positioning/test_id_dtype.py` | the refusal: rule 5 of the id gate at `compute_team_coordination` and `compute_positioning_gap` |
| `gkdv/test_engine.py`: `test_dtype_mismatched_home_team_id_gives_IDENTICAL_output`, `test_object_boxed_carrier_team_id_still_resolves_the_defending_keeper` | the refusal: rule 5 at `build_ghost_frames`, and guard 1 |
| `causal/test_opportunities.py::test_int64_id_frames_resolve_carrier_and_gk_features` | the refusal: the gate of the single ids at `build_opportunities`, and guard 1 |
| `gk_decision/test_reconstruct.py::test_keeper_frame_id_dtype_mismatch_still_scores`; `gkdv/test_arms.py`: `test_das_arm_is_id_dtype_safe`, `test_threat_arm_is_id_dtype_safe`; `gkdv/test_provenance_to_targets.py::test_dtype_mismatched_home_team_id_gives_IDENTICAL_output`; both tests of `restdefense/test_id_dtype_invariance.py`; `territorial_defense/test_compute.py::test_id_dtype_invariance_string_ids_match_numeric` | the refusal: guard 1 for each function, and the sweep of Task 9 (169 cases) |
| `spadl/test_schema.py::test_gradientsports_spadl_columns_uses_int64_extension_dtype` | nothing: the schema says `object` for each id, and `test_a_team_and_a_player_are_text` reads the table |
| `restdefense/test_counting.py::test_string_team_id_matches_numeric_column` | the refusal at `compute_rest_defense` and at the two deterrents, which call the check before the count: guard 1, and rule 5 of the id gate at `compute_rest_defense`. `count_goalside` itself is private and calls no check |
| `test_bridge_actions.py::test_a_typed_id_map_that_is_not_one_to_one_is_refused` | the map goes, and two ids that are one integer stay two (spec 4.1). The rule of the adapter holds it: `test_typed_ids.py`, the case "a number and a text like it" (`7` and `"007"`). `bridge.to_actions` has no test of its own for it, because no file of a provider gives such ids. It was measured one time, on both pandas (`p_two_ids.py`) |

### Task 7: The README, `SECURITY.md`, the warning and the scripts (spec 3.8, 5; point 6)

**Files:** Modify `README.md:76-99`, `SECURITY.md:47-56`, `silly_kicks/tracking/utils.py:588`, `scripts/validate_xs_probe.py`, `scripts/regenerate_gs_et_native_gk.py`.

- [ ] **Step 1:** Apply `readme.patch`, `security.patch` and `scripts.patch`. Run `tests/test_readme_examples.py` on both pandas. Expected on 2.3.3: one failure, the `FutureWarning` of `tracking/utils.py:588`. On 3.1.2: all pass.
- [ ] **Step 2 [point 6]:** Apply `lib_6.patch`: `unlinked["source_provider"] = pd.Series(None, index=unlinked.index, dtype=f_group["source_provider"].dtype)`. Run the file again. Expected: all pass.
- [ ] **Step 3:** `scripts/regenerate_gs_et_native_gk.py` writes a committed file that holds the player as a number. Before the write, `player_id` and `team_id` go back to the dtypes that the committed `frames.parquet` has. The committed file does not change. The script does not run in this cycle, because it reads provider data.
- [ ] **Step 4:** Read `scripts/_toy_corpora.py:290` and `:1190`. The cast with `SPADL_COLUMNS` leaves the numbers of the made table, as before, and the shared reader makes text of them. No change is expected.
- [ ] **Step 5:** The library and the tests are now those of the finished trial. Run by path the files of rows 1 to 4 again, one time each. Expected: 1057 passed in the 31 files of rows 2 to 4, and 26 passed in `tests/test_typed_ids.py`, with no red.

### Task 8: The records and the docs (spec 11)

**Files:** Modify ADR-155, ADR-027, ADR-058, ADR-106, ADR-146, ADR-150; `docs/context/` `id-compat.md`, `providers.md`, `tracking-features.md`, `tracking-metrics.md`, `ingest.md`, `rest-defense.md`, `gk-metrics.md`, `gkdv.md`; `docs/howto/` `construct-validity.md`, `corpus-drivers-runbook.md`, `mcp.md`; `docs/PRIVATE_CONSUMERS.md`, `AGENTS.md`, `TODO.md`, `CHANGELOG.md`; `tests/fixtures/agents_md_invariant_inventory.json`.

- [ ] **Step 1: ADR-155.** The text changes at these places:
  - the head. "Status" and "Deciders" get the decision of 2026-12-30: five cycles remain, and the full form comes in six cycles and not in nine. "Amends" gets ADR-027 and ADR-058 (the ids of the GS converter and of the frames are text), and ADR-146 and ADR-150 where they say that a converter called directly keeps integer ids;
  - "Which column is an id column": the three new endings, each with the caller that gives it. The list of the test is no list of numbers alone now: it also holds the ids that a package makes from checked ids (`team_a_id`, `defender_id`, `gk_id`). "The limit" keeps its two examples, but `keeper` of `gk_decision` is read as `keeper_id` now;
  - point 4 of the decision: **the check gives the tables back [point 4]**. A missing id is `nan` in them, and numeric text in `period_id`, `frame_id` or `action_id` is its number. A test is red for a call that drops them;
  - a new point **[point 7]: a strict package takes a row by its place,** so two rows may share a label. `id_gate/test_row_labels.py` holds it for each function that a caller reaches in a strict package, also when a package becomes strict later;
  - a new point: **the edge rule.** A converter and a reader take each spelling and give text **[point 1]**;
  - a new point: **the way out.** A function that builds a table from rows gives it through the adapter;
  - "A missing id": the table of the marks speaks of single ids alone, because a table that the check gives back has one mark. The row for a key of a dictionary names `row_keys`;
  - "The nine cycles" becomes "The cycles": 1 as it was. 2: the converters, the readers of `providers/`, the three schemas and the seven packages that read frames. 3: the packages that read events, with `atomic`, `vaep`, `win_probability`, `xthreat` and `calibration`. 4: the enrichers of `tracking`. 5: its models and engines. 6: `keeper_identity`, the core of `spadl` and the low modules of `tracking`; then `id_compat`, the two spelling gates and `still_red.txt` go;
  - one line for cycles 3 to 6, below the cycles: **the first round of each spec sets each row of its table of changed behaviours beside a test that names it.** In cycle 2 two rows had no test, and only a planted fault showed it;
  - "Alternatives considered": "that module goes in cycle 9" becomes "cycle 6". The row on the player ids of a snapshot says that cycle 2 did it. One new row: the marks repaired place by place, and why not **[point 4]**;
  - "Consequences": the `TypeError` for number ids comes from each strict package and no longer from `corners` alone. A new point: a compare of an id of a converter with a number finds no row and raises no error. "The package does not get shorter" becomes true for `corners` alone: with this cycle the library is 385 lines shorter;
  - "Related": the spec and the plan of this cycle.
- [ ] **Step 2: One line in each older record,** as an amendment with its date: ADR-027 (the id columns of GS are text; a missing actor stays missing, and no sentinel comes back), ADR-058 (the ids of the frames are text; the ball row still has none), ADR-106 (the categories of the team are texts; the player stays no category), ADR-146 (`:420` and `:429-430`, the GS, StatsBomb and Wyscout converters called directly give text ids too; `:421-423`, the dtype of the DFL team is the one of each provider now), ADR-150 (`:27-28`, the converters no longer keep integer ids for a direct caller; the converter gives a missing player for `0`, and the bridge has no line for it **[point 2]**).
- [ ] **Step 3: The context files.** `id-compat.md:5`: eight strict packages, the edges, and "cycles 3 to 6". `providers.md:8`: GS ids are text, missing on a null actor. `tracking-features.md:59` and `:61`: `object` for the game and the player, a category of texts for the team, and why no cast to a number is needed. `ingest.md:41-42`: the converters called directly give text too. **No strict package and no module of `providers/` imports `id_compat` after this cycle,** so each clause that says it goes, and the new one says "ids are text, checked by `require_typed_ids` (ADR-155)": `tracking-metrics.md:5` and `:7` (two places), `rest-defense.md:5` and `:8` (`ids_differ`), `gk-metrics.md:7` (three places) and `:12` (the readers of `appearances.py` import `typed_ids`), `gkdv.md:10` (`_id_key` is `row_keys`) and `providers.md:22` (`ids_equal`). Read `orientation.md:20`, and change it only if it names an id dtype.
- [ ] **Step 4: The three how-to files** name `corners` as the one strict package. Each names the eight, or says "a strict package (ADR-155)".
- [ ] **Step 5: `PRIVATE_CONSUMERS.md:37-41`.** Two rows say that a converter gives a number, and both change: `:38` ("the converter called directly keeps its integer ids") and `:40` ("The converters still give the number") say that the converters give the same text since this release. The row on the made player ids stays. One new row for the ids of the converters, the frames and the keeper readers, with the places of spec 4.3. One new row for the player `0` of Wyscout **[point 2]**.
- [ ] **Step 6: `AGENTS.md:97` and `:99`.** The two bullets become (measured: the file has 28,228 of 28,228 bytes, and the bullets have 566 and 158 characters):

```text
- **One id form: text or missing** (ADR-155). An edge makes it (`typed_ids.to_typed_ids`). A STRICT package (`STRICT_PACKAGES`: `corners` and the seven that read frames) refuses another: `frames = require_typed_ids(...)`, then plain `==` on a Series. Elsewhere never raw `==`/`!=` on ids, an unaligned merge, or `astype(str)` on a key; use `silly_kicks.id_compat` (`ids_equal`/`ids_match`/`same_id`/`align_join_keys`/`canonical_id[_series]`); guard `validate_id_dtypes`; gated by `PUBLIC_ID_SCALAR_ENTRIES` and the id gate. (ADR-019/043; `docs/context/id-compat.md`)
- **Tracking-frame ids are text**: `object` game and player, `category` team; the ball has only a game. (ADR-058/106/155; `docs/context/tracking-features.md`)
```

  The entry `tracking-frame-nullable-ids` of `tests/fixtures/agents_md_invariant_inventory.json` names the rule that goes. Its `dropped_with_owner_approval` gets the date of the owner's yes to the spec, in the form of the other entries: `"the owner, 2026-12-31"`. The question to that yes named this rule. `tests/test_agents_md_budget.py` reads the entry. The new rule is held by `tests/tracking/test_snapshot_id_dtype_across_pandas.py::test_an_id_is_text_on_each_pandas`.
- [ ] **Step 7: `TODO.md`.** Line 5 becomes the summary of this release. The row "Id cycles 2 to 9" becomes "**Id cycles 3 to 6: each package reads the one text form of an id**", with the order of step 1. It says that 30 rows `2-game`, `2-team` and `2-player` of `still_red.txt` are left (17 `2-game`, 8 `2-team`, 5 `2-player`), that `_holds_text` of `keeper_identity` goes with cycle 6, and that each cycle has its own spec. For cycle 4 it names the three points that the owner gave to it (`tracking/_player_influence.py:183-187`, `tracking/_obso.py:445-449`, and `corners/_config.py:225` with `tracking/preprocess/_config_dataclass.py:50`), and one open point that its spec brings to the owner (`tracking/_cover_shadows.py:834-840`).
- [ ] **Step 8: `CHANGELOG.md` [point 3].** An entry under `### Changed (behaviour notice)`. **Its first paragraph is risk 1 of the spec:** a compare of an id of StatsBomb, Opta, Wyscout or GS with a number finds no row and raises no error, and one call of the adapter repairs an own table. Then one line for each row of the tables of spec 4.1 and 4.2, with what a caller must do. **[point 7]** The line on the row labels counts the functions that a caller reaches: twelve, of which seven gave another answer with no error and five raised an error that did not name the cause. Then `### Added`: `to_typed_id`. Then `### Fixed`: a missing id in the events, the pass that could become an act of the keeper, the warning of the first example **[point 6]**.
- [ ] **Step 9:** Search the living docs for a text that is false now (about 90 lines on `dd206275`): `git grep -nEi "int64|integer ids?|the number|whole numbers?|nine cycles|cycles? (2 to 9|9)|id_compat|ids_equal|ids_differ|_id_key|canonical[- ]id|ADR-019" -- 'docs/*.md' ':!docs/superpowers' ':!docs/research' docs/c4/architecture.dsl docs/examples AGENTS.md TODO.md README.md SECURITY.md`. It finds each place that steps 3 and 5 name. Steps 1 and 2 name the places in the ADRs by line. In the C4 model it finds `architecture.dsl:190`: `positioning` reads no "canonical id helpers" any more. The C4 step of Task 11 changes it. A record of a past cycle stays. Each other hit is read.

## Phase B: the proof

### Task 9: The committed matches and the sweeps (spec 9.2, 9.5)

The scripts stand outside the repository (`id2spec/scripts/`), and they ran for the spec with the hashes of its section 14. **A red here stops the line.** Each runs on the branch, on both pandas, against the answers of Task 0.

| Script | Bar |
|---|---|
| `bridge_ids.py` | 24 tables, 0 differ |
| `pkg_equal.py` | 97 tables, 0 differ |
| `marks_conv.py`, `pairs_probe.py` | the counts of the spec |
| `marks_pkg.py` | one answer for the marks at 207 of 208 inputs; 817 of 832 cases equal to 4.167.0 |
| `wide.py` with `marks` | 148 of 148 inputs; 606 of 613 cases |
| `wide.py` with `numbers` | 1,017 of 1,026 cases |
| `wide.py` with `refused` | 169 of 169 refused |
| `empty_cases.py` | 75 of 76 |
| `way_out.py` | 291 cases, 0 of 264 tables refused |
| `gate_proof.py` | 0 of 16 red |
| `p_focus.py` | the counts of "Review Focus" |

- [ ] **Step 1:** The scripts read `trial/base` and `trial/work`. First compare `silly_kicks/` of the clone with the one of `trial/work`, line ends apart. Expected: no difference. A line that the build changed goes into `trial/work` first. Then run the scripts, one at a time. A case that differs and that is no row of spec 4 stops the line.
- [ ] **Step 2:** The record: each command, its output file and its hash.

### Task 10: The count on the standing sample (spec 9.6)

The owner's yes to the spec covers this one run, with its copy of the tree. It is the only act on the DGX.

- [ ] **Step 1:** The script stands outside the repository, on the frame of `count_corners.py` of cycle 1: `count_frames.py` (`08a1ee2417d8abf2`) with its start script `count_run.sh` (`bcaad8d802f00cbd`). `run --tree T --out O --workers W --cut K [--only k]` reads the typed tables of a match one time, makes the frames and the actions through the bridge, and calls the functions of the table below. `compare --base O1 --new O2` reads ids as text and gives sums alone. **The supervisor reads both files with their hashes before the run.** A dry run on the short cuts of four matches that the repository holds (one of each provider, `tests/_typed_matches.py`) gave 0 different tables between the two trees, and each call gave a value.
- [ ] **Step 2:** The matches: the 47 of `sample_items.txt` (`a57b3b140acd47d7`: 30 SkillCorner, 7 DFL, 10 GS) and the 10 StatsBomb matches of `sample_events.json` (`a80552ee7e3b0442`). No other match.

| Calls | On which rows |
|---|---|
| `bridge.to_actions`, `to_frames`; `build_opportunities`, `join_layer2_confounders`; `period_windows`, `possession_windows_from_actions`, `possession_windows_from_frames`, `resolve_stoppages`; `compute_rest_defense`, `summarize_rest_defense`; `select_gkdv_scored_frames` | the whole match |
| `build_coordination_signals` and the seven family computes | the first two windows of 60 s of each period, with 19 surrogates |
| `build_ghost_frames`, `provenance_to_targets`, `delta_threat_suppression_batch`, `delta_das_batch`, `build_restdefense_ghost_frames`, `compute_positioning_gap`, `ReconstructedOptionSet` with `compute_gk_decision_value`, `compute_territorial_defense` | K scored frames, evenly spaced; K keeper passes; 10 K actions; K / 10 frames for `compute_positioning_gap`. The first match gives K, so that a match takes at most three minutes. Both trees get the same K |

- [ ] **Step 3:** The tree of `main` and the tree of the branch go as two archives over `ssh` into `~/sk-extra/idform2/`. No push. The interpreter is the one of the first builder with `-B`, at `nice -n 19`. The cache of numba and the temporary files stand in `~/sk-extra/`. `HF_HUB_OFFLINE=1`. No file goes into another folder.
- [ ] **Step 4:** One match of each provider with `--only`, in both trees. The command, the matches and the time of a first match go to the supervisor. The full count waits for the supervisor's word.
- [ ] **Step 5:** The count. Bars, written before the run:
  - 0 refusals of a table of the bridge, and 0 different values when ids are read as text;
  - each function gives a row with a value for at least one match of each provider that it can read. The report names the functions that a provider cannot feed. A function with no value at all is no proof, and the supervisor hears it.

  One more number, with no bar: the tracking frames in which two outfield players of one team have no id, and by provider the player rows with a team and a place and no id (risk 6 of the spec).
- [ ] **Step 6:** The answers of the two trees (`.pkl`) hold frames and actions of licensed matches. They stay in `~/sk-extra/idform2/`, and no copy leaves the machine. Their delete is a question to the owner after the release (Task 12 step 5). The record gives sums alone. The supervisor hears the number of risk 6. The first builder hears that its five places on the DGX are free. If a file of `silly_kicks/` changes after the count, the supervisor hears it before the commit gate, with what the change can move.

### Task 11: The guards, the reviews and the CI (spec 10, steps 5 to 9)

- [ ] **Step 1: The join with the doubled-code cycle.** The cycle that merges second makes it. Read the join of the eleven files of spec 8, with its three conflicts. By hand: `corners/_encode.py` gives both tables to the check and takes both back; `test_id_gate.py` keeps the stand-in of this cycle and both ceilings. Its three new functions of `corners` take their tables back. The third conflict is the line of the counts in `test_key_spelling_gate.py`: the join counts the cases again. **When it is made:**
  - `main` moved before the build: in Task 0, on the patches.
  - `main` moves during Tasks 1 to 8: before Task 9. So Tasks 9 and 10 read the joined tree.
  - Before the count of Task 10 the builder asks the supervisor if the other cycle merges first. If it does, the count waits for the join, because the owner's yes covers one count.
  - `main` moves after the count: before the next step. The changed test files that the join touches and the scripts of Task 9 run again. The supervisor hears which function of the count the join touches, and a second count is a question to the owner.

  A fetch after Task 0 is a question of its own to the owner. Before the base moves, the whole change stands in one patch file with its hash. No stash. A reset or a checkout of a file needs the supervisor's word. If this cycle merges first, the step falls away, and the first builder does the join.
- [ ] **Step 2: The number of the release [point 3].** A minor number and the next free `PR-S`. It goes into `silly_kicks/_version.py`, the CHANGELOG, `TODO.md`, and `uv.lock` by its tool. The title is `feat!`. The step comes here, so each check of this task reads these files.
- [ ] **Step 3:** The lint trio at CI scope. The lines by group with `git diff --numstat` against `main`, set beside the stops.
- [ ] **Step 4:** The guards of the repository, once, by path, on both pandas. The list comes from the command in `docs/context/ci.md` on the finished tree. The list and its output go into the record.
- [ ] **Step 5: Owner's gate: the first full CI run.** One question names the commit on a throwaway branch, its push and the draft pull request. It is asked at the end of the build, beside round 1 of the reviews. A failed test or check stops the line. A failure of a runner with no test result may start again one time, and it is reported.
- [ ] **Step 6: The reviews of A, B and the supervisor,** beside that run. Each reads a frozen diff with its hash. One answers file for each reviewer. A disagreement of A and B goes to the owner.
- [ ] **Step 7: The times file.** The times of the first full run make `.test_durations` new. No refresh is needed before that run: the lowest coverage of a directory with changed tests is `tests/gk_decision` with 51 of 55 tests (93%), and the bar is one half.
- [ ] **Step 8: `/final-review` with its five audits on the change, and `/c4`,** each with a written record that the supervisor reads. **They come before the last full CI run.** A finding in the change is repaired. A finding in older code goes on a list for the owner, and nothing is built for it.
- [ ] **Step 9: Owner's gate: the last full CI run,** on the tree after the last change. The push to the throwaway branch is a question of its own. The commit never holds a tree that had no full CI run.

## Phase C: the release

### Task 12: The gates (spec 10, steps 10 to 13)

- [ ] **Step 1: Owner's gate: the commit** of the tree that the CI ran on. The question names the lines by group, and that the spec and this plan are in it.
- [ ] **Step 2: Owner's gate: the push and the pull request** to `main`.
- [ ] **Step 3: Owner's gate: the merge,** when the CI is green. The draft closes, and the throwaway branch goes with its own word.
- [ ] **Step 4: Owner's gate: the tag [point 3],** and with it the release on PyPI, after a green CI of `main`.
- [ ] **Step 5: Owner's gate: the delete** of the answers of the count on the DGX. Then the memory records. The notice to the lakehouse holds the table of spec 4.3: its two tables that declare whole numbers need a decision before it takes the release.

An answer is used up by its act.

## Self-check of this plan against the spec

| Spec | Task |
|---|---|
| 1, 2.2 | 1 to 8 |
| 2.3 | Global Constraints |
| 3.1 | 3, 4 |
| 3.2, 3.3 | 3 |
| 3.4 | 4 |
| 3.5 | 5 |
| 3.6 | 2 (`corners`), 6 |
| 3.7 | 2 |
| 3.8 | 7 |
| 4 | 3 to 6 for the code, 8 steps 5 and 8 for the words |
| 5 | 7 steps 3 and 4; no fit and no staging: Global Constraints |
| 6 | the marks **[point N]** |
| 7 | 1, 6 step 3 |
| 8 | "The files", 0 step 2, 11 step 1 |
| 9.1, 9.3, 9.4 | 1, 6 (the table of the tests that go) |
| 9.2, 9.5 | 9 |
| 9.6 | 10 |
| 10 | 0, 11, 12 |
| 11 | "The sizes", 8, 11 steps 3 and 7 |
| 12 | 8 step 8 (risk 1), 12 step 5 (risk 2), 9 (risks 3 and 4), 10 step 6 (risk 6). Risk 5 is measured in the spec |
