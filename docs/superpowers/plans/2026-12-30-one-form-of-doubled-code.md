# One form for the doubled code, and the training rows in the library: implementation plan

> **For the builder:** execute this plan with `superpowers:executing-plans`, in one session. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Each doubled rule of the spec stands once, and four models get a public way from a match to the input of their `fit`. No shipped model and no stored result changes.

**Architecture:** The xShot and the xCross model become two small classes on one shared body (`_two_arm_model.py`). Both ghosts and both corner models use one reader and one writer of checksums (`_model_files.py`). The row code of the trainers goes into the packages of the models, and the trainers call it. Three metrics have one loop, which `add_*` and `*_xfns` both read. `hf_jobs publish` is the one way to publish.

**Tech Stack:** Python 3.10 to 3.12, pandas 2.3.3 and 3.1.2, numpy, xgboost. The DGX for one compare on the standing sample.

**Spec:** `docs/superpowers/specs/2026-12-30-one-form-of-doubled-code-design.md` (scratch: `rowtrial/SPEC_r5.md`, SHA-256 `4f6cc8747d83c3f461c1d39bac85b3153a6c81a1784bca716cd60228349c9a8f`). Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor. The section "Differences to the spec" holds the ones that are known.

**Status:** Round 5, after the reviews of round 2 and the reads of rounds 3 and 4. The owner approved the spec with all eight points on 2026-12-30. That yes covers the plan and its reviews. It covers no build, commit, push, pull request, merge, tag, release, job, upload, download, install or delete. The owner approved the build on 2026-12-31 at 01:10:31Z.

**Words of this plan**

- "By path" means the named test files alone, on pandas 2.3.3 and on pandas 3.1.2.
- "The joined tree" is a scratch copy of `main` at dd206275 with the whole change (`planrun/w1`). It gives each number of this plan that says "dry run". Its diff is `join_r2.diff` (SHA-256 `0e971063bee2e0eb3c8e02596030ab015df641b07af12f87fe042de83ee7d0f4`), and it stands beside this plan.
- **The build of Tasks 1 to 11 is that diff on the new `main`, applied whole** (Task 0). A line that differs from the diff is reported with its ground.
- `main` is cceb5d94 today. Against dd206275 it changes `uv.lock` alone, so the diff applies to it.
- "The proof script" is `planrun/prove_r2.sh` (SHA-256 `a9f0dc2267583822fc0e02503c3929b9f782fc1982322b69023a06f57d9a431f`). `prove_r2.sh <old> <new> <out>` runs each compare script of section 13 of the spec on two trees and on both versions of pandas.

## Global Constraints

- One feature branch, `refactor/one-form-of-doubled-code`, off `main`. No worktree, and no second copy of the library for an item.
- **One commit for the cycle.** No `git commit`, push, pull request, merge, tag, upload, download, install, job or delete without the owner's own word in the builder's session, asked as a dialog. A message of a peer is never that word. The supervisor reads the text of each question and its hash first.
- **A red stops the line and goes to the supervisor with its cause before a repair.** A red that a step names as expected is no stop.
- **No fit and no job.** The bundled weights keep their bytes.
- Local runs name the changed and the new test files alone, by path, one process at a time. A run that passes 10 minutes stops and goes to the supervisor. The guards of the repository run once, by path, in Task 13. Never the full suite and never a test directory. The full CI of Task 14 is the gate for each other file.
- **Each test run and each compare on this PC has no token and no match list.** The runners take `PINING_FOR_THE_DATA_TOKEN`, `PINING_FOR_THE_DATA_LIST_TOKEN` and `HF_TOKEN` out of the environment, and `SILLY_KICKS_PINING_MANIFEST_DIR` names an empty folder. The one exception is the 13 e2e cases that read a real match, under the owner's own yes, and they need no token of the match server either (Task 12, step 4). Ground: where a test replaces the match reader at a wrong place, the driver reads real matches. This happened in the dry run, on the old code (Task 2).
- The lint trio at CI scope with the real exit codes: `ruff check`, `ruff format --check`, `pyright`. Name the files in the command, never in a shell variable.
- The scope is that of the spec, with point 8. The groups that section 6.1 of the spec leaves out stay out.
- `AGENTS.md` does not change: 28,224 of 28,228 bytes are in use.
- STE prose. Committed text says "the owner". No message id, no finding id and no section of the spec goes into the library, the tests or the docs.
- No value of a single licensed match goes into a message, a report or a committed file. Sums alone leave the DGX.

## Review Focus

The spec implies these inputs and names no test for them. The most likely comes first. Each has its test in the task that owns the code, and each test was seen red on code that has the fault. A name in brackets is the output file of that red.

1. **A table with two matches for a function that the docstring describes for one match.** A user joins the matches of a season. The new corner rows took the players of both matches for each corner, with no message: 176 rows and not 88. Each match must give the rows that it gives alone: the case `2g1g` of the id gate for `prepare_corner_routine_training_data` and `test_each_match_of_a_table_reads_its_own_frames` (Task 7; `c7_red`, `c11_red`), and `test_a_match_keeps_its_values_in_a_table_of_two` for the three loops (Task 9; `red3_00`).
2. **A match with no shot, in the rows of the xG fit.** The code of the trainer gave a row for each action of such a match. It must give no row, and it must not change the rows of the other matches: `test_a_shot_reads_the_players_of_its_own_game` (Task 5; `fixed_2`).
3. **A corner whose match id is missing.** `identify_corners` stopped with `IntCastingNaNError`. The corner must stay there (the missing-value gate, Task 7; `red3_id_form`). After it, the corner has no run vector where the frames have match ids, and it gives no row for a fit: no table says whose frames it reads. `left_out["kick"]` must count it: `test_a_corner_with_no_start_frame_keeps_its_end_places` (`r2_corner_red`).
4. **Frames of two providers in one table, for the thinning.** Each period must have its own rate, in each order of the rows: `test_each_match_is_thinned_by_its_own_rate` (Task 4; `r2_red`).
5. **An index whose labels repeat,** because somebody joined two halves with `pd.concat`. Each action must stay one time: `test_the_cohort_keeps_each_action_when_the_index_repeats` (Task 6; `r3_red`), and the call with `set_axis([0, 1, 0])` in the xG test (Task 5; `r3_red2`).

A corner whose match has no frames is the other side of input 1. It must get no row and no vector, and not those of another match. Both tests of Task 7 hold it.

## Differences to the spec

Each of them goes into the owner's question on the build.

| | Difference | Ground | Size |
|---|---|---|---|
| 1 | `identify_corners` takes a corner with no game (`dropna=False`) | The new function calls it, and the gate of missing values gives it such a corner. It is one word in a released function | library 0 |
| 2 | `test_the_gate_sees_a_strict_function_that_lost_its_check` takes the check out of each strict module, and not of one alone | A strict function calls another one now, and the check of that one stays in place. No check goes | tests +1 |
| 3 | `prepare_xg_training_data` gives no row for a match with no shot | The code of `train_xg.py` gave a row for each action there. No stored fit has such a match: the scoring of that trainer stops on one | library +1, tests +2 |
| 4 | `compute_corner_run_encoding` reads the frames of the corner's own match alone, for frames with a `game_id` column. Before, a corner took the players of each match with its team and its period. (a) A corner with no frames of its match has no run vector, as `add_corner_gk` says "no_tracking". (b) A missing match id, in the corner or in the frames, is of no match: such a corner had a vector and has none now. (c) An `is_ball` that says neither yes nor no stops the call in the corner's own match alone. (d) The ids of all frames are checked, also where no corner needs one | A fault of the released function since 4.139.0. The new corner rows need the same lookup. In the dry run 4 of 4 vectors of a table with two matches differed from those of the match alone, by up to 4.5. Each caller in the repository gives one match, and the lakehouse has no caller | library +8, tests +13, docs +1 |
| 5 | A released test changes its input: `test_freeze_frames_do_not_say_where_a_team_attacks` gives the frames the match id of the corner | The frames had the id `1` and the corner `g1`. With difference 4 that is a corner of another match, and the test would hold nothing | tests 0 |
| 6 | One row in `docs/PRIVATE_CONSUMERS.md` | Two public functions give other values for a table with several matches (spec 6.3, 6.4). The lakehouse gives one match for each call | docs +1 |
| 7 | `SECURITY.md`: the paragraph that calls `calibration.load_xt` unsafe goes | Task 10 makes it false. The spec did not name the file | docs −5 |
| 8 | The pinned counts of the gates and the text ids of two made tables | The first id cycle is in `main` now (spec 11) | in the tests |
| 9 | The order of the build. Spec 10, step 4 says "with its tests first, for each public function". The build applies the whole diff at once, and it does not run the state S1 again | The dry run holds each red of S1 by its name, on the same code ("Phase A"). A change after a finding still begins with its own red | 0 |

**The library after round 1.** Two functions changed, with 0 net lines. Both reds stand in `r2_corner_red`.

| Function | Input | Round 1 | Now |
|---|---|---|---|
| `compute_corner_run_encoding` | Frames whose ids are whole numbers, and none of them of the corner's match | no vector and no error | `TypeError` that names the adapter, as on `main` |
| `prepare_corner_routine_training_data` (new) | A direct corner with no match id | `left_out["kick"]` said 0. With frames that have no `game_id` column it gave 4 rows with no match id | no row, and `left_out["kick"]` says 1 |

## The files

A file of more than one task stands with its first task, and the other tasks beside it.

| Task | Library | Scripts | Tests |
|---|---|---|---|
| 1 | `tracking/`: `_model_files.py`, `_two_arm_model.py`, `_two_arm_objective.py` (new); `_xshot_occurrence.py`, `_xcross_attempt.py`, `_xcross_eval.py`, `_ghost_gk.py` (4), `_ghost_outfield.py` (4); the two old `*_objective.py` go. `corners/_routines.py`, `_zones.py` | | `tests/tracking/test_*.py`: `two_arm_training`, `objective_fold_split`, `xshot_occurrence`, `xshot_occurrence_integration`, `xcross_attempt`, `xcross_attempt_integration`, `model_edge_incomplete_frames`, `velocity_feature_contract`, `velocity_variant_resolution`, `from_variant_serve_identity`, `keeper_position_reader_gate`; `tests/corners/`: `routine_model`, `run_zone_model`; `tests/scripts/`: `xshot_visibility_blind`, `xcross_visibility_blind` |
| 2 | | `_coordination_corpus.py`, `calibrate_coordination.py`, `derive_coordination_params.py`, `validate_coordination_numerics.py`, `validate_team_coordination.py` | `tests/scripts/test_*.py`: `calibrate_coordination`, `derive_coordination_params`, `validate_coordination_numerics`, `validate_team_coordination`, `coordination_preflight`, `coordination_worker_combine`, `corpus_driver_resilience`, `frames_form`, `compute_contract`, `provenance_wiring`; and `_script_population.py` |
| 3 | | `_hub_publish.py`, `hf_jobs/adopt.py`; five `publish_*.py` go | `test_publish_verify.py`, `test_hub_publish_guard.py`, `test_hub_read_back.py`; `test_publish_ghost_gk_variant.py` goes; cases of `test_xsuccess_drivers_smoke.py` (5), `test_from_variant_serve_identity.py` (1), `test_xshot_occurrence_integration.py` (1), `test_train_ghost_outfield.py` (4) |
| 4 | `tracking/__init__.py`, `_ghost_gk.py`, `_ghost_outfield.py` | `_driver_sources.py`, `train_ghost_outfield.py`, `measure_f1b_feature_delta.py`, `train_xcross_attempt.py` (8), `train_xshot_occurrence.py` (8) | `test_train_ghost_outfield.py`, `test_train_xcross_attempt.py` (8) |
| 5 | `expected_passing/_model.py`, `_training.py`; `xsuccess/_model.py`, `_objective.py`, `_training.py`; `xg/__init__.py`, `_features.py` | `train_pass_completion.py`, `train_xsuccess.py`, `evolve_xsuccess_features.py`, `train_xg.py` | `test_xsuccess_drivers_smoke.py`, `tests/xg/test_xg.py` |
| 6 | `tracking/_gk_geometry.py`; `xtgk/_retention_training.py` (new), `xtgk/__init__.py` | `train_gk_retention.py` | `tests/xtgk/test_retention_loader_domain.py`, `test_train_gk_retention_smoke.py`, `tests/scripts/test_toy_corpora.py`, `test_trainer_time_sources.py` (7) |
| 7 | `corners/_training.py` (new), `__init__.py`, `_identify.py`, `_encode.py` | `train_corner_routines.py`, `validate_corners.py` | `tests/corners/test_id_form.py`, `test_encode.py`, `tests/scripts/test_train_corner_routines.py` |
| 8 | `_group_metrics.py` | `_causal_validation.py` (new), `validate_xshot_causal.py`, `validate_xcross_causal.py`, `_two_arm_trainer.py`, `train_xshot_occurrence.py`, `train_xcross_attempt.py`, `hf_jobs/headtohead.py`, `train_win_probability.py`, `_reliability.py` | `test_nested_gate_folds.py`, `test_two_arm_ship.py`, `test_reliability_module.py` |
| 9 | `tracking/features.py`, `_ball_carrier.py` | | `tests/tracking/test_pitch_control_xfns_cache.py`, `test_ball_carrier.py`, `test_pre_index_oracle_equality.py`, `_pre_index_oracle.py` |
| 10 | `calibration/_xt.py` | `train_ghost_gk.py` | `tests/calibration/test_xt.py`, `tests/scripts/test_train_ghost_gk_sweeper.py` |
| 11 | the documents of Task 11 | | |

**The gate files** belong to the whole diff and to no task: `tests/id_gate/` (`test_id_gate.py`, `test_flag_gate.py`, `test_key_spelling_gate.py`, `test_missing_value_gate.py`, `_inputs.py` and three lists), `tests/invariants/test_action_with_no_time.py`, `link_population_registry.py`, `tests/scripts/test_no_private_library_import.py`, `tests/test_public_api_examples.py`, and `pyproject.toml` (the rows of ruff for files that come or go). They pin counts of the end state, such as 669 and 17, 962 and 16, 188, 139 and 249, so they can be green with the whole diff alone.

**Two builders.** The next id cycle also changes `corners/_encode.py`, `_identify.py`, `_routines.py`, `tests/id_gate/_inputs.py`, `test_id_gate.py` and `SECURITY.md`. A trial merge of its scratch tree with this diff gives one conflict in the five Python files, in the first line of `compute_corner_run_encoding`. `SECURITY.md` is not in that trial: this cycle takes the paragraph on `load_xt` out, and that one must not bring it back. In that cycle `require_typed_ids` gives the tables back with one reading of each missing id, and each strict function takes that result. The three functions of `corners/_training.py` (lines 54, 107 and 127) drop it today, and git does not show that. The cycle that merges second changes these four calls. It also changes `test_the_gate_sees_a_strict_function_that_lost_its_check` (`tests/id_gate/test_id_gate.py:363`): its stand-in for the check gives `None` back, and each strict function of that cycle works on what the check gives back.

## The results of the dry run

`RESULTS_r2.md` beside this plan (SHA-256 `d688ff027f7f8cb22b2ae94085d8f37d39fd3cdd510f4ce5b80550a14de1c77f`) holds the counts of each result file, made by a script. Each chosen case of the 54 changed test files is green on both versions of pandas, but one on pandas 3: it needs `huggingface_hub`, which that environment does not have. The gate files ran by the cases of the changed entries. The test files that changed after round 1 ran again whole. `ruff` at CI scope is green, and `pyright` on the frozen tree gives 0 errors and the 3 known warnings.

**Not run in the dry run:** the slow cases, the e2e cases, each proof file of the spec that does not change (the spec names 414 files; 54 of the test files are in the patch), and the compare on the 47 matches. Tasks 12 and 14 hold them.

## The sizes

Net lines by group, against `main`. **The limits are those of the spec with point 8. A count above its limit stops the build, and a question goes to the owner.**

| Group | In / out in the dry run | Net | Limit |
|---|---:|---:|---:|
| Library | +1,640 / −2,295 | −655 | −663 to −655 |
| Scripts | +477 / −1,328 | −851 | −853 to −848 |
| Tests | +541 / −517 | +24 | −22 to +28 |
| Configuration | +4 / −6 | −2 | −2 |
| Documentation, without the spec, this plan and the C4 page | +99 / −17 | +82 | +50 to +95 |

138 files. No limit changes: the first id cycle moved each group by few lines (spec 12, risk 3). **The library stands at the edge of its limit, with no line of room.** The tests have 4 lines of room, the scripts 3, the documentation 13. The number of the release (Task 13, step 1) takes 2 or 3 lines of the documentation.

## Phase A: the code

**The build makes two states, and no third one.** Tasks 1 to 11 describe the parts of the diff, and they are no order of work. No state between two of them is built or tested, because nobody ships it. The public names are those of spec 9.

- **S1: `main` with the tests of the diff alone.** It must show the reds of Tasks 1 to 10 and of the gate files, and no other. The dry run holds it: 113 red cases and 7 files that do not load, each by name (`RESULTS_r2.md`, sections 2 and 4). `main` differs from the base of that run by `uv.lock` alone, so the build does not repeat it.
- **S2: the whole diff.** Each chosen case of the 54 changed test files is green, on both versions of pandas. The build runs it one time more, on the branch (Task 0, step 5). Ground: most parts of the dry run came before the packages of the new lock. A red there costs minutes, and after the reviews it costs a round.
- **A change after a finding begins with its own red.**

The reds of the gate files in S1: 8 cases of `test_public_api_examples.py`, `test_no_script_imports_an_undeclared_private_name`, and in `tests/id_gate/` 8 cases: `test_lists_only_shrink`, the two `test_the_count_of_cases_is_pinned`, 3 of `test_a_listed_entry_cannot_be_called_as_built`, `test_each_declared_line_b_row_names_a_case` and 1 of `test_a_no_read_entry_runs_without_the_flag_columns`.

### Task 0: The start

- [ ] **Step 1: Owner's gate: the build.** One question. It names the branch, the sizes, the differences to the spec, the two options, the copy of the two trees to the DGX (Task 12, step 3), and that no commit follows from it. A second question of the same dialog is on the 13 e2e cases (Task 12, step 4).
- [ ] **Step 2:** Read the diff from dd206275 to `main`. It holds `uv.lock` alone, or the supervisor hears the other files with their lines.
- [ ] **Step 3:** Make the branch. Copy the spec and this plan to their places in `docs/superpowers/`, each with its approved hash in the ledger.
- [ ] **Step 4:** Apply the diff whole. A script proves that each file of the diff has the bytes of the joined tree, that no other file changed, and that the compare base (`planrun/m1`) is `main` but for `uv.lock`.
- [ ] **Step 5:** Run the 54 changed test files by path, on both versions of pandas; the gate files by the cases of the changed entries. All are green. One pass took 19 minutes on pandas 2 and 24 on pandas 3 in the dry run, in parts below 10 minutes.
- [ ] **Step 6:** Count the lines by group against the limits. The ledger gets the runs, their output files and the count.

### Task 1: The shared model code (spec 3, 4.6, 6.1 groups 6 and 7)

**Interfaces.** Produces, all private to `tracking`:

```python
# _model_files.py
def write_sums(path: Path, names: Sequence[str]) -> None: ...
def verify_sums(path: Path, error_cls: type[Exception]) -> None: ...        # the message names both hashes
def require_same_pitch(metadata: Mapping, error_cls: type[Exception]) -> None: ...
# _two_arm_model.py
class IntegrityError(Exception): ...                                         # the old import paths stay
class TwoArmModel: ...                                                       # fit, predict_proba, save, load, from_variant, from_hub
def score_frames(...): ...                                                   # the one frame loop of both compute functions
def _add_scores(...): ...; def _score_xfns(...): ...
# _two_arm_objective.py
class TwoArmObjective: ...
```

`corners` reads `verify_sums` and `write_sums`, and each corner model keeps its own error class.

| | |
|---|---|
| Red in S1 | four files do not load, because the new modules are not there: `test_two_arm_training.py`, `test_objective_fold_split.py`, `test_xshot_occurrence.py`, `test_model_edge_incomplete_frames.py`; `test_velocity_variant_resolution.py` stops for the same cause. Red cases: `test_sha_tamper_raises` of both corner models (no hashes in the message), the `test_objective_*` cases of both integration files (5 and 2), 2 of `test_xcross_attempt.py`, 3 of `test_velocity_feature_contract.py`, `test_allowlist_has_no_stale_entries` |
| The code | `_add_scores` and `_score_xfns` keep the underscore: the gates count a name without it as public. `load` keeps `legacy_override`, and no call of the library passes it |
| The tests | The two tests `test_sha_tamper_raises` ask for both hashes in the message. `test_faithful_module_never_imports_pitch_control` reads the shared module too |

### Task 2: One pass for the coordination drivers (spec 3, group 13)

**Interfaces.** Produces `_coordination_corpus.run_pass(args, prov, name, work, *, token, params_for, timer=None, stage="corpus", shards=None, extra=None, write=write_worker_partial) -> CorpusPassResult`.

| | |
|---|---|
| Red in S1 | 18 cases of the four drivers (5, 4, 6, 3), 2 of `test_coordination_preflight.py`, and one each of `test_frames_form.py` and `test_compute_contract.py`; `test_coordination_driver_population_is_derivable_and_exact` and `test_every_artifact_consumer_tokens_the_provenance_of_its_params`. In the drivers the made reader has its new place, so the old code goes to the real one. With no token and an empty match list it stops with `FileNotFoundError` |
| The code | The tokens of the shards keep each entry, so a stored shard stays valid. `_script_population` finds the drivers by their call of `run_pass` |
| The tests | The proof script has no compare for this group. The compare of Task 12, step 2 holds it: 11 passes on two made matches, and each folder has the same bytes |

### Task 3: One way to publish (spec 5)

**Interfaces.** Produces `_hub_publish.require_feature_contract(artifact_dir: str | Path) -> None`, which stops with `SystemExit`. `publish_model_with_card` and `hf_jobs publish` call it, and the second one in the loop before the first upload.

| | |
|---|---|
| Red in S1 | `test_an_artifact_with_no_contract_stops_publish_before_the_first_upload`, `test_publish_model_with_card_refuses_an_artifact_with_no_contract`, `test_public_resolves_to_bundled_default` |
| The code | A search on the branch finds no use of a script that goes, but for those that section 5 of the spec names. Each test that goes has its holder in the table of section 5, and the holder is green in S2 |
| The tests | `publish_model_card.py` stays. No upload runs: the tests use a made client |

### Task 4: The thinning, the ghost outfield rows, the home team (spec 4.2, 4.4, 6.4 a)

**Interfaces.** Produces:

```python
silly_kicks.tracking.subsample_frames(frames: pd.DataFrame, subsample_fps: float | None) -> pd.DataFrame
prepare_ghost_outfield_training_data(..., subsample_fps: float | None = None, carrier_params: dict | None = None, ...)
scripts._driver_sources.home_team(ctx, frames, param="dataset")   # ItemExcluded("no home_team_id in mapping")
```

| | |
|---|---|
| Red in S1 | `test_train_ghost_outfield.py` does not load (no `home_team`); `test_a_match_with_no_home_team_in_the_map_is_left_out` (2 cases: the match stayed in) |
| The code | The keeper function finds the carrier before the thinning, and the outfield function after it. The other order gives another model |
| The tests | `test_the_library_thins_and_infers_the_carrier_as_the_trainer_did` holds the order of the outfield function. The xShot trainer gives no home team, because its rows read none |

### Task 5: The two event models and xG (spec 4.2)

**Interfaces.** Produces the field `training_rows: Callable[[pd.DataFrame, object], pd.DataFrame]` of `PASS_COMPLETION_TRAINING` and of `XSUCCESS_TRAINING`, and `silly_kicks.xg.prepare_xg_training_data(actions: pd.DataFrame, frames: pd.DataFrame | None) -> pd.DataFrame`.

| | |
|---|---|
| Red in S1 | `test_train_shard_schema_has_no_end_columns` (no `training_rows`); `test_a_shot_reads_the_players_of_its_own_game` (no `prepare_xg_training_data`) |
| The code | `fit` of both event models reads the same private filter as `training_rows` |
| The tests | `test_train_shard_schema_has_no_end_columns` makes the rows from a table with all columns of the schema. It is red when `end_x` or `end_y` is in them |

### Task 6: The keeper retention rows (spec 4.2, 4.5)

**Interfaces.** Produces:

```python
silly_kicks.xtgk.gk_retention_cohort(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame
silly_kicks.xtgk.prepare_gk_retention_training_data(actions, *, pressure_column="pressure", return_left_out=False) -> tuple
```

| | |
|---|---|
| Red in S1 | 5 cases of `test_retention_loader_domain.py`, `test_the_gk_retention_toy_gives_a_row_for_each_distribution`, 2 of `test_trainer_time_sources.py` (the two names are not there) |
| The code | The three reads in `_gk_geometry.py:226-228` go first, because the cohort reaches them. `xtgk` imports `tracking` inside the function |
| The tests | `test_a_goal_kick_starts_at_the_keeper_and_a_pass_gets_no_made_end` holds the two settings that the shipped model learned from, and that differ from the defaults of `resolve_restart_geometry`. It is red when one of them goes (`r2_ret_mut1`, `r2_ret_mut2`). A table of two matches gives the rows of each match alone (dry run: 752 actions, 36 rows, equal) |

### Task 7: The corner rows (spec 4.2, 11)

**Interfaces.** Produces:

```python
silly_kicks.corners.prepare_corner_routine_training_data(actions, frames, *, provider, return_left_out=False)
silly_kicks.corners.corner_places_and_runs(snapshots: pd.DataFrame, places: str = "all") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
silly_kicks.corners.corner_term_matrix(runs: pd.DataFrame, zone_model: RunZoneModel) -> np.ndarray
```

| | |
|---|---|
| Red in S1 | 32 cases of `test_id_form.py` (the three names are not there; 9 of them are `identify_corners` with no game: `IntCastingNaNError`); `test_each_match_of_a_table_reads_its_own_frames` (other values in the vector); `test_train_corner_routines.py` does not load. The other side of input 1 was red on the lookup of the first draft: 3 cases (`c11_red`) |
| The code | Each function calls `require_typed_ids` first (`_training.py:54, 107, 127`), and `compute_corner_run_encoding` gives it both tables. `_encode._snapshots_by_game` gives a corner the frames of its own match, in the encoder and in the new rows. Frames with no `game_id` column serve each corner, as before |
| The tests | The gate gives `prepare_corner_routine_training_data` two matches with the same teams and times. `test_a_corner_with_no_start_frame_keeps_its_end_places` asks for no row when the frames are those of another match, and for the count of a corner with no match id. `test_a_whole_number_id_is_refused_and_the_adapter_is_named` gives each table ids of a match that is in no other table: a check of the rows of one match alone sees none of them (`r2_corner_red`). |

### Task 8: The causal harnesses, the study inputs, ECE and ICC(1) (spec 6.1, 6.2)

**Interfaces.** Produces `_two_arm_trainer.study_inputs(spec, ctx, *, cv_n_splits, extra=None, no_input=()) -> FileSet` and `_causal_validation.py` with five private functions.

| | |
|---|---|
| Red in S1 | `test_prep_builds_its_tags_with_study_tags` (2 cases), `test_run_paired_needs_public_and_sc_extended` (2 cases) |
| The code | The five functions of the harnesses move letter by letter. `headtohead.ece` goes, and its three readers take `silly_kicks.calibration_metrics.ece` |
| The tests | `tests/scripts/hf_jobs/test_hf_per_model_characterization.py` runs by path too: its six pinned values stay. `test_the_two_forms_of_icc1_differ_by_a_group_of_one_value_alone` holds the relation of the two forms, and it is green before the change too |

### Task 9: One loop for three metrics, and the team of a match (spec 6.3, 6.4 d)

No new name. `gk_influence_xfns`, `cover_shadow_xfns` and `player_influence_xfns` read the loop of `add_*`. `add_player_influence` and `infer_ball_carrier` look up the team of a player by match and player.

| | |
|---|---|
| Red in S1 | `test_a_match_keeps_its_values_in_a_table_of_two[player_influence]`, `test_a_model_reads_the_values_of_the_enricher` (2 cases), `test_a_player_has_the_team_of_the_match` |
| The code | An input that `cover_shadow` refuses stops the model features too, and gives no missing value |
| The tests | `link_population_registry.py` loses seven names of the old loops and gets one |

### Task 10: Two loads that run no code (spec 6.4 b, c)

`calibration.load_xt` and the list of keepers of `train_ghost_gk.py` read with `allow_pickle=False`.

| | |
|---|---|
| Red in S1 | `test_a_file_with_an_object_array_is_refused_and_not_unpickled` (the old code reads the file) |
| The tests | A file of `save_xt` loads as before: the round trip of `tests/calibration/test_xt.py` |

### Task 11: The records and the documents (spec 8, 9)

- [ ] **Step 1:** Apply the documents of the diff: `CHANGELOG.md` below `[Unreleased]`; the amendments of ADR-055, ADR-088 and ADR-140, and one sentence of ADR-149; `docs/context/` (`trained-models.md`, `corners.md`, `xt-gk.md`, `event-metrics.md`); `docs/PRIVATE_CONSUMERS.md`; the paragraph of `SECURITY.md` on the loads; the line `xtgk -> tracking` in `docs/c4/architecture.dsl`.
- [ ] **Step 2:** Read each changed sentence against the code of the branch.
- [ ] **Step 3:** `AGENTS.md` and `TODO.md` stay as they are. Each public name of `AGENTS.md` still exists.

## Phase B: the proof

### Task 12: No number moves (spec 7)

Spec 7 asks for each compare on the final tree, so the build runs them again. `<new>` is an export of the branch in scratch.

- [ ] **Step 1:** `prove_r2.sh m1 <new> <out>`. The bars are those of the dry run, the same on both versions of pandas:

  | Compare | Cases | Result of the dry run |
  |---|---:|---|
  | The training rows | 180 | 169 equal. The other 11: frame ids as text (6), a frame rate that is `NaN` (3), the record of a match with no frames (2) |
  | The rows on the committed match of each provider | 57 | 57 equal |
  | The study inputs of xShot and xCross | 136 | 136 equal in value. 6 files of the xCross configuration hold the same entries in another order |
  | The two corner models | 14 | 10 equal. The other 4 are one message, which names both hashes now. 2 more lines differ by the name of a temporary folder |
  | The three loops, columns against model features | 12 | 12 equal |
  | The three loops, new against `main` | 15 | 14 equal. The other one is the repair of `add_player_influence` |
  | The ball carrier, new against `main` | 12 | 12 tables of frames equal |

  Each difference must have one of the causes that spec 4.4 and 6.3 name, or be the text of a message. Another one stops the build.
- [ ] **Step 2:** `cmp/models_passes.sh m1 <new> <out>` (SHA-256 `af65d74adf891be0d6b1092500ccf7936cd40ab7e3332b6337edf0aa8c248ca4`), on both versions of pandas. It runs two scripts on each tree:

  | Compare | Script | Bar, from the dry run |
  |---|---|---|
  | The models of groups 1 and 2: fit, scores, saved files, loads and refusals | `cmp/same_models.py` (`28598f10c6c315c2`), counted by `cmp/cmp_models.py` (`6e44361830b15bca`) | 397 of 404 cases equal on pandas 2, and 410 of 417 on pandas 3. The other 7 are texts |
  | The 11 passes of the four coordination drivers | `cmp/same_passes.py` (`5dc5f415bb9a9b05`) | each folder has the same bytes (108 lines, none differs) |
- [ ] **Step 3: The compare on the 47 matches.** The script is `planrun/same_47_r2.py` (SHA-256 `bee692ce2d842f70ec3b60ca1d526597aad2b8f520e8ff9d1d114980a6d5670d`), and the supervisor reads it before it runs. It stays outside the repository. `run` makes the frames and the actions of a match with the reader of the library, and one digest for each of 21 cases: the two inputs, the thinning at 1 and 5 fps, the carrier, the rows of both ghosts in two feature sets, the ghost rows of `measure_f1b`, the corner rows with their places, runs and term matrix in two forms, the retention rows, the pass rows, the on-ball rows, and the new columns of the three `add_*` on the first 40 actions. `compare` gives counts and sums alone, and it sees an id that is a number in one tree and text in the other. The xG rows are not in it: they come from StatsBomb pictures, and the 47 matches have none.
  - It reads the 47 match folders that are on the DGX. It takes each token out and refuses each connection. A file that is not there stops it. Nothing is downloaded.
  - It runs on the final tree, after the owner's yes to the build. The question names the act: the two trees go to the DGX as archives over `ssh`, into the folder of this builder; 47 matches; one run for each tree; `nice -n 19`.
  - One match runs first, in both trees, and its time goes to the supervisor. The whole count waits for the supervisor's word.
  - Bars, written before the run: (a) each case is equal, but for the causes of spec 4.4 and 6.3; (b) 0 cases stop with the same error in both trees, or the report names each with its cause, because `compare` counts such a case as equal; (c) each of the 21 cases holds a value on at least one match of each of the three providers. A key, an id, a link column and a label count as no value, and each new column of an `add_*` counts for itself. No provider is expected to have none. `compare` names each case and each column that never has a value on a provider. It is reported with its cause, and it proves nothing there.
- [ ] **Step 4: The e2e cases.** `planrun/e2e_r2.lst` (`092286a9dd889b86`) names the 40 cases with their kind. The 21 of the kind `made` run on the PC, by path. The 13 of the kind `match` read a real match and can fetch one. They run after the owner's yes to that question alone, and on the final tree. 11 of them run on the DGX, with the stored lists and the stored files of 48 matches: `SILLY_KICKS_PINING_MANIFEST_DIR` and `SILLY_KICKS_CORPUS_CACHE_DIR` name them, `PINING_API_URL` names an address where nothing answers, and the word `none` stands in place of the token, because the cases skip without one. The other two run on the PC, and each reads one match of StatsBomb open data from GitHub. 

  **One case can be red on `main`.** `test_xshot_gradientsports_e2e` (18 matches, 6 of each provider) missed the gate `provider_brier_skill_gt_0` on 2026-12-17, on 4.157.0 and 4.158.0 with equal numbers. The Brier skill was +0.129 on Gradient Sports, +0.125 on SkillCorner and −0.020 on IDSSE. Release 4.160.0 changed the action times of IDSSE after it, and no run of the case since then is on record. It runs on the old tree first, then on the new one, with `-vv`, so that a red prints its numbers whole:
  - Green on both trees: passed.
  - Red on both with equal numbers: this change is not the cause, and the build goes on. The red is then an open fault of `main`. The builder looks for its cause at once, and the owner hears of it before the question on the commit.
  - Another result on the two trees: the build stops.

  **For each other case,** a red stops the build. A skip is no pass, and it stops the build too: the licensed case turns each fault of the reader into a skip, a wrong path among them. Each run prints the reason of each skip (`-rs`). `test_surface_gk_block_ablation_runs` always skips today: it needs two matches and reads one. The owner's yes to the question on these cases also brings its repair, `planrun/opt2/two.diff` (`4d06c5deb5c58100`, one more file, tests 0 net lines). It reads two matches, and its assert asks for two finite numbers, because the two keys are there without a usable fold too. The patch gets this diff after that yes and not before. Then no skip is expected. If the two matches give no usable folds, that is a red, and the supervisor hears it with its cause.

  Five of the 13 call a function of this diff: the three of `test_xcross_attempt_e2e.py` (one match) and the two of `test_xshot_occurrence_integration.py` (18 and 9 matches, with fits for the scores). The 6 of the kind `lakehouse` do not run.
- [ ] **Step 5:** The lint trio at CI scope, and the count by group against the limits.

### Task 13: The guards, the final review and the reviews (spec 10, steps 4 to 6)

- [ ] **Step 1: The number of the release.** `silly_kicks/_version.py` gets the next minor number of `main`, and `CHANGELOG.md` its heading with that number and the local day. All steps below read this tree, so it is the final one.
- [ ] **Step 2:** The guards of the repository, once, by path: the 151 files of `planrun/guards_r2.lst` (`cf8a2d599e824be9`), with `-m "repo_guard and not e2e"`, on both versions of pandas, in parts below 10 minutes. The three gates of ids run by the cases of the changed entries, because the whole of them is too long.
- [ ] **Step 3: `/final-review`,** all phases, on the exact tree, with a written record. Its five audits read the change of this cycle, each with its start and its end time: `security-audit`, `observability-audit`, `optimization-audit`, `cognitive-interface-audit`, `documentation-audit`. A finding in the change is repaired, or it goes to the supervisor. A finding in older code goes into a list for the owner, with no build and no row in `TODO.md`.
- [ ] **Step 4: `/c4`.** The page `docs/c4/architecture.html` is made again from the `.dsl`.
- [ ] **Step 5:** Reviews of the whole by A, B and the supervisor on that tree. Each finding is repaired or answered. A change of the tree runs the parts again that read it, and the record of `/final-review` names the change and its new tree hash.

## Phase C: the gates

### Task 14: The gates (spec 10, steps 7 to 11)

Each step is a question of its own, and an answer is used up by its act.

- [ ] **Step 1: Owner's gate: the CI.** One throwaway commit on a throwaway branch, with a draft, for the full CI with all jobs of `ci.yml`. Its tree is the one that the record and the reviews name, by its tree hash. Bar: each job is green. The slow cases and the 305 proof files that the trial did not run have their one run here.
- [ ] **Step 2:** The day in the heading of `CHANGELOG.md` is read again. If the tag falls on another local day, that one word changes before the commit, and the question on the commit names it. The CI of the pull request reads it.
- [ ] **Step 3: Owner's gate: the commit, the push and the pull request** to `main`. The question names the lines in and out by group, and that the spec and this plan are in it.
- [ ] **Step 4: Owner's gate: the merge,** when the CI is green.
- [ ] **Step 5: Owner's gate: the tag,** and with it the release on PyPI, after a green CI of `main`.
- [ ] **Step 6: Owner's gate: the delete** of the throwaway branch and of the scratch copies, each with its place and its size.
- [ ] **Step 7:** The memory records.

## Two options outside the scope

The owner decides each of them in the question on the build. The limits and the build do not wait for them, and they are in no number above.

### Option A: eight alerts of the lock file

GitHub shows 99 open alerts for `uv.lock` (two equal reads on 2026-12-30, 21:38Z and 21:46Z). 88 of them stand for Python 3.10 alone. Of the 11 for later versions three have no repaired version (`tables`, `lightgbm`, `pillow` 13.0.0). The other eight are those of `onnx` (6), `multidict` (1) and `Mako` (1): seven medium and one low. By reading, no job and no library function of ours reaches one of the eight faults. Both forms were resolved in scratch, and nothing was installed.

| | Form 1: the extra goes, two versions rise | Form 2: three versions rise |
|---|---|---|
| Change | `ghost-gk-train` leaves `pyproject.toml`. `multidict` 6.9.1, `Mako` 1.4.2 | `onnx` 1.22.0, `multidict` 6.9.1, `Mako` 1.4.2 |
| `uv.lock` | +177 −255 | +202 −163 |
| Other packages that move | `onnx`, `skl2onnx`, `protobuf` and `ml-dtypes` leave the lock | none |
| Alerts closed | 8 of 8 | 8 of 8 |
| Left for Python 3.11 and later | 3 | 3 |
| What a user sees | `pip install silly-kicks[ghost-gk-train]` still runs, warns that the extra is unknown, and installs no `skl2onnx` | nothing |

**Form 1 is the gold standard:** nothing in the repository, and no other repository of the owner on this PC, uses that extra. It stands since May 2026 for an export that was never built. Without it the four packages can give no further alert. The change log names it under "Removed".

With either form `.venv` differs from the lock by `multidict` and `Mako`, and `.venv-hfjobs` by `Mako`. They work as they are, and a new `uv sync` is an install, so a question of its own. The test of the lock is the full CI of Task 14, whose 12 jobs with the lock install it.

### Option B: no test without the marker `e2e` reaches the match server

A test gives the drivers a made reader of matches. When that replacement misses its place, the test calls the real reader, which lists the matches and downloads them. No test fails for it: it only gets slow. This happened in the dry run (Task 2). `tests/conftest.py` has no guard against it.

| | Form 1: a guard for each test | Form 2: no guard |
|---|---|---|
| Change | One hook in `tests/conftest.py`: before each test with no marker `e2e` it takes `PINING_FOR_THE_DATA_TOKEN` out and sets `PINING_API_URL` to an address where nothing answers. A test with the marker gets the environment as it was. And one test of the guard | The runner of the builder keeps the two rules of "Global Constraints". Another session on another day has no protection |
| Lines | tests +18 (measured): the group goes to +42, so its limit goes from +28 to +46 | 0 |
| Seen red | The new test fails without the hook, on the address and the token (dry run). With it 167 cases of 16 test files are green on pandas 2 | |
| Not covered | Code that runs when a test file is imported, and the Hugging Face Hub | |

**Form 1 is the gold standard:** it closes the class, for each test and each session. Each test that reads a real match has the marker already (read in the files). For all other tests the proof is the full CI of Task 14.

## Self-check of this plan against the spec

| Spec | Task |
|---|---|
| 1, 2 | 1 to 11; the eight points: 5 to 7 (points 1 and 2), 3 (point 3), 9 (point 4), 8 (points 5 and 6), 6 (point 7), 4, 9 and 10 (point 8) |
| 3 | 1, 2, 3 |
| 4.1, 4.2 | 4, 5, 6, 7 |
| 4.3 | Global Constraints: these parts stay in the scripts |
| 4.4 | 4, 7, 11 step 1 |
| 4.5 | 6 |
| 4.6 | "The files", the gate files; 13 step 2 |
| 5 | 3, 11 |
| 6.1 | 1, 8; the groups that stay out: Global Constraints |
| 6.2 | 8 |
| 6.3 | 9 |
| 6.4 | 4 (a), 10 (b, c), 9 (d) |
| 7 | 12, 14 step 1 |
| 8 | "The sizes", 12 step 5 |
| 9 | 11, 13 step 1, 14 steps 2 and 5 |
| 10 | 0, 13, 14 |
| 11 | "The files", two builders; 7; "Differences to the spec", row 8 |
| 12 | 1 to 4: 12 steps 1 to 3; 3: 0 step 2; 5: 3; 6: 11 step 1 |
