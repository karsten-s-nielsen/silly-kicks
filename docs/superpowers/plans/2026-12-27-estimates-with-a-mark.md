# The estimated positions with a mark, the exact velocity filter, and the second kick search: implementation plan

> **For the builders:** execute this plan with `superpowers:executing-plans`, in the first builder's session. The second builder gives patch files. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Build the spec in three commits: the code, the record of the data that this code made, the models that were fit from that data (spec 12). A keeper value that rests on an estimated place comes back with a mark. One function gives the share of the players that the camera saw. Free kicks and throw-ins get a second kick search. A removed speed or acceleration has a mark. A stored velocity has equal bits on Windows x86, Linux x86 and Linux arm64. Each fit says what it does with an estimate.

**Architecture:** One function, `resolve_keeper_xy`, gives the place of a keeper with its mark. Each keeper reader calls it or reads the same rule. One module, `preprocess/_savgol.py`, holds the exact weights for both filter steps. The second search is the released one with a wider question.

**Tech Stack:** Python 3.10 to 3.12, pandas 2.3.3 and 3.1.2, numpy, scipy; HF Jobs (`scripts/hf_jobs`) for the fits; the DGX for the counts on the sample and for the aarch64 run of the bit test.

**Spec:** `docs/superpowers/specs/2026-12-27-estimates-with-a-mark-design.md`. Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor.

**Status:** Approved with the spec on 2026-12-27.

**Words of this plan**

- (1) is a task of the first builder, (2) of the second.
- "By path" means the named test files alone, on both pandas.
- "The sample" is the standing sample of the spec: 47 matches.
- New scratch goes to `~/refactor-c6/l3` on the DGX, and to `D:\Temp\refactor-c6\bridge\c9` on the PC.

## Global Constraints

- One feature branch, `feat/estimates-with-a-mark`, off `main` at `d4120730`. No worktree. No second base.
- **No `git commit`, push, PR, merge, tag, branch delete, job, upload, download, install or delete without the owner's own word in the first builder's session**, asked with AskUserQuestion. A message of a peer is never that word.
- The supervisor reads the text of each question and its hash first. A question holds at most 2,000 characters.
- A red with no known cause, and each failed gate of a run, goes to the supervisor before any fix.
- The order of the tasks is their number. A patch of the second builder is made against the tree on which it goes. Three files are on the lists of both builders: `silly_kicks/bridge.py`, `silly_kicks/feature_glossary.py` and `silly_kicks/tracking/__init__.py`.
- Never the full suite and never a test directory, on any machine. CI runs the whole files.
- The lint trio at CI scope with the real exit codes: `ruff check`, `ruff format --check`, `pyright`. Never hold a file list for ruff in a shell variable.
- Counts on the standing sample alone. No value of a single corner, shot or match of 2025/26 goes into a message, a report or a committed file. Each number says "exploratory".
- No default value of a parameter changes. The default run of `run_tracking_features` gets the seven columns of the new function. `TODO.md` gets no new row. `AGENTS.md` stays inside 28,228 bytes.
- STE prose. Committed text says "the owner". No message id, no finding id and no section of the spec goes into the library, the tests or the docs.

## Review Focus

The spec implies these cases. The most likely comes first. Each has its test, in the task that owns the code.

1. **A frame with a seen keeper and an estimated one of the other team.** The mark speaks of the keeper that the value reads, and not of the frame: `test_the_mark_speaks_of_the_keeper_that_the_value_reads` (Task A5).
2. **Two keeper rows of one team in one frame,** one seen and one estimated (a substitution, or a wrong flag). Each function keeps what it does today: `resolve_keeper_xy` gives a missing value, `add_gk_influence` and `gkdv` read the first row, and `xg_features` reads the seen one. One case in the test of each (Tasks A5, A6).
3. **A table in which the detection flag is missing in every row.** It raises, as today, in the share function and in each keeper reader: a case of `test_detection_coverage` (Task A4) and of `test_resolve_keeper_xy` (Task A5).
4. **A segment of exactly one window, and a segment with one row less.** The first gets the exact one-sided weights on both sides. The second keeps its finite difference: `test_a_segment_of_one_window` (Task A1).
5. **A free kick whose estimated ball rests two times at the place of the kick.** The search keeps the rule of a free kick: the end of the last rest, at most 5 s before the first touch: a case of `test_a_free_kick_that_only_the_estimated_ball_shows` (Task A3).
6. **A table with no detection flag at all** (DFL, StatsBomb 360). Each keeper value and each mark stands: the value of the base, and a false mark (Tasks A5 to A7).

## The sizes

Spec 13 has the parts with their basis. Most are estimates. **Two stops,** each a count of the branch with `git diff --numstat d4120730`:

| After | Sum of spec 13 for the tasks, library lines | The build stops above |
|---|---:|---:|
| A4 | 270: A1 115, A2 40, A3 15, A4 100 | 338 |
| A7 | 490: the 270 before, and 220 for A5 to A7 | 613 |

The two limits are the sums with one quarter more. The last task with library lines is A10 (4), so the sum is 494. A count above its limit stops the build. The first builder gives the supervisor the measured count, and it goes to the owner as one question.

## Phase A: the code

### Task A1 (1): The exact weights (spec 8)

**Files:** Create `silly_kicks/tracking/preprocess/_savgol.py`. Modify `silly_kicks/tracking/preprocess/_smoothing.py:21`, `:78-82`, `_velocity.py:16`, `:129-132`. Create `tests/tracking/preprocess/test_savgol_exact.py`. Test `tests/tracking/preprocess/test_segment_edge.py`, `test_preprocess_parity.py`, `test_acceleration.py`, `tests/tracking/test_receiver_features.py`, `tests/tracking/test_pressure_bekkers.py`, `tests/tracking/pitch_control/test_fernandez_bornn.py`, `tests/tracking/test_das_kernel.py`, `tests/tracking/test_das_engine_parity.py`.

**Interfaces:** Produces, in `_savgol.py`:

```python
def savgol_weights(window: int, poly: int, *, deriv: int, delta: float, pos: int) -> np.ndarray: ...
def savgol_filter(values: np.ndarray, window: int, poly: int, *, deriv: int = 0, delta: float = 1.0) -> np.ndarray: ...
```

- [ ] **Step 1:** Write one test for each of the four functions of spec 8.5 at the speed 0, with a known answer: `_ball_release_dir` raises `NoReleaseDirectionError`; `_bekkers_tti` of a player at rest at a distance `d` gives the reaction time plus `d / v_max`; the Fernandez-Bornn surface of a player at rest is the same for `vx = 0.0` and `vx = -0.0` and equal at two points at one distance; the time to arrive of the DAS engine is finite in both engines. Expected: they pass on the base.
- [ ] **Step 2:** Write `test_savgol_exact.py`. (a) `test_a_player_at_rest_has_the_speed_0`: a track of 100 frames at one place that no float32 holds exactly gives `speed == 0.0` in each row but the first and the last half window. (b) `test_the_weights_are_the_rounded_rationals`: for the windows 5, 11 and 13 each weight equals the value of a rational solve in the test, and the centred weights are an exact mirror. (c) `test_a_cubic_is_its_own_fit`, within 1e-9, also at the edges. (d) `test_a_segment_of_one_window`. (e) `test_the_bits_are_the_stored_ones`: the sha256 of the bytes of `x_smoothed`, `y_smoothed`, `vx`, `vy`, `speed`, `accel_x`, `accel_y` and `accel` for a fixed input of 10, 25 and 29.97 Hz with a gap and a part at rest. The input is made of integers divided by 8.
- [ ] **Step 3:** Run by path. Expected: (a) red with a residue, (b) and (d) `ModuleNotFoundError`. (e) has no stored hash yet and cannot be red here. Its proof is step 5: the hash of the PC is the hash of the DGX and of each CI leg.
- [ ] **Step 4:** Implement. The weights are cached by their arguments. The module is built new and minimal from spec 8.2 and these tests. The file of the earlier branch (`c9/pd/_savgol.pd.py`) is the oracle for the bits alone: both give the same bytes for the input of (e) and for the made track of `bits.py`. The lines of the module stand in the count of the first stop.
- [ ] **Step 5:** Write the hash of (e) from the PC into the test. Run by path on both pandas on the PC, then the same file on the DGX from the same tree. Expected: all pass on both machines. The two outputs go into the record.
- [ ] **Step 6:** On the DGX, for the sample: the stored `vx`, `vy`, `x_smoothed` and `y_smoothed` of the built tree against those of the base. Expected: the counts of `exact.out` in each group. Another count goes to the supervisor.

### Task A2 (1): The storage type and the mark of a removed value (spec 7, 10.2)

**Files:** Modify `silly_kicks/tracking/schema.py`, `silly_kicks/tracking/preprocess/_smoothing.py:257-258`, `_velocity.py:279-289`, `_guard.py`, `silly_kicks/bridge.py:882-883`, `silly_kicks/reflection.py`, `silly_kicks/feature_glossary.py`. Test `tests/tracking/preprocess/test_plausibility_guard.py`, `test_acceleration.py`, `tests/test_tracking_schema.py`.

**Interfaces:** `FRAME_FLOAT_STORAGE_DTYPE` in `tracking/schema.py`. The column `kinematics_removed` is a category with the tokens `speed`, `acceleration` and `speed_and_acceleration`. The list of tokens has one name in `tracking/schema.py`.

- [ ] **Step 1:** Write the tests: a ball row with 50 m/s² keeps it and has no token; a player row with 50 m/s² has no acceleration and the token `acceleration`; a ball row with 60 m/s and 50 m/s² has no velocity, keeps its acceleration and has the token `speed`; a player row with both has the third token; a row at exactly 40 m/s and a row at exactly 10 m/s² keep their values; the category has the three tokens also in a table with no removed value; the warning names the same sums as the column.
- [ ] **Step 2:** Run by path. Expected: red. The ball row has lost its acceleration, and the column is not there.
- [ ] **Step 3:** Implement. The column stands beside `velocity_source`.
- [ ] **Step 4:** Run by path on both pandas. Expected: all pass, and the tests that read the columns of a frame table by name are green.

### Task A3 (2): The second kick search and the throw-in fault (spec 6)

**Files:** Modify `silly_kicks/spadl/_restart_kicks.py`, and the texts at `silly_kicks/spadl/schema.py:124`, `silly_kicks/spadl/skillcorner.py:296`, `silly_kicks/bridge.py:384`, the head and the text of `restart_kicks` in `silly_kicks/spadl/_restart_kicks.py`, and `docs/context/ingest.md:37-38`. Test `tests/spadl/test_restart_kicks.py`.

- [ ] **Step 1:** Write `test_a_throw_in_kick_is_before_the_touch`: the ball stands on the line in the frame of the touch and moves in after it; `t_kick` is missing. Add the time of the touch given as text and as a float that differs by less than 1 µs. Write `test_a_free_kick_that_only_the_estimated_ball_shows`, crossed and short, and the same for a throw-in: the time of the kick and `kick_estimated`. Add: a free kick with a seen kick keeps its row; a free kick with no possession of its own is not searched. Turn round `test_the_estimated_ball_gives_a_kick_to_a_corner_alone` (`:592`): it now gives one to a free kick and a throw-in too. In the last case of `test_a_throw_in_that_the_ball_does_not_show_keeps_its_limit` (`:582`) the ball gets no place, so that no search can find it.
- [ ] **Step 2:** Run by path. Expected: red, with the time of the touch in the first test and a limit in the others.
- [ ] **Step 3:** Implement. No threshold and no window of a rule changes.
- [ ] **Step 4:** Run by path on both pandas.
- [ ] **Step 5:** On the sample, the actions of the built tree against the base. Expected: 92 rows with a new kick, less the 1 new and the 1 old kick at the first touch, if their throw-ins have no earlier frame. The throw-in that loses its old kick asks the second search too, so 1,349 ask, and the other rows of spec 6.1. Another number has its cause in the record, and it goes to the supervisor.

### Task A4 (2): The share of the players that the camera saw (spec 4)

**Files:** Modify `silly_kicks/tracking/_visibility.py`, `silly_kicks/tracking/__init__.py`, `silly_kicks/feature_glossary.py`. Create `tests/tracking/test_detection_coverage.py`. Modify the registries that name `add_visible_area_coverage`: `tests/tracking/_add_star_catalogue.py`, `tests/tracking/_mirror_entries/misc.py`, `tests/tracking/conftest_id_dtype.py`, `tests/tracking/test_call_convention_registry.py`, `tests/invariants/link_population_registry.py`, `tests/sb360/_entries/_misc.py`, `tests/sb360/_registry.py`, `tests/id_gate/_inputs.py`, `docs/research/sb360_coverage/behaviour_matrix.md`, and the family list of `silly_kicks/tracking/_run_features.py` with its test.

**Interfaces:** `add_detection_coverage(actions, frames, *, links=None) -> pd.DataFrame` with the seven columns of spec 4, and `DETECTION_COVERAGE_SOURCE_VALUES`.

- [ ] **Step 1:** Write the tests, one case each. 10 outfield players with 7 true flags give 0.7. A player with a row and no place counts as not seen. Each side has its own share for a home and for an away action. Two keeper rows of one team give a missing keeper value and do not change the share. A DFL frame gives 1.0 and `all_seen`. A StatsBomb 360 picture gives missing shares and `freeze_frame`. An action with no frame gives `unlinked` and six missing values. An action with no team gives missing shares and keepers, and keeps its answer for the ball. A frame with no outfield row of one team gives a missing share for it. A table with a match of Gradient Sports and a match of the DFL gives each its own answer. `run_tracking_features` gives the seven columns by default. A flag that is missing in every row raises. Actions of two games in one table read their own frames.
- [ ] **Step 2:** Run by path. Expected: `ImportError`.
- [ ] **Step 3:** Implement on the seams that exist: `detected_mask`, `detection_aware_provider`, `resolve_link_positions`, `append_columns_by_action_row`, `nan_safe_enrichment`.
- [ ] **Step 4:** Run by path on both pandas, with the registry tests by path and with `-k add_detection_coverage`.
- [ ] **Step 5:** On the sample, the function of the built tree. Expected: each number of the table of spec 4, for the three providers. Another number has its cause in the record, and it goes to the supervisor.
- [ ] **Step 6 (1):** The first stop of the sizes.

### Task A5 (1): The keeper of one frame (spec 3.1 to 3.3)

**Files:** Modify `silly_kicks/tracking/_provider_visibility.py:223-256`, `silly_kicks/tracking/__init__.py`, `silly_kicks/tracking/utils.py:1811-1830`, `silly_kicks/tracking/_kernels.py:238-355`, `silly_kicks/tracking/features.py:615-900`, `:3540-3970`, `:4050`, `silly_kicks/atomic/tracking/features.py:800-1050`, `silly_kicks/vaep/base.py:120`, `silly_kicks/spadl/utils.py:556`, `silly_kicks/atomic/spadl/utils.py:492`, `silly_kicks/feature_glossary.py`. Test `tests/vaep/test_hybrid_with_tracking.py`, `tests/atomic/vaep/test_atomic_with_tracking.py`, `tests/vaep/test_compute_features_frames_kwarg.py`, `tests/tracking/test_xshot_occurrence_integration.py`, `tests/tracking/test_xcross_attempt_integration.py`, `tests/tracking/test_detection_aware_visibility.py`, `test_gk_detection_gate.py`, `test_gk_detection_gate_synthetic.py`, `test_keeper_position_reader_gate.py`, `test_features_standard.py`, `test_gk_influence_action_coupled.py`, `test_frame_aware_xfns_dup_action_id.py`, `test_position_only_lift.py`, `tests/tracking/_xfn_default_lists.py`, `tests/atomic/tracking/test_features_atomic.py`, `tests/invariants/conftest_id_scalar.py`, `tests/invariants/glossary_emitted_columns.py`, `tests/id_gate/not_yet_exercised.txt` (its line 78 names the old function), `tests/test_public_api_examples.py`.

**Interfaces:** Produces `resolve_keeper_xy(frame_rows) -> tuple[float, float, bool | None]` in place of `resolve_detected_keeper_xy`; the Series functions `pre_shot_gk_reads_estimate(actions, frames)` (standard and atomic) and `gk_influence_reads_estimate(actions, frames)`; the two columns with the same names, nullable `boolean`. In the feature lists the mark is a number: 1.0, 0.0 or missing. Each flavour has one feature function for the mark of the shot, and the position list and the angle list share that object. `VAEP(xfns=...)` takes an object that stands two times once, by identity.

- [ ] **Step 1:** Write `test_resolve_keeper_xy`: seen gives the place and false; estimated gives the place and true; no row, two rows and a row with no place give NaN, NaN, None (the two rows also with one seen and one estimated); a DFL row and a 360 row give the place and false; a flag that is missing in every row raises. Write `test_the_mark_speaks_of_the_keeper_that_the_value_reads`. Turn the tests round that hold "missing" for an unseen keeper: the value is the one of the same frame with the flag true, and the mark is true. Write `test_a_model_fits_and_rates_with_the_mark` beside the fit test of `tests/vaep/test_hybrid_with_tracking.py:237-267`: the same lists, on actions whose mark is 1, 0 and missing; the feature table holds the column of the mark as float with each of the three; `fit` and `rate` give a value for each action. The same test runs with `pre_shot_gk_full_default_xfns` and with the sum of the position list and the angle list, and its twin runs with the atomic lists. Write `test_no_default_list_gives_a_column_two_times` over the lists of `tests/tracking/_xfn_default_lists.py`.
- [ ] **Step 2:** Run by path. Expected: red, with missing values and `ImportError`.
- [ ] **Step 3:** Implement. The document of `add_gk_influence` names the limit of 27.5 m on Gradient Sports. The gate that finds each keeper reader by its code asserts a mark for each, and its list of readers is exact. Its symbols are those of spec 3.5. Read each reason of its list of exceptions against the code of the file. `atomic/tracking/features.py` and `feature_glossary.py` leave the list here, and the four others of spec 3.5 in Task A6.
- [ ] **Step 4:** Run by path on both pandas.

### Task A6 (1): Rest defense, the ghost arms, the decision value and xG, with their summaries, probes and scripts (spec 3.3 to 3.5)

**Files:** Modify

- `silly_kicks/restdefense/_structure.py:74-187`, `_danger.py:57-211`, `_columns.py`, `_compute.py` (also `summarize_rest_defense`, `:370`), `_counterfactual.py` (`_build_provenance` and its columns), `_arms.py` (`_deterrent`), `_probe.py` (`_scored_targets`);
- `silly_kicks/gkdv/_engine.py:49-65`, `:335-416`, `:462-466`, `:474-560`, `:837-890`, `_probe.py:50-68`, `_metric.py`, and the documents of `_arms.py`, `_probe.py:205`, `:280` and `_validate.py:112`;
- `silly_kicks/gk_decision/_reconstruct.py:105-232`, `:334`, `_optionset.py:76-88`, `_columns.py`, `_compute.py:104-150`, `_report.py`;
- the documents alone of `silly_kicks/tracking/_xcross_eval.py:156`, `:195`, `silly_kicks/tracking/_model_eval.py:448` and `silly_kicks/causal/opportunities.py:234`;
- `silly_kicks/xg/_features.py:112-151`, the document of `add_xg` in `silly_kicks/xg/_compute.py`, `silly_kicks/calibration/_features.py:58-108`, `silly_kicks/metric_contracts.py`, `silly_kicks/feature_glossary.py`;
- `scripts/build_gkdv_arm_values.py`, `scripts/validate_gk_decision.py`, `scripts/validate_corners.py:134-148`, `scripts/build_tf60_layer3_arm_values.py`.

Test

- `tests/tracking/test_gk_detection_gate.py`, `test_gk_detection_gate_synthetic.py`, `test_keeper_position_reader_gate.py`, `tests/xg/test_xg.py`, `tests/calibration/test_features.py`, `tests/calibration/test_vaep_brier_objective.py`, `tests/test_metric_contracts.py`, `tests/invariants/glossary_emitted_columns.py`;
- in `tests/gkdv`: `test_engine.py`, `test_engine_scored_frame_keys.py`, `test_engine_framecoords.py`, `test_engine_goal_map_injection.py`, `test_metric.py`, `test_missing_position_sites.py`, `test_probe_dose.py`, `test_provenance_to_targets.py`, `test_arms_batch.py`, `test_xs_probe_wiring.py`;
- in `tests/restdefense`: `test_compute.py`, `test_columns.py`, `test_danger.py`, `test_danger_batch_parity.py`, `test_fov_completeness.py`, `test_liveness.py`, `test_counterfactual.py`, `test_counterfactual_goal_map.py`, `test_arms.py`, `test_probe.py`, `test_layer3_arms_e2e.py`, `test_orientation.py`, `test_purity.py`, `test_id_dtype_invariance.py`, `test_e2e_method.py`;
- in `tests/gk_decision`: `test_compute.py`, `test_optionset.py`, `test_reconstruct.py`, `test_config_report.py`, `test_import_allowlist.py`, `test_report_conservation_reconstruct.py`, `test_reconstruct_sb360_e2e.py`;
- in `tests/scripts`: `test_validate_corners.py`, `test_build_gkdv_arm_values.py`, `test_gk_decision_battery_kernels.py`, `test_build_tf60_layer3_arm_values.py`, `test_validate_xs_probe.py`, `test_tf19_instrument_responsiveness_driver.py`, `test_run_signoff_power.py`.

**Interfaces:** the names of the marks and of `keeper_estimated_share` as in spec 3.3 and 3.4. `rd_gk_deter_reads_estimate` is not `rd_gk_reads_estimate`, because `merge_rest_defense` joins the two tables.

- [ ] **Step 1:** Turn the tests round, one for each function: the value and the mark for an unseen keeper, and the row of today with a false mark for a seen one. `compute_gk_decision_value` holds its conservation: the decisions in equal the scored ones plus each drop reason, and `n_keeper_estimated` is a part of the scored ones. The domain of `gkdv` has no reason `keeper_undetected`, and a keeper with no place keeps its reason. A Gradient Sports keeper who was not seen and has the place 27.5 m gives `rd_gk_line_height` 27.5 and a true mark.
- [ ] **Step 2:** Write `test_a_scored_frame_stays_when_an_estimated_keeper_comes`: a period with seen and estimated keepers in turn, `possession_stride` 5. The scored frames with a false mark are the scored frames of the same table with the estimated keepers dropped. Each fifth estimated frame comes. The same for `select_gkdv_scored_frames`.
- [ ] **Step 3:** Write the tests of the keeper arm of rest defense: an estimated keeper gives the value of the base and a true mark in the provenance and in the table of the arm, and the merged table holds both marks.
- [ ] **Step 4:** Write the tests of the three summaries (spec 3.7) and one test for each line of the two tables of spec 3.5. Each of the three summaries, on a table with no column of a mark, gives the output of the base. The native option set gives a missing mark and a missing share. An option table with no column of the mark gives the decisions of the base and a missing mark. The objective of the calibration fits on a table whose mark is 1, 0 and missing. The manifest of `build_gkdv_arm_values.py` counts a marked frame as `keeper_estimated` and not as scored, and its conservation holds.
- [ ] **Step 5:** `test_rest_defense_byte_identical_to_pre_batch_golden` compares the whole list of columns with a stored file. The file stays. The test compares the columns of the file, and it holds that the one column more is `rd_gk_reads_estimate`.
- [ ] **Step 6:** Run by path. Expected: red, each new test for its own reason.
- [ ] **Step 7:** Implement. The documents of `compute_rest_defense` say how seldom its keeper is seen, and what the limit of 27.5 m does to the depth on Gradient Sports. Those of the keeper arm name the limit too. Those of `gkdv` name the growth of the domain. The document of `add_xg` says that the mark speaks of the keeper too. Those of the two functions of `_xcross_eval.py`, of `substitution_deltas` and of `build_opportunities` say that they read each keeper, seen or estimated. The four other entries of spec 3.5 leave the list of exceptions.
- [ ] **Step 8:** Run by path on both pandas.

### Task A7 (1): The corners (spec 3.1, 3.3)

**Files:** Modify `silly_kicks/corners/_keeper.py` (`_places`, `_reading`, the texts), `silly_kicks/corners/_columns.py`, `silly_kicks/feature_glossary.py:3810-3822`, `scripts/validate_corner_gk.py` (`_work`). Test `tests/corners/test_keeper.py`, `tests/corners/test_corner_column_liveness.py`, `tests/scripts/test_validate_corner_gk.py`, `tests/scripts/test_parity_validate_corner_gk.py`.

- [ ] **Step 1:** Write the tests: enough seen frames and other estimated frames give the reading of the base with `==` and a false mark; too few seen frames and enough frames with a place give the median over all of them and a true mark; too few frames with a place give `keeper_undetected` and a missing mark; an estimated keeper at the Gradient Sports clamp gives `keeper_clamped`; `gk_detected_fraction` does not change.
- [ ] **Step 2:** Run by path. Expected: red at the second case and at the mark.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `scripts/validate_corner_gk.py` keeps seen readings (spec 3.5): the leg with all readings has no filter on the detection today, so it would take estimates. The columns of a moment with a true mark are missing, and so are the change and the displacement. Its test: a toy corner with a true mark at the kick alone keeps its reading at the first touch and loses the others.
- [ ] **Step 5:** Run by path on both pandas.
- [ ] **Step 6:** The second stop of the sizes.

### Task A8: no build

The touch in the air (spec 5) was tested two times and is not built. The number stays, so that the other tasks keep theirs. `silly_kicks/tracking/_ball_contact.py` changes for `is_aerial` alone, by the owner's decision 268 of 2026-12-28 (spec, ruling 11).

### Task A9 (2): The word of each fit (spec 9)

**Files:** Modify `scripts/hf_jobs/registry.py:155-191`, `scripts/hf_jobs/scaffold.py:162`, the 12 `scripts/train_*.py`, `scripts/_two_arm_trainer.py`. Test `tests/scripts/hf_jobs/test_plug_and_play.py`, `test_scaffold.py`, `tests/scripts/test_trainer_time_sources.py`, `tests/scripts/_refit_way.py`.

**Interfaces:** `TrainerAdapter.estimated_positions: Mapping[str, str] | None` with the keys `keeper`, `outfield` and `ball` and the four words of spec 9. For `train_ghost_gk` the field gives them by variant. `None` for a trainer whose data hold no estimate. The key `estimated_positions` in `metrics.json`.

- [ ] **Step 1:** Write the tests: an adapter that names one of `time_sources` and `estimated_positions` and not the other is refused; a word outside the list is refused; `metrics.json` of each trainer with a word holds it; the card of such a model has the line. For `train_ghost_gk` the word of each variant agrees with `_trains_unseen_rows`. For each trainer with the word `left_out` or `learned_not_as_target`: a toy match in which one such row is an estimate gives one training row less.
- [ ] **Step 2:** Run by path. Expected: red.
- [ ] **Step 3:** Read each word of the table of spec 9 against the code of its trainer. A difference goes to the supervisor. `detected_targets_only` of `train_ghost_gk` stays, because it is a part of the token of its extract. The new field goes into no token.
- [ ] **Step 4:** Implement, with the line of the card: the code that writes the card of a fit reads the same field.
- [ ] **Step 5:** Run by path on both pandas. The parity test of each changed trainer runs by path on the DGX.

### Task A10 (1): The player mask of the model test (spec 10.1)

**Files:** Modify `silly_kicks/tracking/_model_eval.py:205-216`. Test `tests/tracking/test_model_eval.py`.

- [ ] **Step 1:** Write a test with player ids as float in one table and as int in the other. Expected: red, the mask names nobody.
- [ ] **Step 2:** Implement with `ids_match`. Run by path on both pandas.

### Task A11 (1): The records and the documents

**Files:** One new ADR for the exact filter. Dated amendments to ADR-069, ADR-109, ADR-143, ADR-146 and ADR-151. `docs/context/tracking-features.md`, `gk-metrics.md`, `gkdv.md`, `rest-defense.md`, `corners.md`, `vaep.md`, `xt-gk.md`, `providers.md`, `trained-models.md`, `conventions-core.md`, `docs/howto/compute-pipelines.md`, `docs/c4/architecture.dsl` with its page, `CHANGELOG.md`, `AGENTS.md` (trade a line for a line), `docs/PRIVATE_CONSUMERS.md` if a path in it changes.

- [ ] **Step 1:** Write them. The old text of a record stays. The new ADR gives the promise of equal bits and its limit (spec 8.4).
- [ ] **Step 2:** The CHANGELOG names each breaking change of spec 14 with the change for a caller and its count. It says that a stored `VAEP` object rates on with the new values, that no error says so, and that it must be fit again. The new ADR and the CHANGELOG name the machine kinds on which the bit test ran.
- [ ] **Step 3:** The note for the lakehouse: the names of the marks, the columns that get values, and the seven new columns of the default run of `run_tracking_features`.
- [ ] **Step 4:** The six context files of spec 3.5 say for which keepers each stored verdict holds.
- [ ] **Step 5:** Run `tests/test_agents_md_budget.py`, the format test of `TODO.md` and the C4 pin test by path.
- [ ] **Step 6:** Raise `_SHARD_SCHEMA_VERSION` in `scripts/materialize_tc3_frames.py`, so that no pass takes a shard of the old filter. It is in commit 1, before the checks.

### Task A12 (2): The count of the built tree

- [ ] **Step 1:** Write the record before the run. **Both trees read the frames, the velocities and the actions that the base made.** So the exact filter and the new kick times are no part of this comparison.
- [ ] **Step 2:** The gate, for each row of the table of spec 3.3, also for the three columns of `_danger.py`, the corners of Gradient Sports and the keeper arm: `goes` is 0, `differs` is 0, and `comes` is the count of the spec. `gkdv` runs at its default stride and at 1. The mark is true at exactly the rows that come, and false at each value of today, but for two outputs. The keeper arm has its values today: its mark is true at the count of spec 3.3. The mark of `xg_features` is the one of the base, or true where the keeper distance comes.
- [ ] **Step 3:** The counts of the summaries (spec 3.4): the number of means that come and that change.
- [ ] **Step 4:** The counts of spec 7 for the removed values, with the velocities of the built tree. A row near a bound can move to the other side with the exact filter. Such a row passes with its number and its cause in the record.
- [ ] **Step 5:** The controls. On the 7 DFL matches each cell of the outputs of spec 3.3 is equal in the two trees, and each mark is false or missing. `resolve_restart_geometry` and `add_restart_coordinates` are equal in the two trees on all 47 matches.
- [ ] **Step 6:** A difference has its cause in the record, and it goes to the supervisor before the reviews.

### Task A13 (1): The checks and the reviews

- [ ] **Step 1:** The lint trio at CI scope. The changed test files by path on both pandas.
- [ ] **Step 2:** The guards of the repository, once, by path, on both pandas: the list comes from the command in `docs/context/ci.md`, and the list and its output go into the record.
- [ ] **Step 3:** The reviews of A, B and the supervisor. One answers file for each. The first builder answers each finding.
- [ ] **Step 4:** One full CI run on a throwaway branch. **Owner's gate.** The bit test of A1 runs on each leg, and the record names the legs. It runs on the DGX from the same tree. Commits 2 and 3 change no library file, so CI alone runs it there.
- [ ] **Step 5:** `/final-review` and `/c4` with a written record.
- [ ] **Step 6:** Commit 1 of three, the code. **Owner's gate**, with the lines by group. The question names the count, three, and the ground of the two others (spec 12). Then the push with a draft pull request to `main`. **Owner's gate.**

## Phase B: the fits

### Task B1 (1): The data of commit 1 and commit 2 (spec 11, 12)

- [ ] **Step 1:** Make `tc3`, `xshot115`, `xshot17` and `xcross_probe` on the DGX from commit 1, in disjoint workers, after its push. `xcross_probe` has the kind `pergame`: `scripts/materialize_tc3_frames.py` makes the two matches of the lock (`--providers gradientsports --match-ids-json`), then `flat_to_pergame` of `scripts/hf_jobs/repackage.py` gives them the folder of each game. That function writes links into the first folder, so both folders stay until the upload is read back.
- [ ] **Step 2:** Compare the old and the new sets: the matches, the rows, and the training rows of each fit of spec 11.2, column by column. A fit with positions alone and 0 changed training rows is not made again. The owner hears these counts before the launch.
- [ ] **Step 3:** Write the campaign file with the fits of spec 11.2 and the gates of their last fits.
- [ ] **Step 4:** The upload of the four sets. **Owner's gate.** Then `datasets record` writes `scripts/hf_jobs/datasets.lock.json`.
- [ ] **Step 5:** The comment above `[datasets.corners]` in `scripts/hf_jobs/datasets.toml`: the three things that the set does not hold: the exact filter, the mark of a removed value, and the new kicks of free kicks and throw-ins. The CHANGELOG entry.
- [ ] **Step 6:** Run by path: `tests/scripts/hf_jobs/test_datasets_lock.py`, `test_hf_per_model_characterization.py` and the test of the campaign files.
- [ ] **Step 7:** One full CI run on a throwaway branch. **Owner's gate.** `/final-review` and `/c4` with a written record.
- [ ] **Step 8:** Commit 2 of three, the record of the data. **Owner's gate.** Then the push. **Owner's gate.** The draft pull request gives the pushed commit its CI run, which the launch needs.

### Task B2 (1): The fits and commit 3 (spec 11, 12)

- [ ] **Step 1:** The preflight, the launch and the retrieve, from commit 2. **Each an owner's gate.** A failed check or job stops there, and its log goes to the supervisor.
- [ ] **Step 2:** Adopt the models that pass. Run the changed test files by path. A model that fails a gate does not ship: the run stops, the shipped model stays, and the failure goes to the owner. No second fit with a changed gate.
- [ ] **Step 3:** The reviews of the fitted part by A, B and the supervisor.
- [ ] **Step 4:** The upload of the models of the Hub with their cards. **Owner's gate.** Then their new commit ids go into `silly_kicks/_hub_revisions.py`, so commit 3 holds them (ADR-149).
- [ ] **Step 5:** One full CI run on a throwaway branch. **Owner's gate.** `/final-review` and `/c4` with a written record.
- [ ] **Step 6:** Commit 3 of three, the models. **Owner's gate.** Then the push. **Owner's gate.**

## Phase C: the release

- [ ] **Step 1:** The merge, the tag and the release, each on the owner's word, the tag after a green CI of `main`.
- [ ] **Step 2:** The check of the Hub on the released commit, on the owner's word.

## Self-check of this plan against the spec

| Spec | Task |
|---|---|
| 3.1, 3.2 | A5 |
| 3.3 | A5, A6, A7, A12 |
| 3.4, 3.5 | A6, A7 step 4, A11 step 4, A12 step 3 |
| 3.6 | no build. A12 step 5 holds that nothing changes |
| 3.7 | A5, A6, A7 |
| 4 | A4 |
| 5 | no build. `_ball_contact.py` changes by decision 268 alone |
| 6 | A3 |
| 7 | A2, A12 |
| 8 | A1, A13 step 4 |
| 9 | A9 |
| 10 | A10, A2 |
| 11 | A11 step 6, B1, B2 |
| 12 | A13, B1, B2, C |
| 13 | A4 step 6, A7 step 6 |
| 14 | A11 |
