# W4: The hot spots (H7, H9-H14, M1-M4, L1-L4, O16) with their oracles

Master plan: `../2026-11-20-release-refit-4144-plan.md` (its Global Constraints apply). Spec 5.3, 5.8, 5.8b, 9; audit sections 3, 8b, 11, 12.

## The oracle pattern (every task here)

Each optimization keeps today's implementation as a test-only oracle and proves bit-equality at two scales:
- **Fixture scale, in the repository:** `tests/oracles/_reference/<name>.py` holds today's implementation, copied from `main` (`6eee84ce`) with a header line that names its source and its finding. A test `tests/oracles/test_<name>_oracle.py` runs the old and the new implementation on the committed fixtures and asserts equal output (values, dtypes and index, `pd.testing.assert_frame_equal(..., check_exact=True)`). A mutation test flips one value in the new output and asserts the comparison fails (the oracle has teeth).
- **Production scale, on HF or the DGX (W8):** one ADR-128 pipeline, `scripts/oracles/run_oracle.py`, with one unit per staged match and one comparison per unit, over every match of the oracle's input (spec section 9's table). Its result is one row per match: equal, or the first differing column and row.

The failure rule (spec section 9): an oracle that is not bitwise means the change does not land, the finding stays open, and the owner decides.

The before-measure (N4) of each task comes from W0 Task 0.2 or the audit's section 8b. Each task's after-measure is a paired timing on the same input (3 repeats, the spread stated) in W8.

### Task 4.0: The oracle runner

**Files:** Create `scripts/oracles/__init__.py`, `scripts/oracles/run_oracle.py` (`PIPELINE`, registered; `--oracle <name>`; reads its input through `_driver_sources.read_dataset_*`; units = the staged matches), `scripts/oracles/registry.py` (`ORACLES: dict[str, OracleSpec]` with `old`, `new`, `input`, `compare`). Test: `tests/scripts/test_run_oracle.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_every_oracle_is_registered` (each `tests/oracles/_reference/*.py` has a registry entry); `test_runner_reports_the_first_difference`; `test_runner_passes_on_equal_output`; `test_runner_is_a_registered_pipeline` (`test_compute_contract` population).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 4.1: Vectorized ghost-GK feature build (H7; the ghost-GK serve family of H11)

**Files:** Modify `silly_kicks/tracking/_ghost_gk.py:931` (`_extract_all_ghost_gk_features`; the per-frame loop at `:1038-1129`, `iterrows` at `:1050`). Oracle reference: `tests/oracles/_reference/ghost_gk_features.py`. Test: `tests/oracles/test_ghost_gk_features_oracle.py`.

- [ ] **Step 1: Write the failing oracle test** on the ghost-GK fixtures (SC, GS, idsse) with the O21 filter off on both sides (spec section 9).
- [ ] **Step 2:** Run it against an unchanged module with the new path stubbed to raise. Expected: FAIL.
- [ ] **Step 3:** Implement: a per-period array build with `group_rows` (ADR-068), array lookups for score and phase (the three-argument callbacks of W1 Task 1.10), and a carrier array. Keep the `assert_subquadratic_growth` guard (ADR-073).
- [ ] **Step 4:** Run the oracle test and `tests/tracking/test_ghost_gk*.py` by file path. Expected: PASS.

### Task 4.2: The Kalman kernel (H10)

**Files:** Modify `silly_kicks/tracking/preprocess/_kalman.py:31` (`kalman_ca`: a numba kernel of the same algorithm, the ADR-076 pattern with a `SILLY_KICKS_KALMAN_FORCE_NUMPY` switch). Oracle reference: `tests/oracles/_reference/kalman_ca.py`. Test: `tests/oracles/test_kalman_ca_oracle.py`, `tests/tracking/preprocess/test_kalman.py`.

- [ ] **Step 1: Write the failing tests:** the oracle on the preprocess fixtures (NaN runs, a period gap, a single sample); `test_kalman_force_numpy_switch`; `test_kalman_kernel_is_cached` (numba `cache=True`).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). Production scale: every staged match, on the DGX (pining, O5), before commit 1 (W8 step 1).

### Task 4.3: The `run_tracking_features` families (H11)

One sub-task per family, in the order of their profiled cost (audit 8b, SkillCorner match `1021404`). Each sub-task reads the family's top functions from `~/refit144/prof/p2/blank_skillcorner.prof` first (tottime, the family's module), names its target loop in the progress ledger, then follows the oracle pattern.

| Sub-task | Family | Module | Profiled cost | Target named by the audit |
|---|---|---|---|---|
| 4.3a | OBSO precompute | `tracking/_obso.py` (`compute_obso_surface`, `:196`) | 107.8 s | per-call pandas work |
| 4.3b | pitch-control cache | `tracking/pitch_control/` (`PitchControlCache`) | 90.0 s (96,196 surface calls, 36,274 computes, 63.7 s spearman) | the per-call surface work; the batch path `compute_pitch_control_batch` (ADR-103/105) |
| 4.3c | cover shadows | `tracking/features.py:4113` (`add_cover_shadows`) and the atomic twin `atomic/tracking/features.py:1373` | 52.8 s | per-call pandas work |
| 4.3d | id compares in loops | the callers of `id_compat.ids_match` (`:399`) inside family loops | 46.0 s over 202,256 calls; 22.9 M `_canonical` calls | one canonical pass per frame set, outside the loop (ADR-019 stays) |
| 4.3e | elastic sync | `tracking/_elastic_sync.py:764` (`align_events_to_frames`) | 33.4 s (Needleman-Wunsch 7.7 s in pure Python) | the alignment kernel |
| 4.3f | PAUSA | `tracking/_pausa.py:27` | 22.5 s | per-call pandas work |
| 4.3g | player influence | `tracking/_player_influence.py:40` | 19.4 s | per-call pandas work |
| 4.3h | defensive credit | `tracking/defensive_credit/_orchestration.py:73` and the atomic twin | 18.2 s | per-call pandas work |

For each sub-task:
- [ ] **Step 1:** Read the profile; write the target loop in the progress ledger (a note, not a ruling).
- [ ] **Step 2:** Write `tests/oracles/test_<family>_oracle.py` (fixture scale; the family's output columns of `run_tracking_features`, bit-equal, with the mutation test). Run it with the new path stubbed. Expected: FAIL.
- [ ] **Step 3:** Implement. No public signature changes (Hyrum; `docs/PRIVATE_CONSUMERS.md` checked for each private module touched).
- [ ] **Step 4:** Run the oracle test and the family's existing test files by path. Expected: PASS.

Production scale (W8 step 3a and 3b): every match of the stage of record for SkillCorner and idsse; the Gradient Sports matches from the new stage (spec section 9; the stage of record's GS frames have a null `visibility`).

### Task 4.4: H12, the acceptance check reads the stage

The acceptance scripts are re-implemented in W6 Task 6.3. Their `acc_zero` reads the staged frames, not the raw provider cache. Oracle: the check results of the stage read equal those of the raw rebuild on the 118 SkillCorner matches (DGX, W8 step 3b). Before-measure: 40.0 s wall per match (audit 8b).

- [ ] **Step 1:** Write `tests/research/test_acc_zero_reads_the_stage.py`: the check takes a stage root and never opens the pining cache (a fake cache path that raises on open).
- [ ] **Step 2-4:** Run (FAIL), implement in W6 Task 6.3, run (PASS).

### Task 4.5: The contact detection pass (H14)

**Files:** Modify `silly_kicks/tracking/_ball_contact.py` (`detect_ball_contacts` `:360`: array lookups in place of `_frame_index.get` per candidate frame), `silly_kicks/corners/_encode.py:30` (`_nearest_frame_xy` vectorized). The acceptance script computes contacts once per match and passes them (W6 Task 6.3). Oracle reference: `tests/oracles/_reference/ball_contact.py` (taken after W5 Task 5.4, so F3 is applied on both sides: spec section 9). Test: `tests/oracles/test_ball_contact_oracle.py`, `tests/oracles/test_nearest_frame_oracle.py`.

- [ ] **Step 1:** Write the two oracle tests (the contact fixtures; the corner fixtures). Run with the new path stubbed. Expected: FAIL.
- [ ] **Step 2:** Implement.
- [ ] **Step 3:** Run them and `tests/tracking/test_ball_contact*.py`, `tests/corners/test_encode.py` by path. Expected: PASS.

### Task 4.6: The corner jobs read the corner dataset (H13, O25, O26)

**Files:**
- Modify: `scripts/build_corner_routines.py`, `scripts/validate_corners.py` (each becomes an ADR-128 `PIPELINE` that reads the corner dataset through `_driver_sources.read_dataset_*`; the `pining_source` path leaves; `with_velocity=False` stays the dataset's transform)
- Create: `scripts/stage_corners.py` (the DGX staging of the corner dataset: all 1,243 corner refs, position smoothing, no velocity step, K disjoint workers into one generation; the `gi_events` part as a derived table of the fields the corner jobs read, O53)
- Modify: `scripts/hf_jobs/datasets.toml` (the corner dataset's entry, filled in commit 2), `scripts/hf_jobs/registry.py`
- Test: `tests/scripts/test_build_corner_routines.py`, `tests/scripts/test_validate_corners.py`, `tests/scripts/test_stage_corners.py` (new)

- [ ] **Step 1: Write the failing tests:** `test_build_reads_the_corner_dataset_not_pining` (a fake pining source that raises); `test_validate_reads_the_corner_dataset_not_pining`; `test_stage_corners_frames_equal_the_raw_rebuild_columns` (the columns the corner code reads, on a fixture: `x`, `y`, `x_smoothed`, `y_smoothed`, the ids, `frame_id`, `period_id`, `is_ball`); `test_stage_corners_gi_events_equal_the_raw_fields` (B RF4-PLAN-20, O53: on a fixture GI events file, the derived table equals the raw file on the fields that the corner jobs read, values and dtypes: `event_type`, `period`, `minute_start`, `second_start`, the inputs of `gi_possession_times`, `scripts/validate_corners.py:280`; the test names this field list once, and a second test, `test_corner_jobs_read_only_the_derived_gi_fields`, runs `gi_possession_times` on the derived table and on the raw file and asserts equal output, so a new field read by the jobs fails it); `test_stage_corners_uses_k_disjoint_workers_into_one_generation`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). The production oracle (W8 step 3b, on the DGX): the frames each job reads, then the build output (run encodings, fitted GMM / NMF parameters) and the validate output, byte-equal to the raw rebuild over every corner ref, with F3 applied on both sides.

### Task 4.7: The DFL position parse (M4, O26)

**Files:** Modify `silly_kicks/providers/sportec/parse.py:444` (`_parse_positions_xml`, vectorized; the event block stays as it is, bar A9). Oracle reference: `tests/oracles/_reference/dfl_positions.py`. Test: `tests/oracles/test_dfl_positions_oracle.py`.

- [ ] **Step 1-4:** The oracle pattern on the committed DFL fixtures. Production scale: every idsse match in the pining cache, on the DGX, before commit 1.

### Task 4.8: The receiver loops (M3)

**Files:** Modify `scripts/_receiver_validation.py:95`, `scripts/train_receiver_model.py:166` (no `iterrows`; the ids stay from the action columns, R68). Oracle reference: `tests/oracles/_reference/receiver_extract.py`. Test: `tests/oracles/test_receiver_extract_oracle.py`.

- [ ] **Step 1-4:** The oracle pattern. Production scale: the receiver extract and pool outputs over the stage.

### Task 4.9: The win-probability fit (H9) and the chronological strength (L4)

**Files:** Modify `scripts/train_win_probability.py:134-138` (L4: no `iterrows` over the date blocks). H9: from W0 Task 0.2's code analysis, the `fit` splits into units only if the split's oracle is bitwise; otherwise it stays one unit and its cost goes into the record. Test: `tests/oracles/test_chronological_strength_oracle.py`; for H9, `tests/oracles/test_win_probability_fit_split_oracle.py` only if a split is planned.

- [ ] **Step 1-4:** The oracle pattern for L4 on the sb_open fixture.
- [ ] **Step 5 (H9):** From W0 Task 0.2's analysis: if a split of the `fit` is possible, write its oracle test first, then the split; a split that is not bitwise does not land, the finding stays open, and the owner decides (spec section 9). If no split is possible, H9 goes to the owner with the analysis and the fit's measured time, and he rules; the session does not decide it.

### Task 4.10: The action-time loops (M1, L1, L2, L3)

W1 writes these forms from the start (W1 Tasks 1.6 and 1.10). Their oracle is the old branch's implementation (`d6bb375b`), because these are optimizations of approved behaviour. No file of the old branch enters the new tree (O6): the oracle runs the old implementation from a checkout of `d6bb375b` outside the tree, as the old-test job does (O35). Files: `scripts/oracles/run_oracle.py` gains `--old-checkout <commit>` (the runner clones that commit into a folder outside `/work` and runs the old side in its own process with that whole checkout, and only it, on `PYTHONPATH`: the old `_action_time.py` imports `is_time_unmeasured`, `restart_kind`, `_RESTART_KINDS` and other old helpers, so the old side is the whole old implementation, not one old file on the new helpers; each side writes its output as parquet, and the runner compares the two files); `scripts/oracles/registry.py` entry `action_time` with `old = "d6bb375b"` and the entry point `silly_kicks.tracking.sync_action_times`. Before each run, a reachability check fetches `d6bb375b` from `origin` (today only `origin/feat/release-refit-144` holds it); if it cannot be fetched, the run stops and the owner decides (a tag is his gate). Test: `tests/scripts/test_run_oracle.py::test_old_checkout_is_outside_the_tree`, `::test_old_side_runs_the_whole_old_checkout_in_its_own_process`, `::test_unreachable_old_commit_stops_the_run`.

- [ ] **Step 1:** Write the two runner tests. Run. Expected: FAIL.
- [ ] **Step 2:** Implement `--old-checkout`. Run. Expected: PASS.
- [ ] **Step 3:** The oracle runs at production scale on every staged match (W8 step 3b); there is no fixture-scale copy of this oracle in the tree.

### Task 4.11: The fixture extractor on the approved path (O16)

**Files:** Modify `scripts/extract_provider_fixtures.py` (the Databricks path leaves; the fixtures come from pining or the staged Hub datasets). Test: `tests/scripts/test_extract_provider_fixtures.py`.

- [ ] **Step 1: Write the failing tests:** `test_no_databricks_reference` (no `databricks` import, name or env var in the file); `test_committed_fixtures_regenerate_byte_equal` (each fixture the script makes, from the approved path, equals the committed file, or the test names the difference with its cause).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 4.12: The ELASTIC alignment loops (H15, O54)

W0 measured it (`~/refit144/w0/m1_idsse_top.out`, at `d6bb375b`; the function is `main`'s): on idsse, `align_events_to_frames` is 98 % of `sync_action_times`, 9.4 s per match. Inside `_detect_candidate_frames` (65 %): a per-row `canonical_id_series` (23,240 calls, 51 %) and a per-row `.loc` write (23,241, 17 %); `_build_frame_lookups` 17 %.

**Files:** Modify `silly_kicks/tracking/_elastic_sync.py` (`_detect_candidate_frames`: the id columns canonicalized once per call, not per row; the per-row results collected in arrays and written once; `_build_frame_lookups`: one grouped pass), every output bit-equal. Create `scripts/oracles/h15_elastic.py` (A PLAN-A-15, C R4144-SPEC-38: the old side is the branch's `_elastic_sync.py` after W1 Task 1.14 and before this task, copied to `tests/oracles/_reference/elastic_sync.py` at the start of this task with a header line that names its source and H15; its sha256 goes into the progress ledger. This is the one exception to the `main` copy of the pattern of Task 4.0: W1 Task 1.14 changes the goal termination of this file first, so a copy from `main` would put that change on one side only. W1 Task 1.14's goal termination equals `d6bb375b`'s by its own test; the new side is the library; it compares the `align_events_to_frames` output of both, every column, NaN-equal, bitwise). Test: `tests/tracking/test_elastic_sync.py`, `tests/oracles/test_h15_elastic.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_candidate_frames_canonicalize_ids_once` (a call counter on `canonical_id_series`: a fixed number of calls per call of `align_events_to_frames`, not one per row; the ADR-073 guard `assert_subquadratic_growth`, registered in `SCALE_GUARDED`); `test_h15_oracle_bitwise_on_the_idsse_fixture` (old and new outputs equal on the committed idsse fixture); `test_h15_oracle_bitwise_on_a_period_with_an_own_goal` (the fixture with one own goal on `bad_touch` in a period, so a goal-rule mismatch between the two sides would show); `test_h15_reference_is_the_branch_file_before_h15` (the reference file's body sha256 equals the value in its header line, which the progress ledger records); `test_h15_oracle_mutation_fails` (a one-ulp change of the new side fails the oracle).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). Production scale: W8 Task 8.3 Step 3, every idsse match of the stage of record (spec 9).
