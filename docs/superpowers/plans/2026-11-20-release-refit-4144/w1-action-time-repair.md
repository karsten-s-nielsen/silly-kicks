# W1: The action-time repair and the shoot-out rules, built fresh

Master plan: `../2026-11-20-release-refit-4144-plan.md` (its Global Constraints apply). Spec section 6 and section 4.

**What this workstream builds.** The behaviour of the approved action-time repair (spec r15 `2026-11-18-action-time-repair-design.md`, ADR-135) and of the later rulings R61-R108, written fresh under TDD on `main`. No code of the old branch is copied (O6). The old branch at `d6bb375b` is a reference for what the approved code did; the tests are written new.

**The record plan.** The approved plan of the old cycle, `docs/superpowers/plans/2026-11-18-action-time-repair-plan.md` at `d6bb375b`, is carried into commit 1 as a record (W1 Task 1.0). Its Tasks 1-13 are the code tasks of this workstream; their Files, Produces and test lists are binding, with the overrides below. Its Tasks 14-17 are replaced by W2, W7 and W8 (the overrides say how).

## Overrides of the record plan (each names the ruling)

- **Branch and commits (O3, O6, O33):** branch `feat/release-refit-4144` from `main`; no amend of an old C1; no keep ref; no commit per task. The record plan's "commit 1 / 2 / 3 / 4" become this cycle's 3 commits (W8). Its interim-tree rules (pre-repair bundles until the adoption; `PredatesDeclaredConstantWarning` not an error until then) hold until commit 3, the adoption, which takes the record plan's commit-4 strict state. The wheel bundles of the five models with the `detection_off` switch carry no recipe record in commits 1 and 2: they load with `PredatesDetectionMaskWarning` and score as on `main` (O45; W5 Task 5.6c), so the detection rules change no test of those commits for them.
- **The SkillCorner ball flag (O46):** the record plan's Task 6 change of `silly_kicks/tracking/skillcorner.py:268` (the ball `visibility` from `is_detected`) is written with `ball_is_detected` required from the start, not optional; W5 Task 5.6d holds its tests (`test_ball_is_detected_is_required`), the callers and the fixtures. The record's test `test_ball_visibility_without_the_flag_stays_null` is not written (ledger: PART O46); `test_ball_visibility_from_the_feed_is_detected_flag` holds.
- **Test runs:** each task's tests run by path, never a whole directory. On the DGX for any test that reads data or is heavy (the AI-PC limit), from a clean clone of `main` with the working tree applied (`git diff --binary main | ssh ... 'cd ~/refit144/rk && git checkout -- . && git clean -fdq -e .venv && git apply'`; new files with `git add -N` first).
- **Sizing (O3, the C2 fix):** the record plan's Task 14 line `[campaign.units_per_job_by_stage] "xshot_occurrence/study" = 2` and its "xShot study sizing" paragraph are not built; W2 replaces hand-set sizes. The rest of its Task 14 holds (the 4 campaign tests of spec r15 §4.8, `ship_variant = "public"` on both wheel jobs by R38 and R49, `rule_verdict` / `rule_why`, the adoption-draft line).
- **Records, gate and commit (the record plan's Task 15):** the records move to W1 Task 1.0 and W8; the gate becomes spec section 12 step 1; the A/B review of commit 1 holds (W8).
- **Restage and refit (the record plan's Tasks 16-17):** W8 steps 3b-10.
- **The corner run on the DGX (the record plan's Tasks 16-17):** replaced by the corner pipelines on HF that read the corner dataset (O25, O32; W4 Task 4.6, W6).
- **F3 (O20, O22, O28):** the record plan's Task 9 (corners) and Task 12 run before W5 Task 5.4 changes `_attribute`; their tests pin the action-time behaviour, not the contact rule.

### Task 1.0: The records

**Files:**
- Create (from `d6bb375b`, one header line, then the body byte-equal): `docs/superpowers/specs/2026-11-18-action-time-repair-design.md`, `docs/superpowers/plans/2026-11-18-action-time-repair-plan.md`, `docs/superpowers/specs/2026-11-17-release-refit-delta-design.md`, `docs/superpowers/plans/2026-11-13-xshot187-refit-plan.md`, `docs/research/action-time-repair/reader-sweep.md`.
- Modify: `docs/superpowers/specs/2026-11-12-corpus-widening-design.md` (the 10 insertions and 2 deletions of `git diff 6eee84ce d6bb375b -- <file>`, as a record of the ruled amendment).
- Test: `tests/test_requirement_records.py` (new).

The header line is: `> Record of the approved requirement, from d6bb375b; normative for 4.144.0 through docs/superpowers/specs/2026-11-20-release-refit-4144-design.md section 4.`

- [ ] **Step 1: Write the failing test** `test_requirement_records_are_byte_equal_to_their_source`: for each record path, the file without its first line equals `git show d6bb375b:<path>` (read from a fixture list of sha256 values of those bodies, not from git at test time), and the first line is the header line.
- [ ] **Step 2:** Run `pytest tests/test_requirement_records.py -q`. Expected: FAIL (files missing).
- [ ] **Step 3:** Write the records.
- [ ] **Step 4:** Run it again. Expected: PASS.

### Tasks 1.1-1.13: The record plan's Tasks 1-13

One task each, in the record plan's order: 1 the `time_source` column; 2 every converter emits it; 3 one goal predicate; 4 SkillCorner derived restart and penalty rows; 5 the idsse penalty row (with R63 and R64); 6 the time step (`sync_action_times`); 7 stoppage spans with the kick mapping; 8 restart enrichment; 9 corners; 10 score and phase lookups; 11 action-window readers; 12 shot-time readers and the producer; 13 the pre-repair bundle warning.

For each:
- [ ] **Step 1:** Read the record plan's task text and the spec r15 sections it names. Read the old branch's diff for those files (`git diff 6eee84ce d6bb375b -- <files>`) as a reference for intent only.
- [ ] **Step 2:** Write the record plan's tests, each named as in the record plan. Run them by path. Expected: FAIL for the reason the test names.
- [ ] **Step 3:** Implement to the record plan's Produces block (the exact names and signatures there: `TIME_SOURCE_VALUES`, `is_order_only`, `is_time_unmeasured`, `restart_kind`, `goal_mask`, `owngoal_mask`, `infer_restarts`, `infer_penalties`, `restart_gaps`, `sync_action_times`, `skillcorner_stoppage_spans(..., kicks=...)`, the three-argument lookup callbacks). Every hot path is written to the audit's findings from the start (no rescan in a loop, no per-row `.loc`): Rule 2 builds its ball frames once per (game, period) (M1); `restart_gaps` takes the conversion out of its loop (L1); Rule 1 is one merge (L2); `score_of` uses a numpy view (L3).
- [ ] **Step 4:** Run the task's tests by path and the existing tests of the files it changes, by path. Expected: PASS. Ledger each moved pin with its old value, new value and reason.

The M1, L1, L2 and L3 forms have their own oracle against the old branch's implementation in W4 Task 4.10, because these four are optimizations of approved behaviour.

### Task 1.14: The game state and the goal rule everywhere (R83, R88, R92, R96, R98)

**Files:** Modify `silly_kicks/spadl/utils.py` (`add_game_state`, `goalscore`), `silly_kicks/atomic/spadl/utils.py` (the atomic twin), `silly_kicks/vaep/formula.py` (the two formula functions), `silly_kicks/coordination/_windows.py` (the event windows), `silly_kicks/tracking/_elastic_sync.py` (the goal termination), `silly_kicks/atomic/spadl/base.py` (the atomic conversion), `silly_kicks/match_outcome/_compute.py` (the census). Tests: `tests/spadl/test_add_game_state.py`, `tests/spadl/test_goalscore.py`, `tests/vaep/test_formula.py`, `tests/tracking/test_elastic_sync.py`.

- [ ] **Step 1: Write the failing tests:** for the places that change no output today (the coordination event windows, the atomic conversion, the match-outcome census): `test_coordination_event_windows_use_goal_mask` (`tests/coordination/test_windows.py`), `test_atomic_conversion_uses_goal_mask` (`tests/atomic/test_atomic_spadl_base.py`), `test_match_outcome_census_uses_goal_mask` (`tests/match_outcome/test_compute.py`), each with a mutation probe: a local copy of the written-out rule that differs on an own goal on `bad_touch` makes the test fail. Then `test_add_game_state_penalty_goal_counts`, `test_add_game_state_direct_freekick_goal_counts`, `test_add_game_state_owngoal_on_bad_touch_counts_for_the_other_team`, `test_add_game_state_shootout_kick_does_not_change_the_state`, `test_add_game_state_team_ids_of_mixed_dtype_give_one_side` (R96: `363`, `363.0`, `"363"` through `id_compat`); `test_goalscore_owngoal_on_bad_touch`, `test_goalscore_counts_no_period_5_goal` and its atomic twin; `test_formula_<each of the two>_owngoal_on_bad_touch`; `test_elastic_goal_termination_reads_goal_mask` (R98: the old check read `result_name`, which converter output does not carry); `test_elastic_goal_termination_equals_the_old_branch` (spec 9, H15 row; C R4144-SPEC-38: on a fixture with an own goal on `bad_touch`, a penalty goal and a period-5 shoot-out kick, `align_events_to_frames` of the branch equals that of `d6bb375b`'s `_elastic_sync.py`, run from a checkout outside the tree by the W4 pattern of `w4:108`; so the old side of the H15 oracle, the branch's file after this task, carries the approved goal termination).
- [ ] **Step 2:** Run them by path. Expected: FAIL.
- [ ] **Step 3:** Each place reads `goal_mask` / `owngoal_mask` of `spadl/_goals.py`; team masks through `id_compat`, each once.
- [ ] **Step 4:** Run them and the existing test files of each changed module, by path. Expected: PASS. Record the caller search (`git grep` over `silly_kicks/` and `scripts/` for a written-out goal rule) in the progress ledger: no place is left. Record the search that no campaign model reads `goalscore` or the formula.

### Task 1.15: The gradientsports shoot-out in period 5 (R89, R93)

**Files:** Modify `silly_kicks/spadl/gradientsports.py`. Test: `tests/spadl/test_gradientsports_shootout.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_rows_after_period_4_end_with_a_penalty_become_period_5`, `test_period_5_time_is_from_the_first_shootout_event`, `test_period_5_rows_have_no_location`, `test_more_than_one_distinct_position_warns`, `test_a_callers_period_5_has_no_location`; guards: `test_in_match_penalty_before_end_stays`, `test_no_end_marker_changes_nothing`, `test_rows_after_end_without_penalty_stay`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 1.16: The match-outcome and win-probability shoot-out rules (R99-R108)

**Files:** Modify `scripts/hf_jobs/headtohead.py` (incl. `_public_eval_match_outcome`, R105), `scripts/train_win_probability.py`, `scripts/train_match_outcome_dependence.py`, `scripts/validate_match_outcome_calibration.py`, `silly_kicks/win_probability/{_compute,_model,_state}.py`, `silly_kicks/match_outcome/_compute.py`, `silly_kicks/feature_glossary.py` (R108), `scripts/hf_jobs/floor.py` (the acceptance gates of R103 and the fit check of R106). Tests: the test files of each module, by path; `tests/scripts/test_train_match_outcome_dependence.py`, `tests/scripts/hf_jobs/test_floor.py`.

- [ ] **Step 1: Write the failing tests**, one per ruling:
  - R99 / R105: each of the five scripts reads `goal_mask` / `owngoal_mask` (a shoot-out goal, an own goal on `bad_touch`);
  - R100 / R104: the label of a match decided on penalties is a draw, in the library;
  - R103 / R106: the refit of `match_outcome_dependence` passes its acceptance gates; the fit check is the direct optimum check of rho (the honest fit check of R106), and a moved rho beyond the tolerance fails;
  - R107: a shoot-out row's win-probability values are the end state, with `win_prob_leverage` 0;
  - R108: the `win_prob_leverage` glossary entry states the change of the win probability.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). The old branch's tests of these files (the 420 ledger rows) are the reference list of behaviours; each one has a new test here or is in the O35 run (W6 Task 6.7).

### Task 1.17: Fixtures, ids, the revision gate, the pandas floor (R64-R68, R76)

**Files:** as the record plan's Task 15 first item and Task 5 name them: `tests/_idsse_fixtures.py`, `tests/test_idsse_fixture_path.py`, `tests/tracking/test_match_context_revision_gate.py` with `tests/tracking/_match_context_probe.py`, `scripts/train_receiver_model.py` and `scripts/_receiver_validation.py` (R68), `scripts/build_idsse_per_period_fixture.py` (R64); the pandas floor: `silly_kicks/_pandas_compat.py`, `tests/test_pandas_floor_compat.py`, `tests/tracking/test_pandas_floor_reads.py`, `tests/test_ci_pandas_floor_wired.py`, the CI job (R76: "Let CI run it").

- [ ] **Step 1: Write the failing tests** named in the record plan (`test_candidate_rows_keep_the_actions_id_dtype_on_an_all_numeric_table` for both strategies, `test_trajectory_weak_labels_keep_the_actions_id_dtype_on_an_all_numeric_table`, the revision gate with its mutation teeth, the fixture path pin, the generator test of R64) and the pandas-floor tests (R75, R79, R80: the 4 sites of `add_pre_shot_gk_context`, a red test each). Also R72: the three older e2e failures, each fixed in its own file (the causal `test_run_with_fake_loader` on the ADR-052 seam; the rest-defence `test_e2e_sb360_open_method` by the keeper-resolver library fix; the bekkers mirror test for two providers); and R74: the autouse guard in `tests/conftest.py` that restores `statsbombpy.config.OPEN_DATA_PATHS` after each test, with a test that a leaking test is caught.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 1.18: The research scripts and the clean-text rules (R84, R85, R90, R91)

**Files:** `docs/research/action-time-repair/scripts/*.py` (the 18 scripts are written fresh as ADR-128 pipelines in W6 Task 6.3; this task holds their text rules), `tests/test_research_artifacts_carry_no_ids.py` (R90: reads the `.py` files under `docs/research/`).

- [ ] **Step 1: Write the failing tests:** the local-path gate fails on a research `.py` file with a home path, a user name or a hard-coded input root (R84, R90); a test that no file this release adds names a bar, a ruling, a reviewer finding or "supervisor" outside the spec, the plans and ADR-135 (R85; equal syntax trees for each changed `.py` file; the CHANGELOG process lines leave at commit 3, R97).
- [ ] **Step 2-4:** Run (FAIL), apply the rules, run (PASS). `r67_mutations.py` is not carried; `a23_penalty_check.py` gets a descriptive name (R91).

### Task 1.20: The content of the old C1 (R4, R10, R20, R21, R24-R26; bars B4, B6; scope items 1-2 of C's directive of 2026-11-17)

The old branch's first commit (C1 of the xshot187 cycle) held work that is not on `main`. It is written fresh here.

**Files:** Modify `scripts/hf_jobs/adopt.py` (the expectation edit of ADR-132 item 10: `adopt` accepts one uncommitted change, `docs/artifacts/manifest.toml`, and in it only the fields `dataset`, `shipped_arm`, `certification`, `corpus` and `expect` of the entries the campaign's instances produce; `verify.json` records `manifest_sha256`), `scripts/hf_jobs/floor.py` (the `retrain` mode of the ADR-130 amendment: public CV parity one-sided, two-sided where a spec has `cv_tolerance`; the rebaseline rule of R25; `REBASELINE_FROM` resolves, R26), the per-provider match-bootstrap bound report of ADR-132 item 5 (R10: `brier_gain_lb`, `log_loss_gain_lb`, their two fractions, `unit`, `draws`, `seed`, `level`, with `n_matches` beside it; reported, no gate), `scripts/build_territory_ranking_census.py` (R24: it declares its real input file), `scripts/hf_jobs/campaigns/tf46_refit.toml` (the dataset declaration and the job modes). Tests: `tests/scripts/hf_jobs/test_adopt.py`, `tests/scripts/hf_jobs/test_floor.py`, `tests/scripts/hf_jobs/test_provider_bound.py` (new), `tests/scripts/test_build_territory_ranking_census.py`.

- [ ] **Step 1: Write the failing tests:** the expectation-edit refusals of ADR-132 item 10 (another path, field, entry or table; a removed field; an undeclared dataset; a value outside spec 7.1's domains; `verify.json` without `manifest_sha256`); `test_retrain_mode_public_parity_is_one_sided`; `test_cv_tolerance_spec_stays_two_sided`; `test_rebaseline_passes_only_inside_tolerance`; `test_rebaseline_from_resolves`; `test_provider_bound_matches_a_reference_computation` (CI: a synthetic two-provider fixture of predictions and labels; the test computes the match-bootstrap bound with its own direct resampling and compares the library's values to 9 decimals; bar B4's real-data check runs in W8 Task 8.1 Step 3b on the DGX: the library's bound on the out-of-fold predictions in `/home/karsten/xshot187/gatecheck/store`, the cross-validation output of the xCross job of `tf46_refit-2a8e5ef` (arms `sc_extended__default` and `sc_extended__position_only`; named in `~/dl-review-xdef/gatecheck_probe.py:12` (the store), `:18` (the run's folder) and `:93-94` (the two arms); `gatecheck_oracle.json` itself names no input), against the values of `~/dl-review-xdef/gatecheck_oracle.json` to 9 decimals, read only, recorded in the ledger) and `test_skill_gates_do_not_read_the_provider_bound`; `test_census_declares_its_input_file`; `test_adopted_artifact_names_its_run_commit` (bar B6).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). The record of each rule is ADR-128, ADR-130 and ADR-132 as amended at `d6bb375b`.

### Task 1.19: The StatsBomb-only artifacts ignore `time_source` (spec r15 §6)

**Files:** `tests/scripts/test_sb_feature_builds_ignore_time_source.py` (new), `tests/scripts/test_open_data_isolation.py` (new).

- [ ] **Step 1:** Write the tests: each `sb_open` and `sb360` job of `tf46_refit.toml` builds equal feature frames with and without `time_source`. Add a mutation shim to the test module: a fixture-scoped monkeypatch that makes one feature builder of each job read `time_source` (a value that differs between `"event"` and an absent column).
- [ ] **Step 2:** Run the test with the shim on. Expected: FAIL (the frames differ). Run it with the shim off. Expected: PASS. The shim stays in the test as its teeth.
