# W5: Finding G, the confidence column, F3 and the retrain switch

Master plan: `../2026-11-20-release-refit-4144-plan.md` (its Global Constraints apply). Spec 5.10 and 5.11; rulings O17-O23, O27-O29, O31, O34, O37, O40-O48, O50.

The port at `tf-46-arm1-clean` `7561f777` (clone `karstenskyt__silly-kicks`, diff against `af03c4bc`, saved at `D:\Temp\xshot187\refit144\g_port.diff`) is a reference only. The code is written fresh under TDD (O6). The port differs from the rulings in four places, and the rulings win: `visibility_native` is required, not optional (O19); its all-null drop at port line 201 does not exist; `confidence` is carried (O29, O34, O37); F3 has no data-profile switch (O22).

### Task 5.1: The shared `detection_confidence` column (O34, O37)

**Files:**
- Modify: `silly_kicks/tracking/schema.py:10` (`TRACKING_FRAMES_COLUMNS` gains `"detection_confidence": "category"`; new `DETECTION_CONFIDENCE_DTYPE = pd.CategoricalDtype(["LOW", "MEDIUM", "HIGH"], ordered=True)`; `TRACKING_CATEGORICAL_DOMAINS` gains it), the ADR-058 cast (`_cast_to_declared_schema`, which uses `DETECTION_CONFIDENCE_DTYPE` for this column), `silly_kicks/reflection.py` (non-geometric), `silly_kicks/feature_glossary.py`, every converter of `silly_kicks/tracking/` (`skillcorner.py`, `sportec.py`, `metrica.py`, `kloppy.py`, `gradientsports.py`: `<NA>` except GS)
- Modify: `tests/test_tracking_schema.py` (`:19` length 21; `:45` the set; `:46` becomes the dtype-and-fill test that keeps `assert "confidence" not in TRACKING_FRAMES_COLUMNS`)
- Test: `tests/tracking/test_detection_confidence.py` (new)

- [ ] **Step 1: Write the failing tests:**
  - `test_detection_confidence_is_in_the_schema_with_the_fixed_dtype`;
  - `test_detection_confidence_is_na_for_providers_without_it` (one per converter);
  - `test_detection_confidence_survives_concat` (Review Focus 3: a SkillCorner and a GS frame, `pd.concat`, the column keeps `DETECTION_CONFIDENCE_DTYPE`, not object);
  - `test_no_reader_writes_detection_confidence` (an AST scan of `silly_kicks/` finds no assignment to the column outside the converters);
  - `test_confidence_name_does_not_return` (the old fence, kept inside the new test of `:46`).
- [ ] **Step 2:** Run both test files by path. Expected: FAIL.
- [ ] **Step 3:** Implement. Memory: an int8 category column, about 1 byte per row.
- [ ] **Step 4:** Run both files and each converter's test file by path. Expected: PASS. Ledger the change of `:19` and `:46` with the reason (O34, O37).

### Task 5.2: The GS converter's required inputs (O18, O19, O29)

**Files:** Modify `silly_kicks/tracking/gradientsports.py` (the input contract `EXPECTED_INPUT_COLUMNS` gains `visibility_native` and `confidence_native`; `VISIBILITY_NATIVE_VALUES = {"VISIBLE": True, "ESTIMATED": False}`; `CONFIDENCE_NATIVE_VALUES = ("LOW", "MEDIUM", "HIGH")`; `visibility` becomes boolean; `detection_confidence` from `confidence_native`; the ball `z_source` per row: `measured` on `VISIBLE`, `estimated` on `ESTIMATED`). Modify `silly_kicks/tracking/schema.py:79-84` (`Z_PROVENANCE["gradientsports"]` becomes per row: the dict entry names the rule, and a helper `z_source_for(provider, frames) -> pd.Series` single-sources it). Test: `tests/tracking/test_gradientsports.py`, `tests/tracking/test_gradientsports_visibility.py` (new).

- [ ] **Step 1: Write the failing tests:**
  - `test_missing_visibility_native_raises` and `test_missing_confidence_native_raises` (at the converter, naming the column);
  - `test_visibility_native_closed_vocabulary` (`"VISIBLE"`, `"ESTIMATED"` pass; a null, `"visible"`, `"UNKNOWN"` raise, each named in the message);
  - `test_confidence_native_closed_vocabulary` (the same for `LOW`, `MEDIUM`, `HIGH`);
  - `test_visibility_is_boolean_from_the_native_flag`;
  - `test_ball_z_source_is_per_row` (`VISIBLE` ball row `measured`, `ESTIMATED` ball row `estimated`);
  - `test_f3_nan_z_measured_keeps_contact` (Review Focus 2) lives in Task 5.4; here `test_visible_ball_with_nan_z_is_measured_with_nan_z`;
  - `test_no_ball_object_gives_no_ball_row` (O27: a record with no ball object; the row count of the frame equals the objects present).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 5.3: GS is detection-aware, and the loader reads the raw flags (O17)

**Files:** Modify `silly_kicks/tracking/_provider_visibility.py:22`, `:27` (GS moves from `_FULLY_OBSERVED_PROVIDERS` to `_DETECTION_AWARE_PROVIDERS`; the fail-loud message names the per-provider remedy), `scripts/_loader_pining.py:1300-1378` (`_build_gradientsports` reads `visibility` and `confidence` of `homePlayers`, `awayPlayers` and `balls` into `visibility_native` and `confidence_native`; never the `*Smoothed` copies). Test: `tests/tracking/test_provider_visibility.py`, `tests/scripts/test_loader_pining_gradientsports.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_gradientsports_is_detection_aware`; `test_detected_mask_on_gs_reads_visibility`; `test_all_null_gs_visibility_fails_loud_with_the_remedy`; `test_loader_reads_raw_not_smoothed` (a fixture record whose `homePlayersSmoothed` flags differ from `homePlayers`: the frames carry the raw ones); `test_loader_carries_confidence`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 5.4: F3 and the contact mark (O20, O22, O23, O28)

**Files:** Modify `silly_kicks/tracking/_ball_contact.py:177-190` (`_attribute(cand_pos, bx, by, bz, zsrc, players, params)`: a ball above `contact_max_z_m` removes a contact only when its `z_source` is `measured`; `detect_ball_contacts` passes `zsrc`; its output gains `contact_z_source`), `silly_kicks/metric_contracts.py` (the contact columns), `silly_kicks/feature_glossary.py`. Test: `tests/tracking/test_ball_contact_f3.py` (new).

- [ ] **Step 1: Write the failing tests:**
  - `test_f3_measured_z_above_limit_removes_contact`;
  - `test_f3_estimated_z_above_limit_keeps_contact` (SkillCorner);
  - `test_f3_nan_z_measured_keeps_contact` (Review Focus 2: a NaN z never removes a contact);
  - `test_contact_z_source_column` (the value of the contact frame; dtype object; in `metric_contracts`);
  - `test_contact_z_source_purity_and_liveness` (`PURITY_ENTRIES`, the liveness gate);
  - `test_no_data_profile_switch` (O22: `_attribute` has no `overhead_active` parameter).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). Then W4 Task 4.5 takes its oracle reference from this state.

### Task 5.5: The fixtures that the required inputs touch

**Files:** `tests/datasets/gradientsports/synthetic_match.json`, `tests/datasets/tracking/gradientsports/{tiny,realistic,medium_halftime}.parquet`, `tests/datasets/tracking/action_context_slim/gradientsports_expected.parquet`, `tests/regressions/extratime/{golden_gs_events_rt,golden_gs_tracking_rt}.parquet`, `tests/regressions/extratime/gs_et/{frames,meta}.parquet`; their generators (`scripts/regenerate_gs_et_native_gk.py` and the generator named in each fixture's README).

- [ ] **Step 1:** For each fixture with a generator: run the generator on `main` and check it reproduces the committed file byte for byte first (AGENTS.md). A fixture with no generator gets one, written first and checked the same way.
- [ ] **Step 2:** Give each generator the two native columns from the source data (the raw GS flags), regenerate, and name the changed columns in the progress ledger.
- [ ] **Step 3:** Run each fixture's test files by path. Expected: PASS.

### Task 5.6: The trainers fit on detected rows; the control switch (O21, O31)

**Files:** Modify `scripts/train_ghost_gk.py:461-486` (the keeper filter: a unit with 0 detected rows is reported with its count and kept, not skipped silently), `scripts/train_ghost_outfield.py`, `scripts/train_receiver_model.py`, `scripts/train_xcross_attempt.py`, `scripts/train_xshot_occurrence.py`, and `silly_kicks/tracking/utils.py:1386-1390` (the keeper-row drop for a detection-aware provider), each with one parameter `detection_off: frozenset[str] = frozenset()`, the set of providers read as fully observed. With `"gradientsports"` in the set, GS is read as on `main`: no O17 mask, no O21 filter, no keeper-row drop, no O40 mask. With `"skillcorner"` in the set, the xShot and xCross features skip the O41 mask for SkillCorner, as on `main`; the other SkillCorner rules of `main` (its ghost-GK keeper filter) are not changed by the switch. It is a campaign-mode parameter of the trainer (the control instance); the library's default is the empty set. The library builders take it as a keyword: the trainer passes the campaign's set to the builders and to `fit`, and each scoring path passes the model's recorded set (Task 5.6c; C R4144-PLAN-22). Modify `scripts/hf_jobs/campaigns/tf46_refit.toml`: one control instance per GS-containing retrain, with every detection rule of this cycle off: `detection_off = ["gradientsports"]` for ghost-GK, ghost-outfield and receiver, and `detection_off = ["gradientsports", "skillcorner"]` for each xShot and xCross instance (O42); each control's extract has its own key. Create `scripts/hf_jobs/campaigns/tf46_attribution.toml` (O42): for each xShot and xCross instance, one fit with `detection_off = ["gradientsports"]` and one with `detection_off = ["skillcorner"]`; `adopt = false`; no gate; its metrics are scored on the held-out rows of gate B. Modify `scripts/hf_jobs/campaign.py:50-86` (the schema reads `detection_off` per instance and passes it to the trainer's job, and reads `adopt`, default true) and `scripts/hf_jobs/adopt.py` (refuses a campaign with `adopt = false`, naming the key). Each trainer passes the fit's `detection_off` to `fit`, and `save()` writes it (O45; Task 5.6c). Each model card states the detected share per provider and the training row counts per provider for each fit. Test: `tests/scripts/test_detection_off_switch.py` (new).

- [ ] **Step 1: Write the failing tests:**
  - `test_zero_detected_unit_is_reported` (Review Focus 1: a GS unit with every keeper `ESTIMATED`; the trainer's report names the unit and its count 0; the unit stays in the frames; no raise);
  - `test_gs_off_reads_gs_as_on_main` (with `{"gradientsports"}`, the features equal those of `main` on a GS fixture);
  - `test_sc_off_skips_only_the_o41_mask` (with `{"skillcorner"}`, the xShot and xCross features of a SkillCorner fixture equal those of `main`; the ghost-GK keeper filter of SkillCorner is unchanged);
  - `test_control_has_its_own_extract_key`;
  - `test_xshot_xcross_control_turns_off_both_providers` (each xShot and xCross control instance in `tf46_refit.toml` has `detection_off` = GS and SkillCorner; each other control has GS);
  - `test_attribution_campaign_has_the_two_single_provider_fits_and_adopts_nothing`;
  - `test_campaign_reads_detection_off_per_instance` (C, plan round 4, outside the round: the trainer gets the set from the campaign file);
  - `test_adopt_refuses_a_campaign_that_adopts_nothing` (C R4144-PLAN-21);
  - `test_trainer_records_its_detection_off` (O45: the saved G fit holds `[]`, each control its set; each saved bundle loads, so the `SHA256SUMS` seal holds; A PLAN-A-08);
  - `test_library_default_is_the_empty_set`;
  - `test_model_card_states_detected_share_and_row_counts`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 5.6b: Masking in the xShot and xCross features (O40, O41, O43, O44, O46)

The state at `6eee84ce`: `extract_xshot_features` (`silly_kicks/tracking/_xshot_occurrence.py:167-288`) and the xCross extract (`silly_kicks/tracking/_xcross_attempt.py`) read no detection flag for any provider, and they do not call `_resolve_action_frame_context`, where the keeper-row drop is (`tracking/utils.py:1381-1390`). So today every detection-aware provider's estimated positions (SkillCorner and, after Task 5.3, Gradient Sports) are inputs of both models.

The rule (O40, O41; spec 5.10): for every detection-aware provider, each undetected player's and ball's position is NaN before any feature reads it; the row stays; it gains its count of masked positions (`xshot_occurrence_n_masked_positions` or `xcross_attempt_n_masked_positions`, nullable `Int64`; spec 5.10, C R4144-SPEC-29). The input-frame rules of spec 5.10 (A SPEC-A-16): the all-null rule per object kind over the input table (O43, O46); a kind with no row is no all-null case; a provider that is not detection-aware takes `detection_aware_provider` and reads no flag. A feature that reads one position (a distance, an angle, a speed) is NaN when that position is masked; a feature that aggregates players (a count, a nearest player, a sum) is computed over the detected players only. Before the code: the SkillCorner detected share over the rows that the two models read was measured and went to the owner (O41; C R4144-SPEC-26; W0 Task 0.2; spec 5.10): xShot keeper 0.653, xCross keeper 0.602.

**Files:** Modify `silly_kicks/tracking/_xshot_occurrence.py`, `silly_kicks/tracking/_xcross_attempt.py`, `scripts/train_xshot_occurrence.py`, `scripts/train_xcross_attempt.py` (the `detection_off` parameter of Task 5.6), `silly_kicks/metric_contracts.py` and `silly_kicks/feature_glossary.py` (the two count columns). Test: `tests/tracking/test_xshot_xcross_masking.py` (new).

- [ ] **Step 1:** List each feature of both builders with its class (one position, or an aggregate) and the rule it takes, in the progress ledger; the reviewers read the list with the task.
- [ ] **Step 2: Write the failing tests:**
  - `test_xshot_masks_undetected_gs_positions` and `test_xshot_masks_undetected_sc_positions` (a shot window with two undetected defenders: each one-position feature that reads them is NaN; each aggregate is computed over the detected players);
  - `test_xshot_masks_an_undetected_ball` (GS and SkillCorner);
  - `test_xshot_row_stays_with_its_mark` (the row count is unchanged; `xshot_occurrence_n_masked_positions` equals the masked count);
  - the same four for xCross;
  - `test_fully_observed_provider_unchanged` (sportec, idsse: today's features);
  - `test_detection_off_reads_each_provider_as_on_main`;
  - `test_all_null_visibility_raises_for_a_detection_aware_provider` (a bundle with the record `[]`; SkillCorner and GS frames with `visibility` null on every row: the six functions raise through `detected_mask`: `compute_*`, `add_*`, and the two `*_xfns` inside a VAEP feature table (A SPEC-A-18); the message names how to keep the flag) and `test_null_visibility_on_single_rows_reads_as_undetected` (O43);
  - `test_all_null_ball_flag_raises_with_the_remedy` (O46, a bundle with the record `[]`: SkillCorner frames whose player flags are set and whose ball flags are all null raise in the six functions; the message names `ball_is_detected`);
  - `test_frame_with_no_ball_row_does_not_raise` (a GS frame with no ball row: no raise, the ball features NaN, the count counts only masked positions);
  - `test_snapshot_frames_read_no_flag` (SB360 freeze frames, `source_provider = "snapshot"`, and frames with no `source_provider`: the features of `main`, no raise, the count `<NA>`);
  - `test_all_null_rule_runs_only_where_the_recipe_masks` (B RF4-SPEC-25: kloppy-shaped SkillCorner frames with `visibility` null: a bundle with no record scores them as on `main` with no raise; a refit bundle raises);
  - `test_null_visibility_is_fine_for_a_fully_observed_provider` (sportec);
  - `test_count_columns_are_outputs_not_features` (O44: each count is in the outputs of `compute_*` and `add_*`, in `metric_contracts` and in `feature_glossary`; neither is in `XSHOT_FEATURE_NAMES_*`, `XCROSS_FEATURE_NAMES_*` or the outputs of the two `*_xfns`);
  - `test_chained_add_functions_keep_both_counts` (C R4144-SPEC-29: `add_xshot_occurrence` then `add_xcross_attempt` on one actions table gives both columns, with no `_x` or `_y` column);
  - `test_count_is_na_when_the_recipe_reads_the_provider_as_observed` (O45).
- [ ] **Step 3-5:** Run (FAIL), implement, run (PASS). xShot and xCross each fit twice in the release (the G fit and the all-off control, O42); the attribution run adds the two single-provider fits after the release campaign (W8 Task 8.7b).

### Task 5.6c: The model carries its recipe (O45)

**Files:** Modify `silly_kicks/tracking/_xshot_occurrence.py`, `silly_kicks/tracking/_xcross_attempt.py`, `silly_kicks/tracking/_ghost_gk.py`, `silly_kicks/tracking/_ghost_outfield.py`, `silly_kicks/tracking/_receiver.py` (each `fit(..., detection_off=frozenset())` keeps the set, as it keeps `feature_set`; `save()` always writes it into `metadata.json`; each `load()` reads it into the model; a bundle with no record takes the set of `main` for its model, `MAIN_DETECTION_OFF`, and warns `PredatesDetectionMaskWarning` with the set; the scoring path passes the model's set to its builder), `silly_kicks/causal/opportunities.py:203-214` and `silly_kicks/tracking/_model_eval.py:175-200` (each passes the model's set to the builder; C R4144-SPEC-32), `silly_kicks/tracking/_provider_visibility.py` (`PredatesDetectionMaskWarning`, its own category, no subclass of another warning), `scripts/stamp_feature_contracts.py` (never writes `detection_off`; keeps a stored one). The trainers pass the campaign's set to `fit` (Task 5.6). Test: `tests/tracking/test_model_recipe.py` (new).

- [ ] **Step 1: Write the failing tests:**
  - `test_bundle_without_record_scores_as_on_main` (each of the five models, on the SkillCorner and GS fixture frames: a bundle with no record gives the same output as the same bundle with the record of `main`'s set; with Task 5.6's `test_gs_off_reads_gs_as_on_main` and `test_sc_off_skips_only_the_o41_mask`, that output is `main`'s);
  - `test_bundle_without_record_warns_with_its_set`;
  - `test_bundle_with_record_scores_by_its_record` (`[]` masks; `main`'s set does not);
  - `test_fit_save_load_round_trip_keeps_the_set` (each of the five models, fit through the public `fit` with the builders' defaults on SkillCorner and GS frames, then `save`, `load` and score: the record is `[]` and the scores are masked; A SPEC-A-17, C R4144-SPEC-32);
  - `test_builder_callers_pass_the_model_set` (`causal/opportunities.py` and `_model_eval.py` build a model's rows with its set);
  - `test_record_is_not_a_declared_constant` (the contract's `constants` and the fingerprint's length do not change; a contract that lacks `match_context_revision` still warns `PredatesDeclaredConstantWarning` and loads, R55; A PLAN-A-06);
  - `test_contractless_bundle_takes_the_main_set`;
  - `test_legacy_override_does_not_touch_the_record` (B RF4-PLAN-11);
  - `test_stamp_never_writes_a_record` (C R4144-SPEC-28);
  - `test_wheel_bundles_load_and_score_as_on_main` (the four xShot and xCross wheel bundles of the tree: they load with the warning and score as with `main`'s set; A PLAN-A-06);
  - `test_provenance_only_model_scores_gs_as_on_main` (each model that the sweep of Task 5.8 names as provenance only: its output on GS frames equals the output with `main`'s set, for each record).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 5.6d: The SkillCorner ball flag is required (O46)

**Files:** Modify `silly_kicks/tracking/skillcorner.py:152` (`convert_to_frames` requires `ball_is_detected`, as `is_visible`; a missing column raises `ValueError` that names it; the flag goes into the ball `visibility`, and a null on one row stays null; W1 writes the carry with the column required, W1 overrides), `scripts/_loader_pining.py` (`_skillcorner_bronze` keeps the feed's ball `is_detected`, the record's change), each SkillCorner converter caller of the spec 5.10 sweep that builds a bronze table, and the SkillCorner fixtures that spec 5.10 names (each with its generator; a generator first reproduces its committed fixture byte for byte). Test: `tests/tracking/test_skillcorner_builder.py`.

- [ ] **Step 1: Write the failing tests:** `test_ball_is_detected_is_required` (a bronze table with no `ball_is_detected` raises, naming it); `test_ball_flag_carried_into_visibility` (True, False, True and a null per row, as the record's `test_ball_visibility_from_the_feed_is_detected_flag`). The record's `test_ball_visibility_without_the_flag_stays_null` is not written (ledger: PART O46).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). Then run each of the 9 SkillCorner converter test files of the sweep by path.

### Task 5.7: The gates of the retrains under O21 (O31)

**Files:** Modify `scripts/hf_jobs/floor.py` (gate A: the control against the prior bundle, as declared, rows as today; gate B: the G fit against the control, as declared, both scored on the same held-out rows: for a trainer whose target is a position, the detected rows of the switched provider plus all rows of the others; for xShot and xCross, all held-out rows (O40 and O41 drop no row); R25 on the control; R10 reported for both fits on their own rows and the common rows). Modify `scripts/hf_jobs/headtohead.py:212-256`: today it scores both bundles on one prebuilt matrix (`--eval-rows`, the run's own extract rows, `adopt.py:719-721`); it gains a check that reads each bundle's set (`main`'s where there is no record) and the set of the rows from the parquet's key-value metadata `detection_off`, and refuses a bundle whose set differs, or rows that carry no set (O45; A SPEC-A-20, -23, B RF4-SPEC-23, -26). Modify `scripts/hf_jobs/adopt.py:347-352` (the eval rows carry the extract's set, read from the extract stage's `_inputs.json`) and `:693-762` (`_certify`: a G-fit instance names its control, `control = "<instance>"` in the campaign file, read by `scripts/hf_jobs/campaign.py`; `verify` sends the control to gate A, the head-to-head against the committed bundle on the control's rows, and the G fit to gate B against its control; the G fit is adopted only when both pass; C R4144-PLAN-24). Gate B scores each fit by its own out-of-fold outputs, from its own extract, joined by row key; arms that the owner's CV parity certifies compare CV metrics. Add `attribution_table(fits: Mapping[str, CvOutput]) -> pandas.DataFrame` to `scripts/hf_jobs/floor.py` and the command `python -m scripts.hf_jobs campaign <attribution toml> attribution --release <release run key>`, a new entry of the closed command list (`scripts/hf_jobs/driver.py:529-546`, modified; C R4144-PLAN-22): it reads the retrieved cross-validation outputs that gate B reads, of the 4 fits of each instance, each by run key and sha256; it recomputes nothing; it writes `attribution.json` per instance (each fit's value on the held-out rows of gate B with gate B's metric, each provider's own effect, the interaction, the run keys and sha256s) (O42, O48; C R4144-PLAN-21). Test: `tests/scripts/hf_jobs/test_floor_gates_g.py` (new), `tests/scripts/hf_jobs/test_attribution.py` (new), `tests/scripts/hf_jobs/test_adopt.py`.

- [ ] **Step 1: Write the failing tests:** `test_gate_a_control_vs_prior_bundle`; `test_gate_b_scores_both_fits_on_common_rows`; `test_r25_applies_to_the_control`; `test_r10_is_reported_not_gated`; `test_failed_gate_is_a_stop` (R19); `test_gate_a_rows_are_the_control_extract_rows` (the head-to-head reads the control run's extract rows, built with the control's set); `test_head_to_head_refuses_a_bundle_whose_set_differs_from_the_rows`; `test_gate_b_scores_each_fit_on_its_own_extract`; `test_extract_records_its_detection_off`; `test_eval_rows_carry_the_extract_set`; `test_head_to_head_refuses_rows_without_a_set`; `test_verify_sends_the_control_to_gate_a_and_the_g_fit_to_gate_b` (a real flow on a local store: retrieve, verify, adopt; a G fit and its control of one public arm pass against a prior bundle with no record; a control whose rows carry another set is refused); `test_attribution_scores_four_fits_on_common_rows` (expected: the G fit's and the control's values equal gate B's two values on the same rows; the interaction is G - GS-only - SkillCorner-only + control); `test_attribution_refuses_a_missing_fit`; `test_attribution_output_names_run_keys_and_sha256`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 5.8: The blast radius and the records

- [ ] **Step 1:** Re-run each sweep command of spec 5.10 on the branch and list every reader with evidence on both sides in `docs/research/finding-g/reader-sweep.md` (new; no local path, R84). Each reader whose output changes gets a test in its own module's test file; each one that does not change gets its reason. The xShot and xCross callers (spec 5.10, O40-O46: 20 non-test files and 35 test files at `6eee84ce`) get one row each: the function it calls, the providers of its frames, its effect (changed values, the raise on an all-null flag, or none on a fully observed provider), and its test or the reason for none; the two directional-fixture generators first reproduce their committed fixtures byte for byte. The SkillCorner converter callers (16 files at `6eee84ce`, O46) and the Hub load sites (O47) get a row each in the same way. For each of the five models with the switch, the file states whether its scoring path reads a detection rule (O45; Task 5.6c).
- [ ] **Step 2:** Classify each of the 49 research files of `git grep -li gradientsports 6eee84ce -- docs/research`, plus the SkillCorner contact research (O28) and the corner memo, as "re-run" or "unchanged" with the reason, in the same file. For each "re-run", name its driver script and whether it reads a model. This list is the input of W6 Task 6.8 (the models argument). The re-runs run in W8 Task 8.8.
- [ ] **Step 3:** Write the ADR amendments: ADR-069 (GS is detection-aware), ADR-125 (the per-row GS z provenance; F3), ADR-103 (O37), ADR-050 (the recipe record, O45), ADR-088 (the publish to a tag and the pins, O47). `docs/context/` follows; `docs/PRIVATE_CONSUMERS.md` is checked; the CHANGELOG lines of spec 5.10 (the GS converter break; the SkillCorner converter break, O46; F3; the schema change of every provider; the xShot and xCross change on SkillCorner and GS frames: the masked values, the two count columns, the raise on an all-null flag of the players or the ball in the six functions and so in each VAEP feature table that composes the two `*_xfns`, the recipe record and the warning of a bundle with no record, O40-O46; the Hub pins, O47). The lakehouse callers (`v2/src/lakehouse/compute/frames.py:32`, `src/analytics/action_context/pipeline.py:190` and `:164` (into `sk_frame_adapters.py:204`; the remedy is one column in `_SKILLCORNER_TRACKING_SELECT_COLS`, `src/ingestion/action_context.py:263-280`), `sk_frame_adapters.py:39-65`, `tracking_frame_spill.py:39`, `enrich.py:464`, `:488`, `:716`) are named in the CHANGELOG entry, each as breaking or unchanged.
- [ ] **Step 4:** The N4 after-measure: the staging of one GS match with the visibility read, paired against `main` on the same box, 3 repeats (W8 step 1, DGX).

### Task 5.9: The Hub pins and the publish to a tag (O47, O50)

**Files:** Modify the four library modules with a `from_hub` (`silly_kicks/tracking/_xshot_occurrence.py:654-697`, `_xcross_attempt.py:830-865`, `_ghost_gk.py:331`, `:2502-2570`, `_ghost_outfield.py:903-921`): one `_HUB_PINS` table each, repository to `HubPin(revision: str, sums_sha256: str)`, for the nine repositories with a `hub_class` in the manifest; `from_hub(repo_id, *, revision=None, ...)`: for a repository in the table, `revision=None` takes the pin and checks the sha256 of the LF-normalized `SHA256SUMS` against it, `IntegrityError` on a difference; an explicit `revision` loads that revision with no digest check; a repository outside the table loads as today. Modify each site of the table of spec 5.11 (C R4144-SPEC-31): `scripts/hf_jobs/adopt.py:1210-1218` (the pinned revision), `:1240-1297` (`publish` passes the release tag and, before any write, compares each bundle's digest with the pin of the checked-out commit; B RF4-SPEC-27), `:1299-1350` (`post_verify` reads the tag at each of its five reads and checks that `main` is byte-equal before and after); `scripts/hf_jobs/driver.py:628-637` (`campaign <file> publish --tag`); `scripts/_hub_publish.py` (`publish_model_with_card`, `upload_model_only` with its leak guard, `publish_card_only`: a required `revision`, the release branch; each refuses `main` of the ten repositories); the five publish scripts (`scripts/publish_xshot_occurrence.py`, `publish_xcross_attempt.py`, `publish_ghost_gk.py`, `publish_ghost_outfield.py`, `publish_xsuccess.py`: a required `--tag`, the read-back reads the tag); `scripts/validate_hub_variants.py:206-231` (the pins; the mirror gate compares the pinned revision with the wheel bundle; `--pins` checks with network access that each pin resolves and each digest matches); `docs/howto/hf-jobs-training.md` and ADR-088 (Task 5.8 Step 3). In commit 1 each pin is the repository's current `main` commit sha and the digest of that bundle, read with the HF API (read access only); W8 Task 8.9 sets the release tags and the digests for commit 3. Test: `tests/tracking/test_hub_pins.py` (new), `tests/scripts/test_publish_model_card.py`, `tests/scripts/hf_jobs/test_publish_verify.py`, `tests/scripts/test_hub_variants_driver.py`.

- [ ] **Step 1: Write the failing tests:** `test_default_load_takes_the_pin` (the download is mocked: `snapshot_download` gets the pinned revision); `test_digest_mismatch_raises` (`IntegrityError`); `test_explicit_revision_skips_the_pin`; `test_repository_outside_the_table_loads_as_today`; `test_every_hub_class_repository_has_a_pin` (each Hub artifact of the manifest with a `hub_class`); `test_publish_to_a_tag_verifies_against_the_tag_and_leaves_main` (a fake API that keeps a branch, a tag and `main` apart: the publish passes its own `post_verify` against the tag, and `main` is byte-equal before and after); `test_publish_without_a_tag_is_refused`; `test_publish_refuses_a_bundle_whose_digest_differs_from_the_pin`; `test_publish_writes_a_tag_never_main` (`publish_model_with_card`, `upload_model_only`, `publish_card_only`, and each of the five publish scripts); `test_mirror_gate_reads_the_pinned_revision`; `test_pin_check_reports_a_missing_tag_and_a_wrong_digest`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).
