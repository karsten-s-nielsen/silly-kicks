# W9: The library xG model (geometric and shot-context) and xT-GK on it

Master plan: `../2026-11-20-release-refit-4144-plan.md` (its Global Constraints apply). Spec:
`docs/superpowers/specs/2026-11-23-library-xg-model-design.md`, r5: r3 was APPROVED by the owner 2026-11-23 with
Q1-Q12 as recommended (owner ruling 16) and by reviewers A and B; r4 aligned 5.1, 5.2, 5.4, 5.6, 5.7 from the
reviews; r5 applies owner ruling 18 (X6: the library ships the xG logic, NO fitted weights) and moves the hold-out
to the trainer's run (C XGC-SPEC-17). r4 and r5 go to the owner with this plan.

Revision r2 answered the round-1 plan reviews (A: PLAN-A-01 to -10; B: XG-PLAN-01 to -09) and reviewer C's spec
review (XGC-SPEC-01 to -15). r3 answered round 2 (A: PLAN-A-04 partial, -11, -12, -13; B: XG-PLAN-10, -11). r4
applies ruling 18 and answers C's round 2 (XGC-SPEC-16 to -19, -04 partial). r5 answers round 3 (A: PLAN-A-11 partial, -15; B: XG-PLAN-11, -12); r6 answers C's round 3 (XGC-SPEC-20 to -23). Each change names its finding.

## Size bar (XGC-SPEC-01, -16)

Expected added lines per group, before the first test. Measured with `git diff --numstat` over the W9 file list
against a patch of the tree saved when W9 starts (`D:\Temp\xshot187\refit144\w9_base.patch`), new files counted
whole.

| Group | Expected | Basis |
|---|---|---|
| Library (`silly_kicks/`) | 1,550 | the `xg` package about 1,300 (scene 350, features 250, model 300 without any weights loader, compute 250, config, columns and `__init__` 150; the xShot model module is 1,301 lines for one model with its own extractor), the provider parser 120, the geometry move, the reward rule and the gate and text edits 130 |
| Scripts (`scripts/`) | 2,920 | `train_xg` 750, `build_xtgk_cohort` 400, `validate_xg` 750, the four xT-GK conversions 4 x 120 (C measured: a script that gained a PIPELINE in this cycle adds 117 lines on average, 225 at most), the stager's `_home` fields 40, the toys 500 |
| Tests (`tests/`) | 3,400 (owner ruling 105; 3,250 by owner ruling 102, first 3,200: the round-14 and round-15 reviews' required tests and the converter tests of owner rulings 98, 103 and 104, measured 3,336) | the 90 tests this plan names x 21 lines = 1,890 (21 lines is this cycle's measured cost of one test function, all test code included: 21,886 added Python test lines outside `tests/oracles/_reference` over 1,074 new test functions, measured 2026-11-23; C measured 21), the eight golden and parity files of the four xT-GK conversions 8 x 30 = 240, so 2,130, plus a margin of one half (XGC-SPEC-20) |
| Documents and data | 950 | the ADR 150, the memo frame 100, plan and spec edits 150, the campaign files 100, the four goldens 400, `NOTICE` and the reader sweep 50 |
| Total | 8,620 | about 1.1 x the xShot occurrence model (7,622 lines at `6eee84ce`) |

Rule: when a group passes its number, I stop work on that group and report to the owner (the count, the cause, the
rest of the group), and continue it only on his word. The counts are recorded in the progress ledger at the end of
each task.

## Sequence (X6; XGC-SPEC-04)

The code of W9 goes into commit 1 with W1-W7. No weights ship: the library has no default model, so
`add_xg`/`compute_xg` take a required `model`, every test fits or builds an explicit model, and no doctest needs
one. The trainer runs in step 8 (the research re-runs, on a clean checkout of commit 2) as the first job of the
`xg_research` campaign; the cohort, the four xT-GK entry points and `validate_xg` follow it and read its artifact as
a declared campaign input (O38). Step 3b's measurement run measures all of them the same way on one shard. The
artifact stays in the private campaign bucket; the memo and each xT-GK output record its checksums and run key.
Nothing of W9 changes a file of commit 1 after commit 1.

Author calls of this plan, put to the owner with its approval (they are not in the spec):
- the xT-GK runs use the `geometric` variant, which scores every shot as the lakehouse xG did; the shot-context variant is measured in `validate_xg` (PLAN-A-08, XG-PLAN-01);
- `nearest_defender_distance` is capped at `XGConfig.nearest_defender_cap_m = 30.0`, and a scene with no outfield defender takes the cap (a logistic model cannot take a NaN feature; XG-PLAN-09);
- a shot from on or behind the goal line (goal-relative `gr_x <= 0`) has no usable scene, because the shared open-goal function returns NaN there (unchanged, so the xShot features stay byte-identical); the geometric variant scores it (XG-PLAN-09);
- the penalty rate is goals / penalties over the fit population's penalties of periods 1-4, the held-out matches excluded (XG-PLAN-05);
- the hold-out of 5.4 runs IN the trainer (spec r5; C XGC-SPEC-17): the trainer reads each `tracking_corpus` unit's `_home/<stem>.json` (which gains the match date and the two team names at staging) and holds out every `sb_open` match with the same date and at least one team name in common after a committed normalisation; a match that shares only the date is listed. A conservative rule: a near miss holds out one match too many, never one too few (PLAN-A-04's concern), for the team names that the normalisation and its alias table cover. A name the table misses leaves its match in the fit and puts it on the same-date list; the `validate_xg` memo prints that list in full (date, the corpus team names, the `sb_open` team names), and the owner reads it before any number of the memo is cited (XGC-SPEC-21). No pin, no off-HF derivation, no lock coupling.

Order inside W9: 9.1 to 9.7 (library), 9.8 (trainer), then 9.9 and 9.10 (xT-GK; they consume W6 Task 6.10's
`scripts/_retention_cohort.py`), then 9.11 (validation), then 9.12 (records). The merge of main after commit 1
(owner ruling 15) changes nine files that W9 also changes: section "After the merge of main" (XG-PLAN-12).

## After the merge of main (XGC-SPEC-18)

The tracking-batch cycle lands first (owner ruling 15). Its tree changes nine files that W9 also changes (C, read
on 2026-11-23): `silly_kicks/tracking/_xshot_occurrence.py` (three hunks in `add_xshot_occurrence` and an import
block; none in `_open_goal_fraction`), `silly_kicks/feature_glossary.py`, `scripts/_toy_corpora.py`,
`tests/test_add_star_purity.py`, `tests/scripts/test_compute_contract.py`, `AGENTS.md`, `CHANGELOG.md`,
`docs/PRIVATE_CONSUMERS.md`, `docs/c4/architecture.dsl`. After the merge, these run again by path before any later
step: Task 9.1's byte-identity check (`tests/tracking/test_xshot_occurrence.py`) and `tests/test_shot_geometry.py`,
the glossary, purity, compute-contract and toy-corpus tests of 9.5 and 9.8, and `tests/test_agents_md_budget.py`.

## The fold rule (XGC-SPEC-07), fixed before the first fit

Both comparisons of this brief (the shot-context form choice of Task 9.8, and the Q5 bar between the two variants of
Task 9.11) use one rule: 5-fold `GroupKFold` by match over the SAME shots (the shot-context fit set: non-penalty
shots whose freeze frame has a keeper), both sides fit and scored on the same folds; `d_k` = log-loss of the
simpler side minus log-loss of the richer side on fold `k`; the richer side wins when `mean(d) > sd(d)` (the sample
standard deviation, `ddof = 1`). `scripts/train_xg.fold_rule(d: Sequence[float]) -> bool` is the one implementation.

## Known gaps of the inputs (XGC-SPEC-06)

- SkillCorner's SPADL has no free-kick shot type (`silly_kicks/spadl/skillcorner.py`, `_skillcorner_inference.py` have no `shot_freekick`), so `is_free_kick` is 0 on every SkillCorner shot; SkillCorner is 895 of the 966 matches of `tracking_corpus`. Task 9.5 checks the penalty type on SkillCorner in the same way and records the result. The `validate_xg` memo (`docs/research/xg_model/`) states both; no model card exists (X6; XG-PLAN-12, PLAN-A-15).
- The xT-GK reward reads the type `shot` only (`silly_kicks/xtgk/_xg_reward.py`), so the penalty constant and the free-kick feature do not reach it (verified by C). Unchanged.

## Review Focus

The five failure modes that the spec implies and that no task's main tests cover, most likely first. Each line
names the owning task and its pinning test.

1. A freeze frame with the keeper and no outfield defender: the open-goal fraction is 1.0 (the shared function, like xShot, does not count the keeper as an occluder; the keeper features carry the keeper), the cone count 0, the nearest-defender distance the cap. Pinned by `test_scene_with_only_the_keeper` (9.3).
2. A shot from on or behind the goal line (`gr_x <= 0`): the geometric features are finite (no division by zero; the angle is 0 behind the line); the shot-context variant has no usable scene and gives NaN, counted. Pinned by `test_shot_on_or_behind_the_goal_line` (9.3, 9.5).
3. A shot whose time equals a frame's timestamp exactly: that frame is used ("at or before" is inclusive). Pinned by `test_frame_at_the_shot_time_is_used` (9.2).
4. A shot with a NaN `team_id`: `xg` NaN, `xg_source` `<NA>`, no raise (ADR-003). Pinned by `test_shot_with_nan_team_is_nan` (9.5).
5. A shoot-out shot (period 5) that is not a penalty in the provider's type (a data error): it is scored by the variant like any shot, never dropped. Pinned by `test_period_five_non_penalty_shot_is_scored` (9.5).

### Task 9.1: The shared shot geometry leaf

**Files:** Create `silly_kicks/_shot_geometry.py` (`open_goal_fraction(ball: tuple[float, float], defenders: np.ndarray) -> float`, the body of `tracking/_xshot_occurrence._open_goal_fraction` moved, its doctest with it). Modify `silly_kicks/tracking/_xshot_occurrence.py` (imports it; the private name stays an alias for `docs/PRIVATE_CONSUMERS.md`), `docs/PRIVATE_CONSUMERS.md` (the move). Test: `tests/test_shot_geometry.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_open_goal_fraction_has_one_implementation` (`_xshot_occurrence._open_goal_fraction is _shot_geometry.open_goal_fraction`); `test_open_goal_fraction_values` (empty defenders -> 1.0; a defender on the line between the ball and each post -> the covered share, two values computed by hand); `test_shot_geometry_imports_no_tracking` (an AST check: the leaf imports neither `silly_kicks.tracking` nor `silly_kicks.xg`); `test_tracking_never_imports_xg` (an AST walk over `silly_kicks/tracking/**/*.py`: no import of `silly_kicks.xg` at any level); `test_xg_imports_tracking_only_inside_functions` (an AST walk over `silly_kicks/xg/*.py`: no MODULE-level import of `silly_kicks.tracking`).
- [ ] **Step 2-4:** Run (FAIL), move, run (PASS); `tests/tracking/test_xshot_occurrence.py` passes unchanged (the xShot features are byte-identical).

### Task 9.2: The shot scene

**Files:** Create `silly_kicks/xg/_scene.py` (`SHOT_SCENE_COLUMNS`; `shot_scenes_from_freeze_frames(actions: pd.DataFrame, freeze_frames: pd.DataFrame) -> pd.DataFrame` keyed to the SPADL shot action through `original_event_id` (a freeze frame with no action is skipped and counted), its player locations converted by the converter's own `silly_kicks.spadl.statsbomb._convert_locations` (with the event's fidelity version, the same path that gives `start_x`/`start_y`), then flipped to the action-LTR frame as the action was, then to goal-relative coordinates. The raw reader lives in the provider layer (XGC-SPEC-09): `silly_kicks/providers/statsbomb/parse.py` gains `parse_shot_freeze_frames(events) -> pd.DataFrame` (one row per shot event and player: `event_id`, `teammate`, `keeper`, the raw `location`, the fidelity version). It does not take the snapshot contract of `snapshot_to_tracking_frames`: that contract carries the SB360 field of view and its visibility semantics (ADR-062/077), which a shot freeze frame does not have (it lists the players StatsBomb placed around the shot, with no camera polygon), so feeding it through would mark the shot as seen through a field of view; `shot_scenes_from_frames(actions, frames, *, home_team_id=None) -> pd.DataFrame`: for each shot the last frame at or before its time within the linking tolerance, a backward `pd.merge_asof` per period, never a later frame; the ball position from the event's `start_x`, `start_y`; positions in goal-relative coordinates of the attacked goal through `resolve_defended_goals` (ADR-055) and `to_goal_relative_x/_y` (ADR-051); the O40-O46 detection rule through `detected_mask`, the masked count per shot, `assert_detection_aware_visibility` refusing an all-null flag). Test: `tests/xg/test_scene.py` (new).

Scene columns (one row per shot and player): `game_id`, `action_id`, `player_role` (`keeper` | `defender` | `attacker`), `gr_x`, `gr_y`, plus one row per shot with `player_role` = `ball`, and `n_masked_positions` (Int64, per shot).

- [ ] **Step 1: Write the failing tests:** `test_frame_after_shot_time_is_never_read` (a planted frame 0.1 s after the shot with every player moved changes nothing); `test_frame_at_the_shot_time_is_used`; `test_frame_ball_row_is_not_read` (a moved ball row changes nothing); `test_freeze_frame_and_tracking_give_the_same_scene` (one scene written as a StatsBomb freeze frame and as tracking frames gives equal scenes); `test_shot_with_no_frame_before_has_no_scene`; `test_undetected_keeper_gives_no_scene`; `test_masked_positions_are_counted`; `test_all_null_detection_flag_is_refused`; `test_scene_is_mirror_invariant` (the point reflection of the frames gives the same goal-relative scene); `test_statsbomb_scene_is_keyed_by_original_event_id` (a freeze frame with no SPADL action is skipped and counted); `test_statsbomb_locations_use_the_converter_path` (a freeze-frame player at the shot's own location lands at the action's `start_x`/`start_y`, both fidelity versions); `tests/providers/statsbomb/test_parse_shot_freeze_frames.py`: `test_one_row_per_shot_and_player`, `test_non_shot_events_give_no_rows`, `test_keeper_and_teammate_flags`.

Time (XGC-SPEC-12): the scene reads the action's time as the library gives it (ADR-135). For an IDSSE row whose `time_source` is "event" the frame is the last one at or before that event time; `validate_xg` reports, per `time_source`, the gap between the shot time and the chosen frame. The scene is a new reader of frames at an action's time, so `docs/research/action-time-repair/reader-sweep.md` gains its row.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 9.3: The configuration and the features

**Files:** Create `silly_kicks/xg/_config.py` (`XGConfig`, a frozen dataclass: `cone_half_width_m` (the goal-mouth half-width the cone is drawn to, `spadlconfig` goal width / 2), `link_tolerance_s` (the backward frame window of 9.2), `nearest_defender_cap_m = 30.0`, `positive_rate_band = (0.05, 0.15)`; one source for every constant of the package), `silly_kicks/xg/_features.py` (`XG_GEOMETRIC_FEATURES = ("distance", "goal_angle", "distance_x_angle", "is_header", "is_free_kick")`, `XG_CONTEXT_FEATURES` = those and `("keeper_line_distance", "keeper_lane_distance", "open_goal_fraction", "defenders_in_cone", "nearest_defender_distance")`; `geometric_features(actions) -> pd.DataFrame`; `context_features(actions, scenes) -> pd.DataFrame`; open-goal from `silly_kicks._shot_geometry`). Test: `tests/xg/test_features.py` (new).

Keeper per feature (PLAN-A-10): `keeper_line_distance` and `keeper_lane_distance` read the scene's ONE `keeper` row (the defending side's keeper); the other features read the `defender` rows (outfield) only.

- [ ] **Step 1: Write the failing tests:** `test_penalty_spot_geometry` (a shot from 11 m, centred: distance 11.0, goal angle 2 * atan(3.66 / 11)); `test_shot_on_or_behind_the_goal_line` (geometric finite, angle 0 behind the line; no usable scene); `test_nearest_defender_distance_is_capped` (a defender 50 m away and no defender both give 30.0); `test_config_is_the_one_source` (an AST check: no numeric literal of these four values in `_features.py`, `_scene.py`, `_compute.py`); `test_header_and_free_kick_flags`; `test_scene_with_only_the_keeper`; `test_defender_in_cone_lowers_open_goal_fraction` (non-vacuity: the moved defender changes the value); `test_keeper_off_the_line_changes_the_keeper_features`; `test_features_are_mirror_invariant`; `test_both_sides_of_the_cone` (a defender just inside and just outside the cone).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 9.4: The model

**Files:** Create `silly_kicks/xg/_model.py` (`XGModel(variant, form, params, penalty_rate, feature_names)`: `fit(features, goals, *, form)` with `form` in `("logistic", "boosted")`; `predict_proba(features) -> np.ndarray`, pure numpy for the logistic form, the booster for the boosted form through `load_xgb_booster_base_score_safe` (imported inside that function, the shot-context path, per the import direction of 9.1; without the optional `xgboost` extra a boosted model raises `ImportError` that names the extra, while the logistic forms need no extra); `save(path)` writes `model.json` (parameters, `penalty_rate`, the feature contract, the chirality block) and `SHA256SUMS`, binary-safe line ends; `load(path)` verifies both and fails closed (`IntegrityError`). No `from_variant`, no `from_hub`, no weights folder: no weights ship (X6; this also closes XGC-SPEC-02 and -19). Test: `tests/xg/test_model.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_save_load_round_trip_both_forms`; `test_tampered_artifact_is_refused`; `test_feature_contract_mismatch_is_refused`; `test_chirality_is_verified`; `test_the_package_ships_no_weights` (no file under `silly_kicks/xg/` other than `.py`; no `from_variant` or `from_hub` attribute); `test_boosted_model_without_xgboost_names_the_extra` (the `xgboost` import blocked); `test_logistic_model_needs_no_extra`; `test_logistic_predict_is_pure_numpy` (no scikit-learn import on the serve path); `test_model_json_bytes_equal_on_every_platform` (written with `\n` line ends; the `SHA256SUMS` of a fixed model is pinned).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 9.5: `compute_xg` and `add_xg`

**Files:** Create `silly_kicks/xg/_columns.py` (`XG_COLUMNS = {"xg": "float64", "xg_source": "category", "xg_n_masked_positions": "Int64"}`, `XG_KEYS = ("game_id", "action_id")`, `XG_SOURCE_VALUES`, `XG_VARIANTS`), `silly_kicks/xg/_compute.py` (`compute_xg`, `add_xg`: `model` required and keyword-only (X6); one variant per call, `variant=None` resolved from the inputs, `frames` and `scenes` together refused; penalties of every period get `penalty_rate`; an existing output column refused; NaN ids tolerated, `@nan_safe_enrichment`), `silly_kicks/xg/__init__.py` (`__all__` = `XGModel`, `XGConfig`, `compute_xg`, `add_xg`, `shot_scenes_from_frames`, `shot_scenes_from_freeze_frames`, `XG_COLUMNS`, `XG_KEYS`, `XG_SOURCE_VALUES`, `XG_VARIANTS`, `XG_GEOMETRIC_FEATURES`, `XG_CONTEXT_FEATURES`; a test pins the set). Modify `silly_kicks/metric_contracts.py` (the `xg` entry), `silly_kicks/feature_glossary.py` (the three columns), `tests/test_add_star_purity.py` (`PURITY_ENTRIES`: three variants, no frames / frames / scenes), `tests/tracking/test_aggregator_column_liveness.py` and `tests/tracking/test_call_convention_registry.py` (their population becomes `tracking.__all__` and `xg.__all__`, meta-assertions included; the `add_xg` entries with a fixture precondition test). Test: `tests/xg/test_compute.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_model_is_required` (a call without `model` raises `TypeError`); `test_variant_resolves_from_the_inputs`; `test_frames_and_scenes_together_are_refused`; `test_shot_with_no_scene_is_nan_under_shot_context` (never the geometric value); `test_penalty_constant_in_every_period`; `test_period_five_non_penalty_shot_is_scored`; `test_non_shot_rows_are_nan_and_na`; `test_existing_xg_column_is_refused` (each of the three names); `test_shot_with_nan_team_is_nan`; `test_id_dtype_invariance` (int, string and category ids give the same values); `test_masked_count_is_na_under_geometric`; plus the registry entries above.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). Run also `tests/test_metric_contracts.py`, `tests/test_feature_glossary*.py`, the purity, liveness and call-convention files by path.

### Task 9.6: The texts and the two StatsBomb-xG models

**Files:** Modify every file of the spec's 5.7 inventory (raise texts, docstrings, comments, the three ADR-110 citations to ADR-136); `silly_kicks/match_outcome/` and `silly_kicks/win_probability/` docstrings and `weights/MODEL_CARD.md` (each states that it was fit on StatsBomb's `statsbomb_xg` and that another `xg_column` gives its output under another xG distribution; Q8). `NOTICE` (the StatsBomb entry states the data source as StatsBomb and carries the logo statement that clause 1.4 asks for on published analysis; X6). Test: `tests/test_xg_texts.py` (new).

- [ ] **Step 1: Write the failing test** `test_no_text_says_the_library_ships_no_xg_model` (scans `silly_kicks/**/*.py` and `*.md` for "ships no xG" not followed by "PSxG"-only wording; it fails today on the inventory and on any line the inventory missed) and `test_statsbomb_xg_models_name_their_xg` (the two docstrings and cards name `statsbomb_xg`).
- [ ] **Step 2-4:** Run (FAIL), edit, run (PASS). Each changed raise text gets its CHANGELOG line (W8 records).

### Task 9.7: The xT-GK reward without a silent zero (Q11)

**Files:** Modify `silly_kicks/xtgk/_xg_reward.py` (`xg_scoring_prob` leaves a shot with a NaN xG out of both the count and the sum; a cell with no scored shot keeps the empty-cell value of `_safe_divide`). Test: `tests/xtgk/test_xg_reward.py` (extend).

- [ ] **Step 1: Write the failing tests:** `test_nan_xg_shot_does_not_lower_the_cell` (two shots in a cell, xG 0.3 and NaN: the cell is 0.3; today 0.15); `test_cell_with_only_nan_xg_equals_an_empty_cell`; `test_all_scored_cells_are_unchanged` (no NaN: byte-identical to the old function, the old body kept test-only as the reference).
- [ ] **Step 2-4:** Run (FAIL), change, run (PASS): `tests/xtgk/test_xg_reward.py`, `tests/xtgk/test_markov.py` and every other file under `tests/xtgk/` that calls `xg_scoring_prob` or `MarkovPossessionValue.fit`, each NAMED (found with a grep at the step; never the directory). CHANGELOG: a library change for NaN input only.

### Task 9.8: The trainer

**Files:** Create `scripts/train_xg.py` (scaffold `python -m scripts.hf_jobs scaffold trainer xg`; an ADR-128 pipeline over `sb_open` with `--probe-dataset tracking_corpus`: Stage `holdout` (reads every `tracking_corpus` unit's `_home/<stem>.json` through the read gate, declared files only, and the `sb_open` matches listing; gives the held-out `sb_open` ids and the same-date list; the World Cup 2022 (43, 106) is held out by its competition and season), ItemStage `shots` (one unit per fit match: geometric and context feature rows, goals, the competition group), Stage `fit_geometric`, Stage `fit_context` (both forms, the fold rule), Stage `report` (`metrics.json`: skill per competition group; `fit_match_ids`, `fit_competitions`, the held-out list and the same-date list; the reproduction inputs `n_rows`, `n_positive`, the goal count of the second independent count, `pr_auc`, `positive_rate`; the penalty rate and its two counts; and the two artifacts); the population constant `XG_FIT_COMPETITIONS` (men's senior competitions of the snapshot, a committed tuple) and the team-name normalisation (a committed function and alias table)). Modify `scripts/stage_tracking_corpus.py` (each `_home/<stem>.json` gains `match_date`, `home_team_name`, `away_team_name` from the match metadata; the W8 restage writes them), `scripts/hf_jobs/registry.py` (the trainer row), `scripts/hf_jobs/campaigns/xg_research.toml` (Task 9.13), `scripts/_toy_corpora.py` (a toy open-data corpus with freeze frames and a toy tracking corpus whose `_home` records overlap one toy match). Tests: `tests/scripts/test_train_xg.py`, `tests/scripts/test_parity_train_xg.py` (new); `tests/scripts/test_stage_new_datasets.py` (extended); `tests/scripts/test_compute_contract.py` (pin).

- [ ] **Step 0 (XGC-SPEC-08, XG-PLAN-10, PLAN-A-12):** the TERMS are read and recorded in the progress ledger (done 2026-11-23), and the owner ruled on them (ruling 18, X6): no fitted weights are published. The artifact stays in the private campaign bucket; the only public outputs are the research numbers, which credit StatsBomb (Task 9.6).
- [ ] **Step 1: Write the failing tests:** `test_fit_population_is_the_committed_competitions`; `test_world_cup_2022_never_enters_the_fit`; `test_a_tracking_match_is_held_out_at_the_run` (a toy `sb_open` match with a unit's date and one team name in common is held out, in either home/away order and through the alias table); `test_a_same_date_match_is_listed_not_held_out` (no team in common); `test_unit_home_records_carry_date_and_teams` (the stager); `test_penalties_and_shootout_shots_leave_the_fit`; `test_context_fit_uses_shots_with_a_keeper_in_the_freeze_frame`; `test_fold_rule` (planted `d`: `mean > sd` wins, `mean <= sd` loses, both sides); `test_form_comparison_uses_the_same_shots_and_folds`; `test_report_holds_the_fit_population_and_the_reproduction_inputs`; `test_penalty_rate_counts_the_fit_population_penalties`; `test_competition_list_and_holdout_join_the_stage_token` (another competition tuple, or another `holdout` output, gives another `shots` token); parity W1N1 vs W2N2.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 9.9: The xT-GK cohort pipeline

**Files:** Create `scripts/build_xtgk_cohort.py` (an ADR-128 pipeline over `tracking_corpus`, `--provider`, `--variant`; per unit: W6 Task 6.10's `build_retention_cohort` and `pressure_on_actor__bekkers_pi` (the same values as its `pressure`), `frame_present`, `player_key` from `resolve_keeper_identities`, `add_xg` with the declared xG model (`read_campaign_artifact`); a unit that the trainer's `holdout` stage did not cover (not in its tracking listing) is refused, so no cohort match can be in-sample; report: the cohort table, the model's checksums and run key, and the counts per provider and variant: shots, shots with no xG). Modify `scripts/_retention_cohort.py` (gains `resolve_retention_model`, moved from `scripts/_loader_databricks.py`, which re-exports it until the four scripts no longer import it). Test: `tests/scripts/test_build_xtgk_cohort.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_cohort_has_the_columns_the_four_scripts_read` (names and dtypes, written once in the test); `test_pressure_column_equals_the_retention_cohort_pressure`; `test_xg_model_is_read_as_a_declared_campaign_artifact` (an undeclared model refused); `test_a_unit_outside_the_trainer_holdout_listing_is_refused`; `test_shot_counts_are_reported`; `test_no_andrienko_column`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 9.10: The four xT-GK entry points

**Files:** Modify `scripts/validate_xtgk_v2.py`, `scripts/xtgk_v2_kappa_sweep.py`, `scripts/xtgk_v2_keeper_discrimination.py`, `scripts/validate_xtgk_possession_value.py` (each an ADR-128 pipeline that reads ONE cohort run through `declared_run_files`; no import of `_loader_databricks`; the five output changes of the spec's 5.6 under Q4). Golden entries in `tests/scripts/_moved_goldens.py`: each old main runs through its `--cohort-cache` path on a toy cohort that holds every column the old main reads, so it runs to its end (PLAN-A-03, XG-PLAN-02): `xt_gk` (the v1 baseline; `xtgk_v2_keeper_discrimination` reads it unguarded), and for `validate_xtgk_possession_value` both fixed cohorts (`wc2022`, `rm`) as `{name}_actions.parquet` and `{name}_shot_xg.parquet` caches with `ood_flag`, `xg_ci_low`, `xg_ci_high`. Each key that Q4 changes or removes (the provenance block, `ood_rate_by_source`, the v1 entries, `lift`, `authorising`) is in `Entry.ignore` with the ruling; every other key is compared. Registry rows and `move_b.toml` / `move_f.toml` rows. `docs/superpowers/plans/2026-11-20-release-refit-4144/w6-hf-move.md` Task 6.4 names these four as converted by W9 Task 9.10 (they stay in the move set and its gate; PLAN-A-02).

- [ ] **Step 1: Write the failing tests:** per entry `test_<name>_pipeline.py` (golden, marker `golden`) and `test_parity_<name>.py`; `test_xtgk_scripts_import_no_databricks` (AST); `test_lift_has_no_v1_term`; `test_provenance_block_names_the_xg_model` (variant, artifact checksum, fit revision, the shares per `xg_source`, the shots with no xG); `test_authorising_is_not_judged_without_a_provider_bar`; `test_resolve_retention_model_has_one_home` (after the four scripts are converted, the re-export leaves `scripts/_loader_databricks.py`: the name is defined only in `scripts/_retention_cohort.py`; PLAN-A-09, XG-PLAN-08).
- [ ] **Step 2-4:** Run (FAIL), convert, make the goldens on the DGX from the old mains (`golden3.sh`), run (PASS).

### Task 9.11: The validation

**Files:** Create `scripts/validate_xg.py` (an ADR-128 pipeline: held-out open-data skill and calibration per competition group, both variants, against the base rate and StatsBomb's xG as a reference; per provider of `tracking_corpus` served by an xT-GK run: skill and calibration against the goals, shot counts, the share without a scene; IDSSE against the DFL xG; the same-date list of `train_xg`'s hold-out, printed in full (XGC-SPEC-21); the World Cup comparison of Gradient Sports tracking against the StatsBomb freeze frames of the same shots, with the matching rule (team, period, time window) and the unmatched count; `skill_gates` (ADR-131) for both variants; the responsiveness checks of construct validity; the repeatability evidence of X6, which replaces the ADR-126 ship gate (no weights ship): the reproduction check (a second, independent `train_xg` fit: the only job of a second committed campaign, `scripts/hf_jobs/campaigns/xg_reproduce.toml`, so it has its own run key in its own private bucket; it runs on HF from the same commit 2 on the same `sb_open` revision and the same staged `tracking_corpus`; `validate_xg` declares its artifact as a second `[[jobs.campaign_inputs]]` entry and reads it with `read_campaign_artifact` like the first (PLAN-A-11); it reproduces `n_rows` and `n_positive` exactly and `pr_auc` and `positive_rate` within the ADR-126 relative delta of 0.05) and the per-shot label band (the positives equal the independent goal count, exact; the positive rate lies in `XGConfig.positive_rate_band`)). Tests: `tests/scripts/test_validate_xg.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_per_shot_band_refuses_a_count_mismatch` and `test_per_shot_band_both_sides_of_the_rate` (0.049 and 0.151 refused, 0.05 and 0.15 accepted); `test_reproduction_check_both_sides` (a re-fit with another `n_positive` fails; within the delta passes; just outside fails); `test_the_two_fits_are_two_declared_campaign_artifacts` (the reproduction input is refused unless it is a declared campaign input of another run key); `test_world_cup_match_rule_counts_unmatched_shots`; `test_skill_gates_run_for_both_variants`; `test_provider_report_splits_by_masked_count` (per detection-aware provider: skill and calibration for `xg_n_masked_positions` 0 and 1 or more; XGC-SPEC-05); `test_shot_context_bar_against_geometric` (the Q5 bar: the report states whether the shot-context variant beats the geometric variant on nested-CV log-loss by more than the fold spread, both sides planted; a failed bar is reported for the owner, never hidden); `test_validation_reads_the_model_as_a_campaign_artifact`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 9.12: The records

**Files:** Create `docs/superpowers/adrs/ADR-136-library-xg-model.md` (the library ships open xG logic, not fitted weights, and why (X6, the StatsBomb terms); what ADR-036 and ADR-085 lose and keep; ADR-110 cited), `docs/research/xg_model/` (the memo frame: its numbers, the artifact's checksums and run key come from the step-8 runs; the StatsBomb credit). Modify `AGENTS.md` (one architecture line replacing text of equal size; `tests/test_agents_md_budget.py`), `docs/context/event-metrics.md`, `docs/research/action-time-repair/reader-sweep.md` (the scene's row), `docs/c4/architecture.dsl` and `architecture.html`, `CHANGELOG.md`, `docs/PRIVATE_CONSUMERS.md`.

- [ ] **Step 1:** The record tests by path: `tests/test_agents_md_budget.py`, the C4 pin tests, `tests/test_notice*.py`.

### Task 9.13: The xG in W7 and W8 (PLAN-A-01, XG-PLAN-01; X6)

**Files:** Modify `docs/superpowers/plans/2026-11-20-release-refit-4144/w7-watch-and-launch.md` and `w8-checks-and-commits.md` (the steps below, each in the task it belongs to), `scripts/hf_jobs/campaigns/xg_reproduce.toml` (new: one `train_xg` job, the second fit of 9.11), `scripts/hf_jobs/campaigns/xg_research.toml` (new: `train_xg` (dataset `sb_open`, probe dataset `tracking_corpus`; tier `owner`, because it reads the private corpus: the campaign loader has no tier-provenance rule, the tier is the run key's label (`campaign.run_key`), checked 2026-11-23 for A's note), `build_xtgk_cohort` (one job per provider: Gradient Sports, SkillCorner), the four xT-GK entry points and `validate_xg`, each with its `[[jobs.campaign_inputs]]` from the runs before it), the requirements ledger `docs/superpowers/specs/2026-11-20-release-refit-4144-requirements-ledger.md` (one row per xG spec requirement with its test from this brief; master plan order item 3).

- W7 Task 7.2: the cost record gets the stages of `train_xg`, `build_xtgk_cohort`, the four xT-GK pipelines and `validate_xg`; the launch gate refuses an unmeasured stage. In the measurement run of step 3b (on the candidate commit 1, after the restage that writes the `_home` fields) `train_xg` runs first on one shard; the others read THAT run's model as their campaign input.
- W8 step 8 (the research re-runs, before the adoption, on a clean checkout of commit 2; each launch under the owner's go): (1) the `xg_research` campaign's `train_xg`; (2) the `xg_reproduce` campaign (one `train_xg` job, its own run key; it reads the same `sb_open` revision and the private staged `tracking_corpus` as the first), the reproduction input of `validate_xg` (PLAN-A-11; XG-PLAN-12); (3) `build_xtgk_cohort` per provider (variant `geometric`), then the four xT-GK pipelines and `validate_xg`; (4) the outputs of the four xT-GK pipelines go to the owner with the cause of each difference (spec 5.6); `docs/research/xtgk_possession_value/` and `docs/research/xtgk_v2_construct_validity/` are NOT overwritten: W8's "copy in the research outputs" step leaves them out, and `test_copy_in_keeps_the_xtgk_outputs` pins it; (5) `docs/research/xg_model/` gets the `validate_xg` memo with the artifact's checksums and run key (commit 3). No manifest entry, no adoption, no Hub step for the xG (X6).
- Parent spec (XGC-SPEC-04 c): its next revision (r26) states this order, the 87 moved entry points (ruling 12) and the new pipelines; it goes to the reviewers on its own.
- The master plan header names W0-W9 and its workstream table's "Produces for" of W9 is "W7, W8" (PLAN-A-10).

- [ ] **Step 1: Write the failing tests:** `test_xg_stages_have_cost_entries` (W7's cost-record coverage test extended to the new stages); `test_xg_research_campaign_order` (the campaign file's dependencies: `train_xg` first, the cohort before the four and `validate_xg`; each campaign input names the run before it; `validate_xg` declares the `xg_reproduce` run's artifact too); `test_copy_in_keeps_the_xtgk_outputs`; `test_requirements_ledger_rows_have_tests` (W0 Task 0.4's test, which counts the xG rows).
- [ ] **Step 2-4:** Run (FAIL), write, run (PASS).
