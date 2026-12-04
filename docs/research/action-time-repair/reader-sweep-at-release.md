# Action-time repair: the reader sweep at the release tree

The release refit's check of the readers of an action time (refit spec section 12): the six commands of `reader-sweep.md` run at the record's tree,
at `main` and at the release tree. Each count equals the record's, or the difference is named here with its cause.
`reader-sweep.md` stays as reviewed (owner ruling 99).

Trees: the record `6eee84ce`; `main` `57d0bdee` (4.148.0, after this cycle's merge of 4.146.0-4.148.0, owner ruling
126); the release tree `26f99618` (the merged working tree, git tree id). The commands are the record's, run with
`git grep <args> <tree> -- <paths>`; command 2 takes the files that match both of its patterns. The second merge of
`main` (owner ruling 128) runs them again and names its own differences.

| Command | Record | `main` | Release tree |
|---|---|---|---|
| 1 restart types and markers (files; matches) | 45; 353 | 46; 353 | 50; 382 |
| 2 action time and frames (files) | 70 | 72 | 80 |
| 3 visibility and detection (files; matches) | 64; 278 | 65; 280 | 83; 394 |
| 4 time windows (files) | 37 | 37 | 37 (the same files) |
| 5 time lookups (lines) | 43 | 47 | 51 |
| 6 shot types (files) | 60 | 61 | 62 |

The record reproduces exactly at `6eee84ce`. The keys are the record's (C, T, I, P, S, R, V) and four for a
difference that is not a reader decision of the repair:

- **M**: changed by a release of `main` after the record (the commit is named); no action-time decision changes.
- **MV**: moved by this cycle: the record file's code now lives in another file, and the record's decision carries.
- **F**: the detection change of this cycle (Gradient Sports is detection-aware; the `detection_off` switch). Its
  readers are classed in `docs/research/finding-g/reader-sweep.md`.
- **X**: the library xG (ADR-136), built after the record.

## Command 1

| File (record / `main` / release) | Key | Cause |
|---|---|---|
| `silly_kicks/providers/sportec/_dfl_tables.py` (- / 1 / 1), `parse.py` (4 / 3 / 3) | M | `aece4fa8` (4.145.0, ADR-137) moved the DFL type table out of `parse.py`; the same map |
| `silly_kicks/spadl/_skillcorner_inference.py` (3 / 3 / 19) | C | builds the derived restart and penalty rows (ADR-135 decision 2) |
| `silly_kicks/spadl/skillcorner.py` (24 / 24 / 14) | C | the first possession keeps its own type; the marker no longer types it (decision 2) |
| `silly_kicks/spadl/schema.py` (- / - / 7) | C | `restart_kind`, the fourth part of the SkillCorner row key (decision 2) |
| `silly_kicks/tracking/_action_time.py` (- / - / 2) | C | the restart gaps of `sync_action_times` (decision 3) |
| `silly_kicks/tracking/_ghost_gk.py` (7 / 7 / 9) | C | the phase lookup per (game, period); an `"order_only"` row opens no phase (decision 4) |
| `silly_kicks/corners/_identify.py` (11 / 11 / 10) | C | a SkillCorner corner joins its possession by the row key, not the time |
| `silly_kicks/keeper_identity.py` (8 / 8 / 9) | C | `_is_goalkick` reads `type_id` where `type_name` is absent (the roster keeper fix) |
| `silly_kicks/xtgk/_resolved_geometry.py` (- / - / 8) | I | new (owner rulings 33, 38): the goal-kick origin through `resolve_restart_geometry`, `tracking_ball` for a measured kick and `goalkick_prior` for an unmeasured time |
| `scripts/_toy_corpora.py` (- / - / 4) | S | the toy SkillCorner markers and a crossed-corner toy of the HF move |

## Command 2

| File | Key | Cause |
|---|---|---|
| `silly_kicks/tracking/_link_identity.py` (+ `main`) | M | `aece4fa8` (4.145.0): the multi-game link key is the exact action time |
| `silly_kicks/vaep/feature_framework.py` (+ `main`) | M | `b070a24c` (4.147.0) moved `vaep/features/core.py`'s code here |
| `silly_kicks/tracking/_action_time.py` | C | the time step itself |
| `silly_kicks/xg/_scene.py` | X | the latest frame of the shot's game and period at or before its time, within `XGConfig.link_tolerance_s` (ruling 99), and none at an unmeasured shot (this sweep found the missing skip, and it is fixed: see below) |
| `silly_kicks/xtgk/_resolved_geometry.py` | I | links each GK-distribution row by its time; a NaN time links to no frame; a derived restart reads `time_source` |
| `scripts/_raw_build.py` (- `scripts/_loader_pining.py`), `scripts/_covariate_arms.py` (- `scripts/measure_covariate_invariance.py`), - `scripts/regenerate_gs_et_native_gk.py` | MV | the bronze builders and the covariate arms moved to their own modules for the HF move; the regenerator now imports `_raw_build` |
| `scripts/_retention_cohort.py`, `scripts/train_gk_retention.py` | I | the GK-retention cohort: `retains` takes no window at an `"order_only"` anchor (the owner's order-only rule); a derived restart row has no player, so its pressure-on-actor is NaN |
| `scripts/build_xtgk_cohort.py` | I | the xT-GK cohort carries `time_source` to its readers |
| `scripts/validate_xg.py` | X | the validation pairs shots in a time window per period and reports the shot-to-frame gap per `time_source` |
| `scripts/_toy_coordination.py`, `scripts/build_skillcorner_bronze_fixture.py` | S | a toy and a fixture builder |

## Command 3

| File | Key | Cause |
|---|---|---|
| `silly_kicks/tracking/_provider_visibility.py`, `gradientsports.py`, `schema.py`, `_ghost_outfield.py`, `_receiver.py`, `_xshot_occurrence.py`, `_xcross_attempt.py`, `_model_eval.py`, `silly_kicks/causal/opportunities.py`, `scripts/_detection_off.py`, `scripts/hf_jobs/headtohead.py`, `scripts/regenerate_gs_et_native_gk.py`, `scripts/_sc_open_data.py`, `scripts/validate_xg.py` | F | the detection-aware Gradient Sports feed, the recipe record and the `detection_off` switch |
| `silly_kicks/tracking/skillcorner.py` (2 / 2 / 7) | C, F | the ball's `visibility` from `ball_is_detected` (the record's C; the converter now requires the column) |
| `silly_kicks/tracking/_action_time.py` | C | the kick rule reads detected ball frames only (ADR-109) |
| `silly_kicks/xg/_scene.py` | X | the scene masks an undetected position of a detection-aware provider |
| `scripts/_raw_build.py` (+), `scripts/_loader_pining.py` (8 / 8 / 3), - `scripts/measure_covariate_invariance.py`, `scripts/_covariate_arms.py` (+) | MV | moved for the HF move (the SkillCorner bronze keeps `is_detected`) |
| `scripts/hf_jobs/arm_policy.py`, `campaign.py`, `datasets.py`, `registry.py`, `scripts/stage_tracking_corpus.py`, `scripts/_events_verdicts.py`, `scripts/calibrate_coordination.py`, `derive_coordination_params.py`, `validate_coordination_numerics.py`, `validate_team_coordination.py`, `validate_cover_shadow_rq1.py`, `scripts/_parquet_bytes.py` | V | the corpus-visibility label is computed by the launcher and given to the job (owner ruling 74); the staged units keep their licensing visibility; `derive_coordination_params` also runs its occlusion pass only on fully observed providers (ruling 54) |
| `silly_kicks/providers/statsbomb/parse.py` (2 / 2 / 3) | V | a docstring of the shot freeze-frame port (X) names the snapshot's field of view |
| `silly_kicks/vaep/feature_framework.py` (+), - `silly_kicks/vaep/features/core.py` | M | `b070a24c` (4.147.0) |
| `scripts/_parquet_bytes.py` (+ `main`) | V | `561304bf` (4.146.0): its docstring names the visibility fallback |
| `scripts/_toy_corpora.py` (8 / 9 / 24), `scripts/_toy_coordination.py`, `scripts/build_skillcorner_bronze_fixture.py` | S | toys and a fixture with detection flags |

## Command 4

The same 37 files at the three trees.

## Command 5

| File | Key | Cause |
|---|---|---|
| `silly_kicks/tracking/pitch_control/_index.py` (+2), `silly_kicks/tracking/utils.py` (5 -> 7) | M | `aece4fa8` (4.145.0): row offsets of the batch index, and the multi-game link per game and period |
| `silly_kicks/tracking/_ghost_gk.py` (4 -> 1) | C | the score and phase lookups take `(game_id, period_id, time_seconds)` (decision 4) |
| `silly_kicks/tracking/_action_time.py` (+2) | C | searches inside one (game, period) ball track and one restart gap |
| `silly_kicks/xg/_scene.py` (+1) | X | `merge_asof` by game and period, backward, within the tolerance |
| `silly_kicks/coordination/_windows.py` (+2) | R | the positions of the rows that are not `"order_only"` (row positions, not times) |
| `scripts/derive_coordination_params.py` (1 -> 2), `scripts/probe_tracking_baselines.py` (+1) | S | a quantile search in a cumulative distribution, not a time lookup |

## Command 6

| File | Key | Cause |
|---|---|---|
| `silly_kicks/providers/sportec/_dfl_tables.py` (+ `main`) | M | `aece4fa8` (4.145.0), the moved DFL type table |
| `silly_kicks/spadl/_goals.py` | C | the one goal rule |
| `silly_kicks/spadl/schema.py` | C | `restart_kind` of `shot_penalty` |
| - `silly_kicks/tracking/_ghost_gk.py`, `vaep/labels.py`, `vaep/features/context.py`, `win_probability/_model.py`, `win_probability/_state.py` | C | they read `spadl._goals.goal_mask` / `owngoal_mask` now, so the file names no shot type |
| `silly_kicks/xg/_compute.py`, `_features.py`, `_scene.py` | X | the penalty constant and the shot rows of the library xG |
| `silly_kicks/providers/statsbomb/parse.py` | X | the shot freeze frames (`parse_shot_freeze_frames`) |

## The defect this sweep found

The library xG scene read a frame at a shot whose time is not its moment: a SkillCorner derived penalty with a
`"placeholder"` or `"order_only"` `time_source`. Its xG was right (the model's penalty rate), but
`xg_n_masked_positions`, `shot_frames` and `shot_scenes_from_frames` read a frame at the placeholder time, against
the rule that an unmeasured shot reads no frame. `silly_kicks/xg/_scene.py` now gives such a shot no frame, as it does a shot with a NaN time
(`tests/xg/test_scene.py::test_a_shot_whose_time_is_not_its_moment_reads_no_frame`,
`tests/xg/test_compute.py::test_an_unmeasured_penalty_keeps_the_penalty_rate_and_reads_no_frame`).
