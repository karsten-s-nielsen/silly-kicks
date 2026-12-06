# The detection finding: reader sweep

Refit 4.144.0 (PR-S209), spec `docs/superpowers/specs/2026-11-20-release-refit-4144-design.md` section 5.10: the detection
finding's sweep. Each command of section 5.10 ran at the branch point `6eee84ce` (main) and on the branch working tree
of commit 1. Each reader has a row with its evidence. This file is the input of the research drivers' models argument
and of the research re-runs of the release checks.

What changes, in one place:

- **Gradient Sports (GS) is detection-aware**. The converter requires `visibility_native` and
  `confidence_native`. A player or ball row has `visibility` from the feed; `detection_confidence` is the feed's
  `LOW` / `MEDIUM` / `HIGH`, NaN on the ball row (the feed has no ball confidence). GS moves from `_FULLY_OBSERVED_PROVIDERS` to `_DETECTION_AWARE_PROVIDERS`, so every
  detection seam now masks undetected GS rows.
- **GS ball z provenance is per row** (ADR-125): `Z_PROVENANCE["gradientsports"] = "by_visibility"`,
  `z_source_for`: `measured` where the row is detected, `estimated` where it is not.
- **The overhead rule**: `_ball_contact._attribute` calls a contact overhead only where z is above `contact_max_z_m` and
  `z_source == "measured"`. This applies to every provider by its `z_source`.
- **xShot and xCross**: an undetected object of a detection-aware provider reads as absent; the count
  columns `xshot_occurrence_n_masked_positions` and `xcross_attempt_n_masked_positions`; a raise on an all-null
  flag of the players or the ball; the recipe record `detection_off` of each bundle.
- **SkillCorner converter**: `ball_is_detected` is a required input column.
- **The frames schema**: every provider's frames gain `detection_confidence`.
- **Hub pins**: section 5.11.

Decision key:

- **C**: its output changes (on GS frames unless the row says otherwise).
- **R**: the new raise on an all-null detection flag reaches it.
- **I**: not changed; the row gives the reason.
- **N**: a name only (a declaration, an export, a registry row or text).
- **S**: a fixture, probe or test-support script outside the artifact path.

## Command 1: the 11 handoff seams

```bash
git grep -lE "detected_mask|keeper_detection_mask|resolve_detected_keeper_xy|keeper_detected|assert_detection_aware_visibility|detection_aware_provider|_FULLY_OBSERVED_PROVIDERS|_DETECTION_AWARE_PROVIDERS|Z_PROVENANCE|is_aerial|validate_corpus_visibility" 6eee84ce -- silly_kicks scripts
```

Output: 28 files at `6eee84ce`, 25 on the branch. The five converters leave the list because they now call
`z_source_for` instead of reading `Z_PROVENANCE`. `scripts/_detection_off.py` (new) and
`silly_kicks/tracking/_action_time.py` (a new reader) join it. The rows below cover the union, plus the
`z_source_for` callers.

| File | Key | Decision and evidence |
|---|---|---|
| `scripts/_coordination_corpus.py` | C | `:279-285` the corpus gate `assert_detection_aware_visibility` now covers GS; GS frames carry the flag from the converter. Its signals come from `coordination/_signals.py` (below). |
| `scripts/_corpus_visibility.py` | C | `validate_corpus_visibility` (`:18`) checks GS keeper rows; a remedy per provider; `detection_off=` skips a switched provider. Test: `tests/scripts/test_detection_off_switch.py`. |
| `scripts/_detection_off.py` | C | new: the trainers' switch (`detection_off_arg`, `parse_detection_off`, `detected_rows_mask`, the counters). Test: `tests/scripts/test_detection_off_switch.py`. |
| `scripts/_toy_corpora.py` | S | toy frames carry the flags (`:145`). |
| `scripts/derive_coordination_params.py` | C | `detected_mask` (`:85`) masks undetected GS player rows. Test: `tests/scripts/test_derive_coordination_params.py`. Research: `tf58_team_coordination` re-run. |
| `scripts/materialize_tc3_frames.py` | C | `:42-43` refuses GS frames with no flag; `:215` keeper mask applies to GS. |
| `scripts/train_ghost_gk.py` | C | GS keepers filtered to detected rows (`_filter_detected_keepers`), `--detection-off`, the ZERO-DETECTED log, `metrics["detection"]`. Test: `tests/scripts/test_detection_off_switch.py`. |
| `silly_kicks/coordination/_signals.py` | C | `:770-785` GS is `detection_aware`: undetected GS player rows leave the signals. |
| `silly_kicks/feature_glossary.py` | N | `is_aerial` text (`:1106`); the two count entries are new. |
| `silly_kicks/gk_decision/_reconstruct.py` | C | `:182` an undetected GS keeper is not reconstructed (`keeper_detected` is not True). |
| `silly_kicks/gkdv/_engine.py` | C | `:311-317` GS keeper rows are masked. |
| `silly_kicks/reflection.py` | N | the `is_aerial` row (`:185`); `detection_confidence` is `invariant` (`:151`). |
| `silly_kicks/restdefense/_danger.py` | C | `:78` `keeper_detected` on GS. |
| `silly_kicks/restdefense/_structure.py` | C | `:84`, `:93` `resolve_detected_keeper_xy` on GS. |
| `silly_kicks/tracking/__init__.py` | N | exports. |
| `silly_kicks/tracking/_action_time.py` | C | new reader. `_detected` (`:149-162`) keeps only detected ball frames in `_ball_by_period` (`:239`), the kick search of `sync_action_times` for corners and penalties. On GS an undetected ball frame no longer places a corner or penalty kick, so those GS action times can change. The pining loader calls it for GS (`scripts/_loader_pining.py:648`). Test: `tests/tracking/test_action_time.py`. |
| `silly_kicks/tracking/_ball_contact.py` | C | `is_aerial` (`:49`) and `_attribute` read the per-row `z_source`: an overhead contact needs a measured z (the overhead rule). Test: `tests/tracking/test_ball_contact_f3.py`. |
| `silly_kicks/tracking/_ghost_gk.py` | C | `keeper_detection_mask` (`:451-459`) applies to GS keepers. |
| `silly_kicks/tracking/_gk_geometry.py` | C | `:146` the restart keeper position of `resolve_restart_geometry` (`:440`) drops undetected GS keeper rows. |
| `silly_kicks/tracking/_provider_visibility.py` | C | the taxonomy; `MAIN_DETECTION_OFF`, `masking_provider`, `drop_undetected`, `recorded_detection_off`, `PredatesDetectionMaskWarning`. Test: `tests/tracking/test_detection_aware_visibility.py`, doctests. |
| `silly_kicks/tracking/_snapshot.py` | N | `is_aerial` on snapshot rows (`:179`); snapshot `visibility` is unchanged. |
| `silly_kicks/tracking/_warnings.py` | N | warning text (`:34`). |
| `silly_kicks/tracking/features.py` | C | `keeper_detected` in `_gk_influence_at_actions` (`:3523`), `_closing_time_per_series` (`:3797`), `gk_influence_xfns` (`:4028`) on GS. |
| `silly_kicks/tracking/schema.py` | C | `Z_PROVENANCE["gradientsports"] = "by_visibility"`, `z_source_for` (`:109`); `detection_confidence` in `TRACKING_FRAMES_COLUMNS`. Test: `tests/test_tracking_schema.py`. |
| `silly_kicks/tracking/utils.py` | C | `_resolve_action_frame_context` (`:1386-1395`): undetected GS defending-keeper rows drop, so the six `pre_shot_gk_*` features and both `add_pre_shot_gk_*` enrichers are NaN there. |
| `silly_kicks/tracking/gradientsports.py` | C | the converter: the required `visibility_native` / `confidence_native`; `visibility`, `detection_confidence`; `z_source` by row (`:195`). Test: `tests/tracking/test_gradientsports_visibility.py`. |
| `silly_kicks/tracking/kloppy.py`, `metrica.py`, `sportec.py` | I | `z_source_for` returns the same static value `Z_PROVENANCE` gave; the frames gain `detection_confidence`. |
| `silly_kicks/tracking/skillcorner.py` | C | `z_source_for` returns `estimated`, as before; the converter now requires `ball_is_detected` and takes the ball `visibility` from it (Command 5). |

## Command 2: the contact readers

```bash
git grep -lE "detect_ball_contacts|add_ball_contacts|first_contact_in_window|_ball_contact\._attribute|from \._ball_contact|_ball_contact import" 6eee84ce -- silly_kicks scripts
```

Output: 9 files at `6eee84ce` and 9 on the branch, the same set. Not readers (checked): `scripts/hf_jobs/driver.py`
and `scripts/profile_ac1_hotpaths.py` have their own `_attribute`.

| File | Key | Decision and evidence |
|---|---|---|
| `silly_kicks/tracking/_ball_contact.py` | C | The overhead rule and the GS per-row `z_source` (Command 1). |
| `silly_kicks/corners/_windows.py` | C | `first_contact_in_window` (`:23`): GS and SkillCorner corner contacts change where an overhead call needs a measured z. The bundled corner models are refit. |
| `scripts/build_corner_routines.py` | C | trains the corner models on those contacts (the corner refit). |
| `scripts/validate_corners.py` | C | the corner memo; re-run (research table). |
| `scripts/measure_ball_contact_validation.py` | C | `ball_contact_detection`; re-run (research table). |
| `scripts/_loader_pining.py` | N | names `_attribute` in a docstring. |
| `silly_kicks/tracking/features.py` | C | composes the contact columns. |
| `silly_kicks/reflection.py`, `silly_kicks/tracking/__init__.py` | N | registry row; export. |

## Command 3: the GS converter callers

```bash
git grep -lE "gradientsports\.convert_to_frames|gradientsports import convert_to_frames|tracking\.gradientsports|_gs_frame_rows" -- '*.py'
```

Output: 19 files at `6eee84ce`, 24 on the branch (the new GS visibility, detection-confidence and switch tests).
Every caller that builds GS frames passes the two columns.

| File | Key | Decision and evidence |
|---|---|---|
| `scripts/_loader_pining.py` | C | `_gs_frame_rows` carries `visibility_native` and `confidence_native` from the feed. |
| `scripts/regenerate_gs_et_native_gk.py` | C | uses `_gs_frame_rows`; regenerated `tests/regressions/extratime/gs_et/frames.parquet` (+2 columns). |
| `silly_kicks/tracking/kloppy.py` | I | names the GS adapter; the kloppy gateway does not call the native GS converter. |
| `silly_kicks/tracking/_provider_visibility.py` | N | the remedy text. |
| `silly_kicks/tracking/gradientsports.py` | C | the converter. |
| the test modules | C | each GS input carries the flags: `tests/tracking/test_gradientsports_visibility.py`, `test_detection_confidence.py`, `test_gradientsports_player_ids.py`, `test_gradientsports_player_ids_e2e.py`, `test_adapter_extra_time_orientation.py`, `test_tracking_converter_preprocess_kwarg.py`, `tests/scripts/test_loader_pining_gradientsports.py`, `tests/scripts/test_loader_pining_events_only.py`, `tests/tracking/_provider_inputs.py`, and the GS fixture generator `tests/datasets/tracking/gradientsports/generate_synthetic.py` (three parquets regenerated). |

## Command 4: the xShot and xCross callers

```bash
git grep -lE "extract_xshot_features|extract_xcross_features|prepare_xshot_training_data|prepare_xcross_training_data|compute_xshot_occurrence|add_xshot_occurrence|xshot_occurrence_xfns|compute_xcross_attempt|add_xcross_attempt|xcross_attempt_xfns" 6eee84ce -- '*.py'
```

Output: 20 non-test files and 35 test files at `6eee84ce`; 20 and 38 on the branch (new:
`tests/scripts/test_shared_extract.py`, `tests/tracking/test_match_context_lookups.py`,
`tests/tracking/test_xshot_xcross_masking.py`). The default recipe is `detection_off = frozenset()`: GS and
SkillCorner undetected objects read as absent. A fully observed provider (Sportec, IDSSE, Metrica, StatsBomb 360)
is unchanged.

| File | Calls | Frames | Key | Effect, and its test |
|---|---|---|---|---|
| `silly_kicks/tracking/_xshot_occurrence.py` | all five | all | C, R | the masking, the count column, the raise, the recipe record; `from_hub` pins. Tests: `tests/tracking/test_xshot_xcross_masking.py`, `test_model_recipe.py`, `test_hub_pins.py`. |
| `silly_kicks/tracking/_xcross_attempt.py` | all five | all | C, R | the same for xCross. Same tests. |
| `silly_kicks/tracking/features.py` | `*_xfns` | all | C, R | the two `*_xfns` compose the public functions, so every VAEP feature table that uses them changes on GS and SkillCorner frames and meets the raise. Test: `test_xshot_xcross_masking.py`. |
| `silly_kicks/tracking/__init__.py` | exports | - | N | exports; the two count columns. |
| `silly_kicks/atomic/tracking/features.py` | `add_*`, `*_xfns` | SB360 | C, R | the atomic twins delegate to the standard functions. |
| `silly_kicks/causal/opportunities.py` | `extract_*` | all | C | `OpportunityConfig.detection_off`, passed to the extractors. Test: `tests/causal/test_opportunities.py`. |
| `silly_kicks/tracking/_model_eval.py` | `extract_*` | all | C | `_extract_kwargs(..., detection_off=)`, `_model_detection_off`. Test: `tests/tracking/test_model_recipe.py`. |
| `scripts/train_xshot_occurrence.py` | prepare | GS, SkillCorner, SB360, TC3 | C | `--detection-off`; the recipe in the bundle; `cv_oof.parquet`. Tests: `tests/scripts/test_detection_off_switch.py`, `test_two_arm_ship.py`. |
| `scripts/train_xcross_attempt.py` | prepare | GS, SkillCorner, SB360, TC3 | C | the same; the probe params carry `detection_off`. Same tests. |
| `scripts/hf_jobs/headtohead.py` | prepare | the campaign's | C | `check_detection_sets` refuses a head-to-head of two detection sets. Test: `tests/scripts/hf_jobs/test_headtohead.py`. |
| `scripts/validate_hub_variants.py` | `compute_*` | synthetic | I | scores the Hub variants on a synthetic frame with no detection-aware provider; reads the pins. Test: `tests/scripts/test_hub_variants_driver.py`. |
| `scripts/derive_opengoal_range.py` | prepare | GS | C | `openGoal` on GS: undetected blockers now read as absent. A maintainer driver; research re-run below (`tf19_*`). |
| `scripts/measure_box_constant_delta.py` | prepare (xCross) | TC3 (with GS) | C | the `training_flip` block; research re-run. |
| `scripts/measure_f1b_feature_delta.py` | prepare | TC3 | I | ADR-106 cites its float32-against-float64 delta. Both sides read the same frames with the same recipe, so the mask changes both alike and the storage delta it measures stands. |
| `scripts/measure_covariate_invariance.py` | `extract_*` | Metrica, SkillCorner, Sportec slims | C | the reusable two-tree geometry instrument (`docs/research/covariate_invariance/`). On the branch its current arm RAISED on the SkillCorner slim (the kloppy gateway, no flag). It now holds detection fixed across its arms: `_observed_recipe` passes `MAIN_DETECTION_OFF_*` wherever the extractor takes `detection_off`, and a baseline tree that predates the recipe reads every provider as observed anyway. Test: `tests/scripts/test_measure_covariate_invariance.py` (RED on the raise, then GREEN). |
| `scripts/measure_platform_probe.py` | `xcross_attempt_xfns` | synthetic | I | no detection-aware provider. |
| `scripts/render_sb360_matrix.py` | `add_xshot_occurrence` | SB360 | C | SB360 is fully observed, but the matrix renders the SB360 registry (fixture-4) and the bundled xShot model (refit); re-rendered in the release checks (research table). |
| `scripts/audit_velocity_fixtures.py` | `add_xcross_attempt` | SB360 | I | SB360 only. Test: `tests/scripts/test_audit_velocity_fixtures.py`. |
| `scripts/make_xshot_directional_fixture.py` | `extract_xshot_features` | Metrica, SkillCorner, Sportec slims | S | RAISED on the branch: the SkillCorner slim comes through the kloppy gateway and carries no flag. It now passes `detection_off=MAIN_DETECTION_OFF_XSHOT` (every provider read as observed, main's rule): the fixture pins direction, not detection. Reproduction: below. Test: `tests/tracking/test_xshot_occurrence_integration.py::test_generator_reproduces_the_committed_rows`. |
| `scripts/make_xcross_directional_fixture.py` | `extract_xcross_features` | synthetic | I | synthetic states, no detection-aware provider. Reproduction: below. |

The 38 test modules: each passed on the DGX (aarch64) on the branch, in one of three runs: the detection-switch run, the
5.7-5.9 run (79 files, 1805 passed) and the caller run of this task (`-m "not e2e"`). The caller run covered the
17 modules the earlier runs did not name: `tests/scripts/test_shared_extract.py`,
`tests/test_bundled_models_load_on_float32_commit1.py`, `tests/tracking/test_ball_carrier.py`,
`test_feature_contract.py`, `test_frame_aware_xfns_dup_action_id.py`, `test_match_context_lookups.py`,
`test_position_only_bundled.py`, `test_position_only_extractors.py`, `test_velocity_feature_contract.py`,
`test_velocity_variant_resolution.py`, `test_xcross_attempt_e2e.py`, `test_xcross_attempt_real_data.py`,
`test_xcross_attempt_velocity_contract.py`, `test_xcross_return_meta.py`, `test_xshot_id_dtype.py`,
`test_xshot_velocity_guard.py`, `test_xshot_xcross_masking.py`, and the consumers of the four registry helpers
in the list (`tests/sb360/_entries/_gk.py`, `_regenerate.py`, `_registry.py`;
`tests/tracking/_mirror_registry.py`, `_mirror_entries/trained_and_das.py`): the eight `tests/sb360/test_*.py`
files and `tests/tracking/test_mirror_registry.py`.

### The two directional-fixture generators

Each generator first ran at pure `6eee84ce` (a clean clone of that commit on the DGX) and then on the branch.

- `make_xcross_directional_fixture.py`: at `6eee84ce` and on the branch the output is content-equal
  (`check_exact`) to `tests/datasets/tracking/xcross_directional/frozen_rows.parquet`.
- `make_xshot_directional_fixture.py`: at `6eee84ce` on x86 the output is content-equal; on aarch64 `DefDist_0`
  differs in the last digit (`0.09886843692572195` against `...196`). On the branch it raised (above) until the
  recipe change; with it, the output on x86 is content-equal to
  `tests/datasets/tracking/xshot_directional/frozen_rows.parquet`.
- Bytes: both committed files were written by `parquet-cpp-arrow 23.0.1`; the installed writer is 24.0.0. Each
  committed table, rewritten by the installed writer, is byte-identical to its generator's output. So the only
  byte difference is the writer version. The committed fixtures do not change.

## Command 5: the SkillCorner converter callers

```bash
git grep -lE "skillcorner\.convert_to_frames|skillcorner import convert_to_frames|_skillcorner\.convert_to_frames|tracking\.skillcorner" 6eee84ce -- '*.py'
```

Output: 16 files at `6eee84ce`, 19 on the branch (new: `scripts/build_skillcorner_bronze_fixture.py`,
`tests/tracking/test_detection_aware_visibility.py`, `tests/tracking/test_detection_confidence.py`).

| File | Key | Decision and evidence |
|---|---|---|
| `silly_kicks/tracking/skillcorner.py` | C | the converter: `ball_is_detected` required; the ball `visibility` comes from it. |
| `scripts/_loader_pining.py` | C | `_skillcorner_bronze` carries the feed's ball `is_detected` as `ball_is_detected`; all three `convert_to_frames` calls get it. |
| `scripts/build_skillcorner_bronze_fixture.py` | S | new (owner ruling 2026-11-22): rebuilds `tests/datasets/tracking/sk_metrica_builder/` from the pining cache of open-data match 2011166 with `_skillcorner_bronze`, so the bronze carries the flag. A second run is byte-identical. |
| `scripts/_coordination_corpus.py`, `scripts/_corpus_visibility.py`, `scripts/materialize_tc3_frames.py` | N | name the module (remedy text, a provider list); they read frames, they do not call the converter. |
| `silly_kicks/tracking/_provider_visibility.py` | N | the remedy names `is_visible` and `ball_is_detected`. |
| `silly_kicks/tracking/metrica.py` | N | the module docstring names the SkillCorner builder. |
| `tests/tracking/test_skillcorner_builder.py`, `test_skillcorner_pitch_dims.py`, `test_skillcorner_s1_gate.py`, `test_skillcorner_within_pitch_invariant.py` | C | their bronze builders pass the flag. |
| `tests/invariants/conftest_id_scalar.py`, `tests/tracking/test_detection_confidence.py` | C | build through `tests/tracking/test_skillcorner_builder._bronze`, which passes the flag. |
| `tests/test_tracking_cross_provider_parity.py`, `tests/test_tracking_kloppy.py`, `tests/test_tracking_realistic_fixtures.py` | I | SkillCorner reaches them through the kloppy gateway (`datasets.tracking.skillcorner.generate_synthetic`, `_lakehouse_adapter.lakehouse_to_kloppy_dataset`), not the native converter. |
| `tests/calibration/test_loader_pining.py` | I | patches `convert_to_frames`; it checks the chain, not the input. |
| `tests/tracking/test_detection_aware_visibility.py` | N | names the module in the keeper-wrapper tests. |

SkillCorner fixtures: `sk_metrica_builder/skillcorner_bronze.parquet` is rebuilt with the flag (above);
`skillcorner/lakehouse_derived.parquet` feeds the kloppy gateway (no change); `action_context_slim/skillcorner_slim.parquet`
and `skillcorner_expected.parquet` are frames, not bronze input (no change).

## Command 6: the Hub sites (section 5.11)

| Site | Key | Decision and evidence |
|---|---|---|
| `silly_kicks/tracking/_xshot_occurrence.py`, `_xcross_attempt.py`, `_ghost_gk.py`, `_ghost_outfield.py` `from_hub` | C | `_HUB_PINS`; the default load takes the pin and checks the `SHA256SUMS` digest (`IntegrityError`); an explicit `revision` skips the check. Test: `tests/tracking/test_hub_pins.py`. |
| `scripts/_hub_publish.py` | C | `publish_model_with_card`, `upload_model_only`, `publish_card_only` take a required `revision` and refuse `main` of a registered repository. Tests: `tests/scripts/test_hub_publish_guard.py`, `test_publish_model_card.py`. |
| the five publish scripts | C | a required `--tag`; the read-back reads the tag. Same tests. |
| `scripts/hf_jobs/adopt.py` `publish`, `post_verify`, `bootstrap_observed` | C | the release tag on every write; every read at the tag; `main` unchanged before and after; the pre-write pin check; `bootstrap_observed` reads the pin. Tests: `tests/scripts/hf_jobs/test_publish_verify.py`, `test_adopt.py`. |
| `scripts/hf_jobs/driver.py` `publish --tag` | C | Test: `tests/scripts/hf_jobs/test_hf_driver.py::test_main_publish_passes_the_release_tag`. |
| `scripts/validate_hub_variants.py` | C | the mirror gate reads each pinned repository at its pin; `--pins` checks each pin (all 9 held on 2026-11-22). Test: `tests/scripts/test_hub_variants_driver.py`. |

## Command 7: the frames schema readers

```bash
git grep -l TRACKING_FRAMES_COLUMNS 6eee84ce -- silly_kicks scripts
```

Output: 26 files at `6eee84ce` and on the branch. The new column is `detection_confidence` (`category`, the closed
vocabulary `LOW` / `MEDIUM` / `HIGH` of the GS feed; NaN where the provider has no confidence and on a GS ball row).

| File | Key | Decision and evidence |
|---|---|---|
| `silly_kicks/tracking/schema.py` | C | declares the column in `TRACKING_FRAMES_COLUMNS` and every provider alias. Test: `tests/test_tracking_schema.py` (the count and the set). |
| `silly_kicks/tracking/gradientsports.py`, `kloppy.py`, `metrica.py`, `skillcorner.py`, `sportec.py` | C | each emits the column (`final = pd.DataFrame({c: df[c] for c in ..._TRACKING_FRAMES_COLUMNS})`). |
| `silly_kicks/tracking/_snapshot.py` | C | snapshot frames carry the column (NaN); the ADR-058 cast covers it. |
| `silly_kicks/reflection.py` | C | `detection_confidence` is `invariant` (`:151`). |
| `silly_kicks/tracking/__init__.py` | N | exports. |
| `silly_kicks/atomic/spadl/utils.py`, `silly_kicks/spadl/utils.py`, `silly_kicks/tracking/_ball_carrier.py`, `_defensive_line.py`, `_ghost_gk.py`, `_gk_identification.py`, `_gk_influence.py`, `_gk_resolve.py`, `_line_breaking.py`, `_player_influence.py`, `_space_creation.py`, `_team_shape.py`, `features.py`, `preprocess/_smoothing.py`, `utils.py`, `silly_kicks/vaep/base.py`, `silly_kicks/vaep/feature_framework.py` | I | docstring references to the frame shape; each selects the columns it reads by name, so an added column passes through. |

External readers (the lakehouse, named by C): `src/analytics/action_context/sk_frame_adapters.py:39-65`
(`_AC_FRAME_COLUMNS`) and `tracking_frame_spill.py:39` (`_BUILT_FRAME_DTYPES_BASE`, with its parity test) gain the
column; the CHANGELOG entry names each one as breaking or unchanged.

## The five models with the switch: the scoring path

| Model | Scoring reads a detection rule? | Evidence |
|---|---|---|
| `XShotOccurrenceModel` | yes | `compute_xshot_occurrence` masks with the bundle's recipe: `masking_provider(frames, detection_off=getattr(m, "detection_off", MAIN_DETECTION_OFF_XSHOT))` (`_xshot_occurrence.py:1130`). A bundle with no record scores as `main` did and warns (`PredatesDetectionMaskWarning`). |
| `XCrossAttemptModel` | yes | the same (`_xcross_attempt.py:1012`). |
| `GhostGkModel` | no | `detection_off` is read at fit, save and load only (`_ghost_gk.py:1990`, `:2043`, `:2416`, `:2526`); the serve path reads the library's keeper mask, not the recipe. |
| `GhostOutfieldModel` | no | fit only (`_ghost_outfield.py:675`). |
| `ReceiverModel` | no | fit and the `to_dict` / `from_dict` record only (`_receiver.py:320`, `:457`, `:479`). |

## SB360 fixture-4 (owner ruling 2026-11-22)

The caller run found `tests/sb360/test_axis_locks.py::test_applicability_class_matches_the_registry[add_defensive_credit]`
red on the branch and green at `6eee84ce`. Cause: the 2026-11-21 defensive-credit correction (shot rules on real
shots only) removed every credit on fixture-3 (`n_defensive_credits` 0 on every probe). The registry's
`region_support` for net, minus and n came only from the non-shot rows that the correction removed. The owner chose
a pressed shot in the fixture. `tests/sb360/_fixture.py` adds action 10, a second home shot in its own frame, pressed
by away #27 0.71 m from the ball (inside the 3.0 m in-box radius, behind the ball). Actions 0-9 do not change.
`FIXTURE_VERSION` is `sb360-fixture-4`.

- A first try moved #27 next to the action-2 shooter instead. #27 then was the player nearest the ball, so
  possession at that frame read as the away team's and xShot and xCross went all-NaN on the full roster
  (`no_signal`). A new action keeps every fixture-3 scene, as fixture-3 itself did when it added actions 6-9.
- add_defensive_credit: one real credit (`n_defensive_credits` 1, net -0.12); its five applicability classes hold.
- Every observation lock holds unchanged.
- The `near` probe now relocates #27 at frame 10 (fixture-3: the home keeper at the goal kick, which outfield
  features ignore). 22 applicability classes move from `no_support` to `region_support`, each with a real near
  delta: add_defensive_line (4 columns), add_line_break, add_off_ball_context, add_shape_graph (3), add_team_shape
  (9), add_xcross_attempt, add_xshot_occurrence, and `restdefense.compute_rest_defense`
  `rd_danger_behind_line_gk` and `rd_gk_coverage_behind_line`. 19 recorded `applicability_deltas` are refreshed to
  the fixture-4 values (measured on x86).
- The eight `tests/sb360` test files: 332 passed (DGX).

## Research (step 2)

```bash
git grep -li gradientsports 6eee84ce -- docs/research
```

Output: 49 files in 24 directories and 1 file at the root of `docs/research`. The section 5.10 count of 26
directories counted differently; this command is the one of record. Added: the corner memo
`docs/research/corner_routines/README.md`. The SkillCorner research that reads contacts is `ball_contact_detection`
(its corpus is GS, IDSSE and SkillCorner) and nothing else: `git grep -lic contact 6eee84ce -- docs/research` gives
only that directory, the corner memo and `sb360_coverage/README.md` (SB360 only).

A **re-run** reads, directly or through a model the release campaign refits, a GS detection mask, the GS ball z, `is_aerial`
or a contact. It runs in the release checks on a clean checkout of commit 2, with the campaign's models as a declared input
where it reads one.

| Files | Class | Driver | Reads a model | Reason |
|---|---|---|---|---|
| `adr028_rc4_orientation/README.md` | unchanged | `scripts/measure_rc4_orientation.py` | no | orientation (`acting_team_attacks_rtl`, `compute_attacking_direction`) reads no detection seam; GS is named in the corpus only. |
| `ball_contact_detection/metrics.json`, `report.md` | re-run | `scripts/measure_ball_contact_validation.py` | no | contacts: the overhead rule and the per-row GS `z_source`. |
| `box_constant_delta/README.md` | re-run | `scripts/measure_box_constant_delta.py` | no | its `training_flip` block runs `prepare_xcross_training_data` over 64 GS matches; xCross now masks undetected GS objects. Its `classify_flips` geometry counts read every outfield row and stay. |
| `cover_shadow_identity/agreement.json` | unchanged | `scripts/measure_cover_shadow_argmax_agreement.py` | no | `_cover_shadows.py` reads no detection seam. |
| `cross-definition/caller-sweep.md` | unchanged | - | no | a sweep record; no measured number. |
| `cross-definition/cross_definition.json` | unchanged | `scripts/build_cross_definition.py` | no | the start line is measured on events (`classify_deliveries`). |
| `cross-definition/native-timing-metrics.json` | unchanged | off-repo (named in the file) | no | its GS block compares event times with the ELASTIC alignment (`align_events_to_frames`), which reads no detection flag. The GS kick search that does (`_action_time._ball_by_period`) is not one of its measures. |
| `das_native_parity/README.md`, `metrics.json`, `performance.json` | unchanged | `scripts/validate_das_native_parity.py` | no | engine against engine on the same frames; DAS reads no detection seam. |
| `f1b_float32/findings.md` | unchanged | `scripts/validate_receiver_widening.py` | no | float32 against float64 on the same input on both sides. |
| `ghost_gk_spread_aggregates/harness/01_build_queries.py` | re-run | the harness `01`-`10` | yes: ghost-GK | the harness scores the bundled ghost-GK model (`02_ground_truth_36k.py`), which the campaign refits on detected GS keepers. |
| `gs_input_convention/README.md`, `metrics.json` | unchanged | `scripts/measure_gs_shot_distribution.py` | no | events only (`detect_input_convention`). |
| `gs_keeper_clamp/findings.md` | unchanged | - | no | the clamp is measured on the raw GS keeper x (`validate_gk_position_clamp`), which reads no detection seam. |
| `sb360_coverage/behaviour_matrix.md` | re-run | `scripts/render_sb360_matrix.py` | yes: xShot (through `add_xshot_occurrence`) | the matrix is rendered from the SB360 registry, which changes with fixture-4, and from the bundled xShot model, which the campaign refits. |
| `tf19_entanglement/README.md`, `metrics.json` | re-run | `scripts/validate_xshot_causal.py` | no | `OpportunityConfig` extracts xShot features on 64 GS matches; they are masked now. |
| `tf19_instrument_responsiveness/metrics.json` (the manual reduce script is retired, owner ruling 2026-11-23: the pipeline's report stage is the reduce) | re-run | `scripts/build_tf19_instrument_responsiveness.py` | yes: ghost-GK | the GS keeper rows (`keeper_detection_mask`) and the refit ghost-GK model. |
| `tf19_pr2/decision_table.md` | re-run | the release campaign (`train_xcross_attempt.py`, `train_ghost_gk.py`) | yes: xCross, ghost-GK | the figures are those of the bundled models; they are re-read from the refit bundles, as in its 4.74.0 refresh (no probe re-run). |
| `tf19_pr3b/metrics.json` | re-run | `scripts/validate_xs_probe.py` | yes: ghost-GK, xShot | the GK-substitution probe on GS frames, with both models refit. |
| `tf19_pr3b_xs_v2/README.md`, `metrics.json`, `metrics_rerun_clean_provenance.json` | re-run | `scripts/validate_xs_probe.py` | yes: ghost-GK, xShot | the same probe (both earlier runs stay as the record of their commits). |
| `tf24_stage2_refresh/README.md`, `calibration_report.json`, `calibration_report.md`, `invalidation.json` | re-run | `scripts/calibrate_tracking_defaults.py --stage 2` | no (the frozen exogenous xT has no switch) | its features run `add_pre_shot_gk_context` (`calibration/_features.py:204`), which drops undetected GS defending-keeper rows. |
| `tf58_team_coordination/derivation.json`, `calibration.json`, `metrics.json`, `numerics_noflip.json` | re-run | `derive_coordination_params.py`, `calibrate_coordination.py`, `validate_team_coordination.py`, `validate_coordination_numerics.py` | no | the coordination signals mask undetected GS player rows. `calibration.json` joins the list by owner ruling 65 (2026-11-25): the two validation drivers take `derivation.json` and `calibration.json` as declared inputs and refuse to run without them. |
| `tf60_layer3_construct_validity/harness/predictive_validity.py`, `predval_findings.json` | re-run | `scripts/build_tf60_layer3_arm_values.py` | yes: ghost-GK, ghost-outfield | GS keeper rows and both refit ghost models. |
| `xcross_causal/metrics.json` | re-run | `scripts/validate_xcross_causal.py` | no | xCross features on GS are masked. |
| `xtgk_comparability/comparability_report.json`; `xtgk_possession_value/GATE_FINDINGS.md`, `LAKEHOUSE_HANDOFF.md`, `gate.json`; `xtgk_test_production_parity_audit.md`; `xtgk_v2_construct_validity/` (8 files) | unchanged | the xT-GK drivers | no | `silly_kicks/xtgk` calls no detection seam; the GS action-time change touches corner and penalty kicks only, which xT-GK (keeper possessions) does not read. |
| `corner_routines/README.md` | re-run | `scripts/build_corner_routines.py`, `scripts/validate_corners.py` | yes: the corner models | the contacts change (the overhead rule, GS z); the corner models are refit. |

`scripts/derive_opengoal_range.py` (TF-19 S6) reads `openGoal` on GS and changes with the mask. Its output feeds
the TF-19 threshold, so it re-runs with the `tf19_*` set.

### SkillCorner xShot and xCross research (owner ruling 2026-11-22)

The detection mask also masks SkillCorner in xShot and xCross: `main` read SkillCorner as observed for these two models
(`MAIN_DETECTION_OFF = {gradientsports, skillcorner}`), and the refit default masks undetected SkillCorner objects.
The owner extended the rule to the research that reads xShot or xCross features or bundles on SkillCorner frames.
Command: `git grep -liE "xshot|xcross|opengoal|xs_probe|occurrence|attempt model" 6eee84ce -- docs/research`, less
the 49 files above.

| Files | Class | Driver | Reads a model | Reason |
|---|---|---|---|---|
| `covariate_invariance/metrics.json`, `report.md` | unchanged | `scripts/measure_covariate_invariance.py` | no | the instrument measures geometry and now holds detection fixed at `main`'s rule on both arms (Command 4), so its numbers are those of `main`. |
| `position_only_variants/xcross_velocity_vs_position_only.json`, `xshot_velocity_vs_position_only.json` | re-run | `scripts/compare_position_only_variants.py` | yes: the four xShot and xCross bundles | it compares the `metrics.json` of the velocity and position-only bundles; the campaign refits all four. |
| `pr5_platform_atol/README.md`, `metrics.json`, `aarch64-linux-py3.12.json`, `amd64-windows-py3.14.json` | unchanged | `scripts/measure_platform_probe.py` | no | the feature-contract fingerprint on a synthetic probe frame with no detection-aware provider; a refit bundle's fingerprint is computed on the same frame. |
| `trained_artifact_integrity/audit_2026-10-18.md`, `verdicts/*.json` (10) | re-run | `scripts/validate_trained_artifact_integrity.py` (the campaign's certification, `scripts/hf_jobs/adopt.py`) | yes: each xShot and xCross bundle | the ADR-126 verdict of each bundle; every refit bundle gets its own. |
| `box_constant_delta/metrics.json` | re-run | `scripts/measure_box_constant_delta.py` | no | the same run as its `README.md` (above). |
| `xcross_causal/README.md`, `report.md` | re-run | `scripts/validate_xcross_causal.py` | no | the same run as its `metrics.json` (above). |
| `cross-definition/native-timing.md`, `start-line.md` | unchanged | as their JSON files | no | the same reasons as `native-timing-metrics.json` and `cross_definition.json`. |
| `f1b_float32/metrics.json` | unchanged | `scripts/validate_receiver_widening.py` | no | float32 against float64 on the same input. |
| `f1b_float32/hub_smoke.json` | unchanged | `scripts/validate_hub_variants.py` | no | a dated smoke of the Hub variants of its release; this release's own check after the publish writes its own record. |
| `tf19_pr2/hf_upload_instructions.md` | unchanged | - | no | instructions; no measured number. |
| `research-batch-2026-10/VETTING.md` | unchanged | - | no | a vetting record of TODO rows; no number from the library. |
| `sb360_licensed_coverage/coverage.md` | unchanged | - | no | SB360 only (fully observed). |
| `skillcorner_corpus/schema_new_events.txt` | unchanged | - | no | the SkillCorner events schema; no xShot or xCross number. |
