# The idsse_half goldens: every changed value (owner rulings 75-78, 81)

`tests/datasets/tracking/idsse_half` is its generator's output under the lock environment (pandas 2.3.3, pyarrow
24.0.0). The goldens of the pipelines that stage it are re-made from their recorded mains (6eee84ce; the two
causal validators with owner ruling 78's one change) on the new fixture. This file lists every value that changes,
before and after. The causes are the fixture's: the repaired action times (`time_source`; a mean shift of 1.16 s
and a goalkick at 1199.64 s moved inside the 20-minute window: 376 actions, was 375), the open-play cross
definition (4 passes become crosses, the 2 short corners become crossed corners) and the frames' new
`detection_confidence` and `z_source` columns. `build_tf19_instrument_responsiveness` does not change.

Each golden's `RECORD.json` changes its provenance only: the file hashes, the new key `entry_point_sha256` (in all
8), and the new key `main_note` (in the two causal validators); `made_from_tree` stays 6eee84ce. A `report.md`
restates its `metrics.json` values.
The keys the golden compare leaves out (the run's commit, tree and timings, temporary output paths) are not listed.

## `measure_ball_contact_validation`

`metrics.json`: 52 of 62 values change.
- `per_provider.idsse.*` (26 values) repeats the `overall.*` changes below value for value.

| value | before | after |
|---|---|---|
| `overall.n_resolved` | `1023` | `992` |
| `overall.n_events` | `375` | `376` |
| `overall.unresolved_rate` | `0.06830601092896176` | `0.0965391621129326` |
| `overall.signed_offset_s.p10` | `-2.443200000000027` | `-0.2799999999999869` |
| `overall.signed_offset_s.p25` | `-1.389500000000055` | `-0.07999999999994145` |
| `overall.signed_offset_s.p50` | `-0.5260000000000673` | `-0.03999999999996362` |
| `overall.signed_offset_s.p75` | `-0.054500000000018645` | `0.0` |
| `overall.signed_offset_s.p90` | `0.28080000000002786` | `0.19999999999998863` |
| `overall.agreement_vs_tolerance.agree_within_0.2s` | `0.184` | `0.773936170212766` |
| `overall.agreement_vs_tolerance.agree_within_0.5s` | `0.408` | `0.8617021276595744` |
| `overall.agreement_vs_tolerance.agree_within_1.0s` | `0.608` | `0.9202127659574468` |
| `overall.confidence_pct.p10` | `0.44997178508408586` | `0.47732761169332977` |
| `overall.confidence_pct.p25` | `0.6113111969721674` | `0.6317366643171954` |
| `overall.confidence_pct.p50` | `0.8145643563074404` | `0.8229974190350108` |
| `overall.confidence_pct.p75` | `0.9168895580235692` | `0.9186814821529231` |
| `overall.confidence_pct.p90` | `0.9589084929553677` | `0.9591462890563469` |
| `overall.confidence_calibration.low.n` | `6` | `5` |
| `overall.confidence_calibration.low.event_match_rate` | `0.16666666666666666` | `0.2` |
| `overall.confidence_calibration.mid.n` | `293` | `263` |
| `overall.confidence_calibration.mid.event_match_rate` | `0.15358361774744028` | `0.2737642585551331` |
| `overall.confidence_calibration.high.event_match_rate` | `0.20027624309392264` | `0.42679558011049723` |
| `overall.velocity_change_ms_pct.p10` | `1.2039658233394632` | `1.3050019581669428` |
| `overall.velocity_change_ms_pct.p25` | `2.7414251287153535` | `3.00520241064478` |
| `overall.velocity_change_ms_pct.p50` | `6.797257958602279` | `7.0378678281020965` |
| `overall.velocity_change_ms_pct.p75` | `11.214541169361098` | `11.413215333196021` |
| `overall.velocity_change_ms_pct.p90` | `16.112361361114484` | `16.367852875623736` |

`report.md`: 35 -> 35 lines, 12 change; it restates the values above.

## `build_layer2_spells`

`layer2_spells.parquet`: 142 -> 142 rows; columns equal.
- 4 rows change, in the columns `Y`, `Y_attempt`, `Y_close_attempt`.

| row | column | before | after |
|---|---|---|---|
| 6 | `Y` | `0` | `1` |
| 6 | `Y_attempt` | `0` | `1` |
| 6 | `Y_close_attempt` | `0` | `1` |
| 132 | `Y` | `0` | `1` |
| 132 | `Y_attempt` | `0` | `1` |
| 132 | `Y_close_attempt` | `0` | `1` |
| 133 | `Y` | `0` | `1` |
| 133 | `Y_attempt` | `0` | `1` |
| 133 | `Y_close_attempt` | `0` | `1` |
| 134 | `Y` | `0` | `1` |
| 134 | `Y_attempt` | `0` | `1` |
| 134 | `Y_close_attempt` | `0` | `1` |

`layer2_spells_manifest.json`: 0 of 14 values change.

## `run_signoff_power`

`metrics.json`: 14 of 30 values change.

| value | before | after |
|---|---|---|
| `att.Y_attempt.base_rate` | `0.06338028169014084` | `0.09154929577464789` |
| `att.Y_attempt.anchors.0.1.true_effect` | `0.006338028169014085` | `0.009154929577464789` |
| `att.Y_attempt.anchors.0.1.base_rate` | `0.06338028169014084` | `0.09154929577464789` |
| `att.Y_attempt.anchors.0.15.true_effect` | `0.009507042253521126` | `0.013732394366197184` |
| `att.Y_attempt.anchors.0.15.base_rate` | `0.06338028169014084` | `0.09154929577464789` |
| `att.Y_attempt.anchors.0.2.true_effect` | `0.01267605633802817` | `0.018309859154929577` |
| `att.Y_attempt.anchors.0.2.base_rate` | `0.06338028169014084` | `0.09154929577464789` |
| `att.Y_close_attempt.base_rate` | `0.035211267605633804` | `0.06338028169014084` |
| `att.Y_close_attempt.anchors.0.1.true_effect` | `0.003521126760563381` | `0.006338028169014085` |
| `att.Y_close_attempt.anchors.0.1.base_rate` | `0.035211267605633804` | `0.06338028169014084` |
| `att.Y_close_attempt.anchors.0.15.true_effect` | `0.00528169014084507` | `0.009507042253521126` |
| `att.Y_close_attempt.anchors.0.15.base_rate` | `0.035211267605633804` | `0.06338028169014084` |
| `att.Y_close_attempt.anchors.0.2.true_effect` | `0.007042253521126762` | `0.01267605633802817` |
| `att.Y_close_attempt.anchors.0.2.base_rate` | `0.035211267605633804` | `0.06338028169014084` |

## `build_tf60_layer3_arm_values`

`layer3_arm_values.parquet`: 147 -> 142 rows; columns equal.
- Keyed by `game_id`, `period_id`, `action_id`: 20 rows leave, 15 rows arrive.
  - rows that leave: J03WMX, 1, 0; J03WMX, 1, 146; J03WMX, 1, 149; J03WMX, 1, 15; J03WMX, 1, 155; J03WMX, 1, 176; J03WMX, 1, 2; J03WMX, 1, 219; J03WMX, 1, 244; J03WMX, 1, 259; J03WMX, 1, 266; J03WMX, 1, 275; J03WMX, 1, 299; J03WMX, 1, 30; J03WMX, 1, 312; J03WMX, 1, 314; J03WMX, 1, 315; J03WMX, 1, 316; J03WMX, 1, 325; J03WMX, 1, 7.
  - rows that arrive: J03WMX, 1, 115; J03WMX, 1, 118; J03WMX, 1, 136; J03WMX, 1, 170; J03WMX, 1, 172; J03WMX, 1, 251; J03WMX, 1, 264; J03WMX, 1, 272; J03WMX, 1, 3; J03WMX, 1, 313; J03WMX, 1, 35; J03WMX, 1, 352; J03WMX, 1, 359; J03WMX, 1, 56; J03WMX, 1, 85.
- Of the 127 rows in both, 125 change: `rd_num_superiority` 72, `rd_compactness_x` 124, `rd_outfield_deter_threat` 115, `rd_outfield_deter_space` 125, `rd_gk_deter_threat` 117, `rd_gk_deter_space` 125.

`layer3_arm_values_manifest.json`: 5 of 41 values change.

| value | before | after |
|---|---|---|
| `n_frames_in` | `147` | `142` |
| `n_frames_scored` | `147` | `142` |
| `arm_values_written.n_rows` | `147` | `142` |
| `arm_values_written.n_outfield_nonnull` | `147` | `142` |
| `arm_values_written.n_gk_nonnull` | `147` | `142` |

## `measure_cover_shadow_argmax_agreement`

`agreement.json`: 39 of 49 values change.

| value | before | after |
|---|---|---|
| `n_actions_scored` | `375` | `376` |
| `n_qualifying` | `317` | `340` |
| `agreement_rate` | `0.04100946372239748` | `0.052941176470588235` |
| `agreement_wilson95[0]` | `0.024120074193333643` | `0.03374664825709931` |
| `agreement_wilson95[1]` | `0.0688903085001824` | `0.0821253113894356` |
| `n_agree` | `13` | `18` |
| `n_disagree` | `304` | `322` |
| `disagreement_harm_exact_units.n` | `286` | `295` |
| `disagreement_harm_exact_units.median` | `0.5462033808495557` | `0.5297411888991954` |
| `disagreement_harm_exact_units.p90` | `1.9917726501761157` | `2.142240200999236` |
| `disagreement_harm_exact_units.max` | `4.128536289890888` | `3.887632925870883` |
| `disagreement_harm_as_fraction_of_max.median` | `0.999940606859963` | `0.999552466723964` |
| `max_def_distribution.n_exactly_zero` | `58` | `36` |
| `max_def_distribution.n_nonzero` | `317` | `340` |
| `max_def_distribution.smallest_20_nonzero[0]` | `8.157812469988812e-08` | `1.8454592963469338e-07` |
| `max_def_distribution.smallest_20_nonzero[1]` | `2.6678906106525346e-07` | `5.684349155821167e-07` |
| `max_def_distribution.smallest_20_nonzero[2]` | `5.684349155821167e-07` | `2.222063760992654e-06` |
| `max_def_distribution.smallest_20_nonzero[3]` | `5.684349160262059e-07` | `3.8653574270242075e-06` |
| `max_def_distribution.smallest_20_nonzero[4]` | `2.2220637614367433e-06` | `1.1119107487875994e-05` |
| `max_def_distribution.smallest_20_nonzero[5]` | `1.777167607919239e-05` | `5.927127850124947e-05` |
| `max_def_distribution.smallest_20_nonzero[6]` | `2.8535640614890667e-05` | `0.00011641982934929018` |
| `max_def_distribution.smallest_20_nonzero[7]` | `3.485973601513592e-05` | `0.00012894102802096796` |
| `max_def_distribution.smallest_20_nonzero[8]` | `5.582524884983897e-05` | `0.00013602997225881097` |
| `max_def_distribution.smallest_20_nonzero[9]` | `5.8694278402882105e-05` | `0.00014869003247941492` |
| `max_def_distribution.smallest_20_nonzero[10]` | `7.638916781349536e-05` | `0.00022889666957758015` |
| `max_def_distribution.smallest_20_nonzero[11]` | `8.522698237101167e-05` | `0.0002661945253956688` |
| `max_def_distribution.smallest_20_nonzero[12]` | `0.00010801732971010836` | `0.0003107829659683148` |
| `max_def_distribution.smallest_20_nonzero[13]` | `0.00018354062764247558` | `0.00032683834869695616` |
| `max_def_distribution.smallest_20_nonzero[14]` | `0.0002094985040486108` | `0.0003758766413528569` |
| `max_def_distribution.smallest_20_nonzero[15]` | `0.00023028244809975007` | `0.00040940980452219833` |
| `max_def_distribution.smallest_20_nonzero[16]` | `0.00023588846990119094` | `0.00043639432021347346` |
| `max_def_distribution.smallest_20_nonzero[17]` | `0.00023940730338194854` | `0.0008083935706757472` |
| `max_def_distribution.smallest_20_nonzero[18]` | `0.00036457118498667285` | `0.0009520593714951175` |
| `max_def_distribution.smallest_20_nonzero[19]` | `0.00036761933345186293` | `0.001144917948022517` |
| `max_def_distribution.percentiles.50` | `0.3368615019496257` | `0.43822995870852743` |
| `max_def_distribution.percentiles.75` | `1.0022096259923798` | `1.0941784216156152` |
| `max_def_distribution.percentiles.90` | `1.8815763647478159` | `2.017647787900731` |
| `max_def_distribution.percentiles.99` | `3.415231523363023` | `3.307352180219607` |
| `decision` | `"DO_NOT_SHIP_SILENTLY (agreement 0.0410 < 0.90) -- gate to detailed=True or drop"` | `"DO_NOT_SHIP_SILENTLY (agreement 0.0529 < 0.90) -- gate to detailed=True or drop"` |

`records.csv`: 375 -> 376 rows; columns equal.
- Keyed by `action_id`: 0 rows leave, 1 rows arrive.
  - rows that arrive: 375.
- Of the 375 rows in both, 352 change: `n_lane_blockers` 179, `max_def_cheap` 332, `max_def_exact` 334, `exact_score_of_cheap_pid` 283, `pid_cheap` 164, `pid_exact` 141.

## `measure_rc4_orientation`

`postfix_measurement.json`: 2 of 23 values change.

| value | before | after |
|---|---|---|
| `idsse.n_actions` | `375` | `376` |
| `idsse.flip_true_fraction` | `0.664` | `0.6622340425531915` |

## `validate_xshot_causal`

`metrics.json`: 37 of 70 values change.

| value | before | after |
|---|---|---|
| `status` | `"no_variation_in_treatment"` | `"ok"` |
| `n_treated` | `0` | `2` |
| `base_rate_Y` | absent | `0.014084507042253521` |
| `control_n` | absent | `140` |
| `control_conversions` | absent | `1` |
| `control_y_rate` | absent | `0.007142857142857143` |
| `att_without_gk.estimate` | absent | `0.5` |
| `att_without_gk.se` | absent | `0.3535533905932738` |
| `att_with_gk.estimate` | absent | `0.5` |
| `att_with_gk.se` | absent | `0.3535533905932738` |
| `atnt_with_gk.estimate` | absent | `0.9571428571428572` |
| `atnt_with_gk.se` | absent | `0.6799138172105486` |
| `gk_ablation_shift` | absent | `0.0` |
| `sensitivity.status` | absent | `"degenerate_bootstrap"` |
| `sensitivity.n_treated` | absent | `2` |
| `sensitivity.n_control` | absent | `140` |
| `sensitivity.missing` | absent | `"treated"` |
| `sensitivity.resample` | absent | `2` |
| `sensitivity.n_boot` | absent | `1000` |
| `sensitivity.reason` | absent | `"bootstrap resample 2 of 1000 (seed 0) holds no treated row: 2 treated / 140 control of ..."` |
| `placebo_band_p95` | absent | `0.0` |
| `placebo_band_p95_cluster` | absent | `0.0` |
| `placebo_band_p95_row` | absent | `0.0` |
| `placebo_n_clusters` | absent | `1` |
| `gk_clears_placebo_band` | absent | `false` |
| `entanglement` | absent | `"degenerate"` |
| `entanglement_refused` | absent | `true` |
| `entanglement_refusal_reason` | absent | `"control conversions 1 < SHOT_ARM_MIN_CONTROL_CONVERSIONS=30 -- control-Y is too degener..."` |
| `gk_nan_fraction` | absent | `0.0` |
| `base_nan_fraction` | absent | `0.007042253521126761` |
| `ps_overlap_fraction` | absent | `1.0` |
| `smd_max_pre` | absent | `1.3059833694299063` |
| `smd_max_post` | absent | `1.698755627301179` |
| `causal_claim_supported` | absent | `false` |
| `seed` | absent | `0` |
| `estimator` | absent | `"abadie_imbens_2006_with_replacement_J1"` |
| `caveat` | absent | `"GK-confounder ENTANGLEMENT, not causal deterrence: the shot arm measures whether the GK..."` |

`report.md`: 3 -> 11 lines, 9 change; it restates the values above.

## `validate_xcross_causal`

`metrics.json`: 31 of 64 values change.

| value | before | after |
|---|---|---|
| `status` | `"no_variation_in_treatment"` | `"ok"` |
| `n_treated` | `0` | `4` |
| `base_rate_Y` | absent | `0.08791208791208792` |
| `att_without_gk.estimate` | absent | `0.75` |
| `att_without_gk.se` | absent | `0.21650635094610965` |
| `att_with_gk.estimate` | absent | `0.75` |
| `att_with_gk.se` | absent | `0.21650635094610965` |
| `atnt_with_gk.estimate` | absent | `0.9195402298850575` |
| `atnt_with_gk.se` | absent | `0.6307650516248718` |
| `gk_ablation_shift` | absent | `0.0` |
| `placebo_band_p95` | absent | `0.0` |
| `placebo_band_p95_cluster` | absent | `0.0` |
| `placebo_band_p95_row` | absent | `0.25` |
| `placebo_n_clusters` | absent | `1` |
| `gk_clears_placebo_band` | absent | `false` |
| `sensitivity.status` | absent | `"degenerate_bootstrap"` |
| `sensitivity.n_treated` | absent | `4` |
| `sensitivity.n_control` | absent | `87` |
| `sensitivity.missing` | absent | `"treated"` |
| `sensitivity.resample` | absent | `35` |
| `sensitivity.n_boot` | absent | `1000` |
| `sensitivity.reason` | absent | `"bootstrap resample 35 of 1000 (seed 0) holds no treated row: 4 treated / 87 control of ..."` |
| `gk_nan_fraction` | absent | `0.0` |
| `base_nan_fraction` | absent | `0.0` |
| `ps_overlap_fraction` | absent | `1.0` |
| `smd_max_pre` | absent | `1.2077567301128078` |
| `smd_max_post` | absent | `0.8259999579471141` |
| `causal_claim_supported` | absent | `true` |
| `seed` | absent | `0` |
| `estimator` | absent | `"abadie_imbens_2006_with_replacement_J1"` |
| `caveat` | absent | `"state-vs-sender + tracking-only opportunity detection; league/era differ from paper. Co..."` |

`report.md`: 3 -> 10 lines, 8 change; it restates the values above.
