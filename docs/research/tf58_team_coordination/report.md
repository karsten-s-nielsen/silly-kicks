# TF-58 team coordination -- D3 validation

> **Inputs changed on 2026-12-16 (ADR-145); this study was not made again.** Its numbers come from the tracking frames of their time. The frames now come through `silly_kicks.bridge`, and that changes the coordination tables.

Gated hypotheses pass: **False** (H6 is descriptive).

## Hypotheses (recorded findings; nothing dropped)
- **H1**: PASS
- **H2**: PASS
- **H3**: FAIL
- **H4**: FAIL
- **H5**: PASS
- **H6**: descriptive
- **H7**: FAIL

## Reliability per column (DESCRIPTIVE: median + range across the column's constructs)

> Not the column's reliability -- each column spans many constructs (A-09). An `unmeasurable`
> cell is terminal and is never pooled up a level to rescue power.

- `coord_coh_band_mean`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_coh_band_mean_excess`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_coh_band_mean_percentile`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_coh_band_mean_surrogate_mean`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_coh_peak_freq_cpm`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_median_freq_cpm`: median n/a [n/a] over 0/24 measured constructs (24 unmeasurable)
- `coord_phi_mean_deg`: median 0.82 [0.82, 0.83] over 2/4 measured constructs (2 unmeasurable)
- `coord_phi_sampen`: median 0.91 [0.91, 0.91] over 2/4 measured constructs (2 unmeasurable)
- `coord_phi_sd_deg`: median 0.61 [0.50, 0.72] over 2/4 measured constructs (2 unmeasurable)
- `coord_rho_group_mean`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_rho_group_mean_excess`: median n/a [n/a] over 0/2 measured constructs (2 unmeasurable)
- `coord_rho_group_mean_percentile`: median n/a [n/a] over 0/2 measured constructs (2 unmeasurable)
- `coord_rho_group_mean_surrogate_mean`: median n/a [n/a] over 0/2 measured constructs (2 unmeasurable)
- `coord_rho_group_sampen`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_rho_group_sd`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_rho_k`: median 0.60 [0.49, 0.72] over 2/4 measured constructs (2 unmeasurable)
- `coord_rp_circ_sd_deg`: median 0.60 [0.56, 0.64] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_m030`: median 0.58 [0.53, 0.62] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_m060`: median 0.54 [0.54, 0.55] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_m090`: median 0.51 [0.45, 0.57] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_m120`: median 0.60 [0.59, 0.62] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_m150`: median 0.58 [0.55, 0.60] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_m180`: median 0.68 [0.67, 0.68] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_p000`: median 0.62 [0.60, 0.63] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_p030`: median 0.57 [0.53, 0.61] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_p060`: median 0.54 [0.53, 0.54] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_p090`: median 0.58 [0.53, 0.63] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_p120`: median 0.63 [0.61, 0.65] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_hist_bin_p150`: median 0.69 [0.62, 0.76] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_mean_deg`: median 0.87 [0.84, 0.90] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_pct_near_in_phase`: median 0.62 [0.57, 0.68] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_pct_near_in_phase_excess`: median n/a [n/a] over 0/14 measured constructs (14 unmeasurable)
- `coord_rp_pct_near_in_phase_percentile`: median n/a [n/a] over 0/14 measured constructs (14 unmeasurable)
- `coord_rp_pct_near_in_phase_surrogate_mean`: median n/a [n/a] over 0/14 measured constructs (14 unmeasurable)
- `coord_rp_resultant_length`: median 0.60 [0.54, 0.66] over 2/24 measured constructs (22 unmeasurable)
- `coord_rp_resultant_length_excess`: median n/a [n/a] over 0/14 measured constructs (14 unmeasurable)
- `coord_rp_resultant_length_percentile`: median n/a [n/a] over 0/14 measured constructs (14 unmeasurable)
- `coord_rp_resultant_length_surrogate_mean`: median n/a [n/a] over 0/14 measured constructs (14 unmeasurable)
- `coord_rsi_bimodality_coefficient`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_rsi_fraction_positive`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_rsi_mean_m`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_rsi_switch_rate_per_min`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_team_sync_cross_sampen`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_team_sync_pearson_r`: median n/a [n/a] over 0/4 measured constructs (4 unmeasurable)
- `coord_team_sync_pearson_r_excess`: median n/a [n/a] over 0/2 measured constructs (2 unmeasurable)
- `coord_team_sync_pearson_r_percentile`: median n/a [n/a] over 0/2 measured constructs (2 unmeasurable)
- `coord_team_sync_pearson_r_surrogate_mean`: median n/a [n/a] over 0/2 measured constructs (2 unmeasurable)
- `coord_vc_angle_variability_deg`: median n/a [n/a] over 0/20 measured constructs (20 unmeasurable)
- `coord_vc_mean_angle_deg`: median n/a [n/a] over 0/20 measured constructs (20 unmeasurable)
- `coord_vc_pct_a_phase`: median n/a [n/a] over 0/20 measured constructs (20 unmeasurable)
- `coord_vc_pct_anti_phase`: median n/a [n/a] over 0/20 measured constructs (20 unmeasurable)
- `coord_vc_pct_anti_phase_excess`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_vc_pct_anti_phase_percentile`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_vc_pct_anti_phase_surrogate_mean`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_vc_pct_b_phase`: median n/a [n/a] over 0/20 measured constructs (20 unmeasurable)
- `coord_vc_pct_in_phase`: median n/a [n/a] over 0/20 measured constructs (20 unmeasurable)
- `coord_vc_pct_in_phase_excess`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_vc_pct_in_phase_percentile`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_vc_pct_in_phase_surrogate_mean`: median n/a [n/a] over 0/10 measured constructs (10 unmeasurable)
- `coord_xc_lag_s`: median 0.67 [0.63, 0.72] over 2/24 measured constructs (22 unmeasurable)
- `coord_xc_max_abs_r`: median 0.50 [0.37, 0.62] over 2/24 measured constructs (22 unmeasurable)
- `coord_xc_max_abs_r_excess`: median 0.78 [0.78, 0.78] over 1/22 measured constructs (21 unmeasurable)
- `coord_xc_max_abs_r_percentile`: median 0.89 [0.89, 0.89] over 1/22 measured constructs (21 unmeasurable)
- `coord_xc_max_abs_r_surrogate_mean`: median 0.85 [0.85, 0.85] over 1/22 measured constructs (21 unmeasurable)
- `coord_xc_r_at_max`: median 0.53 [0.37, 0.69] over 2/24 measured constructs (22 unmeasurable)
- `coord_xc_r_lag0`: median 0.53 [0.41, 0.65] over 2/24 measured constructs (22 unmeasurable)

## Honesty (bounds on what these reliabilities mean)
- Across-halves reliability is a within-match split-half (a shared opponent and setup): internal consistency, and an upper bound on true match-to-match reliability.
- Cross-match player reliability is unmeasurable on anonymised corpora (no roster linkage across matches); stable-roster providers are a future extension.

Dead metric columns: 0.

Provenance: commit `c769e8604d45bb6e5078c1bcefec6bfa1067e318` (dirty=False).
