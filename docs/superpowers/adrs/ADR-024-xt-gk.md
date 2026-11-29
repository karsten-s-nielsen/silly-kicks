# ADR-024: xT-GK (Eyestone) — pure parametric GK-distribution-value feature

**Status:** The v1 value surface is RETIRED (ADR-121). LIVE: the parts marked LIVE below; from the 4.37.0 and 4.83.0 amendments (kept verbatim) only the S1 within-pitch invariant, the default-off `distrust_native_origin` ladder (`origin_eligible`, `_tracking_gk_xy_detected`) and the `gr_x = origin_x` convention. Retired with v1: the rest of both amendments, including `native_origin_is_trusted`, the S4 out-of-region flag, `XtGkReport`, C1 and the 4.83.0 gate files. Accepted 2026-06-08; amended 4.21.0, 4.21.4, 4.35.0, 4.36.0, 4.37.0 (PR-S104) and 4.83.0 (PR-S152).
**Deciders:** Karsten (with Claude); collaborator Jeffrey Eyestone (metric author)
**Related:** ADR-005 (tracking feature surfaces), ADR-019 (id-dtype contract), ADR-020 (frame-aware xfns frame-id resolution), ADR-021 (pluggable xT), ADR-011 (trained-model lifecycle — explicitly NOT applicable here)

## Context

Jeffrey Eyestone's **xT-GK** (Expected Threat for Goalkeepers; winner, Pitch to the Pros 1, May 2025) re-values goalkeeper distribution actions (goal-kicks, keeper passes/throws), correcting traditional (Karun-Singh) xT which systematically under-values GK zones, ignores pressure, and penalises back-passes. Jeffrey gave explicit public-with-attribution permission (email 2026-06-06). silly-kicks *computes* the metric; dashboards live in the lakehouse (the architecture split).

## Decision (the v1 value surface, RETIRED by ADR-121)

xT-GK v1 was a **pure parametric compute feature** (no learned weights in its formula; ADR-011 did not apply):
`xt_gk = T·(−xT★(z) + γ·PEV + RAV) + φ·DZV` (Option B, Eyestone 2026-06-08: the destination value enters once,
owned by RAV). It was tracking-required (PEV needs a pressure signal that SPADL drops), scored on a caller-injected
pre-fitted `ExpectedThreat` (`xt=`; no self-fit, so no leakage), used intent-set normative parameters that are never
calibrated (γ/δ/φ/η, `defensive_third_boundary`, `pressure_scale`; `convolution_sigma` 0.8, hand-set), and stayed in
no default xfn list. ADR-036 found it near-constant across keepers (a formulation-bound degeneracy), and ADR-121
retired it: `tracking/_xt_gk.py`, `_gk_completion.py` and their bundles are gone. Git history holds the full text of
this decision and of the amendments that the next section condenses.

## Consent trail (audit-grade)

- **2026-06-06 email** (Jeffrey): *"Being public with attribution is OK."* + *"pick the easy answer"* / *"just do whatever is easy"* (component set = all; presets = ship; pressure = continuous; P(success) = library machinery).
- **2026-06-08 reply** (Jeffrey, to the two-option question on the `(1+p)` destination weighting + preset publication): *"1 B, 2 OK to go with provisional values."* → **Option B** (destination counted once; base origin-only; RAV sole owner of `xT★(z')`) **and** provisional in-range preset values approved for publication.
- **Scope of what's final vs provisional:** the composite `xt_gk` **form** is final (Q1 resolved). The preset **point-values** remain provisional pending an exact Q2 table; the `xt_gk` magnitudes may shift if Jeffrey later supplies exact numbers. The decomposed components are the stable deliverable.

## The v1 amendments, condensed (retired with v1 unless marked LIVE)

- **4.21.0, goal-kick coverage.** RAV's P(success) became a fitted logistic `GkCompletionModel` (pure-numpy serve)
  in place of `get_xc`, with per-row provenance columns (`xt_gk_origin_source`, `xt_gk_dest_source`,
  `xt_gk_origin_confidence`). LIVE: one shared domain predicate `_gk_distribution_mask` (`tracking/_gk_resolve.py`
  keeps its byte-identical set-membership block) and the coordinate derivation `resolve_gk_geometry` (origin: native,
  then the in-area tracking keeper clamped to `x <= 16.5 m`, then the goal-area rule point `(5.5, 34)`; destination:
  native, then the in-period next event), which never mutates the shared `actions` frame; ADR-025 lifted it into
  `resolve_restart_geometry`.
- **4.21.0, SkillCorner completion.** LIVE: the SkillCorner `result_id` is the native pass outcome (D-S8), with the
  `result_source` tiers native / inferred / stopgap. Retired: the provider-aware `GkCompletionModel` variant family,
  trained on the native tier only.
- **4.21.4, per-type base-rate serve switch.** `serve_mode_from_lcb` served a per-type base rate where a variant's
  measured completion skill did not clear its gate (the bundled SkillCorner goal-kicks).
- **4.35.0, PEV/DZV fidelity fix (Eyestone Q1-Q3).** PEV read the GK-revalued surface; DZV became the published
  revaluation multiplier `φ(z,d) = α·(1 − d/D_max)^(−β)` (Option A, an increment); φ entered value only through PEV
  and DZV.
- **4.36.0, resolved-coordinate audit columns (PR-S101).** LIVE as stored data: `xt_gk_origin_x/_y` and
  `xt_gk_dest_x/_y` are the exact origin and destination that the v1 grid lookups consumed (for about 67 % of
  goal-kicks the imputed origin); the lakehouse stores them in `fct_action_context`, and v2 reads them
  (`xtgk/_resolved_geometry.py`).

## Amendment (4.37.0) — SkillCorner keeper-origin resolution (broadcast-tracking domain fix)

**Context.** SkillCorner broadcast tracking records a GK-distribution's SPADL origin as the **ball-detection
event location, not the keeper's position** (goal-kick `start_x` SD 23.2; own-box rate 51% vs ~100% for
full-tracking providers; passes 60% own-box). `resolve_gk_geometry` trusted that non-NaN native origin
(`origin_source=native`, confidence 1.0), corrupting `xt_gk` base/DZV and the keeper pressure/PEV (computed at
the wrong position). The destination is **not** affected — the broadcast ball *endpoint* is genuinely where the
ball went; only the origin suffers "ball-location ≠ keeper-location".

**Decision.** Native-origin trust is **provider-dependent**, decided at the `compute_xt_gk` edge (which already
resolves the single provider for the completion variant) and passed as an explicit opt-in into the geometry engine.

- **Fail-safe allowlist** (`native_origin_is_trusted`, NOT a denylist). Unknown / `None` / future providers →
  **distrust**; only known full-tracking providers (`gradientsports`, `idsse`, `metrica`, `sportec`, `statsbomb`,
  `wyscout`) trust the native origin. A denylist would let a new broadcast source silently corrupt origins
  (mirrors the access_tier privacy default). The regression gate is preserved: every full-tracking provider is
  allowlisted → frozen native-first path → byte-identical.
- **Detection-aware ladder — GOAL-KICKS ONLY** (`distrust_native_origin` on `resolve_restart_geometry` /
  `resolve_gk_geometry`, default-off). Scope narrowed to goal-kicks after real-data validation (below): a
  goal-kick resolves by (1) keeper **detected within ±1 s** (`visibility`-gated, nearest-in-time
  ties→at-or-before; window centred on the action clock per ADR-017), **re-projected to action-LTR (ADR-028)**
  and goal-area-clamped (`x ≤ 16.5`) → `tracking_gk`; else (2) rule-point `(5.5, 34)` → `goalkick_prior`.
  **Open-play GK passes/throws are NOT distrusted** — they keep their native origin (the ball is AT the keeper
  when they release it, so native IS the keeper). **`unresolved` is now a rare residual** (a NaN-native open-play
  pass with no detection). **Origin-only:** a dedicated `origin_eligible` mask locks goal-kicks out of the origin
  cascade while the destination cascade is untouched (byte-identical destination resolution for all providers).
- **ADR-028 re-projection (correctness):** the detected keeper is sampled in the frame's home-attacks-right
  convention but consumed by `compute_xt_gk` in action-LTR; `_tracking_gk_xy_detected` point-reflects it
  (`x→105−x, y→68−y`) for away-team actions before the clamp/return. Without this, away-team origins land at the
  wrong end of the pitch (caught only by home-AND-away tests, not the original home-only fixtures).
- **S4 out-of-region guard** (`flag_native_goalkick_out_of_region`): a native goal-kick origin beyond the penalty
  area warns + sets the machine-observable per-row flag `xt_gk_native_goalkick_out_of_region` (a provenance
  column, not a metric — kept out of `_OUTPUT_COLS` like `_COORD_COLS`) + `XtGkReport.n_native_goalkick_out_of_region`.
  Never reverts/crashes.
- **S1 within-pitch invariant — LAYERED division of labour** (the contract recorded explicitly): the per-row
  **catastrophic** hard-fail for player coords is the pre-existing `derive_goalkeepers` raise at
  `[_SPADL_X_MIN, _SPADL_X_MAX] × [_SPADL_Y_MIN, _SPADL_Y_MAX]` — it protects the positional GK-id algorithm from
  garbage coords and trips loudly on a sign/origin transform break; **untouched** (softening it to warn would
  trade a loud crash for a silent wrong-GK across every provider — fail-unsafe). S1's `n_gross_off_pitch`
  warn+count is (a) a thin observability band a fixed margin **inside** that shared bound for players (expressed
  relative to the constant so the two never drift), and (b) the **sole** off-pitch signal for the **ball**
  (`derive_goalkeepers` is player-only). The deferred CI rate-gate is the systematic backstop for both.
- **C1 (Hyrum-surface):** the mixed-provider `completion=` escape hatch was removed — `compute_xt_gk` now enforces
  one-call-one-match uniformly across the completion AND geometry paths (a >1-provider frame set raises even with
  `completion=`). Verified no caller relied on it. The shared resolution is single-sourced in `_resolve_single_provider`.

**Real-data validation (Databricks bronze + pining, owner-run).** On 4 pining SkillCorner matches the goal-kick
fix collapses the origin scatter exactly as predicted: own-box **57.1% → 100.0%**, origin_x **SD 23.4 → 0.0**. On a
bronze match (real `is_visible`, 55% detection) the **decisive** native-vs-detected-keeper distance is **0.4 m for
open-play GK passes** (native IS the keeper → distrust would discard a correct origin → scope narrowed to
goal-kicks) but **14–20 m for goal-kicks** (native is the downfield broadcast artifact → distrust justified). The
same run surfaced the ADR-028 orientation bug (away passes 97.6 m off = an exact 180° reflection). S1
`n_gross_off_pitch = 0` on 935k real frames (no false fires).

**Consequences.** `xt_gk` is opt-in (no default xfn list) → **not** a forced VAEP retrain, but the **`xt_gk`
serve output for SkillCorner GOAL-KICKS** changes → the lakehouse re-materializes those rows (open-play GK passes
are **unchanged** — they keep native — so the blast radius collapses onto goal-kicks; `unresolved` is now rare, so
the lakehouse's `unresolved`→NULL render applies to far fewer rows). Full-tracking providers are byte-identical
(regression-gated by the default-off flag + a discrimination test). **Deferred
(empirical, tracked follow-ups, not silent):** the S1 player margin / ball `TOL` + both CI rate-gate thresholds
(calibrate from the measured bronze + corpus rates on the pining corpus); the open-play own-half misdetection
bound (validate-then-maybe); the `_tracking_gk_xy_detected` window perf (measure-before-optimize). C4 count
unchanged (28). **Out of scope (lakehouse L4):** the mart `xt_gk_origin_source` enum, `unresolved`→NULL render,
`access_tier`, and the `fct_tracking_frames` re-point.

## Amendment (4.83.0, 2026-08-17, PR-S152) — real-data rate-gate validation + `gr_x = origin_x`

The 4.37.0 amendment shipped the keeper-origin resolver and **deferred** "both CI rate-gate thresholds
(calibrate from the measured bronze + corpus rates on the pining corpus)". This amendment closes that
follow-up: `scripts/validate_skillcorner_keeper_origin.py` validates the shipped resolver on the **full
108-match SkillCorner pining corpus** (`docs/research/skillcorner_keeper_origin/`, `run_commit aa34017`,
clean) and lands two **structural** CI rate-gates (`tests/scripts/test_skillcorner_rate_gates_structural.py`),
each asserting computed / finite / under-a-loose-ceiling plus a both-sides mutation.

**Corpus baseline (owner-run `@e2e` data-contract).** `offpitch_rate = 0.000`;
`out_of_region_goalkick_rate` (gated, on the shipped per-provider distrust) `= 0.000` — the ADR-024
"~100 % own-box" acceptance, corpus-wide; `raw_native_goalkick_out_of_region_rate` (diagnostic, distrust
off) `= 0.502` — half of SkillCorner's native goal-kick origins are the broadcast-ball artifact, all
corrected. The before/after split (raw 50.2 % → gated 0.0) is the whole justification for
`native_origin_is_trusted("skillcorner") == False`.

**The `gr_x = origin_x` convention.** `resolve_gk_geometry` emits origins in the SPADL **action-LTR**
frame (acting team attacks x=105, DEFENDS x=0), so the goal-relative x of a GK-distribution origin **is
`origin_x`** — the validation driver does NOT route it through `resolve_defended_goals` (a
home-attacks-right *frame* quantity). For an away-team action the two frames are 105 m apart, so a
frame-goal-map `gr_x` flips to ~100 and every away goal-kick reads out-of-box (the ADR-028 trap). This
was caught **on real data** (the frame-goal-map form scored 28.6 % own-box vs the correct 100 %); the
committed synthetic fixture is single-team-vacuous for it, so it now carries an away-team goal-kick plus
a non-vacuity guard. Additive — no library behaviour change, no retrain.

## References

- Eyestone, J. (2025). *Expected Threat for Goalkeepers (xT-GK)*. Pitch to the Pros 1.
- Singh, K. (2018). *Introducing Expected Threat (xT)*.
- See NOTICE for full bibliographic citations.
