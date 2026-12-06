# The GK-distribution geometry resolver: the rho cohort without the lakehouse

Status: r5 (r2 = the fix pass of the A and B reviews of r1; r3 = the round-2 notes; r4 = the round-3 notes; r5 = A's round-4 note; dispositions in section 7). Cycle: the 4.144.0 release refit
(PR-S209), W6 Task 6.10 (O58). Owner ruling 33 (2026-11-23). Parent spec:
`docs/superpowers/specs/2026-11-20-release-refit-4144-design.md` (its Global Constraints apply). This spec amends Task
6.10's brief: the brief names `apply_resolved_gk_geometry` as the producer of the keeper geometry and
`add_pressure_on_actor(method="bekkers_pi")`; the producer is the resolver below, and the call is
`add_pressure_on_actor(methods=("bekkers_pi",))`.

## 1. Intent and ruling

- O58: `scripts/train_gk_retention.py` must build its cohort from the staged `tracking_corpus`, not from the Databricks
  gold marts (`_loader_databricks.load_retention_cohort`).
- The defect: `apply_resolved_gk_geometry` CONSUMES the resolved keeper geometry (`xt_gk_origin_x/_y`,
  `xt_gk_dest_x/_y`, `xt_gk_origin_source`, `xt_gk_dest_source`); it does not produce it. The cohort's columns came from
  the lakehouse's `fct_action_context`, which xT-GK v1's `compute_xt_gk` filled through `resolve_gk_geometry`. ADR-121
  (4.135.0, commit 5c544305) deleted both. The plan's reviews did not catch it.
- Owner ruling 33: one library producer built on the parts ADR-121 kept, emitting exactly the columns
  `apply_resolved_gk_geometry` expects; this short spec with A/B review; its values compared with the committed rho
  cohorts (O58's report).

## 2. What v1 did

Read at `5c544305^`:
- `silly_kicks/tracking/_gk_geometry.py:69-109` `resolve_gk_geometry`: a thin delegation to the KEPT
  `resolve_restart_geometry(actions, frames=, links=, impute_types=(goalkick,), distrust_native_origin=)`. It renames
  `enriched_start_x/_y` -> `origin_x/_y`, `enriched_end_x/_y` -> `dest_x/_y`, `start_coord_source` -> `origin_source`
  (with `restart_prior` -> `goalkick_prior`), `end_coord_source` -> `dest_source`, and keeps `start_coord_confidence` as
  `origin_confidence`. Only goal kicks get an imputed origin; every other row keeps its native start (`native`); a NaN
  native end resolves to the in-period next-event start.
- `:60-66` `native_origin_is_trusted`: trusted for `gradientsports`, `idsse`, `metrica`, `sportec`, `statsbomb`,
  `wyscout` (the name lowercased); any other provider, and no provider, is distrusted.
- `silly_kicks/tracking/_xt_gk.py:337-350` `_resolve_single_provider`: the frames' single provider from
  `source_provider`, the synthetic `snapshot` tag left out; more than one raises; none gives None (distrust).
- `_xt_gk.py:437-470` `compute_xt_gk`: the in-scope rows are the GK distributions (its own mask, which equals
  `gk_distribution_mask(resolve_gk="native")`); for them, the six columns take the resolver's values; every other row
  holds NaN / None. It linked the frames once (`link_actions_to_frames`) and passed the links on.

## 3. Design (it follows the recommended answer to Q1, v1 parity)

- New public function `silly_kicks.xtgk.resolve_gk_distribution_geometry(actions, frames, *, links=None) ->
  pd.DataFrame`, in `silly_kicks/xtgk/_resolved_geometry.py` beside its consumer `apply_resolved_gk_geometry`.
  - Returns a frame indexed like `actions` with `is_gk_distribution` (bool) and the six columns. Pure; ids dtype-safe
    through the called seams.
  - Precondition: `actions` in chronological order, because the next-event shift is positional. Two checks, within
    each `(game_id, period_id)`: `time_seconds` does not decrease over the finite rows in `action_id` order (the
    converters' own rule, `_assert_chronological_action_id`, ADR-065); and -- new here, because that rule sorts by
    `action_id` first and so never sees the positional order -- the rows' positional order is their `action_id` order. A tie in
    `time_seconds` is allowed (it keeps its `action_id` order); a NaN `time_seconds` row is excluded from the time check
    and keeps its place. Input that breaks it raises. (The cohort drops NaN-time rows AFTER the resolver, as
    `load_retention_cohort` did after its own geometry.)
  - Provider: v1's rule -- the frames' `source_provider` values without `snapshot`; more than one raises; the name
    lowercased; `distrust_native_origin = provider not in NATIVE_ORIGIN_TRUSTED_PROVIDERS` (v1's six, a module
    constant); no provider distrusts.
  - Links: when `links` is None the function links once (`link_actions_to_frames`) and passes the same links to every
    call (v1's rule), under the merged engine's links contract (below).
  - Scope: `gk_distribution_mask(actions, frames, resolve_gk="robust")`, the cohort's domain flag. v1 filled the rows of
    the native mask; the robust mask is a subset of it (`acting_gk_from_frames` always returns an `is_goalkeeper`
    identity), and `apply_resolved_gk_geometry` overrides only the rows its domain flag marks, so the cohort after it is
    the same. The resolved columns differ only on native-minus-robust rows, which no consumer reads.
  - Composition: `resolve_restart_geometry(actions, frames=frames, links=links, impute_types=(goalkick,),
    distrust_native_origin=...)`; v1's renames and the `goalkick_prior` label; NaN / None off scope.
  - It is not an `add_*` enricher (it returns its columns, like `resolve_restart_geometry`); it is in
    `silly_kicks.xtgk.__all__`, has a doctest, and its columns are documented in its docstring and in
    `docs/context/xt-gk.md`. It imports `silly_kicks.tracking` (the direction xtgk -> tracking; `apply_resolved_gk_geometry`
    stays tracking-free).
- The engine it calls is the one this cycle ships. The tracking-batch cycle merges into this branch before the commit
  (owner ruling 15). Its diff changes `_gk_geometry.py` (frame lookups keyed on (game, period, frame)) and adds
  `require_links_bound` to `resolve_restart_geometry`. So the resolver is written against the MERGED engine: it passes
  links that the merged contract accepts, and its tests run on the merged tree. Any value change that the merge brings
  to `resolve_restart_geometry` is that cycle's, under its own approval; this spec adds none.
- `scripts/_retention_cohort.py` `build_retention_cohort(actions, frames, *, home_team_id)` (the brief's seam): the SPADL
  actions, `add_possessions`, `add_pressure_on_actor(methods=("bekkers_pi",))` renamed to `pressure`, the resolver's
  columns, `apply_resolved_gk_geometry`, then -- as `load_retention_cohort` does (`_loader_databricks.py:498-501`) --
  the rows with a NaN `time_seconds` dropped (`retains()` needs a finite clock) and a stable sort by `(game_id,
  period_id, time_seconds, action_id)`. `train_gk_retention.py` reads `tracking_corpus` through `_driver_sources`
  (ADR-128 pipeline, one provider by `--provider`); no import of `_loader_databricks`.

## 4. Parity and what O58 should expect

- The parity target is v1's shim mapping (renames, label, trust rule, provider rule, scope) over the engine this cycle
  ships. The test's expected values are produced by RUNNING `5c544305^`'s `resolve_gk_geometry` and `compute_xt_gk` on
  the fixture (a git-archive copy in a subprocess, the mechanism of `scripts/_old_checkout.py`) and committed with the
  test. They equal the new resolver's wherever the engine did not change. The engine changes since `5c544305^` that move
  rows, each a named case of the parity test with the rows it moves:
  - O17 (this cycle, `_provider_visibility.py`): Gradient Sports joins `_DETECTION_AWARE_PROVIDERS`. Gradient Sports is
    trusted, so a goal kick with a NaN native origin (about 67 % of its goal kicks) reads `_tracking_gk_xy`, where the
    TF-64 detection gate now skips an undetected keeper (Gradient Sports keepers are detected in about 10 % of records):
    those rows move from `tracking_gk` to `goalkick_prior`. (TF-64 alone moved no row of v1's composition: it acts on the
    non-distrust path of a detection-aware provider, and before O17 that was no trusted provider.)
  - ADR-135 (this cycle, `_gk_geometry.py:420-485`): a derived restart row whose start time is a placeholder or comes
    from the order only (`own_start`) leaves the distrust branch (`is_gk & ~own_start`) and takes its origin from its
    own start (`:476-483`): a `kick` row with a finite start gets `tracking_ball` (0.8); an unmeasured row
    (`placeholder` / `order_only`) with a finite start gets `restart_prior` (0.2) AT that start, which the resolver
    relabels `goalkick_prior`; any other own-start row is `unresolved`. The rows that move:
    - SkillCorner's derived goal kicks (`_skillcorner_inference` stamps them `placeholder` or `order_only`, with the
      finite rule-point start `_RULE_POINT` (5.5, 34.0)): where the keeper is detected, `tracking_gk` (the keeper's
      position, 0.7) becomes `goalkick_prior` at (5.5, 34.0) (0.2). Where no keeper is detected the row was already
      `goalkick_prior` at the rule point, and it does not change.
    - Gradient Sports' derived goal kicks of those time sources: a `kick` row with a finite start moves to
      `tracking_ball` at its start; an unmeasured one to `goalkick_prior` at its own start (it was trusted: `native`
      when finite, else the TF-64 ladder above).
  - The tracking-batch merge (above): any row it moves is listed when the merge lands.
- The committed rho models were fitted on 2026-07-12 (3837507d, PR-S113) from the lakehouse's columns of that day. So
  O58's compare EXPECTS differences from:
  - the engine changes after that day: 07f52fe4 (4.53.0, the id-dtype programme), 89dd9af7 (4.71.0, three orientation
    corrections), d47482f4 (4.80.0, direction never from team identity), 5c544305 (4.135.0, the TF-64 gate), O17,
    ADR-135 and the tracking-batch merge;
  - the input: the lakehouse's SPADL against this repository's converter output, and this cycle's action-time repair
    (W1) for Gradient Sports and SkillCorner;
  - the NaN-time drop, counted per provider.
- O58 compares the domain rows only (the rows `is_gk_distribution` marks), per provider: the cohort size, the NaN-time
  rows dropped, the label rate, the origin and destination sources, and the model's out-of-fold metrics, each against the
  committed model's `metrics.json`, reported to the owner. This cycle adopts no retention model (R11).

## 5. Tests (test-first)

- `tests/xtgk/test_gk_distribution_geometry.py` (new), on a synthetic fixture match with frames:
  - a trusted provider's goal kick keeps its native origin (`native`); a distrusted provider's goal kick takes the
    tracking keeper in the goal area (`tracking_gk`), or the rule point (`goalkick_prior`) with none;
  - a GK pass and a GK throw-in in scope keep their native origins; a NaN native end takes the next-event start
    (`next_event`);
  - out-of-scope rows hold NaN / None; `actions` is unchanged (purity); a two-provider frame set raises; a `snapshot` tag
    is left out; no provider distrusts; unordered actions raise; with `links=None` the frames are linked once;
  - parity with v1: the expected values produced by running `5c544305^` (section 4); a Gradient Sports case for O17 (a
    NaN-origin goal kick with an undetected keeper: `goalkick_prior`), a Gradient Sports case for ADR-135 (a `kick` goal kick
    with a finite start: `tracking_ball` at that start) and a SkillCorner case for ADR-135 (a derived goal kick stamped
    `order_only` at (5.5, 34.0) with a DETECTED keeper: `goalkick_prior` at (5.5, 34.0), confidence 0.2 -- not
    `tracking_gk` at the keeper -- and the same row with no detected keeper unchanged); unordered actions (a positional order that is not the `action_id` order, a decreasing time) raise,
    a tie and a NaN time do not.
- `tests/scripts/test_retention_cohort.py` (the brief's four tests, plus the NaN-time drop): the SQL's columns and
  dtypes; the columns equal the named library calls on the GS fixture; a NaN `time_seconds` row is dropped; no
  `_loader_databricks` in the script or its imports (AST); the cohort reads `tracking_corpus`, never pining (a fake pining
  source that raises).
- O58's production check: the HF run of `train_gk_retention` (acceptance only) with the report of section 4.

## 6. Size bar, stop rule and the open question

- Added lines: library 100, scripts 220, tests 300 (with the committed expected values), documents 70 (CHANGELOG,
  `docs/context/xt-gk.md`, an ADR-121 amendment: a GK-distribution resolver returns, built on the kept
  `resolve_restart_geometry`, and the xtgk -> tracking import direction). A group that passes its number stops and goes
  to the owner.
- Q1 (the owner's). GK pass and GK throw-in origins.
  - Recommended, v1 parity: native origins (only goal kicks are imputed). The committed models trained on v1-era columns,
    and O58 compares against them; section 3 follows this answer.
  - The ruling-33 option as worded ("the detection-aware tracking-keeper position for GK pass/throw-in origins"): every
    in-scope GK pass and GK throw-in takes the acting keeper's detected tracking position at the action's frame
    (`_tracking_gk_xy_detected`, the detection-aware ladder `resolve_restart_geometry` uses for distrusted goal kicks),
    for every provider; where no detected keeper exists within its window, the native origin stays (`native`). A value
    change on every provider's GK-pass rows (the largest on SkillCorner, whose native origin is the broadcast ball); a
    retrain would follow, so O58's compare would be against new inputs.

## 7. Dispositions of the r1 reviews

Reviews: A `D:\Development\_reviews\2026-11-23-gk-distribution-geometry-spec-A.md`, B `...-spec-B.md`.

| Finding | Disposition |
|---|---|
| A-01 (the NaN-time drop) | section 3 (the cohort seam) and section 5 (its test) |
| A-02 (the merged engine) | section 3 (written against the merged engine; no value change of its own) and section 4 |
| A-03 / B-05 (the provider rule; link once) | section 2 and section 3 |
| A-04 / B-03 (expected values by running v1; why HEAD equals v1 on the distrust path) | section 4 |
| A-05 (O58 on domain rows only) | section 4 |
| B-01 (Q1's alternative is the ruling's own option, with its composition) | section 6 (Q1) and section 3's heading |
| B-02 (the models' input version; the differences O58 should expect) | section 4 |
| B-04 (chronological order) | section 3 (precondition) and section 5 |
| B-06 (amend the brief; the import direction) | the status line and section 3; the ADR-121 amendment in section 6 |
| B r2 GKG-SPEC-02 / -03 (this branch's O17 and ADR-135 move Gradient Sports goal kicks) | section 4 (both, with the rows each moves), section 5 (a Gradient Sports case for each) |
| B r2 GKG-SPEC-07 (the order key; a tie; a NaN time) | section 3 (the precondition) and section 5 |
| A r2 A-06 (count the NaN-time drop) | section 4 (O58 reports it per provider) |
| A r2 A-07 (the input changes) | section 4 (the converter output against the lakehouse SPADL; the action-time repair) |
| A r3 A-08 / B r3 GKG-SPEC-08 (ADR-135 moves SkillCorner's derived goal kicks too) | section 4 (the ADR-135 bullet), section 5 (a SkillCorner case) |
| A r3 A-09 (the positional half of the precondition is new) | section 3 (the precondition says so) |
| A r4 A-08 partial (the source the SkillCorner rows move to) | section 4 (the own-start sources: `kick` -> `tracking_ball`, unmeasured -> `goalkick_prior` at the start; the detected-keeper SkillCorner rows move from `tracking_gk` to `goalkick_prior` at (5.5, 34.0)), section 5 (the case asserts it) |

## 8. The owner's answer (2026-11-23)

- Q1 (ruling 38): v1 parity -- GK pass and GK throw-in origins stay native; only goal kicks are imputed (section 3 as
  written). No retrain; O58 compares like-for-like with the committed rho cohorts.
- Size bar (ruling 39): the build passed the bar in three groups -- library +163 (bar 100), tests about +810 (bar
  300), scripts about +300 (bar 220) -- and did not stop as section 6 requires; reviewer C flagged it. The owner
  accepted the build as it is (2026-11-23).
