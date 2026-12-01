# ADR-106: F1b — float32 tracking-frame storage + team_id→category

| Field | Value |
|---|---|
| **Date** | 2026-09-25 |
| **Status** | Accepted |
| **Deciders** | Karsten |

## Context

ADR-103 (frame `category` for static columns + bounded cache + batched pitch-control) and ADR-105
(vectorized spearman kernel + scorer batching) shipped the *no-retrain* tracking-memory/CPU work and
both deferred the retrain-carrying "F1b" piece. F1b is the last silly-kicks-internal optimization that
forces a bundled-model retrain, so this cycle clears it.

Tracking frames are ~0.95–3.2 M rows/match; their coordinate + identifier columns dominate frame RAM.
Storing coordinates as `float32` halves that (float32 gives ~1e-5 m resolution, orders below
tracking-sensor precision), and `category` collapses a very-low-cardinality id. But float32 STORAGE
rounds the coordinate ~1e-5 m, which exceeds the trained-model feature-contract `atol=1e-6` — a real
feature-value change, hence a retrain. Owner set: gold-standard, scope/breaking not a constraint.

## Decision

Store tracking-frame coordinate + kinematic columns (`x`/`y`/`z`/`vx`/`vy`/`speed`/`x_smoothed`/
`y_smoothed`) as **`float32`, computed as `float64`** (every kernel upcasts the coord slice to float64 at
its boundary, so the only numeric drift is the deterministic storage-rounding and the numba/ADR-076
bit-identity is preserved). Store frame **`team_id` as `category`** (static, very low cardinality);
**`player_id` stays Int64/object** (dynamic post-build — the ADR-103 rule). Retrain every bundled model
that trains on tracking-frame geometry, on float32 frames, with clean provenance. SPADL action
coordinates stay `float64` (frames only). Two commits: schema migration (no weights), then DGX-trained
weights (the version + CHANGELOG are claimed at the weights commit, not the schema commit).

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| Compute natively in float32 | max in-loop win | numba float32 specialization (breaks ADR-076 bit-identity), compounded non-deterministic drift | float64-compute-from-float32-storage gives the at-rest win with a single deterministic drift source |
| float32 on SPADL action coords too | uniform | degrades the canonical event-coordinate contract every event metric depends on, for ~no memory (events are thousands of rows) + retrains all event-only models | frames only |
| **Part B — off-frame `FrameProvenance`** | purest schema | its memory target (constant provenance strings) was ALREADY captured by ADR-103's `category`; the off-frame move adds a companion-object API ripple (`pandas.attrs` doesn't propagate) + the xt-gk per-row variant-read risk | **DROPPED** — YAGNI/Chesterton |
| `player_id → category` too | more memory | `player_id` is MUTATED post-build (`_das.py` `.loc[ball_mask,"player_id"]="ball"` masked setitem, `_run_values` Int64-reassign, the keeper/actor identity bridges) → category is not setitem-transparent to a new category (ADR-103 rule) → crashes | **team_id only** (option A); player_id reconsiderable once DAS is native (removes the `_das` sentinel blocker) |
| **(chosen) float32 storage / float64 compute + team_id→category + retrain-all-frame-geometry** | halves the dominant columns, deterministic, train/serve-consistent, fully re-provenanced | a DGX retrain of the frame-geometry bundle | — |

## Consequences

### Positive

- Halves the dominant tracking-frame column memory (coords + team_id) at rest.
- `id_compat._decat` unwraps `category` to its underlying dtype at every comparison → id logic is
  value-neutral; the ADR-019 category-axis gate proves all 34 aggregators invariant.
- ADR-076 numba bit-identity preserved (measured: parity gates green on the float32-storage tree,
  because the numba boundaries were already `to_numpy(dtype="float64")`).
- The read boundary widens float32→float64; the **reverse boundary** (a float64 result written back onto a
  coord column via a masked/scalar setitem) narrows float64→storage. Every such write-back casts the RHS to
  the column dtype (`reflection.py`, `tracking/direction.py`, `tracking/utils.py`, `positioning/_optimizer.py`,
  `gkdv/_engine.py`, `gkdv/_probe.py`, `restdefense/_counterfactual.py`, `restdefense/_probe.py`,
  `tracking/_model_eval.py`). Under pandas 2 an un-cast float64→float32 setitem silently upcast; under pandas 3
  it raises `LossySetitemError` (ADR-057 pandas-major difference).

### Negative

- A DGX retrain of the frame-geometry bundled models (xshot/xcross/ghost_gk/ghost_outfield/receiver, and
  gk_completion pending the T10 classification). The retrain regenerates each model's chirality +
  feature-contract fingerprints via `save()` against the **unchanged float64 probe** -- the probe
  builders are NOT cast to float32. Casting them was in the original plan (spec 4.3 step 3) for
  train/serve "representativeness", but it was dropped: it is a numeric no-op for the shared canonical
  probe (round-number coords, exactly float32-representable), it is load-UNSAFE for ghost_outfield
  (whose `_canonical_frame_sha` guard refuses a re-rounded probe frame), and no gate requires float32
  probes (the commit-1 model-load gate loads on float32 FRAMES, not probes). Keeping the probes float64
  means the retrain introduces NO commit-2 code change, so it runs on the clean (amended) commit-1 tree
  -- `training_commit` = the commit-1 SHA, `run_tree_dirty` = false, no `--allow-dirty` anywhere.
- Breaking dtype change on `TRACKING_FRAMES_COLUMNS` (coords float32, team_id category); a consumer
  asserting the old frame dtypes breaks (intended). Downstream VAEP/xT fit on tracking features is a
  consumer retrain trigger (out of this cycle).

### Neutral

- Atomic-`interception`-dedup residue: NIL in-repo (already discharged at ADR-096; config `len==32`,
  fixtures consistent, lookups symbolic). The AtomicVAEP retrain + lakehouse re-materialize is
  consumer-side.
- `observed=True` added to every frame `team_id`-keyed groupby (silences the pandas `observed=False`
  deprecation on the new category key; behaviour unchanged when all categories are observed).
- **Write-back-cast forward-guard = the pandas-3 CI leg, not a bespoke AST gate** (F1B-PLAN-06). The read
  boundary is guarded by an AST gate (`test_frame_coord_upcast_gate.py`) because "did this read upcast?" is a
  static property. The write-back boundary is guarded by the ADR-057 pandas-major span instead: CI runs pandas
  3 on 3.11/3.12/windows-3.12, and pandas 3 raises `LossySetitemError` on any NEW un-cast float64→float32
  write-back at the site of the offence — a stronger, dynamic guard than an AST heuristic, and a bespoke
  write-back AST gate would be a brittle narrow duplicate of it. A red-green storage-dtype test on
  `reflect_columns` documents the class; the pandas-3 leg is the sanctioned recurrence guard.
- Reviewer follow-ups (spec r1): F1B-SPEC-01 (commit-1 leaves probe builders float64 → un-retrained
  models load; commit-1 model-load gate), F1B-SPEC-02 (weights-dir classification gate), F1B-SPEC-03
  (gk_completion classify-not-skip). F1B-SPEC-01 is EXTENDED to commit-2 by the probe-cast drop above:
  the probes stay float64 in BOTH commits.
- `XShotOccurrenceModel`/`XCrossAttemptModel` now stamp `training_commit` into `metadata.json` from the
  clean-tree `git_provenance()` (mirroring `train_ghost_gk`), closing the ADR-054 hand-patch gap so the
  retrain re-stamps it end-to-end instead of dropping the field (its key stays LAST, matching the
  bundled artifacts, so a re-save does not reorder). `receiver`/`gk_completion` keep `run_commit` in
  metrics.json (adding a `training_commit` field to their model.json is a schema change beyond scope).
- The T10 feature-delta measurement (`scripts/measure_f1b_feature_delta.py`) and the retrain BOTH run
  on the clean (amended) commit-1 tree, so the whole cycle is provenanced with `run_tree_dirty` = false.
- **Amendment (2026-09-27) — merge sequencing, T10 key-alignment, ruthless cap.** To avoid F1b↔native-DAS
  merge conflicts, each cycle's CODE squash-merges to `main` first (F1b, then DAS rebased onto it); the DGX
  runs (retrain, T10 re-run, DAS corpus parity) then execute on a clean checkout of the merged-`main` SHA and
  anchor IT — superseding the "anchors commit-1 `24ef308`" statements above (the training path is
  byte-identical, so the weights are unchanged; `24ef308` collapses into the squash). The T10 driver was
  corrected from a POSITIONAL row-for-row arm comparison to a KEY-ALIGNED one (inner-join on a stable per-row
  key + `n_only_f64`/`n_only_f32` selection-instability counts): the earlier large per-feature maxes (e.g.
  xshot `speed` 54.5) were a positional-alignment artifact on coord-sensitive frame selection (root-caused:
  within-frame ball speed differs ≤3e-5 across arms, 0 possession flips over ~180k frames), NOT a
  storage-rounding magnitude (~1e-5). This added a strictly-additive `return_keys=False` to
  `prepare_xshot_training_data` (the default 3-tuple is byte-identical → training path unchanged;
  provenance-guard tested). The `ruthless-efficiency[optuna]` pin gained a `<0.7.0` ceiling (0.7.0 made
  `StoreConfig.objective_id` required, breaking every call site at pyright + runtime); the native-DAS cycle
  lifts the ceiling in lockstep with wiring `objective_id`.
- **Amendment (2026-10-02) — final anchors, the corpus incident, the receiver decision.**
  - **Anchors.** The ghost-GK `default` / `sweeper` / `sweeper_position_only`, both ghost-outfield variants
    and the gk_completion `default` rebundle are the F1b re-fits made at `3ca609f` (reachable from `main`
    through the non-squash #261 merge) and are reused unchanged. Every other re-fit — xshot / xcross
    (both variants), gk_completion `skillcorner`, ghost-GK `position_only` and the receiver — is made at
    commit 1 of the combined completion cycle, together with T10 and the DAS corpus parity.
  - **The corpus incident.** The first DGX F1b wave sourced the OWNER pining token for every run, so the
    xshot / xcross re-fits trained on the owner-tier corpus and shipped `sc_extended`, and the gk_completion
    `skillcorner` rebundle pulled 64 owner matches instead of the 10-match public arm. Those artifacts were
    discarded, not bundled. The completion cycle pins the original 17 public matches (`BUNDLED_PUBLIC_ARM`),
    refuses a non-public request before extraction (`--expect-variant public`, G1) and gates the bundled
    corpus policy in CI (G2).
  - **Ghost `position_only`.** Re-fit at commit 1 so its trainer emits the ADR-067 M4 `reproducibility`
    caveat itself (a `--data-dir` corpus carries no public-visibility proof, so `restricted`), instead of the
    caveat being hand-added at bundling.
  - **Receiver.** The bundle's `corpus_visibility` is now derived from the pining MANIFEST, not the provider
    name: the statsbomb SB360 corpus is licensed and manifest-private, so the receiver is `restricted` (D7).
    The 30 -> 327 widening ships only if it passes the pre-registered gate (point estimate >= 0 AND 95%
    bootstrap lower bound > -0.01, D8). The gate outcome is recorded here at commit 2.
- **Amendment (2026-11-26, refit 4.144.0, owner ruling 17) — one declared storage dtype.** The storage dtype was
  declared for `x`/`y`/`z`/`speed` in the schema but hard-coded as `np.float32` in `smooth_frames` and
  `derive_velocities`. It is now ONE value, `silly_kicks.tracking.schema.FRAME_FLOAT_STORAGE_DTYPE` (`"float32"`),
  over the columns `FRAME_FLOAT_STORAGE_COLUMNS` (the declared coordinates and native speed, and the kinematics
  preprocess derives). Every storage cast reads it AT CALL TIME: the five adapter casts, the snapshot port's cast
  and the preprocess casts (`_frame_storage_dtype`, or the module attribute). No public parameter and no switch:
  the library stays pure. No behaviour change: `tests/tracking/test_frame_storage_dtype.py` proves, per cast site,
  that the default output is the float64 output stored as float32, bit for bit, and an AST scan bans a hard-coded
  float32 dtype in `silly_kicks/` outside the declaration. Why: `scripts/measure_f1b_feature_delta` (an ADR-128
  pipeline since this refit) builds true float64 frames from the staged raw idsse files by a measurement-only
  patch of that one value in its own process (`float64_frame_storage`); its output names its corpus (the 7
  public idsse matches), and the 179-match result above stays the record of the retrain decision.
  One documented exception to "every compute path upcasts" (owner ruling 73, same day): the ghost-GK feature build
  reads x/y in their stored dtype, so some features (the defending line width) are float32 arithmetic, bit-identical
  to main's Series code (no retrain). `tests/tracking/test_frame_coord_upcast_gate.py` exempts the two functions by
  name, and `tests/oracles/test_ghost_gk_features_oracle.py` compares them with the reference on float32-stored
  frames. The cast-site tests cover the snapshot port's empty frame as well.

## References

Spec: `docs/superpowers/specs/2026-09-25-f1b-float32-frames-id-category-design.md`. Plan:
`docs/superpowers/plans/2026-09-25-f1b-float32-frames-id-category.md`. Builds on ADR-103 (category rule),
ADR-105 (vectorized kernel), ADR-058 (nullable frame ids), ADR-019 (`id_compat`), ADR-076 (numba
bit-identity), ADR-096 (atomic interception dedup). Next cycle: native DAS reimplementation.

> **Update (ADR-107, 2026-09-26): native DAS shipped.** The `_das.py` `player_id = "ball"` masked
> setitem — the blocker that kept `player_id` off `category` (option A) — is GONE (the native engine
> finds the ball by the `is_ball` mask, never a `player_id` write). `player_id → category` is therefore
> now UNBLOCKED; it was not taken in the DAS cycle (still Int64/object), but the sentinel obstruction
> this ADR recorded no longer applies.
