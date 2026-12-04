# Group E map-side projection: the coordination reduces fit one HF job

Status: r18 (r18 = owner rulings 62-65 after review round 9: the D1 golden re-made, the toy id-kind gate over every toy builder; r17 = step 6's final run and what followed it: the measured column of 4.4 and the occlusion rows of 4.5, the run as it went in section 7, the stoppage-leg read and ruling 40 as built in 4.6 and section 12; r16 = review round 7 of the implementation: rulings 59-61 in section 12; the quantile of the D1 oracle and the occlusion floor in 4.6; r15 = step 6, the full-corpus run: rulings 51-58 in section 12; the occlusion provider rule, D2's rule for a level it cannot score and the production-scale oracle as built in 4.6; r14 = review round 5: rulings 48-50 in section 12; r13 = review round 4: the D2 row's held ratio from the real-structure proxy; 4.6 4.1: pandas 3 strings, extension dtypes; r12 = review round 3 of the implementation: the 4.4 D2 row's held parquet measured, rulings 45-47; r11 = review round 2 of the implementation: the 4.4 rows of D1 `derivation` and D2's baseline reduce, measured; 4.6; r10 = the rules as built, review round 1 of the implementation: section 4.6, rulings 42-44; r9 = ruling 41; r2 = the fix pass of the A, B and C reviews of r1; r3 = the round-2 notes, and C's open block on D1
`derivation`; r4 = the round-3 notes; r5 = the round-4 notes; r6 = the round-5 note; r7 = the round-6 notes; r8 = C's round-7 consider and the owner's answers (rulings 34-38); dispositions in section 11). Cycle: the 4.144.0 release refit (PR-S209), W6 Task 6.4, group E. Parent
spec: `docs/superpowers/specs/2026-11-20-release-refit-4144-design.md`. Its Global Constraints apply: one flavor,
`cpu-upgrade` (8 vCPU / 32 GB, INV-4 / O13), the oracle rule G2, the time margin rule (the longest unit at most
0.6 x its limit), and no unapproved scope change.

## 1. Intent and ruling

Owner ruling 32 (2026-11-23): group E's full-corpus reduces must fit HF `cpu-upgrade` by MAP-SIDE PROJECTION. Each
per-match unit emits only the grain that its reduce reads (ADR-112 Option A, deferred on 2026-10-06). The owner chose
this over two other options: run group E on the DGX, or allow a larger HF flavor for group E. The option text that the
owner accepted names three parts: its own spec, an oracle proof that the artifacts stay byte-identical, and a
liveness-schema change.

Group E is the four TF-58 coordination drivers: `derive_coordination_params` (D1), `calibrate_coordination` (D2),
`validate_team_coordination` (D3) and `validate_coordination_numerics`.

This spec measures first (sections 2 and 9). A unit's whole output compresses to 0.2-2.8 MB (the NaN padding of the melt
costs almost nothing on disk); the memory goes to the DECODED padding, to the unread rows, and -- in D1 -- to the copies
its reducers make. So r3 keeps every cell on the map side, compressed, and projects on the READ side: each consumer
decodes only its columns and rows (4.1); the occlusion reducers read one construct range at a time (4.3). That meets the
ruling's goal -- no job holds a grain it does not read -- with no dropped cell, no liveness-schema change, and an oracle
that reads the same units. Section 10, Q1 asks the owner to confirm this form of the projection.

## 2. The problem (measured)

- An ADR-128 reduce reads and verifies every unit result before it runs the reduce function (INV-3,
  `scripts/_stages.py` `reduce_stage` and `_read_all`): every unit's DECODED result is resident at once. The legacy
  combine (`combine_workers`) also held every share in one frame before it aggregated, so its peak was not smaller; it
  fitted the DGX's 119 GiB, not a 32 GB job.
- A unit result is two store reads, the file and its `.sha256` (`_stages.py` `_load_verified`); on the HF bucket mount
  the measured rate is 11 to 30 files per second (`docs/superpowers/specs/2026-11-04-hfu-reduce-reads-and-job-exit-design.md`).
  The default job limit is 7,200 s; the margin rule allows 0.6 of it (4,320 s) to the longest unit.
- `cpu-upgrade` has 32 GB (`docs/howto/hf-jobs-training.md`). No rule of the parent spec, ADR-112 or ADR-128 sets a
  memory margin; this spec proposes one (section 10, Q0; the driver's own cap for a whole-box job is 29.85 GB).
- The `match_tables` melt is an OUTER UNION: every table's rows carry every other table's columns as NaN
  (`split_tables` docstring). 127 columns in the measured frames (126 in ADR-112); a table uses its own 3 to 78.
- Per match (DGX, 2026-11-23, `match_tables` at 6eee84ce with `n_surrogates=0`; data in section 9):

| Match | Rows | Long, object | Long, categorical | Split per table, categorical | Long, as parquet |
|---|---|---|---|---|---|
| SkillCorner 1886347 | 37,876 | 90.7 MB | 27.9 MB | 6.7 MB | 0.20 MB |
| Gradient Sports 10502 | 63,337 | 148.2 MB | 52.8 MB | 13.2 MB | 2.83 MB |
| IDSSE DFL-MAT-J03WMX | 59,126 | 140.9 MB | 43.5 MB | 10.2 MB | 2.67 MB |
| SkillCorner 1886347, D2 baseline (14 variants) | 530,264 | 1,277.1 MB | 390.3 MB | 93.9 MB | 4.55 MB (split) |

- Full corpus (895 SkillCorner, 64 Gradient Sports, 7 IDSSE matches; the staged `tracking_corpus`, 966 matches): D3
  metrics, long, 91.6 GB object and 28.7 GB categorical (ADR-112 measured 88 GB and 29 GB at 980 matches, so the
  per-match numbers extrapolate); split per table, 6.9 GB with per-match codes and 9.7 GB with 2-byte codes (the
  corpus-wide upper estimate); as parquet, 0.38 GB at `n_surrogates=0`. D3's metrics pass runs 199 surrogates, which
  fills columns that are NaN here; the committed `metrics.json` counts 124,446,162 finite metric cells over 966 matches,
  so its blobs hold at most about 1.0 GB (8 bytes a cell; C-13).
- Occlusion (`occlusion_metrics`, the 64 GS and 7 IDSSE matches): about 430M rows; as parquet 3.0 GB; decoded with all
  ten columns about 14.2 GB (33 bytes per row after a parquet read). One `relative_phase` family holds 80 % of the rows;
  the largest of the 429 constructs holds 2.45 % (section 9). Since ruling 54 the occlusion passes read the 7
  IDSSE matches only: the final run's buckets hold 44.05M rows in 0.31 GB (section 7).

## 3. Goals, non-goals, anti-goals

Goals:
- G-1. Every group E JOB that holds full-corpus data -- each pass stage's reduce, D3's `report`, D1's `derivation`,
  D2's level reduces and its `oat` / `confirm` units, numerics' `report` -- runs in one `cpu-upgrade` job at the full
  corpus. Its peak RSS, measured at the full corpus, stays at or below the memory bar (section 10, Q0; proposed
  25.6 GB) and goes into `costs.toml`; its store reads stay inside the time margin rule (section 4.5).
- G-2. Every artifact stays byte-identical to today's full-melt reduce on the same units: `derivation.json`,
  `calibration.json`, both generated modules, `metrics.json`, `report.md` and `numerics_noflip.json`. Timing and
  provenance fields are outside the compare, as in every golden.
- G-3. A consumer that reads a cell its read projection left out makes a CI test FAIL (section 6: the toy is first
  proven to make every consumer path assessable on the full input, so a degradation on the projected input is a
  difference the oracle compare reports; every column a consumer's code names is in its read projection, 4.2).

Non-goals:
- No change to any metric definition, kernel, threshold, estimator or seed.
- No pre-aggregation that changes the float operation order: it would break G-2.
- No change to the ADR-128 framework (`scripts/_stages.py`).

Anti-goals (a failure even if it "works"):
- A projection that passes the toy oracle but drops a cell that only the full corpus exercises.
- A second copy of a consumer's logic.

## 4. Design

### 4.1 The unit keeps every cell, compressed; the consumer projects on read

- Each per-match pass stays an `ItemStage` (refs, resume before load, `ItemExcluded`, counters and conservation through
  `for_each`, the selection gate, the per-ref dataset files). Its work returns a ONE-ROW frame: one `bytes` cell that
  holds the unit's whole output as ONE parquet file (the long frame; for D2 the long frame of every variant; for the
  occlusion passes the full `occlusion_metrics` table). String columns are dictionary-encoded. The parquet key-value
  metadata holds, for each string column, the unit's values in first-appearance order over the whole long frame.
- Under INV-3 the reduce then holds every unit's compressed bytes (a one-row frame decodes to one `bytes` object), and
  each reduce reads one result per unit (4.5).
- A consumer reads its input through one seam, `scripts/_coordination_projection.py`, which reads parquet only through
  `scripts/_parquet_bytes.py` (the read gate, `tests/scripts/test_parquet_bytes.py`):
  - `read_table(blobs, table, columns, rows)`: from each unit's bytes, in sorted key order, `table_from_parquet_bytes`
    reads only `columns`; the rows of `table` that match `rows` (the predicate) are then kept with a pyarrow filter (a
    filter AFTER the read, on the unit's Arrow table); the per-unit Arrow tables are concatenated and converted to
    pandas once (`to_pandas(self_destruct=True, split_blocks=True)`); each string column is cast with the merged
    first-appearance list (below).
  - The columns of a read of table T are always within T's own schema: `LEAD_COLUMNS` (plus a pass's extra lead tags)
    and `TABLE_COLUMNS[T]`, intersected with what the consumer reads. So no foreign NaN column comes back (a NaN
    `team_a_id` on `cluster_team` would change `_paired_axis`'s keys; a NaN `attacking_team_id` on `pair_phase` would
    change `_window_join`'s suffixes; B-09).
  - Tier A: a consumer of `split_tables` reads table T with `columns` = the lead tags plus T's own columns, all rows of
    T: the frame `split_tables` gave it (the long frame's dtypes, through a parquet round trip as in the legacy share).
  - Tier B: a consumer that needs less reads less: its columns and its row predicate from `PROJECTIONS` (4.2).
- Category order. The current main's unpartitioned combine held every unit's long frame in ONE share and read each string
  column back dictionary-encoded, so a column's categories are its values in first appearance over ALL tables' rows,
  units in order (its sorted re-cast was a no-op: pandas treats unordered dtypes with the same category set as equal;
  the author's Task 6.4 ruling at build, `test_concat_categorical_equals_the_legacy_one_share_combine`). A column shared
  by several tables (`window_kind`, the team ids, `axis`, `level`) takes its order from all of them, and that order sets
  each `groupby` order downstream (the construct order of `metrics.json`, the key order of `occlusion_curves`). So
  `read_table` casts each string column with the lists from the units' metadata, merged in sorted key order. The lists
  are taken over the whole unprojected long frame, so a row predicate cannot move a value. A categorical with one dtype
  in every unit stays as it is.
- Dtypes. The legacy combine concatenated every unit's long frame and then split it; `read_table` reads one table's
  columns from each unit's long frame and concatenates those. The columns come from the same long frames, through the
  same parquet round trip, and a common dtype does not depend on how the frames are grouped. The toy covers a unit that
  lacks a table and a unit whose long frame holds one table only (section 6); the production oracle covers the corpus.
- The stoppage pass. Its long frame carries the `stoppage_mode` tag and the `stoppage_agreement` rows, which
  `split_tables` does not know. `read_table` takes the lead tags of the pass (`LEAD_COLUMNS` plus `stoppage_mode`) and
  reads `stoppage_agreement` as a table of its own (`stoppage_interval_agreement`'s columns).

### 4.2 The read projections (Tier B) and the consumer entry points that change

- `PROJECTIONS` holds, for each consumer input, for each table it reads, the row predicate (a mapping of column to
  allowed values; `None` means every row) and the columns it reads. Nothing else names a projected column.
- Columns kept: every column the consumer's code names -- values, keys, and every column its guards (`_has`) and filters
  re-read -- and every predicate column, within the table's own schema (4.1).
- One projection per table for the hypotheses: the union of H1-H7's rows and columns on that table, so
  `evaluate_hypotheses(tables)` runs unchanged and each hypothesis filters its own rows as today.

| Consumer input | Tables and rows | Columns |
|---|---|---|
| D2 objective (`reliability_over_folds`), per (level, variant) | `pair`, `spectral`, `cluster_team`, every window | `provider`, `match_id`, `table`, the team key (`team_a_id` or `team_id`), the family columns of `_FAMILY_COLUMNS` |
| D2 objective, the fold population (`_join_keys`) | every table of the (level, variant) | `provider`, `match_id` (the distinct pairs of every row) |
| D2 confirm, the hypotheses (`evaluate_hypotheses`) on the joint (level, variant) | `pair`: team-team period rows and dyad rows; `pair_phase`: team-team `spread` possession rows; `windows`: possession rows; `spectral`: period rows; `cluster_team`: period and possession rows; `rsi`: period rows; `rsi_switch_times`, `possession_changes`: every row | per table, within its own schema: the lead tags, `game_id`, `period_id`, `window_kind`, `window_id`, `level`, `signal_a`, `axis`, `phase_index`, `team_id`, `team_a_id`, `team_b_id`, `terminal_action`, `attacking_team_id`, `signal`, `time`, and the metric columns each of H1-H7 reads |
| D2 scored population (`_scored_pairs`) | every level | `provider`, `match_id` |
| D3 occlusion curves (`occlusion_curves`) | `quantity == "occ_err"`, one construct range at a time (4.3) | `quantity`, `family`, `construct`, `obs_bin`, `value` |
| D1 occlusion (`build_derivation`, through `_reduce_params`, `_reduce_min_observed`, `_per_construct_shares`, `occlusion_per_construct_detail`, `_reduce_max_gap`, `_provider_weights`, `_distribution_summaries`, `_thin_providers`) | every row (`occ_err`, `occ_full`, `bridge_rmse`, `noise_rms`, `gk_rate`); the per-construct logic one construct range at a time (4.3) | `provider`, `match_id`, `quantity`, `family`, `construct`, `kind`, `obs_bin`, `gap_s`, `value` (all but `column`, which no reducer reads) |

The entry points that change (each test-first, each proven by the oracle):

| Entry point | Today it reads | It reads |
|---|---|---|
| D3 `build_report(metrics_df, stoppage_df, occ_df, ...)` | three long frames at once | the units' blobs, one consumer input at a time: the hypotheses (their projections), the constructs per provider (each provider's tables in turn), the liveness per table, the stoppage leg, then the occlusion curves; `tables_by_provider` follows the merged `provider` categories (the legacy `groupby("provider", observed=True)` order), each provider holding the tables where it has rows |
| D3 `stoppage_leg(stoppage_df)` | the long stoppage frame | the stoppage tables (4.1) |
| D3 `occlusion_curves(occ_df)` | the occlusion frame | its projection, one construct range at a time |
| D3 and D1 `table_pairs(...)` | the combined frames | the (provider, match) pairs of the blobs (the same set) |
| D1 occlusion reducers (the row above) | one occlusion frame, copied per provider (`_reduce_params`'s `restrict`) and per quantity (`_per_construct_shares`'s `occ_err` and `occ_full`) | an occlusion SOURCE (4.3): the per-construct logic receives each (family, construct) group in the merged order; the whole-table summaries receive their columns in unit order |
| D2 `reliability_over_folds`, `_join_keys` | the long (level, variant) frame | the objective's tables and the fold population |
| D2 `CoordinationReliabilityObjective`, `_JointObjective`, `_joint_source`, `_scored_pairs` | the combined parquet per level, filtered on `variant` | the level stage's per-variant outputs (4.3) |
| D2 confirm `evaluate_hypotheses(split_tables(joint_frame))` | the joint long frame | `evaluate_hypotheses` over the joint's projections |

### 4.3 The stages, and D1's occlusion source (C's block)

- D3: ItemStages `metrics`, `stoppage`, `occlusion` (one-row blob units). `metrics` and `stoppage` reduce to their
  summary; `occlusion` reduces to construct-range buckets (below). Stage `report` reads the passes one at a time,
  dropping each before the next.
- D1: ItemStages `a`, `b` (small tables, concatenated as today), `occlusion_cal`, `occlusion` (blob units; `occlusion`
  reduces to construct-range buckets); Stage `derivation`.
- The construct-range buckets: the occlusion reduce reads its units' blobs once, in sorted key order, and writes a
  `FileSet` of 16 parquet members. Member k holds the rows of the k-th contiguous range of constructs in the merged
  construct order, ranges cut so each holds about 1/16 of the rows (a range never splits a construct; the largest
  construct is 2.45 % of the rows, so a member holds at most about 8.7 %). Inside a member the rows keep the unit order
  and each unit's row order, so a construct's rows are exactly the rows `groupby(["family", "construct"])` gave it.
- The buckets bound the memory; they do not set the order. The legacy loops run in `groupby(["family", "construct"])`
  order -- family first, by the merged `family` categories, then construct -- and `derivation.json` and `metrics.json`
  are written without `sort_keys`, so that insertion order is part of their bytes. So each per-construct result is kept
  under its (family, construct) key as it is computed (a record is small), and the results are emitted in that groupby
  order after the last member. The toy covers a construct that first appears in a later unit (A-15, B r3 GEP-SPEC-12,
  C r3 GEP-SPEC-20).
- D1's occlusion source. The occlusion reducers' arithmetic stays as it is; what changes is how they receive rows.
  - The per-construct logic (`_per_construct_shares` and everything that calls it: `_reduce_min_observed`,
    `occlusion_per_construct_detail`, `_reduce_params` for the pooled call and each provider, the representative call,
    and `_thin_providers`' per-family bootstraps) is restructured into a function of ONE (family, construct) group,
    called for each group in the merged order, member by member. Each record already depends only on its own group:
    the group's `occ_err` and `occ_full` rows, its `unit_weights`, and `_bootstrap_weighted_median_ci`, which reseeds per
    call (`default_rng(_OCCLUSION_CI_SEED)`). A provider restriction is a filter of the group's rows; the dicts are
    assembled in the same order, so the family MAX, the fallbacks and the reasons run unchanged.
  - `_thin_providers`' bootstrap re-applies `_reduce_min_observed` to 1,000 resamples of a provider's matches
    (`THIN_PROVIDER_N_BOOT`). The resample draws come from `provider_bootstrap_se`'s seeded generator; they are drawn ONCE
    per (family, provider) seed key and reused member by member, and each resample's group rows are its drawn matches'
    rows of that construct in draw order -- the order `units.iloc[...]` gave. (On the committed corpus these blocks are
    empty: no provider's fallback-free value was finite, so no bootstrap ran; the path stays exact for data where one
    does.) Its run time is the legacy's: for `relative_phase`, 1,000 passes over about 300M rows when a block is not
    empty. The DGX run of section 7 records whether any block runs and its time; on HF the `derivation` stage then
    declares its `timeout_s` from that measurement (parent 5.4), and a time above the HF job maximum is a stop to the
    owner (C r3 GEP-SPEC-21).
  - The whole-table summaries (`_distribution_summaries`: `mean` and quantiles over every `occ_err` and `occ_full` value,
    overall and per family) depend on the row order through the summation order. They read their columns
    (`value`, `provider`, `match_id`, `family`, `quantity`) from the UNIT blobs in unit order, not from the buckets.
  - The small quantities (`bridge_rmse`, `noise_rms`, `gk_rate`: 8 rows per match) and the distinct (provider, match)
    pairs of `_provider_weights` are read whole.
- D2: one ItemStage per preparation level (11; the baseline unit carries the 14 post-preparation variants), each a blob
  unit; each level's reduce reads its units' blobs once and writes a `FileSet` with ONE member per variant: that
  variant's objective tables, fold population and hypothesis projections, concatenated, as one parquet (14 members for
  the baseline, 1 for each other level). The `oat` and `confirm` units read those members (24 files). The joint pass
  (two or more moved parameters) is one more blob ItemStage.
- numerics: unchanged (its unit emits one match's aggregate comparison).

### 4.4 Memory per job (the sums, with the copies counted)

Estimates for the full corpus (966 matches; GS + IDSSE = 71 for the occlusion and stoppage passes); "rows x bytes" are
decoded sizes after a parquet read (section 9). Each step's live set is the sum of what is resident with it. The DGX run
of section 7 measures each job; a job above the bar is a stop to the owner. The last column is that run (r17): the
peak RSS of the unit (the runner's unit record) or of the reduce process (a 0.5 s sampler), in GB of 10^9 bytes.
Its occlusion passes held the 7 IDSSE matches (ruling 54 came after the estimates, which count 71). Three
estimates were low: D3 `report` (it also held the stoppage frame: 4.6), D2's other level reduces and D2's `oat` /
`confirm`. No job passes the bar (25.6 GB).

| Job | Live at its largest step | Expected peak | Measured |
|---|---|---|---|
| D3 `metrics` reduce | the blobs, at most about 1.0 GB | about 1.5 GB | 2.01 GB, 5 s |
| D3 `report`, metrics step | the metrics blobs (at most 1.0 GB) + ONE table decoded at a time (each consumer reads its tables through a lazy per-table mapping; the largest, SkillCorner's `pair_phase`, 2.5 GB, 2.9 GB with 2-byte codes) + the copies of that table its consumer makes (`derive_constructs` keeps only the period rows; `liveness_block` one column at a time; H6 the dyad rows of `pair`) | about 8 GB | 17.38 GB as first built (the whole unit, 564 s); 10.81 GB with the stoppage leg read alone (4.6) |
| D3 `report`, occlusion step | the occlusion buckets (3.0 GB) + one member decoded (430M x 8.7 % x 20 B = 0.75 GB) + its group-by copy | about 5 GB | 2.5 GB at this step (the unit's peak is the row above) |
| D3 / D1 `occlusion` reduce (the bucketing) | the unit blobs (3.0 GB) + the members written so far (3.0 GB at the end) + one unit decoded (0.2 GB) | about 7 GB | 2.80 GB (D3, 63 s), 2.77 GB (D1, 71 s); 7 units |
| D1 `derivation`, summaries step | the unit blobs and the buckets (6.0 GB) + the source (about 0.9 GB) + the summaries read (its peak, then the frame at 12 B a row) + one mask per quantity and group and one copy of a group's values. Measured with review C's probe on synthetic units (r11): the step's peak grows 26.5-36.4 B a row (main's groupby path: 130.5), so 11-16 GB at 429.4M rows | 18-23 GB | 2.80 GB (the whole `derivation` unit, 558 s; 7 units) |
| D1 `derivation`, per-construct steps | the buckets (3.0 GB) + one member decoded (430M x 8.7 % x 32 B = 1.2 GB) + a provider filter copy and an `occ_err` copy of it (2 x 1.2 GB) | about 7 GB | in the row above |
| D2 baseline-level reduce | the blobs: 895 x 4.55 MB (the 14 SkillCorner variants, measured) + 64 x 14 x 2.83 MB + 7 x 14 x 2.67 MB = 6.9 GB (B-11) + each unit's rows of each variant as zstd parquet without the unit's schema metadata. Held bytes against the blobs, measured: 0.70x on synthetic units whose variants share no rows; 1.11x on review C's real-structure proxy (the toy unit tiled 27x, 36,990 rows a variant: the variants share rows, which the one blob compresses once and every held part carries); 2.37x on the 1.4k-row toy unit -- the real ratio is not known before the run of section 7 + one variant's combine and member. Measured with review C's probe on the r12 code: 1.597 / 2.426 / 4.298 GiB at 130 / 260 / 520 synthetic units (7.4 MiB a unit at the top; the one-pass form: 30.2 MB), so about 8.4 GB at about 1,013 units of that size, of which about 0.7 GB is the synthetic units' held parquet | about 22.5 GB at the proxy's 1.11x; under 25.6 GB while the real held ratio stays at or below about 1.55 | 9.73 GB, 1,126 s |
| D2 other level reduces | about 0.5 GB of blobs + about 0.5 GB | about 2 GB | 4.97-5.10 GB, 90-95 s each |
| D2 `oat`, `confirm` | the 24 per-variant members, read one at a time | about 2 GB | 4.78 GB (334 s), 4.73 GB (28 s) |
| numerics `report` | small | about 1 GB | 0.44 GB |
| Units (per match) | the D2 baseline unit builds 14 variants (1.28 GB object long frame); the occlusion unit peaked at 12.4 GB (12,144,772 KiB, measured) | the parent spec 5.4 sizes the workers per job from each unit's measured peak RSS | at most 7.46 GB (a D2 baseline unit, Gradient Sports); occlusion 6.49 GB (IDSSE); D1 pass b 5.68 GB; numerics 4.18 GB; every other pass at most 4.24 GB |

D1 `derivation` without the occlusion source would hold the table (13.8 GB) and its two copies (12.2 GB each) at once:
about 38 GB, or about 30 GB with a categorical `obs_bin` -- above the bar either way (C's count, r2 round 2).

### 4.5 Store reads per job

Each unit result is two reads (the file and its `.sha256`); a reduce reads every unit once; a later read reads them once
more; a `FileSet` stage output is two reads per member.

| Job | Reads | Time at 11-30 reads/s | Margin (4,320 s) |
|---|---|---|---|
| D3 `metrics` reduce; D1 `a`, `b` reduces; each D2 level reduce; numerics reduce | 966 x 2 = 1,932 each | 64-176 s | inside |
| D3 / D1 `occlusion` reduce (and its 16 members written) | 7 x 2 = 14 (71 x 2 = 142 before ruling 54) | under 2 s | inside |
| D3 `report` | (966 + 71) x 2 + 16 x 2 = 2,106 | 70-191 s | inside |
| D1 `derivation` | 7 x 2 (the unit blobs; 71 before ruling 54) + 16 x 2 (the members) + 4 (the `a`, `b` outputs) = 50 | 2-5 s | inside |
| D2 `oat`, `confirm` | 24 x 2 = 48 | under 5 s | inside |

### 4.6 Rules as built (the implementation's review, round 1)

Each rule refines or replaces the paragraph it names: where the two differ, the rule holds (ruling 44). The oracle,
precondition and mutation tests of section 6 pin each.

- 4.1, the read: each unit's string columns are read dictionary-encoded and remapped onto ONE dictionary per column
  (the merged categories, the narrowest index type) before the concatenation, which then holds codes, never every
  unit's strings (measured: 154 -> about 35 bytes of peak per row for D1's summaries read); a column any unit holds
  is in the result, null where no matching unit holds it (main split the concatenation of EVERY unit); a predicate
  column a unit holds all null matches none of its rows; a projected read refuses a predicate column it does not
  declare, so the declared columns are the whole read. After its conversion a read returns Arrow's freed buffers to
  the OS (`release_unused`; measured on D1's summaries step: 41 -> 33.5 B a row). A string column is any parquet
  string column -- object or pandas 3's default `str` dtype (`is_string_column`, in `concat_categorical` too): main's
  legacy share read took each one dictionary-encoded. Each unit's pandas extension dtypes come back from its own
  footer (`_finish`), so a split's held parts need no pandas metadata. Every Arrow <-> pandas conversion of the seam
  runs on the calling thread (`use_threads=False`, `nthreads=1`; the rule of `scripts/_parquet_bytes.py`): under
  pandas 3 a D2 level reduce aborted its shutdown otherwise (rc -6, "terminate called without an active exception").
- 4.2, the hypotheses: `pair` takes `level` in (`team_team`, `dyad`); `pair_phase` team-team `spread` possession
  rows; `cluster_team` period and possession rows; `windows`, `spectral` and `rsi` take no row predicate (H3/H5, H4
  and H7 test the table's length BEFORE filtering, so a filtered-empty table would give another record). The columns
  are declared per table: those the hypotheses reading THAT table name. D2's objective reads its three tables with
  their own declared columns (`PROJECTIONS["d2_objective"]`) and the fold population. D1's summaries read only the
  `occ_err` and `occ_full` rows and the five columns of 4.3; the small quantities' summaries read the small rows.
- 4.3, the stages: D3 `report` holds every pass's blobs (compressed) and decodes one table at a time. A D2 level
  reduce decodes each unit ONCE (`read_split`), holds each unit's rows of each variant as zstd parquet until that
  variant's combine, and builds its members one variant at a time; its fold population is every table's (provider,
  match) pairs of the variant. D2's variant list comes from the footers. D1's match order is built one unit at a time.
  D1's summaries step reads one mask over integer codes per quantity and group, never a copy of the frame (main's
  groupby copies). Each D2 member keeps `variant` and `table` on every row.
- Section 6, the mutation rule's third outcome: a declared key that OTHER declared keys of its read determine, in
  the toy and in the corpus (one variant per read; `game_id`/`match_id`; `period_id`/`window_id`; H1's canonical
  team pair; `provider` where game ids are unique across providers), is kept and listed with its reason in an exact
  set (`_DETERMINED`, 23 keys): a key that starts or stops mattering fails the test. D3's oracle reads its own toy
  for the metrics pass (two periods, shots and tackles, one match id for both providers, a band its short periods
  resolve) and derived units for the dtype and order rules. D1's reference copy also takes main's
  `provider_bootstrap_se` (this build moved its draws into `bootstrap_draws`), so section 6's "equal to 6eee84ce" holds
  for every other name: each name the eleven copied functions read, followed through `scripts/` (`key_words` and the
  library names included), has 6eee84ce's syntax tree, checked when the copy is written. The D2 toy's derivation sets
  a Welch segment and a band its 60 s matches resolve at every swept level; both coordination toys write their
  derivation.json with LF on every OS (D2's golden holds its sha256).
- G-2: D2's golden compares calibration.json without `stage_seconds`, `population` (the stage counts, not the worker
  combine's fields) and `objective_ids` (store identities: digests of what the stores read).
- 4.3, the occlusion providers (ruling 54): `OCCLUSION_PROVIDERS` is the TF-58 providers the visibility registry
  lists as fully observed (`_FULLY_OBSERVED_PROVIDERS`: IDSSE, 7 matches), for the width calibration and the error
  leg, in D1 and in D3. Every statement of this spec about the 71 occlusion matches, their 430M rows, their 3.0 GB
  and the 12.4 GB Gradient Sports unit (sections 2, 4.4, 4.5, 7 and 9) describes the corpus before that ruling.
  D3's stoppage leg keeps Gradient Sports and IDSSE (its criterion is `ball_state`, ruling 31).
- 4.1, the pass reduces: a pass whose reduce stores a table (D1's `a` and `b`) combines its units through
  `combine_frames(..., ids=("team_id", "player_id"))`: Gradient Sports' integer ids beside the other providers'
  string ids become canonical strings (parquet cannot store the mix; the full-corpus run found it).
- 4.3, D2's sweep and a level the corpus cannot score (ruling 57): a level whose affected families give no finite
  value in any fold is a degenerate candidate, not a broken evaluation. Its OAT record holds the grid library's
  penalty score (`ruthless.guards.penalty_metrics`), its NaN folds and the mark `unscoreable`; the selection never
  takes a marked record; calibration.json lists the levels under `unscoreable` (always there, `{}` when none). A
  baseline without a finite fold and a missing member stay fatal. Main stopped at such a level (the grid library
  makes a NaN objective fatal); the first full-corpus run stopped there: Gradient Sports is detection-aware since
  this refit, so the coherence family has finite values on IDSSE alone (7 matches), and only at a Welch segment of
  0.5 or 0.75 x the derived length. `OBJECTIVE_VERSION` stays 3: the rule adds an outcome where version 3 had none
  and changes no score version 3 gave. D2's goldens ignore the new key (main's has none).
- 6, the quantile of D1's oracle (ruling 59; ADR-111 amendment). Section 6's compare of the written-out
  `weighted_quantile` with main's numpy call ran on the final D1 run: ONE value of `derivation.json` differs (a CI
  bound; tied values on an exact weight boundary, numpy's sort is not stable); both read paths give that bin the
  same rows, order and weights. The release keeps the stable form, and the production check runs main's reducers
  with it (the copy's three own calls included). The toy oracle keeps numpy's call: its inputs hold no such tie.
- 4.3, the occlusion floor (ruling 60): `OCCLUSION_MIN_MATCHES_PER_BIN` stays 5 on the 7 matches (no construct
  estimable at floors 5 to 2; every family's `min_observed_fraction` 1.0 at every floor).
- 4.4, the D3 `report` unit reads the stoppage leg alone and first (r17): `PROJECTIONS["stoppage_leg"]` (15
  columns: the leg's keys, the three agreement columns and the eight representative metrics; every row), and the
  report keeps the LEG, not its frame. As first built, the whole stoppage frame (71 units, every column) was an
  argument of the report's assembly: decoded first (12.6 GB at that read) and held through every later step
  (17.4 GB at the unit's peak, the liveness read of `pair_phase`); the 4.4 row had not counted it. With the
  change the unit peaks at 10.8 GB at the same step, and over the stored full-corpus run it writes the same two
  files byte for byte. The oracle's stoppage input holds a match with a finite agreement (the pipeline toy's 6 s
  dead ball is under the 25 s floor: its three agreement means are NaN), so the mutation test exercises each of
  the leg's columns.
- 4.1, ruling 40 as built (r17): `match_tables` emits `game_id`, `attacking_team_id` and `terminal_team_id` as
  canonical strings at its one exit (`_canonical_ids`: the metrics, stoppage and D2 units and both numerics legs).
  The full-corpus units showed three lost columns for Gradient Sports, not the two of the finding. With string
  game ids, `provider` in H7's `rsi_switch_times` read is a determined key (the game ids' categories stand in the
  units' order). The D1 golden is re-made from main with its pass shares' `team_id` and `player_id` made storable
  before the write, by the refit's own rule (`_stages.storable_id_column`; ruling 63): main's write refuses the mix.
- 6, the production-scale compare as built (ruling 55): `tests/oracles/_coordination_production.py`. Over the store of
  one finished run, the last stages of each pipeline run a second time with the read projection swapped for main's
  combine: D1's `derivation` with the reference copy's `build_derivation` over the units' combined occlusion frame,
  the release's `weighted_quantile` on both sides (ruling 59, below); D2's `oat` with the objective's read swapped
  for the level's units combined for one variant, then `confirm` with main's joint frame and `split_tables` of it;
  D3's `report` with `build_report` over the combined metrics, stoppage and occlusion frames; the numerics gate's
  `report` over the plain concat of its units' aggregates (main combined them without a cast; r17). The consumers after the
  read are the tree's own on both sides, ruling 57's rule included: the compare proves the read. Main's combine is
  `concat_categorical` over the units' frames, each read plain from its stored parquet without the stage seconds; for
  D2, the rows of one variant (main wrote one share per variant). The second run reads the store's own unit counts,
  stage seconds and visibility records and takes the run's commit and tree state from the stored artifact, so every
  artifact file is compared byte for byte, timing included. The one exclusion is D2's objective ids: on a tree
  that is not clean each holds a fresh nonce. `recorded_context` (`tests/scripts/_stage_harness.py`) addresses the
  stored run by the generations its stages recorded: a generation's name holds the code identity of the tree that
  ran it, so a later tree cannot address it through `make_context`. The same checks run on the toy runs of the five
  pipeline golden tests (CI's goldens job); `tests/oracles/test_coordination_production_oracle.py` runs them on the
  full-corpus stores (`SILLY_KICKS_GROUP_E_RUNS`, `SILLY_KICKS_STAGED_DATA_ROOT`) and skips without them.

## 5. Liveness: no schema change

`liveness_block` reads every row of every declared metric column of the D3 metrics tables (`n_finite`, `n_unique`,
`live`). The read projection gives it each table's own columns and every row, so it runs unchanged and `n_unique`
stays exact. The option text of ruling 32 named a liveness-schema change; it was needed only by ADR-112's rev-1/2
projection, which dropped rows that only liveness read. Nothing is dropped here, so this spec proposes NO schema change
(section 10, Q1).

## 6. The proof (G2 oracle) and the G-3 mechanism

- The oracle is today's reduce, kept test-only: the legacy combine (the units' long frames as ONE share for D3, D1 and
  numerics; one share per post-preparation variant for the D2 baseline, as `write_worker_partial_by_variant` wrote it),
  `split_tables`, then the unchanged consumers. For D1 the consumers are the nine functions 4.3 restructures or
  re-routes (`_per_construct_shares`, `_reduce_min_observed`, `occlusion_per_construct_detail`, `_reduce_params`,
  `_thin_providers`, `_distribution_summaries`, `build_derivation`, `_provider_weights`, `_reduce_max_gap`; 445 lines at
  6eee84ce): the oracle takes them as a test-only reference copy, `tests/oracles/_reference/coordination_d1_reducers.py`,
  copied whole from 6eee84ce under a header line that names the commit and the body's sha256 (this cycle's G2 pattern
  for a replaced implementation: 16 such copies on this branch, 3,588 lines). The nine functions reach 21 helpers of
  `scripts/derive_coordination_params.py` outside the nine, and `key_words`. This cycle changed one of them:
  `weighted_quantile` (Task 1.17, for the numpy 1.26 floor), from the call
  `np.quantile(values, q, weights=weights, method="inverted_cdf")` to a written-out form whose proof is a 10-case battery
  (`tests/scripts/test_derive_coordination_params.py`). So the reference copy also takes 6eee84ce's `weighted_quantile`
  (13 lines, the numpy call), and its nine functions call that copy (3 call sites: `_per_construct_shares` once,
  `_reduce_max_gap` twice). Five live helpers the nine reach call `weighted_quantile` too (6 call sites:
  `provider_cutoff`, `band_from_median_frequencies` twice, `_weighted_by_signal`, `_bootstrap_weighted_median_ci`,
  `_match_weighted_quantile`), and they look it up in their module at call time. So the oracle runs its old side with
  `scripts.derive_coordination_params.weighted_quantile` patched to the copy's numpy form (the test `monkeypatch`, for
  the old side only; the new side runs unpatched after it). The production-scale oracle of section 7 then compares the
  written-out quantile with main's numpy call at all 9 call sites, on every real input: each per-construct median of
  `derivation.json`, the cutoff, the band and its Welch segment, `vc_epsilon`, `min_shift_s`, each `ci_by_bin` and the
  thin-provider quantiles. The numpy form needs numpy >= 2: the DGX has 2.4.4, the job image pins 2.5.3, and the CI
  legs on numpy 2 run the toy oracle; on the numpy 1.26 floor leg (`pandas-floor`) the D1 oracle skips with that reason,
  as the quantile parity battery does today. The other 20 helpers and `key_words` are equal to 6eee84ce (compared
  function by function), and the copy calls them live; a change to one of them would move both sides and be outside the
  oracle's proof. Because every unit blob holds the
  full long frame, the oracle reads the SAME units as the projected path.
- Toy precondition (the repository's fixture-precondition convention, AGENTS.md "Testing"), first: on the FULL input every
  consumer path is assessable -- H1-H7 each give a finite statistic (no `_has` guard returns "not assessable"),
  `occlusion_curves` reports per construct, the stoppage leg has every mode and an agreement row, D2's objective has
  finite folds, D1's per-construct records are estimable for at least one construct and one provider's fallback-free
  `min_observed_fraction` is finite (so `_thin_providers`' bootstrap runs). The toy also holds: shot and tackle terminal
  actions (H3), possession windows with an attacking team (H5), dyad rows (H6), RSI switch events (H7), `occ_err` rows in
  several bins and an `occ_full` row of a construct with no finite `occ_err` (the category rule), constructs that fall in
  different buckets, a unit that lacks a table and a unit whose long frame holds one table (the dtype rule), two
  providers of which one lacks a table (`tables_by_provider`), and a match with no family rows (the fold population).
- CI oracle: every driver's artifacts from the projected path equal the oracle's by value, NaN equal. Because of the
  precondition, a read projection that misses a column a consumer reads turns an assessable result into a degraded one,
  and the compare fails (G-3).
- Mutation test: each declared Tier B column and each row group is dropped in turn; the oracle must fail for at least one
  consumer. A declared column that no mutation makes fail is a finding: the toy does not exercise it (fix the toy) or
  no consumer reads it (remove it).
- The Task 6.4 goldens (each pipeline against the current main on the toy) stay the cross-check; G-2 keeps them valid.
- Production scale (binding, section 7): before the first HF run, one DGX run of each group E pipeline over the full
  staged corpus writes the blobs once and computes every artifact twice, through the oracle and through the read
  projection, and compares them byte for byte (except timing and provenance).

## 7. The DGX production run and the memory proof

- Under an owner gate (a full-corpus DGX run), with this projection shown at the gate:
  - Wall time: the units are the legacy passes' units (the same kernels), on 16 workers. Measured or recorded per match:
    D3 metrics at 199 surrogates 19.6 s (10.3 s compute; the committed `metrics.json` corpus timing); D1 pass b 13-43 s;
    occlusion 66-72 s (71 matches); `match_tables` at `n_surrogates=0` 3.3-10.4 s. D1 `derivation`'s CPU time is the
    legacy reduce's (the same arithmetic, read in another order); the run measures it, and a stage above the margin on HF
    declares its `timeout_s` from that measurement (parent 5.4).
  - Disk: the blobs and buckets, about 23 GB (D3 metrics at most 1.0 GB, stoppage 0.5 GB, occlusion 2 x 3.0 GB with
    2 x 3.0 GB of buckets, D2 about 10.4 GB).
  - Memory: each projected job's peak (section 4.4) and the oracle's (the legacy categorical full melt: about 58 GB at the
    D3 metrics concat, ADR-112; 119 GiB host).
  - Loss on a failure: the ADR-128 store resumes; a failure re-runs only the failed units.
- The run records each job's peak RSS. A job above the memory bar (Q0) is a stop: the owner decides.
- The HF measurement run of the parent spec (section 8 b) measures each pass's units on `cpu-upgrade` and writes their
  cost and peak RSS to `costs.toml`; the driver then sizes the workers per job from that peak (parent 5.4; a Gradient
  Sports occlusion unit's 12.4 GB allowed two workers per job; the IDSSE units of the final run peak at 6.49 GB).
- As run (2026-11-25; DGX, 16 workers; the staged `tracking_corpus`, 966 matches; r17). Peaks in GB of 10^9 bytes.

| Pipeline | Units | Wall | Largest unit | Largest reduce | Stored | Production oracle (ruling 55): wall, peak |
|---|---|---|---|---|---|---|
| D1 | 966 `a`, 966 `b`, 7 + 7 occlusion | 1:11:05 | 6.45 GB (`occlusion`); `derivation` 2.80 GB, 558 s | 2.77 GB | 0.64 GB | pass, with ruling 59's quantile; 11:24, 11.2 GB |
| D2 | 12 x 966 | 2:28:11 | 7.46 GB (baseline level) | 9.73 GB (baseline level, 1,126 s) | 3.11 GB | pass; 3:22:19, 94.7 GB |
| D3 | 966 `metrics`, 71 `stoppage`, 7 `occlusion` | 0:21:06 | 17.38 GB (`report`, 564 s); 10.81 GB after 4.6's change | 2.80 GB | 1.03 GB | pass; 11:09, 94.2 GB |
| numerics | 966 | 0:12:22 | 4.18 GB | 0.42 GB | 0.01 GB | pass; 0:09, 0.5 GB |

- Each check wrote the stored artifacts byte for byte (D2 without its objective ids). The numerics verdict: no flip
  over 966 matches (239,529,739 values compared; the 14 staged exclusions declared).
- What the run found, each fixed test-first or ruled: the occlusion providers (ruling 54); a D2 level no fold can
  score (ruling 57); the tie order of the weighted quantile (ruling 59); a declared campaign artifact read
  half-written (every unit of a D3 pass asked for the local copy again, and the copy was written in place at one
  path that 16 workers share: `scripts/_driver_sources._campaign_copy` now leaves an equal copy alone and moves a
  new one in whole); the stoppage frame held through the `report` unit (4.6); the Gradient Sports ids (ruling 40).
- Against the projection above: 4.8 GB stored, not 23 (the occlusion passes hold 7 matches, not 71; D2's blobs
  3.1 GB, not 10.4); the oracle's memory 94.7 GB, not 58 (one D2 variant alone: 86.6 GB).

## 8. Order, size bar and stop rule

The build starts after the owner answers Q0 and Q1 (A-13); Q2 conditions only step 2's D1 part. The construct-range
buckets are built under every answer to Q2: D3's occlusion step reads them (about 5 GB; without them it holds the
whole occlusion projection, about 21 GB), and D1's summaries read the unit blobs in any case. Under an alternative of
Q2, D1 `derivation` keeps its reducers as they are and reads the whole occlusion table (D1 projection) once, on the DGX
or on the larger flavor; the D1 lines of the size bar then drop out. Order:
1. The seam (`_coordination_projection.py`: the blob unit, `read_table`, the metadata lists and their merge, the
   construct-range buckets, `PROJECTIONS`), test-first: the oracle, precondition and mutation tests on the toy.
2. D3 (the blob units, the buckets, `report` and the entry points of 4.2), then D1 (the occlusion source and the
   restructured per-construct reducers, under Q2's recommended answer).
3. D2's conversion on the blob units and the read projections.
4. The retirement of the legacy worker machinery that the conversions free (`corpus_source`, `combine_workers`,
   `write_worker_partial[_by_variant]`, `_worker_manifest`, `expected_corpus`, the pining `corpus_visibility_label`,
   `add_common_args`, `load_match_ids`; `_read_concat_categorical` moves to the test-only oracle) and of D2's legacy
   layers. Each name is retired only when `git grep` over `scripts/`, `tests/` and `docs/` finds no caller left (the
   AGENTS.md rule: a spec changing a seam enumerates every caller), and `docs/PRIVATE_CONSUMERS.md` names none.
5. The DGX production run and memory proof (owner gate).
6. ADR-112 gets an amendment: Option A as read-side projection under ruling 32; the blob units; the construct-range
   buckets; the legacy category order kept.

Size bar (added lines, counted from the items above; deletes listed): a group that passes its number STOPS and goes to
the owner with the reason.

| Group | Added | Basis | Expected deletes |
|---|---|---|---|
| scripts | 1,250 | seam 300 (incl. the buckets); D3 150; D1 occlusion source and restructured reducers 300; D2 pipeline 450; `split_tables` / toy additions 50 | about 620 (the legacy worker machinery 289; D2's legacy layers about 330) |
| tests | 1,520 | oracle + precondition + mutation 405 (incl. the old side's quantile patch); the D1 reference copy 465 (445 lines, 6eee84ce's `weighted_quantile` and the header); D1 streaming parity 150; D2 pipeline 300; D3 adjustments 100; seam unit tests 100 | about 500 (the legacy machinery tests) |
| test data | 300 | the D2 golden (one artifact pair) and the oracle fixtures | none |
| documents | 150 | ADR-112 amendment 60; CHANGELOG 20; docs/context 20; this spec's revisions 50 | none |

## 9. Measurements (DGX, 2026-11-23)

Scripts and data in `D:\Temp\xshot187\refit144\`: `measure_tables.py` / `.json` (the melt per table), `measure_occ.py`
/ `.json` (occlusion and D1 pass sizes), `measure2.py` / `.json` (parquet bytes, 2-byte codes, the D2 projections, the
occlusion projections, the occlusion unit's peak), `measure_fam.py` / `.json` (the occlusion rows per family and
construct, one GS match). One match per provider; a git-archive copy of 6eee84ce.

| Quantity, per match | SkillCorner | Gradient Sports | IDSSE |
|---|---|---|---|
| Long frame as parquet (`n_surrogates=0`) | 0.20 MB | 2.83 MB | 2.67 MB |
| Split per table: parquet / decoded / decoded with 2-byte codes | 0.30 / 6.74 / 9.75 MB | 2.92 / 13.21 / 16.31 MB | 2.74 / 10.21 / 13.54 MB |
| First-appearance lists (metadata) | 3.7 KB | 3.4 KB | 4.4 KB |
| D2 objective tables, one variant: decoded / parquet | 0.35 / 0.016 MB | 0.55 / 0.19 MB | 0.51 / 0.19 MB |
| D2 hypothesis projections, one variant: decoded / parquet | 0.14 / 0.06 MB | 0.38 / 0.11 MB | 0.20 / 0.11 MB |
| D2 baseline, 14 variants, split as parquet | 4.55 MB | -- | -- |
| Occlusion: rows (`occ_err`) | -- | 5,934,144 (5,933,403) | 7,094,329 (7,093,588) |
| Occlusion as parquet: full / D3 projection / D1 projection | -- | 41.6 / 41.5 / 41.6 MB | 52.9 / 52.6 / 52.9 MB |
| Occlusion `occ_err` rows by family (GS) | -- | relative_phase 80.4 %, cross_correlation 18.8 %, vector_coding 0.7 %, others under 0.1 % | -- |
| Occlusion constructs; the largest's share of `occ_err` (GS) | -- | 429; 2.45 % | -- |
| Occlusion unit peak RSS (`ru_maxrss` of a fresh process) | -- | 12.4 GB (12,144,772 KiB) | at most 12.4 GB |
| D1 pass a / pass b rows | 550 / 265 | 102 / 265 | 0 / 271 |
| Seconds: `match_tables` (n_surrogates 0), D1 pass a / b, occlusion | 3.3, 26.1 / 13.2, -- | 10.4, 8.1 / 42.6, 65.7 | 10.2, 7.1 / 37.1, 71.5 |

- The decoded bytes of an occlusion row after a parquet read: seven categorical codes (1 or 2 bytes) and three float64
  (24 bytes) = 33 bytes; the D3 projection 20 bytes; the D1 projection 32 bytes. The in-process full frame measures 32.0
  bytes a row (its codes are 1 byte per match); a filtered frame carries an 8-byte index (the D3 projection's 27 bytes =
  19 + 8), which a parquet read replaces with a range.
- The occlusion unit's peak is the true peak of a fresh process (r1 cited one `ps` sample, 6 GB: a lower bound).

## 10. Open questions for the owner

- Q0. The memory bar of G-1. Recommended: 25.6 GB (0.8 x 32 GB), because the interpreter, pyarrow's buffers and the
  allocator's fragmentation need room that the DGX run on a 119 GiB host does not show. Alternative: the driver's own
  whole-box cap, 29.85 GB.
- Q1. Read-side projection (4.1) as the form of ruling 32's map-side projection: every cell stays in the unit,
  compressed, and each consumer decodes only its columns and rows. Recommended, because it drops no cell (no
  liveness-schema change, G-3's risk only on the read side, an oracle that reads the same units) and the measured blobs
  are small. The alternative drops the unread grain in the unit (r1's Tier B): it saves resident bytes only in D2's
  baseline reduce (about 6.9 GB to about 1.3 GB) and needs a second compute for the production oracle.
- Q2. D1 `derivation` does not fit as its reducers are written: they copy the occlusion table per provider and per
  quantity, about 38 GB (section 4.4). Recommended: the occlusion source of 4.3 -- the per-construct logic restructured to
  read one construct range at a time, the whole-table summaries read in unit order -- peak 14-16 GB (its summaries step;
  the per-construct steps about 7 GB), the same arithmetic (the oracle proves the artifacts unchanged), and 920 lines of
  the size bar: 300 of scripts, 150 of tests (the streaming parity), the 465-line reference copy the oracle needs and
  the 5 lines of the old side's quantile patch.
  The alternatives keep the reducers and move the job: run D1 `derivation` on the DGX (the one group E job off HF), or
  give it a larger flavor (against INV-4 / O13).
- Q3. Kept, not cut: the hypothesis projections in every D2 level. In r3 they cost one registry row and no extra file;
  removing them would need a joint pass for every joint point (main runs one only when two or more parameters move),
  one more corpus pass and a change of `calibration.json`, which G-2 rules out unless you decide otherwise.

## 11. Dispositions of the reviews

Round 1 reviews: A `D:\Development\_reviews\2026-11-23-group-e-projection-spec-A.md`, B `...-spec-B.md`, C
`...-spec-C.md`. Round 2: `...-spec-r2-A.md` (APPROVE), `...-spec-r2-B.md` (APPROVE), `...-spec-r2-C.md` (REQUEST
CHANGES, one job).

| Finding | Disposition |
|---|---|
| A-01 (Tier A changes consumers; the stoppage frame) / B-05 | 4.1 (the stoppage read), 4.2 (the entry points that change) |
| A-02 / B-03 / C-07 (guard and filter columns; G-3 mechanism) | 4.2 (columns kept), G-3 and section 6 (precondition + oracle + mutation) |
| A-03 / B-04 / C-08 (the 25.6 GB bar had no source) | section 2 and Q0 (the author's proposal) |
| A-04 / B-02 (category order under row predicates) | 4.1 (the lists are taken over the whole unprojected long frame) |
| A-05 / B-07 / C-03 (resident set and sums per job) | 4.4 (the sums, per job, with the copies counted), G-1 names every job |
| A-06 / B-06 / B-08 (D1 columns; evidence path; the `ps` sample) | 4.2 (the D1 columns and reducers), section 9 (data files at the cited path; the measured peak) |
| A-07 (dtypes across units) | 4.1 (dtypes), section 6 (the two toy edge cases) |
| A-08 (sections 8 and 4.3 disagreed) | section 8 (order) and 4.3 (stages) agree |
| A-09 (per-match codes) | section 2 and 9 (2-byte codes as the upper estimate) |
| B-01 (D2 fold keys read every row of every table) | 4.2 (the fold population: the distinct pairs of every row) |
| C-01 (no size bar, no stop rule) | section 8 (the bar per group, the deletes, the stop rule) |
| C-02 (the files were not counted) | 4.1 (one result per unit) and 4.5 (reads and times per job, two reads per result) |
| C-04 (what a plain Stage loses) | 4.1: no plain Stage; every pass stays an `ItemStage` (one-row blob units) |
| C-05 (the DGX run's projection; the D2 oracle's shares) | section 7 (projection), section 6 (one share per baseline variant) |
| C-06 (Q2 duplicated parent 5.4) | section 7 (the parent's sizing is used; r1's Q2 is withdrawn) |
| C-09 ("Task 6.4 ruling" is the author's) | 4.1 says so |
| C-10 (`tables_for` not needed) | 4.2 (one projection per table; `evaluate_hypotheses` unchanged) |
| C-11 (the deferral date; ADR-056) | section 1 (2026-10-06); section 6 cites the AGENTS.md convention |
| C-12 (the legacy peak was not smaller) | section 2 |
| C r1 note (what can leave) | Q3 (kept; the owner decides) |
| A r2 A-10 / B r2 B-10 / C r2 C-14 (12.4 GB, not 12.1 GB; the 27 bytes) | sections 4.4, 7 and 9 |
| A r2 A-11 (the D3 report's metrics step) | 4.4 (its own row) |
| A r2 A-12 (the retirement list: rule and caller check) | section 8, step 4 |
| A r2 A-13 (the build waits for Q0 and Q1) | section 8, first line |
| B r2 B-09 (a per-table read within the table's own schema) | 4.1 (the read rule) and 4.2 (the hypothesis row) |
| B r2 B-11 (the D2 baseline basis) | 4.4 (14 x the measured long parquet of every provider: 6.9 GB) |
| C r2 GEP-SPEC-03 (D1 `derivation` above the bar by its copies) | 4.3 (the occlusion source), 4.4 (the counted peaks, and the 38 GB without it), Q2 rewritten, section 8 (the D1 lines) |
| C r2 C-13 (parquet sizes at `n_surrogates=0`) | section 2 (the corpus bound from the committed `metrics.json`), 4.4 (at most 1.0 GB) |
| C r2 C-15 (`read_table` through `_parquet_bytes`; the row predicate is a filter after the read) | 4.1 |
| C r2 C-16 (the committed corpus timing) | section 7 |
| C r2 small (the reducer list; "(Q3)" for Q2; 289 lines) | 4.2 (the D1 row lists the reducers), 4.4, section 8 (289) |
| C r3 GEP-SPEC-17 (how the oracle gets the old D1 reducers; the bar) | section 6 (a test-only reference copy from 6eee84ce), section 8 (tests 1,500) |
| C r3 GEP-SPEC-18 (Q2 conditions only the D1 part; D3 under each answer) | section 8 (the buckets under every answer; D1 unchanged under an alternative) |
| A r3 A-14 (the D3 report metrics row) | 4.4 (one table at a time through a lazy mapping; what is resident; about 8 GB) |
| A r3 A-15 / B r3 GEP-SPEC-12 / C r3 GEP-SPEC-20 (the record order is the groupby order) | 4.3 (results kept per (family, construct), emitted in groupby order; a toy construct first seen in a later unit) |
| C r3 GEP-SPEC-19 (the D2 baseline formula) | 4.4 (895 x 4.55 MB measured) |
| C r3 GEP-SPEC-21 (the thin-provider bootstrap's run time) | 4.3 (measured on the DGX; a declared timeout; a stop above the HF maximum) |
| C r3 small (8 rows a match; the in-process bytes; the summaries step 14-16 GB) | 4.3, section 9, 4.4 |
| C r4 GEP-SPEC-22 (Q2's lines and peak) | Q2 (900 lines with the copy; peak 14-16 GB) |
| C r4 GEP-SPEC-23 / B r4 GEP-SPEC-13 (16 copies; this cycle's pattern; the live helpers) | section 6 |
| C r4 GEP-SPEC-24 (2.94 GB with 2-byte codes) | 4.4 |
| C r6 GEP-SPEC-26 (the oracle compares the two quantile forms at all 9 call sites) / GEP-SPEC-27 (the numpy 1.26 leg) | section 6 (the old side runs with the module's `weighted_quantile` patched to main's form; numpy 2 on the DGX and job image; the floor leg skips), section 8 (tests 1,520) |
| C r7 GEP-SPEC-28 (Q2 is 920 lines with the quantile patch) | Q2 |
| C r5 GEP-SPEC-25 (the helper this cycle changed; the list complete) | section 6 (6eee84ce's `weighted_quantile` in the copy, so the oracle compares the written-out quantile with main's call; the other 20 helpers and `key_words` equal and live), section 8 (tests 1,515), Q2 (915 lines) |

## 12. The owner's answers (2026-11-23)

- Q0 (ruling 34): 25.6 GB.
- Q1 (ruling 35): read-side projection.
- Q2 (ruling 36): the occlusion source of 4.3 (stream per construct).
- Q3 (ruling 37): the hypothesis projections are kept at every D2 level.
- Ruling 40 (2026-11-23; built 2026-11-25, after the production proof): `match_tables` emits `game_id`,
  `attacking_team_id` and `terminal_team_id` as canonical strings for every provider. Main's combine nulled
  the integer Gradient Sports values of the three beside the other providers' strings (the full-corpus units:
  0 of 63,339 `game_id` kept in a metrics unit; the stoppage units too). The coordination toy writes each
  match with its provider's id types (`PROVIDER_ID_KIND`), so the toy holds the mix. The five goldens are
  re-made on it: D2's two from main with the ruled change (`main_note`; without it main cannot write a share
  that holds the mix), D3's and the numerics gate's from main as it is, D1's by ruling 63. Each holds the values
  it held before: with every id kept, the mixed-id toy gives what the one-kind toy gave; without the change the
  D2 golden test fails.
- Ruling 41 (2026-11-24, the test-data size bar at build): the D2 golden from main (1,186 lines: calibration.json 782,
  the generated module 212, RECORD.json 192) is kept whole, past the 300-line bar ("accept as built"); the bar's basis
  underestimated main's calibration.json.
- Ruling 42 (2026-11-24, the review round's size bars): the tests group (about 1,605 lines plus the round's
  regression tests) and the scripts group (about 1,277 with the memory fix and the single decode) pass their bars;
  the blocking fixes and their tests stay as built.
- Ruling 43 (2026-11-24): the D1 occlusion restructure and the D2 conversion were written before their tests; they
  stay, recorded as a deviation from test-first (behaviour mutations red; D2's golden from main; the D1/D3 oracles).
- Ruling 44 (2026-11-24, review B GE-IMPL-03): section 4.6's rules as built are the rules, where they differ from the
  text above: no row predicate on `windows`, `spectral` and `rsi`; `pair` filtered to `level` in (`team_team`,
  `dyad`); the 23 determined keys kept in `_DETERMINED` with their reasons (section 6's third outcome).
- Ruling 45 (2026-11-24, review round 2's size): the scripts group (about 1,331 lines; 1,349 added lines by review
  C's count) and the tests group (about 1,768) pass their bars with the round-2 memory fixes and their tests.
- Ruling 46 (2026-11-24): before the release commit, the D1 golden's difference on x86 (made on aarch64; CI's goldens
  job then ran on x86) is root-caused, and its remedy comes to the owner for a ruling.
- Ruling 47 (2026-11-24): review C's GEP-IMPL-42 is reopened: a D2 test whose joint point moves two parameters, so
  the joint pass runs, compared with main (G2).
- Ruling 48 (2026-11-24): ruling 46's next step is the D1 golden test on Linux x86 (WSL, glibc, the exact uv.lock). It
  fails there with the same value as on Windows (p05 0.00026102802237068523 against the aarch64 golden's
  0.00026102802237134025): the difference is the CPU type, not the OS math library.
- Ruling 49 (2026-11-24, review C GEP-IMPL-52): the scripts group (about 1,384 lines), the tests group (about 1,935)
  and the test data (2,422, with ruling 47's joint golden) pass their bars.
- Ruling 50 (2026-11-24): CI's goldens job runs on GitHub's arm64 runner `ubuntu-24.04-arm`, the CPU type that made
  every golden; `tests/test_ci_golden_job_wired.py` pins the runner and each golden's `made_on_machine`.
- Ruling 51 (2026-11-24): step 6 starts: the full-corpus DGX run of the group E pipelines, each job's peak memory
  against the 25.6 GB bar.
- Ruling 52 (2026-11-24): CI's lint job is mirrored on the DGX before the release commit (Python 3.12, a fresh
  `.[test]` resolve). It gave 135 pyright errors on this tree and 0 on main, none in a group E file; this refit fixes
  them.
- Ruling 53 (2026-11-24): `concat_categorical` makes a value outside the categories null before it builds the
  Categorical (main's cast did it, and pandas 3 warns that pandas 4 will raise); fixed in this refit.
- Ruling 54 (2026-11-25): the occlusion error leg and its width calibration (D1 and D3) read only the providers the
  visibility registry lists as fully observed (`_FULLY_OBSERVED_PROVIDERS`: IDSSE, 7 matches). This refit made
  Gradient Sports detection-aware (O17), so its occlusion rows no longer measure a fully observed match: the
  full-corpus run gave 46,425 Gradient Sports rows against 44,045,391 IDSSE rows. D1's width is calibrated again
  from IDSSE alone. The D1 golden is main's with that one constant changed (`main_note`).
- Ruling 55 (2026-11-25): section 6's production-scale compare is a committed, test-only module
  (`tests/oracles/test_coordination_production_oracle.py` over `tests/oracles/_coordination_production.py`). It runs
  only when pointed at the full-corpus stores (CI skips it); its checks also run on the toy runs of the pipeline
  golden tests, in CI's goldens job.
- Ruling 56 (2026-11-25): `scripts/probe_preprocess_baseline.py` loses its lakehouse SQL leg and its local-folder
  Gradient Sports leg (their helpers left `scripts/probe_tracking_baselines.py` with its conversion); the
  slim-fixture refresh stays and the four fields those legs fed keep their committed values.
- Ruling 57 (2026-11-25): D2 treats a level it cannot score by the grid library's rule for a degenerate candidate (a
  recorded penalty score): the level stays in the history with its NaN folds, is never selected, and
  calibration.json lists it as unscoreable; the sweep finishes. A missing input stays fatal. The first full-corpus
  run of D2 stopped at the Welch-segment level 1.5 (no finite coherence value in 4,813,558 pair rows, through the
  level member and through main's combine alike).
- Ruling 58 (2026-11-25): the tests group at about 2,430 lines passes its bar: the production-scale harness came to
  287 lines and its own tests to 122 (ruling 55 was asked with "about 250 lines").
- Ruling 59 (2026-11-25): the release's weighted quantile is the written-out form with the stable sort; Task 1.17's
  record "equal to numpy 2 on every finite valid input" is false at tied values on an exact weight boundary.
- Ruling 60 (2026-11-25): `OCCLUSION_MIN_MATCHES_PER_BIN` stays 5 (ruling 54 did not cover it).
- Ruling 61 (2026-11-25): by the bar's metric (every added line) documents at about 275, scripts at about 1,455 and
  tests at about 2,610 pass their bars after the round-7 fix pass.
- Ruling 62 (2026-11-25, the sizes after review round 9; reviewer C's count of every added line): documents 390,
  scripts 1,528 and tests 2,849 pass their bars and stay as built (the artifact copy, the numerics check, the
  stoppage-leg read, ruling 40, the measured rows of this spec).
- Ruling 63 (2026-11-25, review B GE-IMPL-14): the D1 golden is re-made on the mixed-id toy from main with one
  more change, named in its record: a worker share's `team_id` and `player_id` are made storable before the write
  (`_stages.storable_id_column`). Its values are the ones it held (4 `stage_seconds` leaves differ; the generated
  module is byte-equal). All five coordination goldens are made on the toy their tests run on.
- Ruling 64 (2026-11-25): the toy id-kind gate takes every toy builder
  (`tests/scripts/test_toy_corpora.py::test_every_toy_builder_writes_each_providers_id_kind`; it read one
  campaign file's 5 modules). The four toys it then failed are fixed with the existing seam: `toyctd`, `toyctdev`
  (SkillCorner strings), `toybcd`, `toypv` (Gradient Sports integers). Their four mains run on the fixed toys and
  give the stored goldens again (two byte for byte; two but for a date and temporary paths), so no golden changes.
- Ruling 65 (2026-11-25): `calibrate_coordination` joins the TF-58 re-run list of Finding G's reader sweep (W8
  Task 8.8): D3 and the numerics gate take `derivation.json` and `calibration.json` as declared inputs.
