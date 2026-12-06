# Library xG model (geometric and shot-context) — design

- Status: r7, 2026-11-23 (r7: the last "ships" wording and what the changed texts say, C XGC-SPEC-22; r6: wording left from the shipped-weights text, A PLAN-A-15).
- r2 answered the round-1 reviews (A: SPEC-A-01 to -18; B: XG-SPEC-01 to -10). r3 answers round 2 (A: SPEC-A-19 to -21; B: XG-SPEC-06 partial, XG-SPEC-11, the XG-SPEC-07 residual). Each section names the findings it resolves.
- Cycle: inside the 4.144.0 release refit (PR-S209), branch `feat/release-refit-4144`.
- Parent spec: `docs/superpowers/specs/2026-11-20-release-refit-4144-design.md` (its next revision names this file).
- Record of decisions and measurements: `.superpowers/sdd/2026-11-20-release-refit-4144-plan/progress.md`.

## 1. Why

Four moved entry points read the Databricks gold marts for their xG: `validate_xtgk_v2`, `xtgk_v2_kappa_sweep`,
`xtgk_v2_keeper_discrimination` and `validate_xtgk_possession_value`. The owner's words (2026-11-23): "we and
others cannot rely on databricks, investigate and consider options such as calculating xG in a repeatable way (and
staging it)".

What the repository relies on today (verified in the code and the ADRs; corrected in r2, SPEC-A-03 and claim 2):

- The library has no xG model. An xG input is an injected column (`xg_column`) in: `vaep.labels` and
  `atomic.vaep.labels` (`scores`, `concedes`), `compute_defensive_credits` (and its atomic mirror in
  `atomic/tracking/features.py`), `compute_corner_chance_quality`, `compute_match_outcome`, `team_metrics`
  (`_compute.py`, `_progression.py`), `tracking/_run_features.py`, and the value functions of the `xtgk` package (`MarkovPossessionValue.fit` and the modules that call it).
  `compute_shot_stopping` takes a post-shot `psxg_column`. `win_probability` takes no xG column.
- Two bundled models WERE fit with an outside xG, StatsBomb's `statsbomb_xg` from the open data:
  the match-outcome dependence parameter ρ (`scripts/train_match_outcome_dependence.py`, ADR-097) and the
  `base_strength` feature of the win-probability model (`scripts/train_win_probability.py`).
- No bundled model was fit with the lakehouse xG. The lakehouse `fct_shot_xg.xg` feeds every committed xT-GK
  research number; its recipe is not in this repository.
- ADR-036 gives the reason for "ships no xG model": product positioning ("it values threat via VAEP/xthreat").
  ADR-085 repeats the port pattern. ADR-110 holds no xG text; its rule A.2 already puts "models with frozen,
  versioned parameters fitted by the maintainers" in the library (SPEC-A-14). The licence terms of the StatsBomb
  open data were read and recorded on 2026-11-23 (the progress ledger; section 9), and the owner ruled X6 on them.

## 2. Decisions of the owner (2026-11-23)

| Id | Decision |
|---|---|
| X1 | No Databricks source for xT-GK. The four entry points are not deferred. |
| X2 | "Library xG now, both variants": the library gets one open xG model, built inside this refit and used for xT-GK at once. A geometric variant serves events. A shot-context variant serves freeze frames and tracking. |
| X3 | Public fit data, parameters-only artifact, model card. The `xg_column` port stays. (X6 supersedes the published parts: the artifact stays private and no model card is published.) |
| X4 | The decision amends "ships no xG model" (the owner's option text names ADR-036, ADR-085 and ADR-110; section 5.8 records what each ADR holds). |
| X5 | The release grows by this model: its own spec (this file), validation and review rounds before it ships. |
| X6 | Ruling 18 (2026-11-23), after the StatsBomb licence terms were before the owner: "Repeatable logic, no shipped weights". The library ships the xG CODE and the trainer pipeline; the fitted artifact stays private in our campaign bucket, read by our runs by checksum and recorded by checksum in the research memo. No weights are published: no bundled weights, no adoption, no weights gates, no Hub repository, no published model card. Shipping weights can return later with StatsBomb's written consent (clause 7) or on data whose licence allows it. This narrows X2 and X3 as the owner chose. |

## 3. Goals, non-goals, anti-goals

Goals:

1. A caller gets a per-shot xG from the library with no outside model: `add_xg` with an `XGModel` that the caller fits with the library (`XGModel.fit`) or with the committed trainer on data the caller may use (X6).
2. The xG is repeatable: pinned public fit data, a committed trainer pipeline, and a parameters-only artifact with checksums that stays private and is recorded by checksum where a number uses it (X6).
3. One definition serves every provider. The shot-context variant reduces a StatsBomb shot freeze frame and a tracking frame to the same shot scene and reads that scene through one feature function.
4. The four xT-GK entry points run on HF with no import of `_loader_databricks`.
5. The evidence of quality is measured and committed (section 7).

Non-goals:

- A post-shot xG (PSxG). `compute_shot_stopping` keeps its injected `psxg_column`.
- A re-fit or an adoption of an xT-GK model. That stays its own cycle (R11); the xT-GK runs of this cycle are acceptance only (parent spec N10a).
- A replacement of provider xG for callers who have one. The port stays.
- A re-fit of the two bundled models that were fit on StatsBomb's xG. Open decision Q8.

Anti-goals:

- Two xG definitions inside one metric input. One call of `add_xg` uses ONE variant (5.1); it never switches per shot (XG-SPEC-03).
- A feature that reads the shot's own result or anything after the contact (ADR-030/047/049).
- A model whose artifact can give back a provider's rows (the reversibility test of the redistribution policy).

## 4. Measured baseline (DGX, 2026-11-23, aggregates only)

Data (r2, XG-SPEC-01, SPEC-A-08): the 327 StatsBomb matches of the DGX pining cache, NOT the `sb_open` fit data of
5.4. The cache holds licensed matches and includes women's matches. The numbers show that a geometric xG is
feasible; they do not describe the fit of 5.4. The scripts are outside the repository
(`D:\Temp\xshot187\refit144\xg_proto.py`, `xg_proto_idsse.py`); section 7 measures again inside it.

A geometric logistic xG (distance, goal-mouth angle, their product, header, free kick; penalties left out) on 8,365
non-penalty shots (goal rate 0.0932), 5-fold by match:

| Model | Log-loss | Brier | AUC | Sum against 780 goals |
|---|---|---|---|---|
| Geometric | 0.2734 | 0.0766 | 0.7499 | 779.6 |
| StatsBomb xG (reference) | 0.2490 | 0.0695 | 0.8038 | 784.4 |
| Base rate | 0.3100 | 0.0846 | 0.5000 | 780.0 |

- The geometric model gets 60% of the log-loss gain of StatsBomb's xG over the base rate. Spearman with StatsBomb's xG: 0.8785.
- Transfer of that fit to the 164 IDSSE non-penalty shots (16 goals): log-loss 0.2962, AUC 0.7044, Spearman with the DFL xG 0.6882. The DFL xG: log-loss 0.2528, AUC 0.8136. The sample is small, and the probe took the distance to the nearer goal on a fixed 105 x 68 pitch.
- Provider xG in the raw files (read on the DGX cache): IDSSE `ShotAtGoal@xG` and StatsBomb `statsbomb_xg` exist. Gradient Sports events have none. SkillCorner has a per-possession `xshot`, not a per-shot xG.
- Limit of the geometric variant: it does not see pressure, defenders or the keeper. xT-GK v2 has pressure levels in its state. This limit is the reason for the shot-context variant.

## 5. Design

Items marked (author) are the author's calls. The owner can change each of them in the review of this spec.

### 5.1 Package and public surface

- New package `silly_kicks/xg/` (author; Q1). Layout by `docs/howto/authoring-a-metric.md`: `__init__.py`, `_config.py`, `_scene.py`, `_features.py`, `_model.py`, `_compute.py`, `_columns.py` (no weights folder: X6).
- Import direction (SPEC-A-18): `silly_kicks.xg` imports `silly_kicks.tracking` (frame selection, detection) inside the functions of the shot-context path only. `silly_kicks.tracking` never imports `silly_kicks.xg`. The open-goal geometry moves to a neutral leaf module `silly_kicks/_shot_geometry.py`, which both import.
- Public names (author):
  - `XGModel`: `fit`, `predict_proba`, `save`, `load`. No `from_variant` and no `from_hub`: no weights ship (X6).
  - `compute_xg(actions, frames=None, *, scenes=None, variant=None, model, home_team_id=None) -> pd.DataFrame`: one row per shot action.
  - `add_xg(actions, frames=None, *, scenes=None, variant=None, model, home_team_id=None) -> pd.DataFrame`: the actions with the xG columns. Pure. NaN-tolerant ids.
  - `shot_scenes_from_frames(actions, frames, *, home_team_id=None)` and `shot_scenes_from_freeze_frames(actions, freeze_frames)`: the two reductions to a shot scene (5.2). The raw StatsBomb reader is `silly_kicks.providers.statsbomb.parse_shot_freeze_frames(events)` in the provider layer (r4, XGC-SPEC-09).
  - `XG_COLUMNS`, `XG_KEYS`, `XG_SOURCE_VALUES`, `XG_VARIANTS = ("geometric", "shot_context")`.
- One variant per call (XG-SPEC-03; Q7):
  - `variant=None` resolves to `geometric` when neither `frames` nor `scenes` is given, and to `shot_context` when one is given. Giving both is refused.
  - Under `shot_context`, a shot with no usable scene gets `xg = NaN`. It never gets the geometric value. The caller sees the count (5.1 output columns) and chooses the variant for the whole call.
- Output columns (author):
  - `xg`: float64 in [0, 1]; NaN on a row that is not a shot, and on a shot the chosen variant cannot score.
  - `xg_source`: categorical over `XG_SOURCE_VALUES = ("geometric", "shot_context", "penalty_rate")`; `<NA>` where `xg` is NaN.
  - `xg_n_masked_positions`: `Int64`; under `shot_context`, the number of positions that the detection rule masked for the shot (the O40-O46 rule of xShot and xCross, `docs/PRIVATE_CONSUMERS.md`); `<NA>` under `geometric` (SPEC-A-16).
- Existing columns (SPEC-A-13): `add_xg` refuses an `actions` frame that already holds `xg`, `xg_source` or `xg_n_masked_positions` (a `ValueError` that names the column). The repository uses `xg` today for StatsBomb's value in `scripts/_sb_open_data.py`; a silent replacement under one name is the defect class the authoring runbook warns of. A caller renames the provider's column first.
- Serve domain (SPEC-A-17): a penalty, in open play or in a shoot-out (period 5), gets the penalty constant with `xg_source = "penalty_rate"` under both variants. Every other shot of every period is scored by the chosen variant. A row that is not a shot gets NaN and `<NA>`.
- Call shape: `frames` is positional-or-keyword and every option is keyword-only (ADR-078). `model` is keyword-only and required: no default model exists (X6).
- No `*_xfns` factory in a default list (author). The xG of a shot is the label source of `vaep.labels`; a feature that carries the label source into the model features needs its own decision.

### 5.2 Shot scene and features

The shot scene (SPEC-A-07, SPEC-A-01, XG-SPEC-04): one table, a row per (shot, player), with the player's
position, a keeper flag and a side flag (defending or attacking), plus the count of masked positions per shot. Two
reductions give it:

- `shot_scenes_from_freeze_frames(actions, freeze_frames)`: from the StatsBomb event's `shot.freeze_frame` as `parse_shot_freeze_frames` reads it in the provider layer (the players StatsBomb recorded around the shot, with `teammate` and `position`). This is the fit input. It is not the SB360 frame, and it does not take the SB360 snapshot contract (that contract carries a field of view the shot freeze frame does not have).
- SB360 frames (author; Q12, SPEC-A-20): proposed as NOT an input of this version. In this repository "freeze frame" also names the SB360 frame, and X2 says the variant "serves freeze frames and tracking", so the owner decides. The reason for the proposal: every StatsBomb shot event carries its own `shot.freeze_frame`, so no StatsBomb shot is unserved without SB360; an SB360 frame is limited to the camera's view and would need a visibility rule (the cone and the keeper observed, ADR-055/062) for no shot that the event freeze frame does not already serve.
- `shot_scenes_from_frames(actions, frames)`: from tracking frames. The frame rule: the LAST frame at or before the shot's time (ADR-135 action time), within the linking tolerance before it. A frame after the shot's time is never read. The selection is a backward as-of join in `silly_kicks/xg/_scene.py`, not the nearest-frame link of `link_actions_to_frames` (which can return a frame up to 0.2 s after the contact). A shot with no such frame has no scene.

Ball position: every feature of both variants takes the ball position from the EVENT (`start_x`, `start_y`). The
frame's ball row is never read. So the fit path (the StatsBomb event location) and the serve path use the same
source, and a struck ball cannot move the features.

Coordinates (XG-SPEC-10): the features are computed in goal-relative coordinates of the attacked goal
(`to_goal_relative_x`, `to_goal_relative_y`, ADR-051), from actions in the SPADL action-LTR frame (ADR-028) and
from frames through the one goal map (`resolve_defended_goals`, ADR-055).

Geometric variant (events only):

- distance from the shot to the goal centre;
- the angle that the goal mouth subtends;
- their product (measured in section 4);
- header or not (`bodypart_id`);
- shot type: open play or free kick (`type_id`).

Penalty (author; Q2): a penalty gets the penalty conversion rate of the fit data, stored as a declared constant of the artifact. It is not a model input.

Shot-context variant: the geometric features and, from the shot scene:

- the keeper: distance from the goal line, and distance from the line between the ball and the goal centre;
- the open-goal fraction: the share of the goal mouth that no defender covers, seen from the ball (`_open_goal_fraction`, moved to `silly_kicks/_shot_geometry.py`; `tracking/_xshot_occurrence.py` imports it from there; `docs/PRIVATE_CONSUMERS.md` records the move);
- defenders inside the shot cone (count);
- the distance to the nearest defender;
- (author) no velocity feature: a StatsBomb freeze frame has no velocity, so the variant is position-only by construction and the velocity regimes of ADR-054/063 do not apply.

Detection (SPEC-A-16): the O40-O46 rule of this cycle. An undetected player reads as absent and is counted in
`xg_n_masked_positions`. A detection-aware provider whose flag is entirely null is refused
(`assert_detection_aware_visibility`). A shot whose keeper is not detected has no usable scene.

### 5.3 Model form

- Geometric: logistic regression, pure-numpy serve, parameters in JSON (author).
- Shot-context: logistic regression with the context features, or a gradient-boosted model (XGBoost, as xShot and xCross). The choice rule is the AUTHOR's proposal, not an existing repository rule (SPEC-A-06, XG-SPEC-05; Q3): the library builds the simpler form unless the boosted form is better on nested-CV log-loss by more than the fold-to-fold spread.
- Both variants must pass the checks of section 7: ADR-131 `skill_gates`, and the reproduction tripwire and the per-shot label band kept from ADR-126 as the evidence of repeatability (nothing ships, X6).
- Both variants are fit as parameters-only, pickle-free artifacts with `SHA256SUMS`, a feature contract and the chirality check (ADR-011/016/040/044/050), and `load()` fails closed. None ships (X6): each artifact stays in its private campaign bucket.

### 5.4 Fit data (SPEC-A-02, SPEC-A-08, XG-SPEC-01, XG-SPEC-02)

- Source: StatsBomb open data at the pinned revision of the `sb_open` dataset (`scripts/hf_jobs/datasets.toml`; 80 competitions, 3,961 matches in the lock), read through `scripts/_sb_open_data.py`.
- Population (author; Q9): the men's senior competitions of the snapshot. Women's competitions are left out because every serve population of this repository's tracking corpus is men's football. The trainer reports skill per competition group (men's recent, men's historic, women's), so the owner sees what the rule costs or gains. The list of competition ids is a committed constant of the trainer and joins its stage token.
- Held out of the fit (author; Q10): the World Cup 2022 (competition 43, season 106; 64 matches), by its competition and season, a committed constant of the trainer. It is the xT-GK authorising cohort (Gradient Sports) and the serve-path check of 7.2, and it holds the two ADR-132 probe matches (10502, 10503). Every other `sb_open` match that is a match of `tracking_corpus` is held out too, AT THE TRAINER'S RUN (r5, C XGC-SPEC-17): the trainer reads, as its second dataset, each `tracking_corpus` unit's `_home/<stem>.json`, which gains the match date and the two team names at staging; an `sb_open` match with the same date and at least one team name in common (after a committed normalisation) is held out (a conservative rule: a near miss holds out one match too many, never one too few); every `sb_open` match that shares only the date with a unit is listed in the report. The held-out list and the near-date list are reported with the run, by public `sb_open` id. No pin is committed, so commit 1 needs no staged corpus.
- Rows: the geometric fit uses every non-penalty shot of the population (period 5 left out). The shot-context fit uses the shots that have a freeze frame with a keeper.
- Splits are by match. No licensed or owner-tier row enters the fit. The artifact holds model parameters only.

### 5.5 Trainer and the private artifact (SPEC-A-12; X6)

- `scripts/train_xg.py`: an ADR-128 pipeline over `sb_open` with `tracking_corpus` as its second dataset (the hold-out of 5.4): one unit per match for the feature rows, sorted-key reduce, the fit stages, a report. Scaffold: `python -m scripts.hf_jobs scaffold trainer xg`. Registry row, campaign row and W1N1-vs-W2N2 parity test as for every trainer.
- The artifact (both variants, `model.json` and `SHA256SUMS` each, and `metrics.json` with the fit population: `fit_match_ids`, `fit_competitions`, the held-out lists) stays in the run's private campaign bucket. A run that uses it declares it as a campaign artifact (`read_campaign_artifact`, O38, by run key, path and sha256). The research memo of section 7 and the provenance of each xT-GK output record the artifact's checksums and the run key. No adoption, no bundled weights, no weights gates, no Hub repository.
- Sequence inside the parent's plan, no extra commit: the trainer is code of commit 1; step 3b measures it on one shard (the cohort and the four xT-GK pipelines measure on that run's model); in step 8 (the research re-runs, on a clean checkout of commit 2) the trainer runs first, then the cohort, the four xT-GK pipelines and `validate_xg`, each reading the trainer run's artifact as a declared campaign input.

### 5.6 xT-GK on the library xG (SPEC-A-10, SPEC-A-11, XG-SPEC-08)

- New pipeline `scripts/build_xtgk_cohort.py` over `tracking_corpus`, one provider by parameter. It gives the columns the four scripts read, under the names they read them:
  - the SPADL actions with `possession_id`, `is_gk_distribution` and the resolved geometry (`xt_gk_origin_x/_y`, `xt_gk_dest_x/_y` and their `_source` columns): the O58 builder of W6 Task 6.10 (`scripts/_retention_cohort.py`);
  - `pressure_on_actor__bekkers_pi` (the pinned measure, `_PRESSURE_COLUMN`). The retention trainer's `pressure` (the name of Task 6.10) is the same values under the trainer's name; the builder is the one source of both. No `pressure_on_actor__andrienko_oval`: no script reads it;
  - `frame_present`;
  - `player_key`: the resolved keeper identity of the library (`resolve_keeper_identities`);
  - `xg`, `xg_source`, `xg_n_masked_positions` from `add_xg`, with one variant per run (parameter).
- The four entry points become pipelines that read ONE cohort run through its declared campaign inputs (`declared_run_files`).
- A shot with no xG in the reward (SPEC-A-19, XG-SPEC-11; Q11). Today `silly_kicks/xtgk/_xg_reward.xg_scoring_prob` counts every shot of a cell in the denominator and leaves a NaN xG out of the sum, so such a shot enters `E[xG | shot]` as xG 0, silently. The lakehouse xG had no NaN, so no committed number shows it. Under `shot_context` a shot with no scene has a NaN xG, and the share depends on the provider and the zone. Proposed rule (author; it changes a library output for NaN input, so it is the owner's):
  - `xg_scoring_prob` leaves a shot with a NaN xG out of BOTH the count and the sum: the reward is `E[xG | shot with an xG]`. A cell whose shots all lack an xG keeps the value an empty cell has today.
  - The cohort builder reports, per provider and variant, the number of shots and the number without an xG. Each of the four scripts writes both counts into its provenance block.
  - The owner ruled this rule (Q11). The xT-GK acceptance runs use the `geometric` variant, which scores every shot as the lakehouse xG did (plan W9); the shot-context variant is measured in section 7.
- `resolve_retention_model` moves out of `scripts/_loader_databricks.py` into `scripts/_retention_cohort.py` (it has no Databricks code). After that no module of the four imports `_loader_databricks`.
- Output changes of the four scripts. Each is an open decision for the owner (Q4), because a committed output changes:
  1. The reward provenance report (`ood_rate`, `xg_ci_mean_width`, `xg_source: fct_shot_xg.xg`) becomes the xG model's provenance: variant, artifact checksum, fit data revision, the share of shots per `xg_source`, and the count of shots with no xG.
  2. `ood_rate_by_source` leaves the output of `validate_xtgk_possession_value`: the library xG has no OOD flag. The library function of that name stays (public API; only the script's output key leaves).
  3. The `authorising` flag of a cohort rested on the lakehouse certification (`ood_flag = False`). Proposed rule (author): a cohort is authorising when the library xG passed its provider bar of section 7 on that provider. Until the owner sets that bar, the flag is reported as "not judged".
  4. The stored v1 `xt_gk` baseline leaves `validate_xtgk_v2` and `xtgk_v2_keeper_discrimination` (v1 is retired, ADR-121). `lift` in `validate_xtgk_v2` was `v2_auc - max(raw_auc, dest_auc, v1_auc)`; it becomes `v2_auc - max(raw_auc, dest_auc)`. That is a change of the headline's definition, not only of a key.
  5. `player_key` is the library's resolved keeper identity.
- The committed xT-GK research outputs (`docs/research/xtgk_possession_value/gate.json`, `docs/research/xtgk_v2_construct_validity/`) stay in the tree unchanged in this cycle. The new runs are checks whose outputs go to the owner (the N10a rule): their outputs go to the owner with the cause of each difference (another xG, the changes above). The owner decides in the xT-GK cycle whether a committed output or the ADR-036 verdict is replaced. No new xT-GK verdict enters the tree by this spec.
- Each golden of these four comes from the entry point's current main through its `--cohort-cache` path on a toy cohort, as for every moved entry point. A changed output key is a ledger row.
- The cohort reads the xG model as a declared campaign artifact (the trainer run of step 8) and records its checksums in each output's provenance (X6).

### 5.7 Other consumers and texts (SPEC-A-03, SPEC-A-04, XG-SPEC-07)

- The `xg_column` parameters stay. Their docstrings name `add_xg` as the library's source.
- The two bundled models fit on StatsBomb's xG keep it (non-goal; Q8). Their docstrings and model cards state which xG each was fit on, and that another xG as `xg_column` gives their outputs under another xG distribution.
- Every text that says the library ships no xG model changes. Each changed text says what X6 makes true: the library ships the xG logic (`silly_kicks.xg`) and no fitted weights, and a caller builds a fit with `scripts/train_xg.py` or passes its own xG column (XGC-SPEC-22). The inventory (a repository grep of the working tree on 2026-11-23; four line numbers differ at `6eee84ce`):
  - Raise texts: `corners/_effectiveness.py:50`; `shot_stopping/_compute.py:65` ("ships no xG/PSxG model" becomes "ships no PSxG model"); `tracking/defensive_credit/_sizing.py:21`; `xtgk/_xg_reward.py:34`.
  - Docstrings and comments: `match_outcome/_compute.py:41`; `shot_stopping/__init__.py:4`; `territory/_config.py:100`; `tracking/_run_features.py:59`, `:289`; `xtgk/_markov.py:88`; `corners/_effectiveness.py:8`, `:37`; `scripts/validate_corners.py:211`; `scripts/validate_xtgk_possession_value.py:70`; `scripts/_raw_build.py:202`; `scripts/_sb_battery.py:122`.
  - The inventory is a floor. The test below finds a text that the list missed (it found `corners/_effectiveness.py:8`, XG-SPEC-07 residual).
  - The three comments that cite ADR-110 for the old rule (`corners/_effectiveness.py:37`, `scripts/validate_corners.py:211`, `scripts/_raw_build.py:202`) cite ADR-136 instead.
- Hyrum: an error text is observable; the CHANGELOG names each changed raise text.
- A test asserts that no text under `silly_kicks/` says the library ships no xG model.

### 5.8 Documents

- ADR-136 "The library ships open xG logic, not fitted weights". It records: ADR-036's "deliberately does not ship" is amended for the logic (scene, features, model class, enricher, trainer); no fitted weights ship, and why (the StatsBomb terms, X6); ADR-085's port pattern stays and gains a library source for xG that the caller fits (PSxG stays injected); ADR-110 is cited, not amended.
- `AGENTS.md` (one architecture line; the file is at its size ceiling, so the line replaces text of equal size), `docs/context/event-metrics.md`, `feature_glossary`, `metric_contracts`, `NOTICE` (the published methods the features follow, and the StatsBomb open-data attribution: the data source stated as StatsBomb, with the logo statement that clause 1.4 of the user agreement asks for on published analysis), the C4 model, `CHANGELOG.md`, `docs/PRIVATE_CONSUMERS.md`.

## 6. Tests (TDD, each watched failing first)

- Scene: a frame after the shot's time is never read (a planted later frame with moved players changes nothing); the same scene as a StatsBomb freeze frame and as tracking frames gives the same features; the frame's ball row is not read (a moved ball row changes nothing); an undetected keeper gives no scene; the masked count.
- Features: known geometry values; mirror invariance (a scene and its point reflection give the same xG); both sides of each band.
- Model: save and load round trip; a tampered artifact is refused; the feature contract; penalties get the constant in every period.
- `add_xg`: one variant per call (a shot with no scene is NaN under `shot_context`, never geometric); an existing `xg` column is refused; purity (`PURITY_ENTRIES`, a variant per branch: no frames, frames, scenes); NaN ids; id dtype invariance; metric contract; glossary coverage.
- Gates scoped to `tracking.__all__` (SPEC-A-05): the liveness gate (`tests/tracking/test_aggregator_column_liveness.py`) and the call-convention registry (`tests/tracking/test_call_convention_registry.py`) derive their population from `tracking.__all__` only. They widen it to `tracking.__all__` and `xg.__all__`, with their meta-assertions, so `add_xg` registers in both. A fixture precondition test goes with the liveness entry.
- Non-vacuity: a defender moved into the shot cone lowers the xG; a keeper moved off the line changes it.
- Texts: no "ships no xG model" under `silly_kicks/`.
- Trainer: the compute-contract gate, parity, a toy corpus from a committed generator; the run-time hold-out of 5.4 (a planted `sb_open` match with a tracking unit's date and one team name is held out; a same-date match with no team in common is listed, not held out).
- xT-GK: the cohort builder's columns and dtypes; the four golden tests (marker `golden`, the pinned CI job).
- The reward (Q11): a shot with a NaN xG does not lower `E[xG | shot]` of its cell (it fails today: the cell's value falls); a cell with one scored and one unscored shot has the scored shot's xG; the cohort builder's two counts.

## 7. Validation (the measured evidence of the logic)

`scripts/validate_xg.py`, a pipeline, with a committed memo under `docs/research/xg_model/`.

Model gates, for both variants (SPEC-A-06, XG-SPEC-05, XG-SPEC-06):

- ADR-131 `skill_gates` (the one implementation in `tracking/_artifact_integrity.py`): the seven gates against the reference forecast (the base rate of the fit population), on held-out matches.
- ADR-126 trained-artifact integrity is a gate before weights SHIP; none ship (X6). Its parts are kept as the evidence of repeatability (XG-SPEC-06, SPEC-A-21):
  - family names: `xg_geometric` and `xg_shot_context`;
  - the reproduction tripwire applies as written: a fresh extraction and fit reproduces `n_rows` and `n_positive` exactly and the headline within the relative delta;
  - the existing plausibility band (`tol * n_events * horizon * fps / n_rows`) is derived for frame-level occurrence labels. A per-shot goal label has no horizon and no frame rate, so that band says nothing here. The band for a per-shot label (author; part of Q5): `n_positive` equals the number of goals among the fit shots, counted from the raw events by a second, independent count (exact; it catches a label that takes in own goals, penalties or shoot-out shots), and the positive rate lies in [0.05, 0.15] (measured 0.0932 on the probe data of section 4). `validate_xg` implements this band and the reproduction tripwire itself (plan W9 Task 9.11); `validate_trained_artifact_integrity.py` and its frame-level band are unchanged.

Evidence:

1. Skill and calibration on held-out matches of the open data, for both variants, against the base rate, and against StatsBomb's own xG as a reference (never as a target). Reported per competition group.
2. Out-of-sample checks on tracking providers (SPEC-A-02, SPEC-A-09). For every provider of `tracking_corpus` that an xT-GK run serves (Gradient Sports, SkillCorner, IDSSE): skill and calibration against the goals, with the shot counts, and the share of shots the shot-context variant cannot score.
   - IDSSE: also against the DFL xG.
   - World Cup 2022: the library xG from Gradient Sports tracking frames against the library xG from the StatsBomb freeze frames of the same shots, and against StatsBomb's xG. With the World Cup held out of the fit (Q10) this is an out-of-sample transfer check and a check that the serve path equals the fit path. If the owner keeps the World Cup in the fit, it is a serve-path check only and the memo says so.
3. Construct validity (`docs/howto/construct-validity.md`; SPEC-A-15): responsiveness applies (the xG falls with distance and rises with the goal-mouth angle on real shots; a defender in the cone lowers it); predictive transfer applies (items 1 and 2); discrimination between subjects does not apply, because the xG is a per-shot probability, not a subject's skill. The memo states what the number does not measure.

Acceptance (author; the owner sets the bars, Q5):

- both variants: every ADR-131 gate passes on the held-out open data, and the reproduction tripwire and the per-shot band pass;
- shot-context: better than the geometric variant on nested-CV log-loss by more than the fold spread; if it is not, the owner decides whether it is used;
- tracking providers: reported with sample sizes; a bar only where the owner sets one (it also decides `authorising`, 5.6).

## 8. Open decisions for the owner

| Id | Question | Recommendation |
|---|---|---|
| Q1 | Package home: `silly_kicks/xg/` or `silly_kicks/tracking/`? | `silly_kicks/xg/`: the geometric variant has no frame input. Cost: two tracking-scoped gates widen their population (section 6). |
| Q2 | Penalties: a declared constant from the fit data, or a model input? | The constant: a penalty has one geometry, so a model learns nothing more. |
| Q3 | Shot-context form: fixed now, or by the author's rule of 5.3 (simpler unless better by more than the fold spread)? | The rule: the choice follows the measurement, and both forms must pass the same repository gates. |
| Q4 | The five output changes of the xT-GK scripts in 5.6, the `authorising` rule included? | Approve all five: each removed item has no repeatable source, and v1 is retired. |
| Q5 | Acceptance bars of section 7, the per-shot integrity band included (goals counted twice and equal; positive rate in [0.05, 0.15])? | The bars as written: the repository's gates for both variants; tracking providers reported, with a bar only where you set one. |
| Q6 | Hub repository for the model (name, public or private first)? | Moot by X6: no weights are published. |
| Q7 | One variant per call (a shot with no scene is NaN), or a per-shot fallback to the geometric value with a provenance column? | One variant per call: a metric input never mixes two xG definitions; the caller sees the count and chooses. |
| Q8 | The two bundled models fit on StatsBomb's xG (match-outcome ρ, win-probability `base_strength`): keep, or re-fit on the library xG? | Keep in this cycle and state it in their docstrings and cards. Decide a re-fit after section 7 shows how the two xG differ on the open data. |
| Q9 | Fit population: men's senior competitions only, or every competition of the snapshot? | Men's only: every serve population here is men's football; the trainer reports the other groups. |
| Q10 | Hold the World Cup 2022 (and any other match of the tracking corpus) out of the fit? | Hold out: the xG on the xT-GK authorising cohort and on the ADR-132 probe matches is then out of sample; 64 of 3,961 matches is a small loss. |
| Q11 | A shot with no xG in the xT-GK reward: leave it out of both the count and the sum in `xg_scoring_prob` (a library change for NaN input), or refuse a cohort that holds such a shot? | Leave it out of both, with the two counts reported: today it enters as xG 0 without a word, which is the silent-null defect class; no committed number changes, because the lakehouse xG had no NaN. |
| Q12 | SB360 frames as a third input of the shot-context variant in this version? | No: every StatsBomb shot has its own event freeze frame, complete around the shot; an SB360 frame is limited to the camera's view and adds a visibility rule for no shot that is unserved today. |

## 9. Risks

- The release grows. The model needs its spec and plan reviews (two reviewers each) and its validation before commit 3 of the cycle.
- The shot-context variant can fail its bar. Then the owner decides what serves xT-GK (XG-SPEC-09); this spec does not pre-decide it.
- The World Cup join between Gradient Sports shots and StatsBomb shots needs a matching rule (team, period, time window). Unmatched shots are counted and reported, never dropped silently.
- The StatsBomb open-data licence: its terms are read and recorded in the ledger (2026-11-23), and the owner ruled X6 on them: no fitted weights are published. Published research numbers credit StatsBomb as the terms ask (NOTICE and each memo). The five models already shipped carry the same question; that is a separate decision of the owner.
- The merge of main after commit 1 (the tracking-batch cycle lands first, owner ruling 2026-11-23) changes the frame linker. The backward frame selection of 5.2 lives in `silly_kicks/xg/`, so it does not depend on that rewrite.
