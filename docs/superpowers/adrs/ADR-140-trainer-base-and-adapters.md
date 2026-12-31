# ADR-140: The stage contract is the trainer base; each trainer declares an ADAPTER

| Field | Value |
|---|---|
| **Date** | 2026-12-06 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner rulings 9, 10, 11 and 12 of 2026-12-06); Supervisor C; reviewers A and B |
| **Amended by** | ADR-146 (2026-12-17): `gk_retention` is no longer blocked. Its `cohort` stage reads the staged actions and frames, one unit for each match |

## Context

The HF job modules held per-model code. `registry.py` held 9 `TrainerSpec` entries and 1 blocked entry (216 lines);
`headtohead.py` held 9 scorers, the public and owner evals, one synthetic branch per model and 5 tables (418 lines);
`adopt.py` held 9 loader strings and the integrity families (12 lines); `campaign.py` and `manifest.py` each held one
branch for one model. A new model touched 8 places, and 3 of them were HF job modules.

The training layer imported private library names: 69 names in 82 (file, name) pairs in the trainers and their family
modules. Under all of `scripts/`, 235 import pairs and 47 private paths in string literals read private names, and
nothing stopped a new one.

A plan review measured what the trainers share. Of the 26 names that 2 or more trainers define (1,173 lines), 9 are
identical (40 lines), 4 are near-identical (53 lines) and 13 differ (1,080 lines). So a new base layer would wrap code
that is not shared.

`gk_retention` had no `PIPELINE`: a 93-line CLI loaded its cohort from Databricks and fitted with multi-threaded BLAS.

## Decision

The ADR-128 stage contract (`scripts/_stages.py`) with its family modules (`scripts/_two_arm_trainer.py`,
`scripts/_open_data_stages.py`) is the trainer base. Each trainer keeps its `PIPELINE` and its stage code, and declares
one module-level `ADAPTER`, which the HF job modules read through functions.

- **The adapter.** `TrainerAdapter` (`scripts/hf_jobs/registry.py`) has 11 fields: `spec` (the `TrainerSpec`),
  `scorer`, `synthetic_bundle`, `public_eval`, `owner_eval`, `rows_eval`, `feature_set_eval`, `model_class` (a public
  `module:Class` path), `integrity_family`, `campaign_params` and `card_rows`. A model with no mirror card declares
  `card_rows=None`, and `manifest.table_rows` refuses it; no model reads another model's rows.
- **The discovery rule.** The registry lists the model names from the file names `scripts/train_*.py`, with no import
  and no list in a file. It imports a trainer only when a caller asks for that model.
- **One access path, no views (ruling 11.2).** `registry.trainer_names`, `spec_for`, `get`,
  `trainer_specs(blocked=...)`, `adapter_for`, `adapters` and `adapter_field`; `headtohead.scorer_for`;
  `adopt.loader_for` and `integrity_family`. The HF job modules hold no per-model code and no list of models.
- **Where shared code lives.** Code for one model lives in its trainer. Code for one family lives in the family module
  (the two-arm owner eval and `extract_counters` in `_two_arm_trainer.py`). Code that names no model stays in
  `headtohead.py` as the shared scoring code. A helper that two trainers share goes to `scripts/_driver_sources.py`
  (`home_map_or_none`).
- **Public training ports.** The training layer imports no private library name. 3a adds 28 public names, among them
  `prepare_ghost_outfield_training_data`, `prepare_receiver_training_data` (the trainer's extraction, moved into the
  library), `RECEIVER_FEATURE_COLUMNS`, `silly_kicks.calibration_metrics` (the renamed `_calibration_metrics`, no
  alias) and `silly_kicks.tracking.DETECTION_AWARE_PROVIDERS` (ADR-069).
- **The guard.** `tests/scripts/test_no_private_library_import.py` (marker `repo_guard`) reads every `scripts/**/*.py`.
  A private `silly_kicks` import, or a private `silly_kicks` path in a string literal that is not a docstring, fails
  unless its (file, name) pair is declared. The declared set must equal the found set in both directions: 268 pairs in
  59 files, with a ceiling equal to its size, so the list can only shrink.
- **`gk_retention` on the stage contract.** Its `PIPELINE` runs `cohort`, `cv` and `fit`. The `cohort` stage reads
  its cohort as a staged dataset (`--dataset`, the dataset's `cohort.parquet`, through
  `_driver_sources.read_dataset_parquet`), the path that every other trainer uses, so it is a compliant member of the
  contract with no gate exemption (owner ruling 12). Its workers run under `scripts/_thread_pin.DETERMINISTIC_VARS`,
  so it trains with one thread per numeric library (ruling 11.1). It stays blocked (`databricks_blocked=True`) until
  its real cohort is staged (cycle 3b), and `campaign.instances` refuses a blocked job by name before any launch.
- **The scaffolder** writes a trainer with its `PIPELINE` and its `ADAPTER` and edits no HF job module. Its `driver`
  kind still writes a `DriverSpec` into `registry.DRIVERS`; drivers are not models.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. A new base layer that each trainer subclasses (Form A) | One shape for every trainer | It wraps code that is not shared (40 identical lines of 1,173); every stage moves, so the no-flip proof grows | The owner chose Form B (ruling 9) |
| B. Read-only views over the adapters (`REGISTRY`, `BLOCKED`, `SCORERS`, `LOADERS`, `INTEGRITY_FAMILIES`) | No reader changes | Two access paths to one fact; more lines in the HF group | Ruling 11.2: one access path |
| C. A list of models in `registry.py` | The population is explicit | A new model edits an HF job module | The discovery rule keeps the HF job modules model-free |
| D. The stage contract as the base, an `ADAPTER` per trainer, functions only (Form B) | No stage code moves; the HF job modules name no model; a new model touches 5 places | A spec read imports the trainer | — |

## Consequences

### Positive

- A new model that ships touches 5 places: its trainer (`PIPELINE` and `ADAPTER`), its parity test, its toy input, its
  campaign job and its artifact entry. `tests/scripts/hf_jobs/test_plug_and_play.py` holds this bar: no HF job module
  names a model, every trainer declares all 11 fields, and a scaffolded trainer plugs in with no HF job module edit.
- The stage-contract records of the 9 trainers that had a `PIPELINE` are equal to the tree before 3a, and
  `tests/scripts/hf_jobs/test_hf_per_model_characterization.py` pins what the HF job modules give for each model.
- A new private import under `scripts/` fails the guard.

### Negative

- A spec read imports its trainer: about 1,830 modules (the library, scipy, scikit-learn, xgboost and kloppy) for 8
  trainers, about 635 for the 2 ghost trainers. `import scripts.hf_jobs.registry` alone imports no trainer.
- The 268 declared pairs are debt. They leave only by a change that switches the import.
- `gk_retention`'s fitted numbers differ from the old multi-threaded CLI by at most 4.11e-15 (8 of 9 numbers). The
  no-flip compare keeps no tolerance, so its old side was re-run under the same thread pin.

### Neutral

- `gk_retention`'s `cohort` token reads the contract's dataset identity, not a declared cohort sha256. For a local
  dataset with no lock record that is a digest of the file listing: each file's name and size and, for a file of up to
  1 MiB (`_CONTENT_DIGEST_MAX_BYTES`), its content digest; a larger file enters by name and size. A locked dataset is
  identified by its revision.
- `adapter_field(name, field)` returns `None` for a job name that is no trainer (a driver in a campaign).
- `feature_set_eval=False` and `integrity_family=False` read as `None` through `adapter_field`.

## Related

- **ADRs:** ADR-128 (the stage contract; amended), ADR-069 (the public `DETECTION_AWARE_PROVIDERS`; amended),
  ADR-050 and ADR-040 (the pandas-major-invariant probe hash; amended), ADR-126 (the integrity verdict), ADR-132.
- **Tests:** `tests/scripts/hf_jobs/test_plug_and_play.py`, `tests/scripts/hf_jobs/test_hf_per_model_characterization.py`,
  `tests/scripts/test_no_private_library_import.py`, `tests/scripts/test_compute_contract.py`,
  `tests/test_cycle3a_public_surface.py`.
- **Howto:** `docs/howto/compute-pipelines.md` ("Scaffold and register").

## Amendment (2026-12-26): a trainer names its time sources

`TrainerAdapter` has a twelfth field, `time_sources`: the marks of `time_source` whose actions the trainer learns
from, or `None` for a corpus with no mark. It has no default, so a new trainer must name them. An action with another
mark has no time for the fit and for the owner evaluation (`scripts/_time_sources.py`), and the one rule for an action
with no time then holds (ADR-141, the amendment of the same day). A SkillCorner or DFL table with no `time_source` is
refused. `metrics.json` holds the sources, the actions by mark and the rows left out by cause.

## Amendment (2026-12-30): the rows of a fit come from the library

The code that makes the rows of a fit is model code, so it stands in the library, beside the model that reads them. A
trainer keeps the stages, the stores and the files. New public functions: `corners.prepare_corner_routine_training_data`,
`corners.corner_places_and_runs`, `corners.corner_term_matrix`, `xtgk.gk_retention_cohort`,
`xtgk.prepare_gk_retention_training_data`, `xg.prepare_xg_training_data` and `tracking.subsample_frames`.
`PASS_COMPLETION_TRAINING` and `XSUCCESS_TRAINING` have the field `training_rows`, and `fit` reads the same filter.

- **A function that leaves out a row for a missing value has `return_left_out=False`.** With `True` it also gives the
  counts by cause. No library function knows a stage, a store or a shard.
- **What stays in a script:** the columns and the form of a stored file (`train_win_probability.py`,
  `train_match_outcome_dependence.py`), and the choice of the marks of `time_source` (`scripts/_time_sources.py`).
- **The two arms and the two ghosts share their code:** `tracking/_two_arm_model.py`, `_two_arm_objective.py` and
  `_model_files.py`. The study stage of xShot and xCross is one function in `scripts/_two_arm_trainer.py`.
- **A match with no home team in `home_teams.json` is left out**, and the run records it. The first team of the frames is
  no answer: it turns the sign of the score difference where the away team comes first. `home_team` replaces
  `home_map_or_none` in `scripts/_driver_sources.py`.
