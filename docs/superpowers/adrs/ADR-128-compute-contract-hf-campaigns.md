# ADR-128: Compute contract (stage/unit pipelines) + HF Jobs campaigns

| Field | Value |
|---|---|
| **Date** | 2026-10-18 |
| **Status** | Accepted (renumbered from ADR-127 on 2026-10-18: TF-46 took ADR-127 on `main` @ `cd2ebcb`; re-confirmed next-free at the commit gate). Cycle 1 outcome recorded 2026-10-21: the campaign's artifacts are cut by owner ruling (see "Cycle 1 outcome") |
| **Deciders** | Karsten Nielsen (owner rulings 2026-10-18); reviewers A and B (spec r2, plan r3) |

## Context

The 4.138.0 re-fit campaign did not run on committed code. Two uncommitted scratchpad scripts launched
every variant as ONE serial HF job, because the committed ADR-123 map/reduce DAG had real-HF defects (an
xshot/xcross study list parsed from `--prep-only` stdout came back empty for a single-candidate run;
`--arms` was not threaded; the xcross probe read the `hf download` `.cache/` dotdir as a game). Each job used
one of eight `cpu-upgrade` vCPUs and took 5-9 hours (`xshot_occurrence` sc_extended 326-482 min, `ghost_gk`
`full` 424 min, `ghost_gk` 4 variants > 480 min before a resume). The in-job environment floated
(`uv pip install -e '.[train]'` resolved at job time: `uv.lock` pinned scikit-learn 1.9.0, the `full`
artifact was fit under 1.9.1), the `hf` CLI changed under the harness (1.7 -> 2.2), adoption was manual
across four files (the first artifact commit broke 12 contract tests), and no ledger recorded what ran.

The owner set three goals: determinism (the next re-fit rediscovers nothing), fan-out (a job over one hour
runs as many short jobs; per-second billing keeps the cost), and born-ready (new trainers and corpus
drivers start on the contract). All jobs run on `cpu-upgrade` only. Spec:
`docs/superpowers/specs/2026-10-18-compute-contract-hf-campaigns-design.md` (r2); plan:
`docs/superpowers/plans/2026-10-18-compute-contract-hf-campaigns-plan.md` (r3).

## Decision

Every heavy pipeline (trainer or corpus walker) declares `PIPELINE` on ONE stage/unit contract
(`scripts/_stages.py`): a static DAG of stages, each a set of keyed single-threaded units plus a reduce that
reads results in sorted key order. One executor runs W memory-capped workers per job x N `cpu-upgrade` jobs,
and every output is byte-identical for every (W, N); a committed campaign file drives a stateless controller
on the typed `huggingface_hub` API from preflight to adoption and publish.

### The contract (spec 5.1-5.3)

- `Pipeline` / `Stage` / `ItemStage` (`ItemStage` runs one corpus item through `_driver.for_each`, ADR-052).
  Units are keyed (`int_key` zero-padded; keys never start with `_`), pure, single-threaded (INV-2) and
  persisted atomically with a checksum sidecar. A reduce combines `{key: result}` in `reduce_order` (default
  sorted keys). The uniform CLI (`--plan`, `--stages S --shard I/N`, `--shard-keys`, `--run-all --out`,
  `--workers`, `--inner-workers`) replaces every per-trainer phase flag (`--shard-index`, `--fold`, `--study`,
  `--study-list`, `--list-studies`, `--assemble`, `--prep-only`, `--build-cache`).
- Tokens: a stage generation = a digest of its declared inputs -- pipeline, stage, code identity, params,
  `declare(params)`, upstream tokens, and (for `uses_dataset`) the dataset identity (an optional second
  dataset parameter left unset has none). Code identity = the run
  commit; `cross_commit_version` opts an extraction stage into resume across commits (P9); a dirty tree uses
  `dirty-<git tree hash>`. Every reduced stage writes `_summary.json` and `_inputs.json` (its token inputs:
  the job's record of what it read).
- Executor refinement over a process pool: the four determinism mechanisms of `_stages.py` (keyed units,
  sorted-key reduce, `ordered_values` as the ONLY combination of inner-pool results, fixed thread pins), a
  memory cap per worker, the failure rule (`max_failures`, `abort_first_k`), and LPT partitioning of units
  over N jobs from profiled costs. An `inner_parallel` stage owns an `InnerPool` (`map_keyed`) for folds
  inside one unit (HPO stays faithful: fold-parallel inside each seeded-TPE trial, ruling 4).
- Resilience: every stage resumes; a kill loses at most the units in flight; a checksum-failed unit is
  redone (`_driver.write_shard` sidecars, P13); a campaign resumes from the store.
- The per-worker memory cap bounds RSS, the quantity the planner sizes it from (peak RSS x 1.3). On the
  DGX that is the cgroup `MemoryMax`. An HF container has no systemd, and `RLIMIT_AS` caps address space,
  not RSS: on real HF (Cycle 1, 2026-10-20) every planned job failed with `MemoryError` at 1.4-1.7 GB RSS
  under a 2.51 GB `RLIMIT_AS` (a probe measured `VmPeak` 1.80 GB against `VmHWM` 0.53 GB for numpy +
  pyarrow). So the executor runs the `rss` backend there (`_mem_cap.detect_backend(watched=True)`): each
  poll it reads the largest single RSS in every worker's process tree from `/proc` (the cap is per
  process, as the planner measures a unit's own peak) and kills a worker over its cap. The DGX launcher
  is unchanged. The cap is each process's FAIR SHARE of the usable RAM (usable / W; usable / (inner + 1)
  for an inner-parallel unit), never below 1.3 x the measured peak: 1.3 x the profile sample's peak
  killed every heavier unsampled unit on real HF (xshot's sportec J03WR9 at 2.21 GB against 2.20 GB;
  ghost_gk's gradientsports 10506/10517 above 8.11 GB). A unit over even its fair share is recorded as
  failed for memory (`_stages.record_memory_failure`; the attempt counts though no ledger was written),
  the job's other units go on, and the controller escalates it to a job of its own: W = 1, cap = the
  usable RAM (`--escalate`). Until it has failed `_stages.UNIT_ATTEMPTS` (2) times such a unit is DEFERRED
  (`deferred_memory_units`): it is no stage failure (the job completes, so it never counts toward the
  ERRORs-in-a-row bound), the stage does not reduce (a tolerant stage would drop it), and only an
  `--escalate` job runs it. A unit that fails there too exceeds one cpu-upgrade box and is reported.
- Worker sizing reads the cgroup, not the host: inside an HF cpu-upgrade container `os.cpu_count()` and
  the CPU affinity were 64 and `/proc/meminfo` showed 503 GB available, while the cgroup allowed 8 CPUs
  (`cpu.max` 800000 100000) and 32 GB (`memory.max`). `_parallel_launch.available_cpus` and
  `available_ram_bytes` read cgroup v2 first.

- Multi-provider stage outputs (real HF, Cycle 1): gradientsports stages int ids (`game_id` int64, frames
  `player_id` Int64 and `team_id` float64), idsse and skillcorner str ids (frames `team_id` a category of
  str). Each unit stores fine; the COMBINED output failed its parquet write in the reduce. Every reduce that
  concatenates unit frames goes through `_stages.combine_frames(ids=...)`: a mixed declared id column stores
  the canonical strings the legacy grouped on (`storable_id_column`), and any other mixed column refuses by
  name (`assert_storable`, also run by `_encode`). The defect reached HF because every toy corpus carried ONE
  id type; the toys now write each provider's measured id dtypes (`_toy_corpora.PROVIDER_ID_KIND`), and
  `datasets.lock.json` records each staged provider's id kind (`provider_id_kinds`), which a test holds the
  toy profile to, so the fixtures cannot drift from the data.

### Pinned environment, launcher, preflight (spec 5.4)

- One image, digest-pinned: `python:3.12.14-bookworm@sha256:dbbe4ceb...` (P1); `uv sync --frozen` from the
  committed `uv.lock` (group `hfjobs`); fixed thread variables (`DETERMINISTIC_VARS`); `env_provenance` in
  every artifact; local verification in `.venv-hfjobs` on the same Python.
- One flavor constant `launch.FLAVOR = "cpu-upgrade"` (INV-4). The typed launcher calls `HfApi.run_job`
  with labels (`campaign`, `run_key`, `job`, `variant`, `stage`, `shard`, `commit`), mounts the run's bucket
  prefix read-write at `/scratch` (the store) and each staged dataset read-only at `/data/<name>` at its
  pinned revision. The `hf` CLI stays a human tool.
- Dataset reads go through the dataset read gate (`scripts/_dataset_reads.py`). Real-HF evidence (Cycle 1,
  2026-10-20 probes on the tc3 mount, 360 files / 15.7 GB, one job alone): whole-file sequential reads were
  clean at 1, 2 and 4 concurrent readers (184 s, 90 s, 65 s), stalled about 183 s per file at 6, and failed
  every large file at 8 with `OSError: [Errno 5] Input/output error` after 180.6 s. Pyarrow reading parquet
  directly on the mount took 126-462 s per file at only 4 readers. Cycle 1's tc3 EIO came from 8 workers
  doing that. So every staged-dataset read is ONE whole-file read under a job-wide counting semaphore over
  every worker process (lock files; the kernel drops a dead holder's lock), parsed from memory
  (`_driver_sources.read_dataset_parquet` / `read_dataset_json`). Parquet bytes in memory and every
  `pandas.read_parquet` call of a script decode from an Arrow-owned copy (`scripts/_parquet_bytes.py`: `read_parquet_file`,
  `_driver.read_shards`): a pyarrow pool thread can release a Python-owned source after the read returned, which
  aborts a finalizing process (rc -6). `tests/scripts/test_parquet_bytes.py` refuses a new in-memory read in
  `scripts/` or `silly_kicks/`, the name `read_parquet` anywhere in `scripts/` outside the helper, and `read_table` in
  four trainer files.
  8 workers at a cap of 4 read all 360 tc3
  files clean in 69 s. Two reads stay metadata reads, each holding a slot: the footer of one shard
  (`read_dataset_schema`) and the footer statistics of every detection-aware shard (`validate_corpus_visibility`,
  whose rare no-statistics fallback reads the whole file). Cycle 1's ghost_gk `validate` read every skillcorner
  footer directly on this mount, one reader per job, and completed for three variants.
  `_driver_sources._first_provider` (a row-group read) runs only for a dataset with no lock record, so never
  in a job. The slot is re-entrant per thread, so a read inside a held slot never waits for a second one.
  A mounted dataset declares
  `read_concurrency` in `datasets.toml` (4 for every mount); `launch.job_env` sets the smallest cap of the
  job's mounts (`SILLY_KICKS_DATASET_READ_CAP`); unset (laptop, DGX, tests) there is no limit. The read-audit
  gate (`tests/scripts/test_dataset_read_audit.py`) runs every pipeline's dataset stages on its toy input and
  refuses a direct read and an undeclared read.
- `download` access (spec R3) fetches exactly the files the job's units will read (`datasets.fetch_patterns`):
  every stage of the job that reads that dataset; the first stage takes the job's shard (a profile job only
  its `_stages.profile_sample`, single-sourced with the executor); done and excluded units fetch nothing. A
  plain `uses_dataset` Stage declares `dataset_files` (`()` when it reads none; `Pipeline.validate` refuses a
  missing declaration); an ItemStage declares through its refs' `files` plus `home_teams.json`.
  `datasets.stage_files` is the one source for the fetch and for the read-audit gate. An LPT partition names
  its keys, so it needs mounted datasets (`campaign.lpt_allowed`).
- Preflight runs six no-spend checks (five until the 2026-11-06 amendment added `check_numba`) and uploads the report the launch gate requires: the commit is pushed
  and green (`check_ref`), the lockfile and the image (`check_lock`), the API contract -- the `run_job`
  signature and the flavor catalog (`check_api`), the staged datasets (`check_datasets`) and every instance's
  `--plan` (`check_plans`, in parallel). Amendment 2026-11-05 (owner): the per-module toy `--run-all` is removed
  from `check_plans` (~15 min per preflight, and CI's parity tests already run every trainer on toy data; a
  local toy run reproduces none of the failures that stopped real HF runs), and each check prints a timed line. The
  driver's `step` reads the instances' `--plan` in parallel too (it read them one after another, minutes per
  step and silent) and prints one timed `[driver] step` line (a FATAL step prints its `FATAL` line instead).

### Campaign files, run keys and the job registry (spec 5.5)

- A committed campaign file (`scripts/hf_jobs/campaigns/*.toml`, INV-7) names jobs, tiers, datasets and
  variants. Run keys are derived (`{campaign}-{commit7}-{job}-{tier}`, `-r<N>` for a fresh replica store,
  P18). The Cycle 1 controller that this section first described (its step loop, the planner and its
  cost-history ledger, the `plan` / `profile` / `summary` commands) is replaced by the minimal driver of the
  2026-11-02 amendment; git history holds the old text.
- The job registry (`scripts/hf_jobs/registry.py`) is the single source of how each trainer runs (its
  `pipeline`, or the one-unit `adapter`) and how it is certified (`certification`, `tier_certification`,
  `cv_metric`): `public` = head-to-head floor + ADR-126 integrity gate; `owner` = CV parity on `cv_metric` +
  integrity gate; `rebaseline` = the identity comparison (P3, P15).

### Artifact manifest, adopt, publish (spec 5.7, INV-9)

- `docs/artifacts/manifest.toml` declares every shipped artifact (19 wheel + 10 Hub, incl. the two TF-46 corners bundles) with its EXPECTATION
  fields: destination, job/variant/tier, certification, dataset + corpus rule, training commit + where it is
  recorded, re-fit event, card, sibling links, declared values. `docs/artifacts/observed.json` holds the
  OBSERVED fields (sha256, metrics summary, env, campaign, adopted_at), written only by `adopt` (P2). The
  manifest replaces the scattered test constants (`_ANCHOR`, `POLICY`, `_C1`...`_C7`, `_TF65_*`, `_ADR126_*`,
  `CARD_SOURCE`, `HUB_REGISTRY`, `WEIGHTS_CLASSIFICATION`); the cross-checks stay.
- Generated card regions (`<!-- generated:<name> -->`) are rendered from the manifest and the bundles; a
  staleness test guards them; `card_bytes` strips the markers so the Hub README bytes do not change (P7).
- `adopt` (never commits): retrieve into a staging dir outside the repo; load in `.venv-hfjobs`; certify;
  check exactly five expectations (training commit = campaign commit, the recorded dataset revision = the
  pin, corpus digest + n = the staging record, shipped tier = the expected tier); bundle the allowlisted
  files (a public bundle is rehydrated with the canonical public ids AFTER its digest is verified); write the
  observed fields; copy `training_commit` from the campaign record into the manifest (the ONE field a tool
  writes there, spec INV-9); re-render card regions; write verdict JSONs; draft the CHANGELOG; run the full
  local gate; stop at the commit gate. ADR-037 guards: a clean tree at the campaign commit; a diff limited to
  an allowlist.
- `publish` (an owner go every time) uses the unchanged ADR-088 `publish_model_with_card`, then verifies
  what the Hub holds (model-only file set, remote `SHA256SUMS` = local, README = `card_bytes(card)`, a
  `from_hub` round-trip). There is no `--sandbox` (amendment 2026-12-18).

### Born-ready governance (spec 5.8)

`tests/scripts/test_compute_contract.py` derives its population (every `train_*.py` and every module that
calls `for_each` or declares an `ItemStage`) and asserts each member declares a valid `PIPELINE`, plans on its
toy input, and registers a W1N1-vs-W2N2 parity test and a job-registry entry -- or sits on
`_LEGACY_UNMIGRATED` with a reason and an approval (a later addition cites a dated owner ruling), or on
`_NOT_A_PIPELINE` with a reason. `python -m scripts.hf_jobs scaffold trainer|driver <name>` writes a module
that passes the gate on day one. The DGX is an executor of the same contract (ruling 11), not a second path.

## R1: mid-study HPO restart (spec 5.3, plan Task 14)

`tests/scripts/test_study_resume_r1.py` measured whether a seeded-TPE study resumed from its sqlite store
after a mid-study kill reaches the same best parameters as an uninterrupted study. It does not. Uninterrupted
(A): `learning_rate 0.09632829061814165, max_depth 3.216968971838151, min_child_weight 9.206955354200199,
n_estimators 114.19157844870183, reg_lambda 1.4561457009902097`. Killed and resumed (B, two runs, equal to
each other): `learning_rate 0.2678866941350096, max_depth 2.232334448672798, min_child_weight
12.421185223120967, n_estimators 104.59808211767093, reg_lambda 3.540362888980227`. So `STUDY_RESUME = False`:
a study unit keeps its store in a unit-local temp dir, and a killed study unit restarts from trial 0 (the
unit is the resume grain; its result is still byte-identical).

## Engineering resolutions P1-P18 (plan r3; reviewers A and B approved)

P1 and P2 correct approved spec TEXT.

| # | Resolution |
|---|---|
| P1 (spec-text correction) | The in-job image is the digest-pinned NON-slim `python:3.12.14-bookworm`: the spec's `-slim` image has no `git`, so the job could neither check out the exact commit nor record provenance. |
| P2 (spec-text correction) | Expectations and observations are two files each: `manifest.toml` (human-written) + `observed.json` (written by `adopt`); `datasets.toml` (declared) + `datasets.lock.json` (written by the staging tool). `tomllib` cannot write TOML, and the split makes INV-9's two field classes physical. The one tool write to `manifest.toml` is INV-9's own: `adopt` copies `training_commit` from the campaign record after verification. |
| P3 | "Byte-identical": same commit = every file; across commits = every payload file, plus `metadata.json` / `metrics.json` after removing `identity.PROVENANCE_KEYS` (`sklearn_version` is not removed); `SHA256SUMS` compares on its payload lines. |
| P4 | Migrated outputs write CORPUS-scoped counters (`n_attempted`, `n_failed`, `n_counters_unrecorded` = 0, `n_excluded`) and `generation` = the extract token. |
| P5 | INV-5 fixes: the receiver takes `--corpus-visibility` / `--corpus-n-matches` from `datasets.toml`; neutral `LoadedMatch` / `resolve_cache_dir` live in `scripts/_driver_sources.py`; the I1 gate covers every launched module. |
| P6 | StatsBomb open data is pinned through `SILLY_KICKS_OPEN_DATA_REVISION` (a no-op when unset). |
| P7 | `card_bytes` strips the generated-region markers. |
| P8 | Two AGENTS.md bullets were shortened (their WHY lives in `docs/context/tracking-features.md`) to fit this ADR's bullet. |
| P9 | Code identity = the run commit; `cross_commit_version` for declared extraction stages; `dirty-<git tree hash>` on a dirty tree. |
| P10 | The registry `ghost_gk` `default` build passes `--variant default`; a `full` build passes `--variant full`. |
| P11 | Non-vacuity for `ghost_gk` permutation importance: >= 2 worker PIDs at W = 2, byte-identical importances at W = 1 and W = 2. |
| P12 | The ADR-052 resilience gate recognises `ItemStage` as `for_each` adoption. |
| P13 | `for_each` gains checksum-verified resume (`<key>.sha256`; a `.checksummed` generation marker). |
| P14 | Profile history is keyed by `(pipeline, stage, declared-params digest)`. |
| P15 | The census certifies by `rebaseline` against the committed 4.120.0 (`dd7ed4f`) census: a numeric difference is an environment delta (adopted) or a code delta (`git log dd7ed4f..<commit>` over the `input_contract()` modules is non-empty), which stops for an owner ruling. |
| P16 | Each migration ran a one-off legacy-equivalence check (pre-migration CLI vs `--run-all`, byte-identical payload SHA-256 on a toy corpus in `.venv-hfjobs`). |
| P17 | Removed: the per-trainer phase flags; receiver `--owner-rows`; census `--list-matches`. The receiver's live-pining inputs became staged-dataset parameters. |
| P18 | `--replica N` gives a fresh store for the INV-1 same-commit re-run. |

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| B. Incremental per-trainer fan-out (fix the ADR-123 DAG trainer by trainer) | Smaller first change | Every trainer keeps its own phase flags and resume rules; the next trainer starts from zero; no single parity gate | Owner ruling 2 (2026-10-18): the rediscovery IS the per-trainer variation |
| C. An external engine (Ray, Dask, a workflow service) | Mature scheduling | A second runtime in every job; no byte-identity guarantee across worker counts; HF Jobs has no native cluster | Owner ruling 2; INV-1 and INV-4 |
| A. One stage/unit contract on HF Jobs (chosen) | One parity gate, one resume rule, one CLI, born-ready by gate | The migration of every pipeline (three cycles) | -- |

## Consequences

### Positive

- A campaign runs from a committed file with zero scratchpad code; each multi-unit stage fans out to meet
  the 60-minute target; any kill resumes without redoing finished units.
- Same commit + same data = byte-identical weights for every (W, N) (CI: W1N1-vs-W2N2 per migrated module).
- Adoption is a command that produces a commit-ready diff; the scattered constants are one manifest.
- A new trainer or driver cannot merge off the contract.

### Negative

- The legacy launch path is gone: `scripts/hf_jobs/launch.py`'s `hf`-CLI phases and every per-trainer phase
  flag are deleted (consumers: none outside the files this change rewrites).
- The owner-tier `pass_completion` pining cross-check runs from `scripts/_pass_completion_pining.py` (DGX
  only), not from `train_pass_completion.py --source pining`. The entry injects the pining source into the
  trainer's `main`. The HF module never imports the pining client, so the I1 gate covers it with no
  exemption (ADR-123 Amendment B).
- Three public trainers (`match_outcome_dependence`, `pass_completion`, `xsuccess`) ride the one-unit
  adapter until Cycle 2; 38 corpus drivers stay on `_LEGACY_UNMIGRATED` until the Cycle 3+ burn-down (TF-46's
  `build_corner_routines` / `validate_corners` first, ruling 10; TF-46 merged to `main` before this gate landed).
- Resume across commits applies only to declared extraction stages (P9); every other stage recomputes after
  a code change.
- A killed HPO study unit restarts from trial 0 (R1).

### Neutral

- The census runs on the contract and certifies by rebaseline (P15).
- `ghost_gk` permutation importance keeps scikit-learn's joblib parallelism (P11).

## Cycle 1 outcome (2026-10-21)

**What ran.** Campaign `cycle1` (`scripts/hf_jobs/campaigns/cycle1.toml`) ran on real HF at the code commit:
21 instances, 145 `cpu-upgrade` jobs, 38.1 job-hours. 20 instances completed their whole DAG. The 21st,
win_probability, completed all 3961 extract units, but its extract reduce never finished: it timed out at the
30-minute floor, then at 4 h in an owner-approved hand-launched copy; a 12 h copy was cancelled when the owner cut
the cycle. The campaign found and fixed, inside the code commit, the defects that the real HF runtime showed
(the dataset read gate, the RSS memory watchdog, cgroup-aware sizing, fair-share caps with memory deferral and
escalation, bounded error resumes, failed-unit retries, and the mixed-id-type combine with realistic toy fixtures).

**Defects still open, measured on real HF.** They move to the campaign-throughput cycle (ADR-129):
- The reduce is quadratic: `_stages.read_result` lists the generation directory once per unit (about 3961 listings
  of about 8000 entries over the bucket mount for win_probability).
- The controller's `live_history` reads every unit ledger record over the bucket API: 1978 s for the 3963 units
  of win_probability (about 0.5 s per record), against 10.9 s for `--plan`.
- The controller advances one stage at a time per instance (the ghost_gk `fit` waited 36 min for `cv`), the planner
  fills every job to the 60-minute target, and instances start in a fixed order. Measured: 4.6 h wall against a
  3.8 h lower bound at `concurrency_cap = 10`; the ghost_gk chain alone is about 3.5 h.
- Results are never reused across commits: the run key contains `commit7`, which defeats `cross_commit_version`.
- A halted stage has no supported resume (the win_probability reduce needed a scratchpad launcher, against INV-7),
  and a job that fails before its first unit (a transient mount `401`) is not resumed.
- Every job installs its environment (`pip install uv` + `uv sync`) before its first unit.

**Acceptance (spec section 7).** Criterion 1 (CI gates) is met. Criteria 2 to 5 are not met by Cycle 1: no
instance was adopted, the same-commit replica and the rebaseline did not run, win_probability did not finish, and
one scratchpad launcher was used.

**Owner ruling (2026-10-21).** The Cycle 1 artifact work is cut: plan Tasks 24–28 (the replica, the rebaseline,
adopt, the sandbox publish and the artifact commit) are superseded by the campaign-throughput cycle. That cycle
fixes the defects above and runs the re-fit with a concurrent replica on the fixed code. No artifact from
`cycle1` is adopted; the shipped weights stay as released in 4.139.0. The code commit merges WITHOUT a version
bump: the published package changes only in three private modules (`tracking/_xcross_attempt_objective.py`,
`_xcross_eval.py`, `_xshot_occurrence_objective.py`, additive per-fold seams with byte-identical outputs) and one
model-card wording, so a PyPI user would get an identical package. The `cycle1` bucket stores stay (no automatic
deletion); the throughput cycle reads their unit ledgers once to seed its cost history.

**Numbering.** The campaign-throughput cycle uses **ADR-129** (claimed here; next free on `origin/main` and every
remote branch on 2026-10-21). By owner ruling (2026-10-21) it is named **Cycle 1b**, so section 11's roadmap keeps
its numbers: Cycle 2 stays the three public trainers on real pipelines, and Cycle 3+ the corpus-driver burn-down.

## Amendment (2026-11-02): the minimal driver replaces the campaign controller

**Context.** The Cycle 1 controller (`campaign.step` / `next_actions` / `planner`) never completed a re-fit end
to end. The open defects above are operational: unbounded crash handling, a planner that fills jobs to a time
target, one stage at a time, and no clean resume past a transient fault. A first rewrite on the
full-utilization branch (PR #296, PR-S204) grew to about 24,000 lines; the owner closed it as abandoned
(2026-11-02). Its code stays on `feat/controller-step-reads` for reference.

**Decision.** A minimal, stateless driver (`scripts/hf_jobs/driver.py`) is the controller, on the ADR-128 engine
as it is on `main` (D1). The package entry (`python -m scripts.hf_jobs campaign ...`) routes to it. The engine
is unchanged in behaviour: `launch`, `executor`, the trainers and the wheel are untouched, and `_stages` changes
only in two docstrings that named the deleted planner and ledger function. `campaign.py` keeps only the model
(`load_campaign`, `instances`, `read_plan`) and the operator commands `preflight` / `status` / `cancel`;
`ledger.py` keeps only `job_record`.

**How it works.**
- **Launch gate.** Every step first calls `preflight.require_preflight`: a passing preflight report for THIS
  commit and THIS campaign-file hash, or refuse. No job is spent on an unpushed, CI-red or edited campaign.
- **One pure decision.** `decide` reads each instance's `--plan` and the live job labels, walks the stages in DAG
  order, and launches the pending units of the first ready, un-reduced stage (the stage barrier). An instance
  whose `--plan` fails is reported and skipped; the others proceed. `launch --dry-run` decides on the same state.
- **Jobs.** Up to `concurrency_cap` jobs in flight and `concurrency_cap` shards per stage. Each job is a full
  `cpu-upgrade` box: 8 unit workers, or one `inner_parallel` unit with `min(8, inner_width)` inner workers. Jobs
  match on the labels main's launcher writes, `(run_key, variant, stage)`; `run_key` encodes the tier, and
  `jobs_for` scopes to one commit, so there is one generation of each stage.
- **Per-unit coverage bound.** `step` writes a per-job manifest (the units a job holds, keyed by its HF job id) at
  launch. A unit that `attempts` terminal RUN jobs of this run covered without completing is SPENT and reported.
  One bound covers a recorded failure, a worker death and a pod crash. A crash charges only the units it held
  that are not yet spent, recorded failures first (a strict stage's abort never ran the others), then its other
  live units; jobs are counted in `created_at` order. So every crash moves a live unit toward its report, on the
  keyed and the round-robin path alike. A `Job timeout` is not counted, so a unit that needs more than the
  backstop keeps riding.
- **Known limits (owner awareness).** A job record never names the unit that crashed it, so a unit can be spent
  by crashes a co-sharded unit caused, and a stale recorded failure can absorb a charge; the bound stays finite.
  A round-robin (download) slice re-runs its spent units every wave, because the executor runs every pending or
  failed unit of its slice; that costs compute only.
- **Inline reduce.** The executor reduces a stage once every unit is terminal. When no unit is left to run, the
  driver triggers the reduce with a run over an EMPTY `--shard-keys` (it runs no unit). The trigger is bounded by
  `attempts` terminal empty-manifest jobs of the un-reduced stage, a COMPLETED one included (a declined
  `try_reduce`), so it cannot relaunch for ever.
- **Download datasets.** A `download` dataset is fetched in-job by `--shard I/N`, so a download instance's run
  shards are round-robin `--shard I/N` slices, not keyed; each manifest records the slice's candidate units.
- **Retries.** Every job gets ONE HF attempt (`run_job(attempts=1)`): the driver is the only retry authority.
- **Baseline-recoverable resume.** `run` seeds every job already terminal at start into `baseline_error_ids`.
  `decide` looks past them for the FATAL stop and `step` for coverage, so a resume after the operator frees a
  fault (a storage 403) re-attempts the work.
- **Failure classification.** `failures.classify` maps a job record to FATAL (stop) / RERUN (timeout, rides) /
  RETRY (crash, bounded) / terminal by the status MESSAGE, never `started_at`, verified against real captured HF
  `JobInfo` records (`tests/scripts/hf_jobs/fixtures/real_jobinfo.json`).

**Superseded in this ADR.** The Cycle 1 controller text of the section "Campaign files, run keys and the job registry
(spec 5.5)" (summarized there) and the preflight "planner's estimate" check: `planner.py`, the profile action, the cost-history ledger, the
`plan` / `profile` / `summary` commands and `target_minutes` are deleted. Preflight runs five checks (six since the 2026-11-06 amendment).

**Owner rulings (2026-11-02).**
0. D1 is the base: the minimal driver on the ADR-128 engine as it is on `main`; PR #296 is abandoned, and its
   full-utilization machinery and wheel changes are not part of this change.
1. Timeouts are bounded by the controller only; a unit timeout rides (HFU-TIMEOUT-05).
2. The crash bound is per unit, attributed through the per-job manifests, for the current generation.
3. A FATAL is recoverable: it blocks only current work, and a resume looks past the jobs terminal at its
   start (the baseline). The same baseline applies to crashes and to the reduce.
4. Reduce timeouts are bounded (a reduce is deterministic whole-stage work).
5. Delete the old controller from this branch; it stays on the abandoned branch for reference.
6. Support `download` datasets with round-robin `--shard`, as main did.
7. Accept no per-worker memory cap and no escalation job: a unit that runs out of memory is a RETRY that counts
   toward its `attempts`; a sizing fix is a new commit.
8. HF `run_job(attempts=1)`; the driver is the only retry authority.
9. At most three review rounds per artifact; only a BLOCKING finding reopens review.

**Version.** Scripts-only. No wheel change, so the package version stays 4.139.1.

## Amendment (2026-11-03): resource-sharing overhaul

**Context.** The first retrain on the minimal driver did not complete: ~1836 jobs, 0/21 instances reduced, the
owner tier crawling. Root cause — the driver fired too many small jobs without sharing rate-limited resources
("machine-gunning"): private-dataset mount-sidecar 401 flakes, HTTP 429 throttling of the bucket API, OOM churn
on `ghost_gk` extract, and O(N)-per-step coverage reads. Spec `2026-11-03-hfu-resource-sharing-design.md`, plan
`2026-11-03-hfu-resource-sharing-plan.md` (both A+B APPROVED).

**Decision.** Five driver-only fixes (the engine — `launch` / `executor` / `_stages` / trainers / wheel — is
unchanged; `JobSpec` already carried the memory/escalate fields), all tunable in `cycle1.toml`:

1. **Bounded job-sizing.** A stage launches `ceil(units / units_per_job)` jobs, capped at `max_shards` — few big
   jobs, not one-per-unit to the concurrency cap. This is the root fix; it shrinks mounts, coverage reads and
   OOM surface together.
2. **Per-dataset mount cap.** `decide` launches at most `mount_cap(dataset)` concurrently-mounting jobs per
   dataset, counting in-flight PLUS same-pass launches, over EVERY `access=="mount"` dataset of an instance
   (an `xcross` instance mounts two). The private `tc3` sidecar is no longer stormed.
3. **Coverage set+push.** Coverage / reduce-trigger failures / per-dataset mount faults are RECOMPUTED in
   `created_at` order from a per-`run_key` read-once cache (`_partitions/_coverage/state.json`, a
   reconstructable cache) instead of re-reading every manifest each step — O(active work), not O(all terminal);
   the HTTP 429s are gone. The recompute preserves the committed charging rule (COMPLETED credits; a crash RETRY
   charges only not-yet-spent units, recorded-first).
4. **Failure attribution by LOCUS (owner ruling 2026-11-03).** A `mount_auth_flake` is a per-DATASET fault — a
   dataset over `mount_fault_budget` is reported a mount outage — NEVER a per-unit `attempts` charge; a unit
   crash / OOM / disk-evict counts per unit; a timeout rides. This separates two faults that classify both calls
   RETRY, by their reason.
5. **Memory sizing + escalation, and launch pacing + backoff.** `cap_bytes` + the auto-detected `rss` backend +
   a static per-`job/stage` `peak_rss_bytes` hint size the workers and defer an over-cap unit to a solo
   whole-box (`--escalate`, W=1) job — no OOM churn. A step launches at most `launch_batch` jobs; a contention
   signal — a 429 from `list_jobs`/`launch`, or a rising `mount_auth_flake` rate — backs off the next poll
   (bounded by `backoff_max_s`) and resets on a clean step.

**Scope.** Driver-only (`driver.py` + `campaign.py` config + `cycle1.toml`). Lands as the single amend to the
minimal-driver commit; the version stays 4.139.1 (no wheel change). Reviewed spec and plan A/B, 0 blocking.

## Amendments (2026-11-04 to 2026-11-11): the decisions of the retrain launches

The cycle-1 retrain launches (on `f03f4753` to `abcfda86`) found the faults that the items below fix. Each item
keeps its number; code cites some of them (for example items 17 and 57). The evidence (job logs, measurements, the
fault ids E1-E12 and F1-F36, the launch-7 scope table, the review rounds) is in the specs
`2026-11-04-hfu-reduce-reads-and-job-exit-design.md`, `2026-11-10-hfu-fit-units-carrier-index-hygiene-design.md`
and `2026-11-11-hfu-launch-topup-design.md`, and in git history. The decisions are the owner's or were made at the
owner's direction. A change to the HF path is ranked by wall time per launch, by failed launches and by storage,
never by job-minutes (owner, 2026-11-10).

**2026-11-04: the stage generation and a mount fault.**
1. **A tree dirty only by untracked files yields the commit** as its code identity (`code_identity`,
   `_provenance._has_tracked_changes`); a tracked edit still yields the content tree hash. The controller's own
   untracked files had moved the generation between launch and status. The artifact-provenance tree state is unchanged.
2. **A bare `volume mount failed` is RETRY `mount_failed`**, routed per dataset (it never charges a unit); the
   storage-403 and init-retries faults stay FATAL.

**2026-11-05: reduce reads, the job exit rule, match-outcome as a pipeline, job liveness.**
1. **A reduce site lists its generation once and reads each file once** (`read_listed`, `done_results`;
   `reduce_stage` verifies every unit (INV-3) before it writes `_summary.json`): a constant number of store operations per
   unit (`tests/scripts/test_stage_reads.py`).
2. **`max_failures` is a REDUCE-time rule only**, through one predicate `exceeds_tolerance` (`_stages`), shared by
   `reduce_stage`, `LocalExecutor.try_reduce` and the driver; a recorded unit failure no longer fails its job.
   `abort_first_k` stays a loud exit 3.
3. **`.failed.json` gains a bounded `traceback`** (`_driver.format_failure_traceback`); the `error` string keeps
   its format.
4. **`match_outcome_dependence` declares `PIPELINE`** (`refs` -> `extract` per match -> `fit`).
5. **Every in-job Python process prints `[alive]` lines** (a start line, then every 300 s) and a stack dump 600 s or
   more before the job deadline, in a different second per process (`SILLY_KICKS_JOB_DEADLINE_EPOCH`); nothing
   starts without the variable. Item 47 replaced the `faulthandler` dump.
6. **Each process journals its atomic writes** (`scripts/_write_confirm.py`): the HF bucket mount loses about 0.3 %
   of renames under load, so a process settles 30 s at its end and repeats a lost `os.replace` from the `.tmp`
   part, up to 3 rounds; a loss it cannot repair fails the worker.

**2026-11-06: the launch 2 failures.**
7. **numba is a core dependency**; every kernel family dispatches through `_numba_dispatch.use_numba`, a missing
   numba raises (ADR-076 amendment), and preflight's `check_numba` checks the locked job install set.
8. **A FileSet is read from the store once per job** into a job-local cache under a `filelock`; store reads of
   8 MB or more print a `[read]` line.
9. **Hub requests have timeouts** (`hub_client.install_timeouts`), and `campaign.read_plan` kills a `--plan` read
   after 600 s (`PlanTimeoutError`) with a stack dump 30 s before.
10. **A timeout charges only the units that started in that job**; a unit charged by 2 timed-out jobs is STUCK and
    not relaunched (replaces "a unit timeout rides"); a timeout spends no coverage.
11. **The log trail:** `[driver]` lines per launch and per job that ends ERROR or CANCELED, `[unit]` start and
    outcome lines, and one `[job]` exit line.

**2026-11-07: the launch 3 verify findings.**
12. **The registry pins each instance's corpus-scope and search-size args** (`base_args`); the campaign names a
    pool dataset (`pool_dataset`).
13. **One corpus identity from one source:** `datasets record` writes the open-data corpus digest, each event-only
    bundle records it, and verify compares the two; a rebaseline counts a code delta only where a module's AST,
    docstrings removed, differs. Every certified artifact has a corpus-scope check.
14. **Public certification** = the in-sample head-to-head (`in_sample_parity`) AND two-sided CV parity on the
    registry `cv_metric` within 5 % of the committed value (match-outcome `rho` within `1e-6`), plus the ADR-126 gate for xShot/xCross.
15. **A job reads open data only from the staged snapshot of the pinned commit**; a miss raises, never fetches.
16. **Long single units print progress** (per-trial study lines, `[reduce]`, `[retrieve]`, `[verify]`).
17. **optuna is locked to 5.0.0**: seven of eight committed tuned models reproduce under it; xCross `public`
    `default` and `xsuccess` were tuned under 4.9.0 and certify without a parameter match. The back-line tie-break
    is stable at its source, so x86 and ARM agree.

**2026-11-08: the launch 4 findings.**
18. **`launch.job_env` silences three known per-match converter warnings** of `scripts._sb_open_data` only.
19. **Every optuna study passes the per-trial callback**, and the CV loops print `[progress]` lines; an AST gate
    (`test_no_blind_study`) refuses an `.optimize(` without `callbacks=`.
20. **A store write retries a 429** at 2, 4 and 8 s (`_guarded_put`), then ends the step's launches.
21. **`done_results` reads over 8 threads**, returns results in sorted key order and prints `[read]` lines.
22. **A stage may declare `timeout_s`** (default 7,200 s); the xsuccess `hpo` stage runs a trial's folds on the
    InnerPool.
23. **`pass_completion` and `xsuccess` are native pipelines** (`scripts/_open_data_stages.py`); the one-unit adapter
    stage is deleted.

**2026-11-09: the launch 5 findings.**
24. **The xsuccess `fit` runs its fits as InnerPool units** (later item 38 made each fit a stage unit).
25. **`reduce_stage` reads through the `done_results` reader.**
26. **A run re-plans only unreduced instances**, and a `BucketStore` lists its run key once and memoizes reads.
27. **`compute_arms` builds each key with the trainers' own `match_key` / `pergame_name`**, so the visibility arms
    keep the Bundesliga matches; a test compares it with the trainers' refs.
28. **xsuccess is the first instance of `cycle1.toml`** (the long pole starts first).

**2026-11-09: the launch 6 verify findings.**
29. **Both visibility-gated trainers record the corpus digest only** (`all_public=False`); an AST gate holds it, and
    `adopt` rehydrates the canonical public ids off HF.
30. **`VariantBuild.in_sample_gate`** (default `True`); the xCross default build sets `False`: CV parity certifies,
    and the head-to-head is recorded with `"gated": false`.
31. **The census has a rebaseline tolerance** (`DriverSpec.tolerance`; numbers 1e-9 relative, `tier2.lo` 1e-5
    absolute, `n_boot_effective` 1, everything else exact; the P4 pass counters are not compared, and the fresh
    failure counters must be 0).
32. **`retrieve` and `verify` run 4 instances at once**; results and reports stay in instance order.

**2026-11-10: adopting launch 7 (released as 4.140.0).**
33. **`adopt` writes `training_commit` only for an artifact with a `commit_field`.**
34. **`adopt` refuses a root with a non-empty `git status`** and runs its write phase under a rollback
    (`AdoptionRollbackError` names a path it cannot restore).
35. **An adoption is a new commit**, never an amend of the commit that the adopted artifacts name.
36. **The xCross trainer records canonical probe ids** (`_corpus_identity.canonical_match_id`); adoption finalizes a
    launch's records into one copy per instance, `<staging>/_final/<instance>/`, which the bundle and `publish` read.
37. **The bundle's own CV record replaces a manifest `cv_reference`** (the field stays for a bundle without one); an
    artifact that records its training commit declares a `commit_field`.

**2026-11-10: xsuccess fit units, the ball-carrier pre-index, campaign hygiene.** The placement part of the
ball-carrier pre-index (`_pre_index_frames`, `silly_kicks/tracking/_ball_carrier.py`) is rewritten for speed and
pinned to the former function by an oracle test; it serves every `infer_ball_carrier` caller.
38. **Each xsuccess xgboost fit is a stage unit** (a fixed grid, `FIT_UNITS`); `XSuccessModel` and the trainer
    compose the same private steps, so both give the same bytes.
39. **`units_per_job_by_stage`** sets a job size for one stage.
40. **"Identical across commits" has one definition** (`identity.cross_commit_differences`; `campaign <file>
    compare`): `metadata.json`, `metrics.json` and the `commit_field` file without the provenance keys, `SHA256SUMS` on
    the lines of the other files, the commit masked in a model card, every other file byte for byte.
41. **A launch that changes no model is a parity proof:** nothing is adopted or published, and the shipped
    artifacts keep their `training_commit`.
42. **Preflight check 7, `storage`**, keeps `storage_headroom_bytes` under the org limit; `campaign <file> prune`
    deletes old run keys only with the owner's approval flag (the owner will not raise the limit for leftovers).
43. **A `FileSet` result is present only with every member listed** (`lost_units`, `lost_output`); the driver reruns
    it within its attempts, then reports a lost result, never a crash.
44. **`post_verify` loads an artifact without a Hub class** through the job loader on the downloaded Hub files.
45. **`retrieve` has one bound of 8 store reads.**
46. **Every `STUCK` line names the operator path** (fix, stop the driver, `resume`).
47. **A daemon Python thread prints the deadline dump** (`liveness.stack_dump`, under the GIL): the `faulthandler`
    watchdog ended working processes with SIGSEGV on HF (2026-11-10, a dump every 0.05 s for 3 s; production prints one
    dump per process), and the thread did not in 320 processes under the same load. While a C extension holds the GIL
    in one long call, the dump waits until it returns.
48. **`compare` reads a baseline's adopted copy** (`adopt._final_dir`) when it has one; the new side is always its
    retrieved files.
49. **The driver counts its Hub requests** (`hub_client.count_request`; `[plan] hub requests`, the step line); the
    bound of a plan is in store operations, which a test binds. No request is removed: a reduction needs a measured
    need.

**2026-11-11: the launch top-up, the job tag, `compare` with several baselines.**
50. **The top-up rule:** a stage with jobs in flight gets jobs for the units that no job of its flight holds, in at
    most `max_shards - len(flight)` jobs, escalation launches first; it waits for its flight when the instance is
    not keyed, a flight job has no known unit list, or a reduce trigger runs. A stage with a flight makes no STUCK
    report until the flight ends.
51. **Every keyed job has a tag** (the first 12 hex of the sha256 of its keys file) in its keys file name, job name
    and labels, which closes the same-keys-file collision.
52. **One driver run keeps the jobs that it launched** (`scripts/hf_jobs/launched.py`) and holds a job that a listing
    leaves out as a scheduling job for at most 5 listings. Limits: a dropped job can still exist, and a `resume` inside
    a listing lag starts without the record.
53. **`driver._BOX_RAM` is 32,000,000,000 bytes**, the measured cgroup limit of a `cpu-upgrade` job.
54. **The unit ledger records CPU time** (`cpu_user_s`, `cpu_sys_s`, `cpu_scope`).
55. **`compare` takes several `--baseline` folders**; each row names the run key it read.
56. **No launch from a tree that the jobs do not run:** preflight check 1 and every driver step refuse when the
    controller's code identity is not the campaign commit (`FATAL code_identity`; a plan without the value counts as
    another identity).
57. **One decision per shared generation:** instances of one run key whose stage has one `generation` are peers;
    the first that reaches it decides with every peer's flight, coverage, timeouts and reduce errors, and later
    peers wait; an instance without a readable plan holds every same-named stage of its run key while its jobs run.
    `retrieve` retries a rate-limited call after 30, 60, 120 and 240 s and reads counters files in batches of 200.

## Related

- **Specs:** `docs/superpowers/specs/2026-10-18-compute-contract-hf-campaigns-design.md`
- **Plans:** `docs/superpowers/plans/2026-10-18-compute-contract-hf-campaigns-plan.md`
- **ADRs:** supersedes in part ADR-122 and ADR-123 (the launch path and the per-trainer phase flags);
  builds on ADR-037, ADR-052, ADR-056, ADR-088, ADR-123 Amendment B, ADR-126.

## Amendment (2026-11-29, refactor cycle 4): a job selection, and a public training interface

- `campaign <file> <command> --jobs` narrows the loaded campaign once, before any command runs. A selected instance has
  the same id, run key, store and arguments as in the full campaign. Each selection has its own preflight report
  (`preflight-jobs-<12 hex>.json` beside `preflight.json`); the newer of a selection's own report and the full one
  decides its launch, and a full launch needs the full report. `cancel` with `--jobs` cancels the selected jobs only.
- A trainer takes its model from a public training interface in the library (first: `XSHOT_TRAINING` and
  `XCROSS_TRAINING`, type `TwoArmTraining`). The scripts keep the stages, the stores and the files; the model work
  (fit, score, compare) lives in the library. The interface reads the model class and the training-data function at
  call time and imports the objective modules (which need `ruthless`) only then.

## Amendment (2026-11-30, refactor cycle 5): six trainers read a training record; the hook rule; one home for twins

- The four open-data trainers read `XSUCCESS_TRAINING`, `PASS_COMPLETION_TRAINING`, `WIN_PROBABILITY_TRAINING` and
  `MATCH_OUTCOME_DEPENDENCE_TRAINING`: one frozen record each, with module-level functions (so it pickles) and the
  model class read at call time. These four, the two two-arm trainers and their shared modules import no private
  library path, and no library module imports `scripts` (`tests/test_training_interfaces.py`).
- **The hook rule:** a library engine that reports progress takes an `on_fold(k, n)` callback, and the trainer passes
  its printer. The engine never prints and never imports `scripts`.
- **One home for the twins:** the code that xShot and xCross kept as copies (the pinned parameters, the train-only
  negative thinning, the objective folds) lives once in `silly_kicks/tracking/_two_arm_training.py`. The trainers share
  their `cv`, `assemble` and extract `declare` code in `scripts/_two_arm_trainer.py`, and `XCROSS_TRAINING.gate_combine`
  takes `(folds, positive_rate)`, as xShot's does. Stage tokens, objective ids and artifacts stay byte-equal (toy runs).

## Amendment (2026-12-06, refactor cycle 3a, PR-S219): the HF job modules read the trainers' adapters

- Each trainer declares one module-level `ADAPTER` (`scripts/hf_jobs/registry.TrainerAdapter`): its `TrainerSpec`,
  its head-to-head scorer and evals, its public model class, its integrity flag, its campaign parameters and its card
  rows (ADR-140).
- `registry.py`, `headtohead.py` and `adopt.py` read the adapters, which the registry finds by the file names
  `scripts/train_*.py`; they hold no per-model code and no list of models. `campaign.py` and `manifest.py` read the
  same adapters. The access is through functions only (`trainer_specs`, `spec_for`, `get`, `adapter_for`,
  `adapter_field`, `scorer_for`, `loader_for`, `integrity_family`); the read-only views are gone (ruling 11.2).
- `train_gk_retention` has a `PIPELINE` and runs under the worker environment (`_thread_pin.DETERMINISTIC_VARS`, one
  thread per numeric library). A job whose spec has `databricks_blocked=True` is refused by name in
  `campaign.instances`, before any launch.
- The scaffolder writes a trainer's `ADAPTER` into the trainer module and edits no HF job module.

## Amendment (2026-12-17, PR-S225): the private data of the runs is in the 1 TB space

- Each campaign bucket and each staged private dataset is in the `karstenskyt` namespace, with its private limit of 1 TB
  (owner, 2026-11-24). The `silly-kicks` org has 100 GB and holds the public models. This replaces the org names in
  ADR-122, in ADR-123 and in point 42 above.
- `tests/scripts/hf_jobs/test_datasets_fields.py` fails for a campaign or a dataset that names another space.

## Amendment (2026-12-18, PR-S225 wrap-up): a failed publish check stops the run; `--sandbox` is gone

- `publish` stops at the first failed post-check: no later artifact goes up before an operator reads that check, and
  the command exits 1. `publish.json` keeps the results of earlier runs in the staging folder; a `publish.json` that
  cannot be read stops the run before the first upload. Before, a failed check did not stop the run, and the command
  exited 0.
- `publish --sandbox` is removed. It made private `silly-kicks/sandbox-<name>` repos in the org, and private storage is
  in `karstenskyt` (owner, 2026-11-24). The 4.159.0 publish ran with no sandbox (owner, 2026-12-17), and the owner
  chose to remove the option (2026-12-18). Each target repo needs `--i-have-owner-approval <repo>`.
- `tests/scripts/hf_jobs/test_publish_verify.py` holds both rules.

## Amendment (2026-12-19): one job gives more than one bundle; the corner fit is a trainer

- **More than one bundle.** A manifest entry names the folder of its bundle in the job's output (`output_dir`), and the
  adapter of a job that gives more than one bundle names the class that loads each folder (`bundle_classes`). `adopt`
  and `verify` load each folder with its class.
- **The corner fit is a trainer.** `scripts/build_corner_routines.py` becomes `scripts/train_corner_routines.py`, with a
  `PIPELINE` and an `ADAPTER`, and one job (`corner_routines`) gives both corner bundles (`run_zone/`, `routine/`). Its
  W1N1 against W2N2 parity test is `tests/scripts/test_parity_corner_routines.py`. It leaves `_LEGACY_UNMIGRATED`, and a
  test asserts that a legacy entry declares no `PIPELINE`.
- **A corner refit keeps the released numbers** (2026-12-22). Users store run vectors and routine features, and a column
  is named by the number of its zone or routine. A fit gives its parts in any order, and it leaves the length of a
  routine's basis row free, so without a rule each refit gives the columns other meanings and scales. The trainer orders
  the fit after the pair of the wheel and gives each routine the released length (`docs/context/corners.md`).
- **A NaN delta is refused.** `regression_check` (`scripts/hf_jobs/floor.py`) refused only a NaN value, so a NaN `delta`
  passed in silence. It now refuses a NaN `delta` with the reason "delta not measured". The parity tolerance of the corner
  job is not measured, so its `ADAPTER` holds `delta=float("nan")`, and a rematerialize run of it fails with that reason
  until the owner gives the number.

## Amendment (2026-12-23, ADR-150): a failed match stops the fit; two comparisons; the corner number; the card of a fit

- **A failed match stops the fit.** Six trainers set `max_failures=None` at eight stages. So a fit went on without a
  match that failed, and `verify` counted the listed matches and not the fitted ones. The eight stages now have the
  default 0. The reduce refuses, and the same command tries the failed match again on the same store. No committed fit
  has a failed match. The two stages of the ranking census keep `None`, because their own check (`fresh_zero`,
  `scripts/hf_jobs/registry.py`) refuses a failed match before `adopt`.
- **`campaign compare` reads each folder of a job.** `cross_commit_differences` read the files at the top of the output
  alone. The corner job writes two folders, so two different corner fits compared as equal.
- **The comparison of two receivers takes the label rule of the trainer.** `_owner_eval_receiver` labelled by player id.
  The frames of StatsBomb 360 hold no player identity, so it found no row and always refused
  (`EvalDataUnavailableError`). It now calls `labeling_strategy_for_provider` for each file.
- **The parity number of the corner pair is zero** (owner, 2026-12-23). `delta=0.0` takes the place of
  `delta=float("nan")`. A value that is worse than the shipped one stops a rematerialize run, and the run goes to the
  owner. The number does not cover a fit on arm64. `cycle1.toml` holds the corner job.
- **`adopt` takes the card that the fit wrote** (owner, 2026-12-23). Four trainers write a `MODEL_CARD.md` with the
  scores, the counts and the commit of the fit: expected success, pass completion, win probability and keeper retention.
  `adopt` left the old card in the wheel. So the cards of expected success and pass completion named a commit that did
  not make their weights. A fit with no card leaves the card of the wheel. A note by hand goes into such a card after
  `adopt`.
- **Two tests hold the cards.** `tests/test_bundled_card_citations.py` fails for a card in the wheel that names a commit
  other than that of its own record. `tests/test_model_cards_match_bundles.py` fails for a card that calls its data open
  when the model is not public, and for the opposite. The card of the receiver failed both.
- **The card hashes in `docs/artifacts/observed.json` are those of the adoption.** A later edit of a card leaves them.

## Amendment (2026-12-29): one store of the tracking matches, one campaign file, a choice of fits

- **One store.** All 1,293 tracking matches that a fit reads are in one repository, `karstenskyt/hf-refit-tracking`. Before,
  six repositories held the same matches up to four times. The names `tc3`, `xshot115`, `xshot17`, `corners`, `sb360` and
  `xcross_probe` are selections of it (`of = "tracking"`). A job mounts the store once and reads its selection alone.
- **The lock writes out the list of matches of each selection.** A rule ("the store without Gradient Sports") would be
  shorter, but a new match in the store would then enter a fit with no line in the diff. The price is 1,572 lines of the lock.
- **The hash of the list stands at two places,** because a list can change while the revision of the store does not: in the
  identity of each stage (`stems_sha256`), so another list gives another generation, and in the check of `adopt`, which
  refuses a fit whose job read another list. A test holds the hash of each list.
- **One campaign file,** `refit.toml`, with every fit of the manifest, the two xG fits and two drivers. It takes the place of
  seven files. `--jobs` names the fits (`job`, `job-tier`, `job-tier/variant` or `all`), and each command on fits needs it.
- **The mode of ADR-130 is a choice of `verify`** (`--mode refit|rematerialize`). `verify.json` names it, and `adopt` writes it
  into `observed.json`.
- **The verdict on a driver reads the files that a run writes** (`DriverSpec.outputs`), because a committed folder also holds
  written texts. This extends P15: a driver with no code baseline (`REBASELINE_FROM`) stops at each difference, and a driver
  with no committed report stops and says so. Before, `verify` stopped with an error on two of the three drivers.
- **`prune` finds a run store by the form of its name,** under any campaign name, and it asks for running jobs under each
  name that it lists. Before, it read the names from the campaign file, so an old store needed its old file.
- **What goes:** the layout `pergame` with its reader and `repackage.py`; `stage_corpus` and `corpus_manifest`.
  `datasets upload` takes their place: one commit on the head that it checked, and a comparison of each hash after it.
- **The proof.** Store: revision `54e738d0d0fcb367f821aa37c4981dccc78e4b06`, generation `0e6b53e6dd9d28b2`, staged from `8b005720`. Each of its 3,810 files was compared
  with the files of the staging before (made by `d73014a1` and `4995c894`): 3,481 equal by hash, 327 by value (the ids
  are text now), the two maps entry by entry, 0 unequal. The hash of the list of all hashes is `b8a98dd32f036a684490d34f426d2f1e7b42a217fcfd561653ea0536a449d098`. The arguments of the
  75 fits of the seven old files are equal in the new file.
  Six fits, one for each way into the store, ran from `0a12590a` on 2026-12-30: 73 jobs, 3.51 job hours, at most 25 mounts
  of the store at a time, no mount fault. Without the fields that name the run, the two keeper models, the receiver and the
  report on the keeper at corners are equal to the last ones. xShot and xCross are equal too, the weights included, but for
  one field of `metrics.json`: the count of all actions by the source of their time. ADR-154 took actions away after their
  last fits (xShot: `event` 11,155, before 11,198; xCross: `derived` 45,022, before 45,082, and `event` 131,061, before
  131,701).

## Amendment (the coordination studies as one pipeline)

The three coordination programs are one pipeline, `scripts/validate_team_coordination.py`, with its own list of matches
(`coordination` in `datasets.lock.json`, a part of `tracking`) and one entry in `refit.toml`. `report` is a plain stage:
it writes five files that `compare` reads, and the generated parameter module is rendered from `derivation.json` after
the run. So a later run with the same numbers reads as equal. ADR-111 has the decisions on the studies.
