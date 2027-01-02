# Team coordination studies as one pipeline: implementation plan

> **For the session that builds:** use the skill `superpowers:executing-plans` and do the tasks in their order. The steps have checkboxes. **The rules of this repository win over the skill:** one feature branch, no worktree, no subagent, no commit inside a task, no full test suite.

**Goal:** The three coordination studies run as one pipeline on Hugging Face. Their parameters are made again on the data of today. Broadcast tracking gets values where a study supports them.

**Architecture:** One `Pipeline` (ADR-128) with eleven stages takes the place of four programs. Its module holds the stages alone. The rules, the reducers and the texts stand in helper modules with no input and no output of their own. The library gets a public bar for each construct, one reading of the frame rate, and the measure of a gap in the picture.

**Tech stack:** Python 3.10 to 3.13, pandas 2 and 3, numpy, scipy, numba, pyarrow. The stage contract is `scripts/_stages.py`. The campaign tool is `python -m scripts.hf_jobs`.

**Spec:** `docs/superpowers/specs/2026-12-31-team-coordination-pipeline-design.md` (the approved text, sha256 `bffbd165b9e33b8be4435161105d1ed5a7724cd0f5472217b8f3996503d8b7ea` in the review). A number in brackets, for example (6.1), is a section of it. **The spec wins over this plan.** A difference stops the work and goes to the supervisor. Nine are known, and they stand in "Where this plan differs from the spec".

**The trial patch:** `trial.patch`, sha256 `ab3f8c633f274dd5630e8f5fbcada086b084a7883120d3c7227e4cf2c7e36370`, 64 files against 586a7a02, with the line ends of the repository. It holds the changes of sections 5 to 9 as they were tried, each with its test. "The test `x` of the patch" below means that text. The build writes each test first, sees it red, and then writes the code. The patch is no commit and does not go into the repository.

**The draft patch:** `draft.patch`, sha256 `9a0e21ecdb82ce76fbafeaf5e7a0c99460e0dc63d1a154114649eaa5e09d731e`, 17 files on top of the trial patch. It holds the parts that the trial patch does not have, with their tests. These are the stored tables (task 4) and the two cameras (task 13). They are the gap rule and the bars of the cluster and of team synchrony (task 14) too, and `measured_error` and the page (task 19). It was written to count these parts ("The size"). Its tests pass on pandas 2 and on pandas 3. `floor.patch`, sha256 `a47e557e4ed874d826360bd2097de749e46c55dcd2f7a97c1f08d39a8ecde0b9`, stands beside it. It holds what the library loses when the old gap rule goes (task 14), so it applies after that step alone. Neither is wired into the stages.

**The three patches on the new base.** The two patches above are older than the second id cycle. `merged.patch`, sha256 `270f9f09f5866d1fa068bf9583a0114b08b5401b20e0537315834785722084b5`, holds both on the `main` of task 0, so the build reads it in their place. An id in a test is text there. It also has the repair for a player row with no position (tasks 11, 13 and 14). The two older patches do not have it. `names.patch`, sha256 `b8785e479adee0b671e22ffc141608751c680c31625812fdc34a95d2650a5396`, stands on top of it. It gives four private names a public form (task 1a). `gap.patch`, sha256 `1be6792c8b62550cadd3c0cbe0c41746e6106f09241bd9e202270a18b8f3b3e5`, stands on top of `names.patch`. It moves the measure of the gap into the library (task 14, form 1). Nobody reviewed the code of these patches. The build is free to take its text, but each test comes first and is seen red.

## Where this plan differs from the spec

The spec is approved and does not change. The question `Build` tells the owner each of these.

1. **The draft pull request comes with commit 1** (4.3 has it in act 9). `ci.yml` runs on a push to `main` and on a pull request to `main` alone. The check before the launch asks for a green run of the very commit that the jobs clone. So a push alone gives no run, and act 4 could never start.
2. **There is no larger machine** (4.1 names one for the reduce). The campaign tool starts `cpu-upgrade` alone, with 32 GB, and its check refuses another. In the form of today the report needs more. So each match stores its tables apart from each other, and the report reads one table after the other (task 4). "The memory" has the numbers.
3. **12 jobs side by side, and not 10** (4.1). That is what the campaign file gives for 966 units.
4. **A longer gap changes rows that are fully seen too** (6.1 says "A longer gap without new bars gives nothing"). The phase of a player is computed over a whole run, and the gap decides where a run ends. So the values of the cluster and of team synchrony change. The sample entropy of both also loses the value of some rows and gives one to others. Rows of two players on a possession change most, where a caller asks for them. Rows on the signals of a team do not change. Task 14 has the made numbers.
5. **`compute_coordination_series` has two series that read the gap,** and 6.1 names one. The other one is `kind="relative_phase"` for two players. Neither has a bar. The docstring names both.
6. **A camera with no width keeps 0.5 s for each provider.** Step 7 of 6.1 asks that a band passes with each camera. It does not say what holds if a camera has no width. The supervisor ruled that this counts as "no estimate". The effect: if one of the two providers has no width, no provider gets a longer gap. With 0.5 s none of these three groups got a bar below 1.0 in the one run: the cluster, team synchrony and two players.
7. **There is one CI run more, before the end of the build** (4.3 has none). It comes after task 14. It is one test commit on a throwaway branch, with its push and one draft pull request. It has a question of its own directly before it.
8. **The size goes over the numbers of section 10.** The scripts and the tests do in both forms, and the library does in form 1. The parts outside the trial patch had estimates there. They are written as a draft now, and counted. "The size" has the new numbers, and a new limit is the owner's.
9. **The library gets public names that the spec does not name.** ADR-140 says: "A new private import under `scripts/` fails the guard." The draft patch breaks that rule, and the scratch part of task 0 showed it. Three older names come with a promise. The approved spec of cycle 3a says of them that the work on D1 "ports them", and this cycle does that work. "The two forms of the build" has the choice, and the owner decides it in `Build`.

## The two forms of the build

They differ in one thing: where the error of a gap is measured (task 14). On three made matches both give the same numbers to the last bit, with and without player rows that have no position.

- **Form 1, the gold standard. This plan is written for it.** The library measures the gap with one public function, `detection_gap_errors`. It reads a run of a player with the same code as the signals. So a later change of the filter changes both. A user with fully observed tracking can call it too.
- **Form 2.** The script measures the gap. It imports seven private names of the library, and five of them are new to the scripts. That is against ADR-140. The way to read a run stands in two places, and no test sees it if one of them changes.

**What changes in this plan with form 2:**

1. Task 14, "Interfaces": `gap_bands(frames, seen, *, cutoff_hz, params)` in `scripts/_coordination_gaps.py`, as `merged.patch` has it, in place of `detection_gap_errors`.
2. Task 14, the steps: "The library measures the gap" goes, and `gap_match` calls `gap_bands`. So `_gaps.py`, the change of `_signals.py` for it, and the eight test files of form 1 go too.
3. Task 14, the list of the guard: the seven names of `_coordination_gaps.py` join it, and its ceiling ends at 234 and not at 227. That is the one place where the list gets longer.
4. "The size": the column of form 2 holds.
5. Tasks 21 and 24: the documents do not name `detection_gap_errors`.

**In both forms** the four names of task 1a become public, and eleven old private imports take the public path that exists today.

## Global constraints

- The base is `main` after the second id cycle: `016403d10a26ab90acdcd9bcb7c3994769ee7e69`, version 4.169.0 (task 0). `coordination` takes ids as text or missing (ADR-155), and `read_dataset_parquet` gives them as text. New code compares ids with `==` on a Series, in the package and in these scripts.
- Python 3.10 stays supported. No new dependency. No change of `ci.yml`.
- No threshold of a hypothesis changes. `OCCLUSION_MIN_MATCHES_PER_BIN` stays 5.
- A rule number stands by name in `scripts/_coordination_thresholds.py`, and no driver writes it again. The three standard errors and the grid of 6.2 stand in `scripts/_coordination_derivation.py`. A guard forbids each number of the first file in the driver, and 3.0 stands there once already.
- **No new private import (ADR-140).** Each task that creates or moves a script, or changes an import of a script, ends with the guard: `tests/scripts/test_no_private_library_import.py` by path. "Then the guard of ADR-140" below means that run. A file that moves changes its name on the list, and the list never gets longer.
- No default of the library changes in commit 1, but for the list "What changes for a user" (10). The new field for the bars is empty until commit 2.
- A unit of a stage is pure, single-threaded and gives the same bytes for each count of workers. No file of the output holds a time.
- No match id and no value of a single licensed match goes into a committed file, but for the ids that `datasets.lock.json` holds today.
- No read of a real match, no job, no upload, no download, no install, no delete and no commit without its own yes. **A message goes to the supervisor before the first act on the DGX, and before each read of a public match. The work waits for the answer.**
- **The size is a limit** ("The size" below). A group that goes over its limit stops the work, and the supervisor hears it with the cause.
- Tests run by path, on pandas 2 and on pandas 3. **No test file of `tests/id_gate` runs whole on the PC.** There only the cases run that `guard_cases.py` selects (task 23, list 3), without the `slow` ones. Whole, the three files that form 1 changes take 54 minutes for one pandas and 12 more for the `slow` cases, by `.test_durations`. CI runs them whole. The marked tests run as "The tests with a mark" says: the long ones in CI, and not on the PC. The guards run once at the end (task 23). The full suite runs in CI alone.
- A red with a known cause inside the build is repaired at once and reported. A red with no known cause stops the work.
- `AGENTS.md` stays below its size limit of 28,228 bytes.

## Review focus

Six inputs that the spec implies and that no moved test covers. Each has its test in the named task.

1. **A provider with no match that has events** gets no width and no bar below 1.0, with a reason in the record. The run does not stop (task 13), also if no provider has a width (task 14).
2. **A match in which one team is never seen under the camera** gives missing shares and no error (task 11).
3. **A band with no gap in any match** ends the search as "no estimate" and does not pass (task 14).
4. **A user who passes `min_observed_fraction_by_construct` as a plain dict and changes it later** does not change the parameters (task 10).
5. **A derivation record with a bar for one provider alone** gives the base no such entry (task 13).
6. **A player row with no position.** Each of the seven public matches has such rows: the player is on the pitch, and the file does not show the player in that frame (ADR-148). Such a row ends the run of that player, as in the signals, and no camera hides it. Nothing else changes (tasks 1, 11, 13 and 14).

## The files

| File | What it is for | From |
|---|---|---|
| `scripts/validate_team_coordination.py` | The pipeline: `PIPELINE`, one adapter for each stage, the input contract | the same file |
| `scripts/_coordination_derivation.py` | The rules and the reducers of D1, and the unit functions that measure a match | `derive_coordination_params.py` (moved with its history) |
| `scripts/_coordination_numerics.py` | The compare of the fast code with the reference code | `validate_coordination_numerics.py` (moved) |
| `scripts/_coordination_report.py` | `report.md` and the page of 5.5 | new, with `_render_report_md` |
| `silly_kicks/coordination/_gaps.py` | The measure of 6.1, `detection_gap_errors` (form 1) | new, from `gap.patch` |
| `scripts/_coordination_gaps.py` | The rule of 6.1 | new |
| `scripts/_coordination_bars.py` | The rule of 5.2 | new, from the patch |
| `scripts/_coordination_corpus.py` | The tables of one match: `match_tables`, `build_windows`, `split_tables`, the switch events | the same file, shorter |
| `scripts/_coordination_occlusion.py` | The camera, and the width of 6.4 | the same file |
| `scripts/_coordination_hypotheses.py`, `_coordination_reliability.py`, `_coordination_thresholds.py`, `_coordination_params_codegen.py` | As today | the same files |
| `scripts/_toy_coordination.py` | The synthetic match | `tests/coordination/_fixtures.py` |

`derive_coordination_params.py`, `calibrate_coordination.py` and `validate_coordination_numerics.py` go.

## The stages and their functions

Each later task uses these names. The table shows the end of the build. In part 1 a function has the arguments that exist then. `Loaded` is a namespace with `provider`, `match_id`, `frames` and `actions`.

| Stage | Unit key | Work | Reduce, read by `ctx.upstream` |
|---|---|---|---|
| `cutoffs` | `<provider>__<game>` | `cutoffs_match(loaded) -> DataFrame` | `reduce_cutoffs(results) -> {"cutoff_hz": {provider: float}, "seen": {provider: Seen}}` |
| `camera` | the same, public matches | `camera_match(loaded) -> DataFrame[provider, match_id, width_m, share, keeper_share]` | `reduce_camera(rows, seen) -> {provider: Width}` |
| `gap` | the same, public matches | `gap_match(loaded, cutoffs, widths) -> DataFrame[provider, match_id, camera, axis, candidate_s, n_gaps, error, swing]` | `detection_gap_rule(bands, no_width) -> {"max_detection_gap_s": float, "why": str or None, "bands": [...], "one_match_out": [...]}` |
| `signals` | `<provider>__<game>` | `signals_match(loaded, cutoff_hz, gap_s) -> DataFrame` | none |
| `parameters` | `only` | `parameters_record(...) -> dict` | the dict |
| `occlusion` | `<provider>__<game>__<camera>` | `occlusion_match(loaded, width_m, params) -> DataFrame or None` | none |
| `derivation` | `only` | `derivation_record(parameters, occlusion_rows) -> dict` | the dict |
| `metrics` | `<provider>__<game>` | `metrics_match(loaded, params, n_surrogates) -> DataFrame[table, data]`, from `store_tables` | none |
| `stoppage` | the same, providers with ball states | `stoppage_match(loaded, params) -> DataFrame[table, data]`, in the same form | none |
| `numerics` | `<provider>__<game>` | `numerics_match(loaded, params, n_surrogates) -> DataFrame` | none |
| `report` | `only` | `_report(key, ctx) -> FileSet` | the `FileSet` |

- **The kind of each stage.** `parameters`, `derivation` and `report` are a `Stage` with the one unit `only`, and `report` alone gives a `FileSet`. Each other one is an `ItemStage` with `uses_dataset=True`. Its refs are those of `staged_flat_refs`. A ref names the files of its match, `_load` reads these files, and a job fetches no other. The engine stores one frame for each unit. It records an excluded match in its `.excluded.json`, and such a match has no result in the reduce. **No file of the shared engine changes.**
- **A unit of `metrics` and of `stoppage`** is one frame with one row for each table. `table` is its name, and `data` holds the table as the bytes of one parquet file.
- **A ref of `occlusion`** has the camera beside the `files` of its match. A plain pair of ref and camera has no `files`, so a job would fetch nothing. `test_dataset_read_audit.py` holds this.
- **A row of `occlusion`** has these columns, and tasks 11, 12, 13 and 19 read them: `provider`, `match_id`, `camera`, `window_kind`, `construct`, `column`, `family`, `kind`, `share`, `value`, `value_camera` and `params_token`. `camera` is the provider whose camera hid the players. `window_kind` is `possession` or `period`. `value` is the value with all players seen, and `value_camera` is the one under the camera. The patch names the last one `camera`, so the build renames it.
- `Seen` is `{"share": float or None, "keeper_share": float or None, "n_matches": int, "n_without_events": int}`.
- `Width` is `{"width_m": float or None, "share": float or None, "curve": {width: share}, "why": str or None, "keeper_share": {"camera": float or None, "real": float or None}}`.
- `share` counts the outfield players, and `keeper_share` counts the goalkeepers in the same possessions. The second one is the check of 6.4: `camera` is what the camera of this width sees, and `real` is what the provider sees. It decides nothing.
- The cameras are the detection-aware providers of the library: `DETECTION_AWARE_PROVIDERS`, sorted. The public matches with a truth are `OCCLUSION_PROVIDERS`, each other provider of the studies.
- `params_from_derivation(provider, derivation) -> CoordinationParams` gives the parameters of each stage after `derivation`. It is the function `params_from_artifacts` of today with no calibration.
- The output of `report`: `derivation.json`, `metrics.json`, `numerics_noflip.json`, `report.md`, `camera_error.md`, `_provider_params_generated.py`.

## The size

Net lines, added less removed. **Section 10 of the spec had estimates for the parts outside the trial patch.** They are written now as a draft and counted, in the format of `ruff`. What is still an estimate says so.

| Group | Trial patch, measured | The old tuning study goes, counted | The other two programs move, estimate | Draft patch, measured | The rest, estimate | Public names, the gap and the repairs, form 1, measured | **The limit, form 1** | **The limit, form 2** | Section 10 |
|---|---|---|---|---|---|---|---|---|---|
| Library, written | +157 | 0 | 0 | −25 | +6 | +117 | **+255** | **+148** | +167 |
| Library, generated | +51, with the entries of the run before | 0 | 0 | 0 | about +100 | 0 | **about +151** | the same | the same |
| Scripts | +136 | −963 | −235 | +176 | +24 | −67 | **−929** | **−855** | −947 |
| Tests | −129 | −1,437 at most | −490 | +396 | +100 | +75 | **−1,485** | **−1,499** | −1,955 |
| Documents | +63 | about −5 | +60 | 0 | +25 | 0 | **about +143** | the same | the same |
| Other generated files, commit 1 | −44 | −1,670 | 0 | 0 | +1,342, counted in a dry run | 0 | **−372** | the same | the same |
| Other generated files, commit 2 | 0 | 0 | 0 | 0 | about +900, and the new results | 0 | **as the run gives them** | the same | the same |

**Form 1 goes over section 10 in three groups:** the library by 88 lines, the scripts by 18 and the tests by 470. **Form 2 goes over in two:** the scripts by 92 and the tests by 456. Its library stays 19 lines below. In each form the scripts and the tests get shorter than they are today.

| Part, measured on the new base | Library | Scripts | Tests |
|---|---|---|---|
| Both forms: the public names and the eleven public paths (`names.patch`), and one line of task 15 | +10 | +1 | −7 |
| Both forms: a player row with no position (tasks 11, 13 and 14, in `merged.patch`) | 0 | +5 | +55 |
| Both forms: four names on the link registry (task 3, in `merged.patch`) | 0 | 0 | +4 |
| Both forms: the type errors of the draft (task 0, in `merged.patch`) | 0 | +1 | +1 |
| Form 1: the library measures the gap (`gap.patch`) | +107 | −74 | +22 |
| Form 2: the seven names on the list of the guard | 0 | 0 | +8 |

**What is a move and what is new.** Form 1 has 47 lines more than form 2, over library, scripts and tests together. So most of the 107 lines in the library leave the scripts.

| Part of the draft | Library | Scripts | Tests | The estimate in the spec, for the same groups |
|---|---|---|---|---|
| The stored tables (task 4) | | +18 | +83 | none |
| The two cameras, with the goalkeeper share (task 13) | | −5 | +87 | scripts +30, tests +20 |
| The gap rule (task 14) | | +18 | +41 | with the next line: library +10, scripts +40, tests +60 |
| The bars of the cluster and of team synchrony (task 14) | +15 | | +26 | in the line above |
| The noise floor of the old gap rule goes (task 14, `floor.patch`) | −40 | | −22 | none |
| The numbers of the page, `measured_error` (task 19) | | +40 | +52 | none |
| The page, and the lines on the hypotheses (task 19) | | +105 | +129 | scripts +40, tests +15 |
| **Sum** | **−25** | **+176** | **+396** | library +10, scripts +110, tests +95 |

- **The causes, next to the public names:** the page and its numbers take most of it. The stored tables had no number, because the form of the storage came after the spec. The tests of the cameras are more than the spec thought.
- **What was taken out first,** because the change replaces it. In the library: the noise floor that only the old gap rule read. In the scripts: the old search for one camera width, the goalkeeper rate over all moments, and the old list of the verdicts. No check of a function that stays was cut.
- **The rest, an estimate:** library, the two docstrings of task 14. Scripts: the wiring of the stage `gap` and of the second camera (+20), the lead of task 15 (+5), the old list of the verdicts (−3). Tests, ten small ones at about 10 lines each. The tasks 2, 3, 4, 7, 10, 11, 12, 14 and 15 name them, and they stand in no patch.
- **A limit is the owner's.** `Build` asks for the numbers of one of the two columns "The limit". After a no the build does not start, and the supervisor hears it.
- The builder counts with `git diff --numstat` against the base of task 0, at the end of tasks 8 and 22. Task 24 counts the results.
- **A group that goes over its limit stops the work.** The supervisor hears the number and the cause, and the owner decides if the scope changes.

## The memory

A job has 32 GB and 8 workers at most. The executor starts fewer workers only where the campaign file has the peak of a stage in `peak_rss_by_stage`. That number is also the cap of a worker: a unit above it runs again alone on the whole machine.

**The numbers come from a run over the same 966 matches** on 2026-11-25, on the DGX. It was a first try at this pipeline, with the passes of today as units. A unit stored all tables of its match in one parquet file. Its unit records give the peak of the largest unit of each pass.

| Stage | The largest unit of that run | The entry | Workers |
|---|---|---|---|
| `cutoffs`, `camera`, `metrics`, `stoppage` | at most 4.24 GB | 5 GiB | 5 |
| `gap` | not in that run. It reads what `signals` reads | 6 GiB | 4 |
| `signals` | 5.68 GB | 6 GiB | 4 |
| `occlusion` | 6.49 GB, and 6.59 GB in the timing of one match | 8 GiB | 3 |
| `numerics` | 4.18 GB | 5 GiB | 5 |

- **The jobs of a stage** are its units by 20, at most 12. A stage with 966 units has 12 jobs, and `stoppage` with 71 has 4. `camera` and `gap` with 7 units have one each, and so has `occlusion` with 14.
- **A reduce holds the results of all matches at one time,** also in a stage with no reduce function. As one wide frame for each match, the tables of `metrics` take 88 GB, and 29 GB with categories (ADR-112). That fits no job. In that run they stood as compressed bytes, about 1.0 GB in all, and the reduce of `metrics` peaked at 2.0 GB. The form of this plan holds compressed bytes too, one part for each table.
- **The report** of that run read one table after the other. It peaked at 17.4 GB and took 564 s. After a change it read the stoppage tables apart from the others, and the peak was 10.8 GB. No time stands beside that second number.
- **What this plan does as that run did:** the tables stay compressed, one table is open at a time, and the stoppage tables are read apart. **What differs:** the parts are cut by table before they are stored, and the hypotheses read a whole table and not only the columns that they name. The largest table of one provider takes 2.5 to 2.9 GB. All tables of the 966 matches together take 6.9 to 9.7 GB. Both were computed there from measured matches. So one table with its copies stays far below 32 GB (estimate).
- **The time:** a job takes 2.5 to 4.8 times as long as the DGX, so 24 to 45 minutes from the 564 s (estimate). The limit of a job is 120 minutes.
- **If a reduce or the report still goes over 32 GB,** the line stops. The supervisor hears the ledger of the stage. A new form of the stage is a change of this plan, with a new commit and its questions.

## The tests with a mark

The full CI runs the `slow` tests in a job of their own, and it never runs the `e2e` tests. So a red one can stay hidden until late. A script names each marked test that reaches a changed definition: `reach_marked.py`, sha256 `e2fde30721809fe5b4dbffed72f3d9b05cc5f699564fdc79a307001d831cf8c3`. It reads source files and runs nothing. It follows imports, names, fixtures and script names, also after a change of `sys.path`. It does not see a call through a built string.

**On the `main` of task 0 it finds 49 `slow` tests in 34 files, and 66 `e2e` tests in 30 files. With form 1 it finds the same names.** `reach_lists.txt` has them. Task 22 runs it again on the finished tree. A name that is new in one of these two lists joins its group below.

**The `slow` tests run in CI.** Their sum is 41 minutes by `.test_durations`, and a check of this length belongs to CI. They run two times there: in the early CI after task 14, if the owner says yes to it, and in the full CI of act 2. The builder runs only two of these files on the PC, both by path: the new parity test (tasks 7 and 22), and `tests/sb360/test_axis_locks.py` (task 20). That is about 14 minutes in the whole build. Two of the files that task 14 changes have `slow` cases too, and those run in CI alone.

| `slow` tests | What they reach | Seconds in CI | On the PC |
|---|---|---|---|
| `tests/id_gate/test_id_gate.py`, `test_key_spelling_gate.py`, `test_missing_value_gate.py`, `test_numeric_text_gate.py`, `test_row_labels.py`, the cases with `coordination`, `smooth_frames`, `derive_velocities`, `ball_contact`, `elastic_sync`, `corner_gk` or `restart` in the name | Each public function that changes | 198 | no |
| `tests/coordination/test_liveness.py`, `tests/sb360/test_axis_locks.py` | The coordination package, the freeze frames | 166 | Task 20 runs `test_axis_locks.py`, because it changes its data |
| `tests/calibration/test_cli_smoke.py`, `test_vaep_brier_objective.py`; `tests/tracking/test_ghost_gk_integration.py`, `test_train_ghost_gk_cli.py`; `tests/scripts/test_train_ghost_gk_sweeper.py`, `test_train_ghost_outfield.py`, `test_ghost_importance_parallel.py`, `test_materialize_tc3_frames.py`, `test_a_failed_match_stops_the_fit.py`, `test_match_outcome_calibration.py`, `test_match_outcome_train.py`; `tests/xtgk/test_train_gk_retention_smoke.py` | The frame rate on made tables | 357 | no |
| `tests/scripts/test_parity_ghost_gk.py`, `test_parity_ghost_outfield.py`, `test_parity_validate_shape_graph_roles.py`, `test_parity_validate_corner_gk.py`, `test_parity_territory_census.py`, `test_parity_xg.py` | One pipeline for each reader of the frame rate | 417 | no |
| `tests/scripts/test_parity_gk_retention.py`, `test_parity_match_outcome.py`, `test_parity_pass_completion.py`, `test_parity_receiver_model.py`, `test_parity_win_probability.py`, `test_parity_xcross_attempt.py`, `test_parity_xshot_occurrence.py`, `test_parity_xsuccess.py` | At most five changed definitions, in the restart kicks, the ball contacts, the elastic sync and the two speed functions | 1,262 | no |
| `tests/scripts/hf_jobs/test_scaffold.py` | The registry and the campaign file | 20 | no |
| New: `tests/scripts/test_parity_validate_team_coordination.py` | The new pipeline | about 320, measured on the PC on the form of the patch | Tasks 7 and 22 |

The 66 `e2e` tests are 67 cases: `test_bekkers_home_away_asymmetry_e2e.py` has two.

| `e2e` cases | What they read | Who runs them |
|---|---|---|
| **32 cases on stored matches.** Gradient Sports, 18: `tests/spadl/test_gradientsports_scoreline_e2e.py` (the two cases on own goals and on dribbles), `tests/tracking/preprocess/test_velocity_gap_repro_e2e.py` (2), `tests/tracking/test_defensive_credit_e2e.py` (2), `test_gradientsports_player_ids_e2e.py` (1), `test_obso_orientation_e2e.py` (2), `test_packing_gs_e2e.py` (6), `test_restart_coordinates_e2e.py` (1), `test_structural_pass_e2e.py` (1), `test_bekkers_home_away_asymmetry_e2e.py` (1 of 2). StatsBomb, 1: `test_fov_companions_licensed_e2e.py`. SkillCorner, 13: `tests/calibration/test_calibration_e2e.py` (2 of 3), `tests/spadl/test_skillcorner_e2e.py` (7), `tests/tracking/test_gk_skillcorner_roster_e2e.py` (1), `test_xcross_attempt_e2e.py` (3) | The stored files on the DGX. All of them stand there: a look at the names of the files, on 2026-12-31 | The builder, on the DGX, in task 23, with `e2e_run.sh` |
| **11 cases with no match to fetch.** `tests/tracking/test_ghost_gk_frame_restriction.py` (2) and `tests/causal/test_causal_e2e.py` (3) use made data. Four cases of `tests/tracking/test_action_context_real_data_sweep.py` ("pressure_and_prewindow") and one of `tests/restdefense/test_e2e_method.py` (`test_e2e_linked_tracking_method`) read small slices that are committed. `tests/tracking/test_builder_kloppy_parity_e2e.py` (1) reads two Metrica files that stand on the PC | Made, committed or stored on the PC | The builder, on the PC, by path, at the end of task 9 |
| **4 cases with a download.** `tests/scripts/test_build_sb360_coverage.py` (1), `test_sb360_open_e2e.py` (1), `test_sb_open_data.py` (1), and `test_e2e_sb360_open_method` of `tests/restdefense/test_e2e_method.py` | Four matches of the open data of StatsBomb, one of them two times, from GitHub, into a temporary folder | The builder, on the PC, in task 23, if the owner says yes to the download |
| **20 cases** | See the next table | **Nobody** |

| The 20 cases that nobody runs | Why |
|---|---|
| Six of `tests/tracking/test_action_context_real_data_sweep.py`, two of `tests/test_tracking_real_data_sweep.py` | They query the lakehouse, which is no approved source |
| One each of `test_calibration_e2e.py` and `test_bekkers_home_away_asymmetry_e2e.py`; `tests/providers/sportec/test_appearances.py` (1); `tests/coordination/test_idsse_half_repro.py` (1); `tests/tracking/test_xshot_occurrence_integration.py` (2) | They read one or more of the seven public matches of the camera test. Section 4.2 of the spec lists each read of these matches, and these are not in it |
| `tests/tracking/test_shot_goalmouth_sb_e2e.py` (2) | They need the open events of 64 matches from GitHub on a machine that holds the licensed files |
| `tests/providers/gradientsports/test_appearances.py` (1), `tests/spadl/test_gradientsports_block_e2e.py` (1) | They ask the server of the provider files, and no test process has a token |
| `tests/restdefense/test_layer3_arms_e2e.py` (2) | Their loader does not exist, so they always skip |

For the case of `test_idsse_half_repro.py` task 9 has a stand-in on a committed slice.

**The run on the DGX, task 23.** `e2e_links.py`, sha256 `14d56cb28f41f5842eed6001b73cc06a18dae423f775833f7d90992c834020e5`, makes a folder of its own with a copy of three stored lists of matches and one link for each stored file. `e2e_run.sh`, sha256 `481febf13b4bfd40ae8ad463083a52a26461483151e36907995c6d47f89d37a3`, runs the 32 cases by path. Both name the folders and the interpreter. **No process has a token:** the word `none` stands where the loader asks for one, and the address of the server is `http://127.0.0.1:9`, where nothing answers. So nothing can be fetched. Each token leaves by the pattern of its name, and the script stops if one is left. Each call stops after 900 s. **At its end the script prints each case with its word and the reason of each skip. Then it gives the counts of passed, failed, errors and skipped over all calls.** A list or a link of the seven public matches is not in the folder. Only the lines of the test runner leave the DGX.

A skip is no pass. A case that skips for missing data goes to the supervisor with its reason. A red case runs on the base too, to show if the change made it.

## The reads of the seven public matches

Section 4.2 of the spec names each read. This plan adds none. The small slices of public matches that are committed under `tests/datasets/` are no read of a match: CI reads them in each run.

| When | Matches | For what |
|---|---|---|
| Task 8 | One | The proof that the move changes no number |
| The run, act 5 | All seven, one time | The stages of the pipeline. The camera test runs once for each camera |

---

# Part 0. Before the first line

### Task 0: The base, and the owner's yes to the build

**The scratch part is done** on `016403d10a26ab90acdcd9bcb7c3994769ee7e69`. Its CI is green, and 4.169.0 is released. The results:

- **14 files are common, and not 13:** `_columns.py`, `_compute.py`, `_series.py`, `_signals.py` and `_windows.py` of `silly_kicks/coordination/`, `silly_kicks/corners/_keeper.py`, `tests/coordination/_fixtures.py`, `tests/coordination/test_detection_gate.py`, `tests/sb360/_fixture.py`, `tests/scripts/test_coordination_driver_modules.py`, `test_coordination_reduce_categorical_identity.py`, `test_d2_layer_a_share_split_identity.py`, `docs/context/tracking-features.md` and `docs/context/tracking-metrics.md`. The new one is `tests/sb360/_fixture.py`.
- **13 merge with no conflict.** `tests/coordination/_fixtures.py` has the one conflict that was expected. The change of `main` goes into the code that moved.
- **The changed test files ran by path** on pandas 2, without the `slow` ones. Red as expected: an id as a number, in four places of two files, `test_coordination_driver_modules.py` and the draft test of the stored tables. The ids are text in `merged.patch`, and the files pass.
- **Red and not expected: the guard of ADR-140.** Task 1a and task 14 answer it.
- **The guards ran once by path on the tree with form 1,** 50 files in 7 minutes. These are 12 files that read all of `scripts/`, and 38 that read the public names. 1,970 cases passed, and 220 skipped by the rules of these files: a case that does not fit the script or the function. One was red, the gate on the readers of a goalkeeper (task 14). A read of the rules of four more guards found one more point (task 15). Both are repaired in the patches. That run stands before the repair for a row with no position. The files that the repair changes ran again by path after it, on both forms.
- **The cases that notice a new public function** (`guard_cases.py`, task 23) ran one time too, on the tree with form 1. Four were red. Three are pinned counts of the id gates (task 14). The fourth is the link registry (task 3), and it is red with both forms. All four are repaired in the patches.
- **`pyright` had never run on the draft.** It gave ten errors, in the library, the scripts and the tests of the patches. They are repaired, and no value changes.
- No function that this plan names has another signature. `reach_marked.py` gives the lists of today.

- [ ] If `main` has moved since, list the files that both changed and merge them again: `git merge-file -p <mine> <016403d1> <main>`. Run the changed test files by path. Another result than the one above goes to the supervisor before the build. If a signature that this plan names has changed, this plan gets a new version, and the reviewers read the diff.
- [ ] **Ask the owner, in one dialog with three questions.** If the text of `Build` is too long for the dialog, a page with a hash stands beside it.
  - `Build` names the branch `feat/coordination-pipeline`, the size, the tasks 1 to 23, and the time of the tests on the PC: about 14 minutes of `slow` ones, and about 35 minutes at the end of the build. It says that no commit follows from it. It names the nine differences from the spec. **Its options are the two forms of the build and "not yet".** Each form has its own limits by group, and form 2 has its price. For a camera with no width it says the effect: one such camera takes the longer gap away from each provider. **It sets each new limit of "The size" beside the number that the owner read in the question on the spec, on the same count.** It asks for the new ones. It says which groups go over, by how much and why. It also says what was taken out of each group first. It gives one notice: after task 14 comes a question on an early CI run, and this yes does not cover it. It gives the count of the `e2e` cases that nobody runs, 20 of 67, with the five reasons.
  - `Real matches` names the reads of stored matches on the DGX, with no fetch: task 8 with one match of each provider, and the 32 `e2e` cases of task 23. It says what goes to the DGX: a copy of the code and of the scripts, in a folder of its own. It says what leaves it: the lines of the test runner, and for task 8 the words "equal" or "not equal". Tables of single matches stay there.
  - `Open data` names the one download: four matches of the open data of StatsBomb, one of them two times, from GitHub to a temporary folder on the PC, for four cases. After a no these cases join the 20.
- [ ] After the yes: update `main` in the clone and make the one feature branch. No worktree.

---

# Part 1. The move. No number changes

### Task 1: The synthetic match and the toy data set

**Files:** create `scripts/_toy_coordination.py`; modify `tests/coordination/_fixtures.py`, `scripts/_toy_corpora.py`.

**Interfaces:** produces `make_coordination_match(...)` and `make_coordination_actions(frames)`, with the signatures of `tests/coordination/_fixtures.py` on the base, and `_coordination_toy(root) -> Path`.

- [ ] Move the synthetic match to `scripts/_toy_coordination.py`. `_fixtures.py` imports the two names from there, so no test of the library changes its import.
- [ ] Add `_coordination_toy`: two matches of 450 s with five outfield players, `idsse` with all players seen and `skillcorner` with `visibility_drop=0.02`. Write the ids in the real form of each provider (`PROVIDER_ID_KIND`). **One outfield player of the `idsse` match has no position in one frame,** as in the real files. So each stage and the parity test of task 22 read such a row.
- [ ] Run the files that import the fixtures: `git grep -l "_fixtures import" tests/coordination tests/scripts` gives the list. Expected: the same count of passed tests as on the base. Then the guard of ADR-140.

### Task 1a: The names that the scripts read are public (ADR-140)

It comes before each move, so no later task writes an old name. The text is in `names.patch`.

**Files:** modify `__init__.py`, `_columns.py`, `_compute.py` and `_config.py` of `silly_kicks/coordination/`, `silly_kicks/tracking/__init__.py`, `scripts/_coordination_corpus.py`, `_coordination_params_codegen.py`, `_coordination_reliability.py`, `derive_coordination_params.py`, `validate_team_coordination.py`, `docs/PRIVATE_CONSUMERS.md`; test `tests/coordination/test_config.py`, `test_public_surface.py`, `test_compute.py`, `tests/scripts/test_coordination_occlusion_periods.py`, `test_no_private_library_import.py`.

**Interfaces:** produces

| Private today | Public |
|---|---|
| `coordination._compute._result_from_signals` | `coordination.score_coordination_signals`, with the same signature |
| `coordination._config._merge_override(base, override)` | `CoordinationParams.with_override(override) -> CoordinationParams` |
| `coordination._columns.COVERAGE_COLUMNS` | `coordination.COORDINATION_COVERAGE_COLUMNS` |
| `tracking._provider_visibility.dead_ball_observed` | `tracking.dead_ball_observed`, the same function (task 11 reads it) |

No old name stays as an alias. `docs/PRIVATE_CONSUMERS.md` names no reader outside this repository for them.

- [ ] Write the tests first. `test_public_surface.py` expects the two names of `coordination`. `test_parameters_with_an_override_are_no_default` says what a caller of the new method gets:

```python
def test_parameters_with_an_override_are_no_default():
    changed = CoordinationParams.default().with_override({"max_stoppage_s": 20.0})
    assert changed.max_stoppage_s == 20.0
    assert changed.is_default() is False  # the caller chose the values
    assert CoordinationParams.default().is_default() is True
```

- [ ] Run them. Expected: the names are missing, and `AttributeError` for the method. With the method in the form of `_merge_override` the third line of the test is red: `is_default()` is still True.
- [ ] **The flag.** `default()` sets `_is_universal_default`, and `dataclasses.replace` keeps it. So `with_override` clears it, for an empty override too. `for_provider` starts from `CoordinationParams()`, which has no flag, and it stays so. **Who reads the flag:** `is_default()` alone, and no code of the library or of the scripts calls that. `==`, the hash and `params_token` leave it out (`compare=False`). So no number and no stored token changes.
- [ ] Rename, and write an `Examples` block for each new public name. Eleven old private imports take the public path that exists today. Seven are the `COORDINATION_*_METRIC_COLUMNS` of D3. Four are those of D1: `reliability_kind`, `CoordinationParams`, `detected_mask` and `residual_analysis_cutoff`.
- [ ] The list of the guard loses 15 pairs, and its ceiling goes from 249 to 234. `dead_ball_observed` never joins it. Later tasks take out 7 more: 4 of the old tuning study (task 2), `wrap_deg` (task 11) and 2 of the old gap rule (task 14). So the list ends at 227 in form 1.
- [ ] `docs/PRIVATE_CONSUMERS.md`: two rows say "Promote only if a cross-package consumer appears" of these names. They are older than ADR-140. The public names leave both rows.
- [ ] Run the changed test files by path on both pandas. Expected: all pass. Then the guard of ADR-140.

### Task 2: The old tuning study goes

It goes first, so that nothing of it is moved (7.2, form 1). The owner chose this form on 2026-12-31.

**Files:** delete `scripts/calibrate_coordination.py`, `tests/scripts/test_calibrate_coordination.py`, `tests/scripts/test_d2_layer_a_share_split_identity.py`, `tests/scripts/test_d2_share_split_readpath.py`, `tests/scripts/_fixtures/d2_calibration_golden.json`, `tests/scripts/_fixtures/regenerate_d2_calibration_golden.py`, `docs/research/tf58_team_coordination/calibration.json`. Modify `scripts/_coordination_params_codegen.py`, `scripts/_coordination_reliability.py`, `scripts/_coordination_corpus.py`, and the tests below.

**Interfaces:** produces `render_generated_params(derivation) -> str`, `generated_maps(derivation) -> tuple[str, dict, dict]` and `params_from_derivation(provider, derivation) -> CoordinationParams`. The parameter `calibration`, `calibration_moves`, `apply_move` and `_apply_calibration` go.

- [ ] Write the test first, in `test_coordination_driver_modules.py`: `test_params_from_derivation_equal_for_provider`. For each provider of the committed `derivation.json`, `params_from_derivation(p, d) == CoordinationParams.for_provider(p)`. Run it. Expected: it fails with `ImportError`.
- [ ] Remove the calibration from the codegen. `params_from_derivation` merges the entry of a provider with `with_override` (task 1a). `test_codegen_reproduces_the_committed_derivation_module` then calls `render_generated_params(derivation)`. It must give the committed module byte for byte. The gate of D2 did not clear in October, so no value moves.
- [ ] Take out the tests that name D2 alone: `test_codegen_applies_only_moved_selections_to_base_and_providers`, `test_calibration_moves_apply_only_when_the_confirm_gate_cleared`, `test_a_move_is_the_same_value_in_d2_and_the_codegen`, `test_d1_reduce_hands_its_artifact_to_d2`, `test_d2_reliability_over_folds_byte_identical_under_categorical`. In `test_h7_uses_one_preregistered_seed_and_k_in_both_drivers` the one driver stays. `test_coordination_reducers_on_real_tables.py` loses its import of the old tuning study.
- [ ] Take the name out of the registries: `_LEGACY_UNMIGRATED`, `test_input_contracts.py`, `test_no_private_library_import.py`, `test_provenance_wiring.py`, `test_corpus_registries.py`, `docs/PRIVATE_CONSUMERS.md`.
- [ ] `metrics.json` loses the two texts on D2 (`d2_gate_population`, `d2_objective_reconciliation`). `_METRICS_SCHEMA_VERSION` becomes `"tf58-metrics-3"`.
- [ ] Run each changed test file by path. Expected: all pass. `git grep -n "calibrate_coordination"` gives ADRs, the change log, old specs and old plans. It also gives `docs/c4/architecture.dsl` and its page until task 21, and the committed files of October until task 24. `.test_durations` keeps the names of the old tests: a CI run gives a new file when its gate asks for one. Then the guard of ADR-140.

### Task 3: D1 as stages

**Files:** move `scripts/derive_coordination_params.py` to `scripts/_coordination_derivation.py`, and `tests/scripts/test_derive_coordination_params.py` to `tests/scripts/test_coordination_derivation.py`. Modify `scripts/validate_team_coordination.py`, `tests/scripts/test_coordination_occlusion_reduce.py`, `tests/invariants/link_population_registry.py` (six entries with `scripts.derive_coordination_params:` and two with `scripts.validate_team_coordination:`), and the docstring of `silly_kicks/coordination/_kernels/_cluster_reference.py` that names the old module.

**Interfaces:** consumes task 2. Produces the functions of the stages `cutoffs`, `camera`, `signals`, `parameters`, `occlusion` and `derivation`. In this part they keep the rules of today:

- `cutoffs_match` is `pass_a_match`, `signals_match` is `pass_b_match`, `camera_match` is `occlusion_width_hist`, and `occlusion_match` is `occlusion_metrics`. The bodies move and do not change.
- `occlusion` runs with `_interim_params()`. **One place is not moved as it is:** D3 runs the camera test a second time with the final parameters today. One pipeline has one camera test (defect 13), so the curves of `metrics.json` come from the interim test until task 12. No run happens between the two tasks.
- `gap` does not exist yet. It comes in task 14.
- The unit of `occlusion` is a public match with the one camera of today. The camera joins the key in task 13.

- [ ] Write the tests first in `test_validate_team_coordination.py`:

```python
def test_the_stages_stand_in_the_order_of_the_spec():
    names = [s.name for s in d.PIPELINE.stages]
    assert names == ["cutoffs", "camera", "signals", "parameters", "occlusion", "derivation"]

def test_the_cutoff_of_a_provider_comes_from_all_its_matches():
    # each match has the same weight: two of three say 2.0. The middle of all 12 runs would say 1.0
    got = d.reduce_cutoffs({"skillcorner__1": _runs(10, hz=1.0), "skillcorner__2": _runs(1, hz=2.0),
                            "skillcorner__3": _runs(1, hz=2.0)})
    assert got["cutoff_hz"] == {"skillcorner": 2.0}
```

- [ ] Run them. Expected: `AttributeError: ... has no attribute 'PIPELINE'`.
- [ ] The list of the first test grows with the stages, red first each time: task 4 adds `metrics`, `stoppage` and `report` at the end, task 5 puts `numerics` before `report`, and task 14 puts `gap` before `signals`.
- [ ] Write the six stages. Each `ItemStage` reads `staged_flat_refs(ctx.data_root, ctx.params["dataset"])`, and `camera` and `occlusion` take the refs of `OCCLUSION_PROVIDERS` alone. `_load` is the one of the numerics gate in the patch.
- [ ] The pure reducers keep their tests. These tests go with the command line and the workers: `test_pass_a_resumes_before_load_and_excludes`, `test_pass_b_takes_its_cutoffs_from_every_pass_a_worker`, `test_pass_b_worker_with_a_provider_subset_combines_the_whole_corpus`, `test_reduce_refuses_a_dirty_tree`. `test_pass_a_refuses_discarded_visibility` stays, against `cutoffs_match`.
- [ ] **The link registry** names each function that reaches the private builder of the signals. The draft calls that builder in the camera test too, so its tree has four names more than the base: 283. The limit in `tests/test_link_population.py` is 287, and only the owner can raise it. The stages take the place of the old passes, so the eight names leave, and the new callers come in. The test prints them. A later task that changes a caller changes this list in the same step.
- [ ] Run both files, `test_coordination_occlusion_reduce.py` and `tests/test_link_population.py`. Expected: all pass. Then the guard of ADR-140.

### Task 4: D3 as stages

**Files:** modify `scripts/validate_team_coordination.py`, `scripts/_coordination_corpus.py`; create `scripts/_coordination_report.py`; test `tests/scripts/test_validate_team_coordination.py`, `test_reduce_categorical_safety.py`.

**Interfaces:** consumes `params_from_derivation`. Produces the stages `metrics`, `stoppage` and `report`, and:

```python
def store_tables(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame: ...     # one row for each table: "table", "data" (parquet bytes)
class StoredTables(Mapping[str, pd.DataFrame]):
    """The tables of many matches, from {unit key: frame of store_tables}. A table is read when a reader asks for it, all
    matches in sorted key order. Only the last one is held."""
def by_provider(units: Mapping[str, pd.DataFrame]) -> dict[str, StoredTables]: ...   # the same for the matches of each provider
def concat_categorical(parts: Iterable[pd.DataFrame]) -> pd.DataFrame: ...     # text columns with one sorted set of categories
def build_report(tables, stoppage_tables, occ_rows, prov) -> dict: ...         # tables by name, and no wide frame
def render_report(report) -> str: ...
```

- [ ] Write the test first: `test_the_report_gives_each_file_by_name`. The `FileSet` of `_report` on the toy has the six names of the table above, but for `camera_error.md`, which comes in task 19.
- [ ] Write a second one: `test_the_tables_of_a_match_come_back_as_they_were`. Two matches go through `store_tables` and `StoredTables`, and each table equals the frame that `split_tables` gives today, with the same values, columns and order. A parquet file gives a missing id as NaN, so the test compares values and not dtypes. A table that one match does not have gives the rows of the other. A table that no match has is no key.
- [ ] And two more. `test_a_unit_of_an_item_stage_can_store_them`: the frame goes through `for_each` and `read_shards`, the way of an `ItemStage`, and the table comes back. `test_the_hypotheses_read_stored_tables_as_frames`: `evaluate_hypotheses` and `liveness_block` give the same from a `StoredTables` as from the frames.
- [ ] Run them. Expected: they fail, because the stage and the names do not exist.
- [ ] Move the report. `stage_timing` goes from `metrics.json`: the store keeps the time of each unit (2.1). `population` holds the counts of matches for each stage and provider, from `done_results`, and no time.
- [ ] **Each table apart.** `metrics_match` gives `store_tables(split_tables(match_tables(...)))`. `stoppage_match` gives the tables that `stoppage_leg` reads in the same form, each with its column `stoppage_mode`. `evaluate_hypotheses`, `build_constructs_report` and `liveness_block` take a mapping today, so they read a `StoredTables` with no change. The stoppage tables are read after the others. "The memory" says why.
- [ ] The tables of all matches stay categorical in the reduce. `concat_categorical` in `_coordination_corpus.py` holds the rule of `_read_concat_categorical`. It makes the text columns of a part categorical before it takes the next part. On pandas 3 a text column has the dtype `str`, and the rule holds there too. `test_d3_reduce_byte_identical_object_vs_sorted_categorical` tests it. The tests of `test_reduce_categorical_safety.py` on the combine move to it. The bytes of a table are read through `scripts/_parquet_bytes.py`, the one door for them (`test_parquet_bytes.py`). The rule of `test_reduce_categorical_safety.py` on each `groupby` of the coordination scripts (`observed=True`) stays.
- [ ] These tests go with their code: `test_stage_timing_summarises_the_combined_passes`, `test_reduce_includes_the_stage_timing_summary`, `test_reduce_refuses_a_missing_pass`, `test_reduce_refuses_shares_computed_with_different_params`, both `test_params_resolver_*`, both `test_calibrated_width_*`, both `test_pass_metrics_*`, `test_reduce_refuses_a_dirty_tree`.
- [ ] `test_driver_inlines_no_hypothesis_threshold_literal` stays and reads `_coordination_report.py` too.
- [ ] Run both files. Expected: all pass. Then the guard of ADR-140.

### Task 5: The numerics gate as a stage

**Files:** move `scripts/validate_coordination_numerics.py` to `scripts/_coordination_numerics.py`, and its test file to `tests/scripts/test_coordination_numerics.py`; modify `scripts/validate_team_coordination.py`.

**Interfaces:** produces `numerics_match(loaded, params, n_surrogates) -> DataFrame` and `reduce_numerics(agg) -> dict`. Both have the body of today.

- [ ] Move the pure functions with their tests. The tests of the map pass and of the workers go. The bars inside the gate change in task 18 and not here.
- [ ] Add the stage `numerics`. The report writes `numerics_noflip.json` with `no_flip`, the sums and the input contract.
- [ ] Run the file. Expected: all pass. Then the guard of ADR-140.

### Task 6: What the stage contract does now

**Files:** modify `scripts/_coordination_corpus.py`, `scripts/_coordination_occlusion.py`, `scripts/_coordination_params_codegen.py`; delete `tests/scripts/test_coordination_worker_combine.py` and `tests/scripts/test_coordination_preflight.py`. The tests that name a function that goes:

| File | What happens |
|---|---|
| `tests/scripts/test_coordination_corpus_visibility.py`, `test_write_worker_partial_by_variant.py` | They go. They test only functions that go |
| `tests/scripts/test_reduce_categorical_safety.py` | It stays. Its three imports of the workers go, after task 4 moved its tests |
| `tests/scripts/test_frames_form.py` | The one test on `load_match_ids` goes. `corpus_source` leaves `_SOURCES`, and `_coordination_corpus` leaves `_DRIVERS_WITH_FRAMES`. Nothing takes its place: that list holds the scripts that import a loader of the pining corpus and call `for_each`, and the pipeline does neither |
| `tests/scripts/test_script_class_switches.py` | The one test on `visibility_preflight` goes |
| `tests/scripts/test_coordination_driver_modules.py` | `test_corpus_source_slices_providers_and_wraps_pining` goes |
| `tests/scripts/_corpus_load_rules.py`, `test_corpus_driver_resilience.py`, `test_provenance_wiring.py`, `test_compute_contract.py`, `_script_population.py` | The names `run_pass`, `add_common_args`, `corpus_source` and `_coordination_corpus` go, with the comments that explain them. `coordination_corpus_drivers` goes too: its two readers are the two test files that this task deletes |
| `docs/context/tracking-metrics.md` | The line on the workers goes |

The label of the matches stays, and the functions around it go. `corpus_visibility` is a `Param` of the pipeline with the choices `public` and `sc_extended`. Its `DriverSpec` gives it: `base_args=("--corpus-visibility", "sc_extended")` (task 7).

- [ ] Take out of `_coordination_corpus.py`: `_split_providers`, `add_common_args`, `load_match_ids`, `run_params_token`, `expected_corpus`, `corpus_visibility_label`, `visibility_preflight`, `write_worker_partial`, `_worker_manifest`, `write_worker_partial_by_variant`, `combine_workers`, `read_declared_exclusions`, `assert_exclusions_declared`, `corpus_source`, `StageTimer`, `list_matches`, `run_pass`, `table_pairs`, `add_params_args`, `params_resolver`, `read_artifact`. `params_token` stays, because task 12 uses it.
- [ ] `match_tables` loses `timer` and `variants`: only the clock and D2 used them. `variant` stays as a column with the value `base`, because the readers of the tables name it.
- [ ] Take out `calibrate_width` and `write_generated_params`, which have no caller.
- [ ] **Before the pre-flight goes,** show that staging does its work: `git grep -n "assert_detection_aware_visibility" scripts/materialize_tc3_frames.py` gives the call. If it does not, stop and tell the supervisor.
- [ ] `_coordination_corpus` leaves `_NOT_A_PIPELINE` of `test_compute_contract.py`: it calls no `for_each` now.
- [ ] Run `ruff check` on the changed files. Expected: no unused import. Then run by path each file of `tests/scripts/test_coordination_*.py`, and each file of the table that stays. `git grep -w` for each deleted name gives no line in `scripts/` and `tests/`, but for two names that other files define for themselves: `list_matches` in 13 other scripts, and `_worker_manifest` in `test_run_signoff_upstream_provenance.py`. Then the guard of ADR-140.

### Task 7: The pipeline in the registries, and the list of the matches

**Files:** modify `scripts/hf_jobs/registry.py`, `scripts/hf_jobs/datasets.toml`, `scripts/hf_jobs/datasets.lock.json`, `scripts/hf_jobs/campaigns/refit.toml`, `scripts/_toy_corpora.py`, `tests/scripts/test_compute_contract.py`, `tests/scripts/hf_jobs/test_datasets_lock.py`; create `tests/scripts/test_parity_validate_team_coordination.py`.

**Interfaces:** produces the `DriverSpec` `validate_team_coordination` (certification `rebaseline`, folder `docs/research/tf58_team_coordination`) and the data set `coordination`.

- [ ] Write the parity test first, on the form of `test_parity_validate_coordination_numerics.py` in the patch. One worker in one job and two workers in two jobs give the same bytes. `n_matches` of the numerics is 2, and at least one surrogate percentile was compared. Mark it `slow`. Run it with its literal path. Expected: it fails, because `TOY_BUILDERS` has no entry.
- [ ] Add the toy entry, with `--n-surrogates 19` and `--n-boot 20`.
- [ ] Take the three names out of `_LEGACY_UNMIGRATED`, and add the `DriverSpec`. Its `outputs` are the five files of the folder, and not the generated module.
- [ ] Its `base_args` give the label of the matches. Write the test first: `test_the_label_of_the_coordination_run_is_that_of_its_data_set`. The label `sc_extended` belongs to a data set whose declared `provenance` is `extended`. Without `base_args` the launch would fail, because the parameter has no default.
- [ ] Add `[datasets.coordination]`: `of = "tracking"`, `raw = "restricted"`, `provenance = "extended"`, "the 966 matches with tracking frames: validate_team_coordination".
- [ ] Write the list of matches from the lock file alone: each unit of `tracking` whose provider is `skillcorner`, `gradientsports` or `idsse`. Then `python -m scripts.hf_jobs datasets record coordination --match-ids-json <file>`. It needs no network. Expected: 895, 64 and 7 matches, 966 in all, and 1,342 new lines.
- [ ] Add its count and its hash to `_LISTS` in `test_datasets_lock.py`.
- [ ] Add the campaign entry: `job = "validate_team_coordination"`, `tier = "owner"`, `dataset = "coordination"`, `variants = ["default"]`. Add the eight entries of "The memory" to `[campaign.peak_rss_by_stage]`, with the measured numbers in the comment.
- [ ] **The count of jobs, with no network and no token:** `_nshards(units, c.units_per_job, c.max_shards)` of `scripts/hf_jobs/driver.py`, with `c = load_campaign("scripts/hf_jobs/campaigns/refit.toml")`. For 966, 71, 14 and 7 units it gives 12, 4, 1 and 1. The units of each stage come from the new list in the lock file. Write the counts into the build record. Expected: the counts of "The memory".
- [ ] No `launch --dry-run` here. It refuses a tree with uncommitted edits, it shows the first stage alone, and it reads the Hub with the token.
- [ ] Run `test_compute_contract.py`, `test_datasets_lock.py`, `test_dataset_read_audit.py`, `tests/scripts/hf_jobs/test_visibility_blind_gate.py` and the parity test by path. Expected: all pass. Write down the time of the parity test for its `slow` mark (ADR-023).

### Task 8: The proof that the move changes no number

**This task runs on the DGX and reads one match of each provider.** The owner's yes of task 0 covers it. Before the first act a message goes to the supervisor, and the work waits for the answer. The read of the public match is the one that 4.2 names.

- [ ] Write one script in scratch. It imports the old modules from a copy of the base and the new ones from the build. It runs in a folder of its own, at the lowest priority and with no token. It reads the staged files of the three matches that stand on the DGX. It fetches nothing. Its hash goes to the supervisor with the message.
- [ ] **The reduce on the stored rows of October:** the new functions give the 128 committed values of `derivation.json` again. Expected: 128 of 128 equal.
- [ ] **Each unit function on three matches,** one of each provider: the cutoffs, the signals, the widths, the camera test with the interim and with the final parameters, the metrics, the stoppage tables and the numerics. Expected: `pandas.testing.assert_frame_equal(old, new, check_exact=True)` for each. Where the old function refuses, the new one refuses with the same words: that is the stoppage table of Gradient Sports (defect 4).
- [ ] Write the result into the build record, with the hash of the script. A difference stops the work. Only the words "equal" and "not equal" with the names of the tables leave the DGX.

---

# Part 2. The changes. Each test is red first

### Task 9: One reading of the frame rate (8, defect 11)

**Files:** modify `silly_kicks/_missing.py`. Modify under `silly_kicks/tracking/`: `preprocess/_smoothing.py`, `preprocess/_velocity.py`, `preprocess/_savgol.py`, `_ball_contact.py`, `_elastic_sync.py`, `_ghost_gk.py`. Modify `silly_kicks/coordination/_windows.py`, `_signals.py` and `_series.py`, `silly_kicks/corners/_keeper.py`, `silly_kicks/spadl/_restart_kicks.py` and `scripts/_toy_coordination.py`; create `tests/test_frame_rate.py`.

**Interfaces:** produces, in `silly_kicks/_missing.py`:

```python
def frame_step(frame_rate: np.ndarray, times: np.ndarray) -> float: ...
def frame_rate(frames: pd.DataFrame) -> float: ...        # one period: the first valid rate, else 1 / middle step, else NaN
def frame_rates(frames: pd.DataFrame) -> np.ndarray: ...  # the rate of the row's own game and period
def require_rate(rate, where: str): ...                   # refuses NaN by the name of the function
```

- [ ] Write the eight tests of the patch in `tests/test_frame_rate.py`. One is `test_each_game_of_a_table_is_read_at_its_own_rate`: a table with a match at 25 Hz and one at 10 Hz gives each player the speeds that the match gives alone. Run them. Expected: that one fails on the numbers. Each other one fails where the table of 8 shows a change. A case with no change there passes before too, and the build record names it.
- [ ] Write the four functions, and let each reader of the table in 8 call them. Freeze frames give no rate from their times (`speed_source` is `unavailable`).
- [ ] **One line of the synthetic match changes:** its `speed_source` is `None` and no more `"unavailable"`. That word names a freeze frame, and such frames give no rate now. Six cases of `tests/test_frame_rate.py` are red without this line.
- [ ] The docstring of each reader says what it does with a missing rate.
- [ ] **A check on a real slice.** On the committed half `tests/datasets/tracking/idsse_half/frames.parquet`, `smooth_frames` and `derive_velocities` of the base and of the build give equal tables. It stands in for the case of `test_idsse_half_repro.py` that nobody runs. The result goes into the build record.
- [ ] Run `tests/test_frame_rate.py`, `tests/tracking/preprocess/test_empty_frames.py`, `tests/tracking/test_ball_contact.py`, `tests/corners/test_keeper.py` and each file that `git grep -l "frame_rate" tests/coordination tests/spadl` gives. Expected: all pass on both pandas.
- [ ] Run the 11 `e2e` cases of the second row by path, on the PC. Expected: 11 passed and none skipped.

### Task 10: A public bar for each construct (5.3, 5.4, defect 6)

**Files:** modify `silly_kicks/coordination/_config.py`, `_compute.py`, `_columns.py`, `_provider_params_generated.py`, `scripts/_coordination_params_codegen.py`; test `tests/coordination/test_detection_gate.py`.

**Interfaces:** produces the field `CoordinationParams.min_observed_fraction_by_construct: Mapping[str, float]`, the method `own_bars(family: str, construct: str) -> Mapping[str, float]`, `OWN_BAR_FAMILIES`, and the word `partly_scored` in `COORD_SOURCE_VALUES`. The name of an entry is `column=<metric>|level=<level>|signal_a=<signal>|signal_b=<signal>|axis=<axis>` for a pair, and `column=<metric>|axis=<x or y>` for the stretch.

- [ ] Write these tests of the patch: `test_a_metric_with_a_lower_bar_of_its_own_keeps_its_value_alone`, `test_the_surrogate_columns_keep_the_family_bar`, `test_a_lower_family_bar_opens_the_whole_family`, `test_a_part_of_a_window_keeps_the_family_bar`, `test_a_bar_for_a_metric_that_has_none_is_refused`, `test_the_switch_times_test_the_bar_of_the_switch_rate`.
- [ ] Add one more, for review focus 4:

```python
def test_a_later_change_of_the_dict_changes_no_parameter():
    bars = {"column=coord_rsi_mean_m|axis=x": 0.3}
    params = CoordinationParams(min_observed_fraction_by_construct=bars)
    bars["column=coord_rsi_mean_m|axis=x"] = 0.9
    assert params.min_observed_fraction_by_construct["column=coord_rsi_mean_m|axis=x"] == 0.3
```

- [ ] Run them. Expected: `TypeError: ... unexpected keyword argument 'min_observed_fraction_by_construct'`, and the last test of the patch fails on its rows.
- [ ] Write the field, its check and the gate. The gate opens at the lowest bar of the row. An entry counts only where it is lower than the bar of its family. `rsi_switch_times` gives no row for a half below the bar of the switch rate.
- [ ] `test_the_bars_of_the_constructs_are_written_and_pass_the_line_limit` (codegen): the module with entries passes `ruff check` and `ruff format --check`. The committed module gets the empty field.
- [ ] Run `tests/coordination/test_detection_gate.py`, `test_config.py`, `test_compute.py` and `test_report.py`, and `tests/scripts/test_coordination_driver_modules.py`. Expected: all pass on both pandas.

### Task 11: The rule of the bars (5.2, defects 1 to 4)

**Files:** create `scripts/_coordination_bars.py`, `tests/scripts/test_coordination_bars.py`; modify `scripts/_coordination_occlusion.py`, `scripts/_coordination_derivation.py`, `scripts/_coordination_thresholds.py`, `scripts/validate_team_coordination.py`, `tests/scripts/test_coordination_occlusion_periods.py`.

**Interfaces:** produces `without_bars(params) -> CoordinationParams`, `judge(rows, column, kind) -> dict`, `judge_all(rows) -> dict[str, dict]` and `derive_bars(rows) -> dict[str, dict]`. The rows are those of the stage table, for one camera. The rule judges possessions and halves together (5.2). A result has `bar`, `cause`, `family`, `rows` and `matches` by tenth, and `one_match_out`.

- [ ] Write the twelve tests of `test_coordination_bars.py` from the patch, and `test_a_camera_that_hides_nobody_changes_no_value` and `test_each_row_is_compared_with_itself_and_none_is_withheld` in `test_coordination_occlusion_periods.py`. Run them. Expected: `ModuleNotFoundError` for the first file, and errors above 0 for the first of the two others.
- [ ] **A camera hides only a player who has a position.** The file is empty in a row with no position. `fov_mask` counts such a row as not hidden. The hidden copy leaves it empty, and no line starts or ends there (`_interp_masked`). Before the change the camera test took such a row for a hidden player. It judged rows in which the camera hid nobody, and it compared a run with a hole against a run with none.
  - `test_a_camera_that_hides_nobody_changes_no_value` has the real mask at 105 m, and one outfield row of its match has no position. `test_a_row_with_no_position_stays_empty_and_no_line_starts_there` has two cases: no position at all, and no `y` alone. Write them first. `merged.patch` has the tests and the code, and all three cases were red first.
  - Measured on a made match of 300 s with one such row, under a camera of 105 m: 4,183 of 16,210 rows had an error before the change, and none has one after it. Then six made matches under a camera of 45 m, against the bars with no such row. With 2 such rows in each match 233 of 384 bars were lower, and with 20 it was 142. After the change no bar differs. What it does on the real matches is not measured.
- [ ] Add for review focus 2: `test_a_team_that_the_camera_never_sees_has_no_share`. Hide each row of one team. `occlusion_match` gives rows whose `share` is missing or 0, raises nothing, and `derive_bars` gives 1.0 for each construct.
- [ ] Write the rule with the numbers `OCCLUSION_ERROR_LIMIT = 0.5`, `OCCLUSION_MIN_ROWS_PER_MATCH = 10` and `OCCLUSION_INTERVAL_SEED = 20261231` in the thresholds file.
- [ ] `occlusion_match` scores the hidden match as production does: `detected_override=mask`, `without_bars(params)`, and a join on the keys of the table with `validate="one_to_one"`.
- [ ] The providers of the two studies with a truth come from the library: `OCCLUSION_PROVIDERS = tuple(p for p in TF58_PROVIDERS if p not in DETECTION_AWARE_PROVIDERS)` and `STOPPAGE_PROVIDERS = tuple(p for p in TF58_PROVIDERS if dead_ball_observed(p))`. The test `test_each_study_with_a_truth_runs_on_the_providers_that_have_one` was red first in the patch.
- [ ] A tenth is named by its lower edge in `metrics.json` too.
- [ ] Run the three files. Expected: all pass on both pandas. Then the guard of ADR-140. `wrap_deg` leaves its list.

### Task 12: The camera test after the parameters (3.1, defect 13)

**Files:** modify `scripts/_coordination_derivation.py`, `scripts/validate_team_coordination.py`; test `tests/scripts/test_coordination_derivation.py`.

**Interfaces:** `parameters_record(...) -> dict` holds each parameter but the bars, for the base and for each provider. `derivation_record(parameters, occlusion_rows) -> dict` adds the bars. Each occlusion row has the column `params_token`: `params_token((camera,), params_for)` of the parameters that scored it.

- [ ] Write the test first:

```python
def test_a_camera_test_with_other_parameters_is_refused():
    parameters = _parameters(cutoff_hz=0.89)
    rows = _occ_rows(camera="skillcorner", params=_params(cutoff_hz=0.40))
    with pytest.raises(ValueError, match="skillcorner.*other parameters"):
        d1.derivation_record(parameters, rows)
```

- [ ] Run it. Expected: it fails, because nothing compares the two.
- [ ] Write the check. The same check stands on `signals`: its rows hold `cutoff_hz`, and `parameters_record` refuses another value. The check on `max_detection_gap_s` comes with the stage `gap` in task 14.
- [ ] `metrics.json` takes its curves from the stage `occlusion`. The interim parameters stay the base of `cutoffs` and `signals` alone.
- [ ] Run the two test files. Expected: all pass.

### Task 13: One camera for each provider (6.4, point 7, form 1)

**Files:** modify `scripts/_coordination_occlusion.py`, `scripts/_coordination_derivation.py`, `scripts/validate_team_coordination.py`, `scripts/_coordination_thresholds.py`; test `tests/scripts/test_coordination_derivation.py`, `tests/scripts/test_coordination_driver_modules.py`.

**Interfaces:** produces

```python
def possession_share(frames, windows, seen: np.ndarray, *, keeper: bool = False) -> float | None:
    """The mean over the possessions of the seen part of all outfield positions of both teams, or of the positions of
    the goalkeepers. No possession: None."""
def mean_share(shares, keepers) -> dict:    # Seen, from the shares of the matches of a provider
def camera_width(curve: Mapping[float, float], share: float | None) -> tuple[float | None, str | None]:
    """The width where the curve reaches the share, on a straight line between two steps, or None and the reason."""
def reduce_camera(rows: pd.DataFrame, seen: Mapping[str, Mapping]) -> dict[str, dict]:
    """{provider: Width}, from the shares of the public matches at each width."""
def provider_bars(bars: Mapping[str, dict]) -> dict[str, dict[str, dict[str, float]]]:
    """{"base" or provider: {"min_observed_fraction": {family: bar}, "min_observed_fraction_by_construct": {name: bar}}}."""
```

- [ ] Write the tests first:
  - `test_each_possession_counts_once`: a possession of 100 frames with all seen and one of 10 frames with none seen give 0.5, and not 0.91.
  - `test_frames_outside_the_possessions_do_not_count`.
  - `test_the_width_lies_on_a_line_between_two_steps`: the curve `{40.0: 0.5, 45.0: 0.7}` and the share 0.6 give 42.5.
  - `test_a_share_outside_the_curve_gives_no_width`: below and above, `None` and a reason that names the share.
  - `test_a_provider_with_no_events_has_no_width` (review focus 1): `n_without_events` equals `n_matches`, `share` is `None`, and the record says "no match with events".
  - `test_the_goalkeeper_has_a_share_of_its_own`: all outfield positions of a possession of 100 s are seen, and the goalkeeper for 25 s. The shares are 1.0 and 0.25.
  - The goalkeeper share of the camera stands beside the real one, in the test of the width: with 0.1 at 40 m and 0.4 at 45 m a camera of 42.5 m has 0.25, and the real one is 0.15. A camera with no width has none.
  - `test_the_base_takes_the_higher_bar_of_the_two`: 0.3 and 0.6 give 0.6. An entry of one provider alone is no entry of the base (review focus 5).
  - `test_a_provider_with_no_width_gets_no_bar_below_one`.
  - `test_the_bar_of_a_family_is_the_highest_of_its_constructs`: under the camera of a provider the constructs of a family have 0.3 and 0.8, so its family bar is 0.8. One construct with 1.0 gives 1.0.
  - `test_the_base_takes_the_higher_family_bar_and_idsse_has_the_base`: 0.8 and 0.9 give 0.9 for the base and for IDSSE. Each of the two providers keeps its own.
- [ ] Run them. Expected: `AttributeError` for each new name.
- [ ] Write the seven steps of 6.4. The possessions come from `possession_windows_from_actions`. The widths are `_WIDTH_GRID`, 10 to 105 m in steps of 5 m.
- [ ] `cutoffs_match` adds two rows, the share of the match and its goalkeeper share. `camera_match` gives both for each width. The stage `occlusion` has a unit for each public match and each camera, with the parameters of that camera's provider. A camera with no width gives `None` as its result.
- [ ] **`cutoffs_match` ends a run at a row with no position.** Write `test_pass_a_splits_a_run_at_a_row_with_no_position` first. One such row in a run of 600 gives two runs, of 500 and 99. Before the change the whole half of that player gives no cutoff, and nothing says so. `merged.patch` has the line and the test.
- [ ] **A row with no position in the two shares.** In a public match it counts as seen, because no camera hides it (task 11). So such a row takes nothing from the share at any width. On the made match of task 11 the shares at four widths are the same with and without it. In a match of a real provider the player counts as not seen, because nobody saw the player there. `docs/research/bridge-frames/README.md` has the counts: 97 to 1,853 rows for each public match, of about 3.2 million. In these matches the ball has a position in each row.
- [ ] `OCCLUSION_OUTFIELD_RATE` and `calibrate_width_from_hist` do not go into the build. **What the new camera replaces goes too:** `calibrate_width` and `detection_rates`, the quantity `gk_rate` over all moments, and the fixed number 0.196 beside it. `test_calibrate_width_hits_target_rate` goes with them.
- [ ] `for_provider()` gives the entries of the provider. Where the provider has a lower entry than the base, the merge by key does it. The test asserts it for both providers.
- [ ] Run the files. Expected: all pass on both pandas. Then the guard of ADR-140.

### Task 14: The gap that ends the run of a player (6.1, point 4, form 1)

**Files:** create `silly_kicks/coordination/_gaps.py`, `scripts/_coordination_gaps.py`, `tests/scripts/test_coordination_gaps.py`; modify `silly_kicks/coordination/__init__.py`, `silly_kicks/coordination/_signals.py`, `scripts/_coordination_thresholds.py`, `scripts/_coordination_derivation.py`, `scripts/validate_team_coordination.py`, `silly_kicks/coordination/_config.py`, `silly_kicks/coordination/_compute.py`, `silly_kicks/tracking/preprocess/_butterworth.py`; test `tests/coordination/test_detection_gate.py`, `tests/tracking/test_preprocess_butterworth.py`, `tests/scripts/test_no_private_library_import.py`. Form 1 adds to these `tests/coordination/test_public_surface.py`, `tests/test_public_api_examples.py`, `tests/id_gate/_inputs.py`, `tests/id_gate/missing_value_line_b.txt`, `tests/id_gate/test_missing_value_gate.py`, `tests/id_gate/test_key_spelling_gate.py`, `tests/id_gate/test_flag_gate.py` and `tests/tracking/test_keeper_position_reader_gate.py`.

**Interfaces:** produces

```python
DETECTION_GAP_CANDIDATES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0)   # thresholds
DETECTION_GAP_ERROR_LIMIT = 0.26      # 15 degrees, half a bin of the phase histogram
DETECTION_GAP_MIN_GAPS = 10           # gaps of a match in a band; a convention
def detection_gap_errors(frames, *, params, candidates_s) -> pd.DataFrame:   # public, silly_kicks.coordination (form 1)
    """One match in which each player is seen, with a flag `seen` for the rows that a camera shows.
    One row for each axis and candidate: [axis, candidate_s, n_gaps, error, swing]."""
def detection_gap_rule(bands: pd.DataFrame, no_width: Mapping[str, str]) -> dict:    # no_width: {provider: reason}
```

- [ ] Write the tests first, on made matches with one sine for each player:
  - `test_many_short_gaps_do_not_hide_a_long_one_that_fails` (6.1): many nearly exact gaps up to 1 s and ten gaps of 4 to 5 s that are far off. The answer is 4.0, and the pool of all gaps up to 5 s would pass.
  - `test_the_band_of_a_candidate_holds_the_gaps_above_the_one_before`: a gap of exactly 1.0 s stands in the band of 1.0, and one of 1.04 s in the band of 1.5.
  - `test_a_band_must_pass_on_both_axes_and_with_each_camera`.
  - `test_a_band_with_fewer_than_five_matches_ends_the_search`, and with no gap in any match (review focus 3): the result is the candidate before it, and the reason is "no estimate".
  - `test_no_band_passes_keeps_half_a_second`: 0.5 and a reason.
  - `test_a_camera_with_no_width_keeps_half_a_second_for_all`: one camera has a width and passes each band, and the other has none. The result is 0.5 s. The record names the camera and the reason, and it holds the bands of the first one. **If no camera has a width,** the table of the bands is empty: 0.5 s, both reasons, and no error.
  - `test_the_shortest_result_with_one_match_out_counts`.
  - `test_a_row_with_no_position_splits_its_own_run_alone`: one outfield row with no position, for a player who is seen, for the hidden player outside a gap, and inside a gap. The swing and the counts stay. Only the gap that goes over such a row does not count. Without the split, the swing of the whole match is NaN.
  - `test_a_match_with_no_number_does_not_count`: seven matches, and some have enough gaps at 4 s and a missing error or swing. With one such match the answer stays 20.0. With three it is 3.0, with the reason "no estimate" and the count 4.
  - `test_candidates_that_do_not_rise_are_refused` (form 1): `(2.0, 0.5)`, `(0.5, 0.5)` and `(0.0, 1.0)` give a `ValueError` that names the argument.
  - `test_the_goalkeeper_and_a_stoppage_do_not_count`: a gap of the keeper, and a hidden position inside a stoppage of 30 s, change nothing.
  - `test_the_swing_of_a_sine_is_its_height`: a height of 12 m gives 12 m, within 1%.
- [ ] Run them. Expected: `ModuleNotFoundError`.
- [ ] **A row with no position ends the run of its player, in both forms.** The signals do that (`_split_at_blanks`, ADR-143, point 7), so the measure calls the same function. A gap over such a row has no truth, and it does not count.
- [ ] **A match counts in a band only with a number** (steps 7 and 8 of 6.1): ten gaps or more, and an error and a swing that are not missing. A match can have ten gaps and no error if each run around them is too short for the filter.
- [ ] **A camera with no width counts as "no estimate"** (the ruling of the supervisor on step 7). A gap that was never tested with the filter of a provider does not ship for it. The result is one value for all, so 0.5 s stays for all.
- [ ] **The library measures the gap** (form 1, steps 2 to 6 of 6.1). The text is in `gap.patch`.
  - `_read_run` in `_signals.py` is the one way to read a run: it fills the gaps with a straight line, and then it filters. `_resample_runs` and `detection_gap_errors` both call it. The signals of each made match of the tests stay equal to the last bit.
  - The runs are those of the library (`_split_at_blanks` with 25 s).
  - The candidates must be positive and rise, because each band starts at the candidate before it. Another order is a `ValueError`.
  - The check of the ids comes first (`require_typed_ids`), and the function uses the table that comes back. A row with no period or no time is left out with a `CoordinationCoverageWarning`, as in `period_windows`.
  - The gates on ids and on missing values call each public function. So `tests/id_gate/_inputs.py` gets an input, and `missing_value_line_b.txt` gets two lines for that row. `test_keeper_position_reader_gate.py` gets one line: the function reads outfield players alone. Three pinned counts change, because there is one public function more: 962 to 964 in `test_missing_value_gate.py`, 650 to 651 in `test_key_spelling_gate.py`, and 188 to 189 in `test_flag_gate.py`.
  - Expected: on the made matches of the draft the result equals `gap_bands` of `merged.patch` to the last bit.
- [ ] `gap_match` in the script gives the flag `seen` from the camera, and the cutoff of the provider whose camera it is: `dataclasses.replace(params, butterworth_cutoff_hz=...)`. The candidates are `DETECTION_GAP_CANDIDATES`. Steps 1 and 7 to 10 of 6.1 stay in the script, in `detection_gap_rule`.
- [ ] Add the stage `gap` between `camera` and `signals`. `signals_match` builds with this gap, and its rows hold `max_detection_gap_s`. `parameters_record` refuses rows with another gap: `test_signals_with_another_gap_are_refused`, red first. The test of the order from task 3 gets the name `gap`, red first too.
- [ ] `max_detection_gap_rule`, `_bridge_rmse`, `_position_noise_rms`, `_reduce_max_gap` and their tests go. The rule of twice the noise has no reader then.
- [ ] **The library loses what that rule read.** `residual_analysis_noise_rms` in `_butterworth.py` had `_position_noise_rms` as its one reader. It is in no public list, and `docs/PRIVATE_CONSUMERS.md` does not name it. It goes with its two tests and its line in `test_no_private_library_import.py`. `_residual_curve` and `_winter_intercept` were cut out of `residual_analysis_cutoff` for these two readers. They go back into it. `_RESAMPLE_OVERWRITE` in the same file has no reader and goes. Expected: the cutoffs of 40 made signals are the same to the last bit, before and after.
- [ ] **The library:** the gates of the cluster and of team synchrony learn the bars by construct. `OWN_BAR_FAMILIES` gets the source columns of the two families, and the check of a name knows their columns. The names have the form of `CONSTRUCT_KEY_COLS` for those tables.
- [ ] Write its test first, in `test_detection_gate.py`: `test_the_cluster_and_the_team_synchrony_read_a_bar_of_their_own`. With an entry of 0.5 and a share of 0.6 that metric has a value. The other metrics of the row do not, and the word is `partly_scored`. The word of the entropy is `scored` only if the entropy itself has the entry. Before the change the entry is refused by name. So `column=coord_rho_group_mean|axis=x` leaves the names that `test_a_bar_for_a_metric_that_has_none_is_refused` holds, and one of the spectral family takes its place.
- [ ] `_construct_bars` lets these two families through too. The test `test_each_construct_has_its_bar_and_each_family_the_highest_of_its_own` holds the old rule. It expects their two entries now, red first.
- [ ] **What a longer gap does to a row that is fully seen.** One made match of 30 minutes, 5% of the samples hidden in gaps of 2 s, and only the rows with a share of 1.0:

| Rows with a share of 1.0 | Values that change from 0.5 s to 5 s | Middle error against the truth, 0.5 s | 5 s |
|---|---|---|---|
| `coord_rp_mean_deg` of two players on a possession | 31,392 of 31,392 | 30.4° | 0.08° |
| `coord_rho_group_mean` | 196 of 196 | 0.0026 | 0.00001 |
| `coord_team_sync_pearson_r` | 30 of 30 | 0.49 | 0.08 |
| `coord_rho_group_sampen` | 37 of 39 | 0.62 | 0.07 |
| `coord_team_sync_cross_sampen` | 12 of 12 | 0.32 | 0.21 |
| each metric on the signals of a team | none | | the same |

  **The two entropies do not keep the same rows.** `coord_rho_group_sampen` has 47 values with 0.5 s and 46 with 5 s, and 39 rows have both. `coord_team_sync_cross_sampen` has 19 and 14, and 12 rows have both. The table compares the rows that have both. Each other metric of the table keeps its rows.

  These are made numbers. They show the direction and not the size on a real match. By default the library scores two players on whole halves alone (`dyad_windows="period"`). A half that is fully seen has no gap, so those rows do not change.
- [ ] The docstring of `max_detection_gap_s` says this, the entropies too. The docstring of `compute_coordination_series` names the two series that read the gap and have no bar.
- [ ] Run the files. Expected: all pass on both pandas. Of the three files of `tests/id_gate` only the cases run that `guard_cases.py` selects, without the `slow` ones, with `detection_gap_errors` in `NEW_NAMES`. In scratch this choice over all seven gate files there gave 43 cases in 4 minutes. Then the guard of ADR-140. With form 1 its list does not get longer. `residual_analysis_noise_rms` and `butterworth_min_length` of D1 leave it.
- [ ] **Before the question on the early CI:** run the checks of its lint job: `ruff check`, `ruff format --check` and `pyright`, as in task 23. Expected: 0 errors. Then run by path the test files that the tasks 15 to 22 name, as far as they exist by now. Run them on pandas 2 and without the `slow` cases. Then run the files on the documents that task 21 names. A red one goes on a list with its cause and with the task that ends it.
- [ ] **The question `Early CI`, directly before the commit.** Its text goes to the supervisor first, with its hash. It names one test commit of this tree on a throwaway branch, its push, and one draft pull request that nobody merges. It has the message of the commit, the list of the files and the lines by group. **It names each test that may be red, and why.** It says that no final review of the whole change stands before this commit, because the build is not at its end. It says that this commit is not one of the two commits of the cycle.
- [ ] After the yes: the commit, the push and the draft pull request. The build goes on with task 15 while the CI runs. Expected: green, but for the tests of that list. **A red outside the list stops the line,** and the supervisor hears it with its cause before any repair.
- [ ] After a no: the `slow` tests run in the full CI of act 2 alone.

### Task 15: The gap inside one possession (6.2, defect 5, point 5)

**Files:** modify `scripts/_coordination_hypotheses.py`, `scripts/_coordination_derivation.py`, `scripts/_coordination_thresholds.py`; tests `tests/scripts/test_coordination_driver_modules.py`, `tests/scripts/test_coordination_derivation.py`.

**Interfaces:** produces `gaps_decided_right(frames, actions, gaps, *, params, step_s) -> dict[float, float]`, `POSSESSION_GAP_GRID` (0.2 to 25.0 in steps of 0.2), `POSSESSION_GAP_NOISE_SE = 3.0`, `POSSESSION_GAP_WITHOUT_LIMIT_S = 3.0`, and `gap_lead_se(gap_df, gap) -> float | None`.

- [ ] Write the tests of the patch: `test_a_gap_inside_one_possession_asks_for_a_bridge`, `test_a_gap_between_two_possessions_of_one_team_asks_for_a_new_spell`, `test_a_match_with_no_such_gap_says_nothing`, `test_a_possession_gap_with_no_limit_keeps_the_value_that_ships`. The last one holds the case with a lead of 2.3 standard errors, which gives 3.0 s.
- [ ] Add `test_the_record_gives_the_lead_of_the_gap_in_standard_errors`: made matches with a lead of 5 give `lead_se` 5.0 (within 1e-9). One match alone gives `None`.
- [ ] Run them. Expected: they fail on the names, and the case with no limit fails with another gap than 3.0.
- [ ] Write the rule. Each `groupby` of the coordination scripts has `observed=True`. Two in the trial patch did not, and `merged.patch` has the repair. `test_reduce_categorical_safety.py` holds it: run it by path. The record of the base and of each provider has `possession_gap_s`, the curve, `lead_se` and the reason "no limit" where it applies. It has the rate of false limits on made numbers too: 1 to 4 of 100 (6.2, step 6).
- [ ] Run the files. Expected: all pass on both pandas.

### Task 16: The error of a parameter (defect 14)

**Files:** modify `scripts/_coordination_derivation.py`; test `tests/scripts/test_coordination_derivation.py`.

- [ ] Write the tests of the patch: `test_a_match_that_is_drawn_twice_counts_twice` and `test_an_estimate_whose_error_has_no_value_is_not_ok`. Run them. Expected: the first gives an error that is too small, and the second reads "ok".
- [ ] Each draw of a match counts as a match of its own. An error with no value gives the word "not assessable".
- [ ] Run the file. Expected: all pass. `test_provider_bootstrap_se_byte_identical_after_index_resample` holds the new form.

### Task 17: The filter that finds the cutoff (6.6, point 10, form 1)

**Files:** modify `silly_kicks/tracking/preprocess/_butterworth.py`, `scripts/_coordination_derivation.py`; tests `tests/tracking/test_preprocess_butterworth.py`, `tests/scripts/test_coordination_derivation.py`.

**Interfaces:** `residual_analysis_cutoff(..., *, prewarp: bool = False)`. The default gives the numbers of today.

- [ ] Write `test_the_cutoff_and_the_filter_of_the_signals_have_one_design` of the patch, and one test that the default did not change a stored value. Run them. Expected: `TypeError` on the keyword.
- [ ] Write the keyword. D1 passes `prewarp=True`.
- [ ] Run the files. Expected: all pass on both pandas.

### Task 18: The numerics gate compares values (defect 10)

**Files:** modify `scripts/_coordination_numerics.py`; test `tests/scripts/test_coordination_numerics.py`.

- [ ] Write `test_each_match_runs_the_reference_leg_then_production_with_its_providers_parameters` of the patch: both legs get the parameters of the provider with each bar at 0. Run it. Expected: the bars of the two legs are 1.0.
- [ ] `numerics_match` calls `without_bars(params)`.
- [ ] Run the file. Expected: all pass.

### Task 19: The page of the measured error, and the report (5.5, 7.1)

**Files:** modify `scripts/_coordination_bars.py`, `scripts/_coordination_derivation.py`, `scripts/_coordination_report.py`, `scripts/validate_team_coordination.py`; create `tests/scripts/test_coordination_report.py`; test `tests/scripts/test_coordination_bars.py`.

**Interfaces:** produces `measured_error(rows: DataFrame, bars: Mapping) -> dict`, which `derivation_record` calls for each camera. Produces `render_camera_error(derivation: Mapping) -> str` and `render_report(report: Mapping, before: Mapping) -> str`. `before` is the `hypotheses` block of the committed `metrics.json` at the run commit.

**What `measured_error` gives for each construct and camera.** The page needs numbers that the rule of the bars does not make:

- eleven cells: one for each tenth of the share with the possessions alone, and one for the whole halves. A cell has the error, its 95% interval, the spread, the rows and the matches;
- `rest`: the part of the rows whose true value stands at an end of its range. `rest_agreed`: the part of those where the camera gives the same value. Both for each cell and for all rows;
- `signed`: the mean of the value under the camera less the mean of the true one, on the rows from the bar up. Each match has the same weight. For an angle both means are circular, and the difference goes the short way round. With a bar of 1.0 there is none;
- `sign_right`, for `coord_rsi_mean_m` alone: how often the camera gives the right sign, on the rows from the bar up with a hidden player. Each match has the same weight, and a true value of 0 does not count.

- [ ] Write its tests first, in `test_coordination_bars.py`:
  - `test_possessions_and_halves_have_numbers_of_their_own`: possessions with an error of 0.2 and halves with 0.6 in one tenth give two cells with these two errors.
  - `test_the_signed_error_counts_from_the_bar_up`: rows below the bar are off by −5 and those above by +0.4. The answer is +0.4.
  - `test_a_resting_value_is_counted_and_not_judged`: four of ten rows rest at 0, and the camera agrees on three of the four. The answers are 0.4 and 0.75.
  - `test_the_sign_is_right_in_three_of_four`: 0.75 for `coord_rsi_mean_m`, and no entry for another metric.
- [ ] Run them. Expected: `ImportError` for `measured_error`. Then write the function.
- [ ] Write the tests of the page, on a derivation record with two cameras and three constructs:
  - `test_each_camera_has_a_table_of_its_own`: the two headings name the provider, the share, the width, the cutoff of the filter, the rate of the samples and the gap. No line holds numbers of both.
  - `test_a_cell_gives_the_error_and_the_spread`: `"0.62 of 1.8"`. A tenth with rows of four matches has a dash.
  - `test_whole_halves_have_a_cell_of_their_own`.
  - `test_each_entry_below_one_has_its_interval_and_its_range`: error, interval, spread, rows, matches, and the range with one match out. A higher bar that fails the test of a match stands there. For `coord_rsi_mean_m` it says how often the sign is right.
  - `test_the_page_says_what_an_empty_tenth_does_not_mean`: the sentence of 5.5 stands above each table, word for word.
  - `test_each_hypothesis_has_its_old_and_its_new_verdict`: seven lines, each with two words.
  - `test_a_camera_with_no_width_has_a_line_and_no_table`.
  - `test_a_resting_construct_says_so`: the line gives the part of the rows at rest and how often the camera agrees. The signed error stands beside the bar, and it is a dash at a bar of 1.0.
  - `test_the_report_says_which_halves_the_hypotheses_rest_on`: the sentence of 7.1, with the counts of halves and matches from the rows.
- [ ] Run them. Expected: `ImportError`.
- [ ] Write the functions. The table of the hypotheses takes the place of the list of verdicts in `_render_report_md`. `derivation.json` has each cell with its interval and its counts, and the page has the short form. The page names no match.
- [ ] Run the file. Expected: all pass. Then the guard of ADR-140.

### Task 20: The evidence on StatsBomb 360 (9, defect 12, point 9)

**Files:** modify `silly_kicks/tracking/_fov_registry.py`, `tests/sb360/_entries/_gk.py`, `_fixture.py`, `_probes.py`, `docs/research/sb360_coverage/behaviour_matrix.md`; test `tests/sb360/test_applicability_probes.py`.

- [ ] Write `test_a_value_that_appears_is_no_move` of the patch. Run it. Expected: the probe says "moved".
- [ ] The probe compares the rows that have a value before and after.
- [ ] Give `add_xshot_occurrence` and `add_xcross_attempt` a scene of their own: a teammate 0.8 m from the ball at a shot. Both move. The version of the test data stays.
- [ ] Make the page again with its generator, and compare: 10 lines change.
- [ ] Run `test_applicability_probes.py` and `test_axis_locks.py`, the `slow` cases too, by path. Expected: 261 cases pass.

### Task 21: The documents

**Files:** create `docs/superpowers/adrs/ADR-156-a-visibility-bar-for-each-construct.md` (the number is the next free one at the commit), and the spec and this plan under `docs/superpowers/`. Modify ADR-111, ADR-113, ADR-114, ADR-128, `docs/context/tracking-metrics.md`, `docs/context/tracking-features.md`, `docs/PRIVATE_CONSUMERS.md`, `docs/c4/architecture.dsl` and its page, `silly_kicks/feature_glossary.py`, `TODO.md`, `AGENTS.md`, `docs/context/corpus-drivers.md` where it names a program that goes.

- [ ] ADR-156 from the draft of the patch. ADR-111 gets the amendment of the patch and the sentence of 7.2 on a changed default. The amendment names the public names of tasks 1a and 14, with the reason (ADR-140). Its old line on `_result_from_signals` gets the new name. ADR-113 and ADR-114 become "superseded". ADR-128 gets one line for the pipeline.
- [ ] The documents and the docstrings say that coherence, the spectral family and cross-correlation seldom have a value, and why (6.3, form 1).
- [ ] The docstring of the new field, the glossary and `tracking-metrics.md` point to the page of 5.5. The six limits of 5.3 stand in `tracking-metrics.md`.
- [ ] The docstring of the generated module names the pipeline and no more `derive_coordination_params.py`. `test_codegen_reproduces_the_committed_derivation_module` holds it.
- [ ] `TODO.md`: both rows go, but for the sentence "The gate rows of the companion columns come with the companions." Part 2 of the row "Butterworth exact pre-warp" goes too.
- [ ] The C4 relation of `calibration` to `coordination` names the pipeline. Make the page again with the skill `c4`.
- [ ] `AGENTS.md`: change words in place. Run `tests/test_agents_md_budget.py`. Expected: it passes.
- [ ] Run the test files on the documents by path: `test_agents_md_budget.py`, `test_todo_md_format.py`, `test_feature_glossary_coverage.py`, and those that `git grep -l "PRIVATE_CONSUMERS\|architecture.dsl" tests` gives.

### Task 22: The whole pipeline on the toy

- [ ] Run the parity test by path. Expected: it passes, and the six files are equal.
- [ ] Read `report.md` and `camera_error.md` of the toy once with the eyes of a first reader. Each number has a unit or a word that says if it is good.
- [ ] Count the lines by group, net, and set them beside "The size". A group that goes over its limit stops the work here.

### Task 23: The end of the build

- [ ] `ruff check silly_kicks/ tests/ scripts/`, `ruff format --check` on the same folders, and `pyright` with no file names. Expected: 0 errors.
- [ ] Each changed test file by path on pandas 2 and on pandas 3, without the `slow` cases. That is about 10 minutes for each pandas, by `.test_durations`. The files of `tests/id_gate` are not in this step: their cases run in list 3 of the next step.
- [ ] The guards once by path, without the `slow` cases: the two lists of `guard_files.py`, sha256 `d945b39894a85ec596b991f5e3df7cfd1b94550529ea5232672fd096bccfab49`, and `tests/coordination/test_import_allowlist.py`. List 1 has the test files that read the scripts as a whole, 23 today. List 2 has those that read the public names of the library: `__all__`, the glossary, the contracts, `AGENTS.md` and the C4 page, 38 today. Their sum is about 7 minutes by `.test_durations`. **List 3: the cases that notice a new public function.** 45 test files walk the package, or import a module that does. In these files two sets of cases can change: each case with no parameter, and each case with the name of a new function. `guard_cases.py`, sha256 `6a7631b1426df43e5b049367f96a6a3b0c5faa04a7ed4ea7e3760459e6930ec0`, finds the files and selects the cases, as a plugin of the test runner: `-p guard_cases`, with the new names in `NEW_NAMES`. Eight of the files stand in lists 1 and 2 too. The others took 8 minutes in scratch, so all guards take about 15 minutes. The test files that read `tests/invariants/link_population_registry.py` run too: `git grep -l link_population_registry tests` gives them.
- [ ] A message to the supervisor with the hashes, and an answer. Then run `e2e_links.py`, copy the finished code beside its folders as `build`, and run `e2e_run.sh build`. Its last lines give the counts over all calls. Expected: PASSED 32, and 0 for FAILED, ERROR, SKIPPED, XFAIL and XPASS. The build record gets these lines, and not the `rc` lines alone: a call in which each case skipped ends with `rc 0` too.
- [ ] A red case runs with `e2e_run.sh base` on a copy of the base too.
- [ ] On the owner's yes to `Open data`: the four cases with the download, on the PC by path, with `TEMP` in the scratch folder. Expected: 4 passed.
- [ ] `/final-review` with its five audits on the change, and `/c4`, with a written record.
- [ ] Both reviewers read the diff. The question on the full CI goes to the owner beside their first round.

---

# Part 3. The acts after the build

Each act is one step with the owner's question directly before it (4.3). A yes covers its act alone. The supervisor reads the text of each question first. **A red job or a stop of a script stops the line.** A job that dies with no result of a test may start again once.

**What starts a CI run.** `ci.yml` runs on a pull request to `main` and on a push to `main`, and on nothing else. So each act that waits for a CI names the pull request that starts it.

**A change of the tree after act 2 or act 7** ends the worth of its green CI. Then the changed test files run by path, and the record of the final review covers the new diff. The full CI runs again, with a question of its own. The supervisor reads that record before act 3 and before act 8.

**There are two commits on the feature branch, each with a ground.** Commit 1 is the code, the tests and the documents: the jobs clone a commit, so the code must stand in one before the run. Commit 2 is what the run made, with the release papers: the results name the commit that made them, so they cannot be in it.

- [ ] **Act 2, question `Full CI`:** one commit of the build on a throwaway branch, its push, and one draft pull request that nobody merges. The draft starts the CI. Before it: the record of the final review with its five audits, the lines by group, and the first round of both reviewers.
- [ ] **A message to the supervisor that commit 1 is near.** The results name the hash of commit 1. If `main` moves before the merge, that hash can lose its place. So the supervisor holds each other merge from commit 1 to the merge of this cycle.
- [ ] **Act 3, question `Commit 1`:** the commit, its push on the feature branch, and the draft pull request of the cycle to `main`. The draft starts the CI of commit 1. Before it: both reviewers approve, and the full CI is green on the same tree. The question names the message, the lines by group, the list of the files and the count of commits, two.
- [ ] **Question `Scratch`, at the end of the build:** the delete of the scratch trial with its two library copies, of the files beside it that only this cycle made, and of the code copies on the DGX. Each is a line of its own. It has place, count, size, what is lost and where a copy stays. Before it: act 3 is done, so nothing reads the trial any more.
- [ ] **Act 4, question `Check`:** `campaign … preflight --jobs validate_team_coordination`, which uploads its report. Before it: the CI that act 3 started is green on commit 1. Expected: each check passes.
- [ ] **Act 5, question `Jobs`:** `campaign … launch`. Before it: the report of the check, with the cost, and the count of jobs for each stage from task 7. `launch --dry-run` runs on commit 1 too. It shows the first stage alone, and it reads the Hub with the token. Expected: 12 jobs for `cutoffs`, and no fatal line. **A message goes to the supervisor first, because the run reads the seven public matches.** A reduce that goes over 32 GB stops the line ("The memory").
- [ ] **Act 6, question `Fetch`:** `campaign … retrieve`. Before it: the status of each job, and the largest memory of the reduce.
- [ ] **Task 24:** the results go into the tree, and A, B and the supervisor read them.
- [ ] **Act 7, question `Full CI 2`:** one commit of the tree with the results on a throwaway branch, its push, and one draft pull request that nobody merges. The draft starts the CI. Before it: the test files that read a changed value have passed by path. The final review of this change has its record. Each finding on the results has a fix or an answer.
- [ ] **Act 8, question `Commit 2`:** the commit, and its push on the feature branch. The draft pull request of act 3 starts its CI. Before it: the CI of act 7 is green on the same tree. The owner has read the results:
  - each parameter, old and new;
  - each bar, and the page of 5.5;
  - each hypothesis with its old and its new verdict;
  - each flag of a provider with too few matches;
  - each "not assessable" with its reason, and with its lead in standard errors for the gap of 6.2.
- [ ] **Act 9, question `PR`:** the draft of act 3 gets its last text and becomes ready for the merge. Before it: its CI is green on commit 2.
- [ ] **Act 10, question `Merge`:** the merge. Before it: the CI of the pull request is green on commit 2, its last commit.
- [ ] **Act 11, question `Release`:** the tag and the release. Before it: the CI of `main` is green.
- [ ] **Act 12, question `Package`:** the check of the released package, which installs it. Before it: the index that the installer reads has the release.
- [ ] **Act 13, question `Deletes`:** each target is a line of its own with place, count, size, what is lost and where a copy stays. The targets are the three test branches with their draft pull requests and the stores of the run. The two folders on the DGX, of task 8 and of task 23, are targets too.

### Task 24: The results in the tree (commit 2)

**Files:** replace the four files of `docs/research/tf58_team_coordination/`, add `camera_error.md`, replace `silly_kicks/coordination/_provider_params_generated.py`; modify the tests that read a value, ADR-111, `CHANGELOG.md`, `silly_kicks/_version.py`, `uv.lock` for the version, `NOTICE` if a source is new.

- [ ] Copy the files with the hash that `retrieve` prints. No hand edits a value.
- [ ] `test_codegen_reproduces_the_committed_derivation_module` reads the new pair. Expected: it passes. `test_params_from_derivation_equal_for_provider` passes for each provider.
- [ ] Run the files that read a shipped value: `git grep -ln "for_provider\|BASE_COORDINATION_PARAMS\|tf58_team_coordination" tests` gives them. A changed number in a test needs its cause in the change log.
- [ ] Take the four files out of the list with the retired label `"full"` in `tests/scripts/test_corpus_registries.py`.
- [ ] Read the results against the rules: the numerics gate says `no_flip`. Each parameter with "no limit" or a fallback has its reason. Each provider with no width keeps the shares of today.
- [ ] The change log names each parameter with its old and its new value for each provider, and what moved it (7.4). It says that the bars rest on seven matches that were seen before. If the gap that ships is longer than 0.5 s, fully seen rows change too. The change log says so, and why (task 14). It names three groups: the cluster, team synchrony, and two players on a possession, which change most. It says that two entropies lose the value of some rows and give one to others: `coord_rho_group_sampen` and `coord_team_sync_cross_sampen`. It names each new public name. It says that `is_default()` is False after `with_override`. ADR-111 gets the time of each stage from the ledgers.
- [ ] A, B and the supervisor read the results. Each finding has a fix or an answer before act 7.

## Spec coverage

| Section | Task | Section | Task |
|---|---|---|---|
| 2.1 | 2, 4, 11, 12, 13, 14, 15 | 6.4 | 11, 12, 13 |
| 3.1 | 1 to 7, 12, 14 | 6.5, defects 1 to 4 | 11 |
| 3.2 | 7, 8 | 6.5, defect 5 | 15 |
| 4.1 to 4.3 | 7, part 3, 24 | 6.5, defect 6 | 10 |
| 5.1, 5.2 | 11 | 6.5, defects 7 to 9 | 2 |
| 5.3, 5.4 | 10, 21 | 6.5, defects 10 to 14 | 18, 9, 20, 12, 16 |
| 5.5 | 19 | 6.6 | 17 |
| 6.1 | 14 | 7.1 to 7.4 | 2, 19, 21, 24 |
| 6.2 | 15 | 8, 9 | 9, 20 |
| 6.3 | 21 | 10 to 12 | 0, 21 to 24, part 3 |

ADR-140, and the promise of cycle 3a on the names of D1: tasks 1a and 14.
