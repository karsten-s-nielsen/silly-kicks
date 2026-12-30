# One store for the tracking matches, one campaign file, the staging in the repository: design

| | |
|---|---|
| Date | 2026-12-29 |
| Status | Draft, round 4. The owner approves it before a build |
| Base | `main` at 51003473 (4.166.0). Branch, when the owner approves: `refactor/one-store-one-campaign` |
| Commits | One. Section 9 gives the ground, and the other way |
| Release | None. No line of the library changes, so no version, no tag and no upload to PyPI |
| Records | One amendment of ADR-128, as each earlier change of the campaign code |

**This spec and its plan go into the commit.** No message id, no finding id and no section of this file goes into the library, the tests or the docs.

**Words of this file**

- "Store" is the one new data set `tracking`. "Selection" is a named part of the store. The names of today stay as selections: `tc3`, `xshot115`, `xshot17`, `xcross_probe`, `corners`, `sb360`.
- "Lock" is `scripts/hf_jobs/datasets.lock.json`. "Fit" is one job entry with one tier and one variant. The two drivers of the campaign files count as fits here.
- "Staging" is the act that makes the files of a data set on the DGX. "Mount" is one repository that one job reads over the network.
- "Measured" means a number from a named result file (section 13). "Dry run" means that the new form was built in memory and nothing was written. "Computed" means worked out from measured numbers. "Estimate" is the builder's judgment, and the measure that it starts from stands beside it. "Not measured" means that no number exists.
- "M" with a number is a section of the campaign map, and "P" is a part of its list of places (section 13).

## 1. What the owner gets

1. **One place for the tracking matches.** Today 1,293 matches lie in six data sets with 1,572 places. After this cycle they lie in one. A change of all converters needs one staging run in place of five, and `sb360`.
2. **One campaign file in place of seven.** A refit of some models names them at launch. In December three partial refits each needed a new file.
3. **The staging in the repository.** Today three scripts, five match lists with 1,569 lines and an upload script of 70 lines stand outside it. The three scripts had 97 lines in the cycle of 4.165.0 and 108 in that of 4.166.0. The last two cycles each had to bring them along. After this cycle a staging needs no file outside the repository but the raw data.
4. **No model changes.** Each fit reads exactly its matches of today. Section 6 proves it before a fit runs, and a run of six fits proves it after.

**What this cycle does not give.** No better model, no new match for a fit, and no shorter trainer.

## 2. What is in and what is not

### 2.1 The owner's words

- 2026-11-29: "is there any reason that we couldn't fully stage the union of all matches needed in a campaign in a single dataset, where each task then reads what it needs. may not be the best design, but at least consider. also want to make sure that the campaign is flexible enough where we can run any combination of refittings/retrainings as needed by configuration (i.e. if we make a change to one metrics, then we only run on the affected models)"
- 2026-12-09: "a cycle that improve the campaign code including relevant, minimal things from Part Deux, including shared (super) dataset, and the ability to run specific refitting/retraining by configuration"
- 2026-12-29, on the scope: "form 1 is fine, but the extra in "2" needs to be in the following cycles (cleaning up all id logic and duplicated scripts and logic between different metrics and whatever else is on our list already)"

Form 1, as the owner had it: one store for all 1,293 matches, where each model reads its own named part and keeps exactly its matches; one campaign file in place of seven, with the fits named at launch by job, tier and variant; the staging in the repository. Library 0 lines.

### 2.2 In

| Part | Section | Rests on |
|---|---|---|
| The store and its selections | 3 | M5, M7.1, M7.2, P-A |
| One campaign file, and the choice of fits at launch | 4 | M3, M9, P-A |
| The staging, with the upload | 5 | M8, P-B |
| The proof | 6 | M7.3 |

### 2.3 Not in, with the ground

| What | Ground |
|---|---|
| The row logic of the trainers (222 code lines, class A of M6) | The owner's words of 2026-12-29: the following cycles |
| The id logic, and scripts and logic that stand twice between metrics | The same words. The id logic has a cycle of its own, beside this one (section 11, point 6) |
| More matches for a fit | It is a new training, and no refactor (M7.2) |
| A tool that maps a changed file to its models | Closed by the owner on 2026-11-29 |
| The 37 old drivers | They stand in no campaign file, and a shared store changes nothing for them (M12) |
| Staging of one provider alone | It needs another rule for the generation. One store keeps one generation (section 11, point 2) |
| The delete of the old data sets and run stores | It is the owner's word after the cycle (section 8) |

For the work of the first two rows this table is the record in the repository. If `TODO.md` gets a row too is the owner's word (section 10, point 16).

### 2.4 What comes from Part Deux

The owner's words of 2026-12-09 ask for "relevant, minimal things" of it. Its code is not taken: each part below is written new in the form of this repository.

| Its part | Here | Ground |
|---|---|---|
| A named selection of matches (28 lines there) | In, as 3.1 | The idea is the same. Here a selection has an entry in the lock |
| The writer by worker (111 lines there) | In, as 5.1 | The part by worker alone |
| Two defaults in the code in place of copied settings | In, as 4.1 | The file states only what differs from a default |
| Five list files (4,875 lines) | Out | The lock holds the lists |
| The union of 966 matches (42.47 GB) | Out | No job read it. For a fit it means other matches, so a new training |
| 19 campaign files with 250 entries | Out | 130 of the entries cannot launch, by its own record |
| 86 research entries as jobs | Out | Its own record names it as something that it would not do again |

## 3. The store

### 3.1 The form

`datasets.toml` gets one entry for the store. The six entries of today keep their names, `raw`, `provenance` and description, and say where they come from:

```toml
[datasets.tracking]
repo = "karstenskyt/hf-refit-tracking"
kind = "flat_tc3"
raw = "restricted"
provenance = "extended"
access = "mount"
read_concurrency = 4
description = "every tracking match that a fit reads"

[datasets.xshot17]
of = "tracking"
raw = "redistributable"
provenance = "public"
description = "the 17-match public arm (7 idsse + 10 skillcorner): the wheel xShot bundles"
```

- A selection has no `repo`, `kind`, `access` and `read_concurrency` of its own. One that names them is refused.
- A selection of a selection is refused. So is an unknown store.
- The layout is the one of today: `shards/<generation>/`, `_actions/`, `home_teams.json`, and the keeper inputs `_corner_gk/` and `seasons.json`.
- `sb_open` (the StatsBomb open data) stays as it is. It is no tracking data.

### 3.2 The lock

- The store has an entry with the revision, the generation and each unit, as a flat data set has today.
- A selection has an entry with its store, **its own list of matches**, their number, the hash of the list, the expected corpus and the public ids.
- `datasets.locked(name)` puts the two together, so each reader of today gets the record of today. Its 15 calls in 8 files of `scripts` stay as they are.
- `datasets.declared()` does the same for the declaration. A selection gives the repository, the kind, the access and the read limit of its store, and its own `raw`, `provenance` and description. Four files of `scripts` ask it by the name of a data set: `campaign.py`, `preflight.py`, `adopt.py` and `train_receiver_model.py`.
- Two readers go past both functions. `datasets id-kinds` measures a store, and it refuses a selection. `datasets fetch` compares the name of the data set with the parameter of the job. For a selection it would fetch nothing, with no error. So a store with the access `download` is refused. No set has that access today.
- A selection with a match that the store does not hold is refused, at the read and at the write.

**Why each list is written out, and no rule makes it.** `xshot115` is `tc3` without Gradient Sports, and `corners` is the store without Gradient Sports. A rule would save lines. But then a new match in the store would enter a fit with no line in the diff. With a list, each change of a fit's matches is a line that somebody reads.

**The price: the lock grows by 514 lines**, from 8,927 to 9,441 (dry run). The map had an estimate of about −1,900 lines for a form with no lists. That number does not hold for this form.

### 3.3 How a list changes

| Act | Command | What it does |
|---|---|---|
| The store was staged again | `datasets record tracking` | Measures the store. Then it makes each selection's entry again from **the list that the selection has**. A list never changes here |
| A fit gets other matches | `datasets record <selection> --match-ids-json FILE` | Reads the list from a file that a person writes. It checks each match against the store's entry. It needs no network |

The first lists come from the entries of today by the second command.

### 3.4 What the revision said alone

Today a data set has one revision and one list, so the revision names the matches. With selections, a list can change at the same revision. **Then the revision alone says too little at two places:**

| Place | Today | After |
|---|---|---|
| The token of a stage (`_stages.py:459`) | name, repository, revision | and the hash of the list. Without it a fit with other matches would take the stored stages of the fit before |
| The check at adoption (`adopt.py:393`) | the revision that the job read is the revision of the lock | and the hash of the list that the job read is the hash of the lock |

A stored stage of before this cycle has another token. Nothing is lost by it. The name of a run store holds the commit, so no run continues in the store of another commit.

### 3.5 The three places of a selection

| Place | Lines | Why |
|---|---|---|
| Stage token | the hash, as above | M7.3 |
| Expected corpus at adoption | 0. Eight artifacts name `xshot17` or `xshot115`, and the lock still answers for both names | dry run: number, digests and public ids are equal |
| Public label (ADR-132) | 0. Each selection keeps `raw` and `provenance`. `record` checks `provenance` against its matches, and a test pins `raw`, both as today | the check runs for each selection in both commands of 3.3 |

### 3.6 The readers

- **The folder.** `dataset_dir` gives the folder of the store for a selection. The ten files of `scripts` that read a staged folder get it from there.
- **The probe.** `xcross_probe` is two matches of Gradient Sports in a layout of its own. Its frames and actions have the bytes of the two matches in `tc3` (measured, 2 of 2 and 2 of 2). It is read in the flat layout. The trainer keeps the key of each match, so its rows keep their names. Then `repackage.py`, the kind `pergame` and `staged_pergame_refs` have no user, and they go.
- **The home team of a probe match.** Today the trainer takes the first team of the frames. In the store it can take the home map, as for each training match. Both give the same team for both matches (measured, 2 of 2).
- **The home map.** `sb360` has none today, and the store has one. Its one reader, `receiver_model`, does not read it.
- **Two matches with one key.** The home map is keyed by the game id of the frames. The 1,293 matches have 1,293 different keys (measured). The writer refuses a second match with a key that is there. Today it would write over the first.

### 3.7 The mounts

- **One repository is one mount in a job.** Today a job with a probe or a pool mounts two repositories. With the store it mounts one. The driver then counts the mounts for each repository, and not for each name.
- **What is known.** The job list of all campaigns has 11,564 jobs. The table counts each mount of a data set by the number of jobs that ran on the same repository when it started, from the start of a job to its end (measured):

| Jobs on the same repository | Mounts | Mount faults |
|---|---:|---:|
| 6 or fewer | 9,887 | 29 (0.29%) |
| 7 to 12 | 2,575 | 5 (0.19%) |
| 13 to 18 | 678 | 1 (0.15%) |
| 19 or more | 314 | 0 |

- **So the faults do not rise with the number of jobs.** A fault is a refusal of the Hub (401) when a job starts. The scratch bucket has 26 more in 11,421 mounts, and they have no link to a data set.
- **The limit of 6 for `tc3`** came from the run of 2026-11-03, where 94 of 1,985 jobs failed and 17 were cancelled. By their messages, 83 had too little memory and 11 had a mount fault, six of them at `tc3`. The job sizes and the memory hints of the campaign files answer the first cause.
- **What is not measured: a repository of 41 GB.** `tc3` had up to 25 jobs at a time, and `corners` (29 GB) had 12.

**The decision: the file states no limit for the store.** Then the default of 25 holds, and that is the limit of jobs too. It rests on the table, and not on the proof run. The proof run of section 6.4 can only lower it. The rule is set here, before the run. It counts the mount faults that name the store, and not those of the bucket:

| Mount faults of the store in the proof run | What follows |
|---|---|
| 0 to 2 | The default holds |
| 3 or more | The line stops, and the supervisor hears it. The file then gets a limit of 12 |

- At the known rate (0.26%), 87 mounts give 3 faults or more with a chance of 0.2%. The report of the run names the mounts that started while 19 or more jobs ran.
- **What the run cannot show:** a true rate of 5% would pass this rule with a chance of 18%. The cost is then low: a job that fails at the mount starts again and charges no unit. A limit of 12 makes a full refit longer. By how much is not measured.
- `mount_fault_budget` stays at 12. It writes a report and stops nothing. With one store it counts the faults of 18 fits together. At the known rates of the data sets and the bucket, 12 faults stand for about 2,500 jobs (computed).
- A limit under a name that no job mounts does nothing today, with no word. A campaign file with such a name is refused: a selection, or an unknown name.

## 4. One campaign file, and the choice at launch

### 4.1 The file

- `campaigns/refit.toml`, with the name `refit`. The seven files go (508 lines). They stay in the history of git, and the names of old campaigns stay in `docs/artifacts`.
- It holds 15 job entries, and they give 25 fits: the 21 of the manifest, two of `xg` and two drivers.
- It states only what the code has no default for, and what differs from a default: bucket, limit of jobs (25), attempts (3), launch batch (16), storage limit (1 TB), the four memory hints and the size of one stage. No default of the code changes.
- The order of the entries stays, because the driver launches in the order of the file. The longest fit (`xsuccess`) stands first, and a test holds it.
- The registry has a third driver, `cross_definition`. No campaign file names it today, and `refit.toml` does not name it.

### 4.2 The choice

`--jobs` names fits as `compare` and the run stores already print them:

| Form | Example | What it takes |
|---|---|---|
| job | `ghost_gk` | each tier and each variant |
| job and tier | `xshot_occurrence-public` | that tier, each variant |
| job, tier and variant | `ghost_gk-owner/sweeper` | one fit |
| `all` | `all` | each fit of the file |

- Parts are joined with a comma. An unknown, empty or repeated part is refused, and so are two parts that take the same fit.
- **The option is required** for each command that works on fits. With one file, a forgotten option would start 25 fits. `prune` and `publish` do not take it: they work on commits and on artifact ids.
- The names of jobs, tiers and variants hold no hyphen and no slash (measured on the 15 entries), so each part has one reading. A test holds that.
- **The gate before a launch learns the choice too.** The report of `preflight` names the chosen fits, and its path holds their hash. `all` gives a report with no list, as a run with no choice today. Two spellings of one choice share a report. The launch of a variant that no report names is refused.

**A fault in reach that this repairs.** `cancel` with a choice compares the name of the job alone (`campaign.py:427`). With a choice by variant it would stop the other variants too. It then compares job, tier and variant.

### 4.3 The mode

Only `verify` reads the setting `mode` (`adopt.py:809`). It says if a fit must give the old model again, or if new data replaces it. With one file it cannot stand in the file. **`verify --mode refit|rematerialize` is required**, and `verify.json` records it. The setting leaves the file, and a file that has it is refused.

**The trace.** Today the mode stands in a committed file, and two reviewers read it. So `adopt` refuses a `verify.json` with no mode, and it writes the mode into `observed.json` and into the draft for the changelog.

**The gate of the way to adoption.** `tests/scripts/_refit_way.py` proves on toy data that the result of each trainer can pass `verify` and `adopt`. It takes its fits by the mode. It then takes each fit of the file that has an artifact in the manifest: 21 fits of 11 trainers, the same 11 as today (measured). `xg` and the two drivers have no artifact there, so `adopt` has no place for them.

### 4.4 The old run stores

84 run stores lie in the bucket. `prune` finds a store by the campaign name and the entries of the file that it gets. The one file covers the entries of 80 of the 84, but not their campaign names.

| Way | What it means |
|---|---|
| **`prune` finds a store by the form of its name** (this spec) | Any campaign name, a job of the registry and any tier. It covers all 84. It asks for running jobs under each campaign name that it lists |
| The seven files stay until the old stores are gone | Two forms live side by side, and the delete must come first |

**The rule that this lifts.** `prune` was made on 2026-11-10, after a launch had stopped at the storage limit. Its spec says that it never touches the stores of another campaign, and it gives no ground for that. The code shows one: `prune` asks for running jobs under the name of its own campaign alone. So it could not see that a store of another campaign is in use. The new form asks under each name that it lists, and that ground is met.

| | Name |
|---|---|
| It can match | `<name>-<7 digits of a commit>-<a job of the registry>-<tier>`, and `-r<number>` at the end or nothing |
| It can never match | `_campaign`, `_staged`, `_canary`, a folder with a job that the registry does not have, and a folder with no commit |

The bucket has one folder today that is no run store, `_campaign`, and it stays. **One commit can have stores of two campaigns** (six commits do today, measured). So the listing and the question to the owner name the campaigns beside each commit.

The first way is the gold standard, because it needs no file of an old campaign ever again. The delete itself is the owner's word, for each commit by name, as today.

## 5. The staging

### 5.1 The writer

`materialize_tc3_frames.py` gets two options:

- `--dataset NAME [NAME ...]` takes the matches from the lock: the union of the named entries. For the first staging that is `tc3 corners`, and after it `tracking`. New matches come with `--match-ids-json`, as today.
- `--workers N` does the whole in one command: N workers, and then the last pass. It uses the launcher of the repository, `_parallel_launch.run_parallel`. That one sizes the number by the free memory, and it starts a failed worker again. A worker is the writer itself with `--worker IofN`, by the rule of the jobs (`_driver.shard_select`). The generation comes from the whole list, so N workers fill one generation. A worker writes no home map and no manifest.

**The last pass** goes over the whole list. A match that a worker missed gets its files there. A match that has none after that (the reader left it out) stops the pass, with no home map and no manifest.

**One commit for each folder.** Today the manifest names the commit of the last pass alone. The small file of each match (`_home/`) then gets the commit and the state of the tree. The last pass refuses a folder where a match names another commit or an unclean tree. The manifest gets the hash of the list.

**The keeper inputs get the same rule.** Their command prints its commit today and stores it nowhere, and it skips a match that an older commit made. Its resume token then holds the commit, so another commit makes each file again (16 minutes). It writes a record beside its files: the commit, the state of the tree and the hash of the list. The record of an earlier run goes away when a run starts, so a run that stops leaves none.

**The raw files.** The loader keeps them in the folder of `--cache-dir` already. It then keeps the list of each provider beside them. So a run with no network needs one variable and no script. Today the raw files of the 1,293 matches lie at three places, and a script makes the lists and the links for each staging (one of the three of section 1: 39 lines, then 47). The staging of this cycle starts with one folder for all of them, made of hard links. The files have 13.6 GB (measured), and a hard link takes no space. That is one act on the raw data, and it does not come again.

### 5.2 The upload

A new command `python -m scripts.hf_jobs datasets upload tracking --from DIR --i-have-owner-approval REPO`:

1. **The folder.** It refuses an unclean tree, more than one generation, and a list of matches whose hash is not that of the manifest. It refuses a match with frames and no home team or no actions, and the reverse. It refuses a match of SkillCorner or StatsBomb with no keeper input, and a match with no season. It refuses keeper inputs of another commit, of an unclean tree or of another list than the frames.
2. **The repository.** It refuses one that is not private. The first time it makes the repository, private, and it does that with the approval alone. It starts from three states alone, so a second try after a stop at any point needs no delete:
   - the head is the revision of the lock;
   - the repository is empty and the lock has no entry;
   - this command made the head from this place: the message of the head holds a hash that the record beside the folder names.
3. **With no approval** it prints what goes in, what goes out, the commit of the folder and the size, and it stops.
4. **One commit on the head that it checked.** Before it, the command adds this try to the record beside the folder: the head, the commit of the folder, each file with its hash, and the hash of that list. The record keeps each earlier try, so two stops in a row leave a head that it knows. The message of the commit holds the hash of the list. The commit puts the files of the layout in, and it takes out each file that the folder does not hold. Without that, a new list of matches gives a second generation, and `record` refuses it. The working files stay behind: `_home/`, `manifest_all.json`, `frames_form.json`, the record of the keeper inputs, and in the generation one `.sha256` for each match and one `.checksummed`.
5. **The check after it.** The files of the new head are exactly those of the folder, and each hash is equal. The record then gets the new head and the result, with each file that is unequal, too many or missing. One such file is an error, and the next try may start from that head.

`.gitattributes` is the one exception. The Hub writes it into each new repository. So a repository with this file alone counts as empty, and steps 4 and 5 leave it out.

It takes the place of `stage_corpus` and `corpus_manifest` in `stage.py`. No script calls these two today.

**This command is beyond the price of the map.** The map counted the scripts for the staging, and not the one for the upload. It is in, because the upload is the second half of the staging. It is a point of the owner's yes (section 10, point 8).

### 5.3 The order, in the how-to

```
export SILLY_KICKS_PINING_MANIFEST_DIR=$RAW      # no network: the lists lie beside the raw files
python -m scripts.materialize_tc3_frames --dataset tracking --workers 10 --cache-dir $RAW --out $OUT
python -m scripts.stage_corner_gk_inputs --cache-dir $RAW --out $OUT
python -m scripts.hf_jobs datasets upload tracking --from $OUT --i-have-owner-approval karstenskyt/hf-refit-tracking
python -m scripts.hf_jobs datasets record tracking
```

The staging of this cycle uses these commands, with `--dataset tc3 corners` in the first one. So the cycle itself shows that they are enough.

### 5.4 The time

| | Today | One store |
|---|---|---|
| Staging of all sets, 10 workers | 66 min, five runs (measured) | 42 min, one run (computed from the logged seconds of each match) |
| A change of Gradient Sports alone | 21 min and 1.5 min (measured) | 42 min. **This gets longer** |
| Keeper inputs | 16 min (measured, one process) | the same |
| Upload | 137 s for the five sets, with most bytes on the Hub before (the time is measured, the ground is inferred) | not measured for a new repository |
| Size without `sb_open` | 51.1 GB (measured) | 40.8 GB (computed) |

## 6. The proof that no fit changes its matches

### 6.1 The lists (before a build of the store)

For each selection, the entry that `locked()` composes is compared with the entry of today, field by field. **The dry run has it already:**

| Selection | Matches | Equal | Not equal |
|---|---|---|---|
| `tc3` | 179 | units with their order, number, corpus digests, public ids, id types, kind, home map | – |
| `xshot115` | 115 | the same | – |
| `xshot17` | 17 | the same | – |
| `corners` | 1,229 | the same | – |
| `sb360` | 30 | all but one | home map: there is one now (3.6) |
| `xcross_probe` | 2 | number, public ids, id types | the spelling of the match names, the digests that rest on it, kind, home map |

For the probe the proof compares provider and match id, and not the spelling. No reader takes its digest: the manifest names no artifact with the corpus `xcross_probe`. The plan repeats that check on the final tree.

A test keeps the result: the hash of each selection's list on the day of the change stands in the test. It fails when a list changes, until somebody changes the hash. So a changed list is seen in the lock and in the test.

### 6.2 The bytes (after the staging, before the upload)

The staging run uses the commands of 5.3. Then each of the 3,810 files of the store is compared with the records of 4.166.0. They hold 4,313 files of five sets. Each hash was compared with the Hub's own hash at the upload, and none was unequal.

| Files | Number | Made by | Compared |
|---|---:|---|---|
| Frames and actions | 2,586 | d73014a1 (4.166.0) | by sha256 |
| Keeper inputs of SkillCorner | 895 | 4995c894 (4.163.0), and copied since | by sha256. A sample made again: 20 of 20 equal (measured) |
| Keeper inputs of StatsBomb | 327 | the same | **by their values.** No hash can be equal: 0 of 20 (measured) |
| `home_teams.json`, `seasons.json` | 2 | | entry by entry |

**Why the 327 have other bytes.** Since 4.164.0 the command of the repository writes the two id columns as text. The stored files are older and hold them as numbers. All 327 were made again and compared: 1,481 of 1,481 rows are equal when the ids are read as text (measured). `validate_corner_gk` compares ids in their canonical form. If its report stays, the proof run of 6.4 shows.

**The two limits of these records:**

| Limit | How the proof treats it |
|---|---|
| Three kinds of files have no record: `_home/`, `manifest_all.json`, `frames_form.json` | None of them is uploaded, and no job reads one. `_home/` is the source of `home_teams.json`, and that file is compared (below) |
| 20 of the 179 frame files of `tc3` were hashed again on the disk | The new comparison hashes each file of the new store. So it rests on no sample. The old folder on the DGX stays until it has passed |

**Two files cannot have an old hash,** because they name more matches than before:

- `home_teams.json` against the union of the maps of `tc3` and `corners`. The two agree on their 115 shared matches (measured).
- `seasons.json` against the one of `corners`: each of its 1,229 entries is there with the same value. The 64 new ones are of Gradient Sports. `validate_corner_gk` reads no season of that provider.

So 3,481 of the 3,810 files are compared by hash, 327 by value and two by their entries.

`sb360` has no record of its own. Its 30 matches have the bytes of `corners` (measured, 30 of 30 frames and 30 of 30 actions).

**The condition: the same environment.** The staging of 4.166.0 ran in one Python environment on the DGX, and this one uses the same. Its list of 105 packages has the hash 7146c4e12b84a4ca, and its newest package is of 2026-12-17, by the date of its folder. The 1,081 stored tables of that staging name Python 3.12.14, numpy 2.4.4, pandas 2.3.3 and pyarrow 24.0.0, as the environment has them today (measured). The run compares the list of packages first, and it stops at a difference.

**An unequal file stops the line.** The supervisor hears it first. No change of the tree and no new run starts then without the owner's word.

### 6.3 The jobs (before a launch)

- **Dry run: the seven files name 75 fits. Module and arguments are equal in 75 of 75** with those of the one file and the store. The one file has no fit that no old file names. The hash over job, tier, variant, module and arguments of its 25 fits is `5dcbb51aa86f6200`.
- `test_hf_per_model_characterization.py` pins one hash for each campaign file over all that a job gets, with mounts and run name. These hashes must change, because the repository and the campaign name change. **So the proof has two steps.** First, on the final tree, the arguments of the 75 fits are compared with the seven files from git. Then the seven hashes give way to one for `refit.toml`.

### 6.4 The run

Six fits, one for each way into the store. No artifact of them ships.

| Fit | Reads | Compared with |
|---|---|---|
| `gk_retention-owner/default` | `tc3` | the refit of 4.166.0 (2458e9d) |
| `ghost_gk-owner/sweeper` | `tc3` | the same |
| `xshot_occurrence-public/default` | `xshot17` | the refit of 4.165.0 (d004c73) |
| `xcross_attempt-sc_extended/default` | `xshot115` and the probe | the same |
| `receiver_model-owner/default` | `sb360`, and `tc3` as its pool | the refit of 4.161.0 (12df2a9) |
| `validate_corner_gk-owner/default` | `corners` with the keeper inputs, and `tc3` as its pool | the committed report in `docs/research/corner_gk_construct_validity` |

- **What must hold:** each of the five models is identical, with one named field as the exception (below). `compare` leaves out only the fields that name the commit, the platform and the run. `verify --mode rematerialize` passes the driver.
- **One field must differ in two of the five.** `metrics.json` of xShot and xCross counts all actions by the source of their time. ADR-154 took actions away after these two fits. The new values are counted from the stored actions of 4.166.0, before the run (measured):

| Fit | `derived` | `event` | The other four values |
|---|---|---|---|
| `xshot_occurrence-public/default` | 4,314, as before | 11,155 (was 11,198) | equal |
| `xcross_attempt-sc_extended/default` | 45,022 (was 45,082) | 131,061 (was 131,701) | equal |

  `compare` then names `metrics.json` of these two. The field `n_actions_by_time_source` must have exactly these values. Each other field and each other file must be equal, the weights too.
- **Price:** the last runs of the six took 87 jobs and 4.33 job hours, $0.13 (measured). The longest took 66 minutes.
- **It measures the mounts too** (3.7). Its first stages ask for about 35 jobs, over the limit of 25. *Estimate, from the stage lists of the last runs.*
- **Any other difference stops the line.** The supervisor hears it first. No change of the tree and no new run starts then without the owner's word. The next step to propose is the same fit on `main` with the data sets of today. It shows if the store or an older change made the difference: three of the six have not been fit since the data sets changed. For xShot and xCross all training rows of 17 and 115 matches were compared over the change of 4.166.0, and none differs (measured). For `receiver_model` all 486,215 rows of its pool were compared over the same change, and none differs (measured). Its fit is older: it is of 4.161.0. For the two changes of `tc3` between, the changelog of 4.164.0 says that no training row of it changed, and 4.165.0 did not fit it again. Its `metrics.json` counts all successful passes and crosses of the pool too: 51,440, and the stored actions of 4.166.0 give the same number (measured). No run has shown it.
- **What it does not show:** 19 of the 25 fits do not run. For them the proof is 6.1 to 6.3. Seven of the 25 do not read the store at all.

## 7. The tests

Each is written first, and it is seen to fail.

| Part | What a test holds |
|---|---|
| Store | A selection with a key of the store is refused. So are an unknown store, a selection of a selection, a match that the store does not hold, and a store with the access `download`. `declared()` gives a selection the fields of its store. `id-kinds` refuses a selection |
| Lock | The hash of each composed list equals the hash of the list of today (6.1). `record tracking` changes no list. `record <selection>` with a file changes that list alone, and with no file it is refused |
| Token | Another list at the same revision gives another token. The adoption refuses a job that read another list |
| Mount | A job with two selections of one store has one mount. The limit counts the repository. A limit under a name that no job mounts is refused |
| Probe | The rows of the probe from the flat layout equal the rows that the old layout gave on the toy data. They are kept before the old reader goes |
| File | The entries of `refit.toml` agree with the manifest: job, tier, variant and data set of 21 of 21 artifacts. `xg` and the two drivers are named as the rest. The longest fit stands first |
| Choice | Each form of 4.2, each refusal, the required option, and `cancel` that leaves the other variants alone |
| Preflight | The report names the fits. Two spellings share one report. The launch of another variant than the checked one is refused |
| Mode | `verify` with no mode is refused. A file with the setting is refused. `adopt` refuses a report with no mode, and `observed.json` and the draft name the mode. The gate of the way to adoption has 21 fits of 11 trainers |
| Prune | A store of an old campaign name is listed. A running job under an old name protects its commit. Each name of 4.4 that it can never match has its own case. The listing names the campaign of each store |
| Writer | The parts take each match once. All parts write one generation. A worker writes no home map. The last pass makes a match that a worker missed, and it refuses one that the reader left out. A folder of two commits is refused. Two matches with one key are refused. `--workers` starts the workers and one last pass. The loader keeps the list, and a run with no network reads it. The keeper inputs of another commit are made again |
| Upload | Each refusal of 5.2 has its own case. With no approval it uploads nothing. **A second staging with one match more leaves one generation, and `record` takes it.** A file of a match that left is gone. A file on the Hub that the folder does not hold is an error, and so is an unequal hash. A second try starts from each of the three states. **A stop between the commit and the end of the check has its own case,** and so has a second stop after it. Keeper inputs of another commit are refused. `.gitattributes` alone is an empty repository |

The full suite runs in the CI alone.

## 8. The order, and the gates of the owner

Each line with **Gate** is a question to the owner in the builder's session, with its own yes. An answer is used up by its act.

| Step | Act | Gate |
|---|---|---|
| 1 | Build part one with its tests: the writer, the raw lists, the keeper inputs, the upload, and the entry `[datasets.tracking]` that the upload reads. Until step 5 three tests of the lock are red, because the store has no entry there yet. They are the known reds of part one. A, B and the supervisor review it. A finding after the staging could cost a second staging and a second upload | |
| 2 | One commit and push to a throwaway branch: the writer refuses an unclean tree | **Gate: commit and push** |
| 3 | On the DGX: the folder of raw files, and then the first two commands of 5.3. About 42 minutes, and 16 minutes for the keeper inputs. Its cause is the making of the store. Then the comparison of 6.2 | **Gate: staging run** |
| 4 | The upload to a new private repository `karstenskyt/hf-refit-tracking`, 40.8 GB. The space holds 369.41 GB of 1 TB today | **Gate: upload** |
| 5 | Build part two with its tests, from step 2 on. Then `record tracking`, the selections, and the checks of 6.1 and 6.3 on the final tree. The guards of the repository, once by path | |
| 6 | Reviews of the whole by A, B and the supervisor. Then the full CI on a throwaway draft | **Gate: commit, push and draft** |
| 7 | The proof run of 6.4 from that green commit | **Gate: job launch** |
| 8 | The fetch of its results to the PC, `compare`, and the count of the mount faults | **Gate: download** |
| 9 | `/final-review` and `/c4` with written records. If 3.7 or a review changes the tree, the changed tree gets its own CI run first | **Gate, if so: commit and push to the draft** |
| 10 | The commit | **Gate: commit** |
| 11 | The push and the pull request | **Gate: push and pull request** |
| 12 | The merge, when the CI is green | **Gate: merge** |

**Two gates come only after a failed proof.** After an unequal file (6.2), a change and a second staging run are each a question. After a difference (6.4), the same fit on `main` is a job launch and so a question.

After the merge the tidy-up is one more dialog. **Each line is a delete with its own yes:**

| What | Size | What is lost |
|---|---|---|
| The six old data sets on Hugging Face | 141.30 GB with their old revisions (measured) | The old revisions. Nine public model cards and three cards in the package name one of `tc3`, `xshot115` or `corners`. Two of the three name a revision. Nobody could read it again |
| The staged copy of 4.166.0 on the DGX | 62 GB (measured) | Nothing, when 6.2 has passed and its result stands in ADR-128 on `main` (section 9) |
| The old run stores, by `prune` | 64.17 GB in the bucket, with the stores that stay | The stages of old runs. The question names each commit |
| The throwaway branches, and one helper script on the DGX | | Nothing |

No step is a release. The check of a release that waits for the index page of PyPI belongs to the next cycle that changes the library.

## 9. One commit

A second commit needs a ground of provenance. The ground of earlier cycles was: a fit whose model ships must name a commit that is on `main`, and that commit must hold the record of the data.

Here no model ships. The other question is which commit made the store. Its manifest names the throwaway commit of step 2, and that one never comes to `main`. **But the frames and the actions have the sha256 of files that d73014a1 made, and the keeper inputs have the content of files that 4995c894 made. Both are on `main`** (6.2). So the store has its provenance there, and one commit is enough.

**The commit holds the record of it.** The staged folder, the throwaway branch and the old data sets go later, so the evidence must not stand there alone. The amendment of ADR-128 names the revision and the generation of the store, the commit of the staging, the two commits above, the four counts of 6.2, and the hash of the list of all hashes.

*The other way:* one commit for the code and a second one for the lock. Then the staging runs from a commit that goes to `main`. If 6.2 finds one unequal file and the cause is accepted, this way is needed.

## 10. The points of the owner's yes

Each has the form of this spec first. It is the gold standard for the ground beside it.

| | Point | This spec | The other way |
|---|---|---|---|
| 1 | Where the job entries stand | In `refit.toml`, with a test against the manifest. A reader sees each fit in one place, `xg` and the drivers too | The manifest as the source. It has no place for the arm, the probe, the pool, `xg` and the drivers |
| 2 | The mode | An argument of `verify`, required (4.3) | A setting that somebody edits before each run |
| 3 | The spelling of the choice | `job-tier/variant`, as `compare` prints it (4.2) | Three options, one for each part |
| 4 | The limit of jobs | 25, as five of the seven files have it | 8, as two have it |
| 5 | A set with new matches | Its list comes from a file at `record`, and it stands in the lock (3.3) | A committed list file beside the lock: the same list twice |
| 6 | The start of the workers | One command. The writer starts its workers with the launcher of the repository (5.1). Scripts +15 to +30, tests +20 to +40 (*estimates*) | One command for each worker, typed by hand, and the last pass. Its lines are 0, and each staging has 11 commands in place of one |
| 7 | The run with no network | The loader keeps its lists beside the raw files (5.1). Scripts +5 to +12, tests +10 to +25 (*estimates*). Outside stay the raw files alone | A script outside makes the lists and the links again at each staging (47 lines today) |
| 8 | The upload | In the repository, with the check of each hash (5.2) | A script of about 70 lines outside, written again at each staging |
| 9 | Old run stores | `prune` by the form of the name (4.4) | The seven files stay until the delete |
| 10 | The lists | Written out, +514 lines of lock (3.2) | A rule for each selection |
| 11 | The commits | One (section 9) | Two |
| 12 | **A public fit reads from a repository that holds licensed matches too** | Yes, with the two checks of section 11, point 1. ADR-132 rules the matches of a public model, and they stay the 17 public ones | `xshot17` stays a data set of its own, with the public matches alone. The code can do it with no more lines. Each staging then has 3 minutes more and a second upload of 1.24 GB (measured on 2026-12-29) |
| 13 | The limit for the mounts of the store | None below 25, with the rule of 3.7 | 6, as `tc3` has since 2026-11-03. Then at most 6 of the jobs of 18 fits run at a time |
| 14 | A staging of one provider alone | No (2.3). A change of Gradient Sports alone takes 42 minutes in place of about 22 | A second rule for the generation. Its price is not measured |
| 15 | The 37 old drivers | They stay as they are (2.3) | A cycle of their own |
| 16 | A row in `TODO.md` for the following cycles | None. Table 2.3 is the record | One row that names the two parts of the owner's words |

## 11. Risks

1. **A public fit then mounts a store that holds licensed matches.** Today its data set holds the 17 public matches alone. The job reads by the list, and two checks stand behind it. The launch refuses an arm that does not cover its list. The adoption compares the matches of the artifact with the 17 public ids of the lock. The repository is private, as the six of today. This is a point of the owner's yes (section 10, point 12).
2. **A change of one provider makes the whole store again**, and each selection gets new stage tokens. No fit starts by itself.
3. **Each new revision can add up to 41 GB.** The Hub keeps old revisions. At the use of today 14 of them would fit, the first one with them (computed: 1,000 − 369.41 − 20 of headroom, over 41).
4. **One wrong staging reaches 18 fits.** The lock names the revision, so a fit reads the old one until somebody records the new one.
5. **The mounts** (3.7). All 18 fits then hang on one repository, so one outage of it stops each of them. Today it stops the fits of one data set.
6. **A change of the library that lands on `main` during this cycle.** The staging makes its action files and its keeper inputs with `silly_kicks/bridge.py`. The proof of 6.2 holds for the library at 51003473, and the branch starts there. If another cycle changes what these functions write, and it is merged first, the hashes of 6.2 cannot be equal. If it is merged after, the store needs a new staging when a fit is to read the new values. So this cycle is planned to merge first. Each merge is the owner's gate.

## 12. The size

**Net lines by group. Each is an estimate, but the lock.** The start measures: `snapshot_repo`, the last new form of a data set, was net +46 in `datasets.py`. The first form of `--jobs` was scripts +49, tests +128 and docs +4, so 2.6 test lines for a script line. The amendments of ADR-128 for changes of this kind have 11 to 18 lines. The campaign column holds `prune` by the form of the name too, which the map did not price: +5 to +15 of its lines. **The reviews of the first draft added lines.** They are the launcher and the raw lists (points 6 and 7), one commit for each folder and for the keeper inputs, the checks of the upload, the report of the choice, the trace of the mode, and the record of the proof. In sum scripts +58 to +122, tests +119 to +242 and docs +5 to +15.

| Group | Store | Campaign file and choice | Staging | Upload | Sum |
|---|---|---|---|---|---|
| Library | 0 | 0 | 0 | 0 | **0** |
| Scripts | +95 to +175, and −109 (`repackage.py`) | −389 to −309 | +69 to +128 | +33 to +73 (about 28 lines go) | **−301 to −42** |
| Tests | +125 to +275, and −75 (`test_repackage.py`) | +58 to +225 | +103 to +217 | +73 to +155 | **+284 to +797** |
| Docs, without spec and plan | +10 to +25 | +10 to +20 | +10 to +15 | +10 to +25 | **+40 to +85**, and the amendment |
| Lock (made by a tool, dry run) | +514 | 0 | 0 | 0 | **+514** |

**The callers of what changes** (a search over `scripts` and `tests` at 51003473; it finds a name, and not a call through a variable):

| What | Files in scripts | Files in tests | Change for them |
|---|---|---|---|
| `dataset_dir` | 11 | 1 | none: they get the folder of the store |
| `declared` | 4 | 8 | none: it gives a selection the fields of its store |
| The raw lock (`_read_lock`, or the file) | 1 | 3 | `id-kinds` refuses a selection. The three tests read a composed entry |
| `staged_units` | 3 | 4 | none, but the spelling of the two probe matches |
| `expected_identity` | 2 | 3 | none |
| `_dataset_identity` | 3 | 3 | one more field |
| `expectation_violations` | 1 | 4 | one more check |
| `staged_pergame_refs`, `flat_to_pergame` | 4 | 7 | they go |
| `build_xcross_probe_corpus` (toy data) | 1 | 6 | the toy gets the flat layout |
| `select_jobs`, `cmd_cancel` | 2 | 2 | the new choice |
| `report_rel`, `assemble_report`, `require_preflight` | 3 | 4 | they get the chosen fits |
| `refit_instances`, `assert_adoptable` (`_refit_way.py`) | 0 | 14 | the fits come from the manifest |
| `stage_corpus`, `corpus_manifest` | 1 | 2 | they go |
| A campaign file by its name | 2 | 15 | `refit.toml`. One test asks for three campaign files or more, and it then asks for one |

One relation of the C4 model names the repackage step. It changes with it.

## 13. Sources

| Name here | Record | Hash |
|---|---|---|
| M | the campaign map, sections 1 to 13 | 181d78bbcba3ddd9 |
| P | the list of the places that change | 259875552769eca6 |
| The dry run of the store, the lock and the 75 fits | `m25_store_dry_run` | 6fa3d0be4f6504e1 |
| The bytes of shared matches | `m21_bytes` | 67d9e4e67a397d95 |
| The hash records of 4.166.0 | `m19_hashlist` | ee47e379f97f8f30 |
| The home team of the probe | `m22_probe_home` | d1cced9917dbc1ed |
| The scripts outside the repository, by `wc -l` | `fit_worker.py` 29 and 29, `stage_c9.sh` 29, `stage_t9.sh` 32, `mk_raw.py` 39 and 47 | |
| Jobs at a time and their errors | `m23_peak_mounts`, `m29_errors_12e3f0f` | 7f6bc5655243d07c, f4c94499b8758c00 |
| The split of the matches over the workers | `m18_split` | 8976ab930b260faa |
| The run stores, and what one file covers | `m17_stores`, `m24_old_pairs` | a102cc9f59506372, eac82285ec147457 |
| Jobs and hours of the six fits | `m26_proof_price` | 56895a4495b50c2b |
| The storage of today | `m27_storage` | f699d40ff965d21a |
| All failed jobs by cause, and the mount faults by repository | `m32_mount_faults`, `m33_mounts_by_repo` | 2acac880914fb395, 9b0dbbf5b5235533 |
| The keeper inputs made again | `m34_side_bytes`, `m36_side_cause` | 9e51d414919ea68f, cd225561de25b18f |
| The actions by the source of their time | `m35_expected` | cc81e651827c17ee |
| The raw files | `m20_raw` | ed27796cad35edd0 |
| The training rows before and after 4.166.0 | `cmp_rows_t9` | 09210f1df123c1ba |
| The passes of the pool of the receiver | `m37_receiver_pool` | 560cb6a78378753f |
| The staging of 4.166.0: its times and its size (62,298 MB) | `stage.log` | e4c4fc0cbb45abf6 |
| The uploads of 4.166.0: times, files and sizes | `upload_go.out` | 55d9944daab8ae03 |
| The callers | `m28_callers` | c4c8f1650aaa1a2b |

The two estimates of the map that this spec replaces: the lock (−1,900, now +514 by dry run) and the time of the store (45 to 71 minutes, now 42 computed).
