# One form for the doubled code, and the training rows in the library: design

| | |
|---|---|
| Date | 2026-12-30 |
| Status | Approved by the owner on 2026-12-30 at 20:11:49Z, after round 5 of the reviews, with all eight points of section 2 in the form of the column "This spec" |
| Base | `main` at dd206275 (4.167.0), which holds the first id cycle since today. All numbers of this file are against `main` before it, at fc8354a9 (4.166.0) |
| Branch | `refactor/one-form-of-doubled-code`, when the owner approves |
| Commits | One. Section 10 gives the ground |
| Release | A version of its own, because the library changes. Section 9 |
| Records | Amendments of ADR-140 (training rows), ADR-088 (one way to publish) and ADR-055 (one loop for each of three metrics), and one changed sentence in ADR-149. No new ADR |

**This spec and its plan go into the commit.** No message id, no finding id and no section of this file goes into the library, the tests or the docs.

**Words of this file**

- "Trial" is a build in a scratch copy, to learn a price. Nothing of a trial is in the repository.
- "Measured" is a number from the diff of a trial, or from a run. "Estimate" is a judgment, and its start stands beside it.
- "Net" is lines added less lines removed. "Bare" is net without comments, docstrings and blank lines.
- "Row code" is the code that chooses or makes the rows of a fit. "Group" with a number is a group of the map of doubled code (section 13).
- "Mark" is the value of `time_source`. It says where the time of an action comes from.

## 1. What the owner gets

1. **1,522 lines less** (measured, net: library −662, scripts −817, tests −41, configuration −2). A build adds some lines back (section 8).
2. **One place for one rule.** These parts each stand once: the xShot and xCross models, the save and load of the two ghosts, the coordination passes, and the inputs of the two-arm fits.
   Three metrics have one loop for their table and for their model features, where they have two today (6.3).
   The later id cycles then change one place where they would change two.
3. **Training rows for a user of the library.** Four models get a public way from a match to the input of their `fit`: the ghost outfield model, the keeper retention, the xG model and the corner routine model.
   The run zones of the corners get their places from the same rows.
   For xG this matters most: the library ships no fitted xG model, so each user must fit one.
4. **One way to publish a model**, if the owner says so (section 5).
5. **No number of a shipped model and no stored result moves.** Section 7 has the proof. Some model features change on eight named inputs (6.3). No fit and no stored result reads these features.
6. **One released function gets a repair:** `add_player_influence`, for a table where a player has another team in a later match (6.3).

**What this cycle does not give.** No better model, no new metric, no new match for a fit, and no faster run. The row code alone makes the repository longer by 245 lines, not shorter.

## 2. The points of the owner's yes

The first form is the gold standard, for the ground beside it. Point 6 is the exception, and it says so. This spec is written in the first form.
**Point 8 is new work.** It is in no number of this file, and it comes in only with the owner's yes.

| | Point | This spec | The other way |
|---|---|---|---|
| 1 | **The row code of three trainers** (win probability, match outcome, time sources) | It stays in the scripts. It is the form of a file, or a short helper that trainers alone read, and it has no copy (4.3) | It moves too: library +147, scripts −102 (measured), and three more public names that stay for good. The inputs that the gates need for the time sources are not in this price |
| 2 | **The two steps from the corner places to the input of the routine fit** | They move to the library. Without them `CornerRoutineModel.fit` has no public way to its input (4.2) | They stay in the script: library −46, scripts +22, tests −8 (measured), and two public names less. A user then joins the start and the end of each run and encodes each corner, about 12 lines |
| 3 | **The five publish scripts** | They go. `hf_jobs publish` is the one way to publish (section 5) | They stay, on one shared form: scripts +163, tests +170 against this spec (measured) |
| 4 | **Two loops of one metric**, three times (`gk_influence`, `cover_shadow`, `player_influence`) | One loop for each. The two loops have drifted apart already, and one of them guesses a direction that nobody knows (6.3) | They stay: library +312, tests −35 against this spec (measured). The guess stays, and so does the fault of `add_player_influence` |
| 5 | **The other groups of the map** | Four come in, because they cost no new idea and their copies are equal or almost equal. The others stay out, each with its reason. They are 993 lines by the estimates of the map, and 610 of them are the two groups with a weak ceiling, 19 and 20 | Any line of the table in 6.1 can change its side. Its price stands there |
| 6 | **Two rules for a group of one value in ICC(1)** | Both stay, each says its rule, and one test holds the relation. **One rule is the cleaner form.** I do not take it here, because it moves stored numbers, and this cycle moves none (6.2) | One rule. The stored results of 6.2 then change when somebody runs them again, and those runs read private matches |
| 7 | **A weak read in `resolve_restart_geometry`** | It is repaired here: three lines change, and no stored number moves (4.5) | It stays. Then `gk_retention_cohort` cannot pass the gates, so it stays in the script too |
| 8 | **Four findings in older code**: a guess of the home team, two loads that can run code from a file, and a wrong team of the ball carrier (6.4) | With a yes they are repaired here: library −5, scripts −36, tests −11 (measured), and no stored number moves. The guess goes, and this cycle changes each trainer that guesses | They stay as they are, and this file stays as it is |

## 3. The four groups

The patches of the trial of the second builder are the start. All four apply to `main` and pass ruff.

| Group | Library | Scripts | Tests | Config | Bare | Taken as it is? |
|---|---|---|---|---|---|---|
| 1, xShot and xCross | +877 −1,292 = −415 | 0 | +94 −143 = −49 | −2 | −323 | Yes, with three changes. Two shared functions, `add_scores` and `score_xfns`, get an underscore in front, because the gates count them as public without it. One new test that reads a source gets the mark `repo_guard` (4.6). One guard reads the shared module too (4.2) |
| 2, `save` and `load` of the ghosts | +192 −421 = −229 | 0 | 0 | 0 | −170 | Yes, and its shared code becomes the reader of the corner models too (section 6) |
| 13, coordination drivers | 0 | +222 −346 = −124 | +64 −54 = +10 | 0 | −128 | Yes. Two of its tests get a new name: `test_the_one_pass_runs_the_preflight_before_its_for_each` and `test_every_artifact_consumer_tokens_the_provenance_of_its_params` |
| 14, publish scripts | 0 | +85 −308 = −223 | +42 −25 = +17 | −1 | −144 | **No**, if point 3 of section 2 holds. Then the five scripts go, and one thing of the patch stays: the refusal of an artifact with no feature contract (section 5) |

"Bare" counts library and scripts.

**Group 3 stays as it is.** Its trial saved 64 lines and made twelve clear functions less clear. The owner chose a form with four groups.

**What a user or a developer can see of the four groups:**

- `IntegrityError` of the xShot and the xCross model is one class now, in `tracking/_two_arm_model.py`. The old import paths stay.
- Some messages of a refused load and of a missing variant have one text for both models. Seven of 404 compared cases differ, and each is a message. The refusal of the two corner models names the two hashes too.
- The class name in the id of an Optuna study changes. That id also holds the commit, so no study could go on over a change of code before.
- `scripts/_coordination_corpus.run_pass` holds the steps of a coordination pass. The tokens of the shards stay, so the stored shards stay valid.

**Two weak points of group 2 stay, and I say why.** A hook returns two dictionaries, only to keep the order of the keys in `metadata.json`. The bytes of a bundled file are a promise, so the order must stay.
The shared code reads the model through `Any`. A typed protocol for two classes costs more lines than it guards. Tests run the checks of a load on each committed bundle.

## 4. The row code

### 4.1 The rule

`docs/howto/compute-pipelines.md` has the rule already: model code lives in the library, and the trainer keeps the stages, the stores and the files. The rows of a fit are model code. The form of a stored file is not.

### 4.2 What moves

| From `scripts/` | To the library | Library | Scripts | Tests | Gates | Who calls it |
|---|---|---|---|---|---|---|
| `train_ghost_outfield._subsample_frames`, `measure_f1b_feature_delta._subsample_frames`, and the lines inside `prepare_ghost_gk_training_data` | `silly_kicks.tracking.subsample_frames` | +19 | −42 | +32 | +3 | `prepare_ghost_gk_training_data`, `prepare_ghost_outfield_training_data`, `measure_f1b_feature_delta.py`, and a user before a fit |
| `train_pass_completion.pass_rows_for_match` | the field `PASS_COMPLETION_TRAINING.training_rows` | +15 | −6 | 0 | +1 | the trainer. `PassCompletionModel.fit` reads the same private filter |
| `train_xsuccess.onball_rows_for_match`, and its copy in `evolve_xsuccess_features.py` | the field `XSUCCESS_TRAINING.training_rows` | +16 | −9 | +4 | 0 | the trainer and the feature search. `XSuccessModel.fit` reads the same private filter |
| `train_ghost_outfield.extract_match`: the thinning and the carrier | the arguments `subsample_fps` and `carrier_params` of `prepare_ghost_outfield_training_data` | +18 | −7 | +18 | 0 | the trainer and a user |
| `train_corner_routines._snapshot_rows` | `silly_kicks.corners.prepare_corner_routine_training_data` | +88 | −29 | +7 | +8 | the trainer and a user |
| `train_corner_routines._moments`, `._term_matrix` | `silly_kicks.corners.corner_places_and_runs`, `.corner_term_matrix` | +46 | −22 | 0 | +8 | the trainer and a user of `CornerRoutineModel.fit` |
| `train_gk_retention.retention_cohort`, `.prepare_retention_training_data` | `silly_kicks.xtgk.gk_retention_cohort`, `.prepare_gk_retention_training_data` | +97 | −63 | +10 | 0 | the trainer and a user of `GkRetentionModel.fit` |
| `train_xg.shot_rows` | `silly_kicks.xg.prepare_xg_training_data` | +26 | −4 | +10 | +1 | the trainer and a user of `XGModel.fit` |
| **Sum** | 7 public functions, 2 fields, 2 arguments | **+325** | **−182** | **+81** | **+21** | |

"Gates" is the part of the test price that a public name brings: inputs, list rows and counts (4.6). `gk_retention_cohort` has the price 0 there, because three rows of the script go and three come. A field of a record has a price too when its type names a table: one list row for the pass completion.
It has another price: **`xtgk` reads `tracking` for the first time.** The C4 model gets a line for it, and its page is made again. No import goes the other way, and the check for import cycles is green.

All numbers are measured. The price by the three kinds of the row code: the 27 lines that repeat a rule cost library +50, scripts −33, tests and gates +40, and the two further copies scripts −24.
The 82 lines of the ghost and the corner rows cost library +106, scripts −36, tests and gates +33. Of the 113 other lines, the parts in this table cost library +169, scripts −89, tests and gates +29.

**The public functions, with their arguments and their results**

| Function | Arguments | Result | Count of what is left out |
|---|---|---|---|
| `subsample_frames` | `frames`, `subsample_fps` | the frames that stay | None. It leaves out frames by its own rule and no frame for a missing value. The frames with no game or with no period are thinned as one more period |
| `prepare_ghost_outfield_training_data` (exists) | new: `subsample_fps=None`, `carrier_params=None` | one table | `return_left_out=True` (exists) |
| `prepare_corner_routine_training_data` | `actions`, `frames`; by name `provider`, `return_left_out=False` | one table: a row for each player, moment and corner | `return_left_out=True`: the corners with no usable kick, as `kick` |
| `corner_places_and_runs` | `snapshots`, `places="all"` | three tables: the start places, the end places, the runs. A word that is not `all` or `detected` is refused | None. The caller counts the rows |
| `corner_term_matrix` | `runs`, `zone_model` | an array with a row for each corner | None |
| `gk_retention_cohort` | `actions`, `frames` | the actions with six more columns | None. It keeps each action one time, also when a label of the index repeats |
| `prepare_gk_retention_training_data` | `actions`; by name `pressure_column="pressure"`, `return_left_out=False` | the features, the labels and the match of each row | `return_left_out=True`: `time` and `label` |
| `prepare_xg_training_data` | `actions`, `frames` | one table: a row for each shot | None. It leaves out the penalty shoot-out, and a shot with a missing value stays with that missing value. An index whose labels repeat gives the same rows |

**One rule for the counts:** a function that leaves out a row for a missing value has `return_left_out=False`. With `True` it gives the counts too, as a dictionary by cause. The two ghost functions and the xShot and xCross functions have this form today.
The trainer passes the dictionary on in one line. No library function knows a stage, a store or a shard.

**What each function does with an estimated time.** A SkillCorner or a DFL action has a mark. The trainers name the marks that they learn from.

| Function | Marks |
|---|---|
| The corner function | It leaves out a corner whose kick only the estimated ball shows (`kick_estimated`), and counts it. No measure exists of how near such a kick is to the true one, and the shipped models do not learn from it |
| The ghost outfield and the retention functions | They read each mark, as the shipped models do. Their trainers name all six marks that the library writes. The docstrings say it |
| The xG function and the two fields | Their fits read StatsBomb events, and those have no mark |

So a user of these functions gets the rows of the shipped model, and `only_named_times` can stay in the scripts (point 1 of section 2).

**The shared rule stays with the model.** `fit` of the pass completion and of the xSuccess model reads the same filter as the training rows. So the two cannot drift apart.

**The two steps to the routine fit.** `corner_places_and_runs` joins the start and the end place of each player at each corner. `corner_term_matrix` makes one row for each corner from these runs, with the fitted zones. The code is the code of the script, word for word, and one check is new: another word for `places` than the two gave all places, also the estimated ones, with no message.
Both read the ids of a match and of a player as the caller spells them. So one id in two spellings gives two players today. After the first id cycle `corners` refuses such ids, and both functions call the same check (section 11). Until then their cases of the id gates are red on the trial (4.6).

**Two guards get a new subject.** A test holds that the xSuccess rows never carry the realized end of an action. It read the text of the trainer. After the move the trainer chooses no columns, so the test would stay green with nothing to read.
It now makes the rows from a table with all columns of the schema, and is red when `end_x` or `end_y` is in them. The second test holds that the xCross module never imports the pitch control. A part of that module stands in `_two_arm_model.py` now, so the test reads both files.
I looked at each test that reads the source of a changed file and says that something is absent, and found no third one. The build looks again on its final tree.

**An index whose labels repeat.** Two halves that somebody joins with `pd.concat` have one. The trainers read each match from a file, so no fitted row has it. In the first two rounds of the trial the retention function gave each action two times for it, and the xG function stopped. Both give the right rows now, and a test holds each.

**One copy of the corner rows stays:** `scripts/validate_corners._divergence_rows`. It walks two sources of one match side by side, so 9 of its 29 lines are equal. Its docstring names the library function in place of the script.

### 4.3 What stays in the scripts

| Code | Price of a move (measured) | Why it stays |
|---|---|---|
| `train_win_probability.match_shard` and its columns | library +51, scripts −43 | It chooses the columns of a stored file. The rows come from `goal_mask` and the training record, which are in the library |
| `train_match_outcome_dependence.extract_match_slice`, `.matches_from_shards` | library +42, scripts −34 | They write a list as a table that parquet can hold, and read it back. The list itself comes from the library |
| `_time_sources.only_named_times`, `.actions_by_mark`, `.MARKED_PROVIDERS` | library +54, scripts −25, 3 public names, and an input in the gates for 2 of them | One shared form exists, trainers alone read it, and no copy exists. The library has the column `time_source` for a user's own filter |

By the rule of 4.1 none of them is model code. **The owner decides it** (section 2, point 1).

### 4.4 What changes for an input that the data sets do not have

The three copies of the thinning did not do the same, so one form must choose:

- **Text frame ids.** The scripts sorted them as text, the library by their number. The library form stays. The schema has integers, so no stored row changes.
- **A frame rate that is missing.** One copy stopped with an error, two gave the frames back for a `NaN`. All three stopped with an error for `None` and `pd.NA`. Now each of the three marks gives the frames back as they are.
- **An empty table.** The lines in the library stopped, the scripts gave it back. The second form stays.
- **A table with more than one frame rate.** All three copies read the rate of the first row and used it for each match. So the answer changed with the order of the rows. Now each period of each match has its own rate.
  The trainers give one match for each call, so no fitted row was wrong. The public `prepare_ghost_gk_training_data` had this fault for a user with matches of two providers in one table.

- **A frame with no game or no period.** The copies left all of them out, with no message. Now they are thinned as one more period and none is lost. The lists of the gates count 0 such rows on the standing sample (4.5).

Three more inputs:

- At a corner with no period the script stopped. The library form leaves it out, and counts it with the corners that have no kick time.
- For a match with no frames the record of the corner stage now says 0 corners left out, where it had no entry.
- With no home team given, `extract_match` takes one from the frames. It took it from the thinned frames, and takes it now from all frames. The trainer gives the home team each time. With a yes at point 8 of section 2, no trainer takes it from the frames.

`prepare_ghost_gk_training_data` finds the ball carrier before the thinning, and the outfield function after it. **This stays**, because the other order gives other rows and so another model.

### 4.5 One repair: `resolve_restart_geometry`

**The place:** `silly_kicks/tracking/_gk_geometry.py`, lines 226 to 228. They read the period of an action, and the period and the time of a keeper frame, as the caller spells them.
A period as text gives another result than its number, and no message says so. A `pd.NA` in a column of objects stops the call with a `TypeError`.

**The input that reaches it:** a call with `distrust_native_origin=True`, a goal kick, and a frame with a detected keeper. No function of the library makes such a call.
`train_gk_retention.py` alone does, so no gate saw the place. The new `gk_retention_cohort` makes the call, and three cases of the gates turn red.

**The stored rows with such a period: 0, by the schema.** `SPADL_COLUMNS` and `TRACKING_FRAMES_COLUMNS` hold the period as `int64`, which has no text and no `pd.NA`.
The lists of the gates also record a count on the standing sample: 0 of 193,017 actions and 0 of 97,524,082 frame rows have no period.

**The repair:** the three reads go through `float_values`, as in the other functions. Three lines change and none is added. No stored number moves, and the gates hold the repair.

### 4.6 What the gates ask of a public function

Each public function with a table of actions or frames enters the id gates and the link gates of the repository. The first run had all 13 steps of the trial in the library. There 43 of 129 cases of the id gates were red (pandas 2):

| Cause | Red | What it needs |
|---|---|---|
| The gate has no input for a parameter, or its input has no corner | 35 | An input in `tests/id_gate/_inputs.py` |
| A list or a count does not know the function | 3 | A row or a number |
| A weak read of a period or a time | 5 | 3 in `resolve_restart_geometry` (4.5), 2 in the code that came from `train_gk_retention.py`: one line reads the time through `float_values` |

The inputs then showed two more things, which no input had reached before: the corner with no period (4.4), and ids that a table spells in two ways. `corners` refuses such ids after the first id cycle, so the new functions call the same check.
A later run of each new entry of the gates gave one more list row, for the record of the pass completion model. Round 3 gave one more, for a frame with no period in `subsample_frames` (4.4).

Six cases of the other registry gates were red too (629 cases). They need two rows for new modules, the line in the C4 model, and the rows of the link gates. Four of the six come from group 1 as well: its trial did not run these gates.
The one loop of 6.3 turned three cases of the link gates red. Their registry names each function that reads the link of an action to a frame. Seven names of the old loops go and one name of the new one comes.
One more guard was red, and the first round did not run it: a new test of group 1 reads a source and had no mark `repo_guard`. It has the mark now.

**With these entries, on the form of this spec (pandas 2):**

| Gates | Green | Red |
|---|---|---|
| The id gates, the cases of each entry that this round changed | 172 | 3: the three `corners` functions with one id in two spellings. The first id cycle closes them (4.2) |
| The link gates, with the changed test files beside them (7 files) | 640 | 0 |
| The gate of an action with no time, the cases of the changed entries | 18 | 0 |
| The 84 guard files that the first round did not run | 1,972 | 1: it asks git if a folder is ignored, and a scratch copy is no git repository. In the repository git ignores that folder |
| Round 3: each changed test file, the link gates, and the files of the three metrics (18 files) | 525 | 0. On pandas 3: 428 green (17 of the files; `test_cover_shadows.py` needs a package that this environment does not have) |
| Round 3: 48 more files that reach a function that this round changed | 1,532 | 0 |
| Round 3: the id gates, the cases of each entry that this round changed | 174 | The same 3 |
| Round 3: the gate of an action with no time, the same entries | 17 | 0 |
| After round 3: the test file of the three loops, with the stronger test of 6.3 | 19, on each version of pandas | 0 |

**A red case that round 2 did not show.** `tests/scripts/test_trainer_time_sources.py` was not in a run on the last tree of round 2. One case of it was red there: it gives a corner the mark `kick_estimated`, and asks that the list of the trainer decides if that corner is learned. Since round 2 the library function leaves out such a corner by itself (4.2). The case has the mark `derived` now, which the trainer alone decides on. The case for `kick_estimated` stands beside it, and it was green. No code changed.

## 5. One way to publish

**The question.** Five scripts, `publish_{ghost_gk,ghost_outfield,xshot_occurrence,xcross_attempt,xsuccess}.py` (391 lines), and the command `hf_jobs publish` (`adopt.py`) do the same act through the same function, `publish_model_with_card`.

**Who uses the scripts** (a search over the repository, and over the other repositories of the owner on the PC):

| Place | Use |
|---|---|
| The runbook `docs/howto/hf-jobs-training.md` | None. It publishes with `hf_jobs publish` alone since 2026-10-21 |
| CI, the other scripts, the other how-tos, the other repositories | None |
| Tests | Six files run or read them, and one list of the gates names four of them |
| A docstring in `_ghost_gk.py`, one line in `docs/context/trained-models.md`, one row in `pyproject.toml` | They name them |
| Five decision records | ADR-149 names them in a rule of today: its sentence changes. ADR-088 gets the amendment of this cycle, and the amendment names ADR-070 (point 3), ADR-072 and ADR-083, which describe the scripts. These three stay as the record of their day |
| Old plans, specs and change-log entries | History. The last plan that ran one is of 2026-10-01 |

**What `hf_jobs publish` does not do:**

| Missing | Judgment |
|---|---|
| It refuses no artifact with no feature contract. Two of the five scripts do | **It must come with the change**, as `require_feature_contract` in `_hub_publish.py`. `hf_jobs publish` calls it in the loop that runs before the first upload, so a bad artifact stops the command with nothing uploaded. `publish_model_with_card` calls it too |
| Two scripts load the upload with the warning on a missing contract as an error | The refusal before the upload answers it. The upload holds the same files |
| A folder that no campaign made | Not needed. The runbook makes each public model in a campaign. For a single case `publish_model_with_card` stays callable |
| A repository that the manifest does not name | On purpose. The manifest is the list of the public models |
| A check of a local folder with no network (`--verify-only`) | `load` of the model checks the hashes, the chirality and the feature contract. The sample prediction of the scripts goes |
| A compare of predictions after the upload | It compares the file `SHA256SUMS`, the card and the set of files, and it loads the model. The load checks each hash, so the listed files are equal and give equal predictions. For the xSuccess model the list holds `model.json` alone. Its `metadata.json` holds the calibration step, and no hash covers it. The load tests it against a sample prediction of the same file. `metrics.json` is not in `SHA256SUMS`, and nothing reads it back. No script compared these files either |

**For which models the refusal is right.** The contract stands in `metadata.json` for the ghosts, the two-arm models, the run zones and the xSuccess model. It stands in `model.json` for the receiver, the pass completion, the win probability and the xG model. The refusal reads both files.
The match outcome, the keeper retention and the corner routine model write no contract, so this way refuses them. None of them is a model of the Hub. All ten Hub artifacts of the manifest have a contract.

**The tests that go with the scripts.** Seven, and each property has another holder:

| Test that goes | What it holds | Who holds it after |
|---|---|---|
| `test_publish_ghost_gk_variant.py`, the case of the feature count | A position-only keeper ghost is saved, loaded and predicts from its own names | `test_velocity_variant_resolution.py::test_ghost_position_only_fit_save_load_predict_roundtrip` |
| the same file, the sweeper | A keeper ghost with a wider grid is saved and loaded | `test_ghost_gk_grid_refactor.py::test_extended_grid_round_trips_through_save_load` |
| `test_train_ghost_outfield.py`, check of a folder and refusal | The outfield ghost is saved and loaded. No contract means a refusal | `test_ghost_outfield_model.py` (save and load); two new tests, one in `test_hub_publish_guard.py` and one in `test_publish_verify.py` |
| the same file, the missing card | No card means a refusal before any network | `test_hub_publish_guard.py::test_publish_model_with_card_refuses_missing_card` |
| `test_xsuccess_drivers_smoke.py`, the shared function | The script publishes through `publish_model_with_card` | It goes with the script. `test_publish_verify.py` holds it for `hf_jobs publish` |
| `test_from_variant_serve_identity.py`, the position-only artifact | The bundled position-only xShot model loads, and predicts from its own names | `test_position_only_bundled.py::test_bundled_position_only_loads_clean` and `test_velocity_variant_resolution.py::test_xshot_position_only_fit_save_load_predict_roundtrip` |
| `test_xshot_occurrence_integration.py`, check of a folder | An xShot model is saved, loaded and predicts | `test_xshot_occurrence.py`, the round trip of save and load |

**The price** (measured, against `main`): scripts −375, tests −141. With the shared form and the same refusal it is −212 and +29. `publish_model_card.py`, which pushes a card alone, stays.

## 6. The other groups of the map

### 6.1 In or out

"Measured" is from a trial on top of the four groups. "Estimate" is the number of the map, with no trial. All are net lines saved.

| Group | Lines | In? | The reason | Can it move a fitted model or a stored result? |
|---|---|---|---|---|
| 2.4, two loops of one metric, three times | 277, measured (library −312, tests +35) | **In** | 6.3 | No. No fit, no script and no stored result reads the changed columns |
| 4, factories of `*_xfns` | 70, estimate | Out | The same case as group 3: public functions with their docstrings | No fit here. The VAEP models of consumers read them |
| 5, team shape and shape graph | 60, estimate | Out | They build the key and turn the result in different ways | Stored columns of consumers |
| 6 and 7, the two corner models | 31, measured (library) | **In** | The code for the checksums is equal to the shared form of groups 1 and 2 | No. The bytes of a saved bundle stay |
| 6, the eight other checksum forms | 14, estimate | Out | They differ in the files, the rule for line ends and the error class | No, but a file that loads today could stop to load |
| 8, probes of `gkdv`, `restdefense`, `territorial_defense` | 57, estimate | Out | One is a copy on purpose, with its own constants | The stored numbers of the validity memos |
| 9, pressure and spread kernels | 41, estimate | Out | A shared angle moves the last digits | **Yes**: `gk_retention` and `xg`. It would need a fit |
| 10, two kernels of xT | 24, estimate | Out | The proof costs more than the gain | **Yes**, each fitted xT, if a rule changes |
| 11, labels with xG | 28, estimate | Out | Goals for and goals against are clear as two functions | **Yes**, each VAEP fit with `xg_column` |
| 12, defensive credit, action and atomic | 13, estimate | Out | The gain is too low for a shared form | No |
| 15, the two causal harnesses | 61, measured (scripts) | **In** | Five functions are equal, letter by letter. They move to `scripts/_causal_validation.py` with no change | No. No rule changes |
| 16, the inputs of the xShot and xCross studies | 64, measured (scripts −66, tests +2) | **In** | One stage in two copies. The family module `_two_arm_trainer.py` is its place by ADR-140 | It is a stage of two fits. The files of the stage are equal (section 7) |
| 17, two calibration drivers | 32, estimate | Out | The objective is most of each | The chosen defaults, if a rule changes |
| 18, fixtures of IDSSE and Metrica | 29, estimate | Out | One half is Metrica. The gain is too low for a change of committed fixtures | The committed fixtures |
| 19, ten long `main` functions | 340, estimate, a weak ceiling | Out | Single equal lines, not one shared step. Some of these files are among the 37 old drivers, which are an item of their own | The manifests |
| 20, options of the parsers | at most 270, estimate | Out | 74 files for texts of help. Groups 13 and 14 take their part already | No |
| ECE, two places | 9, measured (scripts) | **In** | 6.2 | No stored result. Six pinned values of one test stay equal |
| ICC(1), three places | 0 | Both stay | 6.2 | 6.2 |
| `_subsample_frames`, a second copy | 22, measured (scripts) | **In** | Section 4 | No |
| `_databricks_connect`, two places | 9, estimate | Out | It goes with the removal of Databricks | No |
| Four logistic `fit` functions | 6, estimate | Out | Two fill a missing value, two drop the row | **Yes** |
| The rest of section 2.3 of the map | 0 to 10 for each, estimate | Out | Each place has 2 to 10 lines, and a shared form costs as much | No |

**The lines "Out" are 993 in sum, by the estimates of the map, without its last row.** "Out" means out of this cycle. No line of this table goes on a list by itself. The owner can move each of them in.

### 6.2 Two statistics whose copies differ

**ECE.** `silly_kicks.calibration_metrics.ece` stays, and `scripts/hf_jobs/headtohead.ece` goes. They differ for a value on the edge of a bin, by up to 0.02 for probabilities with two digits.
Three scorers read the script form: pass completion, win probability and xSuccess. They compare a new model with the old one in the folder of a campaign. No stored result holds such a number.
One test pins six values of the script form (`tests/scripts/hf_jobs/test_hf_per_model_characterization.py`). They are equal with the library form, on both versions of pandas, and this file is the check of the step.
The `metrics.json` of each model has the library form already. So after the change the compare and the record of a model use one rule.

**ICC(1).** The library drops a group of one value. The scripts keep it. Both are estimates of the same number:

| True value | Groups of one value | Kept: mean (spread) | Dropped: mean (spread) |
|---|---|---|---|
| 0 | 60 % of 60 | −0.004 (0.133) | 0.003 (0.103) |
| 0.1 | 60 % of 60 | 0.100 (0.130) | 0.099 (0.116) |
| 0.3 | 60 % of 60 | 0.285 (0.119) | 0.279 (0.118) |
| 0.3 | 60 % of 300 | 0.297 | 0.297 |

(400 runs for each row.) With 60 groups both means are below a true value of 0.3. With 300 groups both come near to it. So a group of one value does not inflate the estimate. The table says no more than that.
In a single run the two forms can differ much. The largest difference is 0.29 in these runs. It is 0.79 in the run of the map, which has 12 groups, about 40 % of them with one value.

**One rule is the cleaner form.** A reliability number must not depend on the file that computes it. This spec keeps two for these reasons:

- No stored number may move in this cycle, and one rule moves some of them when they run again.
- A script cannot import the library form. `_group_metrics` is private by a recorded decision, and the list of private imports may only shrink.
- A shared form saves no line.

What changes here: both docstrings name their rule and the other form. The library docstring says today that a group of one value would inflate the estimate. The run does not show that, so this sentence goes.
One test holds that the two forms are equal when each group has two values or more.

**What one rule would reach.** A result changes only if it holds a group of one value:

| Stored result | Rule today | What the committed files show about groups of one value |
|---|---|---|
| `tf19_signoff_power` | library | **It holds some.** 8 of 41 keepers have one match |
| `tf52_team_kpi_reliability` | scripts | Not shown. 317 of 354 teams have both halves of the split, and 136 of 142 for Wyscout. So groups of one match are likely |
| `tf58_team_coordination` | scripts | Not shown. The file has 900 entries of ICC(1). 47 of them have a value, and those have 150 to 1,255 groups with two values or more. 559 entries have no such group, and both rules give no number there. The file does not count the groups of one value |
| `corner_routines` | scripts | Not shown. 2,298 units in 205 groups. Its permutation test reads the same function |
| `gk_decision_construct_validity` | scripts | Not shown. 1,829 units in 149 groups |
| `corner_gk_construct_validity` | scripts | Not shown |

"Not shown" means that a count needs the rows of the run, and the committed files do not hold them.

### 6.3 One loop for a metric

`gk_influence`, `cover_shadow` and `player_influence` each have two functions. One adds columns to the actions (`add_*`). The other gives the same columns to a VAEP model (`*_xfns`). Each of the two has its own loop over the actions, with its own cache and its own rules.

**They have drifted apart.** I compared the two on a committed half of an open match, 40 actions, and on three changes of it:

| Input | The columns (`add_*`) | The model features (`*_xfns`) |
|---|---|---|
| The half as it is | | Equal, for all three metrics |
| Two actions of one frame and one team, 0.4 m apart | Each action has its own lanes | `cover_shadow`: the second action gets the lanes of the first. The highest score of one defender differs in 27 of 80 rows, by up to 0.045, and the number of blocked receivers in 2 |
| A ball with no y | The time to the near and the far post takes the left post as the near one | `gk_influence`: the ball is put on the middle line of the goal. The time to the near post differs in 40 of 40 rows, by up to 0.5 s |
| No attacking direction | The threat columns are missing, because nobody knows the end | **`player_influence`: 40 of 40 rows have a threat, as if the team played from left to right.** That is a guess. No message says so |

The last row is a fault. The repository has the rule since ADR-055: a direction that is not known is a missing value. The repair of that cycle reached the columns and not the model features, because the second loop is another place.

Five more differences. A run on made frames shows each of them but the third, which is by reading:

- **Two matches in one table, `player_influence`.** The model features keep the direction for a period and a team, and not for the match. A row of one match then gets the direction of the other match.
- **A zone name that nobody knows, `gk_influence`.** The columns skip it with a warning. The model features stop with an `AttributeError`.
- **An input that the metric refuses, `cover_shadow`.** The columns stop. The model features give a warning and missing values, which hides a wrong input. The one loop stops.
- **An empty list of zones, `gk_influence`.** The columns take the six-yard box for it. The model features gave no zone column, so 9 columns and not 15.
- **An action with no period, `player_influence`.** The columns give a missing value. The model features stopped with an error.

**The new form:** the loop of `add_*` is the one loop. The model function joins the actions of the three game states to one table and runs the loop one time over it. So each input above gives the model the values of the columns.
One new test holds it for the three metrics. It is red on the old code for the first and the third change of the table, and green on the new code.

**One released column function changes: `add_player_influence`.** Its old loop kept one list for the whole table, from a player to a team, and the first team of a player stayed. So in a table with two matches a player who has another team in the second match counted for the first team there. No message said so. A table of a season with a transfer is such an input, and so are ids that a provider makes new for each match.
A made example: the second match alone has the threat 51.20 for its own team and 462.46 for the other team. In a table with the first match `main` gives 247.71 and 265.95. The new form gives 51.20 and 462.46 in both.
I also joined the committed half with a copy of it where two players change sides. There 40 of 80 rows of the threat columns and 8 of the area columns differ from `main`. I compared the columns of the three `add_*` functions with `main` on five inputs, 15 cases: 14 are equal, and this one differs. One test holds for the three metrics that each match in a table of two keeps the values that it has alone. It is red on `main` for this function, and green on the new form.
It asks that each column of the metric has a value, and that the second match has other values than the first. On a wrong copy of the loops, whose cache leaves out the match, it is red for all three metrics.

**What this can move.** No trainer, no other script and no stored result of this repository reads one of the three model functions. A search in the five other repositories of the owner that use the library finds none either. A user with a VAEP model on these features gets other values for the inputs above. A user of `add_player_influence` gets other values for a table with several matches, when a player has another team in a later one. The change-log says both.

**The time.** The kernels run as often as before: 37, 37 and 39 times for the three metrics on 40 actions with three game states. The table has the time of one call on the committed half (345,000 rows of frames), the least of several calls:

| | 2 actions, `main` | 2 actions, new | 40 actions, `main` | 40 actions, new |
|---|---|---|---|---|
| `gk_influence` | 0.64 s | 0.37 s | 1.16 s | 0.89 s |
| `player_influence` | 0.66 s | 0.38 s | 1.03 s | 0.89 s |
| `cover_shadow` | 0.97 s | 0.58 s | 2.83 s | 2.41 s |

The new form takes less time in each cell.

### 6.4 Four findings in older code

An audit of the first id cycle found the first three. The fourth came from a search for more places with the fault of `add_player_influence` (6.3). **They are a point to decide, and no part of the scope yet.**

| | Place | What it does today | Weight |
|---|---|---|---|
| a | `scripts/train_ghost_outfield.py`, `_home_team_for` | It takes the home team from the map of the data set, then from a `meta.json`, then the first team of the frames. No message says which. A file `meta.json` that cannot be read is passed over in silence. A wrong home team turns the sign of `score_diff` | Medium |
| b | `silly_kicks/calibration/_xt.py`, `load_xt` | It loads a file with `allow_pickle=True`. A prepared file can then run code on the PC of the user | Medium |
| c | `scripts/train_ghost_gk.py`, the list of keeper ids | The same, in a script | Low |
| d | `silly_kicks/tracking/_ball_carrier.py`, `infer_ball_carrier` | It keeps one team for each player of the whole table. In a table with several matches a player who has another team in a later match gives the wrong `ball_carrier_team_id`, with no message. `derive_team_in_possession` passes it on | Medium |

**Finding a has two more places.** `scripts/train_xcross_attempt.py` takes the first team in the same way, and `score_differential` gets the wrong sign there. So the repair is one function for both trainers.
`scripts/train_xshot_occurrence.py` takes the first team too, and no number depends on it: the library does not read the home team for the rows of xShot. There the argument becomes optional, as in `compute_xshot_occurrence`, and the trainer gives none.

**What I measured, by reads alone:**

- **No match reaches the guess of finding a: 0 of 1,293.** The one store of tracking matches holds 1,293 matches. The list of each fit on tracking data is a choice from it. Each match has its home team in the map. The store has no `meta.json`, and the reader of the data sets knows no layout with one.
- **The guess would be wrong for many.** The ghost outfield fit has 179 matches. In 56 of them the first team of the frames is the away team: 53 of 108 of SkillCorner, 3 of 7 of IDSSE, 0 of 64 of Gradient Sports.
- **Finding b: the file of `save_xt` loads with `allow_pickle=False`.** It holds numbers and one text, and `save_xt` has had this form since its first version. One stored file of June 2026 loads too.
- **Finding c: the old lists do not load with `allow_pickle=False`.** The 15 stored keeper lists of old runs are arrays of objects, and the load refuses them. A list as text loads. The campaign file does not use this argument, so no fit reads such a list today.
- **Finding d: a run shows it on `main`.** Two made matches in one table, and two players change sides: the carrier of the second match has the team `A` alone and `B` in the table.
- **Who gives it several matches.** 17 places in 13 files of the library call the function. Each passes the table of its caller on. The trainers and the seven scripts that call it give one match for each call. I read each of these calls, and ran none of them with two matches. So by this reading no fitted row and no stored result has the fault. A user who gives a season to `infer_ball_carrier` has it. So has a user of a function that reads the team of the carrier, as the xShot score does. `ball_carrier_at_action` gives the player alone, and that is right.
- **The class of finding d is closed.** I listed the lookups from a player to a team in the library and the scripts (128 places), and read them. `add_player_influence`, its old model function and this one are the only places that leave out the match. The others hold one match, or keep the match and the period, or read one frame.

**The repair, and its price** (measured on a scratch copy of the tree of this spec):

| | Repair | Library | Scripts | Tests |
|---|---|---|---|---|
| a | One function `home_team` in `scripts/_driver_sources.py`, for both trainers that read it. A match with no home team in the map is left out, and the run records it. The keeper ghost has this rule today. The branch for `meta.json` and the first team go, in all three trainers | +4 −4 = 0 | +29 −65 = −36 | +35 −72 = −37 |
| b | `allow_pickle=False`, with one test that a file with an object array is refused | +2 −2 = 0 | 0 | +8 −1 = +7 |
| c | `allow_pickle=False`, and the help says that the list is text. An old list is written one time as text before it is used | 0 | +2 −2 = 0 | +2 −2 = 0 |
| d | The lookup keeps the match beside the player | +7 −12 = −5 | 0 | +30 −11 = +19 |
| **Sum** | | **−5** | **−36** | **−11** |

The six test files that it changes and 9 more files are green on both versions of pandas (347 and 347 cases). ruff finds nothing, and pyright gives 0 errors.

**How finding d is proved.** A test compares the function with an old copy of its first step. That copy has no team by match. So the test makes this one lookup from the raw list of the old copy. The compare of the inner tables leaves the old lookup out. The whole output stays under the compare, each column, on each case of the test: 24 tables, each with one match. Beside it I compared the output on the 12 committed tables of frames with one match, 5,804 to 345,000 rows: each column is equal. One more test has two matches where two players change sides. It is red on `main`.
**Its time** on the largest of these tables, the least of several calls: 0.39 s on `main`, 0.33 s in the new form. On the others the difference is below 0.04 s, in both directions.

**My view: they fit this cycle.** It changes each trainer of finding a. Findings b and c are one line each with a test. Finding d is the same fault that 6.3 repairs in `add_player_influence`, in the function beside it. The rows of the stored data sets stay equal, because no match reaches the guess. The proof of section 7 covers that on the 47 matches.
Three things can be seen, and the change-log names each that a user of the library meets. `load_xt` refuses a file that needs a pickle. `infer_ball_carrier` gives another team for the tables of finding d. A data set with no home team for a match gives fewer rows, and the run says which match and why. With no `home_teams.json` at all it gives none.

## 7. The proof that no number moves

**No fit and no job is needed.** The rows of each fit are equal, and the parameters do not change. A fresh fit of the two shared model classes gives equal files. The tests of the trainers fit toy models in the CI.

| What | How | Result of the trial |
|---|---|---|
| The training rows | The old and the new function on the same input: values, types, order, index, counts and warnings. A committed half of a match with its tracking, one open match, made matches | 169 of 180 cases equal, on both versions of pandas. The other 11 have three causes, and 4.4 names each: frame ids as text (6), a frame rate that is `NaN` (3), and the record of a match with no frames (2) |
| The training rows on the committed match of each tracking provider | The same, through the reader of the library: the open SkillCorner match (a real match, cut), a slice of a DFL match (real), the Gradient Sports delivery (made) | 57 of 57 cases equal, on both versions. 45 of them have rows: 17 of 19 for DFL, 18 of 19 for SkillCorner, 10 of 19 for Gradient Sports. The made Gradient Sports match gives no row of the keeper ghost, of a corner or of a goal kick. The run on the 47 matches closes that |
| The study inputs of xShot and xCross | Each file of the stage, old and new, 16 settings | 136 of 136 rows equal in value on both versions. The configuration of xCross has the same entries in another order |
| The models of groups 1 and 2 | Save, load, fresh fit, refusals, scores | 397 of 404 equal on pandas 2, 410 of 417 on pandas 3. The other 7 are texts of messages |
| The coordination drivers | 11 passes of four drivers on two made matches | Each folder, shard and manifest has the same bytes, on both versions |
| The two corner models | Save and load of the two committed bundles, and a load of a folder that is broken or has other line ends (14 cases) | 10 of 14 equal, on both versions. The other 4 are the text of one message, which names the two hashes now |
| The ECE step | The six pinned values of `test_hf_per_model_characterization.py` | Equal on both versions |
| The three loops, new against new | The columns against the model features, 4 inputs, 3 metrics (6.3) | New code: 12 of 12 equal. Old code: 9 of 12 |
| The three loops, new against `main` | The columns of `add_*`, 5 inputs, 3 metrics (6.3) | 14 of 15 equal. The other one is the repair of `add_player_influence` |

The build runs each of these scripts again on its final tree, against `main`, on both versions of pandas. **A difference that this file does not name (4.4, 6.3, and the texts of messages) stops the build.**

**One run on real matches, in the build.** The trial has no real Gradient Sports match. Of SkillCorner it has a cut of one open match. No fit runs in this cycle, so a changed row of these providers would stay unseen until the next fit.
So the build compares the old and the new rows on the standing sample: 47 matches, 30 of SkillCorner, 10 of Gradient Sports and 7 of IDSSE.

| | |
|---|---|
| Functions | Each function of this cycle that reads frames: the thinning, the rows of the two ghosts, the corner rows with their runs, the retention rows. The columns of the three loops too, on the first 40 actions of each match |
| Place | The DGX, from the files that are there. Nothing is downloaded, and no row file leaves it |
| Output | Sums alone: cases, equal cases, and the cause of each difference. No value of a match |
| Bar | Each case is equal, but for the inputs that 4.4 and 6.3 name. Another difference stops the build |
| What it cannot see | A table with several matches, because it gives one match for each call. The trainers do the same, so no fit has this input. For the columns of the three loops the test of 6.3 holds it |
| Before it | Its script and the hash go to the supervisor. Its time is not measured; the script runs on one match first and says it |

**The tests of the trial.** On the tree of the second round 109 of the 414 files of the table below ran whole on pandas 2. On pandas 3 it was 19. All are green but for the one case of 4.6. The 21 e2e cases with made or committed data are green on pandas 2.
The third round changed 13 files. On its tree the 18 files of 4.6 ran again, 17 of them on both versions of pandas. 48 more files ran on pandas 2. The compares of this section that read a changed function ran again too. ruff finds nothing, and pyright gives 0 errors.
After the third round one test changed (6.3), and its file ran again on both versions of pandas.

**What the build runs as its proof:**

| What | Files | Where |
|---|---|---|
| The changed test files, and the guards of the repository | by path, on both versions of pandas | On the PC, one process at a time |
| Each test file that names a changed module, and each guard: 414 files | The trial ran 109 of them whole on pandas 2 and 19 on pandas 3. 305 ran on neither | The full CI before the commit, the cases with no slow mark on both versions |
| The cases marked slow: 74, in 31 of these files | A local run leaves them out. Nine of the files hold the parity of whole trainers | The full CI, one time |
| The cases marked e2e: 40, in 11 of these files | No CI leg runs them. 21 use made or committed data. 13 read a real match of a provider. 6 read the lakehouse | The 21 on the PC. The 13 on the DGX: such a run can fetch a match, so it is a question first. The 6 do not run, because the lakehouse is no approved source |

One cause gave red tests in four files of group 16. They looked for the study stage in the two trainers, and it stands in `_two_arm_trainer.py` now. Five lines of tests change and two come.
A search over all test files for each name that left its module finds no other place. But a search does not see each kind of use, so the estimate of section 8 holds a part for such tests.

## 8. The size

Net lines by group. They become the limits of the build.

| Part | Library | Scripts | Tests | Config |
|---|---|---|---|---|
| Groups 1, 2 and 13 | +1,069 −1,713 = −644 | +222 −346 = −124 | +158 −197 = −39 | −2 |
| Group 14 and the end of the five scripts | 0 | −375 | −141 | −1 |
| The row code (4.2), with its gate entries | +325 | −182 | +102 | 0 |
| Corner models, causal harnesses, study inputs, ECE (section 6) | −31 | −136 | +2 | +1 |
| One loop for three metrics (6.3) | +215 −527 = −312 | 0 | +35 | 0 |
| **Measured, against `main`: 108 files** | **+1,649 −2,311 = −662** (bare −533) | **+445 −1,262 = −817** (bare −600) | **+392 −433 = −41** (bare −29) | **+4 −6 = −2** |
| What a build adds (estimates) | +4 to +12 | 0 to +5 | +30 to +80 | 0 |
| **Limit** | **−658 to −650** | **−817 to −812** | **−11 to +39** | **−2** |

Documentation: +50 to +95 (estimate), without this spec and its plan. It holds the three amendments, the sentence of ADR-149, the change-log entry and one line of the C4 model, whose page is generated again. Four files of `docs/context/` get lines: `trained-models.md`, `corners.md`, `xt-gk.md` and `event-metrics.md`.
`AGENTS.md` gets no line: it is 2 bytes below its limit, and 4 bytes after the first id cycle.

**Where the estimates come from.** Tests: a direct test of about 10 lines for `prepare_gk_retention_training_data`, the one public function that has none of its own yet.
One test each for the id case of the three `corners` functions, for ICC and for the corner bundles. Up to 20 lines more for tests that look for moved code at its old place.
Library: the call of `require_typed_ids` in `corners`, and the two sentences of ICC.

**The other way at a point of section 2,** against this spec: point 1: library +147, scripts −102. Point 2: library −46, scripts +22, tests −8. Point 3: scripts +163, tests +170. Point 4: library +312, tests −35. A yes at point 8: library −5, scripts −36, tests −11.

**The time.** I estimate two to three hours of my own work from the approved plan to the review. It starts from the trial, which stands as code. Four things come on top: the run on the 47 matches, the reviews, the CI (22 to 25 minutes for a run) and the answers of the owner.

## 9. The release

**A version of its own.** The library changes: public names come and messages change. The number is fixed when the commit is prepared. It is a minor step, because names come and none goes.

| | Names |
|---|---|
| **Come** | `silly_kicks.tracking.subsample_frames`; `silly_kicks.corners.prepare_corner_routine_training_data`, `corner_places_and_runs`, `corner_term_matrix`; `silly_kicks.xtgk.gk_retention_cohort`, `prepare_gk_retention_training_data`; `silly_kicks.xg.prepare_xg_training_data` |
| **Get more** | `prepare_ghost_outfield_training_data`: `subsample_fps`, `carrier_params`, both `None` by default, so a call of today gives what it gives today. `PASS_COMPLETION_TRAINING` and `XSUCCESS_TRAINING`: the field `training_rows` |
| **Change** | The texts of some messages (section 3). `add_player_influence` for a table with several matches, when a player has another team in a later one (6.3). `gk_influence_xfns`, `cover_shadow_xfns` and `player_influence_xfns` on the inputs of 6.3. `prepare_ghost_gk_training_data` for a table with more than one frame rate, and for frames with no game or no period (4.4) |
| **Go** | No public name of the library. Five commands of the scripts, which the wheel does not hold |

The bundled weights do not change, so no model goes to the Hub. The lakehouse names `tracking/_ghost_gk.py` by its path. That file stays, and a search in its code finds no other private name that this cycle moves.

## 10. The order, and the gates of the owner

**One branch and one commit.** No model ships and no data set is made, so no second commit has a ground of provenance. The commit holds the code, the tests, the docs, this spec and its plan.

| Step | Act | Gate |
|---|---|---|
| 1 | Reviews of this spec by A, B and the supervisor | |
| 2 | The approval of this spec, with the points of section 2 | **Gate: spec** |
| 3 | The plan and its reviews | |
| 4 | The branch from `main` at dd206275 or later. The build with its tests first, for each public function. The proof of section 7, with the run on the 47 matches. The guards of the repository, once by path | |
| 5 | `/final-review`, with its five audits on the change of this cycle, and `/c4`, each with a written record | |
| 6 | Reviews of the whole by A, B and the supervisor, on the tree that step 5 leaves | |
| 7 | One commit and push to a throwaway branch, with a draft, for the full CI | **Gate: CI** |
| 8 | The commit, the push and the pull request | **Gate: commit and push** |
| 9 | The merge, when the CI is green | **Gate: merge** |
| 10 | The tag and the release to PyPI, when the CI of `main` is green | **Gate: release** |
| 11 | The throwaway branch and the scratch copies go | **Gate: delete** |

Each gate is a question of its own, and an answer is used up by its act.

## 11. The meeting with the id cycles

**The first id cycle is in `main` since 18:14Z of this day, and this build starts from it** (dd206275, 4.167.0). It changed 62 files and added six. Thirteen files of code and tests are in this cycle too:

| File | The first id cycle | This cycle |
|---|---|---|
| `silly_kicks/corners/__init__.py` | the docstring | three new names |
| `silly_kicks/corners/_routines.py` | two calls of `require_typed_ids` | the checksums (section 6) |
| `scripts/_two_arm_trainer.py`, `train_ghost_outfield.py`, `train_gk_retention.py`, `measure_f1b_feature_delta.py` | another function reads the data set | sections 4 and 6 |
| `tests/scripts/test_train_corner_routines.py`, `tests/test_public_api_examples.py` | text ids; one line | the new place of three functions; list rows |
| `tests/id_gate/_inputs.py`, `tests/invariants/test_action_with_no_time.py` | the typed form of an input | the inputs and rows of 4.6 |
| `tests/id_gate/test_id_gate.py`, `test_missing_value_gate.py`, `test_key_spelling_gate.py` | ceilings and counts | ceilings and counts |

The change-log and the version are in both as well. A dry run of the join leaves four places to join by hand, one in each of these files: the import lines of `corners/_routines.py`, and the numbers in the three files of the gates.

**With a yes at point 8 two more files are in both:** `scripts/_driver_sources.py` (the first id cycle: the reader gives the ids as text; this cycle: the home team of a match) and `scripts/train_ghost_gk.py` (another function reads the data set; the load of the list of keepers). Both join by themselves. The import lines of `train_ghost_outfield.py` are then a fifth place by hand. The price of point 8 in 6.4 is measured on the tree before the first id cycle.

**After it, `corners` is strict on ids.** So the three new functions of `corners` call `require_typed_ids`, and each has a case in `tests/corners/test_id_form.py`.

**What each later id cycle finds:**

| Id cycle | Files of this cycle in the packages that it opens |
|---|---|
| 2, converters; 3, `gkdv` and others | None |
| 4, small models | `xg/_features.py`, `xsuccess/_model.py`, `xsuccess/_training.py`, `expected_passing/_model.py`, `expected_passing/_training.py`, and the new `xtgk/_retention_training.py` |
| 5, `vaep` and others | None. With the other way at point 1 of section 2: `win_probability/_training.py` |
| 6, tracking functions | `tracking/features.py`: one loop for each of the three metrics of 6.3, where it finds two today |
| 7, tracking models | The new `_two_arm_model.py`, `_two_arm_objective.py` and `_model_files.py` in place of double code in the two models; `_ghost_gk.py`, `_ghost_outfield.py` |
| 8, low modules | `tracking/_gk_geometry.py`, the three lines of 4.5. With the other way at point 1 of section 2: `spadl/_time_sources.py` |
| 9, the removal of `id_compat` | None of its own |

## 12. Risks

1. **A shared class is one place for a fault too.** A wrong line in `_two_arm_model.py` reaches both models. The compare of section 7 runs on each committed bundle, old and new.
2. **A public name stays for good.** Seven come. Each has a docstring with an example and a direct test.
3. **The numbers are against `main` before the first id cycle.** On `main` of today the counts can move by some lines. The plan counts again, and says each change of a limit.
4. **A stage gets a new token**, because the tokens hold the commit. The next campaign makes its stages again, as after each change of the code.
5. **A lost use of a publish script.** The search of section 5 finds none. The scripts stay in the history.
6. **A user's VAEP model on one of the three loops.** On the inputs of 6.3 its features change. The change-log names the inputs. No such model is known.

## 13. Sources

| Name here | Record | Hash |
|---|---|---|
| The map of doubled code | `MAP_DUP.md` | b6d9c56291e5bd05 |
| The trial of the groups | `TRIAL_DUP.md`; `g14_publish`, `g13_coordination`, `g1_shot_cross`, `g2_ghosts` | 3270f47eefbd918c; 22202f98612db62b, 668b25c9ee104419, 48561f94fb16440a, c9a1304d26c7664f |
| The trial of the row code and of section 6, first round | `TRIAL_ROWS_r1.md` | 2a21b37af201fe00 |
| What the second round added to the trial | `TRIAL_ROWS_r2.md` | 50b18b618221d049 |
| What the third round added to the trial | `TRIAL_ROWS_r3.md` | 1f7fefcda8a31980 |
| The stronger test and the join after the third round | `TRIAL_ROWS_r4.md` | c3ae7641099bc003 |
| The compare of the rows | `same_rows_final.py`, `same_rows_prov.py` | 6e6fb4ba99cbbe0f, 594a43cd8717a865 |
| The compare of the study inputs | `same_prep.py` | ed90e3054563e26f |
| The two rules of ICC(1) | `icc_rule.py` | 66c6598de3a329f0 |
| The two loops | `loops_diff.py`, `loops_named.py` | cbc3426d6511088b, 95e8984c5e702a4a |
| The columns against `main`, two more inputs, the calls and the time | `loops_add.py`, `probe_rest.py`, `loops_calls.py`, `loops_time.py` | fe9e3e2a2a1d945a, a7cd0294604364ea, d38a776b9c0efeb7, e36b974e8a091158 |
| The counts | `count.py`, `cmp.py`, `rec4_files.lst` | ad3f8fcb72a8db9f, 8adc01255516dd2c, 8e8bd9d06a3ff019 |
| The two corner bundles | `same_corner.py` | 7a57ef675c512108 |
| The test files of the proof, the slow and the e2e cases | `proof_r2.lst`, `collect_slo.out`, `collect_e2e.out` | 60323bfd8836c14e, efe550cdf5e2d71e, 066df1bde98b51a4 |
| The first three findings of 6.4: the counts and the price | `home_lock.py`, `home_count.py`, `pickle_probe.py`, `pickle_stored.py`, `older_all.py` | 93f184f70facbc71, 04b82b8ad5772235, 40b3e9a753834639, 8bf3fe42cc644381, 16146eb2efb11478 |
| The fourth finding: the fault, the list of the lookups, the compare, the patch; the third place of the first | `probe_carrier.py`, `sweep.py`, `carrier_same.py`, `older_d.patch`; `xshot_home.py` | f97f2fdc88b7bd2e, da1193e574c729f6, b1e46296bdc342ad, 9c1a78cde9a4750c; 9bd9401ba2705924 |
| The cut of the id cycles | `CUT_ID_CYCLES.md` | 21cb4046ec03b50c |
