# One id form, cycle 3: the packages that read events, with VAEP and xT: design

| | |
|---|---|
| Date | 2027-01-01 |
| Status | Approved by the owner on 2027-01-01, with form A of each point of section 6. The SHA-256 of the approved file is `354ee93074661e81769c571e8cbc6c5ec109b433488861ff6936374831568783`. Six places were corrected after the approval, four on 2027-01-01, and row 11 of 4.2 with a name in 4.3 on 2027-01-02, because the text was not right or the owner answered one more question (an action with no team): 3.4 with row 14 of 4.2; 4.1; the rows 5 and 17 to 19 of 4.2, with 2.3 and the fourth group of 4.3; 9.4; row 11 of 4.2; and the atomic twins in the second group of 4.3. The plan gives the ground of each |
| Base | `main` at 016403d1 (4.169.0). Every number here was measured on it |
| Branch | `feat/one-id-form-3`, made at the start of the build |
| Commits | One |
| Records | No new ADR. ADR-155 gets one sentence in its rule 4, one on an id as a category, this cycle in its list, and the line of point 1 of section 6. ADR-019 gets one line |

**This spec and its plan go into the commit.** No message id and no finding id goes into the library, the tests or the docs.

**Words of this file**

- "The one form": an id is text, or it is missing. `action_id`, `frame_id` and `period_id` are numbers and stay numbers (ADR-155).
- "The adapter" is `to_typed_ids(table)`, and `to_typed_id(value)` for one id. "The check" is `require_typed_ids(where, *tables, **ids)`. "Strict": a function that calls the check first, and then compares ids with plain `==`.
- "The fifteen packages" are `duels`, `match_outcome`, `shot_stopping`, `team_metrics`, `territory`, `xg`, `xsuccess`, `expected_passing`, `xtgk`, `mcp`, `atomic`, `vaep`, `win_probability`, `xthreat` and `calibration`. Point 1 of section 6 says which part of `atomic` stays out.
- "A function that a caller reaches": a public function, or a private one that a script of this repository imports.
- "Released" is the library of 4.169.0. "The trial" is the build of this form in one scratch copy of 016403d1.
- "Measured" means a count from a named result file (section 14). "By code" means that somebody read the named lines and ran nothing. "Estimate" is the builder's judgment.
- **A price is lines, files and named acts.** This file gives no hours of work.

## 1. What a user gets

1. **The packages that value actions read one form of an id.** A wrong form is an error that names its repair. Today each package makes the forms equal in its own lines, and a place that forgets it gives a wrong number with no error.
2. **VAEP gives each value to the right action, whatever the row labels are.** Up to 4.169.0 `VAEP.rate` and `AtomicVAEP.rate` match the probabilities to the actions by the row label. A table that a caller sorted without `reset_index(drop=True)` gets **wrong values with no error** (measured: 27 of 60 rows, and 50 of 94 in the atomic form). A match that was cut out of a table of many stops with an `IndexError`. Both get the right answer now.
3. **The duel ratings read the matches in the order of their numbers, if each match id is a whole number.** In 4.169.0 the match `10` comes before the match `9`, because the ids are text. The ratings go from match to match, so they change for a caller whose ids have several lengths. The rule reads each match that holds a duel. If one of these ids is no whole number, all matches go in the order of the text, as in 4.169.0 (3.3, and point 2 of section 6).
4. **No other value changes for a caller who gives text ids,** but for the rows of section 4. The trial and 4.169.0 were compared on 6,802 made cases of 110 functions: 5,586 are equal, 1,175 are refusals of a wrong form, and 41 stand in the rows of 4.2. 546 more cases give the ids that are an argument and no table, for example `window`: 497 are equal, 14 are refusals, and 35 stand in the rows of 4.2.

**What this cycle does not give.** The enrichers, models and engines of `tracking` still take each spelling, and so does the core of `spadl`. `id_compat` stays until cycle 6.

**The library gets shorter:** 192 lines net (measured).

## 2. What is in and what is not

### 2.1 The owner's words

- 2026-12-10, the direction: one typed format at ingestion. Then "any calculation we perform should be able to only worry about that format (eliminating variations on 1, 1.0, "1" and whatever else has come up)".
- 2026-12-30 (decision 369): five cycles remain, and not eight. This one is the packages that read events, with `atomic`, `vaep`, `win_probability`, `xthreat` and `calibration`. The end result does not change. Each cycle keeps its own spec, the owner's approval, one commit and one release.
- 2026-12-31 (decision 397): a table in which a row label stands two times gets the right answer, and the labels of the caller stay.

### 2.2 In

| Part | Section |
|---|---|
| The check in the functions of the fifteen packages that take an id to read it | 3.1 |
| An id as a category of texts: the check gives it back as plain text. This is one rule in `typed_ids.py`, so it **also changes six functions of `gkdv` and `restdefense`** that stop on it in 4.169.0 (row 15 of 4.2) | 3.1 |
| The repair lines that go, and the one helper for the labels of VAEP | 3.2 |
| The order of the matches in the duel ratings | 3.3, point 2 |
| Three places that take a row by its label: two in `vaep`, one in `tracking` | 3.4 |
| The same fault in nine enrichers of `tracking` and in the public functions that stand on the same code, if the owner says so | point 3 of section 6 |
| Five edges in `scripts/` that give the adapter's form | 3.5 |
| The id gate, its one written list, and the proof of that list | 7 |
| The notice: the values that can be wrong up to 4.169.0, and the 16 places where 4.169.0 changed an order | 4.3 |
| The lakehouse as a fact in `docs/PRIVATE_CONSUMERS.md` | 4.4 |

### 2.3 What stays, and which later cycle owns it

| What stays | Ground | Cycle |
|---|---|---|
| The tolerance for a missing id (ADR-003) | A missing id is no spelling | none: it stays for good |
| `add_pre_shot_gk_context` of `spadl` gives a sorted table with new labels | That is against rule 9 of ADR-155, but each value is right. The lakehouse, `enrich_full` and `enrich_invariant` rest on the new labels today | 6 |
| The 35 functions of `atomic/tracking/features.py` | Each of them stands before an enricher of `tracking` (point 1 of section 6, **not decided**) | 4 |
| `add_gk_role`, `add_possessions`, `add_pre_shot_gk_context`, `add_names` and `coverage_metrics` of `atomic/spadl/utils.py` | Each is the twin of a function of `spadl/utils.py`, which moves in cycle 6 | 6 |
| `validate_id_dtypes` in `mcp/server.py:169` | It tells a user which spelling a file has. That is its work | none |
| The enrichers, the models and the engines of `tracking`; the four open points of decision 381 | The order of decision 369. Row 19 of 4.2 is the one change there beside the row labels | 4, 5 |
| `keeper_identity`, the core of `spadl`, the low modules of `tracking`, `id_compat`, the two spelling gates, `still_red.txt` | The same | 6 |

## 3. The change

### 3.1 The check

**47 functions hold the check, each in one line.** They then work on the tables that the check gives back. A script reads both lists of this section from the code (`lists4.py`). Its rule: a function stands in the table if the line is in its own body. It stands in the list below the table if a caller reaches it, it has no such line, and it gives its table to a function of the table. No function stands in both.

| Package | The functions with the line | Of them private: a step behind a public function or a script |
|---|---|---|
| `duels` | `compute_duel_ratings`, `extract_duels` | |
| `match_outcome` | `compute_match_outcome`, `_match_scorelines` | `_match_scorelines` |
| `shot_stopping`, `team_metrics`, `territory` | `compute_shot_stopping`, `compute_team_kpis`, `compute_territorial_dominance` | |
| `xg` | `xg_features`, `out_of_fold_xg` | |
| `xsuccess` | `_training_rows`, `_study_arrays`, `_match_folds`, `_cv_splits` | all four |
| `expected_passing` | `_training_rows`, `_cross_val_metrics` | both |
| `xtgk` | `retains`, `gk_retention_cohort`, `prepare_gk_retention_training_data`, `fit` of `EmpiricalPossessionValue` and of `EmpiricalTurnoverValue` | |
| `mcp` | `_geometry_agrees` | `_geometry_agrees`, behind the tool `check_orientation` |
| `atomic` | `add_gk_distribution_metrics`, `play_left_to_right`, `scores`, `concedes`, and the function that `xt_xfns` makes | the last one |
| `vaep` | `gamestates`, `team`, `player_possession_time`, `scores`, `concedes`, `_goalscore`, `_play_left_to_right`, `_by_place` (the formula) | the last three |
| `win_probability` | `compute_win_probability`, `_build_interval_training`, `_chronological_strength`, `_attach_strength` | the last three. The first of them is the one step of `WinProbabilityModel.fit` |
| `xthreat` | `holdout_split`, `compute_holdout_nll_per_group` | |
| `calibration` | `enrich_invariant`, `enrich_full`, `patch_trial_columns`, `fit_frozen_xt`, `match_cv_splits`, `XtBandwidthObjective`, `_prepare_match` | `_prepare_match`, behind `CarrierAccuracyObjective`. `match_cv_splits` is public, but it takes an array and no table, so the script counts it here |

An error from a private step names the public function behind which it stands (`WinProbabilityModel.fit`, `check_orientation`), or the step of the training. `lists4.txt` has the text of each one.

**Three kinds of function have no line of their own:**

- 22 public functions give their table to a function that checks it. The error then names the inner function (`gamestates: game_id is not …`). Cycle 2 had six such functions and named the group in its spec and in the guard, but not in ADR-155. They are:
  - `vaep` (11): `compute_features`, `compute_labels`, `rate`, `rate_adjusted` and `rate_ximpact` of `VAEP`; `adjusted_value`; `goalscore`; `play_left_to_right`; `value`, `offensive_value` and `defensive_value` of the formula;
  - `atomic.vaep` (5): `goalscore`, `play_left_to_right`, and the same three of its formula;
  - `win_probability` (2): `goal_leverage`, `WinProbabilityModel.fit`; `xg` (2): `add_xg`, `prepare_xg_training_data`; `xtgk` (2): `run_gate_both_orientations`, `run_gate_with_ladder`.
- 69 public functions of these packages read no id. They take any form, as today. Section 7 has the proof.
- Records of functions (`XG_TRAINING` and three more) have no code.

**Rule 4 of ADR-155 gets one sentence for the first two kinds.** Today it asks for the check from "each public function that takes an id". The sentence: "A function that reads no id, or that gives its table to one that checks it, has no line of its own; the guard holds both lists, and a test shows for each name that the list is right."

**No shared place exists for the check.** None of the 47 functions begins with a shared check of its columns or of its input (by code, `count1.py`). So one line in each function is the smallest form.

**Six details:**

- **The states of VAEP.** `gamestates` checks the actions and gives typed tables. The functions that read an id from the states check all states in one call.
- **A column that the caller names** goes to the check as a list of ids: `require_typed_ids("compute_shot_stopping", actions, keeper=actions[column])`. That holds for the two keeper columns of `compute_shot_stopping`, `key_cols` of `holdout_split` and `group_col` of `compute_holdout_nll_per_group`. Such a column may be a category of texts too. If the caller names `action_id`, `frame_id` or `period_id` there, the column may hold numbers, as it may in each table. **The key of a row comes from the column as the caller gives it.** So a period has the key of 4.169.0 in each form: whole numbers, text, `float64`, and `Int64` with a missing value. In the trial of round 2 one missing period changed the key of each row from `1` to `1.0`, and with it the split.
- **An id that is an argument and no table** goes to the check in the same way: `window` and `initial_ratings` of `compute_duel_ratings`, `window` of `compute_territorial_dominance`, `exclude_match_ids` of `fit_frozen_xt`, the match ids of `out_of_fold_xg`, and each `home_team_id`. A script reads the list from the signatures (`id_args.txt`). `window` may be each kind of collection, as in 4.169.0: a list, a set, an array, a Series or an index, also an empty one. The function makes a set of it before the check. **A missing id in `window` names the rows with no match, under each mark** (`None`, `nan`, `pd.NA`), as in 4.169.0. In the trial of round 2 `None` and `pd.NA` gave an empty table there, with no error. Each of the two functions has a test for it now.
- **An id in a column with another name.** ADR-155 asks the spec of each cycle to name these for its packages. These packages have none: 117 calls gave 87 tables back, and no column with another name held an id of the input (`other_names.py`). One input type gets narrower: `attacking_team_id` of `PreparedPass` in `calibration/_cover_shadow_objective.py` was `int | str` and is `str`. The class is not exported, and only its test makes one.
- **A cast to text before a split into folds goes only where the check comes in its place.** Without either, number ids give other folds and no error. The trial had this fault in four functions for some hours, and no test of the packages showed it. Each of these steps has a test of its own now, and it is red when the check goes (section 7).
- **A category of texts.** The check takes it, because the frames store their team so (ADR-106). But pandas 2 gives a group over a category one row for each category, also for an id with no row. The old repair lines made plain text of each id first, and with them that protection went: five functions gave other rows or stopped in the trial (the sweep showed three of them, and a probe of the category alone showed all). So the check gives each id back as plain text, but the team of a table of frames (one with `is_ball`) stays a category. That is one rule in `typed_ids.py`, and the cycles 4 to 6 get it with the check. A new test gives each function its ids as a category that also names an id with no row. It found eight more functions that stop, or give a row too many, in 4.169.0 too (row 15 of 4.2). The one rule repairs them.

### 3.2 The repair lines

108 lines repair a spelling today. **The rule of the count:** a line of code that calls one of 13 helpers of a spelling (`same_id`, `ids_match`, `canonical_id_series` and so on), or that casts an id. An import, a comment and a docstring do not count (`rule5.py`).

| Package | Repair lines | Go as whole lines | Stay as one plain line | Not touched |
|---|---:|---:|---:|---:|
| `win_probability` | 28 | 13 | 15 | 0 |
| `team_metrics` | 17 | 4 | 13 | 0 |
| `atomic` | 16 | 5 | 7 | 4 |
| `vaep` | 15 | 11 | 4 | 0 |
| `match_outcome` | 8 | 4 | 4 | 0 |
| `territory` | 7 | 6 | 1 | 0 |
| `duels` | 5 | 2 | 3 | 0 |
| `calibration` | 4 | 1 | 3 | 0 |
| `xsuccess` | 3 | 0 | 3 | 0 |
| `shot_stopping` | 2 | 2 | 0 | 0 |
| `mcp` | 2 | 0 | 1 | 1 |
| `expected_passing` | 1 | 0 | 1 | 0 |
| **Sum** | **108** | **48** | **55** | **5** |

"Stays as one plain line" means that the line lost its call or its cast, and is a plain compare or a plain column now. The five lines that are not touched: four stand in `atomic/tracking/features.py` (point 1 of section 6), and one is `validate_id_dtypes` in `mcp/server.py` (2.3).

**The labels of VAEP have one helper.** `scores` and `concedes` each asked six times, in two files, which of the next ten actions belongs to the same team. `_in_the_next_rows` in `vaep/labels.py` does it once (27 lines). `vaep/labels.py` goes from 531 to 459 lines, and `atomic/vaep/labels.py` from 217 to 195.

### 3.3 The order of the matches in the duel ratings

`compute_duel_ratings` carries the rating of a player from match to match. So the order of the matches is a part of the answer. The function sorts by the match id. Its docstring calls that a proxy for the order of time, for a table of actions holds no date.

- 4.168.0 and earlier sorted number ids as numbers and text ids as text. 4.169.0 sorts text alone.
- Ids such as `DFL-MAT-J03WMX` have no order of time in them. No rule on the id can give one. Point 2 of section 6 brings the keyword that can.

**The rule of the trial:**

1. **A whole number is a text that holds the digits 0 to 9 alone.** A sign, a point, a space or a digit of another script makes it no whole number.
2. **If the id of each match with a duel is a whole number, the matches go in the order of the numbers.** Two ids with the same number (`7` and `007`) go in the order of their texts, so `007` is the first of the two.
3. **If one of these ids is no whole number, all matches go in the order of the text,** as in 4.169.0.
4. **The rows with no match are one match, and it is the last one.** They do not count in the test of rule 2.
5. **A match with no duel is no step of the ratings,** so its id does not count.

**One id can change the order for all.** A caller adds one match with a duel, whose id is no whole number, to a table of whole numbers. The whole table then goes into the order of the text, and the ratings of all matches can be other ones. The docstring states the rule, and the change log says this effect too.

`test_the_order_of_the_matches` holds each edge in nine cases: numbers of two lengths, a leading zero, a row with no match in three marks, one id that is no whole number, a sign, a digit of another script, and ids that begin with a date. Each case also holds a match with no duel, whose id is no whole number. Five of the nine are red on 4.169.0. The others hold the order of the text, which 4.169.0 has too. So seven planted faults of the rule ran against the nine cases (`planted_order.py`): a sign that counts, a digit of another script that counts, a match with no duel that counts, and four more. Each fault turns at least one case red, and each case is red for at least one fault or on the code of round 1.

### 3.4 Three places that take a row by its label

| Place | Up to 4.169.0 | After |
|---|---|---|
| The formula of VAEP (`vaep/formula.py`, and the atomic one). `rate` and the public `value`, `offensive_value` and `defensive_value` use it | It matches the probabilities to the actions by the label. The labels 0 to n-1 in another order: other values, no error. A cut, a missing or a doubled label: `IndexError` or `IndexingError`. In the atomic formula, doubled labels of the probabilities alone: 235 rows for 94, no error | One helper, `_by_place`, takes the probabilities by place. The labels of the actions stay |
| `vaep/features/context.py`, `player_possession_time` | It joins each action to the one before it by the label. With a label that stands two times, the table that comes back has twice the rows | It puts the two side by side by place (one line for two) |
| `tracking/_off_ball_runs.py`, behind `add_off_ball_runs`, `add_off_ball_context` and `patch_trial_columns` of `calibration` | A label that stands two times stops with `ValueError: cannot reindex on an axis with duplicate labels` | It works by place (2 lines for 3) |

**What the public formula asks of a caller:** the probabilities stand in the order of the actions, one for each action. The docstrings say "one row per action". Up to 4.169.0 a caller who gave them in another order, with the right labels, got wrong values too: the value of the previous action was always taken by place (measured: 30 of 60 rows, and 83 of 94 in the atomic formula). Probabilities of another length raise a `ValueError`. That takes a right answer away in one case: if the last ones are not there, 4.169.0 gave the right values of the other actions. If the first ones are not there, its first value was wrong with no error (row 14 of 4.2).

### 3.5 The scripts

| Script | Change |
|---|---|
| `_loader_databricks.py`, `shape_action_values` and `load_xtgk_cohort` | They give their tables through the adapter |
| `calibrate_tracking_defaults.py`, its loader for the corpus of xT | The same |
| `train_win_probability.py`, its made-up bundle | Text ids in the made-up rows |
| `_driver.py`, `cohort_cache` | A cohort that an older release stored in a file comes back through the adapter. Five scripts read such a file: `calibrate_xt_bandwidth.py`, `validate_xtgk_possession_value.py`, `validate_xtgk_v2.py`, `xtgk_v2_kappa_sweep.py` and `xtgk_v2_keeper_discrimination.py`. Without the adapter a file with number ids stops them |
| `evolve_xsuccess_features.py` | One annotation: `match_id` is a `str` |

`_das_path_timing.py` reads two tables from a folder that is named on its command line, and it has no adapter. Its one caller, `validate_das_native_parity.py`, writes both tables in the same run from the staged store, so they hold text. The script also runs on an older release, which has no adapter to import. A folder that somebody made by hand with number ids stops with the error of 4.1.

Each other script that calls one of the fifteen packages takes its tables from the staged store, from the bridge or from one of the loaders above, and each of them gives text (by code).

A script can also read rows that an earlier run of it stored. The name of their folder holds a mark of their form: `frames_form`, or the version of the stage. Each mark took its value of today in 4.161.0 or later. From that release on, the actions of these scripts come from the bridge, with text ids (by code).

## 4. The public behaviours that change

### 4.1 Number ids

**A table with ids as numbers raises a `TypeError`.** The check reads each column by the end of its name, so an own id column that the function does not use, such as `opponent_team_id`, stops too (51 of the 110 functions). The text is, for example:

```
TypeError: gamestates: game_id is not in the one text form of an id. Give each table to silly_kicks.typed_ids.to_typed_ids first.
```

**An id column of the pandas dtype `string` or `string[pyarrow]` stops in the same way,** and the same line repairs it. The text dtype that pandas 3 gives by itself (`str`) passes, and so do `object` and a category of texts (measured on both pandas).

**Who sees it:** a caller with an own table of actions, or with a stored table that an older release wrote. **Who does not:** a caller of the bridge, and a caller who gives the actions of a converter of 4.169.0 straight on.

**What the users of `VAEP` and `xthreat` must do.** They are the largest group outside this house, and many keep own tables with number ids.

| Their call | With number ids, after this cycle | The one line that repairs it |
|---|---|---|
| `VAEP.compute_features`, `compute_labels`, `rate`, `rate_adjusted`, `rate_ximpact`; the same of `HybridVAEP` and `AtomicVAEP` | stops with the error above | `actions = to_typed_ids(actions)` before the first call. The row of the game stops no method of `VAEP`, also with numbers in it (measured for five methods). But `actions[actions["game_id"] == game.game_id]` then finds no row, with no error. So the table of the games needs the same line: `games = to_typed_ids(games)`. A table `games=` with numbers is refused |
| `VAEP.fit`, `VAEP.score` | works as before: the features and the labels hold no id | none |
| `ExpectedThreat.fit`, `rate`, `zone_counts`, and the two transition functions | works as before: they read no id | none |
| `holdout_split`, `compute_holdout_nll_per_group` | stops with the error above, also for a season or a competition as a number, if the caller names that column. A named `period_id`, `action_id` or `frame_id` may hold numbers | `actions = to_typed_ids(actions)`, and `astype(str)` for a named column that is no id |

Measured with one script of 18 calls of `VAEP`, `HybridVAEP`, `ExpectedThreat` and `holdout_split` on 4.169.0 and on the trial. With number ids 9 calls stop and 9 work. With text ids all 18 work on both. The row of `AtomicVAEP` is by code.

A fitted model keeps its value: its features hold no id.

### 4.2 The other rows

**Each row has its test now.** The name in the last column is the test that is red without the change. The new tests of the rows 2, 6, 7, 9, 10, 11, 13 and 16 ran on the trial (green) and on 4.169.0 (red). One half of row 6, `XtBandwidthObjective`, is red there on pandas 3 alone.

| # | Function | 4.169.0 | After | Test |
|---|---|---|---|---|
| 1 | The functions of 3.1 with the line, and the 22 that give their table to one of them, with ids of another form | an answer. In 15 cases of the gate it was a wrong one or a stop | `TypeError` | `tests/id_gate/test_id_gate.py`; the guard of `tests/test_typed_ids.py` |
| 2 | `compute_duel_ratings`, each match id is a whole number, and the ids have several lengths | the order of the text: `10` before `9` | the order of the numbers. So the ratings change | `test_the_order_of_the_matches` |
| 2b | `compute_duel_ratings`, duels with no match, beside match ids that are no whole numbers; or several marks for a missing match in one table, or `nan` as a new object in each row | they stand where the text of their mark (`None`, `nan`, `<NA>`) stands among the ids, and each mark, or each such object, is a match of its own | one match, and it is the last one | `test_the_order_of_the_matches`, `test_the_duels_of_a_table_with_no_match_are_one_match` |
| 3 | `VAEP.rate`, `AtomicVAEP.rate`, and the six public functions of the two formulas: the labels 0 to n-1 in another order | other values, no error | the right answer with the labels of the caller | `tests/id_gate/test_row_labels.py`, `test_a_probability_belongs_to_the_action_in_its_place` and the third kind of label |
| 4 | The same, with a cut, a missing or a doubled label | `IndexError` or `IndexingError` | the right answer | the same |
| 4a | `player_possession_time`, a label that stands two times | twice the rows | the right answer | the same |
| 4b | `add_off_ball_runs`, `add_off_ball_context`, `patch_trial_columns`, a label that stands two times | `ValueError` | the right answer | the same |
| | `add_off_ball_runs`, `add_off_ball_context`, an action with no game | `KeyError` | no value for that action, and the right answer for the others | `tests/id_gate/test_id_gate.py`, `test_entry` |
| 4c | The nine enrichers, `run_tracking_features`, 16 more public functions and the seven families of state functions of point 3 of section 6, a label that stands two times | other values, no error | the right answer | `tests/tracking/test_row_labels_of_enrichers.py`, and `test_a_state_function_takes_a_row_by_its_place` |
| 5 | The VAEP formula, a missing team in a column of the dtype `string` | no value for the row and the one after it | `TypeError`, as in row 1. After `to_typed_ids` there is no value for the row and the one after it, as before | `tests/vaep/test_formula_same_team.py`: its one test becomes a test of the refusal |
| 6 | `holdout_split` and `XtBandwidthObjective`, a missing game. For `holdout_split` also a missing id in each other column of `key_cols` | `holdout_split` made one group for each mark (`None`, `nan`, `<NA>`), and the mark was a part of the draw. On pandas 3 it stops with a `TypeError` for each missing id. `XtBandwidthObjective`: the game `nan`, or a stop in a sort | one group for all rows with no id, and the draw takes it as `nan`. **So rows with the mark `None` or `pd.NA` can go to the other side of the split.** `XtBandwidthObjective` with no game in any row stops with the `ValueError` for one game | `test_the_rows_with_no_match_are_one_match`, in two files |
| 7 | `fit_frozen_xt`, a missing game. Also a missing id in `exclude_match_ids` | the text `nan` in the list of matches. If the list has the same mark as the rows: on pandas 2 it excludes the rows with no match. **On pandas 3 it counts the id in `n_excluded` and keeps the rows in the fit, with no error.** With another mark it stops on both with the `ValueError` for an id that is not in the corpus | the row counts, and the list does not name it. A missing id in `exclude_match_ids` excludes the rows with no match, under each mark | `test_a_row_with_no_match_counts_and_has_no_name_in_the_record` |
| 8 | `holdout_split(key_cols=)`, `compute_holdout_nll_per_group(group_col=)` with a named column of numbers. `action_id`, `frame_id` and `period_id` are no such column: they give an answer as before | an answer | `TypeError` that names the column | `test_a_column_that_the_caller_names_is_text_and_may_be_a_category` and its twin for the keeper column; `test_a_named_period_may_be_a_number_or_its_text` |
| 9 | `compute_win_probability`, `goal_leverage`, and `VAEP.rate_ximpact`, which calls the second: a match whose home team is missing as `nan` or `pd.NA` | values, as if the away team played. `None` gave no value (`unresolved_state`) | no value for each mark of a missing team | `test_a_match_with_no_home_team_has_no_value` |
| 10 | `compute_team_kpis`: a missing game with several marks (`None`, `nan`, `pd.NA`) in one table | the report counts one match for each mark | one match for all rows with no game | `test_the_rows_with_no_match_are_one_match_in_the_report` |
| 11 | `extract_duels`: a missing team. Each function of the strict packages that gives a table of the caller back: a missing id, and a `frame_id` of the dtype `Int64` that misses a number | the mark of the caller; `Int64` | `nan`; `float64` | `test_a_missing_team_has_one_mark`; `tests/test_typed_ids.py` |
| 12 | A function that gives the table of actions of the caller back, with an id as a category of texts | the category | the same texts as plain text | `tests/test_typed_ids.py` |
| 13 | `rate` of `VAEP` and its two variants: `period_id` as the text of a number | `ValueError` | the answer for the number (ADR-141) | `test_a_period_or_a_frame_as_text_is_its_number` |
| 14 | The six functions of the two formulas: another number of probabilities than actions, also with no action | too many: `IndexError`, or `IndexingError` in the atomic formula. Too few, the last ones not there: the right values of the others. Too few, the first ones not there: the first value is wrong, and the others that are there are right | `ValueError` | the length case of `test_a_probability_belongs_to_the_action_in_its_place` |
| 15 | An id as a category that names an id with no row: `compute_team_kpis` (the match), `build_ghost_frames`, `impose_defending_keeper_dose` and four functions of `restdefense` (the match or the player of the frames) | `TypeError`, `KeyError` or `ValueError` | the right answer | `test_an_id_column_may_be_a_category_that_names_an_id_with_no_row` |
| | The same: `compute_holdout_nll_per_group` | one group too many, with no value | the groups that have rows | the same |
| 16 | `enrich_invariant`, `enrich_full`: `period_id` or `frame_id` as the text of a number; a player of a frame whose team is missing as `pd.NA` | `ValueError`; `TypeError` | the answer for the number; the answer that `None` and `nan` give | `test_a_period_or_a_frame_as_text_is_its_number`; `test_a_player_of_a_frame_with_no_team_has_one_answer_for_each_mark` |
| 17 | `value`, `offensive_value` and `defensive_value` of both formulas, `vaep.adjusted.adjusted_value`, and `rate`, `rate_adjusted` and `rate_ximpact` of `VAEP`, `HybridVAEP` and `AtomicVAEP`, which stand on them: an action with no team in a column of texts | a value for that action and the one after it, as if the other team had had the ball | no value where it reads the team of the action before (ADR-003). After a goal or an own goal the value stays. In `vaep.formula` it stays after a gap of more than 10 seconds too, and the offensive value of a corner and of a penalty stays, for it is fixed there. The atomic formula has neither rule | `test_a_row_with_no_team_and_the_row_after_it_have_no_value`, `test_a_value_that_does_not_read_the_row_before_stays` |
| 18 | `compute_win_probability`, `goal_leverage` and `VAEP.rate_ximpact`: a yellow card of a known player with no team | `KeyError`, and no answer for the whole call | the card counts for no team, and the call answers | `test_a_yellow_card_with_no_team_counts_for_no_team` |
| 19 | `add_das`, `tracking.das_xfns` (the features `das_opponent_a0` to `_a2` of a model), and `enrich_invariant` and `enrich_full` of `calibration`, which call `add_das`: an action with no team | `das_opponent` of the team that stands first | no value (ADR-019) | `test_an_action_with_no_team_has_no_opponent`, `test_the_feature_of_an_action_with_no_team_has_no_opponent` |
| | The same: all players of the frames missing with several marks in one table | another answer than with one mark | one answer | the sweep (9.2) |

### 4.3 The notice in the first paragraph of the change log

**First: which stored values can be wrong.** Four groups, in this order:

1. **Up to 4.169.0, from the first release on** (v0.1.0, by code): `rate` of `VAEP`, `HybridVAEP` and `AtomicVAEP`, and `value`, `offensive_value` and `defensive_value` of `vaep.formula` and `atomic.vaep.formula`. The values are wrong with no error if the row labels of the actions are 0 to n-1 in another order. `rate_adjusted` and `rate_ximpact` were right for each kind of label (measured).
2. **Up to 4.169.0, if two rows share a label,** for example after a plain `pd.concat` of two matches. The values are then wrong with no error in:
   - **nine enrichers of `tracking`** (`add_actor_pre_window`, `add_gk_influence` and `add_shot_goalmouth` with their atomic twins): `add_actor_pre_window`, `add_defensive_line`, `add_gk_influence`, `add_obso`, `add_pausa`, `add_shape_graph`, `add_shot_goalmouth`, `add_space_creation` and `add_team_shape`;
   - **`run_tracking_features`,** which calls them, and `compute_shot_goalmouth`;
   - **15 functions that give one value for each action:** `actor_arc_length_pre_window`, `actor_displacement_pre_window` (and their atomic twins), `defensive_line_x`, `back_line_high_x`, `compactness_x`, `lateral_width`, `max_lateral_gap`, `back_n_count`, `gk_pitch_control_share_weighted`, `gk_reachable_area_m2`, `shot_crossing_y`, `shot_crossing_z`, `shot_speed`, `shot_time_to_goal_line` and `shot_on_target_derived`. So are the atomic twins of the last five (each red on 4.169.0 in `out/of_action_base.txt`);
   - **`player_possession_time` of `vaep.features`, in a direct call:** each row with a shared label comes back two times, so a table of 2,222 rows gives 4,444. The default list of `VAEP` does not hold this function. If a caller puts it there, the same table stops `compute_features` with an error;
   - **the state functions** of `actor_pre_window_default_xfns`, its atomic twin, `defensive_line_xfns`, `pausa_xfns`, `shape_graph_xfns`, `space_creation_xfns` and `team_shape_xfns`, which a user reaches through `VAEP.compute_features`.

   `add_defensive_credit` and `compute_defensive_credits` call one of the nine and are right: they make new labels for each match first (the first measured, the second by code). So do `enrich_invariant` and `enrich_full` of `calibration`.
3. The order of the ids in 4.169.0 (the table below).
4. **The values of an action with no team,** wrong with no error. A user finds these actions with `actions["team_id"].isna()`. This release gives them no value (the rows 17 and 19 of 4.2).
   - **VAEP, of the action and of the one after it, with the team as text (`object` or a category) or as floats with `nan`:** each release up to 4.169.0, from v0.1.0 on (by code; run on 4.133.0, 4.161.0, 4.168.0 and 4.169.0). With `Int64` or the pandas dtype `string` there was no value (run on the same four).
   - **`das_opponent`, of the action, with each form of the team:** each release up to 4.169.0, from 3.8.0 on (by code). With `pd.NA` from 4.15.0 on: before it the call stopped with a `TypeError`.
   - **Gradient Sports:** the actions of `bridge.to_actions` have text ids since 4.160.0, so their VAEP values are wrong from 4.160.0 to 4.169.0. The converter in a direct call gave `Int64` until 4.168.0, so there 4.169.0 alone is wrong. 342 of 41,776 actions in 30 matches have no team. No script of this repository stores such a value. The lakehouse stores both, and it gives an unknown team a text of its own before the call.

**How a user finds out for the groups 1 and 2:** look at the row labels of the table that went into the call. If `table.index.equals(pd.RangeIndex(len(table)))` is true, the values are right. If it is false, compute them again with this release, or with `reset_index(drop=True)` before the call. For the public functions of the two formulas the labels of the two probabilities count too: actions with the labels 0 to n-1 and probabilities with other labels also gave wrong values. **No stored table of this house or of the lakehouse is at risk:** each of their calls gets a table with new labels for each match. The list of all calls, each with the line that makes the labels, is in `evidence/call_sites.md`. Each converter and `add_pre_shot_gk_context` give the labels 0 to n-1, also for an input with doubled or mixed labels (measured; kloppy with its plain input alone).

**Then: where 4.169.0 changed an order.** 4.169.0 made text of the ids of four converters. Text sorts `10` before `9`. In 16 places the answer hangs on that order. The change log of 4.169.0 does not say it.

| Class | Functions | What changed in 4.169.0 |
|---|---|---|
| A state that goes from match to match | `compute_duel_ratings` | the ratings. This release repairs it |
| A random draw over sorted ids | `causal.placebo_shift(cluster_ids=)`, `causal.att_power_curve(clusters=)`, `icc_power_curve(blocks=)` (private). `gkdv.paired_vector_controls`, and the private one of `restdefense`, can change: these two were read and not run | the draw. Each order is a valid draw |
| A split into folds | `xg.out_of_fold_xg`, `calibration.match_cv_splits`, `TwoArmTraining.public_folds`, the training figures of `expected_passing` and of `win_probability` | the folds. Each fold still holds whole matches |
| The first of a tie | the owner of a possession in `restdefense`, `derive_goalkeepers`, `infer_ball_carrier`, `defending_gk_from_frames` with two keepers | the one that is taken |
| A running number | `convert_to_atomic` on a table of several matches | `action_id`: the match that comes first in the text begins at 0 |

- **Who sees the third group:** a caller who gave number ids of several lengths to 4.168.0 or earlier. **Who does not:** a caller of the bridge, and a caller whose ids have one length.
- **What to do.** For `convert_to_atomic`: make a stored table again, or convert match by match. For a draw or a fold: nothing, but a new run gives other figures than an old one.
- **No code for the last four classes.** No order is the right one there. And a caller of the bridge, like our own staged tables, had text ids in 4.168.0 already. A repair to the order of the numbers would change the values of those callers. It would move the problem and not end it.
- The repair of the duels has the same price for one group: a caller who had text ids of several lengths before. The 64 matches of Gradient Sports through the bridge are such ids (48 of 4 digits, 16 of 5). Their ratings change with this release. The new order is the order of the numbers. Nothing changes for a caller whose ids have one length, or whose table holds a duel in one match whose id is no whole number.

### 4.4 The consumers outside

**The lakehouse** (its commit 499804d6, read only) calls a function of this cycle that reads an id in nine files. It stores `game_id` as a whole number, so each of these calls stops with the error of 4.1 until its table goes through the adapter.

**In three files the line before the call is not enough** (`duels_writer.py`, `shot_stopping_writer.py`, `spadl_vaep.py`). The code after the call looks up the ids in a map with number keys, or it stores them as numbers. Then the adapter must stand earlier, or the ids must go back after the call.

| File | Where the adapter goes |
|---|---|
| `src/ingestion/match_outcome_writer.py`, `team_metrics_writer.py`, `territory_writer.py` | On the table `scoring_input`, before the call. Nothing more: each one writes its ids as texts |
| `src/ingestion/duels_writer.py` | On the table that `run_pipeline` reads, and **not** at the call in `_score_all_matches`. `_stamp_identity` looks up `data_source`, `match_id` and `access_tier` by `game_id` in a map from the same table. With the adapter at the call alone, the map has numbers and the ratings have texts, so the three columns are empty **with no error** |
| `src/ingestion/shot_stopping_writer.py` | On the input of `_compute_shot_stopping_group`. `_keeper_native_map` makes a map from that input, and the output looks up `player_id` in it. With the adapter at the call alone the lookup gives nothing, **with no error** |
| `src/ingestion/spadl_vaep.py` | On **two** tables. (1) The actions of a match, for the calls. (2) `games`, which `_score_ximpact` makes by itself with `int(...)` as the home team. Without it `goal_leverage` stops with a `TypeError` in each match that has a home team, also if the actions went through the adapter. The adapter makes text of five columns of the actions, and the stored table has `LongType` for all five: `game_id`, `team_id`, `player_id`, `statsbomb_possession_team_id` and `defending_gk_player_id`. So the output takes these five from the table with numbers. `match_id` is no id column of the check, and it stays a number |
| `src/ingestion/vaep_training.py` | On `game_actions`. The output holds no id |
| `scripts/train_vaep_model_hf.py` | On `game_actions`. The calls stand in an `except Exception` that writes a warning. Without the adapter each match fails with that warning, and then the script stops with a `RuntimeError` (line 512), before the first fit |
| `scripts/train_xt_gk_v2_hf.py` | On the table for the fits. Its `game_id` is a text already, and its `team_id` is a number |

`xt_gk_v2_writer.py` calls no function with the check.

**When each of the nine meets this release:**

- **Seven stay on 4.133.0 until the lakehouse changes its version.** Six run as jobs of Databricks, and their environment holds `silly-kicks[ghost-gk,parse-dfl]==4.133.0` (`terraform/modules/workflows/main.tf:1951`). Tests alone call `vaep_training.py`, and the lock file holds 4.133.0 for them.
- **Two take the newest release below 5 at their next run:** `train_vaep_model_hf.py` and `train_xt_gk_v2_hf.py`. They run as jobs of Hugging Face. Their headers install `luxury-lakehouse[spadl]`, and that extra asks for `silly-kicks[ghost-gk,parse-dfl]>=4.133.0,<5` (`pyproject.toml:71`). No lock file is read there, and each script checks the lowest version alone.
- **Without the adapter these two stop with an error at their next run after the release, and no model goes up.** The first stops at the line above. The second stops in `EmpiricalTurnoverValue.fit`, before its upload. So their two rows must be done before such a run.

`docs/PRIVATE_CONSUMERS.md` gets the table and this list. Nothing is changed in that repository here. All of it is by code (`lh_versions.txt`): nothing of the lakehouse ran.

**Duel ratings:** the lakehouse gives number ids to `compute_duel_ratings`. With the adapter and the order of the numbers it gets the ratings that it had before 4.169.0.

## 5. The stored tables, the staged store and the models

**No staging and no fit must run again.** The grounds:

| Thing | What changes | Ground |
|---|---|---|
| The staged tables on the Hub | nothing | They come in the form since 4.167.0, and no converter changes here |
| The model files in the package and on the Hub | nothing | A model holds parameters and features, and no id is a feature. The input contract of a record digests the names of the declared symbols and the values of the parameters (`scripts/_input_contract.py`). No name and no value changes here (by code) |
| The figures of a stored record | nothing | For text ids the folds and the draws stay as in 4.169.0 |
| An atomic table that a caller stored before 4.169.0 with number ids | its `action_id` can differ from a new one | the notice (4.3) |

## 6. The points of the owner's yes

The first form of each point is the recommended one. The owner answers in one dialog with four questions:

| Question | What it holds |
|---|---|
| `Spec` | This file as a whole, with the release (point 4), the category rule (2.2) and the sizes that stop the build (point 5) |
| `Atomic` | Point 1 |
| `Duels` | Point 2 |
| `Enrichers` | Point 3 |

**1. The 35 functions of `atomic/tracking/features.py`. This changes a line of your decision 369, so it is not decided.** Decision 369 puts `atomic` into this cycle. These functions give their tables to the enrichers of `tracking`, which move in cycle 4.

| Form | Price |
|---|---|
| **A. The gold standard: they move in cycle 4, with the enrichers behind them.** The check then stands one time, at the function that reads the id | 0 lines now. Until cycle 4, four lines of that file still repair a spelling, and the 35 functions take each form as today |
| B. They move now | 36 lines now: the line in 35 functions and one import (counted by `price_ids.py`). In cycle 4 the enrichers behind them get their own check, and then most of these lines do nothing |

The five functions of `atomic/spadl/utils.py` in 2.3 stand before the core of `spadl` in the same way. Form A leaves them for cycle 6, and form B adds 5 lines now.

**2. The order of the matches in the duel ratings.** The rule is in 3.3. In one sentence: if the id of each match with a duel is a whole number, the matches go in the order of the numbers, and if one is not, all go in the order of the text, as in 4.169.0.

| Form | Price |
|---|---|
| **A. The gold standard: the rule of 3.3, and a keyword `match_order=` for a caller who knows the dates.** A table of actions holds no date, and for the ids of DFL only the dates can give the order | 9 lines more than form B in the library (12 in, 3 out), and 33 lines of tests (counted on a copy of the file, `duels_form3.py`). Its 17 new cases pass there, and so do the other tests of `duels` |
| B. The rule of 3.3 alone | 4 lines in the place of 4. Ids such as `DFL-MAT-J03WMX` stay in the order of the text, which says nothing about time |
| C. No change | 0 lines. The ratings of a competition such as the World Cup in the data of Gradient Sports read 16 matches first whose ids are the longest. 16 is the number of the matches of the knock-out stage, and 48 that of the group stage. That these are the same matches is a conclusion from the counts: no date was read |

**What `match_order=` takes:** the ids of the matches in the order of the dates, as a list, a tuple, an array, a Series or an index.

- It may name matches that the table does not hold. So one list of a season serves each part of it.
- A `ValueError` for a match with a duel that it does not name, for a match that it names two times, and for a set, which has no order. A match with no duel needs no name. A `TypeError` for numbers, as in 4.1.
- The rows with no match stay the last match, and they need no name.
- Without the keyword the answer is that of form B.

**Who gets other ratings than in 4.169.0, under A and under B:** a caller whose match ids are all whole numbers of several lengths (4.3), and a caller who has duels with no match (row 2b of 4.2). Nobody else, but for a caller who gives the keyword.

**3. The row labels in nine enrichers of `tracking`, and in the functions that stand on the same code. This takes a part of cycle 4 into this cycle, so it is your word.** With a label that stands two times, each of them writes the value of one action into both rows, and no error shows it.

- **What was called,** on made-up matches, with a doubled label, a cut and the labels in another order: all public enrichers of `tracking`, their atomic twins and all state functions (125 calls), and the 59 other public functions of `tracking` that take actions and frames.
- **What is wrong:** the nine, `run_tracking_features`, `compute_shot_goalmouth`, 15 functions with one value for each action, and seven families of state functions. 4.3 names them. They all stand on the same 10 places, and each place has the same cause: a write by label.
- **What proves nothing:** three state functions gave no value on the made matches (`elastic_sync_xfns`, and the atomic `off_ball_run_value_xfns` and `packing_xfns`). Of the 59, `align_events_to_frames` and `compute_defensive_credits` gave no row, and the probe did not call `resolve_restart_geometry` in the right way. `das_at_action` failed in the probe and is right in the test. Two give a diagnosis and no value. Each other one is right.

| Form | Price |
|---|---|
| **A. The gold standard: the repair is in this cycle.** The values are wrong with no error, and the cause is the one of `VAEP.rate`. One test holds them all | In the library 27 lines new and 27 gone, in 10 places of three files (measured). In the tests 98 lines net: one new file for all enrichers and the functions beside them, and one test for the state functions. No other answer changes |
| B. The repair comes in cycle 4 | 0 lines now. The change log of this release names all of them as a known fault, with the line that helps: `reset_index(drop=True)` before the call |

**4. The release.**

| Form | Price |
|---|---|
| **A. The gold standard: a minor release with `feat!`, a notice of each changed behaviour as you chose for cycles 1 and 2, and the notice of 4.3 in the first paragraph.** | One gate for the tag. Each user of `VAEP` with number ids must change one line (4.1). Two training scripts of the lakehouse stop at their next run until they are changed (4.4) |
| B. 5.0.0 now | The limit `<5` of the lakehouse keeps each later release out until it changes. That has one gain: no script of it meets the change by surprise. Three more breaking cycles follow |
| C. No release before cycle 6 | One break for a caller, at one time. The repair of `VAEP.rate` and of the duels waits as long |

**5. The sizes that stop the build** (section 11). A build that passes one of them stops, and a question goes to you.

## 7. The id gate

The gate has the rule for a strict package since cycle 1. The fourteen packages and `atomic.vaep` come onto `STRICT_PACKAGES`. Two functions of `atomic/spadl/utils.py` come onto `STRICT_FUNCTIONS`.

**A function that reads no id.** The gate asks a strict package to refuse each other form. 48 of the 69 functions that read no id can be called there, and a check in them would be a line for an id that nobody reads. So the gate and the guard now read one written list, `NO_CHECK` in `tests/id_gate/_population.py`, in three groups: "they read no id", "they give the table to a function that checks it" and "they are protocols with no code".

| Group | What the gate asks |
|---|---|
| Reads no id | the same answer for each spelling |
| Gives the table to a function that checks it | a refusal, as from a function with the check |
| Neither: it is not on the list | a refusal, and the guard asks for the line |

**The proof of the list,** for the 69 functions of this cycle:

- 48: the gate calls each with every spelling, and asks for one answer. Five of them take a table that has no id.
- 9: no gate can call them, and they take actions. They have a call of their own in `tests/id_gate/test_row_labels.py`, once with text and once with numbers.
- 12: they were read line by line. They take a list of names, features, a fitted model or a table of probabilities: the two `feature_column_names`, `default_feature_variances`, `h1_penalty_fires`, `VAEP.fit`, `VAEP.score`, `ximpact_values`, `ood_rate_by_source`, `finite_coord_mask`, `GkRetentionModel.fit`, and `predict_proba` of the two models of `xtgk`.

**One of these functions gives an id column back:** `xtgk.apply_resolved_gk_geometry` returns a copy of the actions with new coordinates. The ids in it have the form of the caller. Each other one gives numbers, a model or a table with no id column (measured for the ones that the gate calls, by code for the others).

**The row labels.** `tests/id_gate/test_row_labels.py` takes its functions from the guard, so the fifteen packages came into it by themselves. It was red for 27 functions. 22 had no call there, or a call that gave its labels to one of two tables. They have calls now. The faults are those of 3.4.

**The test has three kinds of labels now:** a cut, a label that stands two times, and the labels 0 to n-1 in another order. The first two did not show the silent case of `VAEP.rate`. Each function of the file gets the third kind too, those of cycles 1 and 2 as well.

**The refusal of each function.** A new test puts whole numbers into one id column at a time, for each function with the check that a public name or the guard reaches, and for each of the 28 that give their table on (22 of this cycle). Each one must raise the `TypeError` that names the column and the adapter. In the trial it found one function: `fit_frozen_xt` checked its match column alone, and number ids in `team_id` passed. It gives its whole table to the check now.

**The steps with a check of their own.** 17 of the 47 functions are private steps, or take an array and no table (`match_cv_splits`), so that test does not reach them. Two tests call each of them by name. 13 steps take a table: each gets one id column as numbers at a time, and the other ids as text, and the error must name that column (28 cases, for one step takes two tables). Four steps take match ids and no table: each gets a number. Two planted faults show that the tests can fail (`lost_check3.py`). With the check taken out of the module, all 32 cases are red. With a check that reads the first id column of a table alone, all 14 cases of the second column are red. `out_of_fold_xg` has its own test in `tests/xg/test_xg.py`. So each of the 47 has a test that is red without its check.

**Four changes of the gate itself.** Each one was red in the trial, and none of them lets a case go by:

- A state function of VAEP gets each variant in its states. The gate built them through `gamestates` before, and that refuses now, so the function under test never saw the case.
- The test "the gate sees a strict function that lost its check" takes the check out of every module that has it. Before, it took only the modules with a public function that takes a table.
- An id in a named tuple (`DuelGame`) compares as its number. It is the text of the number now, and the gate read it as another id.
- `out_of_fold_xg` takes its ids as a column alone, so no table of the gate can vary them. It stands on a list of one name, `IDS_ALONE`, and its refusal has a test in `tests/xg/test_xg.py`.

**The lists:**

| List | Rows of the fifteen packages | Change |
|---|---:|---|
| `still_red.txt` | 18 | 15 go. 3 stay, because no form of an id is their cause: an action with no `action_id` stops `compute_win_probability` and `goal_leverage`, and `EmpiricalTurnoverValue.fit` refuses a row with no game, as its docstring says |
| `still_red.txt`, the two functions of `tracking` in 3.4 | 4 | They go (row 4b of 4.2). With the 15, the ceiling goes from 47 to 28 |
| `not_yet_exercised.txt` | 42 | They stay |

**The two spelling gates** each pin a count of cases. This cycle changes the inputs of many functions, so both counts change. The plan compares the cases by function on both trees, as cycle 2 did.

## 8. The other work on the same files

**One other branch will change files of this cycle:** the coordination pipeline of the first builder. Its plan is at v7 (`plan\v7\PLAN_v7.md`, SHA-256 b6e803fa7e4df60b), and its branch `feat/coordination-pipeline` has its first uncommitted changes (read at 14:46Z on 2027-01-01: two files stand in both, `both_files.py`). The three pins of the table stand in `plan\v7\gap.patch`.

| File | The other branch | This cycle |
|---|---|---|
| `tests/id_gate/_inputs.py` | one more input | the inputs of the fifteen packages become text, and a few more |
| `tests/id_gate/test_missing_value_gate.py` | its pinned count goes from 962 to 964 | the count changes |
| `tests/id_gate/test_key_spelling_gate.py` | its pinned count goes from 650 to 651 | the count changes |
| `tests/id_gate/test_flag_gate.py` | its pinned count goes from 188 to 189 | the count can change |
| `tests/id_gate/missing_value_line_b.txt` | two more lines | no change is planned |
| `tests/invariants/link_population_registry.py` | names come and go in a list | three calls of `calibration` and the one of `VAEP` get text ids, in other lines. The cycle also changes `_link_population.py` beside it, which the other branch does not |
| `AGENTS.md`, `TODO.md`, `CHANGELOG.md`, `docs/PRIVATE_CONSUMERS.md`, `.test_durations` | its own lines | its own lines |
| `tests/id_gate/test_row_labels.py`, `tests/test_typed_ids.py` | no change is planned. Both take their functions from the guard, so its new public function comes into them by itself | changed |

No file of the library stands in both (by the file lists of its patches and of the trial).

**The second of the two merges counts the pins again on the merged tree,** and it does not add the two differences. It also runs the two files of the last row once more, and it makes the times file new. The supervisor rules the order of the merges when both trees stand.

## 9. The tests and the proof

1. **Tests first, and each is seen to fail.** The new tests are those of section 4.2, and:
   - each id column of each function of 3.1 as whole numbers, one column at a time: the function refuses it (the planted number);
   - nine functions that take actions and read no id give one answer for text and for numbers (section 7);
   - each public function of `tracking` with one value for each action gets three kinds of row labels. The test takes them from their signatures, so a new one comes into it by itself (point 3 of section 6);
   - each of the 17 private steps of section 7 refuses a number, and the 13 that take a table refuse it in each id column alone;
   - `window` as each kind of collection, and with a missing id under each mark, in `duels` and in `territory`;
   - a named period with a missing value gives one split and one set of groups in each form;
   - the tables that the fifteen packages give go back into the check, also with no id in a column and with no row.

   The new tests of round 2 ran on the code of round 1 first: 17 cases were red. Four were green, because round 1 had them right. The nine cases of 3.3 on that code: seven red, two green (`red_order.py`). The new tests of round 3 ran on the library of round 2 first: 6 cases were red on pandas 2, and 7 on pandas 3.
2. **The sweep, the trial against 4.169.0.** Each function of the fifteen packages that a gate can call got: the plain input; each id column with a missing id in a third of the rows and in all rows, in five marks; each id column as a category, as `string`, as `string[pyarrow]` and as numbers; `period_id`, `action_id` and `frame_id` as text; no row; no row of interest. On pandas 2:

   | | Cases |
   |---|---:|
   | Equal on the trial and on 4.169.0 | 5,586 |
   | The trial refuses: numbers, `string`, `string[pyarrow]`, `NaT` | 1,175 |
   | In the rows 6, 9, 10, 11, 13, 14, 15 and 16 of 4.2 | 41 |
   | **Sum: 110 functions** | **6,802** |

   Two of the four parts hold the packages that round 3 changed (`duels`, `territory`, `xthreat` and `calibration`). They ran again after the last edit. The other two parts, `vaep` and `xsuccess`, are of round 2. They load none of the four library files that round 3 changed (`reads_bd.txt`).

   - **A fault that this sweep found in an earlier form of the trial: an id as a category.** `holdout_split` and `XtBandwidthObjective` stopped, and `compute_shot_stopping` gave other rows. The old repair lines made plain text of each id first, and the category came through when they went. The repair is the rule at the end of 3.1. In the table above these cases are equal. A second run of the category cases (675, each id column and all at once) then gave 671 equal cases, and the other 4 are row 15 of 4.2.
   - **One answer for each mark.** Of 892 groups of marks for one column, the trial gives one answer in 892, and 4.169.0 in 879.
   - **`xsuccess` ran with one thread** (183 cases, all equal, 55 seconds for one tree). With many threads it had passed ten minutes two times: a fit of `xgboost` then waits for the other programs of the PC, and the same fit took 0.2 to 9 seconds.
   - **The ids that are an argument.** 546 cases of 17 functions: 18 kinds of `window` in two functions, each other id that is an argument, a missing id in each of these lists with each mark (also against rows whose match is missing under each mark), a column that the caller names in up to eight forms, the row of the game for five methods of `VAEP`, duels of the provider with and without a match, and ten kinds of match ids in two orders. 497 are equal on both trees. 14 are refusals, each of a number. The other 35 stand in the rows of 4.2: 2 in row 2, 19 in row 2b, 12 in row 7 and 2 in row 9.
   - The build runs the whole sweep again, on both pandas.
3. **The way out.** Each table that a function of the fifteen packages gives back went into the check: 110 calls, 779 cases (the plain input, no row, no row of interest, one id column with no value). 588 tables came back. The check refuses two, both for risk 4 of section 12. 40 cases ended in an error and gave no table: the table had no row, no row of interest or no match id. None of them is a refusal of an id. So no cast is needed on the way out.
4. **The tests that go or change.** 30 tests are about the form of an id. A search by name found 20, and a search of the red tests by their text found ten more: 3 in `vaep`, 3 of `goalscore` in `tests/spadl/`, 2 in `atomic`, one in `calibration` and one in `tests/invariants/`. The 20 compare two spellings of one id, or hold a fast path for one spelling (`two_spellings.py` names them). They become tests of a refusal, or they go: 8 in `win_probability`, 3 in `vaep`, 2 each in `match_outcome` and `calibration`, and one each in `shot_stopping`, `team_metrics`, `atomic`, `duels` and `territory`. The four of `calibration`, `duels` and `territory` are gone in the trial. The plan names each with the test that holds its point after. The one test of `tests/vaep/test_formula_same_team.py` becomes a refusal too (row 5 of 4.2).
5. **The test data gets text ids:** at least 666 lines in 61 test files of the packages hold a whole number for an id (`price_ids.py`, a count of the source on the trial, and a floor: it does not see a number that goes through a variable). Outside of the packages there are 625 lines in 29 of the 42 other test files that import a function with the check. Only a part of them reaches it, and the build finds which. Two helpers of the link tests are text in the trial; they had 43 red (section 13).
6. **The standing sample.** One count on real matches, under 4.169.0 and under the branch, on the matches of the standing sample. It calls the fifteen packages and, because the category rule and point 3 of section 6 reach them, the nine enrichers of `tracking`, their state functions, `run_tracking_features`, and the functions of `gkdv` and `restdefense` that take the actions or the frames of one match.
   - Bars: 0 refusals for a table of the bridge, and 0 different values but for the rows of section 4.
   - **The time of a match on both trees stands beside it,** for each package, so the price of the checks on real tables is a measured number.
   - It runs on the DGX. The command, the matches and the time of a first match go to the supervisor before the run.
7. **No fit** (section 5). The parity tests of the trainers run in the full CI.

**What runs on the builder's PC, and for how long.** Each run names its files, and each stays below 10 minutes. The times come from `.test_durations` (`local_time.py`) or from the runs of the trial.

| On pandas 2, one pass | Minutes |
|---|---:|
| `test_id_gate.py`, the cases of the fifteen packages and of the changed functions of `tracking` (measured: 272 s) | 5 |
| `test_missing_value_gate.py`, the same cases: 720 of 1,876, in two runs (710 s) | 12 |
| `test_key_spelling_gate.py`, the same cases: 136 of 340 (144 s), and `test_flag_gate.py`, 287 of 1,332 (36 s) | 3 |
| `test_row_labels.py` with its new tests, and the new test of the enrichers (measured: 686 s), in three runs | 12 |
| The other test files that change or get text ids: at most 1,136 s, in three runs | 19 |
| The six files that read the list of all functions that link actions to frames (measured: 310 s) | 6 |
| **Sum, at most** | **57** |

On pandas 3 the new tests run alone: the refusal, the three kinds of row labels, the category and the rows of 4.2, for at most 12 minutes. **The full CI runs everything else, on both pandas:** the three long gates whole (1,103, 3,000 and 582 seconds in the stored times) and each test that no list here names.

## 10. The order, and the gates of the owner

| Step | Act | Gate |
|---|---|---|
| 1 | Reviews of this spec by A, B and the supervisor | **Gate: the spec, with the forms of section 6. The yes also covers the one count of 9.6: on the DGX, the standing sample, one run, with its copy of the tree. No download, no call to the Hub or to pining, and aggregates alone leave the machine** |
| 2 | The plan, and its reviews | |
| 3 | The branch off `main`. The build, tests first | |
| 4 | The sweeps of 9.2 and 9.3 and the count of 9.6 | its gate is in step 1 |
| 5 | The guards of the repository, once, by path. Lint and types | |
| 6 | Reviews of the build by A, B and the supervisor. **Beside the first round of them, the first full CI** on a throwaway draft. Its times make `.test_durations` new | **Gate: commit, push and draft for this run** |
| 7 | `/final-review` with its five audits on the change, and `/c4`, each with a written record. The record is complete before step 8 and before the gate of step 10 | |
| 8 | The reviews approve the last tree | |
| 9 | The full CI of the last tree, if a file changed after the first run. The new times file is such a change | **Gate: the second push to the draft** |
| 10 | The commit of the tree that the CI ran on. The question names the lines by group | **Gate: commit** |
| 11 | The push and the pull request | **Gate: push and pull request** |
| 12 | The merge, when the CI is green | **Gate: merge** |
| 13 | The tag, and with it the release on PyPI | **Gate: tag** |

The first full CI stands beside the reviews, because the local runs of section 9 leave the long gates to it. A red there then changes the tree before the last approvals, and not after them. The commit never holds a tree that had no full CI run. An answer is used up by its act. A red in step 4, 5, 6, 7 or 9 stops the line, and the supervisor hears it first.

**One commit.** No record of data needs a second one.

## 11. The size

**Measured on the trial, against 016403d1, before the keyword of point 2. The estimates are named.**

| Group | Files | In | Out | Net |
|---|---:|---:|---:|---:|
| Library: `atomic` | 5 | 43 | 90 | -47 |
| Library: `calibration` | 6 | 29 | 28 | +1 |
| Library: `duels` | 3 | 40 | 39 | +1 |
| Library: `expected_passing` | 2 | 9 | 6 | +3 |
| Library: `match_outcome` | 2 | 20 | 27 | -7 |
| Library: `mcp` | 1 | 4 | 2 | +2 |
| Library: `shot_stopping` | 2 | 14 | 27 | -13 |
| Library: `team_metrics` | 6 | 45 | 61 | -16 |
| Library: `territory` | 3 | 28 | 36 | -8 |
| Library: `tracking` (3.4, and point 3 of section 6) | 4 | 29 | 30 | -1 |
| Library: `typed_ids.py` | 1 | 8 | 4 | +4 |
| Library: `vaep` | 6 | 73 | 161 | -88 |
| Library: `win_probability` | 4 | 65 | 106 | -41 |
| Library: `xg` | 2 | 4 | 0 | +4 |
| Library: `xsuccess` | 3 | 16 | 10 | +6 |
| Library: `xtgk` | 4 | 12 | 8 | +4 |
| Library: `xthreat` | 1 | 8 | 4 | +4 |
| **Library, sum (measured)** | **55** | **447** | **639** | **-192** |
| **Tests, as they stand in the trial (measured)** | **38** | **890** | **259** | **+631** |
| **Scripts (measured)** | **5** | **12** | **8** | **+4** |
| Tests of two spellings that still go or change: 16 tests (their lines now: measured) | 7 | 0 | 172 | -172 |
| Test data: whole numbers become text (a floor, measured) | 61 | 666 | 666 | 0 |
| The import of the adapter in the test files with number ids, also outside of the packages (estimate) | 60 | 60 | 0 | +60 |
| Form A of point 2: the keyword `match_order=` and its tests (measured on a copy) | 2 | | | +9 in the library, +33 in the tests |
| Docs: 13 files and the page of the C4 model, without this spec and its plan (estimate; the page does not count) | 14 | 160 | 50 | +110 |
| This spec and its plan (estimate) | 2 | 980 | 0 | +980 |

**The limits are net, by group. Above one of them the build stops.** They hold form A of each point of section 6.

| Group | The sum above | The build stops above |
|---|---:|---:|
| Library | -183 | -150 |
| Tests | +552 | +605 |
| Scripts | +4 | +10 |
| Docs, without this spec and its plan | +110 | +150 |
| This spec and its plan | +980 | +1,200 |

A limit of -150 says: at the end the library is at least 150 lines shorter than at 016403d1.

**What grew.** In round 2 the library: +15 lines, for the rule of 3.3, a set for `window` in two functions, and the types that the type check asks for. The tests: +85 lines in the trial, for the 17 private steps, the order of the matches, the kinds of `window`, the stored cohort and the two helpers of the link tests. In round 3 the library: +2 lines, for one mark of a missing id in `window` and in `exclude_match_ids`, and for the key of a named column. The tests: +48 lines, for the steps one column at a time, and for these repairs.

**Why the tests grow.** The new tests hold what no test named before: the refusal of each id column, the three kinds of row labels, a category with an id that has no row, one answer for each mark of a missing id, and the enrichers of `tracking`.

**The docs of this cycle:** ADR-155, ADR-019, `AGENTS.md` (the bullet of the ids names the packages; the file stays below its ceiling), `TODO.md` (the release block, and the row "Id cycles 3 to 6", which becomes "Id cycles 4 to 6"), `docs/PRIVATE_CONSUMERS.md`, `docs/context/id-compat.md`, `event-metrics.md`, `gk-metrics.md`, `vaep.md`, `xt.md`, `docs/howto/mcp.md`, `CHANGELOG.md`, and the C4 model: `docs/c4/architecture.dsl` with its page `architecture.html`. Six lines of the model (177, 181, 183, 186, 194 and 197) say that a package of this cycle takes "canonical id helpers from" `spadl`. That is no longer true. `/c4` makes the page again, and the lines of the page do not count in the limit.

**Three docstring examples** gave a number as `home_team_id`. They are text in the trial: `atomic/spadl/utils.py`, `atomic/vaep/features.py` and `vaep/features/core.py`.

**The times file.** New and renamed tests change the share of known times in their directories. Step 8 makes the file new.

## 12. Risks

1. **A user of VAEP with number ids stops on the day of the upgrade.** The error names the line. The change log shows the before and the after.
2. **A function that is wrongly on the list "reads no id" refuses nothing by its own word.** It happened in the trial: `run_gate_with_ladder` gives its table to a fit that checks it. The proof of section 7 runs each function that takes actions, so a wrong entry is red.
3. **A cast that goes with no check in its place gives other folds and no error** (3.1). The plan names each cast that goes, with the line of its check, and the test of section 7 is red if that check goes later.
4. **A table of actions in which no row has a game.** `enrich_invariant` then gives a column `defending_gk_player_id` of the dtype `float64`, and `patch_trial_columns` refuses it. The column comes from `add_pre_shot_gk_context` in `spadl`, which moves in cycle 6. The corpora of the calibration always have a game.

## 13. What ran, and what is not measured

**The runs are on pandas 2.3.3, but for the ones that name pandas 3,** and each one that gave a result stayed below ten minutes. Two runs of the sweep of `xsuccess` were stopped at that limit (9.2). A script made this table from the output files.

| What | Passed | Red | Skipped | Note |
|---|---:|---:|---:|---|
| the guard of `tests/test_typed_ids.py`, `xg`, and the xT files of `calibration` and `tests/` | 169 | 3 | 0 | The red ones had number ids in their data. They passed in the next run |
| the id gate, the fifteen packages and its own controls | 184 | 0 | 0 | Before the changes of section 7: 53 red in the two runs, some tests in both |
| the id gate, the changed functions of `tracking`, `gkdv`, `restdefense` | 21 | 2 | 0 | The two red ones said "is equal now" (row 4b of 4.2). Their four rows left the list, and both passed in the next run |
| the row labels of the strict functions, three kinds | 374 | 7 | 0 | No red is a fault of the labels. All 7 are in the new test of the refusal, which had its first run here. Five functions pass it in the row "the refusal of each column". Two left it: `out_of_fold_xg` has its own test, and `paired_vector_controls` of `restdefense` is a private probe that the guard does not reach |
| the row labels of the enrichers and of the state functions | 159 | 0 | 0 | 51 red before the repair |
| the same file, with the functions of one value for each action and `run_tracking_features` | 146 | 0 | 0 | The new 65 cases also ran on 4.169.0: 24 red, 41 passed |
| an id as a category with an id that has no row | 165 | 1 | 0 | 13 red before the repair. The one red is `compute_shot_stopping`; it is in the next row, after its repair |
| the refusal of each column, the formula by place, and the category again | 92 | 0 | 0 |  |
| the rows of 4.2 | 24 | 1 | 0 | The one red had `nan` in a column of numbers in its input. It passed in the next run |
| the files of the nine enrichers, one time | 525 | 6 | 0 | 6 red by number ids in their data, which is text now; the next row holds them |
| those four files with text ids | 245 | 1 | 0 | The one red had number ids for `out_of_fold_xg`. Its file is in the row of `xg` |
| the test files of the fifteen packages, each one time, with a check that adapts number ids | 1239 | 53 | 3 | Each red was read: number ids in an assert or in a list, a test of two spellings (9.4), or a list of imports |

**The package runs are older than the last edits.** They ran before the formula went to its place (3.4), before the category rule, before the repair of the enrichers and before the edits of round 2. The tests named above and below ran after them.

**pandas 3.1.2:** the changed test files of round 3 and the refusals ran there (the last table of this section). Before round 3 only the new test of the folds of `XtBandwidthObjective` ran there, and only on 4.169.0: three reds, a stop in a sort. Both pandas come with the last patch of the build.

**The runs of round 2,** on the tree of that round:

| What | Passed | Red | Skipped | Note |
|---|---:|---:|---:|---|
| the changed test files of `duels`, `territory`, `xthreat`, `calibration` and the scripts; the guard of `tests/test_typed_ids.py`; `xg` | 228 | 0 | 0 | The file of `xthreat` was red in two cases before: number ids in its data, which is text now |
| the id gate: the packages that read events without `vaep`, `atomic`, `xg` and `xtgk`, and its own controls | 124 | 0 | 0 |  |
| the id gate: `vaep`, `atomic`, `xg` and `xtgk` | 99 | 0 | 0 |  |
| the id gate: the changed functions of `tracking`, `gkdv` and `restdefense` | 20 | 0 | 0 |  |
| the refusal of each column, and the 17 private steps, each with one call | 97 | 0 | 0 |  |
| the three kinds of row labels, the category and the other tests of that file, for `duels`, `territory`, `team_metrics`, `xthreat` and `calibration` | 71 | 0 | 0 |  |
| the row labels of the enrichers of `tracking`, and of the functions beside them | 146 | 0 | 0 |  |
| the six files that read the list of all functions that link actions to frames | 565 | 0 | 0 | Their first run had 43 red, all by their own helpers: number ids for `VAEP`, and a strict function of `atomic` that got no atomic table. Two helpers changed, and no library code |
| all tests of `duels` on the file with the keyword (form A of point 2) | 43 | 0 | 0 | 17 of them are new. Without the keyword 16 of the 17 are red; the last one asks for a `TypeError`, and a keyword that does not exist gives one too |

**The runs of round 3,** on the last tree of the trial:

| What | pandas | Passed | Red | Skipped | Note |
|---|---|---:|---:|---:|---|
| the changed test files of `duels`, `territory`, `calibration`, `xthreat` and the scripts; the guard of `tests/test_typed_ids.py`; `xg` | 2.3.3 | 244 | 0 | 0 |  |
| the changed test files of `duels`, `territory`, `calibration`, `xthreat` and the scripts; the guard of `tests/test_typed_ids.py`; `xg` | 3.1.2 | 244 | 0 | 0 |  |
| the refusal of each column, and the 17 private steps, one id column at a time | 2.3.3 | 112 | 0 | 0 |  |
| the refusal of each column, and the 17 private steps, one id column at a time | 3.1.2 | 112 | 0 | 0 |  |
| the row labels, the category and the other tests of that file, for the four changed packages | 2.3.3 | 70 | 0 | 0 |  |
| the id gate, the four changed packages, and its test of a lost check | 2.3.3 | 76 | 0 | 0 |  |
| all tests of `duels` on the file with the keyword (form A of point 2) | 2.3.3 | 46 | 0 | 0 | 17 of them are new. Without the keyword 16 of the 17 are red; the last one asks for a `TypeError`, and a keyword that does not exist gives one too |

**pyright 1.1.409,** with the configuration of the repository: 0 errors on the trial. On the trial of round 1 it gave 38. **ruff** (check and format): no finding in a changed file.

**The time of the check.** VAEP checks the same states in several functions. One made-up match of 1,600 actions, 40 calls on each tree, three runs in turn, the seconds of the processor, the middle value of the three medians:

| | 4.169.0 | The trial |
|---|---:|---:|
| `VAEP.compute_features` | 0.141 s | 0.125 s |
| `VAEP.rate` | 0.711 s | 0.625 s |

`compute_features` calls the check five times for a match, and they take 2 % of its time. The runs of one tree differ by more than the two trees do, so this is no gain. It says that the check is no price that a user can see.

**Not measured:** the packages on real matches, and the time of a real match on both trees (9.6); the slow and the end-to-end tests that reach a changed function (25 in 22 files; the CI runs the 20 slow ones).

## 14. The sources

The files stand in `D:\Temp\sk-extra\id3spec\`. Each hash is the first 16 characters of its SHA-256. For the reviews, the files go into a folder `evidence/` beside this one.

| What | Source |
|---|---|
| the code, the tests and the docs of the base | commit 016403d1. Read as text. No file of the clone changed |
| the sizes and the checks by package | `scripts/net.py` e85ce4b2964c1cb9; `out/net_r3.txt` 77cdd35d54cc0f16 |
| the two lists of 3.1 | `scripts/lists4.py` c5af46f2ce9da33c; `out/lists4.txt` b20e79b0ca0b980a |
| the repair lines | `scripts/rule5.py` 81450c129878da69; `facts/count2.out` d2c31f9dd9a976a3; `facts/repair_lines.txt` 6c768001926d3f97 |
| the functions that a caller reaches, in three groups | `scripts/lists3.py` ab9e52681edfc009; `facts/nocheck.tsv` 9011a85cb70bd11d |
| the sweep: its cases, its two trees in four parts, its sums | `scripts/eq3.py` 3629f3587ac01f6c; `scripts/sweep_r2.sh` 54c1f030038f39d0; `scripts/sweep_r3.sh` 175300c68026cbf7; `scripts/reads_bd.py` a9547ca0df459181; `out/reads_bd.txt` 1736b074d983f2d6; `out/eq_trial_r3_a.json` 069008cd89d2f1eb; `out/eq_base_lock_a.json` 450abbf70dac2e1a; `out/eq_trial_r2_b.json` 3e4dcdd29dae1b62; `out/eq_base_lock_b.json` 4023592d87670565; `out/eq_trial_r3_c.json` ab4d58c7f775af54; `out/eq_base_lock_c.json` dc86b1843dbdf931; `out/eq_trial_r2_d.json` ffb0329fc5224531; `out/eq_base_lock_d.json` ffb0329fc5224531; `out/xs_look_run.txt` 19a555c86db72962; `scripts/eq_sums_r3.py` a1883e4bb88d6c31; `out/eq_sums_r3.txt` faf63b7896480f40 |
| one answer for each mark | `scripts/marks_r3.py` e99742a0cbd07d89; `out/marks_r3.txt` e1510501e2ee0144 |
| an id as a category | `scripts/eq_cat.py` 6085b165f0d211c7; `out/cat_trial.json` e664ce56494d2dc8; `out/cat_base.json` 3095d320a19d23cd |
| the version that each of the nine files of the lakehouse gets | `scripts/lh_versions.py` ffec61cc6a07ec84; `out/lh_versions.txt` 678727e17d1de17c |
| the calls of a user of `VAEP` and `xthreat` | `scripts/users.py` 45106e179ae24347; `out/users_base.txt` 8fe5cda3eb568552; `out/users_trial.txt` 86c13128358e7987 |
| the row labels of `VAEP.rate` and of the formula in 4.169.0 | `scripts/formula_labels.py` 7adfdbe0b3a16dfb; `out/flab_base.txt` 3d8833970f8d4d65; `scripts/shuffled.py` bf501adeba04ab0a; `out/shuffled_base.txt` 57b21a9c9cd036f1 |
| the row labels of the enrichers | `scripts/all_labels.py` fd85a5894e754fad; `out/all_labels.txt` 5cf648d35e9ac0d2; `scripts/who_labels.py` c681c0106b94aece; `out/who_labels.txt` 91c5c08de55dc07c |
| the other public functions of `tracking` with doubled labels | `scripts/per_action.py` 54492c68ec0fbc63; `out/per_action_base.txt` 6add672e43d30b95; `out/per_action_trial.txt` 6c00fbc5eb2e7496; `scripts/more_callers.py` 6fd99c69a7778f21; `out/more_base.txt` d84d29c39bb22090; `out/more_trial.txt` fba1bf017c978962 |
| `rate`, `rate_adjusted` and `rate_ximpact` with three kinds of labels | `scripts/adj_labels.py` ed5aa06f150817bd; `out/adj_base.txt` 535322e54060a87e; `out/adj_trial.txt` 563a876f91d68168 |
| who calls a function of the groups 1 and 2, and which line makes the labels | `scripts/call_sites.py` beb55db3ce4d228d; `out/call_sites.txt` 533c771ee2a86491; `scripts/call_sites_md.py` 59850088be9dfb85; `out/call_sites.md` 8550d2156875ddbb; `scripts/label_line.py` ca6f94da2bc9f938; `out/label_line.txt` 3a092e6ee128312c |
| the time of the check | `scripts/vaep_time.py` 1c13ff72cd8a7284; `out/time_base_3.txt` 95fc38b5ae8b1b48; `out/time_base_4.txt` 0725a13432fda6da; `out/time_base_5.txt` e1b7de390c1381ba; `out/time_trial_3.txt` ea9ceaa5686715a4; `out/time_trial_4.txt` 36848222853ac28a; `out/time_trial_5.txt` 211147aa6fda254d |
| the minutes of the local tests | `scripts/local_time.py` 4f411179d9cfc670; `out/local_time.txt` 6bb8435dd603d586 |
| the plan of the other branch (section 8) | `D:\Temp\refactor-c6\coord\plan\v7\PLAN_v7.md`, b6e803fa7e4df60b, and `gap.patch` beside it, 1be6792c8b62550c. They are not copied here. The files of both: `scripts/both_files.py` 5f7f3bb16fd5fa12; `out/both_files.txt` e0b5e3f68ddbd540 |
| the ids that are an argument: the list, part e of the sweep on both trees, its compare | `scripts/id_args.py` 3e70b5088642e880; `out/id_args.txt` f1325c3d32eff08b; `scripts/eq_args.py` dc83a81f0e3f7a45; `out/eq_trial_lock_e.json` e17da127ca19e92b; `out/eq_base_lock_e.json` e585bc6de8cab5a1; `scripts/eq_args_cmp.py` b096a289864ba28b; `out/eq_args_cmp.txt` 7b230d91e625027c |
| the private steps with their check taken out | `scripts/lost_check3.py` 7e774f50088c18cc; `out/lost_r3.txt` e70ca803250832b2 |
| an id in a column with another name | `scripts/other_names.py` 0b14ab4b42977a41; `out/other_names.txt` 9972312ada4ea045 |
| `player_possession_time` with doubled labels on 4.169.0 | `scripts/ppt.py` e44e11d0ffacabe4; `out/ppt_base.txt` ea5fb5e84c05a0ac |
| the prices of point 1 and of the test data | `scripts/price_ids.py` e89cc19d2a1228a4; `out/price_ids.txt` 42390fc4f75ab961 |
| form A of point 2: the file with the keyword, its tests, their run on both forms | `order/duels_form3.py` 34a87eec2e95237d; `order/test_match_order_r3.py` 039001e9551727bd; `order/run_order_tests_r3.py` c68f416ae8127236; `out/order_r3.txt` 8658bdae13f6118c |
| the nine cases of the order on 4.169.0, on round 1 and on the trial | `order/red_order.py` a7bf4b4184646617; `out/red_order_r3.txt` f768f56f239afc0d; the planted faults: `order/planted_order.py` 45550bf13e2b9fc2; `out/planted_order.txt` 6cf166f11994c81d |
| the tests of two spellings | `scripts/two_spellings.py` a46dc039d0dd05b6; `out/two_spellings.txt` 6718dfd96e7c622b |
| the type check, and ruff on each changed file | `out/pyright_r3.txt` cb4793ec8bc651a1; `scripts/ruff_r2.py` 235645075f95bab5; `out/ruff_r3.txt` 0f13b61508fe8512 |
| the new tests on the code of round 1, and the runs of round 2 | `out/r2_red_lock.out` 15956ec6991d4078; `out/r2_files_lock.out` 5ed78d97f84e6873; `out/r2_gate_a_lock.out` 51aa2263ea2a7061; `out/r2_gate_b_lock.out` ac22b6d383f5cb70; `out/r2_gate_c_lock.out` 60eff7981a436f11; `out/r2_refusal_lock.out` 4818e9a06b506a69; `out/r2_labels_lock.out` d0cf1331d8266c9a; `out/r2_enrichers_lock.out` d037ca1a7a46e81e; `out/r2_links2_lock.out` 9a03425c098508bf; `out/r2_links_lock.out` 3684910d0e646770 |
| the new tests on the library of round 2, and the runs of round 3 | `out/r3_red_lock.out` 3e7a2ebe72465cd4; `out/r3_red_pd3.out` 6e76cff0519c02a1; `scripts/swap_r3.py` af06f4a3994b32d0; `scripts/queue_r3.sh` 34c22ef3828b082d; `out/r3_files_lock.out` 0aaf830209cc2dfe; `out/r3_files_pd3.out` 28b394f95e453d5c; `out/r3_refusal_lock.out` 56c463159afcdf19; `out/r3_refusal_pd3.out` 2bf488110f7213df; `out/r3_labels_lock.out` e51f8e79c290173a; `out/r3_gate_lock.out` 0a738736db6def33 |
| a period with a missing value: the split and the groups on 4.169.0 (both pandas), on round 2 and on the trial | `scripts/split_forms.py` 3f0fc37897df5597; `out/split_base_lock.txt` 237a4f52875dfbb4; `out/split_base_pd3.txt` c3b1b874ed39a712; `out/split_r2_lock.txt` 90c4784196c37032; `out/split_r3_lock.txt` 6c6e9bf92f5400a2 |
| a missing match in `window`, and `nan` as one object or as a new one in each row | `scripts/window_marks.py` dd44d2e76a71defd; `out/win_base.txt` 995ba973775d0304; `out/win_r2.txt` 23a4fbf4552342f2; `out/win_r3.txt` 86c5613b9c56f4e2; `scripts/nan_two.py` 1cdb679fb9a01d28; `out/nan_two_base.txt` 0f5bac9d5978a087; `out/nan_two_r2.txt` d7df8387b9f9d41a; `scripts/nan_window.py` d709ba81738bbc6b; `out/nan_window_base.txt` 2d336543a6b862b0; `out/nan_window_r3.txt` 23833535233510c6 |
| a missing id in `exclude_match_ids`, on both pandas | `scripts/excl_marks.py` c33840250ef9c788; `out/excl_base_lock.txt` 164e90b0fdafea4f; `out/excl_base_pd3.txt` d3953549e41336b3; `out/excl_r3_lock.txt` bc3632093bcc6725; `out/excl_r3_pd3.txt` b78b21cdbf96a4fa |
| `rate_ximpact` of the three classes | `scripts/atomic_ximpact.py` 10e0e73344f22d4d; `out/atomic_ximpact.txt` b8d287c2ff62cd20 |
| the change of the trial against 016403d1, and how it was made | `scripts/mkpatch.sh` 2149c82a593cfcb0; `evidence/trial.patch`, in the list of hashes |
| the way out | `scripts/way_out3.py` 1d69588e4dad87ea; `out/way_out_r3.txt` 36e9083b13aad7b5 |
| the functions that give their table on | `scripts/group2.py` d6e2bb522f188e55; `out/group2.txt` ee506ef86203d213 |
| the rows of 4.2 on 4.169.0 | `scripts/on_base.py` 88fa91176994231c; `out/rows_base.txt` b91c9199324cfed6; `out/rows_base2.txt` db84dabac6bf38f8; `out/rows_base3.txt` fe5ed72fefa5650e; `out/rows6_base.txt` 7cb3c584c79e2624 |
| the runs of this section 13 | `out/rows9_lock.out` 7c857c27357da2d6; `out/rows10_lock.out` c448d45a8db06d36; `out/gate_a2_lock.out` 006f7ca2b95da1ac; `out/gate_b2_lock.out` c71df37676792f53; `out/gate_c_lock.out` 3f8e3fc2a1f9eab6; `out/gate_d_lock.out` 9e5362c72b95cafe; `out/labels4_lock.out` 3dfa801ccf08b5d1; `out/labels4_rest_lock.out` 9e5138b0db0c7690; `out/labels_green_lock.out` 9f73276b276d8f5d; `out/cat_green_lock.out` d71bdc5a781b6599; `out/rows8_lock.out` e72d22efbf716386; `out/labels_green2_lock.out` bbda4847689738f4; `out/of_action_base.txt` 8519ba0f1544fb48; `out/rows_trial_lock.out` eb75d961689cd90d; `out/rows_trial2_lock.out` 69ad421a1adf3324; `out/rows6_lock.out` c7394c782f07076d; `out/enrichers1_lock.out` 25dfd3de980ddc5d; `out/enrichers2_lock.out` b94e7ff48d37656f; `out/enrichers3_lock.out` 10e1fccb7615b5b1; `out/data1_lock.out` bba129135e319626 |
