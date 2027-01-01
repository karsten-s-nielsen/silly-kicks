# One id form, cycle 2: the converters and the packages that read frames: design

| | |
|---|---|
| Date | 2026-12-30 |
| Status | Approved by the owner on 2026-12-31 after round 7 of the reviews, with form A of each point of section 6. The SHA-256 of the approved file is `ab87f55ef8e731c2f4f5abbad61fa5b5811a6f201fab33bab67df729991a0fcb` |
| Base | `main` at dd206275 (4.167.0). Every number here was measured on it. `main` is at cceb5d94 since 2026-12-30: a newer `uv.lock`, and no other file. The branch starts there |
| Branch | `feat/one-id-form-2`, made at the start of the build |
| Commits | One |
| Records | No new ADR. ADR-155 gets the five cycles and what this cycle adds, with the rule of point 4 of section 6. ADR-027, ADR-058, ADR-106, ADR-146 and ADR-150 get a line where they state the old dtype |

**This spec and its plan go into the commit.** No message id and no finding id goes into the library, the tests or the docs.

**Words of this file**

- "The one form": an id is text, or it is missing. `action_id`, `frame_id` and `period_id` are numbers and stay numbers (ADR-155).
- "The adapter" is `to_typed_ids(table)`, and `to_typed_id(value)` for one id. "The check" is `require_typed_ids(where, *tables, **ids)`. "Strict": a function that calls the check first, and then compares ids with plain `==`.
- "A function that a caller reaches": a public function of a package, or a private one that a script of this repository imports. The lakehouse imports public names of these packages alone (a search at its commit 499804d6).
- "An edge": a function that takes each spelling and calls the adapter first. After that line it compares ids with plain `==`.
- "GS" is Gradient Sports. "The seven packages" are `causal`, `coordination`, `gk_decision`, `gkdv`, `positioning`, `restdefense` and `territorial_defense`.
- "The trial" is the build of this form in one scratch copy of dd206275. "Released" is the library of 4.167.0.
- "Measured" means a count from a named result file (section 14). "By code" means that somebody read the named lines and ran nothing. "Estimate" is the builder's judgment.
- **A price is lines, files and named acts.** This file gives no hours of work.

## 1. What a user gets

1. **Each converter gives one text form of each id, also when a caller calls it directly.** Today StatsBomb, Opta and Wyscout give `int64`, GS gives `Int64`, and the others give text.
2. **One declared schema for each kind of table.** The id columns of `SPADL_COLUMNS`, `ATOMIC_SPADL_COLUMNS` and `TRACKING_FRAMES_COLUMNS` are `object`. The second schema for text ids is then the same as the first, and its name stays as an alias.
3. **The bridge stops changing ids two times.** Today it makes numbers of the text ids for three converters, and then makes text of the numbers. That step goes, with its two maps and its two errors.
4. **The seven packages read the one form alone.** Each function of them that a caller reaches with a table or an id refuses another form, and the message names the adapter.
5. **A missing id in the events of StatsBomb, Wyscout, Opta and GS has an answer.** Today StatsBomb, Wyscout and Opta raise an error for one missing player, and GS raises one for `NaT`. Metrica raises one for `pd.NA` where a free kick is followed by a shot.
6. **No value changes for a user of the bridge,** but for the row of Wyscout in section 4. The table says what is measured.

| Measure, the trial against 4.167.0 | pandas 2.3.3 | pandas 3.1.2 |
|---|---|---|
| The bridge and the direct converters on the committed and the made matches of the tests, 24 tables. The bridge: values, dtypes and marks of a missing id. The direct converters: values, with the ids read as text | 0 differ | 0 differ |
| The seven packages on the scenes of their tests, with text ids, 97 tables | 0 differ | 0 differ |

**What this cycle does not give.** The other packages still take each spelling. `id_compat` stays until cycle 6.

**The library gets shorter:** 394 lines net (measured). The step of the bridge and the places that built their keys by hand make most of it.

## 2. What is in and what is not

### 2.1 The owner's words

- 2026-12-10, the direction: one typed format at ingestion. Then "any calculation we perform should be able to only worry about that format (eliminating variations on 1, 1.0, "1" and whatever else has come up)".
- 2026-12-29: the full form, in cycles.
- 2026-12-30 (decision 369): five cycles remain, and not eight. This one is the old cycles 2 and 3. The end result does not change. Each cycle keeps its own spec, the owner's approval, one commit and one release.
- 2026-12-30 (decision 381): each open point of the full audit goes into the id cycle that changes the same code anyway. Two of them are in this cycle (3.8), and three are in cycle 4 (2.3).

### 2.2 In

| Part | Section |
|---|---|
| The three schemas | 3.1 |
| The action converters, `convert_to_atomic`, and the two helpers that they share | 3.2 |
| The bridge | 3.3 |
| The frame converters and `snapshot_to_tracking_frames` | 3.4 |
| The readers of `providers/` | 3.5 |
| The seven packages | 3.6 |
| `typed_ids.py`: the check gives its tables back; one new public function, `to_typed_id`; a helper for the keys of rows; three more names in the rule, a list of ids in the check | 3.7 |
| `corners`: it takes its tables back from the check, in ten lines | 3.6 |
| The id gate and its lists | 7 |
| The texts that name nine cycles, or the old dtype | 11 |
| Two points of the full audit: the examples of `README.md`, and one paragraph of `SECURITY.md` | 3.8 |
| One line of `tracking/utils.py`, where the first example of the README warns (point 6 of section 6) | 3.8 |
| Six files of `gkdv`, `positioning` and `restdefense`: a row is taken by its place, not by its label (point 7 of section 6) | 3.6 |

### 2.3 What stays, and which later cycle owns it

| What stays | Ground | Cycle |
|---|---|---|
| The tolerance for a missing id (ADR-003) | A missing id is no spelling | none: it stays for good |
| `spadl/orientation.py`, the enrichers in `spadl/utils.py`, `spadl/base.py` but for one function | Each package calls them. They read text rightly | 6 |
| `keeper_identity.py`, with its helper `_holds_text` (`:646`) | The same | 6 |
| `_frame_index.py`, `_frame_convention.py`, the low modules of `tracking` | A shared place moves last, so that a refusal names the function that the caller called | 6 |
| The packages that read events; `atomic` but for `convert_to_atomic`; `vaep`, `win_probability`, `xthreat`, `calibration` | The order of decision 369 | 3 |
| The enrichers, the models and the engines of `tracking` | The same | 4, 5 |
| Three points of the full audit: O1 `tracking/_player_influence.py:183-187`; P1 `tracking/_obso.py:445-449`; C1 `corners/_config.py:225` and `tracking/preprocess/_config_dataclass.py:50` | Decision 381 | 4 |
| `tracking/_cover_shadows.py:834-840` (risk 6). It is of the same class as O1 | Decision 381 does not name it. The spec of cycle 4 brings it to you as a point | 4 |
| `id_compat.py`, the two spelling gates, `still_red.txt` | They hold the packages that did not move yet | 6 |

## 3. The change

### 3.1 The three schemas

| Schema | Id columns today | After |
|---|---|---|
| `SPADL_COLUMNS` | `int64` for the game, the team and the player | `object` |
| `KLOPPY_SPADL_COLUMNS` | `object` | the same dictionary as `SPADL_COLUMNS` |
| `GRADIENTSPORTS_SPADL_COLUMNS` | `Int64` for the team, the player and the four tackle columns | `object` |
| `ATOMIC_SPADL_COLUMNS` | `int64` | `object` |
| `TRACKING_FRAMES_COLUMNS` | `int64` game, `Int64` player, `category` team | `object` game and player. The team stays a category (ADR-106), and its categories are texts |
| `KLOPPY_TRACKING_FRAMES_COLUMNS` | `object` | the same dictionary as `TRACKING_FRAMES_COLUMNS` |

`object` is the dtype that the bridge gives today, on pandas 2 and on pandas 3. The two names with KLOPPY stay, because they are public.

### 3.2 The action converters

A converter is an edge. `spadl.utils._finalize_output` is the one place through which each of them gives its table, and it calls the adapter. So no converter can give another form.

All seven converters also compare ids inside. StatsBomb, Wyscout, Opta, SkillCorner and GS call the adapter on the events at their head, and `to_typed_id` on each single id that they compare. Metrica calls the adapter on the players of its events at its head. It compares a player at three places: the card of a foul, a free kick and the shot after it, and the keepers that the caller names. Sportec compares a player at two places, the card of a foul and the keepers, and there both sides go through `to_typed_id`. At each of these five places one player in two spellings is one player, and a missing player is nobody. GS compares two id columns with each other. A caller may give each of the two as a category of its own, as today, so GS makes plain columns of them (1 line). A caller may give events, `home_team_id` and `goalkeeper_ids` in different spellings, as today. The type hint of `home_team_id` (GS, StatsBomb, Opta, Wyscout) and of `goalkeeper_ids` (StatsBomb, Opta, Wyscout) names whole numbers alone today. It names text too now, because text is what these converters give back.

`convert_to_atomic` is an edge too. Today it keeps the id dtype of its input. After, it gives text.

**The player `0` of Wyscout** is the word of the file for "no player". The converter gives a missing player for it (point 2 of section 6). Two touches in a row that name no player stay one touch of one player, as today: the converter of 4.167.0 compared `0` with `0`.

### 3.3 The bridge

For GS, StatsBomb and Wyscout, `to_actions` makes whole numbers of the text ids, calls the converter, and joins the text ids back by number. This is needed today because those converters take numbers. After 3.2 they take text, so the step goes: `_with_typed_ids`, `_typed_id_map`, the two maps of the kinds and the list of nullable ids.

Two errors of the bridge go with it, because their ground goes: "holds ids with no typed id" and "are one integer".

**`on_pitch_view` calls the check.** It takes frames and typed tables and compares their ids, so it is no edge. The bridge and `snapshot_to_tracking_frames` both give text. `to_actions(tables, frames)` for DFL gives the frames of the caller to it.

### 3.4 The frame converters and the snapshot

`tracking.gradientsports.convert_to_frames` and its helper for the jersey numbers give text ids. `ResolutionReport.unmatched_jerseys` then holds pairs of two texts. `tracking.kloppy` gives text today, and one compare gets simpler.

`snapshot_to_tracking_frames` gives text for each id that the caller gives. Cycle 1 left that open until the schema changes. Its private function that chose a dtype for each id column goes (42 lines less, measured).

### 3.5 The readers of `providers/`

The keeper readers of GS, StatsBomb and Sportec, and `parse_passing_options` of SkillCorner, give text ids. The two readers of Sportec (`shape_events_to_native` and the keeper reader) compare the ids of the events with those of the match info. They read both sides through `to_typed_id`, so one id in two spellings is one id, as in 4.167.0. The files of Sportec hold text alone, so there nothing changes. The list of all functions that read each spelling in 4.167.0 and do not in the trial shows no other such place (`lost_tolerance.py`): the seven packages refuse a number, and the converters and the bridge have text before they compare.

### 3.6 The seven packages

**The check stands at the head of each function that a caller reaches with a table that has an id, or with an id.** The trial has 41 calls of it in the seven packages. `corners` has its eleven since cycle 1.

**The scripts reach 18 private functions of the seven packages with a table.** Three of them have their check since the first form of the trial. These got one now, or give their tables to a function that has one:

| Package | Functions |
|---|---|
| `causal` | `join_layer2_confounders` |
| `coordination` | `resolve_stoppages`, `_build_coordination_signals` |
| `restdefense` | `merge_rest_defense`; `rest_defense_outfield_deterrent` and `rest_defense_gk_deterrent`, through their one body |
| `territorial_defense` | `select_arm_a_domain`, `classify_arm_a_domain`, `arm_a_threat_suppressed`, `paired_vector_controls` |

The five others read no id. Without the check, `join_layer2_confounders` gave another defensive line for number ids, with no error. The test of section 7 derives this list from the imports of the scripts, so a later cycle finds its own functions.

**The objectives of `positioning` have the check too.** A caller can call `score` directly, and `optimise_positions` calls it in a loop. One check takes 0.14 to 0.16 ms, and one score takes 4 ms (threat), 18 ms (DAS) or 49 ms (pressure) on one frame (measured, pandas 2.3.3). So the check stays in the loop, and no second path without a check is needed.

**The check gives the tables back, and the function works on those** (point 4 of section 6). `frames = require_typed_ids("f", frames)`. Two things are then done one time, at the head, and no later line must think of them:

- **A missing id is `nan`,** one and the same object in each row, also where the caller had `None` or `pd.NA`. The adapter writes that object too, so a table from the adapter comes back as itself. So the answer cannot depend on the mark. It must be one object: an engine of `tracking` keys a sum by the id, and there two `nan` objects are two keys (risk 6). In cycle 1 that class of defect cost two rounds, and in the first form of the trial it came back at six places. Over the two sweeps of 9.2, 4.167.0 gives more than one answer at eleven inputs, and the trial at one.
- **Numeric text in `period_id`, `frame_id` or `action_id` is its number, and a missing one is `nan`.** So a nullable `Int64` column that misses a value comes back as `float64`: a compare on it would give `pd.NA`. A column with no missing value keeps its dtype. A column with another text in it stays as it is, and the function's own reader refuses it, or never reads that row. That is the rule of ADR-141, and a gate holds it for `period_id`. In the first form of the trial eleven cases lost it. Four of them gave another answer with no error.

`corners` takes the same line in its ten calls, so the eight strict packages have one rule.

**A row label can stand two times** (form A of point 7 of section 6). Two matches joined with a plain `pd.concat` have each label two times. Fourteen functions of three packages took a row by its label, by themselves or in a function that they call, and so they met two rows (4.2 names them). A row is taken by its place now, in six files, and an output with the labels of the caller keeps them. The search of `positioning` gives the caller's own objective and constraint the labels of the caller too. The check does not give new labels: a caller who writes one column of an output back to a table would then get the values of other rows, with no error (measured, and rejected for that). One table keeps its own refusal: the windows of `coordination`. The label of a window is its key there, and the error names the repair.

**A function that builds a table from rows gives it through `to_typed_ids`.** pandas makes `float64` of a column whose list is empty or holds `nan` alone, and the check refuses a number dtype. So without this line the library would refuse its own output. `corners/_encode.py:359` has the line in 4.167.0. Five functions of the seven packages get it: `summarize_rest_defense`, `summarize_positioning_gap`, `compute_gk_decision_value`, `summarize_gk_decision` and `compute_territorial_defense`. `select_arm_a_domain` gives its one new column the dtype `object`. This rule holds for each later cycle too.

Inside, ids are compared by the rules of ADR-155: `==` on a Series, never `==` between two single values that can be missing, never `is None`. A key of a set or of a dictionary comes from `row_keys` (3.7).

**The names of an id that the rule does not read** (promised by the spec of cycle 1). Three names join the rule, because a caller gives them:

- `possessor_id`: `parse_passing_options` gives it to `gk_decision`;
- `keeper_id`: a caller can write an option set of its own for `compute_gk_decision_value` (the public protocol `OptionSet`);
- `possessing_team`: a script gives the spells of `build_opportunities` to `join_layer2_confounders`.

The others stand on the written list of the test. `player_a_id`, `player_b_id`, `team_a_id`, `team_b_id`, `defender_id`, `opponent_id` and `gk_id` are columns that a package makes from checked ids. A caller can give `decision_id`, but it groups the rows of its own table alone, so its form cannot matter. The column `team_in_possession` of the frames holds the id of a team too, and its name has no ending of the rule. No strict package reads it from a table of the caller (by code): two of them make it from checked ids, and one writes it. The enrichers, the models and the engines of `tracking` do, with the tolerance of today, so it joins the rule with the first of them, in cycle 4. A caller that makes a carrier table from it gives that table to the adapter, or gets the error of the check.

### 3.7 `typed_ids.py`

- **`TEXT_ID_ENDINGS` gets `possessor_id`, `keeper_id` and `possessing_team`** (3.6).
- **`require_typed_ids` gives its tables back** (3.6): one table, or a tuple in the order of the call. A table with nothing to change comes back as itself. A table that changes is a new one, and the caller's table stays as it is. A keyword can hold a list of ids, for example `keeper_ids=[…]`.
- **`to_typed_id(value)` is a new public function.** It gives one id in the one form: its text, or `None` for each of the five marks of a missing id. 4.167.0 has the adapter for tables alone. For one id it has `id_compat.canonical_id`, which gives the text `NaT` for `NaT` and the text `NaN` for a `Decimal` NaN. Two events with no player then look like two events of one player. That function stays as it is until cycle 6 takes its file out.
- **`to_typed_ids` reads each id one time.** Today it makes one text object for each row: 52 MB for one million rows. After, it makes one for each id: 8 MB, against 9 MB for the same ids as `Int64` (measured, pandas 2.3.3).
- **`row_keys(table, columns)` is a helper of the library, and no public name.** It works on a table that the check gave back, so a caller has no use for it. It gives the key of each row. A missing value is `None` in a key. Thirty lines of the seven packages call it. They built such keys by hand, with `canonical_id` for each value.

### 3.8 The two points of the full audit

The ground is decision 381. Both are docs. One line of the library changes with the first one, if the owner takes form A of point 6.

- **`README.md:76-99` (point C2 of the audit).** The first two examples start from a table that they never make, so their first line stops with a `NameError`. The example with Opta and Wyscout does the same. No example shows tracking data. After: the first example reads one match, makes its actions, and adds the distance to the nearest opponent from the tracking data. The second one trains and rates VAEP on the same match. The example with Opta and Wyscout becomes a table: for each provider, the reader of its files and the converter of a table. The match is the SkillCorner Open Data match that the repository holds with its MIT licence. So an example needs no token and no download, but it does need a clone, because the package on PyPI holds no match. The text says so.
- **`SECURITY.md:47-56` (point D1).** The paragraph says that SkillCorner input is not checked. `spadl/skillcorner.py:334` checks the end columns since ADR-133, and a missing one gives a `ValueError` with its name. The other columns are not checked, and the text still says that.
- **The proof** is a new test, `tests/test_readme_examples.py`. It takes each Python example out of `README.md` and runs it from its first line in the root of the repository. On the README of 4.167.0 it fails at three of four examples, and at the ask for tracking data. On the new one it passes on both pandas (measured). On pandas 2.3.3 the first example printed one `FutureWarning` of pandas, from `tracking/utils.py:588`. The cause is a part of a table with no value and another dtype. The repair is one line in the place of one line, and it is in the trial. The owner decides on it at point 6 of section 6. The test takes a `FutureWarning` as an error, and without the repair it is red on pandas 2.3.3 (measured). It stays in the suite, so an example cannot break later with no red.

## 4. The public behaviours that change

### 4.1 The converters and the readers

| Call | 4.167.0 | After | What the caller must do |
|---|---|---|---|
| `statsbomb`, `opta` and `wyscout.convert_to_actions` | `game_id`, `team_id`, `player_id` are `int64` | text in an `object` column | Join or compare with text. For own tables: the adapter, one time |
| `gradientsports.convert_to_actions` | `team_id`, `player_id` and the four tackle columns are `Int64`, `game_id` is `int64` | text; missing is `nan` | the same |
| `original_event_id` of GS, Wyscout, Opta, Metrica, Sportec and SkillCorner, from the converter called directly | the id as the caller's events have it, so a whole number where they number their events (GS, Wyscout, Metrica) | text, as the bridge gives it since 4.167.0 | the same |
| `sportec`, `skillcorner`, `metrica`, `kloppy`, the other ids | text, as these providers write them. If a caller gives numbers, `sportec` and `metrica` keep them | text | nothing for the ids of the provider. For own number ids: the same |
| `convert_to_atomic` | the id dtype of its input | text | the same |
| The four schemas whose ids are numbers today (3.1) | `int64` or `Int64` for an id | `object` | A caller that casts its own table with the schema gets no error for text ids any more. A cast of numbers gives numbers in an `object` column: use the adapter |
| `preserve_native=["possession_team_id"]` of StatsBomb, and each other kept column whose name ends as an id | the dtype of the file | text | the same |
| `validate_spadl` and `validate_atomic_spadl` | a warning for text ids | a warning for ids in a number column. The `str` dtype of pandas 3 gets a warning too, as today | the adapter, or no change |
| `wyscout.convert_to_actions`, an event with the player `0` | the player 0 | a missing player | Read a missing player with `isna()`. The bridge gives a missing player today |
| `statsbomb`, `wyscout` and `opta`, an event with a missing player or a missing team | `TypeError` or `ValueError` | the action, with a missing id | nothing |
| `gradientsports`, a missing id that is `NaT` | `TypeError` | the answer of the other marks | nothing |
| `sportec` and `metrica`, `goalkeeper_ids` in another spelling than the players of the events (`7` and `7.0`) | no keeper is found, with no error. The usual ids of these two providers are text, and there nothing changes | the keeper is found | nothing |
| `sportec`, a foul and its card that spell one player in two ways (`7` and `"7"`) | the card is not found, with no error | the foul has its card | nothing |
| `metrica`, a free kick and the shot after it that spell one player in two ways | two actions, with no error | one action, `shot_freekick`, as for one spelling | nothing |
| `metrica`, a free kick and the shot after it, and no player is named in one of them or in both | the answer depends on the mark: `pd.NA` gives a `TypeError`, and with no player in both, `None` gives one action and `nan` gives two | two actions for each mark. Nothing says that it is one player | nothing |
| `sportec` and `metrica`, a missing id in the caller's `goalkeeper_ids` and an event with no player | **a pass could become an act of the keeper** | the pass stays a pass | nothing |
| `bridge.to_actions`, two typed ids that are one integer (`"7"` and `"07"`) | `ValueError` | two ids | nothing. No file of a provider has such ids (by code) |
| `bridge.on_pitch_view(frames, tables)`, and `bridge.to_actions(tables, frames)` for DFL, with number ids in the frames | each spelling works | `TypeError` that names the adapter, where the tables hold a mark | `to_typed_ids(frames)`. The frames of the bridge go in as they are |
| `tracking.gradientsports.convert_to_frames` | `Int64` player, a category of whole numbers for the team, `int64` game | text; the team is a category of texts | Join with text |
| `snapshot_to_tracking_frames` with number ids | `Int64` and `int64` | text | Join with text |
| The keeper readers of GS, StatsBomb and Sportec | the ids of the file: whole numbers for GS and StatsBomb, text for Sportec | text | Join with text. Nothing for Sportec |
| **The order of rows and of ties** for a caller who sorts or breaks a tie by a number id | 9 before 10 | `"10"` before `"9"` | Set tables side by side by their keys, never by the place of a row |

### 4.2 The seven packages

| Call | 4.167.0 | After | What the caller must do |
|---|---|---|---|
| A function that a caller reaches, with whole-number, `Int64` or nullable `string` ids in a table | works | `TypeError` that names the function, the column and the adapter | `to_typed_ids` one time for each table, at the edge. **A table of the bridge goes in as it is** |
| A single id that a function of the seven packages takes: `home_team_id=`, `attacking_team_id=`, `keeper_ids=`. The `home_team_id` and `goalkeeper_ids` of a converter are not meant: they take each spelling (section 3.2) | each spelling works | a number raises the same `TypeError` | give text |
| `compute_gk_decision_value` with an option set of the caller whose `keeper_id` is a number | works | the same `TypeError` | the adapter on the rows of the option set |
| Two tables that spell one id in two ways | one id | `TypeError`, because one of the two holds no text | the adapter |
| A table whose id column has no id and a number or a time dtype | works | `TypeError` | the adapter |
| `compute_rest_defense`, frames where some rows name no team | an answer for `None` and `nan`, a `TypeError` for `pd.NA` | the answer of `nan` for each mark | nothing |
| `compute_rest_defense`, `compute_territorial_defense`, `compute_positioning_gap`, `ThreatObjective.score` and `arm_a_threat_suppressed`, frames whose `player_id` column mixes the marks of a missing id | another answer than with one mark | the answer of one mark | nothing |
| `join_layer2_confounders` and `arm_a_threat_suppressed`, numeric text in `period_id` or `frame_id` of one table | another answer than with the number, or a `ValueError`. In 4.167.0 none of the nine cases of the sweep gave the answer of the number | the answer of the number | nothing |
| `arm_a_threat_suppressed`, one frame with no game id at all | an error whose text names the mark | the same error, with `nan` in its text | nothing |
| A table with no row whose id columns are numbers, for example `pd.DataFrame({"game_id": []})`, which pandas makes `float64` | works | the `TypeError` of the row above | `pd.DataFrame({"game_id": []}, dtype=object)`, or `to_typed_ids(table)`. A table of the library with its rows filtered out keeps its text columns and goes in as it is |
| An output of the seven packages in which an id column has no value in any row, for example a summary of samples with no game id | the column is `float64`, and the library takes the table back | the column is `object`, and the library takes the table back | nothing. This row is a check of the build. A first form of the trial gave `float64` there, and its own check then refused the table. The released version is not affected |
| A table in which a row label stands two times (form A of point 7 of section 6) | Another answer with no error, by the place of the two rows: `paired_vector_controls` of `gkdv` and of `restdefense`, `impose_rearguard_dose`, `build_restdefense_ghost_frames`, `rest_defense_outfield_deterrent`, `rest_defense_gk_deterrent`, `PressureObjective.score`, and `WeightedSum.score` and `CappedContribution.score` when they hold a `PressureObjective`. For some of these tables `impose_rearguard_dose`, `build_restdefense_ghost_frames` and the two deterrents raise a `ValueError` in its place. Always an error that does not name the cause: `build_ghost_frames`, `impose_defending_keeper_dose`, `compute_positioning_gap`, `optimise_positions` and `SimulatedAnnealing.optimize` | the answer of the table with a label for each row, and the labels of the caller | nothing |
| `build_opportunities(home_team_id=nan)` or `pd.NA` | another answer than with `None` | the answer of `None`: no score | nothing |
| `provenance_to_targets`, the text of its error for a wrong team | it names two causes, one of them the id dtypes | it names one cause: another match | nothing |

**`period_id`, `frame_id` or `action_id` as numeric text, or with a missing value in each spelling:** 1,026 cases, compared by value. 1,017 give the answer of 4.167.0. The 9 others are the row of `join_layer2_confounders` and `arm_a_threat_suppressed` above (measured, with the same counts and the same nine cases on pandas 2.3.3 and 3.1.2).

**No change:** text ids, the text dtype of pandas 3, and a category of text ids. The row order of the outputs stays: these packages order by the text of an id today (by code).

### 4.3 The consumers outside this repository

**The lakehouse,** at its commit 499804d6, with the pin `silly-kicks>=4.133.0,<5` (a search for names; the supervisor checks it there):

| Place | What it calls | What it must do when it takes this release |
|---|---|---|
| `src/ingestion/spadl_conversion.py`, near lines 214, 644, 1067, 1532, 1967, 2408 | the converters of StatsBomb, Wyscout, Sportec, Metrica, SkillCorner and GS, directly | For StatsBomb, Wyscout and GS it casts the ids with `astype("Int64").astype("string")` after the call. That cast works on text of digits, also with a missing id (measured, pandas 2.3.3). It can go |
| The same file, the declared tables near 409, 831, 1314, 1752, 2122, 2694 | `LongType` for ids | **Two of the six tables meet text: StatsBomb (409) and Wyscout (831).** They store `game_id`, `team_id` and `player_id` as the converter gives them. Each needs a decision: a cast before the write keeps the stored type. The other four store a hash of the native id and no player, so they need nothing (by code) |
| `src/analytics/action_context/pipeline.py:190` | `tracking.gradientsports.convert_to_frames`, then its own function that makes text ids | nothing. Its own function can go |
| `sk_frame_adapters.py:253`, `enrich.py:645` | Metrica frames; `snapshot_to_tracking_frames` | nothing: text goes in and comes out |
| `src/ingestion/spadl_conversion.py`, near lines 644 to 690 | `player_id_native` of Wyscout | An event of the player `0` gets a missing value there, and not `"0"`. Two of its models drop both forms already: `int_unified_passes.sql:107` and `int_unified_shots.sql:83` |
| `restdefense_writer.py:112`; `gkdv_writer.py:132, 149, 176, 245, 322`; `tracking_marts_dispatch.py:510, 591`; `gk_decision_writer.py:168-194` | the strict packages | Each table must hold text ids. A table with another form raises an error that names the adapter |

**The owner's corner analysis:** `corners` changes in ten lines, where it takes the tables back from the check (3.6). It takes and gives the same ids as in 4.167.0. The mark of a missing id in an output is `nan`, also where a table came in with `None`.

## 5. The stored tables, the staged store and the models

**No staging and no fit must run again.** The grounds:

| Thing | What changes | Ground |
|---|---|---|
| The staged tables on the Hub | nothing. The stored bytes stay | The staging writes the tables of the bridge. They are equal before and after (section 1), and the reader `_driver_sources.read_dataset_parquet` gives each table to the adapter since 4.167.0 |
| The stage tokens | nothing in the token's own parts | A token digests the code commit, the parameters, the identity of the data set, the tokens before it, and the form of the frames. That form stays `typed-4`, because no frame of the bridge changes (`scripts/_stages.py:406-445`, by code) |
| The model files in the package (19 folders with a hash list) and on the Hub | nothing | A model holds parameters and features. Its features are numbers, and no id is a feature. The input contract digests the declared symbols and parameters, and no id form (by code) |
| A metric record that names games or players | nothing | Only the two corner weights hold such names. Nobody writes them again in this cycle |
| A stored table that a caller made from a converter with number ids | stays as it is | The caller gives it to the adapter one time when it reads it |

**The scripts:** 21 scripts use the seven packages. Each of them takes its tables and its `home_team_id` from the shared loader or from the bridge, and both give text (by code). One script changes by one line in the trial: `scripts/validate_xs_probe.py` tells the type checker that the team is text. Two places need a look in the plan:

- `scripts/_toy_corpora.py:290` and `:1190` cast a made table with the dtypes of `SPADL_COLUMNS`. The cast no longer makes whole numbers. The file that they write holds the numbers of the made table, as before, and the shared reader makes text of them.
- `scripts/regenerate_gs_et_native_gk.py` writes a committed test file through the GS helper for the jersey numbers. The committed file stays. A new run of the script would write text ids into it. A cast in the script keeps the form of the file (2 lines, estimate).

If the owner wants the bytes of the store to hold text for GS event ids too, that is the way that cycle 1 did not take (its section 5, way 1): six gates, one staging of the whole store and one upload. Nothing in this cycle needs it.

## 6. The points of the owner's yes

The first form of each point is the recommended one.

**1. What a converter does with ids that are numbers.**

| Form | Price |
|---|---|
| **A. The gold standard: it takes each spelling, and it always gives text.** A converter stands at the edge, where the file of a provider comes in, and most of those files hold numbers. This is your direction of 12/10: one form at ingestion | Section 3.2 as the trial has it. A caller who reads the actions of StatsBomb, Opta, Wyscout or GS with number ids must change one line for each own table |
| B. It refuses numbers, like the packages behind it | Each caller of a converter must call the adapter first, for the raw events of the provider. The price in the tests and in the lakehouse is not measured; it is higher, because each call then breaks |
| C. It gives back the form that came in | Two forms come out of the converters for good. Then each later package needs the adapter behind each converter |

**2. The player `0` of Wyscout.** The file writes `0` where it names no player (ADR-150). In 70 public matches that is 435 of 90,856 actions (ADR-150). This repository holds no Wyscout match, so the tests use made events.

| Form | Price |
|---|---|
| **A. The gold standard: the converter gives a missing player.** The cause is repaired at one place. The bridge does the same today, by a line that then goes | 2 lines in the converter and 1 line for two unknown touches in a row (measured). 435 actions of those matches change for a direct caller of the converter: they lose the player 0 |
| B. The player is the text `"0"` | 0 lines. Each function that groups by the player then has one more player for each match. Measured on a made match: `add_pre_shot_gk_context` names `"0"` as the goalkeeper and changes three columns. By code, also `territory`, the win probability and one feature of `vaep` read it as a player |

**3. The release.**

| Form | Price |
|---|---|
| **A. The gold standard: a minor release with `feat!` and a notice of each changed behaviour, as you chose for cycle 1.** | One gate for the tag. **It is the first release of these cycles that reaches the lakehouse:** two of its tables, StatsBomb and Wyscout, declare whole numbers where a converter then gives text. Its lock file holds the version, so it changes on the day that it takes the release, and not before |
| B. 5.0.0 now | The pin `<5` of the lakehouse keeps each later release out until it changes. Four more breaking cycles follow |
| C. No release before cycle 6 | One break for a caller, at one time. Four merges stand on `main` with no release |

**4. How a strict package treats the marks of a missing id.** The class of defect came back, so it is a question of the design and not of one more repair.

| Form | Price |
|---|---|
| **A. The gold standard: the check gives the tables back with one mark and with numbers, and the function works on those.** One place holds the rule, and two tests guard it. One is red for a function that a caller reaches and that does not call the check. The other is red for a call that drops the tables | 40 lines in `typed_ids.py`, ten of them for the types of the call, and one name on the left of each call (measured). Each table with `None` or `pd.NA` for a missing id is copied at one column. The mark in an output is then `nan` in more places. ADR-155 says already that the mark in an output is no promise. It rejected one mark for the whole format. Form A is no such rule: a caller may still give each of the three marks |
| B. Place by place, as cycle 1 did it | Eleven places here, each with its own line and its own test. Each later cycle finds its own places again |

**5. The sizes that stop the build** (section 11). A build that passes one of them stops, and a question goes to you.

**6. The warning of pandas at the first example of the README.** `link_actions_to_frames` joins a part with no value in one column to parts that have text there. pandas 2.3.3 warns that its rule for the dtype will change. pandas 3 does not warn.

| Form | Price |
|---|---|
| **A. The gold standard: the repair is in this cycle.** This cycle makes the example that shows the warning, so a user of it sees none | One line in the place of one line in `tracking/utils.py`, and one line in the test of the README. The test is red without the repair (measured). The links and their report are the same in values and dtypes: on the match of the example, and in 36 made cases on each pandas (measured, `warn_probe.py` and `warn_edges.py`) |
| B. The repair goes to cycle 6, which changes that file anyway | The two lines go out of the trial. The first example prints one warning on pandas 2 until then. No value is wrong |

**7. A table in which a row label stands two times.** A plain `pd.concat` of two matches makes such a table. In 4.167.0 fourteen functions then go wrong. Nine of them give another answer with no error, by the place of the two rows. Five always raise an error that does not name the cause (4.2 has the names; measured, the same list on both pandas). A script made the list (`p_reach.py`). Twelve of the fourteen are functions that a caller reaches. The other two are probes that tests alone call, `impose_rearguard_dose` and `paired_vector_controls` of `restdefense`, and the place that takes a row by its label stands in their own module. Three more probes that tests alone call are not in the number: `optimizer_stability_verdict`, `horizon_sensitivity` and `averaging_artifact_demo` of `positioning/_probe.py`. They stop with an error in 4.167.0 only because they call `optimise_positions` or `compute_positioning_gap`, and the repair of those two gives them the right answer (`p_three_probes.py`). **The defect is older than this cycle, and no script of this repository and no named place of the lakehouse gives such a table** (by code: each one joins with new labels). So it can hit only a caller who joins tables by hand. The work on the plan found it, in three packages that this cycle changes.

| Form | Price |
|---|---|
| **A. The gold standard: the right answer, and the labels of the caller stay.** The functions take a row by its place. One test gives doubled labels to each call of a strict package that the gates can make, and to twelve more calls. It is red for each of the fourteen without the repair, and it is red if a function loses the labels of the caller. It takes its list from the guard of section 7, so a new function is red until it has a call or was read. A package that becomes strict later gets the test with it | 27 lines in and 18 out in six files of the library (+9) and 143 lines in one new test file (measured). These lines stand beside the limits of point 5. They count only after your yes |
| B. The check refuses such a table and names the repair: `reset_index(drop=True)` | Measured on a copy: 4 lines in `typed_ids.py` and 3 in the test of the check, in the place of all lines of form A. The error reads `<function>: a row label stands two times. Give table.reset_index(drop=True).` **It takes back a promise of 4.167.0:** four released tests of `corners` are red with it, and two of them ask for such labels by name. The changed test files of `gkdv`, `positioning` and `restdefense` stay green (2.3.3; a file that section 13 names as not run did not run here either). No function of the library gives such a table to a strict package (by code), so it stops callers alone. It stops 71 of the 80 measured tables that are right in 4.167.0 (`p_formb_stop.py`). `paired_vector_controls` of `restdefense`, which tests alone call, has no check, so it still gives another answer. The spec needs one more round |
| C. No change in this cycle | The lines of form A go out of the trial. The fourteen functions stay as they are, and nine of them give no error |

**One more thing needs your word, and it is no form to choose:** one rule of `AGENTS.md` leaves the list of rules that no session may drop by itself (section 11). Your yes to this spec holds it, and the first question says so.

## 7. The id gate

The gate has the rule for a strict package since cycle 1. This cycle adds its seven packages to `STRICT_PACKAGES`, and the inputs of the gate give them text ids. `bridge.on_pitch_view` calls the check too (3.3), but the bridge is no strict package. So the function stands on a new list of its own, `STRICT_FUNCTIONS`, and the gate asks the same of it.

**Measured with the gate's own runner on the trial (pandas 2.3.3).** The gate can call 10 functions of the seven packages in a short time, and `on_pitch_view`. Each of the 11 refuses each case that it must refuse: 62 of 62. The one slow function, `compute_positioning_gap`, runs in the CI alone.

| List | Rows of the seven packages | Change |
|---|---:|---|
| `still_red.txt` | 11 | They go. The ceiling goes from 58 to 47 |
| `not_yet_exercised.txt` | 33 | They stay: the gate has no input builder for them |
| `missing_value_not_called.txt`, `missing_value_line_b.txt`, `missing_value_other_rows.txt` | 36, 14, 5 | They stay. They speak of a missing period, time or position |

**The gate's own proof changes with the check.** `test_the_gate_sees_a_strict_function_that_lost_its_check` takes the check out of a strict function and asks that the gate is red. Its stand-in for the check gives nothing back. That was right in cycle 1, where a function kept its own tables. In the form of point 4 a function then gets no table and stops, and the proof is red for 16 of 16 functions (measured). The stand-in now gives the tables back and refuses nothing. It stands in for the check in each strict module, because `compute_team_coordination` has its check in the function that it calls. After: 0 of 16 are red, on both pandas. `on_pitch_view` is the function after them, and its proof is green on both pandas too.

**The gate of the single ids** (`tests/invariants/test_public_id_scalar_registry.py`) asks today that each function with a single id answers for `5` and for `"5"`. For a function of a strict package it asks after that the text has an answer and that the number is refused. `build_opportunities` is the one such function on its list.

**What holds the check where the gate cannot run a function.** Two new tests, and the trial has both:

- **Each function that a caller reaches calls the check.** The test takes the public functions from the population of the gate. It takes the private ones from the list of the private names that scripts import. A guard of the repository holds that list exact already. The source of a function must call the check, or the function stands on a written list with a ground. A function in neither is red. The two sources give 72 functions that the test reads, `on_pitch_view` among them, and four records with no code of their own, which it leaves out. Twenty-four stand on the list: fifteen read no id, six give the table to a function that checks it, and three are protocols with no code.
- **The same 72 functions feed the test of the row labels** (point 7 of section 6). 27 of them have a call there with doubled labels, and so have two probes that tests alone call. The other 45 stand on a list of functions that were read, and no row is taken by its label there: 18 read no id or have no code, and 27 ran with doubled labels too (section 13). The list is exact in both directions. A new function gets its case by itself and is red until it has a call or was read. A function on the list that goes, or that gets a call, is red too.
- **No call of the check drops the tables that come back.** The test reads each call in the library. A call with a table whose result goes nowhere is red. In 4.167.0 each of the eleven calls of `corners` has that form. It does not see a function that gives the result another name and then reads the old table. The sweeps of 9.2 see that at each function that they call.

**The two spelling gates** each pin a count of cases.

- `test_missing_value_gate.py` keeps its count: 946 cases, and 14 entries with none.
- In `test_key_spelling_gate.py` a case is a key column of numbers, which the gate writes in four spellings. The count goes from 659 to 640, and the entries with no case go from 15 to 17 (measured on both trees). All 19 cases are the column `game_id`:

| Functions | Cases that go | What holds the point after |
|---|---:|---|
| 12 functions of the seven packages. They refuse a number now | 17 | the id gate asks for the refusal, and the guard above asks for the call of the check |
| `validate_spadl` and `validate_atomic_spadl`. They still take each spelling, but the schema says text, so their input has text | 2 | `test_a_declared_warning_follows_the_dtype`, for both functions on both pandas: with each of the four spellings of `game_id` the values are those of the plain call |

- **The count also hid a loss, and it is repaired.** The gates made their atomic table with `convert_to_atomic`, which gives text now, so the number ids left the gate for 23 more cases (22 of atomic functions, one of `reflect_columns`) with no red but the count. All 23 functions still take each spelling. Their inputs hold number ids again, and the 23 cases are back. After the repair the dtype of each id column of each input was compared on both trees: outside the strict functions it differs for the two validators alone (`p_dtypes.py`).
- **What shows such a loss the next time: a new test.** A count says that cases went, and not which. `test_each_tolerant_function_reads_a_number_id_in_each_table` takes each function that still takes each spelling. A table of it that names a game, a team or a player must have a number in at least one such column. Seven functions have a table with text alone. They stand on a list in the test, each with its ground. Two are the validators. Five are older than this cycle: `bridge.to_actions`, `bridge.to_visible_area`, the converters of SkillCorner and Sportec, and `use_tackle_winner_as_actor`. The list can only get shorter: a function on it that reads a number is red too. With the inputs of round 4 the test is red and names the 23 functions (measured).
- A cycle that sets a new count also compares the cases by function on both trees (`p_case_move.py`), as this section does. Cycles 3 to 6 change more inputs, so the test and the compare hold for them too.

The whole files are slow (844 s and 661 s on CI), so the cases of the changed functions ran here by name, and the full CI runs the files whole (section 13).

## 8. The other work on the same files

**The cycle for the doubled code** (the first builder). Eleven files are in both cycles (a script takes them from the lists of both changes, 09:11 UTC on 2026-12-31). Three of them have a conflict, and eight join by themselves (a join of the three trees in a scratch folder, `join_all.sh`):

| File | This cycle | The other cycle |
|---|---|---|
| `silly_kicks/corners/_encode.py` | the tables come back from the check | `compute_corner_run_encoding` gives the frames to the check too, and one more helper. **A conflict in one line: the join gives both tables to the check and takes both back** |
| `silly_kicks/corners/_identify.py` | the tables come back from the check | one more argument in another line |
| `silly_kicks/corners/_routines.py` | two lines where the tables come back | the functions that read and write the model file |
| `tests/id_gate/_inputs.py` | text ids for the strict packages | input builders for its new functions |
| `tests/id_gate/test_id_gate.py` | the ceiling of `still_red.txt`; the stand-in for the check gives the tables back (section 7) | the ceiling of `not_yet_exercised.txt`; its stand-in is put into each strict module too, and it gives nothing back. **A conflict: the join takes the stand-in of this cycle** |
| `tests/id_gate/test_key_spelling_gate.py` | the two counts of its cases; the list `TEXT_ALONE` and its test | the same two counts. **A conflict in one line: the join counts the cases again, because neither number is the one of both changes** |
| `tests/id_gate/test_missing_value_gate.py` | text ids in the calls of strict packages | its new functions |
| `tests/invariants/link_population_registry.py` | text ids in two calls | names of functions that it moves |
| `tests/invariants/test_action_with_no_time.py` | text ids for the functions of strict packages | two new names in one list |
| `tests/test_scale_guards.py` | text ids in five places | one test of `corners`, in other lines |
| `SECURITY.md` | the paragraph on SkillCorner | the paragraph on `load_xt` goes out |

- The version, the change log and some docs are shared too.
- That cycle adds three public functions to `corners`: `prepare_corner_routine_training_data`, `corner_places_and_runs` and `corner_term_matrix`. **The first builder brings them under ADR-155 in its own cycle** (a ruling of the supervisor).
- The form where a function takes its tables back from the check comes with this cycle. So the cycle that merges second gives those three calls that form. The second test of section 7 is red until it does.
- The cycle that merges second runs the script again, reads the join of each shared file, makes those with a conflict by hand, and keeps both changes.
- The two builds can stand side by side. The second merge takes the first one in, and its full CI runs again on that tree.

**The newer `uv.lock`** is on `main` since 2026-12-30 (cceb5d94). It is the one file of that commit. The branch starts there.

## 9. The tests and the proof

1. **Tests first, and each is seen to fail.** The new tests are:
   - each of seven converters with a missing player and a missing team, in one event and in all of them, for five marks: `None`, `nan`, `pd.NA`, `NaT` and a `Decimal` NaN. One answer for the five, on both pandas;
   - two touches of Wyscout in a row: one player, two players, no player two times, a player and no player;
   - each converter with each id column as a category gives the same actions;
   - each function that a caller reaches calls the check, and no call drops its tables (section 7);
   - `join_layer2_confounders`, the two arms of `restdefense`, `merge_rest_defense` and `compute_gk_decision_value` refuse a number;
   - a frame row with no frame number is the frame of no link;
   - each name with `_id` in a strict package is read by the rule or stands on the list;
   - the check gives the tables back with one mark and with numbers, and it does not change the caller's table;
   - `row_keys`, the list in the check, and a number in a column of each ending of the rule;
   - a row label that stands two times moves no id in the adapter and in the check, and names no other row in a call of a strict package. The labels of the caller stay in an output, and in what an objective and a constraint of the caller get (form A of point 7);
   - each function that still takes each spelling reads a number id in the gates (section 7);
   - ids that come from a stored table as text of `pyarrow` give the same actions, in each of the seven converters;
   - the keepers of Sportec and Metrica in each spelling, and an event with no player, for the five marks;
   - a foul and its card in Sportec and in Metrica, and a free kick and its shot in Metrica: one player in two spellings, and no player;
   - `to_typed_id` gives `None` for each of the five marks;
   - the gate's own proof, and a strict function on the list of the gate of the single ids (section 7);
   - each Python example of `README.md` runs from its first line (3.8);
   - the tables that `restdefense`, `positioning`, `gk_decision` and `territorial_defense` give go back into the check, also with no id in a column and with no row.
2. **The marks of a missing id in the seven packages.** The sweep puts `None`, `nan`, `pd.NA` and a mix of the three into each id column of each table of the seven packages, in a third of the rows and in all of them, and into twelve single ids: 208 inputs, 832 cases. **4.167.0 gives one answer for the marks at 202 inputs, the trial at 207.** The one that is left is an error whose text names the mark. 817 of the 832 cases give the answer of 4.167.0, and the 15 others are the rows of 4.2 (measured, with the same counts on pandas 2.3.3 and 3.1.2). `NaT` and a `Decimal` NaN are refused by the check in a strict package, as in cycle 1.

   **A second sweep reads what the first does not** (measured by value, so a number and its text are one value). It adds 21 calls: the optional tables (`links`, `carrier`, the scored keys), the private functions that scripts reach, the functions on result tables, and the objectives.
   - The marks in each text id column of those calls: 613 cases at 148 inputs. **4.167.0 gives one answer for the marks at 143 inputs, the trial at 148.** 606 cases give the answer of 4.167.0, and the 7 others are rows of 4.2.
   - `period_id`, `frame_id` and `action_id` of each table of all 42 calls in eight forms, six of them with a missing value: 1,026 cases. 1,017 give the answer of 4.167.0. The 9 others are numeric text, and now they give the answer of the number.
   - One id column of one table as whole numbers, for each call: 169 cases, and the check refuses each of them.
   - A table with no row, and actions of which none is of interest, for each call: 76 cases. 75 give the answer of 4.167.0: the same table, or the same error. The one that is left is the text of an error of `provenance_to_targets`.
   - **The way out.** Each table that a call returns goes back into the check, for the plain input, for the empty ones and for an id column with no value: 291 cases on each pandas. 58 raise an error (the sweeps above compare the errors), and the others gave 264 tables back. The check refuses none of the 264. Before the repair of round 2 it refused 13, from seven calls.

   The build runs both sweeps again.
3. **The tests that go.** The tests that ask for the old tolerance go, because the answer is now a refusal, and the gate holds that. In the trial 31 test functions go and 43 come (measured), three of them for point 7. Two files go whole: `tests/positioning/test_id_dtype.py` and `tests/restdefense/test_id_dtype_invariance.py`. The plan names each of the 31 with the test or the gate that holds its point after.
4. **A negative assertion with a number id passes for no reason once the ids are text** (`assert 20 not in eligible`). The trial found such lines, and each got a text id. The plan names a search for them.
5. **The proof on the committed matches** runs again on the branch, on both pandas: the bridge, the direct converters and the seven packages, against 4.167.0. Bar: 0 tables differ, but for the rows of section 4.
6. **The standing sample.** One count on real matches: the bridge and the seven packages under 4.167.0 and under the branch, on the 47 matches with tracking and the 10 stored StatsBomb matches. Bars: 0 refusals for a table of the bridge, and 0 different values. One more number of the same run, with no bar: the tracking frames in which two outfield players of one team have no id (risk 6), and by provider the player rows that have a team and a place and no id. For such a row `tracking/_player_influence.py:183-187` gives a threat of 0.0 and no missing value. That code belongs to cycle 4. It runs on the DGX. The command, the matches and the time of a first match go to the supervisor before the run. No run over the whole corpus.
7. **No fit** (section 5).

**Local runs name the changed and the new test files alone, on pandas 2 and on pandas 3, each run below 10 minutes.** Of the three slow files of `tests/id_gate` that change, the cases of the changed functions run here by name, on pandas 2.3.3, one run at a time, and all of them together in less than 40 minutes. `compute_positioning_gap` and the whole files do not run on this PC, and no other file that takes more than one minute in the last times file does. The full CI runs them.

## 10. The order, and the gates of the owner

| Step | Act | Gate |
|---|---|---|
| 1 | Reviews of this spec by A, B and the supervisor | **Gate: the spec, with the forms of section 6. The yes also covers the one count of 9.6: on the DGX, the 47 and the 10 matches, one run, with its copy of the tree. No download, no call to the Hub or to pining, and aggregates alone leave the machine** |
| 2 | The plan, and its reviews | |
| 3 | The branch off `main`. The build, tests first | |
| 4 | The proof (9.5) and the count (9.6) | its gate is in step 1 |
| 5 | The guards of the repository, once, by path. Lint and types | |
| 6 | Reviews of the build by A, B and the supervisor | |
| 7 | **`/final-review` with its five audits on the change, and `/c4`, each with a written record. This comes before the last full CI run,** so a word that it changes costs no further run | |
| 8 | The first full CI on a throwaway draft. **Its times make `.test_durations` new** | **Gate: commit, push and draft** |
| 9 | The full CI of the last tree, if a file changed after step 8. The new times file is such a change | **The same gate names this second run** |
| 10 | The commit of the tree that the CI ran on. The question names the lines by group | **Gate: commit** |
| 11 | The push and the pull request | **Gate: push and pull request** |
| 12 | The merge, when the CI is green | **Gate: merge** |
| 13 | The tag, and with it the release on PyPI | **Gate: tag** |

The commit never holds a tree that had no full CI run. An answer is used up by its act. A red in step 4, 5, 7, 8 or 9 stops the line, and the supervisor hears it first.

**One commit.** No record of data needs a second one.

## 11. The size

**Measured on the trial, against dd206275.** The estimates are named.

| Group | Files | In | Out | Net |
|---|---:|---:|---:|---:|
| Library: `bridge.py` | 1 | 39 | 112 | -73 |
| Library: `corners` | 6 | 10 | 10 | +0 |
| Library: `typed_ids.py` | 1 | 104 | 14 | +90 |
| Library: one line of `tracking/utils.py` (3.8) | 1 | 1 | 1 | +0 |
| Library: the action converters, two schemas | 15 | 124 | 187 | -63 |
| Library: the frame converters, the snapshot, the frame schema | 4 | 35 | 95 | -60 |
| Library: the readers of `providers/` | 7 | 129 | 161 | -32 |
| Library: the seven packages | 36 | 378 | 634 | -256 |
| **Library, sum (measured)** | **71** | **820** | **1214** | **-394** |
| Tests: the id gate | 6 | 63 | 27 | +36 |
| Tests: the others | 113 | 1302 | 1222 | +80 |
| **Tests, sum (measured)** | **119** | **1365** | **1249** | **+116** |
| **Scripts (measured)** | **1** | **1** | **1** | **+0** |
| Library: `_version.py` (estimate) | 1 | 1 | 1 | +0 |
| Scripts: the cast of section 5 (estimate) | 1 | 3 | 1 | +2 |
| Docs: `README.md`, `SECURITY.md` (measured) | 2 | 51 | 24 | +27 |
| Docs: the others, without this spec and its plan (estimate) | 21 | 110 | 45 | +65 |
| This spec and its plan (estimate) | 2 | 1100 | 0 | +1100 |

**The limits are net, by group. Above one of them the build stops.**

| Group | The sum above | The build stops above |
|---|---:|---:|
| Library | -394 | -355 |
| Tests | +116 | +120 |
| Scripts | +2 | +10 |
| Docs, without this spec and its plan | +92 | +140 |
| This spec and its plan | +1,100 | +1,300 |

A limit of -355 says: at the end the library is at least 355 lines shorter than at dd206275.

**Why the limits moved.** Round 1 had -380 for the library and -130 for the tests. The reviews asked for more checks, and no check was cut for a limit.

- The library has 23 lines more than in round 1. 20 are the check at the private functions that scripts import. 6 are the missing number id, the two names and the marks of a single id in `typed_ids.py`. 7 are in the converters: Opta and the categories of GS (3), the players that Sportec and Metrica compare (1) and the type hints (3). 3 are in the two readers of Sportec. 1 is the view of the bridge. 14 lines went: a function that chose the dtype of an empty table has no use when an id is always text, and that is more than the rule for the output tables takes.
- The tests have 322 lines more than in round 1. 178 came in round 2: 21 for the examples of the README, 35 for the two new guards and the missing number ids, 27 for the refusals of the private functions, 47 for the output tables, 34 for the keepers of Sportec and Metrica, 18 for Opta, the categories and the marks, 7 for the keeper of an option set, and 1 for a call of the adapter. 12 lines went with skips that had no ground.
- 77 came in round 3: 15 for the players that Sportec and Metrica compare, 6 for the marks of a single id, 6 for the gate's own proof, 7 for the gate of the single ids, 18 for the keeper reader of Sportec, and 25 for text ids in 25 files, most of which did not change before.
- 1 came in round 4: the test of the README takes a `FutureWarning` as an error (3.8). The repair in `tracking/utils.py` is one line in the place of one line.
- 51 came in round 5, and none in the library. The work on the plan found five points in round 4. 24 of the lines are the new test of the gates (section 7), half of them the list with its grounds. 3 are the text ids of `pyarrow` in the seven converters:
  - `on_pitch_view` was red in the id gate, because the gate did not know it as strict (section 7);
  - `row_keys` was a public name with no use for a caller, and no test named it for each mark of a missing id (3.7);
  - the inputs of two gates had lost number ids (section 7);
  - the new test of the README reads a file of the repository, so it needs the marker of a guard (section 13);
  - one rule of `AGENTS.md` leaves its list, and that needs your word (below).
- 15 came in round 6, and none in the library. The work on the plan set each row of section 4 beside a test that names it, and two rows had none: the player `0` of Wyscout (8 lines) and a home team that is missing with another mark than `None` (3 lines). 4 are the list of the functions that two tests share (section 7).
- **The lines of point 7 are not in the table and not in the sums.** They are 27 lines in and 18 out in six files of the library (+9) and 143 lines in one new test file (measured). With form A the library is -385 and the tests are +259. The library stays below its limit. For the tests the limit is then +263: the +120 and the lines of point 7.
- The docs have 27 lines more for the two points of the full audit (3.8), and 5 for more files that name the old dtype.

**The real size of cycle 1** (31 test files against 24 in its cut) says how good an estimate of the test files is. Here the count is measured: 119 files under `tests/` changed or are new in the trial, without the one of point 7, and two of them go whole. Section 13 says which of the other test files ran, so the row with an estimate of ten more files is gone.

**The docs of this cycle:** ADR-155 (the five cycles, the three new endings, a row by its place and not by its label (point 7), the helper `row_keys`, the edge rule for a converter, the tables that the check gives back, the rule for a table that a function builds from rows (3.6), and the table of the marks, which now speaks of single ids alone); one line each in ADR-027 (its first decision is the dtype that this cycle turns round), ADR-058, ADR-106, ADR-146 and ADR-150; `AGENTS.md` (the bullet of the ids, and the bullet that says "NULLABLE (`Int64`)"; the file stays below its ceiling); `TODO.md` (the release block, and the row "Id cycles 2 to 9", which becomes "Id cycles 3 to 6"); `id-compat.md`, `providers.md`, `tracking-features.md`, `ingest.md`, `rest-defense.md`, `gk-metrics.md`; the three how-to files that name "a strict package (`corners`)"; `PRIVATE_CONSUMERS.md`; `CHANGELOG.md`; `README.md` and `SECURITY.md` (3.8). The helper `_holds_text` of `keeper_identity` goes with cycle 6, and the row says so.

**One rule leaves a list that is under your word.** `tests/fixtures/agents_md_invariant_inventory.json` names each rule of `AGENTS.md` that no session may drop by itself. This cycle turns one of them round: "the ids of tracking frames are nullable whole numbers". After it the ids of a frame are text, so no cast of a game, a team or a player id to whole numbers is left, and the error that the rule warns of cannot come. `tests/tracking/test_snapshot_id_dtype_across_pandas.py::test_an_id_is_text_on_each_pandas` holds the new rule. `AGENTS.md` states it in the place of the old one. The entry gets its mark `dropped_with_owner_approval` only after your yes to this spec.

**The times file.** The new tests change the share of known times in their directories. The plan counts it, and step 8 makes the file new.

## 12. Risks

1. **A caller of a converter with number ids gets no error, but a join that finds nothing.** `actions["team_id"] == 772` is false for each row when the ids are text. The strict packages raise an error, but a converter cannot. The change log says this first, and the notice in the release names the four converters. It also names `on_pitch_view`, because the bridge is no strict package.
2. **The lakehouse writes ids as whole numbers** (4.3). It must decide for each table before it takes the release.
3. **Two logics run side by side until cycle 6.** The strict packages call tolerant places. They read text rightly (measured on 97 tables).
4. **A single id of a caller has no table, so form A of point 4 does not cover it** (`home_team_id=pd.NA`). A compare of two single ids must still read a missing one first. The sweep of 9.2 has twelve such parameters. It runs again in the build.
5. **The check costs more on a whole match,** because it now looks for the marks too: 181 to 204 ms on 3.2 million rows and 0.14 to 0.16 ms on one frame. In 4.167.0 it takes 43 to 65 ms and 0.04 to 0.05 ms (measured two times on one quiet PC, in round 2 and in round 3, pandas 2.3.3). A public function calls it one time for its tables.
6. **An older defect stays, and this cycle does not touch it.** `tracking/_cover_shadows.py:834-840` keys the threat of a receiver by its id. Two receivers with no id are then one key, and the threat of one of them is lost. On a made scene the sum is 100.48, and with two keys it is 150.72. The answer stays as in 4.167.0. The frames of StatsBomb 360 are safe: the bridge gives each player of a frame an id of its own (by code). **How many tracking frames have two such players is not counted yet.** The count of 9.6 gives the number. The code belongs to cycle 4. The finding is on the supervisor's list of older findings for you.

## 13. What ran, and what is not measured

**Each changed or new test file, with its last run on each pandas.** A script made this table from all output files of the trial, so no line of a run is left unread. It has 105 changed files, and one row for the files that do not change. On pandas 2.3.3 11,563 tests passed and 5 failed, with 0 errors. On pandas 3.1.2 9,052 passed and 0 failed, with 0 errors. The five failed ones are red with 4.167.0 too (below).

| Test file, in `tests/` | 2.3.3: end of the run, UTC | passed / failed / errors / skipped | 3.1.2: end of the run, UTC | passed / failed / errors / skipped |
|---|---|---|---|---|
| `atomic/test_atomic_labels.py` | 04:08 | 8 / 0 / 0 / 0 | 04:34 | 8 / 0 / 0 / 0 |
| `atomic/test_atomic_spadl.py` | 04:08 | 45 / 0 / 0 / 0 | 04:34 | 45 / 0 / 0 / 0 |
| `causal/test_builder_surface.py` | 04:08 | 6 / 0 / 0 / 0 | 04:34 | 6 / 0 / 0 / 0 |
| `causal/test_causal_e2e.py` | not run |  | not run |  |
| `causal/test_confounders.py` | 04:08 | 18 / 0 / 0 / 0 | 04:34 | 18 / 0 / 0 / 0 |
| `causal/test_confounders_perf.py` | 04:08 | 2 / 0 / 0 / 0 | 04:34 | 2 / 0 / 0 / 0 |
| `causal/test_covariate_treatment.py` | 04:08 | 12 / 0 / 0 / 0 | 04:34 | 12 / 0 / 0 / 0 |
| `causal/test_opportunities.py` | 08:06 | 33 / 0 / 0 / 0 | 08:06 | 33 / 0 / 0 / 0 |
| `causal/test_opportunities_perf.py` | not run |  | not run |  |
| `coordination/test_compute.py` | 04:08 | 72 / 0 / 0 / 0 | 04:34 | 72 / 0 / 0 / 0 |
| `coordination/test_detection_gate.py` | 04:23 | 19 / 0 / 0 / 0 | 04:54 | 19 / 0 / 0 / 0 |
| `coordination/test_id_dtype_invariance.py` | 04:08 | 1 / 0 / 0 / 0 | 04:34 | 1 / 0 / 0 / 0 |
| `coordination/test_orientation_invariance.py` | 04:08 | 3 / 0 / 0 / 0 | 04:34 | 3 / 0 / 0 / 0 |
| `coordination/test_series.py` | 04:08 | 11 / 0 / 0 / 0 | 04:34 | 11 / 0 / 0 / 0 |
| `coordination/test_signals.py` | 04:08 | 49 / 0 / 0 / 0 | 04:34 | 49 / 0 / 0 / 0 |
| `coordination/test_surrogate_contributing_segments.py` | 04:08 | 20 / 0 / 0 / 0 | 04:34 | 20 / 0 / 0 / 0 |
| `coordination/test_windows.py` | 04:08 | 72 / 0 / 0 / 1 | 04:34 | 72 / 0 / 0 / 1 |
| `gk_decision/test_compute.py` | 04:08 | 13 / 0 / 0 / 0 | 04:35 | 13 / 0 / 0 / 0 |
| `gk_decision/test_optionset.py` | 04:08 | 1 / 0 / 0 / 0 | 04:35 | 1 / 0 / 0 / 0 |
| `gk_decision/test_reconstruct.py` | 04:08 | 21 / 0 / 0 / 0 | 04:35 | 21 / 0 / 0 / 0 |
| `gk_decision/test_reconstruct_goal_map.py` | 04:08 | 2 / 0 / 0 / 0 | 04:35 | 2 / 0 / 0 / 0 |
| `gk_decision/test_reconstruct_sb360_e2e.py` | 04:08 | 1 / 0 / 0 / 0 | 04:35 | 1 / 0 / 0 / 0 |
| `gk_decision/test_report_conservation_reconstruct.py` | 04:08 | 4 / 0 / 0 / 0 | 04:35 | 4 / 0 / 0 / 0 |
| `gkdv/test_arms.py` | 07:27 | 16 / 0 / 0 / 0 | 07:30 | 16 / 0 / 0 / 0 |
| `gkdv/test_arms_batch.py` | 07:27 | 15 / 0 / 0 / 0 | 07:30 | 15 / 0 / 0 / 0 |
| `gkdv/test_engine.py` | 07:27 | 31 / 0 / 0 / 0 | 07:30 | 31 / 0 / 0 / 0 |
| `gkdv/test_engine_framecoords.py` | 07:27 | 1 / 0 / 0 / 0 | 07:30 | 1 / 0 / 0 / 0 |
| `gkdv/test_engine_goal_map_injection.py` | 07:27 | 2 / 0 / 0 / 0 | 07:30 | 2 / 0 / 0 / 0 |
| `gkdv/test_engine_scored_frame_keys.py` | 07:27 | 14 / 0 / 0 / 0 | 07:30 | 14 / 0 / 0 / 0 |
| `gkdv/test_metric.py` | 07:27 | 9 / 0 / 0 / 0 | 07:30 | 9 / 0 / 0 / 0 |
| `gkdv/test_missing_position_sites.py` | 07:27 | 16 / 0 / 0 / 0 | 07:30 | 16 / 0 / 0 / 0 |
| `gkdv/test_probe_dose.py` | 07:27 | 6 / 0 / 0 / 0 | 07:30 | 6 / 0 / 0 / 0 |
| `gkdv/test_probe_layer1.py` | 07:27 | 5 / 0 / 0 / 0 | 07:30 | 5 / 0 / 0 / 0 |
| `gkdv/test_provenance_to_targets.py` | 07:27 | 15 / 0 / 0 / 0 | 07:30 | 15 / 0 / 0 / 0 |
| `gkdv/test_xs_probe_wiring.py` | 07:27 | 3 / 0 / 0 / 0 | 07:30 | 3 / 0 / 0 / 0 |
| `id_gate/test_id_gate.py` | named cases, below |  | named cases, below |  |
| `id_gate/test_key_spelling_gate.py` | named cases, below |  | named cases, below |  |
| `id_gate/test_missing_value_gate.py` | 01:09 (an earlier form) | 122 / 0 / 0 / 0 | 02:51 (an earlier form) | 122 / 0 / 0 / 0 |
| `id_gate/test_row_labels.py` | 09:02 | 32 / 0 / 0 / 0 | 09:06 | 32 / 0 / 0 / 0 |
| `invariants/test_action_with_no_time.py` | 04:28 | 220 / 0 / 0 / 0 | 05:00 | 220 / 0 / 0 / 0 |
| `invariants/test_public_id_scalar_registry.py` | 04:29 | 69 / 0 / 0 / 0 | 05:00 | 69 / 0 / 0 / 0 |
| `positioning/test_compute.py` | 09:07 | 23 / 0 / 0 / 0 | 09:09 | 23 / 0 / 0 / 0 |
| `positioning/test_constraints.py` | 09:07 | 4 / 0 / 0 / 0 | 09:09 | 4 / 0 / 0 / 0 |
| `positioning/test_objectives.py` | 09:07 | 12 / 0 / 0 / 0 | 09:09 | 12 / 0 / 0 / 0 |
| `positioning/test_positioning_perf_budget.py` | not run |  | not run |  |
| `positioning/test_probe.py` | not run |  | not run |  |
| `providers/gradientsports/test_appearances.py` | 04:14 | 8 / 0 / 0 / 0 | 04:43 | 8 / 0 / 0 / 0 |
| `providers/skillcorner/test_gi_parse.py` | 04:14 | 2 / 0 / 0 / 0 | 04:43 | 2 / 0 / 0 / 0 |
| `providers/sportec/test_appearances.py` | 05:13 | 6 / 0 / 0 / 0 | 05:13 | 6 / 0 / 0 / 0 |
| `providers/statsbomb/test_appearances.py` | 04:14 | 8 / 0 / 0 / 0 | 04:43 | 8 / 0 / 0 / 0 |
| `regressions/extratime/test_rt_no_regress.py` | 04:22 | 3 / 0 / 0 / 0 | 04:53 | 3 / 0 / 0 / 0 |
| `restdefense/test_arms.py` | 07:29 | 19 / 0 / 0 / 0 | 07:33 | 19 / 0 / 0 / 0 |
| `restdefense/test_compute.py` | 07:29 | 19 / 0 / 0 / 0 | 07:33 | 19 / 0 / 0 / 0 |
| `restdefense/test_counterfactual.py` | 07:29 | 25 / 0 / 0 / 0 | 07:33 | 25 / 0 / 0 / 0 |
| `restdefense/test_counterfactual_goal_map.py` | 07:29 | 4 / 0 / 0 / 0 | 07:33 | 4 / 0 / 0 / 0 |
| `restdefense/test_counting.py` | 07:29 | 11 / 0 / 0 / 0 | 07:33 | 11 / 0 / 0 / 0 |
| `restdefense/test_danger.py` | 07:29 | 8 / 0 / 0 / 0 | 07:33 | 8 / 0 / 0 / 0 |
| `restdefense/test_danger_batch_parity.py` | 07:29 | 5 / 0 / 0 / 0 | 07:33 | 5 / 0 / 0 / 0 |
| `restdefense/test_fixtures_layer2.py` | 07:29 | 3 / 0 / 0 / 0 | 07:33 | 3 / 0 / 0 / 0 |
| `restdefense/test_non_vacuity.py` | 07:29 | 2 / 0 / 0 / 0 | 07:33 | 2 / 0 / 0 / 0 |
| `restdefense/test_orientation.py` | 07:29 | 2 / 0 / 0 / 0 | 07:33 | 2 / 0 / 0 / 0 |
| `restdefense/test_probe.py` | 07:29 | 14 / 0 / 0 / 0 | 07:33 | 14 / 0 / 0 / 0 |
| `restdefense/test_structure.py` | 07:29 | 10 / 0 / 0 / 0 | 07:33 | 10 / 0 / 0 / 0 |
| `sb360/test_fixture.py` | 04:08 | 19 / 0 / 0 / 0 | 04:35 | 19 / 0 / 0 / 0 |
| `scripts/test_build_tf56_positioning_validity.py` | 04:22 | 13 / 0 / 0 / 0 | 04:53 | 13 / 0 / 0 / 0 |
| `scripts/test_build_tf60_layer3_arm_values.py` | 04:14 | 11 / 0 / 0 / 0 | 04:43 | 11 / 0 / 0 / 0 |
| `scripts/test_coordination_driver_modules.py` | 04:22 | 55 / 0 / 0 / 0 | 04:53 | 55 / 0 / 0 / 0 |
| `scripts/test_coordination_reduce_categorical_identity.py` | 04:19 | 4 / 0 / 0 / 0 | 04:49 | 4 / 0 / 0 / 0 |
| `scripts/test_coordination_reducers_on_real_tables.py` | 04:19 | 9 / 0 / 0 / 0 | 04:49 | 9 / 0 / 0 / 0 |
| `scripts/test_d2_layer_a_share_split_identity.py` | 04:19 | 8 / 0 / 0 / 0 | 04:49 | 8 / 0 / 0 / 0 |
| `scripts/test_tf19_instrument_responsiveness_driver.py` | 04:22 | 15 / 0 / 0 / 0 | 04:53 | 15 / 0 / 0 / 0 |
| `scripts/test_validate_territorial_defense.py` | 04:22 | 10 / 0 / 0 / 0 | 04:53 | 10 / 0 / 0 / 0 |
| `spadl/test_add_pre_shot_gk_context.py` | 04:14 | 65 / 0 / 0 / 0 | 04:43 | 65 / 0 / 0 / 0 |
| `spadl/test_consumer_chronology.py` | 04:14 | 17 / 0 / 0 / 0 | 04:43 | 17 / 0 / 0 / 0 |
| `spadl/test_gradientsports.py` | 04:14 | 184 / 0 / 0 / 0 | 04:43 | 184 / 0 / 0 / 0 |
| `spadl/test_gradientsports_event_time.py` | 04:14 | 20 / 0 / 0 / 0 | 04:43 | 20 / 0 / 0 / 0 |
| `spadl/test_gradientsports_keeper.py` | 04:14 | 65 / 0 / 0 / 0 | 04:43 | 65 / 0 / 0 / 0 |
| `spadl/test_metrica.py` | 04:14 | 123 / 0 / 0 / 0 | 04:43 | 123 / 0 / 0 / 0 |
| `spadl/test_output_contract.py` | 04:14 | 24 / 0 / 0 / 0 | 04:43 | 24 / 0 / 0 / 0 |
| `spadl/test_schema.py` | 04:14 | 13 / 0 / 0 / 0 | 04:43 | 13 / 0 / 0 / 0 |
| `spadl/test_sportec.py` | 04:14 | 141 / 0 / 0 / 0 | 04:43 | 141 / 0 / 0 / 0 |
| `spadl/test_wyscout.py` | 08:03 | 27 / 0 / 0 / 0 | 08:03 | 27 / 0 / 0 / 0 |
| `territorial_defense/test_arms.py` | 04:08 | 6 / 0 / 0 / 0 | 04:35 | 6 / 0 / 0 / 0 |
| `territorial_defense/test_compute.py` | 04:08 | 12 / 0 / 0 / 0 | 04:35 | 12 / 0 / 0 / 0 |
| `territorial_defense/test_engine.py` | 04:08 | 15 / 0 / 0 / 0 | 04:35 | 15 / 0 / 0 / 0 |
| `test_bridge_actions.py` | 07:40 | 76 / 0 / 0 / 0 | 07:43 | 76 / 0 / 0 / 0 |
| `test_bridge_on_pitch_view.py` | 04:14 | 25 / 0 / 0 / 0 | 04:43 | 25 / 0 / 0 / 0 |
| `test_frame_convention.py` | 04:14 | 8 / 0 / 0 / 0 | 04:43 | 8 / 0 / 0 / 0 |
| `test_group_rows_consumer_dtype.py` | 04:14 | 11 / 0 / 0 / 0 | 04:43 | 11 / 0 / 0 / 0 |
| `test_metric_contracts.py` | 04:14 | 10 / 0 / 0 / 0 | 04:43 | 10 / 0 / 0 / 0 |
| `test_numeric_text_sites.py` | 04:14 | 17 / 0 / 0 / 0 | 04:43 | 17 / 0 / 0 / 0 |
| `test_readme_examples.py` | 07:09 | 4 / 0 / 0 / 0 | 07:10 | 4 / 0 / 0 / 0 |
| `test_report_counts.py` | 04:14 | 23 / 0 / 0 / 0 | 04:43 | 23 / 0 / 0 / 0 |
| `test_scale_guards.py` | 04:22 | 76 / 0 / 0 / 0 | 04:53 | 76 / 0 / 0 / 0 |
| `test_tracking_schema.py` | 04:14 | 20 / 0 / 0 / 0 | 04:43 | 20 / 0 / 0 / 0 |
| `test_typed_ids.py` | 09:02 | 26 / 0 / 0 / 0 | 09:06 | 26 / 0 / 0 / 0 |
| `test_visible_area_game_split.py` | 04:14 | 9 / 0 / 0 / 0 | 04:43 | 9 / 0 / 0 / 0 |
| `tracking/test_compute_threat_pc.py` | 04:14 | 8 / 0 / 0 / 0 | 04:43 | 8 / 0 / 0 / 0 |
| `tracking/test_gk_detection_gate.py` | 04:14 | 10 / 0 / 0 / 0 | 04:43 | 10 / 0 / 0 / 0 |
| `tracking/test_gk_detection_gate_synthetic.py` | 04:14 | 38 / 0 / 0 / 0 | 04:43 | 38 / 0 / 0 / 0 |
| `tracking/test_gk_influence_region.py` | 05:13 | 3 / 0 / 0 / 0 | 04:43 | 3 / 0 / 0 / 0 |
| `tracking/test_gradientsports_player_ids.py` | 04:14 | 13 / 0 / 0 / 0 | 04:43 | 13 / 0 / 0 / 0 |
| `tracking/test_match_context_lookups.py` | 04:14 | 29 / 0 / 0 / 0 | 04:43 | 29 / 0 / 0 / 0 |
| `tracking/test_snapshot.py` | 04:14 | 20 / 0 / 0 / 0 | 04:43 | 20 / 0 / 0 / 0 |
| `tracking/test_snapshot_id_dtype_across_pandas.py` | 04:14 | 6 / 0 / 0 / 0 | 04:43 | 6 / 0 / 0 / 0 |
| 504 files that do not change | | 9098 / 5 / 0 / 126 | | 6587 / 0 / 0 / 83 |
| **Sum** | | 11563 / 5 / 0 / 127 | | 9052 / 0 / 0 / 84 |

- **Four files stand there as "not run".** The full CI of the build runs three of them. `positioning/test_probe.py` takes more than four minutes on CI. `causal/test_opportunities_perf.py` and `positioning/test_positioning_perf_budget.py` measure time, and a busy PC gives them no meaning. The fourth, `causal/test_causal_e2e.py`, holds tests with the marker `e2e` alone. They need real matches, and the CI leaves them out too.
- **Three files of `tests/id_gate` ran by named cases, on the inputs of round 5** (section 7). The names are the functions that this cycle changes: the strict packages without `compute_positioning_gap`, the bridge, `spadl` and `atomic`, the readers, the snapshot and `reflection`, and each test of a gate about itself. The CI runs the files whole.

| File, in `tests/id_gate/` | 2.3.3: cases / failed / skipped | 3.1.2: cases / failed / skipped |
|---|---|---|
| `test_id_gate.py` | 163 / 0 / 0 | 8 / 0 / 0 |
| `test_key_spelling_gate.py` | 104 / 0 / 0 | 7 / 0 / 0 |
| `test_missing_value_gate.py` | 377 / 0 / 0 | 19 / 0 / 0 |

- **A guard that reads the source is not in a list that follows the imports.** So such files are a class of their own. Eleven of them read a file that this cycle changes, and none had run on the trial: `tests/test_c4_import_edges.py`, `tests/test_missing_scalar_places.py`, `tests/test_feature_glossary_registry.py`, `tests/test_xthreat_physical.py`, `tests/test_repo_guard_marker_wired.py`, `tests/scripts/test_input_contracts.py`, `tests/tracking/test_frame_coord_upcast_gate.py`, `tests/tracking/test_goal_map_population.py`, `tests/tracking/test_keeper_position_reader_gate.py`, `tests/tracking/test_pc_free_scorers_audit.py`, `tests/tracking/test_geometry_constant_enumeration.py`. They ran one time by path, on pandas 2.3.3: 136 passed in 46 seconds, and one was red. That guard asks for a marker in each test that reads files of the repository, and the new test of the README had none. The marker is in, and the guard ran again by name: green. The sum of the files that do not change holds them. The build runs all guards of the repository one time at its end.
- **What ran for point 7.** The file of the test ran on the trial without the six files of the repair (2.3.3): 15 failed and 17 passed. 14 of the 15 are the fourteen functions, one case for each. The other is the test of the labels that an objective and a constraint of the caller get, for a label that stands two times. With the repair the file is green on both pandas, with the slow `compute_positioning_gap` in it. **The labels that stay:** each of the six lines that give the labels of the caller back was taken out, one at a time, and the test was red each time (`p_plant.py`). Then the changed test files of `gkdv`, `positioning` and `restdefense` ran again by path on both pandas, but for the two files that stand as "not run", and so did the compare of the seven packages with 4.167.0. **The check did not change, and the repair touches six files of those three packages alone.** So the other runs stay valid, and the table does not mark them for it. **Round 6 changed one of the six files again,** `positioning/_optimizer.py`. No module and no test of `gkdv` or `restdefense` imports `positioning`. So the changed files of `positioning`, the test of the row labels and the compare of the seven packages ran again on both pandas, and the runs of the other two packages stay valid.
- **Each call with row labels that stand two times,** in three forms of such a label (`p_labels.py`). There are 48 calls with 75 tables. In 4.167.0 nine of the tables give another answer or an error, the same nine on both pandas. In the trial none does. Eight of the tables have one row there, so the label says nothing about them. For those the code was read, and no row is taken by its label but in the windows of `coordination`. They refuse such a table already, and the refusal stays (3.6). **That sweep missed five functions:** it did not call four of them, and its scene for `build_restdefense_ghost_frames` moved nobody. They ran in a script of their own (`p_more_labels.py`): in 4.167.0 `build_restdefense_ghost_frames` gives another answer or a `ValueError`, `optimise_positions` and `SimulatedAnnealing.optimize` always a `TypeError`, and the two composites always another answer. In the trial each is right, for three forms of the label, on both pandas. **The 27 functions on the list of the read ones that take a table with an id** ran too: 19 of them in that sweep, and the other eight in `p_read_labels.py`, with 14 tables and 42 cases on each tree and each pandas. All are right in 4.167.0 and in the trial.
- **`FrameSnapshots` of `corners`** gives an object, and the test reads the answer of one method. So a script compared the object field by field, and four methods at 52 calls each, for three tables and two forms of the label: all equal, on both pandas (`p_snap.py`). It works by place already.
- **The examples in the docstrings.** The CI runs them for each public module. This cycle changes 30 public modules, and their examples ran by path: 15 passed and 3 skipped on each pandas. The three skipped ones carry the marker `+SKIP` in the docstring.
- **Inputs that no test names,** on both pandas, the trial against 4.167.0. The 42 calls of the seven packages with row labels that stand two times, with a category that names an id with no row, and with ids of the dtype `string[pyarrow]` that went through the adapter: 195 cases, all equal to 4.167.0 (`p_focus.py`). That was before the repair of point 7, which changes the answers for such row labels alone. The seven converters with no event, with row labels that stand two times, with number ids as floats, and with the home team and the keepers in the other spelling: 35 cases, all equal but for the player `0` of Wyscout, point 2 of section 6 (`p_conv_more.py`).
- **Two tests of files that do not change were left out:** `coordination/test_degradation.py::test_iaaft_counts_nonconvergence_and_more_iters_help` (45 seconds on CI, and on this PC it did not end in two minutes) and `causal/test_sensitivity.py::test_planted_confounder_coverage` (227 seconds on CI). The CI runs them.
- **The proofs and the sweeps of section 9 ran on the last form of the library but for one line and the lines of point 7,** on both pandas: the bridge and the converters, the seven packages, the marks, the numbers, the refusals, the empty tables and the way out. The last change before that line came at 01:48 UTC on 2026-12-31, and each run of a changed file in the table is later. **The one line is the repair in `tracking/utils.py` (3.8).** It came after round 3, at 06:01 UTC on 2026-12-31. Round 5 takes one name out of `__all__` in `typed_ids.py` and changes one line of its docstring, so no value can change, and the table does not mark a run for it. After it the test of the README, the compare of the bridge and the compare of the seven packages ran again on both pandas, and all are green. The table does not mark the older runs for that line. The environment with pandas 2.3.3 follows the newer `uv.lock` since 00:31 UTC on 2026-12-31, and each run of rounds 3 and 4 came after that. The one with pandas 3.1.2 did not change.
- **The test files that do not change.** Round 2 gave an estimate for them. Now a script reads the imports of all 1,241 test files, with their helpers and the scripts that they call (`reach_count.py`). 612 files reach a module that this cycle changes, without the one line of round 4. 100 of them are changed files of the table above. The other 512 stay as they are:

| How the file reaches the change | Files | Ran on 2.3.3 | Ran on 3.1.2 |
|---|---:|---:|---:|
| it imports the module itself | 243 | 232 | 232 |
| through one helper or one script | 102 | 83 | 83 |
| through more steps | 167 | 138 | 6 |

- **The one line in `tracking/utils.py` reaches more files:** with it the count is 639 in the place of 612. No unchanged file ran for it here. The full CI of the build runs them, but for the tests with the marker `e2e`.
- **59 of them did not run.** 25 need real matches (`e2e`), and the CI leaves them out too. The CI runs the other 34: the three slow gates, the parity runs of the trainers, and tests that take long or need a network.
- **What these files showed.** One defect of the trial: the two readers of Sportec (3.5). It is repaired. And number ids that a test or its helper gives to a strict package: 22 test files were red. The repair is text ids in 23 files, five of them helpers: 86 lines in and 74 out. No assert became weaker. In three files an expected value has another form: `test_tf19_instrument_responsiveness_driver.py` and `test_validate_territorial_defense.py` expect the text of an id in the place of its number (`"1"` for `1`, `"102"` for `102`), and `test_rt_no_regress.py` reads its stored tables through the adapter.
- **Five tests are red on this PC with 4.167.0 too,** in the same way (`r3n_four_base_lock.out`, `r3n_two_base_lock.out`). The cause is the place of the run, not the code. Two are in `scripts/hf_jobs/test_hub_client.py`: each run here has the Hub switched off. The other three need a git folder, and the two copies of the trial have none: `scripts/test_parity_cross_definition.py`, `scripts/test_parity_validate_corner_gk.py` and one of `scripts/test_train_ghost_gk_sweeper.py`. With no commit to name, `code_identity` gives each process a new name on purpose, so no process reads the work of another one (by code, `scripts/_provenance.py:342`). The CI runs all five.
- **On pandas 2.3.3 most of these files ran before the last change of the library,** which touches the two readers of Sportec alone. The twelve files that name these readers ran again after it. On pandas 3.1.2 each file ran after it.
- **One skip stays** on each pandas: a case of `coordination/test_windows.py` that cannot exist, a missing value in a numpy column of whole numbers.
- **Two skips for the package `accessible_space` stay** in `tests/calibration/test_features.py`, a file that this cycle does not change. The library does not use that package any more. `calibration` is cycle 3.
- **Four runs of round 1 and one of round 3 were stopped before their end,** the last one at the limit of ten minutes. They have no counts, and the table leaves them out. Each file of them has a later run, or stands under "not run".
- **No run of the trial read a real match or called a service.** Each run leaves out the tests with the marker `e2e`. The tests with the marker `slow` have a run of their own (`r3n_slow_work_lock.out`): the 32 short ones in 18 files that reach a strict package, the bridge, a converter or a model trainer ran on pandas 2.3.3. 30 passed, and the two others are red with 4.167.0 too (above). The 30 cases of `sb360/test_axis_locks.py` for the strict packages passed on both pandas. The long ones stay for the CI. Three test functions name a reader of real data and have no marker, and none of them ran: `test_build_sb360_coverage.py::test_statsbombpy_is_imported_lazily`, and `test_default_providers_resolve_an_idsse_worker_slice` and `test_driver_fits_xt_via_events_only_count_pass_not_in_memory_pool` in `test_build_tf56_positioning_validity.py`.
- The three gate files whole, and `compute_positioning_gap` in them (12 minutes on CI for one of the files).
- Values of real matches, but for the committed ones: the count of 9.6.
- Any Wyscout match of the provider. The tests use made events.
- The lakehouse with the trial. Section 4.3 is a search for names, and one cast that ran on a made column.
- The lines of the docs, but for `README.md` and `SECURITY.md`, and the share of known times in `.test_durations`.

## 14. The sources

The files stand in `evidence/` beside this file. The last three are papers of the first id cycle, and stand in its folders (`idcut`, `idmap`, `idspec/r6`). Each hash is the first 16 characters of its SHA-256.

| What | Source |
|---|---|
| the code, the tests and the docs of the base | commit dd206275. Read as text. No file of the clone changed |
| the change of the trial: library, tests, scripts | `trial_lib.diff` b0188f3677963224; `trial_tests.diff` df070e859955a1bb; `trial_scripts.diff` d7fd72b5efaeafc9; `size.out` 5b43964826a23ee0; `sizetab.py` 6d1049458ea26b98; `testnames.py` 433f7f35fb15546b; `testnames.out` 9577e476bbed45e1 |
| the bridge and the direct converters | `bridge_ids.py` c17ea6546189e2a7; `r4_bridge_ids_lock.out` 7eb8d692bf4fdd20; `r4_bridge_ids_pd3.out` f41106a7f9ef62dc |
| the seven packages with text ids | `pkg_equal.py` 93ce09031f8bffa2; `r4_pkg_equal_lock.out` c80d6a3cca995edc; `r4_pkg_equal_pd3.out` 988040dc32c50e52 |
| the marks of a missing id in the converters | `marks_conv.py` 6b4ec82803a9cdc6; `r3z_convbase_lock.out` 46f0bbe298d6504a; `r3z_convbase_pd3.out` 7814b34268ffc1ba; `r3z_conv_lock.out` 5315d32506c120ee; `r3z_conv_pd3.out` db79e6df3e136ee9 |
| two events of one player in Sportec and Metrica | `pairs_probe.py` 612f5bef17b4e402; `r3z_pairsbase_lock.out` fd474a5e0c35d666; `r3z_pairsbase_pd3.out` a0b741f6bfd1741e; `r3z_pairs_lock.out` 2483cd1740baaed9; `r3z_pairs_pd3.out` 5b6fce04c785a55e |
| the gate's own proof, before and after | `gate_proof.py` ab7ab9cca645c79d; `r3proof_red_lock.out` 1c5b80011c4d8db2; `r3proof_red_pd3.out` af3cad27987feba1; `r3z_proof_lock.out` 1a0b92eab39758fd; `r3z_proof_pd3.out` 14c3bb084796cd68 |
| the first sweep: the marks in the seven packages | `marks_pkg.py` 352628ed8ec67018; `marksx_base_lock.out` 01d02bb23b3d2a78; `marksx_base_pd3.out` 766d675ae24eb2c1; `r3z_marks_lock.out` eb1a81f2d7dea75e; `r3z_marks_pd3.out` 0282e3ad1abb499b |
| the second sweep: the marks, the number ids, the refusals | `wide.py` dba4667f390addd8; `r2_wmarks_base_lock.out` eaa96c14b62d19e1; `r2_wmarks_base_pd3.out` d7ab504d76d67f69; `r3z_wmarks_lock.out` 52bb1170498601b7; `r3z_wmarks_pd3.out` 55d48a9f190e7bc0; `r2_wnum_base_lock.out` 820319f5f1d643a7; `r2_wnum_base_pd3.out` 63415d1fbe2f345f; `r3z_wnum_lock.out` 42e43046cfd5bf34; `r3z_wnum_pd3.out` ac034b9784fc9f7b; `r3z_refused_lock.out` 5dee30453f4b5786; `r3z_refused_pd3.out` b5c6a474c77dc322 |
| numeric text against the plain number | `wnum_plain.py` 472a09d7ecfb86aa; `r2_plain_base_lock.out` 577ff76f4a2a98ba; `r2_plain_base_pd3.out` 71b7ee0a084f420c; `r3z_plain_lock.out` 2383a0230baa8887; `r3z_plain_pd3.out` 066c95e559177315 |
| the empty tables | `empty_cases.py` 50e0dea6f8b5a562; `r2e_empty_base_lock.out` 6c36d0cd1f609cb4; `r2e_empty_base_pd3.out` a4f8be9cb98eb68d; `r2e_empty_before_lock.out` 4eaa07a2e6e10bef; `r2e_empty_before_pd3.out` 97f42fb6519d25d7; `r3z_empty_lock.out` 6930e07dee4e939c; `r3z_empty_pd3.out` ecf2f7b7a24faae3 |
| the way out | `way_out.py` 4a744ae116275717; `r2e_wayout_before_lock.out` 2cfe3787dc65fb14; `r2e_wayout_before_pd3.out` 102e329ca21066ee; `r3z_wayout_lock.out` a2b0dd19665bf71e; `r3z_wayout_pd3.out` 2f8f78d5acfc2188; `out_base.py` fc71b27e90dac440; `r3z_outbase.out` 6abf0ddb95e9bfea |
| the hints of the four converters | `hints_check.py` 7cf50f47546d57b4; `r2_hints_before.out` dac570e1cde1416a; `r2_hints_after.out` d35dc6c0bd667393 |
| the refusals in the id gate's own runner | `strict_cases.py` c9e572f9c410ed74; `r5_strict.out` b77ab5197e8052cb |
| the functions that a caller reaches | `pop.py` ad2ebc4c3b680420; `r5_pop.out` aec8fd7895c30f94; `private_reach.py` 4345f1fc2be7ef3c; `r3z_reach.out` b4188e86637f545c |
| the time of the check and of a score; the cast of the lakehouse; the memory | `cost.py` 5ad80b4ae7dc6755; `r3z_cost.out` cc928561d979735f; `r3z_cost_base.out` dda07068a3967790; `score_cost.py` 9e2bdfda19507dc6; `score_lock.out` 0e22c622fd39cf22; `cast.py` 3069d1b97cbd5e64; `cast_lock.out` 7552e4df0450933c |
| the player 0 of Wyscout | `zero.py` 7257f1fd5061920b; `zero_lock.out` 0460d28182d862a6 |
| each named test file, its last run | `tt.sh` e60ae32b10455e33; `run.sh` a14f500b2bdad8c1; `r3_last.sh` b6023cdaf092d3c5; `runs_table5.py` 3099e7cb6d25b000; `runs_table.md` 50f17222b3f75fb4; `runs_table_other.md` 0b4ff129485821f8; `r3z_one_work_lock.out` 40248aa66aa74650; `r3z_two_work_lock.out` 9eb47b94b79d2e18; `r3z_three_work_lock.out` c2e45356496aebf3; `r3z_four_work_lock.out` 1b6a0859e9f796ab; `r3z_five_work_lock.out` b39f6a6322095884; `r3z_six_work_lock.out` c208dcdc419255ed; `r3z_detect_work_lock.out` 0f34260ac2535e8b; `r3z_seven_work_lock.out` fa5a5a5f9bbafb6c; `r3z_notime_work_lock.out` c36ca6afcedb3984; `r3z_scalar_work_lock.out` aa07fd483e4a6cb3; `r3z_one_work_pd3.out` 76a15f9c906f05eb; `r3z_two_work_pd3.out` 07a478798c274817; `r3z_three_work_pd3.out` d3e567200e767734; `r3z_four_work_pd3.out` 58e8468eb4fc1028; `r3z_five_work_pd3.out` 7ad21b9a4244e517; `r3z_six_work_pd3.out` a8024c220413c4fe; `r3z_detect_work_pd3.out` 5b3c4e193da108c3; `r3z_seven_work_pd3.out` c0a2cafc3a29bf12; `r3z_notime_work_pd3.out` c30473572f168624; `r3z_scalar_work_pd3.out` 7e9b760a485fecdc; `r3n_app_work_lock.out` 0542e98f8ed9945a; `r3n_app_work_pd3.out` 639495acc69f26fb |
| the cases of the spelling gate by function, on both trees; the ids in the inputs of the gates | `p_case_move.py` 7dbb0643c5a5f6c9; `p_cases_base.json` fe0c5223f21eca56; `p_cases_work.json` 12520e3d3bcad4e7; `p_gate_counts.py` 1cdf75fcec932e00; `p_gate_base_lock.out` 7890b6f9dedece4d; `p_gate_work_lock.out` 0f0fa399fcd084b4; `p_gate_work_pd3.out` f9d8509f61ef0d1d; `p_dtypes.py` 55487a40e3fd93e8; `p_dtypes_base.json` f3f25788bca2e737; `p_dtypes_work.json` 0287eeca022855ac |
| the named cases of the three gate files | `gate_cases5.py` 71118994df1cf721; `p_gate_final.sh` 31743e333d0102c8; `p_final_key_spelling_gate_C.out` aa2cdea5cc3ea5ea; `p_final_key_spelling_gate_A.out` af5b270fdf3d515b; `p_final_key_spelling_gate_B.out` 597f555206b277d0; `p_final_id_gate_C.out` c584a4389b246aa4; `p_final_id_gate_A.out` 181eba56f0257f0e; `p_final_id_gate_B.out` a0f7fd6003b51bc6; `q4_key_spelling_gate_lock.out` a332d538b2b4bc89; `q4_key_spelling_gate_pd3.out` f47382777e3a00f7; `q4_missing_value_gate_lock.out` 2161d375ec6dd626; `q4_missing_value_gate_pd3.out` d7c502fff82ae165; `r5_missing_value_gate_lock.out` 0d0d325e1b781d88; `r5_id_gate_pd3.out` 5bb3a2ed04396ae0 |
| the new test of the gates: green, and red with the inputs of round 4 | `p_red_gate.py` 8f95fff4604ea009; `r5_gateline_lock.out` 06dc3c82d9865e07; `r5_gateline_pd3.out` f2b842df5686c468; `r5_gateline_red.log` c6835c951bd54743 |
| point 7: the test red before the repair and green after it, the labels in each call, `FrameSnapshots` field by field | `point7_lib.patch` 8192b940b98d1e85; `red_r6_rowlabels.log` 1df3b8945ba8ab9c; `r6labels_work_lock.out` 59c3f624304c0be1; `r6labels_work_pd3.out` b3a189ce2de626e9; `r5p7gkdv_work_lock.out` b889cab61a80fdd0; `r5p7gkdv_work_pd3.out` 215a4b195fa56599; `r5p7rest_work_lock.out` 46044c0322e529cc; `r5p7rest_work_pd3.out` e70d3d8dd3e99ab6; `r6pos_work_lock.out` 5e7a365459f9e6b6; `r6pos_work_pd3.out` 0018f202ffc7c0d3; `r6_pkg_equal_lock.out` c80d6a3cca995edc; `r6_pkg_equal_pd3.out` 988040dc32c50e52; `p_reach.py` 77d3f5905ef607ab; `p_reach.out` fb2eb85b92de57ef; `p_rule.py` c680b3d7297d6992; `p_rule_lock.out` 77c422b1fcf10107; `p_labels.py` 941aa16ef889c1cb; `p_labels_base2_lock.out` ec08126bbb5f9875; `p_labels_base2_pd3.out` 98eec457f381efb5; `p_labels_after_lock.out` 1d7aad97b186677b; `p_labels_after_pd3.out` c25072a8a80c6846; `p_snap.py` 0a4a4ee7a287e2a3; `r5_snap_lock.out` 66fb47c35d815dea; `r5_snap_pd3.out` 168bc9771f8407b2; `p_writeback.py` d507d7d6842f8254; `p_writeback_lock.out` a4fc5672229c8be0; `p_writeback_pd3.out` 27a5592affb87016 |
| point 7: the functions that the sweep of round 5 missed, the functions that were read, the planted faults | `p_more_labels.py` 697f2942561f55f7; `p_more_labels_base_lock.out` 18441908bb519610; `p_more_labels_base_pd3.out` 508b77c7b7b156ab; `p_more_labels_work_lock.out` a4e6b9ddac12be9b; `p_more_labels_work_pd3.out` 492ff9a5ffed7ada; `p_read_labels.py` 1d1a6c3c3a86581f; `p_read_labels_base_lock.out` 76ecaf766d8a9fa9; `p_read_labels_base_pd3.out` 47d5036c581143b5; `p_read_labels_work_lock.out` 869fe8f0170676d6; `p_read_labels_work_pd3.out` ab9292e242e8eb7b; `p_plant.py` a222d82da19b5817; `p_plant9.md` 6d59220133a2c828 |
| point 7: the labels that an objective and a constraint of the caller get, red before the repair; the search against 4.167.0 | `a12_red_lock.log` 7bd125852accf5e7; `a12_red_pd3.log` 7c178e0b8c545868; `p_a12_probe.py` aecad4a8131c3670; `p_a12_cmp.py` 4aefd5d71735ee56; `a12_cmp.out` ec0ac3836369810b; `a12_probe_base_lock.out` 1706c3f6e3c9aa68; `a12_probe_base_pd3.out` 21094bf184123d95; `a12_probe_a12_lock.out` 72ec51c9b405aa5c; `a12_probe_a12_pd3.out` 6fdbe037fc0874b9 |
| point 7, form B on a copy | `formb.patch` 95cce8813a37cbbb; `formb_gkdv_a12_lock.out` 99d6e1f772bf875e; `formb_rest_a12_lock.out` ef04de2132488cb7; `formb_pos_a12_lock.out` e00e954faf2fe22c; `formb_corners_a12_lock.out` 96e02bf3b625b094; `p_formb_stop.py` e94fbc141e929a1d; `p_labels_formb_lock.out` 426b27030751ce56; `p_labels_formb_pd3.out` 0b3c2293295069f9; `p_read_labels_a12_lock.out` 87fc55aa4988a77b; `p_read_labels_a12_pd3.out` c8270945af299b3f; `p_formb_stop_lock.out` 5eb5c3bb93947ae1; `p_formb_stop_pd3.out` 25eb41c4e067f007 |
| the two rows of section 4 that had no test | `r5zero_work_lock.out` 706894d8e36eed08; `r5zero_work_pd3.out` 94c4e060e955a01e; `r5home_work_lock.out` a3fdcb0c36b4fce4; `r5home_work_pd3.out` 668f65eb92fd1be2 |
| the guards that read the source, the marker after its repair, and the examples in the docstrings | `q7.sh` 78295d7ad55288d9; `r5_guards_work_lock.out` 8ed21f76ad7f7e6b; `r5_marker_lock.out` 322be443e55c7088; `r5_doctests_work_lock.out` 7dbecac02a106865; `r5_doctests_work_pd3.out` 15ffa74a338d2c2b |
| the changed test files of round 5 | `r5bridge_work_lock.out` 5ccad043017e2051; `r5bridge_work_pd3.out` 10d0ceaabe564047; `r5readme_work_lock.out` 49f5da2426eb6ab3; `r5readme_work_pd3.out` aa2cab4f53b26df3 |
| the inputs that no test names | `p_focus.py` dc2ed54d21b628a5; `p_focus_base_lock.out` 0569f37b36a415d9; `p_focus_base_pd3.out` 2d8c1ecce8cc5181; `p_focus_work_lock.out` e33cf47f47245822; `p_focus_work_pd3.out` 4cbcede8c8cf3570; `p_conv_more.py` 57e9fb1e6ffe4712; `p_conv_more_base_lock.out` b193a03eb007d992; `p_conv_more_base_pd3.out` 445674381f10abb9; `p_conv_more_work_lock.out` 7450e86f58079237; `p_conv_more_work_pd3.out` 7882b679e0166bd7 |
| the red runs of round 2, before the repairs | `r2red_work_lock.out` 21439222dc29462e; `r2nine_b_work_lock.out` 8c3692df8367fce6; `r2nine_c_work_lock.out` 7ca8810f84a5e4f8; `r2touched_work_lock.out` 7487139985f66f59; `r2keep_red_work_lock.out` c3e3904d854d8182; `r2out_red_work_lock.out` 6222cd8527cbd05e; `r2last_work_pd3.out` c69d0de6f920f55e |
| the red runs of round 3, before the repairs | `r3red_work_lock.out` 4c4e83f383a0a476; `r3red_work_pd3.out` 030bec65792a5186; `r3green_work_lock.out` b7a1b33acf4e0158; `r3sred_work_lock.out` 84f7245e7cfb41e2; `r3n_sportec_lock.out` 5b34161ae90f3135; `r3_old_no_time.txt` e7202299a94ccf09 |
| the two readers of Sportec, ids in two spellings | `sportec_probe.py` afc6912ed96d55e5; `r3_sportec_base.out` 819815b617f3850e; `r3_sportec_work.out` 793f4611021f154f; `r3_sportec_work2.out` 097e0d3fcfdd6569; `lost_tolerance.py` 5f33c9bd12a0dc17; `r3_lost_tolerance.txt` 6d2f1dfc098a8e2a |
| the warning of `tracking/utils.py:588` | `warn_probe.py` 5fd321969a588168; `r3_warn.out` 6cf6c6739249fc15; `warn_edges.py` b64e6435b7132330; `r4_warn_edges_lock.out` 49f3d17b13948fe5; `r4_warn_edges_pd3.out` 77e62f8b787fbaf0; `r4_warn_red_work_lock.out` cc685952cd31ee6c; `r4_warn_red_work_pd3.out` 27933a462ccb9a21; `r4_warn.sh` 37fa62fb91208a13; `r4_warn.log` 9df318d54d845700 |
| the test files that do not change | `r3_left.sh` 3c78bc4a0aee8e2a; `r3_left5.sh` df12a7a33062ae45; `pop_left.py` 84797ace1d07841a; `pop_left2.py` 600ff153cea67df3; `reach_count.py` 471ea5a1747a87ba; `reach_count.txt` 09744ca39b41e603; `reach_count_with.txt` 2fc2ba0c9dd52e8a; `further.log` 926faa2bedf76961; `further.py` c02ca65b62de2d34; `lists4.py` d3096c93dbaf8980; `r3_fix9.sh` 6828fb779a233bd0; `r3_sb.sh` ab761822adcdf52b; `r3_four.sh` adab299a22f0d8dc; `r3left1_work_lock.out` fb3c6ad8c24577b3; `r3left2_work_lock.out` 57084eb129a64301; `r3left3_work_lock.out` ac61b38266742e43; `r3left4_work_lock.out` 633ca7ec54c38610; `r3left5_work_lock.out` dcdb293bb8d3a729; `r3left6_work_lock.out` f8500c3f3c0c2dca; `r3left7_work_lock.out` 3a995c7377352f00; `r3left8_work_lock.out` d54ce32c81f4db3b; `r3left9_work_lock.out` bddf085b8077f7e6; `r3leftS_work_lock.out` 1339c6397c647ec5; `r3left9b_work_lock.out` f5281af87a8e07e2; `r3leftF1_work_lock.out` 29434f79b0e03d85; `r3leftF2_work_lock.out` 7e10ae1511525267; `r3leftF3_work_lock.out` 9580d0d33def3622; `r3leftF4_work_lock.out` a7f4fed96f8debce; `r3n_fixed1_work_lock.out` 1a8ecee5a51e26cb; `r3n_fixed2_work_lock.out` d581bd1cc9a1f727; `r3n_fix9_work_lock.out` e9064b7ce47e7755; `r3n_fix9b_work_lock.out` 718ebbfba4f2551b; `r3n_fix9_work_pd3.out` e96947fd3c45be33; `r3n_sb_work_lock.out` 6e954e969f9c8b61; `r3n_sb_work_pd3.out` 94053e22dc1eb592; `r3n_four_base_lock.out` f9ae555fd688b2d6; `r3n_four_work_lock.out` 8f8c39df52030aa9; `r3n_short_base_lock.out` 5c23c09a9a70c867; `r3_after6.sh` ca92ac28d0100680; `r3n_slowsb_work_lock.out` fe4d6ad3712df0ad; `r3n_slowsb_work_pd3.out` 43ed14530d9442f2; `r3n_slow_work_lock.out` 6f6d27f0d758127c; `r3n_two_base_lock.out` 846c57d3466e27ea; `unchanged3.py` c311767fb28aa7e4; `unchanged3.log` 180c93afd92c5ba8; `r3left5_work_pd3.out` 3fb8a97244d453dc; `r3leftP1_work_pd3.out` 704017b98716d450; `r3leftP2_work_pd3.out` a16ffccfb66d1d09; `r3leftP3_work_pd3.out` fbd94ed4c0703350; `r3leftP4_work_pd3.out` 85978173e0256314; `r3leftP6_work_pd3.out` 5a3d601a7d4bc0e9; `r3leftP7a_work_pd3.out` 6fe35f6a786505f1; `r3leftP7b_work_pd3.out` 23d8054f7d7ab892; `r3leftP8_work_pd3.out` 1f32bdcb1faf352d; `r3leftP9a_work_pd3.out` 179be874e86d215d; `r3leftP9b_work_pd3.out` 860850a11e08060f |
| the named test files of round 1 | `g_red_work_lock.out` 83563d63d2d532cc; `g_fix_work_lock.out` fe185a63f1bada3e; `g_rest_work_lock.out` 5a435faa83140820; `g_last_work_lock.out` 19576c2388f8760b; `A1_work_lock.out` 1c1bc2987dc676bb; `B1b_work_lock.out` d5195de0083817d9; `last_state.py` 617dce3117bdacfc; `last_state.out` bf8a3d56b2771732 |
| the types, the calls and the lines | `r3_pyright.out` 8b02d2c6c6141591; `count_facts.py` 1906c218df71ed92; `r3z_facts.out` 206baef06c8176f8 |
| the examples of the README and the paragraph of SECURITY.md | `trial_readme.diff` e251ae5192c2db6c; `trial_security.diff` b48086ae84bf272d; `r2readme_red_work_lock.out` 470705a0a83e4d02; `r4_warn_work_lock.out` 6da8897ad264e773; `r4_warn_work_pd3.out` 9b678d393644f9d8 |
| the files that both cycles change, and their join | `join_all.sh` 72008f1b82ca5e0b; `join_all.out` 66405ba00ab49ca6 |
| the older defect of risk 6 | `why2.py` 690e9750ecba04c6; `why2.out` ed4ed48b0331b685 |
| the results of the first forms of the trial, with their times | `ledger_of_the_trial.md` 318ffa33f7caaf45 |
| the cut into cycles | `CUT_ID_CYCLES.md` 21cb4046ec03b50c |
| the map of the id logic | `MAP_ID.md` 8fd6f002cef8a1ec |
| the spec of cycle 1, round 6 | `2026-12-29-one-id-form-corners-design.md` 66db0d300276cd2a |
