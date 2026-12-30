# One id form, cycle 1: the adapter, the bridge and the corners: design

| | |
|---|---|
| Date | 2026-12-29 |
| Status | Round 6. The owner approved round 4 on 2026-12-29, with form A of each point of section 6. The owner chose one more rule on 2026-12-30: a column with no id needs a text dtype too. Round 5 has that rule. Round 6 closes two holes in it (3.1, 3.4, 4, 11). The owner approves this round before a build |
| Base | `main` after the merge of the campaign cycle (section 10). Every number here was measured at 51003473 (4.166.0) |
| Branch | `feat/one-id-form`, made at the start of the build |
| Commits | One |
| Records | One new ADR, ADR-155. It amends ADR-019 and ADR-142 |

**This spec and its plan go into the commit.** No message id and no finding id goes into the library, the tests or the docs.

**Words of this file**

- "The one form": an id is text, or it is missing. `action_id`, `frame_id` and `period_id` are numbers and stay numbers.
- "The adapter" is `to_typed_ids(table)`. "The check" is `require_typed_ids(where, *tables, **ids)`. "Strict": a function that calls the check first, and then compares ids with plain `==`.
- "GS" is Gradient Sports. "The trial" is the build of this form for `corners` in a scratch copy. "The second trial" is that copy with the changes of round 2: the bridge, the snapshot, the shared reader of the staged tables with eight scripts that did not use it in each place, and the repairs of 3.4. "The cut" is the paper that divides the work into nine cycles.
- "Measured" means a count from a named result file (section 14). "By code" means that somebody read the named lines and ran nothing. "Estimate" is the builder's judgment.
- **A price is lines, files and named acts.** This file gives no hours of work. Where another spec states the run time of a job, it is named.

## 1. What a user gets

1. **The bridge gives one text form of each id, for each provider.** Today GS and Wyscout give the event id as a whole number (measured, both pandas).
2. **`corners` reads that form alone.** Its 26 lines that make ids equal go (measured). Each public function of it that takes an id refuses a table with another form, and the message names the adapter.
3. **One public adapter** makes the form from each other spelling: `7`, `7.0`, `"7"`, `Int64`, `string`.
4. **No value of a corner changes for a user of the bridge.** This is the promise, and the table says what is measured for it. The full proof on real corners is the count of 9.5, in the build.

| Measure, the second trial against 4.166.0, both pandas | Result |
|---|---|
| The committed matches as they are | They prove little. Only the SkillCorner match has corners (10), and its cut tracking file leaves most columns empty. The matches of DFL, GS and StatsBomb have none |
| The same matches with planted corners: passes that get the type and the place of a corner, with claims and shots after them. 42 corners: 4 DFL, 22 SkillCorner, 12 GS, 4 StatsBomb | All 24 tables are equal, with the marks of the missing ids. The bridge tables go in with no adapter |
| Columns that hold a value in that chain, over the four providers | `identify_corners` 20 of 20, windows 27 of 29, keeper 45 of 51, coverage 5 of 5, chance quality 4 of 6, **run encoding 5 of 83** |

So the run encoding has no proof on a committed match. The made tables of `tests/corners` hold it, and they pass in the trial.

**What this cycle does not give.** The package does not get shorter: 71 lines come and 61 go in `corners`, and the adapter has 75 (measured). The gain is one form. The tolerance goes from the other packages in the later cycles.

## 2. What is in and what is not

### 2.1 The owner's words

- 2026-12-10, the direction: one typed format at ingestion. Then "any calculation we perform should be able to only worry about that format (eliminating variations on 1, 1.0, "1" and whatever else has come up)".
- 2026-12-29, the answer "1" to the question of form and time. The words of that form: "The gold standard (my recommendation): now, in the full form, next to the campaign cycle. This is your direction of 12/10 to its end. The bridge gives one text form of each id, each calculation reads that form alone, and at the end the id helpers and the spelling checks go".

### 2.2 In

| Part | Section |
|---|---|
| The module with the adapter and the check | 3.1 |
| The event id of GS and of Wyscout in `silly_kicks/bridge.py` | 3.2 |
| The player ids that `snapshot_to_tracking_frames` makes, and the two functions that write a real id over them | 3.3 |
| `corners`: seven files | 3.4 |
| The files outside `corners` that must move with it | 3.5 |
| The id gate | 7 |
| The shared reader of the staged tables, and eight scripts that read them past it, with form A of point 7 | 5 |
| Three how-to files that give the opposite rule: `corpus-drivers-runbook.md:131`, `construct-validity.md:74`, `mcp.md:66`. Each gets the rule for a strict package | 11 |

### 2.3 What stays, and which later cycle owns it

| What stays | Ground | Owner |
|---|---|---|
| The tolerance for a missing id (ADR-003) | A missing id is no spelling. The bridge gives missing ids by its nature | none: it stays for good |
| `_frame_index.py` and `_frame_convention.py`. `corners` calls both, and each makes ids canonical | Every package calls them. A shared place moves last, so that a refusal names the function that the caller called | 9 |
| `tracking/_action_orientation.py:26, 74` and `tracking/_ball_contact.py:551-554, 659-668, 768-778` | The same. `corners` gives them text, and they read text rightly (measured in the trial) | 8 |
| The converters, called directly: they keep whole numbers. The three schemas declare whole numbers | A converter has callers outside this repository | 2 |
| Each other package of calculations | The cut | 3 to 8 |
| `id_compat.py`, the two spelling gates, `still_red.txt` | They hold the packages that did not move yet | 9 |

## 3. The change

### 3.1 The adapter and the check

`silly_kicks/typed_ids.py`, public, with two functions. The code of the trial is the base.

- **`to_typed_ids(table)`** gives a new table with each id column in the one form. It is pure. A category stays a category. A column that is in the form already stays as it is. The canonical text is that of ADR-019 (`canonical_id_series`), so two spellings of today give the text that the library already sees.
- **`require_typed_ids(where, *tables, **ids)`** raises a `TypeError` that names the function, the column or the argument, and the adapter. (The trial names `canonical_id` for an argument. That function goes in cycle 9, so the build names the adapter there too.) A missing id passes in a column with a text dtype: `object`, the `str` of pandas 3, or a category of texts. **A column with no id in it needs that dtype too, and so does a table with no rows.** pandas does not merge a number dtype or a time dtype with text. So the check refuses such a column, and the adapter makes its dtype `object`. For a category that is the dtype of its categories. **`NaT` is a time, and no mark of an id.** The check refuses it in an `object` column too, alone or beside another mark, and the adapter makes `nan` of it. pandas reads an array of `NaT` alone as a time column again, so the merge would fail behind the check. A dtype whose compare gives `pd.NA` (`Int64`, `string`) is refused, because a plain compare then gives no bool. **The default text dtype of pandas 3 (`str`) is taken** (measured); the refused `string` is the nullable dtype.
- **The time of the check:** 15 to 19 ms for a text column of 3.3 million rows, and under 0.1 ms for a category. The adapter takes 0.3 to 0.6 s for a column of that size that is not in the form, and today's helpers do that work in the functions (measured, made ids, both pandas).
- **Two texts stay two ids.** `"7"` and `"7.0"` are two ids today, and they stay two.

**Which column is an id column** is point 2 of section 6.

**The rule for an id in a strict package.** The bridge gives three marks of a missing id today: `nan`, `None` and `pd.NA` (point 3 of section 6). So a strict function has the same answer for each mark. Measured on both pandas:

| What the code does with an id | `nan` | `None` | `pd.NA` | The rule |
|---|---|---|---|---|
| `Series == text`, `Series == Series`, `Series == one missing id`, `!=` | equals nothing | equals nothing | equals nothing | **use this** |
| `isin`, with a missing id in the list | **finds the same mark** | **finds the same mark** | **finds the same mark** | drop the missing ids of the list first |
| `Series.eq(Series)`, `Series.ne(Series)` | equals nothing | **equals another `None`** | **`TypeError`** | not for ids: the operator |
| numpy array `==` numpy array | equals nothing | **equals another `None`** | **`TypeError`** | not for ids |
| `mark == "7"` in an `if` | false | false | **`TypeError`** | not for ids |
| a key of a dictionary | **finds the same mark alone** | **finds the same mark alone** | **finds the same mark alone** | one mark for a missing id before it is a key |
| `is None` | false | **true** | false | `pd.isna` |
| `merge` on the id | **joins another missing id** | **joins another missing id** | **joins another missing id** | permitted where the list of 3.4 names the place |

**The second half of the rule: a strict package has a list of each place that joins, groups, looks up or tests an id, and says what a missing id does there.** For `corners` the list is in 3.4. The test of the marks (9.2) holds each function to it.

### 3.2 The event id in the bridge

`original_event_id` of GS and Wyscout becomes text in `_with_typed_ids`, the one place where both get their other ids. The converters do not change, and they give whole numbers, so the text is the digits.

**Measured** (pandas 2.3.3, 13 test files that reach the bridge or an event id): 5 of 311 cases change. All 5 stand in `tests/test_bridge_actions.py`, 4 for Wyscout and 1 for GS. They compare the bridge with the converter, and one helper of that file lists the id columns.

### 3.3 The made player ids of a snapshot

`snapshot_to_tracking_frames` numbers the players when the caller gives no `player_id` (`tracking/_snapshot.py:114`). The numbers become text: `"0"`, `"1"` and so on. An id that the caller gives stays as it is, until cycle 2 changes the declared schema (point 4 of section 6).

**Two public functions write a real id over a made one:** `keeper_identity.apply_actor_identities_to_frames` and `apply_keeper_identities_to_frames`. `run_tracking_features` calls the second one. If they stay as they are, a caller with whole-number ids gets a column of numbers and texts. **So they write text where the column holds text.** Measured on one snapshot of four players, both pandas:

| Ids of the caller | `player_id` in 4.166.0 | With the made text ids alone | With this change |
|---|---|---|---|
| whole numbers | `Int64`: 77, 1, 2, 902 | mixed: 77, `"1"`, `"2"`, 902. `to_parquet` and `sort_values` raise | text: `"77"`, `"1"`, `"2"`, `"902"`. Both work |
| text (the bridge) | mixed: `"77"`, 1, 2, `"902"`. `to_parquet` and `sort_values` raise | text | text. Both work |

So the change also repairs a fault of today for a user of the bridge. A category of text ids still takes a number beside its texts, as in 4.166.0. No frame of the library has a category there (by code).

### 3.4 `corners`

The check stands at the head of each public function that takes an id: `identify_corners`, `add_corner_windows`, `FrameSnapshots` (its constructor and its team argument), `compute_corner_run_encoding`, `add_corner_gk`, `compute_corner_gk_coverage`, `compute_corner_chance_quality`, `aggregate_chance_quality_by_feature`. The trial has these nine. Two more get it: `cluster_corner_routines` and `compute_corner_routine_features`. They compare no id, but they give the id column on to the next step. `reflect_corners_to_canonical_side` reads no id and gets none. The imports of `id_compat` go from the package.

**Each table that `corners` gives is in the form too,** so the next step of the package takes it. One function needs a line for that. `compute_corner_run_encoding` builds its table from rows. If the game of each corner is `nan`, pandas makes `float64` of the column. So the function gives its table to the adapter at its end. The adapter leaves a table that is in the form as it is (0.05 ms for a table of 12 corners, measured). No other function of the package makes such a column (measured: 35 forms of an id column, each output, both pandas).

**Each place that joins, groups, looks up or tests an id,** with the answer for a missing one:

| Place | A missing id | Against 4.166.0 |
|---|---|---|
| `_windows.py`, the token of a `gi` table by game, period and time (a dictionary) | a missing game finds a missing game | equal, for each of the 9 pairs of marks. The trial had 3 of 9; one line repairs it |
| `_windows.py`, the frames and the contacts of the corner's game | a missing game shows no row | equal for `nan` and `pd.NA`. **`None` changes:** 4.166.0 read the rows of all games there, and raised for contacts of two games. It now reads as the two other marks |
| `_windows.py`, a contact of the kicker | an unknown kicker is no contact's player | equal |
| `_windows.py`, the pictures of the corner's team (StatsBomb 360) | a corner or a picture row with no team has no picture | equal |
| `_windows.py`, the team of the winner, by the player of the contact | a contact with no player gives a winner with no team | equal |
| `_effectiveness.py`, the game of a corner among the games of the actions | no game, so no shot counts | equal |
| `_effectiveness.py`, the join of the chances to a feature table | a missing game joins a missing game | equal, for each of the 9 pairs |
| `_encode.py`, the rows of a team in a period (the index of `FrameSnapshots`) | a missing team has no snapshot | equal |
| `_encode.py`, the join of a team's players at two times | a missing player joins a missing player | equal |
| `_encode.py`, the direction of a team in a period (a dictionary) | a missing team has no direction | equal |
| `_identify.py`, the order and the number of the corners of a game | a corner with no game raises `IntCastingNaNError` | equal |
| `_identify.py`, the join of the `gi` table | the step before raises | equal |
| `_identify.py`, the last possession before a corner, by game and period | an action with no game is in no group | equal |
| `_identify.py`, the possession of the corner's event | a corner with no event id has none, so it has no first touch from it | equal |
| `_keeper.py`, the actions of the other team after a corner | an action with no game or team is none. For a corner with no game or team the answer is not known, and it is never `none` | equal on pandas 3. **On pandas 2 it changes:** 4.166.0 raises a `TypeError` for a corner with no team, with each mark. It then gives a table, as on pandas 3. The operator in place of `.ne` does it |
| `_keeper.py`, a corner table with several games, and the frames of each | the corners with no game are one group, and it has no frames | equal |
| `_keeper.py`, the picture of the corner's event (StatsBomb 360) | a corner or a picture row with no event id has no picture | equal |
| `_keeper.py`, the keepers that are not of the corner's team | a keeper row with no team counts as one of the other team. With both keepers there the answer is `keeper_ambiguous` | equal |
| `_keeper.py`, the count and the places of the keepers, by player | a keeper row with no player counts as no player. With no other one the answer is `keeper_ambiguous` | equal |
| `_keeper.py`, the attackers near the keeper, by the corner's team | an attacker row with no team is no attacker. The count leaves it out, so it can say 0 | equal |
| `_keeper.py`, the places of the attackers, by player | an attacker row with no player has no place. The count leaves it out, so it can say 0 | equal |
| `_keeper.py`, the coverage of each match | the corners with no game are one row | equal |

**Three kinds of code are not in the list, each by its ground:**

- A column that a function gives on to its output, as in `_routines.py`. No row is chosen by it. The mark stays (point 3 of section 6).
- `drop_duplicates` before a place of the list (`_windows.py` one time, `_encode.py` two times). It makes the search shorter, and the place of the list gives the answer.
- A call of a function outside `corners` that reads an id. These are the seven: `group_rows`, `first_contact_in_window`, `ball_gap_samples`, `acting_team_attacks_rtl`, `one_direction_by_period`, `_chronological_order`, `time_range`. They stay tolerant (2.3).

**Measured:** a missing id went into each id column of each input of the seven steps from `identify_corners` to `aggregate_chance_quality_by_feature`, with each mark, in each row or in each third row. Four matches with planted corners and shots (DFL, SkillCorner, GS, StatsBomb), three of them with claims, make 1,542 cases. The second trial gives the answer of 4.166.0 in 1,527 of them on pandas 3 and in 1,509 on pandas 2. The others are the two changes of the list and no more: 15 are the game `None`, and 18 are a corner with no team in the matches with claims, on pandas 2. The 24 cases of `identify_corners` with no game raise in both.

### 3.5 The files outside that must move with it

**Measured:** 17 test files outside `tests/corners` ran on the trial copy (pandas 2.3.3): 9 whole files, and the cases of `corners` in 8 more. 61 cases in 9 files were red. In each one the check refuses the whole-number ids of the test. The last row comes from the second trial.

| File | Red cases | What changes |
|---|---:|---|
| `tests/spadl/test_restart_kicks.py` | 8 | its made frames spell the game `7`. The case "number ids" asks for an equal table; it then asks for the refusal |
| `tests/invariants/test_action_with_no_time.py` | 6 | two answers give the made actions to `corners`: the adapter there |
| `tests/scripts/test_train_corner_routines.py` | 2 | one made match with the game `7`. This file is not on the list of the trial |
| `tests/test_whole_microseconds.py` | 1 | made frames |
| `tests/spadl/test_goal_with_no_time.py` | 1 | made corners and actions |
| `tests/test_scale_guards.py` | 3 | made frames |
| `tests/sb360/test_axis_locks.py` | 10 | two calls in `tests/sb360/_entries/_boundary.py`: the adapter there. With it the 12 cases pass and no row of the lock file changes (measured) |
| `tests/id_gate/test_id_gate.py` | 5 | section 7 |
| `tests/id_gate/test_missing_value_gate.py` | 25 | the same five functions; the typed inputs of section 7 |
| `tests/tracking/test_keeper_placement_helpers.py` | 1 | not of `corners`: it asks for the number 902 after a stamp of 3.3. It then asks for the text (measured, second trial, both pandas) |

`tests/test_numeric_text_sites.py`, `tests/test_metric_contracts.py`, `tests/scripts/test_validate_corners.py`, `tests/scripts/test_validate_corner_gk.py` and the `corners` cases of `tests/test_add_star_purity.py` stayed green.

**The three scripts of the corners.** `train_corner_routines.py` reads the selection `corners`. It has no GS match, and the check takes the stored tables of the three other providers as they are (measured on the committed matches, both pandas). `validate_corners.py` reads no staged table. It loads matches with `pining_source`, and the loader makes the actions with the bridge (by code). So it gets text, for GS too. These two do not change. `validate_corner_gk.py` reads the staged GS actions: section 5.

## 4. The public behaviours that change

| Call | 4.166.0 | After | What the caller must do |
|---|---|---|---|
| `bridge.to_actions`, GS and Wyscout, `original_event_id` | whole numbers in an `object` column | text | A join to own whole-number event ids: give the own table to the adapter |
| `snapshot_to_tracking_frames` with no `player_id` in the snapshots | `Int64`, 0, 1, 2 … | text in an `object` column | A join to own numbers from the row order: make them text. **A tie by the lowest player id can go to another player:** as text `"10"` comes before `"9"`. Measured on a made snapshot: two players at 1 m from the ball, rows 9 and 10. `infer_ball_carrier` gave the player 9, and it now gives `"10"`, who is of the other team. The bridge gives text ids already, so its frames do not change. A caller that needs the old answer gives its own ids |
| `apply_actor_identities_to_frames`, `apply_keeper_identities_to_frames` and `run_tracking_features(identity="roster")` on frames with text `player_id` | a whole-number id goes in as a number, beside texts | it goes in as text | Compare the stamped id with text |
| A function of `corners` with whole-number, `Int64` or nullable `string` ids | works | `TypeError` that names the adapter | `to_typed_ids` one time for each table, at the edge |
| `gi=`, `possessions=` or `contacts=` with whole-number ids | joins | `TypeError` | the same. `detect_ball_contacts` keeps the form of its frames |
| Two tables that spell one game as `7` and `"7"` | one game | `TypeError` | the same |
| `FrameSnapshots.nearest(team_id=7)`, and `shown`, `canonical`, `canonical_pair` | finds team `"7"` | `TypeError` | give text |
| An empty contact table with an `Int64` column `player_id` | works | `TypeError` | the adapter |
| A function of `corners`, and a table whose id column has no id and a number dtype or a time dtype, or `NaT` in an `object` column. `corners.assign(game_id=np.nan)` makes one. A table with no rows can have one too | works. Two merges raise a `ValueError` for some of these tables | `TypeError` | the adapter. The answer is then that of today, where there is one |
| **The row order of `identify_corners`, and of each step after it,** for a caller who had whole-number games | games in the order of the numbers: 9, 10 | in the order of the text: `"10"`, `"9"`. A user of the bridge has this order today | Set tables side by side by `game_id` and `corner_id`, never by the place of a row |
| `add_corner_windows`, a corner whose `game_id` is `None` | reads the rows of all games; `ValueError` for contacts of two games | reads no row, as for `nan` and `pd.NA` today | nothing for a table of the bridge: it has no missing game |
| `add_corner_windows`, a missing game with another mark than `nan`, `None` and `pd.NA` in each table (`NaT`, for example) | `first_possession_time` is missing | after the adapter, the value for each other mark of a missing id | nothing |
| `compute_corner_run_encoding`, games that are all `nan` | the output has `game_id` as `float64` | as `object`. The ids stay missing, and no value changes | nothing |
| `add_corner_gk` with `actions` and a corner with no attacking team, on pandas 2 | `TypeError` | a table. That corner has no named intervention, as on pandas 3 today | nothing |
| `identify_corners`, `original_event_id` in the output | text, missing is `pd.NA` | as the actions give it; missing has the mark of the actions, or `nan` on pandas 3 | read a missing id with `isna()` |

**No change:** text ids, with the default text dtype of pandas 3, and a category of text ids. All other columns and all values, but for the tie above.

**The callers by the source of their tables** (measured, but the last two rows):

| The tables come from | The caller |
|---|---|
| the bridge: DFL, SkillCorner, StatsBomb, GS, Wyscout | nothing. For GS and Wyscout only after 3.2; before it the check refuses the event id |
| the store of the staged matches, read with the shared reader | DFL, SkillCorner, StatsBomb: nothing, both pandas. GS: section 5 |
| a converter called directly, or a stored table with number ids | the adapter, one time for each table (by the trial) |
| `corners` output joined to a caller's own number ids | the adapter on the own table (by code) |

**The consumers outside this repository:**

| Consumer | What it uses | What it must do |
|---|---|---|
| The lakehouse, at its commit 499804d6 (counts by the supervisor, a search for names) | No call of `corners`, no import of the bridge. One call of `snapshot_to_tracking_frames` (`src/analytics/action_context/enrich.py:645`), with a text `player_id` in its snapshots. One call of `apply_actor_identities_to_frames` (`src/ingestion/gk_decision_writer.py:180`), for frames with an `is_actor` column. The GS converter directly, and it makes the event id text itself | **Nothing in this cycle**, with form A of point 4. Its pin is `silly-kicks>=4.133.0,<5` |
| The same, later | It imports `same_id` and `ids_equal` from `id_compat` (`src/ingestion/gkdv_writer.py:132, 149`) | A change before cycle 9 |
| The owner's corner analysis (a search for names by the supervisor; it was not opened for this spec) | The current version has no call of `corners`. Older script files call `identify_corners` and `add_corner_windows` with tables of their own readers | Nothing for the current version. An older script that runs with the new release: the adapter |

## 5. The store of the staged matches

**Measured, on the committed GS match (216 actions, made data):**

- The writer stores `original_event_id` of GS as **int64**. With the change it stores **text**. The other 21 columns are equal, and so are the ids when they are read as text.
- So the bytes of a GS action file change. A match made two times gives equal bytes.
- **64 files change** (counted in the upload records of 4.166.0): the action files of the 64 GS matches in `tc3`. No frame file changes. `corners`, `xshot115` and `xshot17` have no GS file, and `sb360` is StatsBomb alone.
- **`xcross_probe`** has two GS matches. Their actions and frames have the bytes of two matches of `tc3` (measured). Today it also has a shot file for each of them, with rows of the actions, so these two change too. The campaign cycle ends that layout and its script (its spec, `repackage.py`).
- No staged file of DFL, SkillCorner or StatsBomb changes. The staged sets hold no Wyscout match.

**Who reads the event id of GS** (by code): no trainer. `validate_corner_gk.py` reads the GS actions of `tc3` as its pool and gives them to `identify_corners`. A strict `corners` refuses the stored int64, so this driver fails at its first GS match, if nothing else changes. `build_cross_definition.py` asks only if the id is missing.

**The ways.** The owner chooses one in point 7. The recommended one stands first.

| Way | What is done | Price | From the merge of this cycle on |
|---|---|---|---|
| **2b. The one shared reader gives text.** | `_driver_sources.read_dataset_parquet` gives each staged table to the adapter. Eight scripts read staged tables past it today; they use it too | 26 lines in, 26 out, in 9 files (measured). No test changes for it. No staging, no upload, no commit of its own, no gate | Each trainer, its comparison tool and each measure script reads text, from the bytes that the campaign cycle stored |
| 2. One driver converts | `to_typed_ids(actions)` in `validate_corner_gk.py` | 2 lines (estimate) | This driver reads text. Each other job reads the GS event id as int64. Each later cycle adds such a line for its own scripts |
| 1. The store is made again | The store is staged again with the library of this cycle, and its record changes | One staging run of the whole store (campaign spec 5.4: 42 min, computed). 64 of its 3,810 files change. An upload of a new revision: up to 41 GB kept on the Hub (campaign spec, section 11). New stage tokens for each selection. A second commit, for the record of the data. **Six gates of the owner:** staging, upload, commit, push with a pull request, merge, and the delete of the old copy. Its time of upload is not measured here, and the choice does not rest on it: the way needs six gates, and way 2b none | **`validate_corner_gk.py` fails at its first GS match until the new store and its record are on `main`.** After that a fit reads text |
| 3. The bridge change waits | `original_event_id` of GS stays a number until the cycle that moves the readers of GS actions | 0 lines in the store. The first promise of section 1 does not hold for GS. The line of way 2 is needed too. The bars of 9.3 and 9.5 change: GS then needs the adapter, and "no adapter" and "0 refusals" hold for the other providers alone | as today |

**What way 2b changes in the jobs (measured, second trial):**

- **The tables.** The bridge tables of the four providers went through the writer with 4.166.0 and through the reader with the change. Of 9 tables one column of one table differs: the GS event id, int64 to text, with the same digits. The check takes all 9. The step takes 0.1 to 3.2 ms for each table. Both pandas.
- **A report.** `validate_corner_gk.py` ran on the made store of its tests, with a GS file whose event ids are int64. Its `metrics.json` is byte-equal to the one of 4.166.0 (106,788 bytes, pandas 2.3.3). The same file without the step is refused, so the run shows what it must.
- **The tests of the jobs.** 32 test files ran on one copy with all changes (pandas 2.3.3): 28 that stage a table for a job, and 4 of the measure scripts. 473 cases pass, 2 are skipped, and 6 slow cases did not run. 2 fail: those of `test_train_corner_routines.py` that 3.5 names.

**The eight scripts.** The rule of ADR-128 is that a staged file is read by the shared reader alone. These read it with `_parquet_bytes.read_parquet_file`:

- the comparison tool of a refit, in five files: `train_ghost_gk.py`, `train_ghost_outfield.py`, `train_gk_retention.py`, `train_receiver_model.py` and `_two_arm_trainer.py`;
- three measure scripts: `check_stage1_argmax.py`, `measure_box_constant_delta.py` and `measure_f1b_feature_delta.py`.

If they stay, a trainer and its own comparison tool read one GS file in two forms, and 2 cases of `test_train_receiver_model.py` are red for it (measured). With the shared reader both read text, and the 2 cases pass as they are. The change is one name for another: 24 lines in, 25 out.

**What still reads a staged file past the shared reader** (by code): `repackage.py` rewrites a data set, and the campaign cycle ends it. `_driver_sources.py`, `hf_jobs/datasets.py` and `_corpus_visibility.py` read the schema of a file, or one column that is no id (`source_provider`, `visibility`). All other calls of `read_parquet_file` read the output of a script or a committed fixture. The scripts under `docs/research` are the records of finished studies, and they stay as they are.

Ways 2 and 2b leave the stored bytes at 51003473. A later staging for another reason then changes the 64 files too, and the record of that day must say so.

## 6. The points of the owner's yes

The first form of each point is the recommended one, for each of the nine points.

**1. The name and the place of the module.**

| Form | Price |
|---|---|
| **A. The gold standard: `silly_kicks/typed_ids.py`, a public module of its own.** It is what stays after cycle 9, so a caller changes its import one time | 75 lines (measured in the trial), one name in the list of modules of the C4 test and one in the list of files of the example test |
| B. Two functions more in `silly_kicks/id_compat.py` | No new file. That module goes in cycle 9, so each caller of the adapter changes its import again then |
| C. In `silly_kicks/bridge.py` | `corners` then imports the bridge, and with it pyarrow and five converters, to read a table. The import time is not measured |

**2. What the adapter converts and the check reads.** The trial has a list of eight columns, and it reads each of them that the table holds. The code of the library holds 46 names that end with `game_id`, `team_id` or `player_id` (measured; a few of them are no column).

| Form | Price |
|---|---|
| **A. The gold standard: a rule by name, and a test that finds what the rule does not read.** An id column is a column whose name ends with `game_id`, `team_id`, `player_id` or `original_event_id`. Both functions read each such column of the table. The rule alone is not enough: see below. The test reads the source of each strict package. Each name there that ends with `_id` is read by the rule, or it stands on a written list of number ids. A new name in neither is red | 75 lines for the module (measured, second trial). The test: about 12 lines (estimate). The 318 tests of the trial pass with it on both pandas, alone and with form A of point 3 (measured). It takes and refuses the same bridge tables as the list (measured). A table is refused also for a column that the function never reads: `gi` with a whole-number `player_id` |
| B. The list of the trial, each column of it that the table holds | Each later cycle makes the list longer. A column that nobody added passes as a number, with no refusal |
| C. Each check names the columns that its function reads | Nine lists. The `gi` case passes. A function that later reads one more column must name it, or number ids match nothing in silence |

**What the rule does not read** (measured). 115 names with `_id` in the library have another ending. 19 of them are numbers of the library, 69 are codes and other native ids of a provider (a season, a stadium, a kit), and one is the ending `_id` alone, in code that puts a name together. **The other 26 hold an id of a person, a team, a game or an event,** and the rule passes a number there. This table has the 26. For 49 of the 69 the committed SkillCorner match has values, and none of them is an event, a player, a team or the match. The others were sorted by their names and their schemas, and so was `counterpart_id`:

| Package | Names | Cycle |
|---|---|---|
| `corners` | none. Its 6 other names are number ids: `action_id`, `frame_id`, `period_id`, `type_id`, `corner_id`, `cluster_id` | 1 |
| `spadl`, `bridge.py`, `ingest`, `providers` | `match_id`, `_sk_match_id`, `game_ref_id`; `event_id`, `game_event_id`, `possession_event_id`, `associated_player_possession_event_id`, `associated_off_ball_run_event_id`, `targeted_passing_option_event_id`, `affected_line_breaking_passing_option_id`, `decision_id`; `person_id`, `counterpart_id`, `player_in_possession_id`, `player_targeted_id`, `possessor_id` | 2 |
| `coordination`, `gk_decision`, `territorial_defense` | `player_a_id`, `player_b_id`, `team_a_id`, `team_b_id`; `keeper_id`, `possessor_id`, `decision_id`; `defender_id` | 3 |
| `calibration` | `match_id` | 5 |
| `tracking` | `receiver_id`, `intended_receiver_id`, `candidate_id`, `_match_id` | 6 to 8 |

So a cycle that makes a package strict adds its names to the rule, or to the list of number ids. It cannot forget one, because the test is red until it does. **One limit stays:** the test reads the names with `_id` alone. An id can stand in a column with another name: `keeper` in the output of `gk_decision` (cycle 3), `tackle_winner` and `tackle_loser` of sportec (cycle 2). The spec of each cycle names these for its packages, by a search in the column lists of `metric_contracts` and of the schemas.

**3. The mark of a missing id.** The bridge gives three marks today: `nan`, `None` and `pd.NA`. The mark depends on the provider, the table and the pandas version; the SkillCorner actions hold two of them in one column on pandas 3 (measured).

| Form | Price |
|---|---|
| **A. The gold standard: a missing id has any mark, and an output keeps the mark of its input.** The adapter gives `nan`, as the bridge does for its actions; the adapter of the trial gives `pd.NA`. The rule of 3.1 and the list of 3.4 give each mark the same answer | 7 lines in and 2 out in `_windows.py` (measured, second trial), and about 25 lines of tests (estimate). One output changes: `original_event_id` of `identify_corners` had `pd.NA`. Two answers for a missing id change (section 4) |
| B. Each output has one mark | A line in each function with an id in its output |
| C. The bridge and the adapter give one mark, and the check refuses another | The mark does not live through a stored file: the same frame column has `None` on pandas 2 and `nan` on pandas 3 (measured). So each reader of a stored table must convert, also our own jobs |

**4. The given ids of `snapshot_to_tracking_frames`.**

| Form | Price |
|---|---|
| **A. The gold standard: the made ids become text now, and the given ids stay as they are until cycle 2.** The schema of the frames declares whole numbers, and cycle 2 changes that schema for each producer in one step | 2 of 359 cases in 23 test files change: one asks for the numbers 0 to 3, one for the number of a stamped keeper (measured, pandas 2.3.3, second trial). The two functions of 3.3 that write a real id get 9 lines in and 2 out (measured), so that no column holds numbers and texts. The lakehouse call gives a text `player_id`, so its frames do not change |
| B. Each id becomes text now | 6 cases of 360 in 3 files change (measured, pandas 2.3.3). The function then contradicts the declared schema for one cycle. The one call of the lakehouse gets another id type |

**5. What the text of the GS event id says.** The typed table `events` has the id `"<game event>:<possession event>"`. The actions have the game event alone.

| Form | Price |
|---|---|
| **A. The gold standard for this cycle: the text of the same number.** Only the type changes. ADR-154 point 5 says that one event can have two actions, and it stays true | 2 lines in, 1 out in `bridge.py` (measured, second trial) |
| B. The id of the typed table. An action then joins to its row of `events` by plain `==`. This goes further | Each stored GS event id gets another value. The lakehouse joins on the column (`fct_shot_psxg.sql:207`, `fct_xg_predictions_v2.sql:63`). It is a change of an identifier, and no reader in this repository needs it. The size is not measured |

**6. The records.**

| Form | Price |
|---|---|
| **A. The gold standard: ADR-155, "a calculation reads one id form", with the order of the nine cycles. ADR-019 and ADR-142 get a line that names it.** ADR-019 decides the opposite: tolerance at each compare | One file, 60 to 80 lines (estimate), and about 4 lines in the two others |
| B. An amendment of ADR-019 alone | About 20 lines (estimate). The record then holds two opposite rules for eight cycles |

With it, two texts change that need the owner's word:
- **`TODO.md`, the line "The game-key class".** It asks for a check of each place and one shared mechanism. It becomes the list of the cycles 2 to 9, in one line.
- **`AGENTS.md`, the id bullet.** It gets the strict packages. The file has 2 bytes left below its ceiling (measured), so the bullet gets shorter elsewhere by the same amount. The ceiling stays.

**7. The staged GS files.** The ways of section 5, with their prices there.

| Form | Price |
|---|---|
| **A. The gold standard: way 2b, the one shared reader gives text.** It gives the most for the smallest price: each script of ours that reads a staged table gets the one form at the edge, as your direction asks, and no later cycle needs a line for it. The stored bytes stay | 26 lines in, 26 out, in 9 scripts, and no test case changes (measured). A reader outside this repository still sees int64 in 64 files |
| B. Way 2, one driver converts | 2 lines (estimate). Each later cycle adds a line for its scripts |
| C. Way 1, the store is made again. This goes further: the bytes hold the form too | Six gates, a staging of the whole store and an upload. One driver is broken from the merge until the new record |
| D. Way 3, the bridge change waits | The first promise of section 1 does not hold for GS |

**8. The release.**

| Form | Price |
|---|---|
| **A. The gold standard: 4.167.0, a minor release with `feat!` and a notice of the changed behaviours.** The last ten releases were minor, also those with a break (4.166.0). It reaches a caller with the pin `<5` | One gate for the tag. A caller with number ids at `corners` gets a `TypeError` that says what to do |
| B. 5.0.0 now | By the strict reading of semantic versions it is right. The lakehouse pin `<5` then keeps it out, also from each later repair, until that pin changes. Eight more breaking cycles follow |
| C. No release before cycle 9, and then 5.0.0 | One break for a caller, at one time. Eight merges stand on `main` with no release |

**9. The id gate, with its rows.** The changes stand in section 7.

| Form | Price |
|---|---|
| **A. The gold standard: a strict package stays in the gate, and the gate asks for the refusal.** 49 cases go on to prove an equal result, and 24 prove that the check stands | About 25 lines (estimate). One row of `still_red.txt` goes, its ceiling goes from 59 to 58, and two pinned counts move |
| B. A strict package leaves the gate | About 3 lines (estimate). The 49 equal cases go too: a missing id, a category, two games in one table. Nobody then sees if a check goes |
| C. The gate stays as it is, and its five entries of `corners` go to the list of refusals | The entries stand as red for eight cycles. That list is for a place that waits for a repair, and these do not |

## 7. The id gate

The gate gives each public function other spellings of its ids and asks for an equal result. A strict function refuses them. **Measured on the trial with typed inputs, equal on both pandas: the five functions of `corners` that the gate can call all run.** They have 73 cases. 24 are refusals of the check, and the other 49 are equal.

| Kind of case | Refusals |
|---|---:|
| One id spelled two ways in one call: `2-game`, `2-team`, `2-player` | 5, 4, 3 |
| A `string` column with `pd.NA`: `pdna-game`, `pdna-team`, `pdna-player` | 5, 4, 3 |

With the whole-number inputs of today none of the five runs, because the first call is refused.

**The change of the gate:**

1. A set of strict packages, with one member now: `silly_kicks.corners`. Each later cycle adds its own.
2. `_inputs.resolve` gives an entry of a strict package typed tables. The input builders inside it get them too: one builder calls `identify_corners`.
3. `by_contract` takes a refusal at `typed_ids.py` as the contract, for the two kinds of cases above and for a strict package alone.
4. **For a strict package these cases must refuse.** An equal result is a red case.
5. One input for the parameter `table` of the adapter. The adapter takes a table, so it enters the population. Its 17 cases are equal (measured).

**What holds which check.** The gate changes the first table of a call alone (by code), and it can call 5 of its 11 entries of `corners`. So it proves the refusal for these 5 and their first table. The new `tests/corners/test_id_form.py` holds the rest:

- One case for each table of each function that has the check: 19 cases (measured, second trial), and one for the team argument of `FrameSnapshots`.
- **A test that no function is left out** (about 8 lines, estimate). It takes the entries of a strict package from the population of the gate. Each one has a case in that file, or it stands on a written list of functions that read no id. Now that list has one name: `reflect_corners_to_canonical_side`. An entry in neither is red.

**The rows:**

| List | Row | Change |
|---|---|---|
| `still_red.txt` | `identify_corners` / `2-game` | goes: 59 to 58 rows. The ceiling goes to 58. It is one of the 42 rows that the owner kept for this clean-up |
| `not_yet_exercised.txt` | 6 of `corners`, 1 of `snapshot_to_tracking_frames` | stay: the gate has no input builder for them (measured). `test_id_form.py` holds their checks |
| `missing_value_line_b.txt` (2), `missing_value_not_called.txt` (7) | stay | They speak of a missing period or time |

**The two other gates pin a count of cases, and both counts move** (measured on the trial, both pandas, with points 2 and 5):

| Gate | Cases | Entries with no case | Why |
|---|---|---|---|
| `test_missing_value_gate.py` | 944 to 946 | 14, the same | 2 cases of the adapter. The 16 of `corners` stay, and they pass |
| `test_key_spelling_gate.py` | 665 to 659 | 12 to 15 | It spells whole-number keys alone. 7 cases of `corners` go, 1 of the adapter comes |

So the key gate says less about `corners`. The refusals of point 4 stand in its place.

## 8. The files that the campaign cycle also touches

Read in its spec of 2026-12-29, round 4, e3c0529a9d25d76f. It changes 0 lines of the library and of the three corner scripts.

| File | The campaign cycle | This cycle |
|---|---|---|
| `scripts/_loader_pining.py` | the loader keeps its lists | nothing. Its two lookups by the event id read text already (by code, lines 692 and 836) |
| `scripts/_driver_sources.py` | not named with a line | form A of point 7: 2 lines in, 1 out |
| The eight scripts of section 5 | not named | form A of point 7: 24 lines in, 25 out |
| `scripts/validate_corner_gk.py` | its proof run reads the new store with this driver | nothing with form A of point 7. Form B: 2 lines |
| The lock and the entries of the data sets | written new | nothing with form A of point 7. Form C writes them |
| `docs/c4/architecture.dsl` and its page | one relation | the text of the relation from `corners`, if `/c4` finds it wrong |
| `TODO.md` | a row is a point of its own yes | one line |
| `CHANGELOG.md`, `AGENTS.md` | not named | a release entry, one bullet |

The branch of this cycle starts after that merge, so a shared file has no conflict. If the owner wants the build before that merge, the rows above are the places to look at.

## 9. The tests and the proof

1. **Tests first, and each is seen to fail:** the adapter and the check (the trial has 45 lines); each public function of `corners` with a wrong form (41 lines); GS and Wyscout event ids as text; the made ids as text, and a stamp on them; the shared reader of the staged tables, and the comparison tool of a trainer against its trainer; the gate with a strict package, and one planted check that is taken away.
2. **The marks of a missing id.** Each function of the list in 3.4 gets each mark, and two tables get two different marks. The CI has no second library, so the test holds the answers of 4.166.0 as written values. For the two answers that change (section 4) it holds the new ones.
3. **The chain on the committed matches, with planted corners.** Read, bridge, contacts, and the steps of `corners`, for DFL, SkillCorner, GS and StatsBomb, on both pandas. The branch against 4.166.0, by a script outside the repository. The bridge tables go in with no adapter. Bars:
   - each table is equal, but for the marks of `original_event_id`;
   - each provider has at least one corner, and the columns with a value are not fewer than in the table of section 1. A run with less proves nothing and does not pass.
4. **Wyscout:** the made match of the tests. The check takes the actions as the bridge gives them.
5. **The standing sample, one count on real corners:** 30 SkillCorner, 7 DFL and 10 GS matches, and the 10 stored StatsBomb matches of the actions cycle. The chain under 4.166.0 and under the branch. Bars:
   - 0 refusals, and 0 different values when ids are read as text;
   - **each provider has corners.** The report gives their count, and for each table the columns that hold a value;
   - over the three providers with tracking, at least one corner has a winner, a keeper place at the kick and a run that is not zero. If one of these is absent, the count is no proof, and the supervisor hears it.

   It runs on the DGX. The tree of the branch goes there as a copy over `ssh` into `~/sk-extra/`: no push. The command, the matches and the time of a first match go to the supervisor before the run. No run over the whole corpus.
6. **The stored form:** the committed match through the writer and the shared reader, for each provider, both pandas. Bar: the check takes each table.
7. **No fit.** No stored training row changes: the frames and the other columns are equal, and no trainer reads the event id (by code). The two corner models read no id.

Local runs name the changed and the new test files alone, on pandas 2 and pandas 3.

## 10. The order, and the gates of the owner

| Step | Act | Gate |
|---|---|---|
| 1 | Reviews of this spec by A, B and the supervisor | **Gate: the spec, with the forms of section 6. The yes also covers the one count of 9.5 on the DGX, with its copy of the tree** |
| 2 | The plan, and its reviews | |
| 3 | The campaign cycle merges first. It stages from 51003473, and its proof compares hashes | its own gates |
| 4 | The branch off `main`. The build, tests first | |
| 5 | The chain (9.3, 9.4, 9.6) and the count (9.5) | its gate is in step 1 |
| 6 | The guards of the repository, once, by path (149 files with a guard at the last count). Lint and types | |
| 7 | Reviews of the build by A, B and the supervisor | |
| 8 | `/final-review` and `/c4`, each with a written record | |
| 9 | The full CI on a throwaway draft | **Gate: commit, push and draft** |
| 10 | The commit of the tree that the CI ran on. The question names the lines by group | **Gate: commit** |
| 11 | The push and the pull request | **Gate: push and pull request** |
| 12 | The merge, when the CI is green | **Gate: merge** |
| 13 | The tag, and with it the release on PyPI | **Gate: tag** |
| 14 | Form C of point 7 alone | **Six gates: staging; upload; commit; push with a pull request; merge; the delete of the old copy** |

**If a file changes after step 9, the full CI runs again on the new tree.** That is a new question to the owner. The commit never holds a tree that had no full CI run.

An answer is used up by its act. A red in step 5, 6, 8 or 9 stops the line, and the supervisor hears it first. **No merge of this cycle is planned before that of the campaign cycle.**

**One commit.** Form C of point 7 needs a second one, for provenance: the record of the data names the commit that made them.

## 11. The size

**Lines in / out. "Measured" is the second trial, or the trial where it did not change.**

| Group | Part | Lines |
|---|---|---|
| Library | `corners`, 7 files | 71 / 61 (measured) |
| | `typed_ids.py` | 75 / 0 (measured) |
| | `bridge.py` | 2 / 1 (measured) |
| | `tracking/_snapshot.py` | 2 / 3 (measured) |
| | `keeper_identity.py` | 9 / 2 (measured) |
| | `_version.py` | 1 / 1 (estimate) |
| Tests | `tests/corners`, 9 changed files | 47 / 55 (measured) |
| | `test_id_form.py`, `test_typed_ids.py` | 86 / 0 (measured) |
| | the marks: 25; the stamps: 10; the reader: 8; no function left out: 8; the names of a strict package: 12 | 63 / 0 (estimate) |
| | the seven files of 3.5 outside the gates that a strict `corners` changes | 29 / 18 (estimate) |
| | `test_bridge_actions.py`, `test_snapshot.py`, `test_keeper_placement_helpers.py` | 7 / 4 (estimate) |
| | the id gate | 25 / 5 (estimate), and 0 / 1 in `still_red.txt` |
| Scripts | `_driver_sources.py` | 2 / 1 (measured) |
| | the eight scripts of section 5 | 24 / 25 (measured) |
| Docs | ADR-155; lines in ADR-019, ADR-142; `corners.md` (4, measured), `ingest.md`, `id-compat.md`, the three how-to files of 2.2, `PRIVATE_CONSUMERS.md`, `CHANGELOG.md`, `TODO.md`, `AGENTS.md` | 133 to 173 / 13 (estimate), without spec and plan |

**The sums:** library 160 / 68, tests 257 / 83, scripts 26 / 26, docs 133 to 173 / 13. Of the library 159 / 67 are measured, and of the tests 133 / 55.

**The counts that stop the build.** They are net, by group: library more than 110 (the sum is 92), tests more than 204 (the sum is 174). Above one of them the build stops, and a question goes to the owner. **The dry run of the plan has 93 and 204.** The stop of the tests was 200. The owner chose the rule of 3.1 on 2026-12-30 with 94 lines for the library and 201 for the tests. Round 6 has three lines more in the tests, and the owner decides them with this round. One line more in one of the two groups is a new question to the owner.

**What the size does not hold:** `uv.lock` follows the version by its tool. The C4 page is made by a tool if its text changes.

## 12. Risks

1. **A caller of `corners` with number ids breaks at the update.** It gets a `TypeError` that names the one call that repairs it. The lakehouse has no such call.
2. **Two logics run side by side until cycle 9.** The strict package calls four tolerant places. They read text rightly, so the results are equal (measured on four providers with planted corners; section 1 says which columns hold a value).
3. **A rule by name reads a column that is no id.** Then the check refuses a right table. In the tables of the bridge there is none (measured).
4. **A compare that the rule of 3.1 forbids can come back in a strict package.** Then the answer depends on the mark, in silence. The test of each function with each mark, and with two marks in one call, is the guard.
5. **The base moves.** The campaign cycle merges first. The measures of this file are of 51003473. The chain and the gate run again on the branch, so an old number decides nothing.
6. **A staged match has an id column with no id and a number dtype.** The four committed matches have none (measured). The shared reader gives each table to the adapter, so a script goes on. The count of 9.5 shows each refusal.

## 13. Not measured

- The import time of form C of point 1.
- The time of an upload of the store in way 1.
- Values on real corners of a match with full tracking. That is the count of 9.5. How many corners its sample has for each provider was not counted.
- The run encoding on a committed match: 5 of its 83 columns hold a value there.
- The `corners` functions on a real Wyscout match: Wyscout has no tracking, and no match of it is in the repository. The id form was measured on the made match of the tests.
- The strict gate rule itself (points 1, 3 and 4 of section 7), the test of the names and the test that no function is left out. The inputs and the counts of the gate are measured, the rule is not built.
- The slow cases and the parity tests of the jobs with form A of point 7. The full CI runs them.

## 14. The sources

The result files lie in the scratch folder of this spec. `_lock` is pandas 2.3.3 and `_pd3` is pandas 3.1.2. The second column has the first 16 characters of each SHA-256.

| What | Source |
|---|---|
| the code, the tests and the docs | commit 51003473 (4.166.0). Read as text. No file of the clone changed |
| the trial on `corners`: lines, tests, the chain, the changed behaviours | `TRIAL_CORNERS.md` 2f20e8c930334cd0; `trial.diff` cdcb0a20390cb16b; `numstat.out` 1df9d05f3d3db737 |
| the second trial: its changes and its lines | `r2_patch.py` 4ff748ee013f631e; `r2_patch2.py` b3a20a3eff391772; `r2_patch3.py` 22461a7dbd04bf38; `r2_patch4.py` f5f7906e1a10ee23; `r2_numstat.out` df7750ac610bf25d; `r2z_tests.sh` bb48b3fe85a42add; `r2z_tests_lock.out` 43ae439a982ef6c3; `r2z_tests_pd3.out` 510d7ed8d483f7bd |
| the chain with planted corners, and the columns with a value | `r2_chain.py` 63123d66d0d52dd5; `r2_chain2.py` f9b49551e151ba53; `r2_chain2_lock_base.out` 399a3f1f6cec11c1; `r2_chain2_lock_new.out` cd30e531dd83691c; `r2_chain2_pd3_base.out` 52a60423be399d60; `r2_chain2_pd3_new.out` 1ff2faccc16adee1 |
| a missing id in each input of seven functions of `corners` | `r2_places.py` 8372b3ba5054b18f; `r2_places_lock_base.out` f81ed7098da02f2f; `r2_places_lock_new.out` 67faf9b07a646824; `r2_places_pd3_base.out` d2b338d738e84551; `r2_places_pd3_new.out` 9a0df8bdec5eda7a; `r3_places_sb.py` 6191d50aa512d2a1; `r3_places_sb_lock_base.out` f443750ca1388513; `r3_places_sb_lock_new.out` e9d4422053bc9f62; `r3_places_sb_pd3_base.out` 7a4a3de0894c9330; `r3_places_sb_pd3_new.out` 3b741a347d1dd831; `r3_keeper_team.py` 8388cd21a19afe20; `r3_keeper_team.out` 8e2bc564a705b321; `r4_attackers.py` 67d5660035e4dc86; `r4_attackers.out` f8dfaf0b6b450a2e; `r4_calls.py` 000be042c2806639; `r4_calls.out` 3ac0ecea132830e1; `r2_marks.py` 400932fe2d46e660; `r2_marks_lock_base.out` df2082df285acc79; `r2_marks_lock_r2x.out` 964fafb7f5eaed71; `r2_marks_pd3_base.out` 5295c8f3b9ba22db; `r2_marks_pd3_r2x.out` 2c545416f100bec8 |
| a tie by the lowest made id | `r3_tie.py` 665dc480e373c9be; `r3_tie.out` 8608d61f55c4c072 |
| the real id over a made one | `r2_actor.py` 6e15b1789f3dda77; `r2_actor_base.out` 19c007cd3d2c39ca; `r2_actor_new.out` ccfa1125f75dbdf6; `r2_actor_made.py` 1f15582a5a711d76; `r2_actor_made.out` c7b18d1cedd97c1f; `r2x_tests.sh` 5df8e7b2cc5cab7c; `r2x_tests_lock.out` bda58e6f06b8e048; `r2x_tests_pd3.out` 206f613f81ebaf04; `r2s_tests.sh` 88475030bfdac236; `r2s_tests_lock.out` cdd1700fd74dae49 |
| way 2b: the tables, the report, the tests of the jobs | `r2_store.py` 257efbfca4e1852a; `r2_store.out` a0ee87c3a9c515b7; `r2_report.py` 64518158b0f0164a; `r2_report.out` bc39d239d4db6dbc; `r2_nonempty.py` 10d5da17a0e6f981; `r2_nonempty.out` 18906ac8fc55320b; `r2_tests.sh` 1e60b1882efb77b4; `r2_tests_lock.out` 35bbbd731c403198; `r2b_tests.sh` e7c5e6f4a167d157; `r2b_tests_lock.out` 29bfe2881bb0f48a |
| the eight scripts with the shared reader (the copy `r3x`): the change, the lines, the tests of the jobs | `r3_patch5.py` d6913d08f54bb996; `r3_numstat.out` f12762ad9b79382e; `r3_tests.sh` f376172dd3af652f; `r3_tests_lock_a.out` 4cc7c092a816c5d5; `r3_tests_lock_b.out` ca28a7d576436b88 |
| the cut into cycles; the map of the id logic; the time of the canonical text | `CUT_ID_CYCLES.md` 21cb4046ec03b50c; `MAP_ID.md` 8fd6f002cef8a1ec; `speed_pd2.out` 45a0f3afb8f727d2 |
| the GS file of the store, with whole numbers and with text | `gs_store.py` 7eba6ff3efb1d00c; `gs_store_lock.out` 7b47073d28758bcb; `gs_store_pd3.out` 9a91c36bf3291730 |
| the forms of an id column that the check takes: the sweep against 4.166.0, and the two ways | `plan/forms/FORMS.md` 7210fed383e84080; `plan/forms/HASHES.txt` a1d2aeebc28383c8 |
| the rule of the text dtype: the lines, the tests, the chain | `plan/w5c_final/RESULT.md` 1a5edcc5f5927e7f; `plan/w5c_final/HASHES.txt` ced1a3317b963bb0; the sweep on the trial with the rule: `plan/r4/evidence/sweep.out` ee49b9ec58d241d4 |
| the two holes of round 5, and their repair: the forms, the outputs of `corners`, the tests | `plan/r5/evidence/sweep.out` f6a7aea63f8f7b1b; `plan/r5/evidence/out.out` a534fec120b0c86d; `plan/r5/EVIDENCE.md` has each other output |
| the count of the staged files by selection | the upload records of 4.166.0; `gs_files.py` e91877e5e097b2a2; `gs_files.out` c546057d4e40ede0 |
| the form of the Wyscout actions | `wyscout_form.py` 07852569f0f2e23e; `wyscout_lock.out` 95f978052682d54f; `wyscout_pd3.out` 40f7a9c69bd74016 |
| the marks of a missing id in the bridge tables | `marks.py` d83d980bfe9d769b; `marks_lock.out` 2e14bddd45690d50; `marks_pd3.out` 8a2ef2e40b6820d4 |
| how pandas and numpy compare each mark, and what a lookup makes of it | `na_marks.py` eb117b9154fe44b1; `na_marks_lock.out` f5c578328903477a; `na_marks_pd3.out` cc7169202abe8c9f; `na_marks2.py` 852f3f5b9d77a649; `na_marks2_lock.out` 463212a268b58c50; `na_marks2_pd3.out` 4ab73b808e66df8e; `na_marks3.py` d76481d319c9a55e; `na_marks3_lock.out` 3d99e54254f316a9; `na_marks3_pd3.out` 67f22c229dd048c4 |
| the check on the tables that a job reads | `store_form.py` 10c8cb147bb63239; `store_form_lock.out` 5482b913a50662c4; `store_form_pd3.out` 53c93f97664a09e7 |
| the time of the check and of the adapter | `check_speed.py` 5b300b0c33e8ce6b; `check_speed_lock.out` cbc9fdd6abf98313; `check_speed_pd3.out` 9bbe65956af43614 |
| the name rule; the name rule with `nan` from the adapter; the names that it does not read | `byname.py` 1503c7143c1e0ee9; `byname.sh` 9c7ec70330b9a503; `byname_lock.out` eebd952630739e36; `byname_pd3.out` 455dadc15dcd7966; `formsa.py` 41b05e7e200cadb1; `formsa.sh` 2d88a3af6f8f5763; `formsa_lock.out` 8346e0dc41baa02c; `formsa_pd3.out` d8850b793882df25; `names.py` 1df3c56f1fd66da7; `names.out` 563ee291fcc574da; `names2.py` 423d1ee6b1198d07; `names2.out` 565e5997d075d215; `names3.py` 4953d38250ccc7b9; `names3.out` 31c7e9bb81a5f718; `r4_names.py` 9791f727632aaa8a; `r4_names.out` 2f9b65d8a009deb9; `r4_values.py` e646a453a903d4a6; `r4_values.out` d0fadcc193e16bba |
| the tests that change with the event id and with the snapshot ids | `places.py` a0960a609df99095; `places.sh` b8982cb83ece1808; `places_lock_none_B.out` decd0264b67a8480; `places_lock_bridge_B.out` 16f7f51ccb9d3746; `places_lock_made_S.out` cee7f8e88fb7007c; `places_lock_all_S.out` 613bb1e3b45b83a5 |
| the tests outside `tests/corners` that a strict `corners` changes | `strict.sh` 219d5c04f2afa71d; `strict_lock.out` 3da0ce2b6c8ef4a4; `typed_axis.py` 6d944708c5c6cf2c; `typed_axis.sh` 5e6ff7691d80337b; `typed_axis_lock.out` 990d2b39fd991ecf; `typed_axis_pd3.out` 433108bd65dac798 |
| the id gates | `gate_sim.py` 06b573485e1e6410; `gate_lock_base_as_is.out` 198053a557b20cc9; `gate_lock_work_as_is.out` 5f7bfd4757321da5; `gate_lock_work_typed.out` 48e2c2aad4405c32; `gate_pd3_base_as_is.out` 67399edf36d10d89; `gate_pd3_work_as_is.out` 101254f0afd3b48d; `gate_pd3_work_typed.out` 3b69edb212fd6eb1; `typed_gate.py` 2ec99ee7a1678183; `typed_gate.sh` 7b84fc75ed3620aa; `typed_gate_lock.out` b8fadc1ec16c5fdd; `typed_gate_pd3.out` f9034201f944ed2f; `counts.py` 1de4f75c2dac914c; `counts_lock.out` a5a38994f8346f35; `counts_pd3.out` 09881cc39dc2cf9e; `key_gate.py` 4f7712ede04b7f7c; `key_gate_lock.out` 31d3d12acc39d122; `new_gate.py` 77907a9390660150; `new_gate_lock.out` 10a2396d4c95e352 |
| the lakehouse | counts by the supervisor at its commit 499804d6: a search finds a name, and not a call through a variable |
| the campaign cycle | `2026-12-29-one-store-one-campaign-design.md`, round 4, e3c0529a9d25d76f |
| the standing sample, for the count of 9.5 | 47 matches: DGX `~/refactor-c6/fmt/s3/h3g4/sample_items.txt` a57b3b140acd47d7. 10 StatsBomb matches: `sample_events.json` a80552ee7e3b0442 |
