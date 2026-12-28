# The estimated positions with a mark, the exact velocity filter, and the second kick search for free kicks and throw-ins: design

| | |
|---|---|
| Date | 2026-12-27 |
| Status | Approved by the owner on 2026-12-27 at 19:39:19Z, after round 4 of the reviews |
| Base | `main` at `d4120730` (the release 4.164.0). Branch, when the owner approves the spec: `feat/estimates-with-a-mark` |
| Commits | Three: the code, the record of the data that this code made, the models that were fit from that data. The ground of the second and the third is provenance (section 12) |
| Records | Amendments to ADR-069, ADR-109 and ADR-151 (an estimated keeper is read, with a mark), ADR-146 (the second search), and ADR-143 (the mark of a removed value). One new ADR for the exact filter |

**This spec and its plan go into the commit.** No message id, no finding id and no section of this file goes into the library, the tests or the docs.

**Words of this file**

- "Estimate" (of a position): the provider gives a place for a player or a ball that its camera did not see. "Seen": the camera saw it (`detected_mask`).
- "Measured" means a count from a named result file (section 15). "By code" means that somebody read the named lines and ran nothing. "Size by estimate" is the builder's judgment and no measure. "Not known" means that no number exists.
- "The sample" is the standing sample: 10 Gradient Sports (GS), 30 SkillCorner (SC) and 7 DFL matches. The DFL sees each player, so it has no estimate.
- A line number is a line of the base.

**Each number of this cycle is exploratory.** The sample holds matches of the season 2025/26 and licensed matches. This file gives sums over all matches of a provider alone.

## 1. What a user gets

1. **The keeper values come back, each with a mark.** Since the keeper gate, a metric that reads the place of a keeper gives nothing when the camera did not see that keeper. On the sample the keeper of the other team is an estimate at 11,511 of 13,399 actions (GS) and at 37,793 of 47,130 actions (SC, the actions of 4.164.0). After this cycle the value is there, and a column says that it reads an estimate.
2. **A function that says how much the camera saw.** For each action: the share of the players of each team that were seen, and if the two keepers, the actor and the ball were seen.
3. **More free kicks and throw-ins with a kick time on SkillCorner.** 92 of the 1,348 that ask for a kick get one from the estimated ball, with the mark `kick_estimated`: 32 free kicks and 60 throw-ins. Throw-ins with a kick go from 266 to 325 of 1,026.
4. **A throw-in never gets the time of its first touch as its kick.** 1 of the 266 kicks of today has that fault.
5. **No player for a touch above 2.6 m.** The approved repair did not pass its test, and the one new try found no rule. So such a contact names no player, as today (section 5). This spec calls it a touch in the air. `is_aerial` is another rule: it is true for a ball above 1.8 m. So a contact between the two heights is aerial, and it can name a player.
6. **The same velocity on Windows x86, Linux x86 and Linux arm64.** Today 1,066,434 of 93,387,341 stored velocity rows (1.1 %) differ between a Windows PC and the Linux arm64 machine. After this cycle the bits are equal for the filter that the library uses by default. The release runs a test on these three. On another kind of machine that test, which is in the repository, is the check.
7. **A player at rest has the speed 0.** Today 551,048 rows have a speed above 0 and below 1e-9 m/s, and 15 of 93,580,169 rows have the speed 0.
8. **A removed speed or acceleration has a mark,** and the acceleration of the ball is no longer cut at a bound for players.
9. **Each fit says what it does with an estimated position.**

**What this cycle does not say.** Nothing measures how good an estimated keeper place is. The mark says that a value reads an estimate, and not how wrong it can be.

## 2. What is in and what is not

### 2.1 The owner's words

**Decision 258** (2026-12-27 17:15:57Z): **"1"**. The words of form 1 as the owner got them:

> "1. The gold standard: all that is still open, in one cycle. It gives the most value because each ruling of yours that the library does not hold yet lands in one release. About 460 library lines (4.164.0 had 751)."
> (a) "The keeper values come back, each with a mark. You ruled that on 12/07 … The other team's keeper is an estimate at 37,793 of 47,130 actions, and at 41 of 705 shots. Corners alone were not counted. Nothing measures how good such an estimate is."
> (b) "One new function gives, for each action, the share of the players that the camera saw."
> (c) "Free kicks and throw-ins get a second search on the estimated ball. 92 of the 1,348 … 32 free kicks and 60 throw-ins. Throw-ins with a kick time go from 266 to 326 of 1,026. SkillCorner codes no kick, so nobody can measure how near these times are."
> (d) "The velocity repair that you ruled on 11/22 … The effect on your data is not measured. The repair changes each stored velocity, so each fit that reads one is made again in the cycle. For 4.164.0 that round was 14 fits, 10.6 job hours and about 0.32 dollars, with its chain of gates."
> (e) "Smaller parts: each fit says what it does with an estimate, and a removed speed or acceleration gets a mark."

With it the owner was told, and did not overrule: a goal kick is in no form; the ball-contact repair gets a test on the coded touches before a build, and a red test comes back to the owner (it is red, section 5); the throw-in fault is repaired in the cycle; two small parts that change no value stay in.

**One sentence of (d) is wrong:** the repair does not change each stored velocity. The supervisor corrected it to the owner on 2026-12-27. The numbers are in section 8.

**Ruling 10 of 2026-12-07:** "An undetected position keeps the provider's estimate. Every output keeps its value with a per-row mark. Each model fit names what it excludes (the recipe with its meaning turned round). This changes `main` for SkillCorner. ADR-069 and ADR-109 are amended (the N1(a) form)."

**Ruling 5 of 2026-12-07:** "F3 in (about 3 lines). The recipe in (32 lines)." F3 is the ball-contact repair, and the recipe is the word of each fit on estimates.

**Ruling 6 of 2026-12-07:** "An absent column, an entirely null column and a single null flag give "unknown". The outputs keep the value, with a per-row mark and one named warning. No raise and no NaN (the R2 form)." It stays open (section 2.3).

**Ruling 11 of 2026-12-07,** the part that is still open: "The plausibility guard puts no player bound on the ball's acceleration and gives one per-row mark for a removed value; an implausible speed stays removed."

Its first part is "`is_aerial` from every finite z with its source as the mark". This spec did not name it. The owner decided on it on 2026-12-28 (decision 268), and it is built (the amendment of ADR-125).

**Ruling 1 of 2026-11-22:** "Library fix, both sides (Recommended)": exact rational coefficients with one rounding, also at the edges, applied with `scipy.ndimage.convolve1d`, and "a test pins the bits on every machine".

### 2.2 In

| Part | Section |
|---|---|
| The keeper values with a mark | 3 |
| The share of the players that the camera saw | 4 |
| The second kick search for free kicks and throw-ins, and the throw-in fault | 6 |
| The mark of a removed speed or acceleration | 7 |
| The exact filter weights | 8 |
| What each fit does with an estimated position | 9 |
| The two small parts that change no value | 10 |
| The data sets and the fits that follow | 11 |

**The choices that the owner did not make.** Each row needs a ruling of the supervisor. The owner can overrule each of them.

| Choice | Section |
|---|---|
| A seen place goes first. An estimate is read only where today gives no value, so no keeper value of a row changes. At corners this keeps 36 readings at the kick and 19 at the first touch as they are | 3.1 |
| The mark is a nullable boolean, `<prefix>_reads_estimate`, missing where there is no value | 3.1 |
| The keeper marks are also columns of the frame-aware feature lists and of the calibration's list, so a new fit can learn from them | 3.3, 3.5 |
| `gkdv` numbers the frames with a seen keeper and the frames with an estimated keeper apart, before it keeps each fifth one. So each frame that is scored today stays | 3.3 |
| The keeper arm of rest defense gets a mark. It reads estimates today, and no value of it changes | 3.3 |
| A keeper of Gradient Sports at the limit of 27.5 m keeps its value, with the mark. The documents name the limit and what it does to a depth | 3.3 |
| Each of the three summaries for a keeper or a match takes all rows, so nearly each of its keeper means of today changes. It gets one column: the share of its keeper values that rest on an estimate | 3.4 |
| Each probe and each verdict of a study script keeps the frames that it reads in 4.164.0: seen keepers alone, but for the keeper arm of rest defense, which gets the mark | 3.5 |
| In a feature list the mark is a number (1, 0 or missing), and in a table it is a nullable `boolean`. The calibration reads it as a number too | 3.3, 3.5 |
| `VAEP` takes a feature function that stands two times in its list once | 3.3 |
| The table of an option set gets the mark as a column that may be absent | 3.3 |
| `resolve_detected_keeper_xy` goes, and `resolve_keeper_xy` takes its place. It gives the mark beside the place | 3.2 |
| Two drop reasons go: `keeper_undetected` of `gkdv` and of `gk_decision`. A decision or a frame with an estimated keeper is scored with a mark | 3.3 |
| The origin of a goal kick or a keeper pass stays as it is: with an undetected keeper it comes from the rule point, with a source that says so. **Ruled by the supervisor on 2026-12-27** | 3.6 |
| The coordination signals keep their filter: a player who was not seen gives no sample | 2.3 |
| `add_detection_coverage` has the columns of section 4. It is a part of the default run of `run_tracking_features`, as each new `add_*` function is | 4 |
| The mark of a removed value is one column with three tokens | 7 |
| The promise of equal bits covers the Savitzky-Golay path alone, and not the Kalman columns | 8.4 |
| The word of a fit has four values, and for the ghost keeper it stands by variant | 9 |
| One more fit than in 4.164.0: the keeper retention model of Gradient Sports | 11 |
| Three fits with positions alone are made again only if one of their training rows changes | 11 |
| `xcross_probe` is made new. `corners` is not | 11 |

### 2.3 Not in, with the ground

| What | Ground | Source |
|---|---|---|
| A goal kick with a kick from the estimated ball | The owner was told that it is in no form. A new try is its own question with a price | decision 258 |
| A name for a touch in the air (ruling 5, F3) | The repair did not pass its test. The new try of decision 259 found no rule on the first half of the sample and stopped there. **The owner hears it with the question on this spec** and can overrule the end | section 5 |
| A mark in each of the 29 functions that read a player's place | The owner chose the share function in its place (form 1 (b)) | decision 258 |
| Ruling 6: a position with no detection flag gives "unknown" and no raise | No build: 0 of 70,773,314 rows with a place have no flag, and a finding with 0 rows gets no build (the owner's rule of 2026-12-11). Today a flag that is missing in every row raises, and that stays. **The owner hears it with the question on this spec** | `l3_marks.out` |
| A frame row with no time | 0 of 97,524,082 rows | `l2_rows.out` |
| A bound on the ball's acceleration of its own | Ruling 11 names none | ruling 11 |
| The filter of the coordination signals (`coordination/_signals.py:918`) | It is no keeper value, and its output already says the share of seen samples (`coord_detected_share`) | by code |
| The quality of an estimated place | No data in the sample gives the true place of a player whom the camera did not see | |

## 3. The keeper values with a mark

### 3.1 The rule

1. **A seen place goes first.** Where the function gives a value today, it gives the same value.
2. **Else the estimate is read.** The provider gives exactly one row with a place for that keeper: the value rests on it, and the mark is true.
3. **Else the value stays missing:** no keeper row, or a row with no place.
4. **Two keeper rows of one team in one frame:** each function keeps what it does today with two rows. `resolve_keeper_xy` gives a missing value. `add_gk_influence` reads the first row. `gkdv` takes the place from the first row too, but its domain takes a frame when any of the rows is seen. So with an estimated row first and a seen row second, the frame is scored today, and after this cycle its mark is true. `xg_features` reads the seen one of the two. The mark speaks of the row that is read. The sample has 0 frames with two keeper rows of one team.

The mark is a nullable boolean column. It is true when the value reads an estimated keeper, false when the keeper was seen, and missing where there is no keeper value. A function with more than one keeper value has one mark for them: all read the same keeper row, and the mark has a value where at least one of them has one. The precedent is `xg_reads_estimate`. `gk_reads_estimate` stands in two tables: in the one of `gkdv` it speaks of the keeper of the row, and in the one of `gk_decision` of the keeper with the ball. The glossary has one text for a name, and that text says both. For the DFL and for StatsBomb 360 it is false where there is a value, because no provider flag calls a place there an estimate.

**Which frames a value uses.** Each function of section 3.3 but `add_corner_gk` reads the keeper in one frame, and the mark speaks of that frame. `add_corner_gk` reads more than one frame. Its value is the median over the frames that show the keeper, when these are enough. Then the mark is false, also when other frames near the moment hold an estimate. Else it is the median over all frames with a place, and the mark is true. So no value mixes the two kinds with a false mark.

### 3.2 The seam

`tracking/_provider_visibility.py` holds the one rule. `resolve_keeper_xy(frame_rows) -> (x, y, estimated)` takes the place of `resolve_detected_keeper_xy`. `keeper_detected` stays: its answer (seen, not seen, not known) is what the mark needs. Its docstring says today "Callers must map BOTH `False` and `None` to honest-NaN/drop". The new rule: `None` gives no value, `False` gives a value with a mark. The option `assume_keeper_observed` of the old function has no caller in the library, and the new function does not have it: an estimate now has its value. `keeper_detected` keeps it. `seen_rows(frame_rows)` in the same file answers for each row of a table, a player or the ball, by the provider of its own row. A function that asks about more than one row reads it.

The gate test `test_keeper_position_reader_gate.py` finds each reader of a keeper place by its code. It stays, with its rule turned round: each reader must give a mark. Its list of exceptions has one reason for each file. Three of them are not true today or would not be true after this cycle, and they go (section 3.5).

### 3.3 Each reader

The counts of this section are of the actions of 4.164.0. The second kick search of section 6 moves the SkillCorner ones, as section 4 shows.

| Function | Today with an unseen keeper | After | Mark | Values that come (GS / SC) |
|---|---|---|---|---|
| `add_pre_shot_gk_position`, `add_pre_shot_gk_angle`, `add_pre_shot_gk_context`, standard and atomic (`tracking/utils.py:1811-1830`) | six columns missing | six values | `pre_shot_gk_reads_estimate` | 25 / 41 shots, 24 / 41 with a true mark. One of GS comes from a seen keeper, by the repair named below |
| `add_gk_influence` with the closing times (`features.py:3556`, `:3826`, `:4050`) | missing | values | `gk_influence_reads_estimate` | closing times 11,511 / 37,793 actions; reachable area 11,429 / 37,792; share of the pitch control 10,671 / 37,792 |
| `compute_rest_defense` (`restdefense/_structure.py`, `_danger.py`): seven columns that read the keeper | missing | values | `rd_gk_reads_estimate` | line height 5,734 / 21,953 samples; distance to the line and zones 5,702 / 21,953; superiority 5,665 / 21,953; danger behind the line and coverage 5,645 / 21,953; reachable area 5,696 / 21,953 |
| `delta_das`, `delta_threat_suppression` by `select_gkdv_scored_frames` (`gkdv/_engine.py:412-416`) | the frame is dropped (`keeper_undetected`) | the frame is scored | `gk_reads_estimate` in the provenance table, for the keeper of each row. The two functions give a number for a frame, so they have no place for it | 33,887 / 44,805 frames of the domain, beside 64,061 / 96,381 today, before the step that keeps each fifth one |
| `build_restdefense_ghost_frames` and `rest_defense_gk_deterrent` (`restdefense/_counterfactual.py`, `_arms.py`): the keeper's place against a ghost | **a value, with no mark** | the same value | `actual_reads_estimate` in the provenance table, for the player of each row; `rd_gk_deter_reads_estimate` in the table of the arm | none: the values are there today. The keeper is an estimate at 332,867 of the 332,878 frames that the arm keeps (GS) and at 425,104 of 425,522 (SC) |
| `compute_gk_decision_value` (`gk_decision/_reconstruct.py:226-232`) | the decision is dropped (`keeper_undetected`) | the decision is scored | `gk_reads_estimate`; the report counts them in `n_keeper_estimated` | 138 / 114 scored decisions, beside 197 / 930 today |
| `add_corner_gk` (`corners/_keeper.py`) | `keeper_undetected` | a reading | `gk_setup_reads_estimate`, `gk_touch_reads_estimate` | GS: 37 at the kick, 8 at the first touch, of 87 corners. SC: 89 and 41, of 275 corners |
| `xg_features` (`xg/_features.py:140-151`): the distance of the keeper to the line and to the lane. `add_xg` with a model of the variant `players`: the xG itself | missing | values | `xg_reads_estimate`, which exists | the two distances: 24 / 41 shots. The xG: 20 / 41 shots, because 3 of GS are penalties, which have the penalty rate today, and 1 has a player with no place |

- **Amendment of 2026-12-27, after the approval (the owner's word of that day, during the build): the keeper of a shot.** With `frames`, only the actions of the keeper whom the frame of the shot flags count in `add_pre_shot_gk_context`, if it flags one. If the frames hold a snapshot, each keeper action counts, as in 4.164.0. On the sample, in the standard form, a keeper action named an outfield player, who is never the keeper in the match, at 12 of 242 shots of GS and at 8 of 715 of SC. `defending_gk_player_id` changes at 12 and 8 shots, the six values of today change at 8 and 8, and none goes.
- **In a row, no other value of today goes and none changes.** The means of section 3.4 do change. Measured for each counted column but those of the corners and of `gkdv`: `goes` 0 and `differs` 0. For the corners it follows from the rule of the frames (section 3.1), and the red tests hold it.
- **`gkdv` keeps each fifth frame, and this needs a rule of its own.** The library numbers the eligible frames of a period and keeps each fifth one (`gkdv/_engine.py:462-466`, `possession_stride` 5). With more eligible frames the numbers would shift: of the frames that are scored today at the default, 9,862 of 12,819 (GS) and 15,097 of 19,297 (SC) would go, and others would take their place. So the frames with an estimated keeper get their own numbers. With one keeper row for a team, the eligible frames of today are exactly those with a seen keeper, because `keeper_undetected` is the last drop reason. Each frame that is scored today stays, and each fifth estimated frame comes: 6,788 (GS) and 8,985 (SC) at the default. `select_gkdv_scored_frames` has the same rule.
- **Rest defense rests almost only on estimates.** Its keeper is the one of the team with the ball, far from the ball. The camera sees that keeper at 11 of 21,964 samples of SkillCorner and at 0 of 5,734 of Gradient Sports. The documents of `compute_rest_defense` say so beside the mark.
- **Gradient Sports holds a keeper at 27.5 m from the goal line** (ADR-083). A keeper who stands higher has the place 27.5 m, so there the depth is a lower bound. Of the values that come, 850 of 5,734 samples of rest defense, 383 of 11,511 actions of `add_gk_influence`, 0 of 24 shots and 0 of 33,887 frames of `gkdv` rest on such a place. The keeper arm reads one at 46,495 of 332,878 frames, today and after. The value stays as the provider gives it, with its mark. A row at 27.49 m or more in `rd_gk_line_height` shows such a sample, and `validate_gk_position_clamp` reports a table that has them. The documents of `compute_rest_defense`, of its keeper arm and of `add_gk_influence` say so. `add_corner_gk` refuses such a place today (`keeper_clamped`), and that stays.
- **Not each dropped decision comes back.** 257 (GS) and 236 (SC) decisions have the reason `keeper_undetected` today. 138 and 114 of them get a value. Most of the others then have too few options.
- **Corners.** With all frames as seen, 31 depths at the kick and 16 at the first touch that exist today would change (SC), and 5 and 3 (GS). The rule of section 3.1 keeps them. After the change 9 corners of SkillCorner at the kick still have too few frames. `gk_detected_fraction` and `compute_corner_gk_coverage` do not change: they say how well the camera shows the keeper.
- **The mark of xG changes at shots of today.** `xg_reads_estimate` is false at a shot whose defenders were seen and whose keeper was not. The keeper distance was missing there. Now it has a value, and the mark becomes true. The trainer drops that column (`scripts/train_xg.py:48`), it learns from StatsBomb pictures alone, and the model ships with no fit.
- **A function that gives one Series** has no place for a mark (`pre_shot_gk_x` and five more, `gk_reachable_area_m2` and three more). A Series function of the mark stands beside them, and its name is the name of the column.
- **The frame-aware feature lists** (`pre_shot_gk_default_xfns`, `pre_shot_gk_angle_default_xfns`, `gk_influence_xfns`, and the atomic ones) get the mark as a feature. There it is a number: 1, 0 or missing. `xgboost` 3.4.1 takes a nullable boolean and gives the same probabilities for both forms (made input). The two other learners are not installed in CI, so what they do with a nullable boolean is not known.
- **A feature list holds the mark one time.** The position list and the angle list have the same mark, because both read one keeper row. `pre_shot_gk_full_default_xfns` is their sum, and so is the atomic one. A plain sum would hold the mark two times. A fit with `xgboost` then stops with `Duplicate column names are not supported` (run on made input). So each flavour has one feature function for the mark, and its two lists share that object. The full lists hold it one time. A user can also add the two lists by hand. For that, `VAEP` takes a function that stands two times in its list once, by identity (`vaep/base.py:120`). On made input the sum with each object one time fits and rates. None of the 19 default lists holds a function or a column two times today.
- **The option set.** `OPTION_ROW_COLUMNS` gets `gk_reads_estimate` as its last column. The reconstructed set gives it. `SkillCornerGIOptionSet` gives it as missing: its values come from the option file of the provider, and it reads no place of a keeper. `OptionSet` is public, so a user can have one of their own. `compute_gk_decision_value` takes a table that has no such column, and the mark is then missing.
- **A model that was fit before** must be fit again: its values were missing where an estimate stands now. A new `VAEP` object with the stored trees refuses the wider table (run with xgboost: `feature_names mismatch`). **A `VAEP` object that was stored whole does not refuse.** It holds its own list of feature functions, so the mark never reaches it, and it rates with the new values (run on made input: 12 columns before and after, where a new object has 15). No error says so. The CHANGELOG says it plainly. Each release that changes the value of a feature has this limit.
- **Cost.** `gkdv` has 1.53 times (GS) and 1.46 times (SC) the frames of today in its domain, so a call takes longer by about that factor. The documents name the factor.
- **Two marks at a corner.** `gk_change_depth_m`, `gk_change_lateral_m` and `gk_displacement_m` join the kick and the first touch. They rest on an estimate where one of the two marks is true.
- **No fit of a shipped model reads one of these columns.** Two other fits do, the calibration harness and the xG of `validate_corners.py` (section 3.5). The training filters of the ghost keeper and the ghost outfield players stay (`tracking/_ghost_gk.py:461-478`, `_ghost_outfield.py:376-378`): the owner decided them apart.

### 3.4 The three summaries

`summarize_gk_decision` (`gk_decision/_compute.py:133`), `summarize_rest_defense` (`restdefense/_compute.py:370`) and `aggregate_by_keeper` (`gkdv/_metric.py:18`) give the means of a keeper or a match. After this cycle the rows under these means also rest on estimates. So nearly each mean of a keeper that exists today changes, and the keeper columns of `summarize_rest_defense` come from almost no value to a mean of estimates. The ground is ruling 10 (section 2.1): an estimate goes into the values, with a mark. The counts, seen decisions or samples alone against seen and estimated ones:

| Mean | Gradient Sports | SkillCorner |
|---|---:|---:|
| `summarize_gk_decision`, one row for a keeper in a match: rows, today and then | 20 | 61 |
| its `sel_efficiency_mean` and `decision_value_mean`: another value | 20 | 45 |
| its `decision_pct_mean`: another value | 19 | 45 |
| `summarize_rest_defense`, one row for a team in a match: rows | 20 | 60 |
| its seven keeper columns: a value today, and each of them changes | 0 | 8 |
| its seven keeper columns: missing today, a value then | 20 | 52 |
| the same by possession: rows | 1,875 | 4,381 |
| a value today / another value then, by column | 0 / 0 | 9 / 4 to 7 |
| `aggregate_by_keeper`: keepers with a scored frame, today and then | 12 | 38 |
| the share of estimated frames of such a keeper, the median, by the function: over the frames with a ghost | 0.376 | 0.296 |

No row and no mean of today goes. The two columns of `summarize_rest_defense` that read no place of the keeper keep each value. The means of `aggregate_by_keeper` were not computed. All 50 keepers there get estimated frames, so each of these means can change.

- **Each gets the column `keeper_estimated_share`:** of the rows with a mark, the share whose mark is true. It is missing where no row has one: no keeper value, or a native option set.
- `aggregate_by_keeper` takes a table that the user makes. It gives the column when that table has `gk_reads_estimate`. With no such column its output is the one of today. `summarize_gk_decision` and `summarize_rest_defense` do the same with a table that has no column of a mark, such as the samples that a user stored with 4.164.0.
- **To have the means of 4.164.0,** the user takes the estimates out of the rows first (section 14).

### 3.5 What reads many rows: arms, probes, verdicts, reports and study scripts

A mark in a row says nothing to a function that makes one number of many rows. For each of them this section says one of three things: it carries the mark, it leaves marked rows out, or it mixes them and says so.

| Function | What it does | Its test |
|---|---|---|
| `aggregate_by_keeper`, `summarize_gk_decision`, `summarize_rest_defense` | **carry** the share of estimates | section 3.4 |
| `delta_das`, `delta_threat_suppression` and their batches (`gkdv/_arms.py`) | one number for one frame, so nothing is mixed. No code changes. The three examples in their documents take the scored frames from the provenance table; each gets one sentence on the mark | the scored frames with a false mark are those of today (section 3.7) |
| `provenance_to_targets` (`gkdv/_engine.py:837`): the way into the probes of the shot model | **leaves out** the frames whose defending keeper is an estimate | such a frame is in the provenance and not in the targets |
| `impose_defending_keeper_dose` (`gkdv/_probe.py:50-68`, `:128`): the way into the dose probe. `paired_vector_controls` reads its targets | **leaves out** the same frames | such a frame is not in the targets, and its keeper does not move |
| `layer0_instrument_verdict`, `layer1_responsiveness_verdict` (`gkdv/_probe.py:205`, `:280`) | get finished numbers and read no frame. No code changes. Their documents say that a verdict holds for the frames of the numbers, and that the dose probe gives frames with a seen keeper alone | the test of the line above |
| `behavioural_anchoring_verdict` (`gkdv/_validate.py:112`) | gets one row for each keeper from the caller. No code changes. Its documents say that a verdict on a table with a `keeper_estimated_share` above 0 rests on estimates too | the test of `aggregate_by_keeper` |
| `GkDecisionReport` (`gk_decision/_report.py`) | **carries** `n_keeper_estimated`, a part of the scored decisions. It has no value of a keeper | the counts add up to the decisions in |
| The calibration harness (`calibration/_features.py`): `AugmentedVaepBrierObjective` fits on `ALL_FEATURES`, which holds four columns of `add_gk_influence` | **mixes** them. `ALL_FEATURES` gets `gk_influence_reads_estimate`, as each feature list with a keeper value does, so the fit can tell them apart. It is a number there, as in the feature lists: `enrich_full` and `enrich_invariant` give it as a float | the mark is in `ALL_FEATURES` and in the output of the two functions, as a float. The objective fits on a table whose mark is 1, 0 and missing |
| `impose_rearguard_dose(which="keeper")` (`restdefense/_probe.py`) | **mixes** them, as today. The targets **carry** `actual_reads_estimate` | an estimated keeper is in the targets with a true mark |
| `summarize_rest_defense` on a table with the keeper arm | **mixes** them, as today. `keeper_estimated_share` counts a row where one of the two marks is true | a merged table with one true mark of the arm |
| `gk_substitution_probe` and `gk_block_ablation` (`tracking/_xcross_eval.py:195`, `:156`), and `substitution_deltas` with `mode="panel"` (`tracking/_model_eval.py:448`): what the keeper's place does to the cross model | **mix** them, as today. They read each keeper of the frames or the rows that they get. No code changes, and their documents say so | none: a text alone |
| `build_opportunities` (`causal/opportunities.py:234`): the keeper's place as a covariate, or its depth as a treatment | **mixes** them, as today. No code changes, and its documents say so | none: a text alone |

| Script | What it does | Its test |
|---|---|---|
| `build_gkdv_arm_values.py` | **leaves out** the frames with a true mark. Its manifest counts them under the reason `keeper_estimated`, and `n_frames_scored` counts the frames that have a row. So each input frame still has a row or a named reason | a toy provenance with one marked frame gives one row less and one `keeper_estimated`, and `conservation_holds` stays true |
| `run_signoff_power.py` | reads the table of the script above, and the spells of `build_layer2_spells.py`. No change | the test of the script above |
| `build_layer2_spells.py`, `validate_xcross_causal.py`, `validate_xshot_causal.py`, and the probe and the ablation in `train_xcross_attempt.py` | **mix** them, as today: they read the keeper through the last two functions of the table above. No change | none |
| `build_tf19_instrument_responsiveness.py` | takes its frames from the dose probe. No change | the test of the dose probe |
| `validate_xs_probe.py` | takes its frames from `provenance_to_targets`. No change. Its record has the scored frames and the targets apart, so the frames left out show there | the test of that function |
| `validate_gk_decision.py`, the two reconstructed legs | **leaves out** the decisions with a true mark | a toy table with one marked decision |
| `validate_corner_gk.py` | **leaves out:** the readings of a moment with a true mark are missing, and so are a change and a displacement with one | a toy table with one marked moment |
| `validate_corners.py`: the xG of the variant `players`, from a model of the script's own shots | **mixes** them, as it does with estimated defenders today. `xg_coverage` **carries** the count of the shots whose xG reads an estimate. The verdicts read the variant `place`, which reads no player | the count on toy shots |
| `build_tf60_layer3_arm_values.py`, the keeper arm | **mixes** them, as today. Its table **carries** `rd_gk_deter_reads_estimate` | the list of its columns |

**So each verdict of the next run rests on the rows that it would rest on with 4.164.0.** Two numbers of a next run rest on more rows: the level of the variant `players` in `validate_corners.py`, and the calibration, whose keeper columns have values at more actions. No study runs again in this cycle. What the estimates do to a calibration is not measured, and no default value changes.

**For which frames each stored verdict holds.** The keeper filter came on 2026-10-13 for SkillCorner and on 2026-12-17 for Gradient Sports. A study that ran before it read every keeper of that provider. The table has each stored study whose verdict rests on a keeper's place:

| Stored study | Its keepers |
|---|---|
| `tf19_pr3b`, `tf19_pr3b_xs_v2`, `tf19_instrument_responsiveness`, `tf19_signoff_power` (2026-07-29 to 2026-10-05) | **seen and estimated, with no mark.** At the commits of these runs `gkdv` had no filter |
| `tf19_pr2` (2026-07-17, its numbers read again from the model of 2026-08-02), and `tf19_ready` in the `metrics.json` and the card of each shipped cross model | **seen and estimated, with no mark.** The probe has no filter today either |
| `tf19_entanglement`, `xcross_causal` (stored runs of 2026-07-28 to 2026-08-05): the verdict on the keeper block | **seen and estimated, with no mark.** The keeper block has no filter today either. The spells of `tf19_signoff_power` have the same keepers |
| `tf60_ghost_gk_in_possession_validity` (2026-08-30) | its conclusion rests on the DFL, where each player is seen. Its 14 places of SkillCorner keepers come from a file with no flag, so it is not known how many were seen |
| `tf60_layer3_construct_validity` (2026-09-09), the keeper arm | **seen and estimated, with no mark.** The arm has no filter today either |
| `corner_gk_construct_validity` (2026-12-25) | seen alone |
| `corner_routines`, the level of the xG variant `players` (2026-12-25) | seen alone: a shot with an unseen keeper has no xG there |
| `tf24_stage2_refresh` (2026-08-16): the calibration | **seen and estimated, with no mark** |
| `gk_decision_construct_validity` (2026-12-25) | the main legs read the option file of the provider and no place of a keeper. The two reconstructed legs are of an earlier run (`22575deb`, 2026-09-13): **the SkillCorner leg reads seen and estimated keepers, with no mark.** The StatsBomb 360 leg has no estimates |
| `xtgk_v2_construct_validity` (2026-07-11): the start of a keeper's kick | a start with no place of its own comes from the keeper in the frames or from a rule point. On SkillCorner that keeper was seen. **On Gradient Sports it can be an estimate,** and the study does not say at how many starts |

Four kinds of study are not in the table. (1) A study that measures the flag or the limit itself (`gk-observability`, `gs_keeper_clamp`). (2) A comparison of two versions of the code or of two fits: there the word of the fit holds (section 9). (3) A study of all players, such as pitch control or team shape: estimated players stand in it with no mark (section 4). (4) A check of where a kick starts (`skillcorner_keeper_origin`): it asks for a seen keeper.

`docs/context/gkdv.md`, `rest-defense.md`, `gk-metrics.md`, `corners.md`, `vaep.md` and `xt-gk.md` say this beside each verdict. The verdicts of `tf19_pr2`, `tf19_entanglement` and `xcross_causal` stand in no context file today, so `gkdv.md` gets one line for them. The stored files stay as they are.

**The gate test and its list of exceptions.** A file passes the gate when its code names one of these: `keeper_detected`, `resolve_keeper_xy`, `detection_aware_provider`, `detected_mask`, `seen_rows`, or a name that ends in `reads_estimate`. A listed file that names one must leave the list: `test_allowlist_has_no_stale_entries` holds that. Six files leave: `gkdv/_probe.py`, `restdefense/_probe.py`, `restdefense/_counterfactual.py`, `restdefense/_compute.py`, `atomic/tracking/features.py` and `feature_glossary.py`. If the build names a mark in one more listed file, that file leaves too.

### 3.6 The origin of a goal kick

`resolve_restart_geometry` (`tracking/_gk_geometry.py`) gives the start of a goal kick. It takes the native place, else a seen keeper, else the rule point. The source says which: `native`, `tracking_gk`, `restart_prior`. So with an unseen keeper the output has a value and a mark today. With `distrust_native_origin=True` it skips the native place and looks for a seen keeper within 1 s.

| Call | GS, 143 goal kicks | SC, 442 goal kicks |
|---|---|---|
| default | 80 would move from the rule point to an estimated keeper | none moves |
| native place not trusted | 99 would move from the rule point to an estimated keeper | none moves: no goal kick has a measured time to search at |

**No change (ruling of the supervisor, 2026-12-27; the owner can overrule it).** A value of today stays, and an estimate is read only where today gives no value. Here a value is there, and its source says that it is the rule point. Nothing says that an estimated keeper is nearer to the ball than the rule point.

### 3.7 The red tests

For each row of the table: a frame with an unseen keeper gives a value and a true mark (red today: missing, dropped, or a value with no mark); the same frame with the keeper seen gives the value of today and a false mark; no keeper row gives a missing value and a missing mark; two keeper rows, one seen and one estimated, give what the function gives today. For `gkdv` at the stride 5: the scored frames with a false mark are exactly the scored frames of today. For each summary: the share of a keeper with one seen and one estimated row is 0.5. For each line of the two tables of section 3.5: the test that it names. **A model fits and rates** with a feature list that holds the mark, on rows whose mark is 1, 0 and missing. It does so with the full list and with a sum of the position list and the angle list, standard and atomic. No default list gives a column two times. For corners: a moment with enough seen frames and other estimated frames gives the reading of today to the last bit.

## 4. The share of the players that the camera saw

`add_detection_coverage(actions, frames, *, links=None)` in `tracking/_visibility.py`, beside `add_visible_area_coverage`. It reads the linked frame of each action. `run_tracking_features` runs it by default, as each new `add_*` function, so that table gets these seven columns too.

| Column | Type | Meaning |
|---|---|---|
| `detected_share_own_outfield` | float | seen outfield players of the acting team / its outfield players in the frame |
| `detected_share_opponent_outfield` | float | the same for the other team |
| `own_keeper_detected`, `opponent_keeper_detected`, `actor_detected`, `ball_detected` | nullable boolean | seen; missing with no row, or with two keeper rows |
| `detection_coverage_source` | text, closed list | `provider_flag`: the provider says it for each player. `all_seen`: the provider sees each player (DFL, Metrica). `freeze_frame`: a StatsBomb 360 picture lists only whom it shows, so the share is missing, and `add_visible_area_coverage` answers the question. `unlinked`: no frame. `provider_not_classified` |

- **The denominator** is each outfield player with a row in the frame. A player with a row and no place counts as not seen. With no outfield row of a team the share is missing. So a share below 1 can stand beside `all_seen`: 6,207 of 19,868,086 outfield rows of the DFL have no place (`l3_marks.out`: 19,861,879 have one).
- **The four booleans of the other sources:** in a `freeze_frame` a listed person is seen (true), and a person with no row is missing. All four are missing for `unlinked` and `provider_not_classified`.
- **The provider is read for each match,** so a table with matches of two providers gives each match its own answer.
- **A flag that is missing in every row** still raises, as `detected_mask` does today.
- It ships no feature list. It takes part in each registry gate of an `add_*` function: purity, call convention, id types, liveness, glossary, the verdict for 360 pictures, and the scale guard.
- **What it covers.** The models of the shot and of the cross, the pressure, the pitch control and the team shape read estimated players today with no mark. A user joins this table by the action and decides.
- **An action with no team** (124 of GS) has no side, so the two shares and the two keepers are missing. An action that names no actor has a missing `actor_detected`.
- **Counts on the sample,** by the rule of the function:

| Linked actions | GS, 14,364 | SC, 47,219 | DFL, 8,578 |
|---|---:|---:|---:|
| one of the two shares is below 1 | 13,686 | 44,001 | 0 |
| own / other outfield share below 1 | 13,073 / 12,474 | 41,712 / 37,410 | 0 / 0 |
| own / other keeper not seen | 12,391 / 12,352 | 38,011 / 37,880 | 0 / 0 |
| actor not seen / missing | 3,579 / 125 | 2,547 / 654 | 0 / 3 |
| ball not seen | 5,839 | 2,081 | 0 |

The SkillCorner numbers are of the built tree. The second kick search of section 6 gives 91 actions a frame, takes 2 dribbles away and gives 14 actions another time. On the actions of 4.164.0 the row "Linked actions" has 47,130, and the numbers below it are 43,912, 41,621 / 37,324, 37,923 / 37,793, 2,546 / 563 and 1,995. The numbers of the two other providers are the same on both trees.

On Gradient Sports a part of the "not seen" has no place at all: the ball at 711 actions, the actor at 845, and each keeper at 841.

**Red test first:** a frame with 10 outfield players of which 7 have a true flag and a place gives 0.7. Today the function does not exist.

## 5. The touch in the air: tested two times, not built

`_attribute_xy` (`tracking/_ball_contact.py:194-215`) gives no player to a contact with the ball above 2.6 m. Gradient Sports and SkillCorner estimate that height. The approved repair (ruling 5) lets the height test fall away where the height is only estimated. 5,562 of 60,947 contacts (GS) and 8,818 of 130,022 (SC) then name the nearest player.

**The repair is not built: it did not pass its test.** With decision 258 the test came before the build. Its record (`d686adfb6fc0ba2f`) was written before the run. A name is right when it is the player of one of the two coded touches around the contact.

| Share of right names, of the contacts that can be judged | GS | SC |
|---|---:|---:|
| Contacts that name a player today | 0.698 of 16,746 | 0.681 of 34,222 |
| Contacts that only the repair names | 0.199 of 3,896 | 0.171 of 5,400 |
| Control: contacts of today with a wrong name on purpose | 0.342 of 8,992 | 0.262 of 20,368 |
| First contacts of an action whose name changes: right after the repair / right today | 153 / 217 of 908 | 250 / 432 of 1,648 |

- **The test can see a wrong name.** The limit for its power holds for both providers. On the DFL, which measures the height, 0.864 of the names of today are right, and 0.104 above 2.6 m.
- **The three limits of the repair do not hold for either provider.** Four of five new names are wrong. The cause is not measured. One reading is that the ball is most often truly high there, also where its height is an estimate.
- No fit reads such a contact.

**Decision 259** (2026-12-27 18:25:17Z): **"1"**. Its words: "the repair is not built, and the touches in the air get one new try in this cycle. … The builders propose a new rule. It is set on half of the sample matches and tested once on the other half, with limits fixed first. … The size of a build is not known before the try. It does not hold up the spec of the other parts. A second red ends it, and the height test of today stays."

**The try ended on the first half, and no rule is built.** The record was written before the read (`abe6995f3bfb7508`). The matches of each provider in the order of their id went to the two halves in turn. The rule: a contact with an estimated height above 2.6 m names its nearest player within 2 m when three numbers allow it. These are the least change of the ball's velocity, the least distance by which the second nearest player is farther, and the largest height. A coded touch is truth and never an input. 112 sets of the three numbers ran on the first half.

| Share of right names on the first half, of the contacts that can be judged | GS | SC |
|---|---:|---:|
| Contacts that name a player today | 0.703 of 8,176 | 0.680 of 16,808 |
| The least share that a set needs | 0.653 | 0.630 |
| The best set with 100 judged names or more | 0.420 of 143 | 0.352 of 125 |

- **No set of the 112 is allowed.** By the record the try ends there. The second half was not opened.
- **The end is a reading of the owner's words.** They speak of a test on the other half and of a second red. The try stopped before that test, by the rule of its own record. The supervisor confirmed the end. The owner hears it with the question on this spec and can overrule it.
- With the whole margin of the limits in the place of the half margin (0.603 and 0.580) no set with 100 judged names is allowed either.
- **The controls:** with no name on a high contact, and with each name, the first contacts are those of the released function with its height test and without it: 0 differences.
- The result is for one family of rules on what the detector has at a contact. It does not show that no rule can work.

**So the height test of today stays.** The one change of this cycle in `tracking/_ball_contact.py` is `is_aerial` from an estimated height (ruling 11, decision 268). A touch in the air above 2.6 m names no player, as in 4.164.0.

## 6. The second kick search

### 6.1 Free kicks and throw-ins

`restart_kicks` (`spadl/_restart_kicks.py`) searches each corner with no kick a second time, on the estimated ball. The same second search now runs for each free kick and each throw-in that has no kick and has a possession of its own.

- **Counts:** 486 crossed free kicks, 117 short ones and 745 throw-ins ask, 1,348 in sum. 14, 18 and 60 get a kick. A throw-in that loses its false kick (section 6.2) asks too, so 1,349 can ask. The new time lies before the limit of today: the quartiles are 1.48, 2.03 and 2.71 s for free kicks, and 1.18, 1.88 and 2.48 s for throw-ins.
- **Other rows that move:** 2 made dribbles go, 29 dribbles get another time, 2 actions in 1 match get another place in the order, and 779 rows another `action_id`. With the second search alone, and the fault of section 6.2 in it, these are 4 actions in 2 matches and 781 rows, and the features of 212 other rows change, and no label. The features and the labels were not counted for the built tree.
- **How near these times are to the true ones is not known:** SkillCorner codes no kick. On Gradient Sports the corner search with the estimated ball lies within 1 s of the coded kick at 92 % of 125 corners. That number is for corners alone. For throw-ins an earlier note gave 84 % within 1 s, also with the estimated ball of Gradient Sports. Neither says how good the estimated ball of SkillCorner is.
- **A free kick has its own rule and keeps it:** the end of the last rest at its place, at most 5 s before the first touch.
- The mark `kick_estimated` exists. Its texts name the corner alone (`spadl/schema.py:124`, `spadl/skillcorner.py:296`, `bridge.py:384`, the head and `restart_kicks` in `spadl/_restart_kicks.py`, `docs/context/ingest.md:37-38`), and they get the two new types.
- **Two tests of the release hold the old rule** and are turned round: `test_the_estimated_ball_gives_a_kick_to_a_corner_alone`, and the last case of `test_a_throw_in_that_the_ball_does_not_show_keeps_its_limit`, whose unseen ball gets no place.

### 6.2 The throw-in fault

`_over_the_line` lets the ball be in the band of the line until and with the first touch (`t <= received`), and it reads the track to 0.5 s after it. So the frame of the first touch can be the kick. It is 1 of the 266 kicks of today and 1 of the 60 that the second search alone gives. The repair: the band ends before the touch, compared in whole microseconds. A throw-in whose only group of frames is the touch then has no kick, and its time stays a limit. With the repair, 59 of the 60 new kicks take the place of a limit, and one takes the place of the false kick of today.

**Red tests first:** a throw-in whose ball stands on the line at the touch and then moves in: today the kick is the touch, after it the time is a limit. A free kick and a throw-in whose kick only the estimated ball shows: today a limit, after it `kick_estimated`. A free kick with a seen kick does not change.

## 7. The mark of a removed speed or acceleration

`apply_plausibility_guard` (`tracking/preprocess/_guard.py`) sets a speed above 40 m/s and an acceleration above 10 m/s² to missing, for the players and for the ball. One warning gives the sums, and no row says it.

- **A new column `kinematics_removed`,** a category: `speed`, `acceleration`, `speed_and_acceleration`; missing where nothing was removed.
- **The ball's acceleration has no bound.** 10 m/s² is a bound for a player. A kicked ball is above it.
- **A speed above 40 m/s stays removed,** also for the ball.
- **The two tests stay apart, as today.** So the ball keeps its acceleration at a row whose speed is removed. The token `speed` stands there, and the ball never has the third token.
- **Counts:**

| Rows | GS | SC | DFL |
|---|---:|---:|---:|
| Ball accelerations that come back | 522,392 | 335,610 | 162,448 |
| Removed speeds, now marked | 15,351 | 231 | 2,469 |
| Removed accelerations of players, now marked | 2,183,648 | 7,356 | 17,413 |

- **No function of the library makes a value from a stored acceleration,** so no metric and no fit changes.

**Red tests first:** a ball row with 50 m/s² keeps it; a ball row with 60 m/s and 50 m/s² loses its velocity, keeps its acceleration and has the token `speed`; a player row with 50 m/s² is missing and has the token; a row with both faults has the third token; a normal row has no token.

## 8. The exact filter weights

### 8.1 The fault

`smooth_frames` and `derive_velocities` use `scipy.signal.savgol_filter`. It solves for its weights with LAPACK, and the last bits hang on the processor and on the version. A tree model can take another branch from the last bit.

### 8.2 The repair

`tracking/preprocess/_savgol.py`: the weights in rational arithmetic, each rounded once to float64. The centre runs through `scipy.ndimage.convolve1d`. The first and the last half window of a segment get the exact one-sided weights, summed with `math.fsum`. It takes the place of `savgol_filter` at `_smoothing.py:81` and `_velocity.py:129-132`.

### 8.3 What changes in the stored values

Between the two kinds of machine, with the code of today (the sample, float32 as stored):

| Group | Rows | vx or vy differs | of these above 1e-9 m/s |
|---|---:|---:|---:|
| GS, SC and DFL together | 93,387,341 | 1,066,434 | 26,684 |

This count is of the rows inside the segments. The 208,549 rows of a one-sided fit are not in it. At nearly all of the rows that differ the value is a residue in a direction in which nothing moves. The formula gives 0 there. 56 smoothed positions differ.

From 4.164.0 to the repair, on the DGX, with the first and the last half window of each segment:

| Group | Rows | vx or vy changes | above 1e-9 m/s | by more than 1e-6 m/s | speed 0 before | speed 0 after |
|---|---:|---:|---:|---:|---:|---:|
| GS players | 39,869,583 | 201,657 | 19,292 | 14,767 | 0 | 30 |
| GS ball | 1,320,377 | 6,933 | 2,498 | 1,736 | 0 | 569 |
| SC players | 28,253,572 | 85,896 | 25,188 | 13,396 | 15 | 340 |
| SC ball | 1,284,877 | 9,689 | 8,835 | 1,698 | 0 | 12 |
| DFL players | 21,867,167 | 353,528 | 3,056 | 2,140 | 0 | 113,404 |
| DFL ball | 1,002,644 | 437,884 | 419 | 302 | 0 | 436,537 |
| All | 93,598,220 | 1,095,587 | 59,288 | 34,039 | 15 | 550,892 |

The repair changes 1.2 % of the 93,580,169 rows with a velocity. At 1,036,299 of the changed rows it takes away a residue alone. A movement changes at 59,288 rows (0.06 %). 6,867 smoothed positions change.

**The largest change** of a stored velocity component is 0.000114 m/s (SkillCorner), 0.0000985 m/s (Gradient Sports) and 0.00002 m/s (DFL). 182 rows change by more than 0.0001 m/s and none by more than 0.001 m/s. A stored smoothed position changes by its last float32 digit at most (0.00000763 m). A velocity comes from these positions, so it can change by more than its own last digit: it does at 39,127 rows. The effect on a fit is not known. Outside the filter steps no function reads a smoothed position (by code).

### 8.4 How the release shows equal bits

1. A test holds the hash of the bytes that `smooth_frames` and `derive_velocities` give for a fixed input: the smoothed positions, `vx`, `vy`, the speed and the acceleration, for the frame rates 10, 25 and 29.97 Hz, with gaps and with a track at rest.
2. Each CI leg runs it (x86). The builder runs the same test file on the DGX (aarch64) from the tree of commit 1. Commits 2 and 3 change no library file. The output of both goes into the record of the gate.
3. The input is written with exact numbers in the test, so that no random generator and no `sin` is part of the claim.

**The evidence before the build.** The parts of the repaired filter ran on the Windows PC (x86) and on the DGX (aarch64) with the same made track of 200,000 rows with holes: the filled gaps, the centre and the edges of the position, the velocity and the acceleration, for the three windows that the sample uses, the speed, and the finite differences of a segment shorter than a window. Each part has the same hash on both. The filter of today has another hash in each of its nine cases. Both machines have the same numpy (2.4.4) and scipy (1.17.1). A Linux x86 machine and another version have not run it: CI does that.

**The promise has a limit.** The Kalman columns (`pos_var`, `vel_var`, `accel_var`, and the method `kalman`) are products of matrices in BLAS. They are equal within 1e-10, as before (decision 103). The methods `butterworth` and `ema` do not change.

### 8.5 A speed of exactly 0

Today the speed 0 nearly never occurs. After the repair 550,892 rows have it: a player or a ball at rest. In the first and the last half window of a segment the filter is one-sided and a residue stays (171 rows). Each function that divides by a stored speed or takes a direction from a stored velocity:

| Function | What it does with the velocity | At the speed 0 |
|---|---|---|
| `_ball_release_dir` (`tracking/_receiver.py:159-181`) | divides by the ball's speed for the direction of the pass | refuses below 1e-9 m/s with `NoReleaseDirectionError`; the action has no receiver and is counted. No change |
| `_bekkers_tti` (`tracking/_kernels.py:554-569`) | the angle between the velocity and the way to the target | the angle is multiplied by the speed, so the term is 0. The value is finite |
| Fernandez-Bornn pitch control (`pitch_control/_fernandez_bornn.py:157-162`) | `arctan2` of the velocity for the axis of an ellipse | below 0.1 m/s the ellipse is a circle, and the axis has no effect |
| The time to arrive of the DAS engine (`_das_engine.py:64-79`, `_das_numba.py:153-159`) | divides by the speed plus `a_max` × `inertial_seconds` | the sum is above 0 for each parameter set of the library |

Each other reader takes the velocity as a number, or its part along a line between two places: the ball carrier, the cover shadows, the Spearman pitch control, the press commitment, the ghosts, the shot and the cross. None of them divides by a speed (by code).

**The tests.** Each of the four rows gets a test at the speed 0 with a known answer. They pass on the base, because these functions hold 0 today. They stand before the change of the filter, and a stored velocity gives them 0 only after it. **The red test of this section:** a player who does not move has the speed 0 (today a residue).

## 9. What each fit does with an estimated position

Each trainer that reads frames names it, in the form of `time_sources`: a field of its `ADAPTER` (`scripts/hf_jobs/registry.py`), a key of its `metrics.json`, and a line of its card. The field has one word for each of keeper, outfield players and ball. It is `None` for a trainer whose data hold no estimate. For `train_ghost_gk`, which makes five models, the field stands by variant.

| Word | Meaning |
|---|---|
| `learned` | read as the provider gives it, estimate or not |
| `learned_not_as_target` | read as a feature. A row whose target is an estimate is left out |
| `left_out` | a row that rests on an estimate is left out |
| `not_read` | the trainer does not read it |

The word speaks of the place and the speed that a training row holds. The team on the ball and the defended goal come from all players as the provider gives them.

| Trainer | Keeper | Outfield players | Ball | Today |
|---|---|---|---|---|
| `train_ghost_gk` default, position_only, full | `left_out` | `learned` | `learned` | `n_unseen_training_rows` in `metrics.json` |
| `train_ghost_gk` sweeper, sweeper_position_only | `learned` (the owner's decision) | `learned` | `learned` | the same key |
| `train_ghost_outfield` | `not_read` | `learned_not_as_target` | `learned` | in the code alone |
| `train_corner_routines` | `learned`: the attacking team's own keeper is one of the places | `learned`; the mark `detected` is in the rows | `left_out`: a corner whose kick only the estimated ball shows has no time and gives no place | `n_places_estimated` |
| `train_gk_retention` | `learned`: the pressure reads the keeper as given. The start of a goal kick reads a seen keeper alone, else the rule point (section 3.6) | `learned` (the pressure) | `learned` | nothing |
| `train_xshot_occurrence`, `train_xcross_attempt` | `learned` | `learned` | `learned` | nothing |
| `train_receiver_model`, `train_xg` | no estimate in a training row: the shipped fits learn from StatsBomb pictures, which list only whom they show. The receiver job also reads Gradient Sports matches, and a gate refused them in the shipped fit | the same | the same | nothing |

A trainer names both `time_sources` and this field, or neither: a test refuses one without the other. The words were read against the code of each trainer. The field of `train_corner_routines` has the words of its default form, and `metrics.json` has the words of the form that ran (`--places detected` leaves the keeper and the outfield players out).

- **No training row changes by this section,** and the field is no part of the token of a stage. So no stored extract gets a new name.
- **A shipped `metrics.json` gets the key with its next fit.** `corner_routines` is not fit in this cycle, so its file gets it later. The three fits that hang on their rows (section 11.2) get it if they are made.
- `detected_targets_only` of `train_ghost_gk` stays: it is a part of the token of its extract.

## 10. The two small parts

1. `_nearest_def_mask` (`tracking/_model_eval.py:205-216`) compares ids as text and with a raw `==`. It gets `ids_match`, the rule of the repository. Red test: a player id of the type float.
2. `FRAME_FLOAT_STORAGE_DTYPE` in `tracking/schema.py` names the storage type of a frame number once. Three places write float32 by hand today (`preprocess/_smoothing.py:257-258`, `preprocess/_velocity.py:279-289`, `bridge.py:882-883`).

No value changes. 14 library lines.

## 11. The data sets and the fits

### 11.1 The stored data sets

| Set | Matches | Holds velocities | Made new | Ground |
|---|---:|---|---|---|
| `tc3` | 179 | yes | **yes** | sections 6 and 8 |
| `xshot115` | 115 | yes | **yes** | sections 6 and 8 |
| `xshot17` | 17 | yes | **yes** | sections 6 and 8 |
| `xcross_probe` | 2 (GS) | yes | **yes** | the cross model reads the ball's speed there, and the model and its probe must have one filter |
| `corners` | 1,229 | yes | no | no trainer reads a velocity or a smoothed position of it (by code: `train_corner_routines.py`, `corners/_encode.py`). `corner_routines` does not name the mark `kick_estimated`, and free kicks and throw-ins are no corner. The comment in `datasets.toml` names the three things that the set does not hold: the exact filter, the mark of a removed value, and the new kicks of free kicks and throw-ins |
| `sb360`, `sb_open` | | no | no | nothing of this cycle touches StatsBomb |

The last staging of the three large sets took 29 minutes on the DGX.

### 11.2 The fits

| Fit | Reads | Made again |
|---|---|---|
| ghost keeper: default, sweeper, full | the ball's velocity, the phase | yes, 3 |
| ghost keeper: position_only, sweeper_position_only | the phase: 272 of 241,018 and 274 of 249,821 training rows of the sample get another one | yes, 2 |
| ghost outfield: default, position_only | the ball's velocity; the phase: 337 of 414,116 rows | yes, 2 |
| keeper retention: skillcorner, default | the pressure, which reads velocities. The variant default learned from Gradient Sports and was not in the round of 4.164.0 | yes, 2 |
| shot: default, for the public and the extended set | the ball's speed | yes, 2 |
| cross: default | the ball's speed | yes, 1 |
| shot: position_only (2), cross: position_only (1) | places alone, no changed row by code | only if a training row changes |

- So 12 fits, or 15. The staging gives the answer for the last row: the rows of the old and of the new set are compared, column by column. Equal rows give no fit, and the shipped files stay. Their labels were measured with no change on the sample, and their training rows were not made.
- Each fit has the gates of its last fit, with the limits written before the run. A model that fails a gate does not ship. The failure goes to the supervisor and the owner before a next step, and there is no second fit with a changed gate.
- The receiver model, the corner models and the models of events alone read none of the changes (by code). They stay.
- **The price:** the round of 4.164.0 had 14 fits, 159 jobs, 10.59 job hours and about 0.32 dollars. The launch question gives the number of jobs from the dry run.

## 12. The order, the commits and the gates

1. The build on one branch, test first.
2. The reviews of the build by the two reviewers and the supervisor.
3. The guards of the repository by path, then a full CI run of the finished tree on a throwaway branch, after the owner's yes.
4. The final review and the diagram check with a written record. The gate of commit 1, then its push with a draft pull request, after the owner's yes.
5. The staging of the four sets from commit 1, the comparison of the training rows (section 11.2), the upload after the owner's yes, and the record of the sets.
6. Steps 3 and 4 for commit 2.
7. The preflight, the launch and the fetch of the fits from commit 2, each after the owner's yes.
8. The review of the fitted part, then steps 3 and 4 for commit 3.
9. The merge, the tag and the release, each after the owner's yes.

| Commit | What it holds | Why it cannot be in the commit before |
|---|---|---|
| 1, the code | the library, the scripts, the tests, the documents, this spec and its plan | |
| 2, the record of the data that commit 1 made | `scripts/hf_jobs/datasets.lock.json`, the campaign file, the comments of `datasets.toml`, the tests that pin the lock, one entry of the CHANGELOG | the staging refuses a tree with changes and writes its commit into the set |
| 3, the models that were fit from commit 2 | the weights with their metrics, cards and hashes, the tests that pin them, the results in the CHANGELOG | a launch needs a pushed commit with a green CI run that holds the lock |

## 13. The size

| Part | Library | Scripts | Basis |
|---|---:|---:|---|
| 3, the keeper values with a mark | 180 | 0 | estimate, from the note of 2026-12-07 with ten groups of code |
| 3.3, the mark as a number in the feature lists, one time in each | 8 | 0 | estimate |
| 3.3, the keeper arm of rest defense, the numbers of `gkdv` and the option set | 15 | 0 | estimate |
| 3.4 and 3.5, the summaries, the probes, the calibration and the study scripts | 17 | 14 | estimate: 11 lines for the summaries, 3 for the probes, 3 for the calibration; 1 to 4 for each of five scripts, and 3 for the manifest of `build_gkdv_arm_values.py` |
| 4, the share function | 100 | 0 | estimate, from `add_visible_area_coverage` (107 lines with its text) |
| 5, the touch in the air | 0 | 0 | no build |
| 6, the second search and the throw-in fault | 15 | 0 | estimate, 10 to 20 |
| 7, the mark of a removed value | 30 | 0 | estimate |
| 8, the exact weights | 115 | 0 | the file of the earlier branch has 110 lines, and 5 lines at its callers |
| 9, the word of each fit | 0 | 37 | the earlier estimate of 32, and 5 for the words by variant |
| 10, the two small parts | 14 | 0 | estimate |
| **Sum** | **494** | **51** | |

The tests take about 1.5 to 2 times these lines, by estimate. The owner heard "about 460 library lines". A count far from it, or a split, goes to the owner through the supervisor. The plan names the stop at which the lines are counted.

## 14. What changes for a user who upgrades

- **A user of keeper metrics on Gradient Sports or SkillCorner** gets values where there were none, and a mark beside them. To have the values of 4.164.0:

| Output | What to do |
|---|---|
| The shot, the influence and the rest-defense columns | set a keeper value to missing where its mark is true |
| The corners | the same for each of the two moments. A change or a displacement is missing where one of the two marks is true |
| `gk_decision` | leave out the rows whose mark is true |
| `gkdv` | leave out the frames whose defending keeper has a true mark. The frames that remain are those of 4.164.0, at each stride |
| The keeper distances of `xg_features` | set the two to missing where `pre_shot_gk_reads_estimate` is true for the same shot. `xg_reads_estimate` speaks of the defenders too |
| The three summaries | do the step above on the rows, then make the summary |

- **The mean of a keeper changes** in `summarize_gk_decision` (65 of 81 rows of the sample) and in `aggregate_by_keeper`. The keeper columns of `summarize_rest_defense` get values: 72 of 80 rows by match had none. `keeper_estimated_share` says how much rests on estimates.
- **A user of the keeper's height in rest defense on Gradient Sports** gets a lower bound where `rd_gk_line_height` is 27.49 m or more: 850 of 5,734 samples (section 3.3).
- **A user of `add_xg` with a model of the variant `players`** gets an xG at shots that had none, with a true `xg_reads_estimate`.
- **A user who fitted a model on a feature list with a keeper value** fits it again. A new object refuses the old trees. **A `VAEP` object that was stored whole rates on, and no error says so** (section 3.3).
- **A user whose `VAEP` list holds one function object two times** gets its columns once.
- **A user with an option set of their own** changes nothing. The mark is missing there.
- **A user of `resolve_detected_keeper_xy`** calls `resolve_keeper_xy` and reads the third value. The option `assume_keeper_observed` is gone there.
- **A user of the drop reasons `keeper_undetected`** of `gkdv` or `gk_decision` finds them no more. The rows are in the output with a mark.
- **A user who stored frames** derives the velocities again to have one filter in one table. Two tables of two versions differ in the last bits, and at rest.
- **A user who stored SkillCorner actions** converts them again: 779 of the 49,037 rows of the sample have another `action_id`.
- **A user of `run_tracking_features`** gets the seven columns of `add_detection_coverage` in the default run.
- **The lakehouse** reads keeper columns in about 20 files. It gets a note with the names of the marks, the columns that get values, and the seven new columns of the default run.

## 15. Sources

| File | Hash | What |
|---|---|---|
| `l3_12b_counts.md` | `d6fe121858e9de47` | the counts of sections 1, 4, 5, 6, 7 and 11.2 |
| `l3_corner_keeper.out` | `fc33cadbb7fb4a0d` | the corners of section 3 |
| `VELOCITY_COUNT.md`, `full.out` | `72006892b32c2b4d`, `53d8a0fd5079d7b4` | section 8.3, between two machines |
| `EXACT_COUNT.md`, `exact.out` | `77ac759dbbd30a60`, `f9e5f7fcf6835a64` | section 8.3, from the release to the repair |
| `l3_keeper_readers_r2.out` | `0cbaed191ba2eb13` | section 3.3, the values that come and the origin of a goal kick |
| `l3_counts_r2.out` | `f7cd55ecaa7eb369` | sections 3.1, 3.3 (rest defense, the keeper arm, the default stride, Gradient Sports corners) and 4 |
| `l3_means.out` | `b8ac66ad91d59275` | section 3.4 |
| `clamp/sample.copy.out`, its script | `94bee1982d2b1044`, `1633401fa66adeb2` | section 3.3, the limit of 27.5 m |
| `l3_contact_test_again.out`, its record | `7b0259c88f581093`, `d686adfb6fc0ba2f` | section 5, the repair |
| `l3_air_rule_half1.out`, `l3_air_rule_result.md`, the record | `e3ac990da9b070ec`, `ebd9d22f06718af8`, `abe6995f3bfb7508` | section 5, the try |
| `LARGEST_COUNT.md`, `largest.out` | `9cad3691f15fc02c`, `3de5bad6edeb8a9f` | section 8.3, the largest change |
| `bits.py`, `bits_pc.out`, `bits_dgx.out` | `80e7b26155cf314e`, `2498addb79979c89`, `d05b24f5cee1dfd0` | section 8.4, position and velocity |
| `bits3_pc.out`, `bits3_dgx.out` | `6676b09b15de6518`, `58c6d4f3475d45f3` | section 8.4, acceleration and finite differences |
| `stored_list.out` | `a0468596bad5ccbf` | section 3.3, a stored object |
| `double_mark.out`, its script | `4592774dc960ba96`, `cc389457268c6b2c` | section 3.3, a list with the mark two times |
| `l3_marks.out`, `l2_rows.out` | `cae9072fd05876a2`, `502499ff603cec54` | section 2.3, and the rows with no place of section 4 |
| The owner's rulings of 2026-12-07 | `603cf56518e5908b` | section 2.1 |
