# Actions with no time, the estimated kick of a corner, the DFL penalties and direct free kicks, and the last raw reads: design

| | |
|---|---|
| Date | 2026-12-26 |
| Status | Approved by the owner on 2026-12-26 at 09:42:25Z, after round 5 of the reviews |
| Base | `main` at `f5ce0527` (the release 4.163.0). Branch, when the owner approves the spec: `feat/actions-with-no-time` |
| Commits | Three: the code, the record of the data that this code made, the models that were fit from that data. The ground of the second and the third is provenance (section 10) |
| Records | Amendments to ADR-141 (the rule and the figures of a whole match), ADR-146 (the kick of a corner), ADR-137 (the DFL shots). No new ADR is planned |

**This spec and its plan go into the commit.** No message id, no finding id and no section of this file goes into the library, the tests or the docs.

**Words of this file**

- "R" is an action with no `time_seconds`. Its place in the order of `action_id` is known.
- "Measured" means a count from a named result file (section 14). "By code" means that somebody read the named lines and ran nothing. "Estimate" is the builder's judgment and no measure. "Not known" means that no number exists.
- "The sample" is the 30 SkillCorner matches of the standing sample, if the text names no other. It has 49,039 actions and 101 of them are R. The 7 DFL and 10 Gradient Sports matches of the sample hold no R.
- "Other row" is a row that is not R: an action, a frame, a team row, a training sample.
- A line number is a line of the base.

**Each number of this cycle is exploratory.** The sample holds matches of the season 2025/26. This file gives sums over all matches alone.

## 1. What a user gets

1. **No silent wrong value next to an action with no time.** Today a value beside it can be wrong, or nobody can know it: on the sample 24 of the 34 rows of the table in section 3.4 show it. After this cycle the value is right, or it is missing with a mark. A figure of a whole match keeps a value, with a mark and its range.
2. **The xG of each shot counts in the match outcome.** `compute_match_outcome` of 4.163.0 leaves out the xG of a shot with no time, and its report still counts the shot. On the sample 14 of 60 team rows change.
3. **A corner whose kick only the estimated ball shows has its kick in the actions too.** The corner table can have it since 4.162.0, when the caller passes a second table. The action row still says that the time is a limit, or it has no time. 33 of 275 corner rows change.
4. **A DFL penalty and a direct free kick at goal are shots.** Today a penalty has no action row at all. A direct free kick is a short free kick that succeeded. The 7 matches hold 3 such penalties and 4 such free kicks.
5. **Each trainer says which times it learns from.** Today no trainer reads the mark of a time.
6. **No script reads a raw provider file for what the typed tables hold.** Four places still do.

## 2. What is in and what is not

### 2.1 The owner's words

**Decision 223** (2026-12-26 01:14:49Z): **"Form 1"**. The words of the form as the owner got them: "the calculations on actions move to the common typed tables. With it come the three things that you moved to L2 on 12/09: when an action has no time or no period, each value that depends on it becomes missing with a mark, in place of a wrong value"; "For corners: a kick time from the estimated ball"; "For xG: DFL penalties and direct free kicks get their shot rows (7 on the seven public matches), and the three models that learn from these rows are fit again"; "Price: not measured … The spec gives the measured size, and a split comes back to you as one question"; "A part with 0 rows in your data gets no build, by your rule of 12/11."

**Two corrections of that text,** both told to the owner by the supervisor:
1. The calculations on actions are on the typed tables since the releases 4.159.0 to 4.161.0. What is left is the four raw reads of section 7.
2. The kick from the estimated ball is in the corner table since 4.162.0. What is left is the action row (section 4).

**Decision 228** (2026-12-26 02:53:21Z): **"1"**, to the question "Which form do you want: 1, 2 or 3?" on the figures of a whole match. The words of form 1 as the owner got them: "the value, with a mark and its range. ... The figure takes the middle of the possible range. The row says how many of its spells are open, and the report gives the lowest and the highest value. ... Price: about 30 to 50 library lines. That is the builder's estimate, not a measure." Section 12 holds the three forms with their measures, and the design.

**Decision 229** (2026-12-26 03:53:43Z): **"1"**, to the question "Which do you want: 1, 2 or 3?" on the lowest and the highest value of a team figure. The words of option 1 as the owner got them: "when the caller asks for them. The value and the count of open spells come always, at the speed of one call (0.09 s). The range comes with one argument. It gives the most value because the same range is there for a caller who wants it, and no other caller pays 9 to 42 s for a match." The same question told the owner how the middle of decision 228 is read: "The value is the figure with the action in the middle of its time range. It is not the centre between the lowest and the highest value, as my sentence could be read. So a count stays a whole number and a share fits its count." Before this word the owner also had three numbers that correct or complete those of decision 228: the figure `pass_tempo` can move by 3.65 % at most, the part takes 90 to 130 library lines by estimate, and a call with the range takes 9 s in the middle and 42 s at most.

**Decision 195** (2026-12-25): "In L2, with the new fits". It moved the DFL shot rows here.

**Ruling 4 of 2026-12-07:** "a reader blanks only `order_only`, a placeholder keeps its value with `time_source` on the row, and each trainer names its time sources"; its purpose: "so that 3b can measure with and without them".

**Ruling 12a of 2026-12-07:** "a kick found on an extrapolated ball kept with its own mark, in L2".

**Item 13 of 2026-12-07:** "the kick-search defect repaired in L2 with its own test".

**The approval of this spec** is one question to the owner. It names the lists of 2.2 and 2.3 with the number of their rows, 22 and 5, and it says that no row of them is the owner's decision before the answer. It also names the size (below) and the count of commits, three (section 10). The answer goes into this section in the owner's words.

**The answer** (2026-12-26 09:42:25Z, in the session of the first builder): **"Yes, build it (Recommended)"**. The words of that option as the owner got them: "The gold standard: one rule for each calculation, so a value that hangs on an unknown time goes missing with a mark. Choices 6 to 9 name where that is not proven. I build all parts in one cycle, with the 22 choices and the 5 exclusions as they stand." So the rows of 2.2 and 2.3 are the owner's decisions now, with the size as upper limits and the three commits. The question named what the yes does not approve: "no commit, push, pull request, CI run, download, install, upload, delete or job. Each of those has its own question."

**The size, a sentence of decision 223 that this spec does not meet.** The question that decision 223 answered says "The spec gives the measured size". No spec can meet that before a build. In its place this spec gives upper limits, most of them estimates, and a count at three stops of the build (section 11). The supervisor told the owner the limits at 04:55Z, at 05:35Z and at 06:21Z on 2026-12-26. It is no ruling of the supervisor. The owner decides it with the approval of this spec.

### 2.2 In

| Part | Section |
|---|---|
| The rule for the values of other rows, in the 34 rows of the table in 3.4 | 3 |
| The estimated kick in the action row of a SkillCorner corner | 4 |
| The figures of a whole match, in the form of the decisions 228 and 229 | 12 |
| The angle to the goal of an action with no place | 4.1 |
| The DFL shot rows | 5 |
| The time sources of each trainer | 6 |
| The four raw reads. This part comes out in one piece if the owner does not want it | 7 |
| The test for the kick search | 8 |
| The fits that follow from sections 3 and 5 | 9 |

**The choices that the owner did not make.** Each row is a ruling of the supervisor. The owner can overrule each of them.

| Ruling | Section |
|---|---|
| The angle of an action with no place is in. It is about a missing place and not about a missing time, so it is beyond the words of decision 223. Its ground is the owner's rule that a bug in reach of a cycle is fixed in it | 4.1 |
| A possession number, a window number and a corner number are names with one convention of the order. This changes three ids | 3.4.5 |
| The built form leaves out some values that are certain: the readers of a possession, `retains`, and the rows of `compute_team_coordination` that read an open dead-ball interval | 3.4.6, 3.4.8 |
| For a table whose `action_id` does not run in time, the range of R is not proven, and the docstring says so. The other form gave R the whole period there. It takes the place of R out of the order, and `score_times` would give another value than today | 3.2 |
| R counts in a look-back, and it has a possession and a `game_state`. Three released answers turn round | 3.9 |
| The alignment is held at three places. A value on which the three agree can differ at another place. That is less than "certain or missing" | 3.4.4 |
| `bridge.to_estimated_corner_kicks` and `estimated_kicks=` go | 4 |
| A caller that passes no `possessions=` loses `t_kick_latest` for 31 of 275 corners | 4 |
| `gk_detected_fraction` keeps a value and has no mark in its own column | 4 |
| `corner_routines` does not learn from the 33 new kicks (195 to 228 corners) | 6 |
| A training row with an open score or phase goes | 6 |
| A fourth fit, the keeper retention model | 9 |
| The staged corner set is not made new | 9 |
| The stored result `docs/research/xtgk_possession_value/gate.json` is not made again | 9 |
| "The middle of the possible range" of decision 228 is the middle of the time | 12.2 |
| Three figures do not take form 1 of decision 228 in full: `n_losses`, the win probability with an open end of the match, and the count of open spells, which is one number for both teams | 12.2, 12.3 |
| `scripts/validate_xtgk_v2.py` stays as it is | 3.4.5 |
| The brief merge across the break is repaired in this cycle. It is a fault beside the rule, so it is beyond the words of decision 223. Its grounds are two sentences of the owner: "fold in both bug fixes in cycle 1 if relevant to this cycle (do not defer in that case)" (2026-11-28) and "if minimal effort, we do not defer" (2026-12-15) | 3.3 |
| The turnover search of `EmpiricalTurnoverValue` ends with the period. The function gets the scan of form W in this cycle, and a time range says nothing across a break, so the rule needs an answer there in any case. The two sentences of the owner at the brief merge are its ground too | 3.4.6 |
| The readers of a possession have the form of 3.4.6. It kept 0 wrong values on 4,000 made tables and on the sample. That is no proof for each table | 3.4.6 |
| The range on request can be narrower than the true one in the cases that section 12.2 names, and a count per minute has no highest value where the minutes go to 0. That is less than "the lowest and the highest value" of decision 229. On the sample no count leaves its range, also where the R of two neighbouring gaps move together | 12.2 |
| `n_candidate_frames` of `link_actions_to_frames` is missing for the 1,812 rows with the mark `reception` too, and not for the 101 with no time alone. It is beyond the words of decision 223. Its ground is the same rule of the owner as in 4.1 | 3.7 |

### 2.3 Not in, with the ground

| What | Ground | Source |
|---|---|---|
| A missing period | 0 of 193,017 actions: the 47 matches of the sample, with 28 StatsBomb and 51 Wyscout matches beside them | `l2_rows.out` |
| A frame row with no time | 0 of 97,524,082 frame rows | `l2_rows.out` |
| The spectrum of the signal `possession` in a window of a half that holds a possession with an open edge (`coordination/_signals.py:352-365` holds the last team across a window that is not there) | 0 of the 62 halves have a score there. The docstring names the limit | `coord_rule5.out` |
| The training label of R itself, over the next ten actions, with its two links | 0 of the 101 labels change | `l2_rule.out` |
| The kick of the third corner of item 13 | Nobody can decide it. Its row says that the time is a limit | `cases.out` |

Each of the five is a ruling of the supervisor. The ground of the first four is the supervisor's reading of the owner's words of 2026-12-11: a part with 0 rows gets no build. The third rests on the count 0 of 62 (`coord_rule5.out` `e2bb92720ff3156e`). The ground of the fifth: a kick that nobody can decide is no value. The owner can overrule each of them. No row of `TODO.md` is made for them.

**The second corner of item 13** has no kick today either. Its possession starts more than 10 s after the last rest at the flag (`cases.out`). By ADR-146 such a possession follows a later kick that no detected frame shows. So "none" is the right answer of the search on detected frames.

**What stays for them is what 4.163.0 does.** A test holds that (section 3.7).

## 3. The rule for the values of other rows

### 3.1 The rule in one sentence

A value of another row that depends on the time of R is kept when each time that R can have gives the same value. Otherwise it is missing, with the mark of its function. The built form also leaves out some values that are certain; section 3.4.8 counts them. A figure of a whole match is the one exception, by decision 228: it keeps a value, with a mark and its range (section 12).

ADR-141 names this rule "line E" and leaves it to this cycle. The records change with it:
- **ADR-141, line C1 and point 2c** say that R has no place in the order of time. So it is not the previous or the next action of another row. R now has the place that `action_id` gives it, and a time between two limits.
- **ADR-141, "The limit until L2"** goes.
- **ADR-146, point 3** takes two answers from point 2c: a look-back leaves R out, and R has no possession number. Both turn round with their ground, and so does the missing `game_state` of ADR-141 (section 3.9).

### 3.2 One reader of the limits

```python
# silly_kicks/_missing.py
def time_range(actions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The earliest and the latest second of each row, as float64 in row order. A row with a time has it as both."""
```

- R lies between the nearest row with a time before it and the nearest one after it, in its game and period.
- With no such row before it, the earliest second is 0.0, or the latest second if that is below 0. With none after it, the latest is `inf`.
- The order is the one order of the library, `_chronological_order` (`spadl/utils.py:1765`): the time, then `action_id`, with R beside the row that precedes it in `action_id` order. For ids that run in time it is the order of `action_id`. For a table whose ids do not run in time the earliest second is still never after the latest one, and `score_times` keeps its value of today. The range of R is not proven for such a table, and the docstring says so. The other way is the range from 0.0 to `inf` for each R of such a table. It is not taken: form O says that R keeps its place in the order, and `score_times` gives the latest second of that place today. Each converter refuses such a table (`_assert_chronological_action_id`, called at `spadl/utils.py:1961` and `atomic/spadl/base.py:94`). In the 47 matches of the standing sample 0 of 71,898 actions with a time have a time before that of the row before them (`ids_time.out`).
- With no `action_id` column, the row order of the table is the order.
- A row with no period gets NaN twice, so each function treats it as it does today.
- A time that is a limit (`time_source` is `reception`) is a time here (section 3.6).

`score_times` (`spadl/_goals.py:124`) holds a part of this today: the latest second of a goal. It then reads `time_range`, so the search for the neighbours exists once.

**What the reader replaces.** On 2026-12-09 two forms were built and then left out. One bounded R by its neighbours and needed net 325 library lines (`k27_k26.diff`), most of them for the labels over the next ten actions. Those labels cannot change any more, because each converter gives R its place (section 3.5). The other form left R open over its whole period. Neither comes back as it was.

### 3.3 Four forms, by what a function reads

| Form | When | How |
|---|---|---|
| **O, order** | The value needs the place of R and no time | R keeps its place. Nothing becomes missing |
| **W, window at a row** | The value reads the rows in a window that starts at an action | The rows of a window follow the order, so they are the first `k` rows after its start. The ranges give the least and the largest `k`. The scan reads the rows in their order and collects each answer that a `k` between the two can give. One answer is kept, more than one is missing (below the table) |
| **F, moment of a frame** | The value is read at a frame | For each R the limits say "before", "after" or "open" for the frame. An open R that can change the value makes it missing. Two ends are not enough here: a window can lie between them |
| **G, gap** | The value asks if a gap reaches a limit `h` | Two questions. **Does a gap somewhere between two rows with a time reach it** (`add_possessions`, `>=` 7 s, `spadl/utils.py:1001`): with `m` rows R between them and a gap `g`, none does if `g < h`, and one must if `g >= (m + 1) * h`. Between the two the answer is open. **Does the gap between a row and the row directly before it pass it** (`value`, `>` 10 s, `vaep/formula.py:32`): the ranges of the two rows give the shortest and the longest gap. The answer is sure if both lie on the same side of the limit. Beside an R in a gap `g` they are 0 and `g`, so it is sure for `g <= 10` s and open above |

**Form W in full.** The start `i` and a later row `j` have the ranges `[lo, hi]` of 3.2, and the window is `w` seconds.
- The shortest time between them is `max(0, lo[j] - hi[i])`, and the longest is `hi[j] - lo[i]`. Row `j` is in the window for certain if the longest is in it. It can be in the window if the shortest is.
- **Each function keeps its own comparison and reads it twice,** with the longest and with the shortest time. No common helper computes the ends of a window, because the functions do not agree on a row at exactly `w` seconds (table below). For two rows with a time both reads are the comparison of today, so such a row stays on its side.
- A look-back reads the same two times, from the later row to the earlier one.
- The window of a corner has two ends, the kick `t0` and the outcome or 6 s after the kick, `t1`. A row is in it for certain if `lo >= t0` and `hi <= t1`. It can be in it if `hi >= t0` and `lo <= t1`.
- A label with an xG is the largest xG of the goals in the window. It is kept if the largest one of the certain rows is also the largest one of the possible rows. A goal of the row itself counts at each place.
- A function that also reads a possession, or that stops at the first event of a kind, reads the rows one by one. At each row it holds the answers that are still possible. So an answer that only a place between the two ends gives is found.
- The scan at the two ends of the range alone is not enough. Example for `retains`: a pass of team 1 at 0 s, a foul of team 1 at 1 s, a free kick of team 2 with no time, and passes of team 2 at 9.5 s, 13.5 s and 30 s. The label is 0 at both ends of the range of the free kick. It is 1 in the middle, because there the possession of team 2 is another one.
- With two or more R the ranges are read as if each R moved alone. So the rule can call a value open that is not. It never keeps a value that is not sure.

| A row at exactly `w` seconds | Functions |
|---|---|
| Out | `retains` (`xtgk/_retention_labels.py`), VAEP `scores` and `concedes` by time (`searchsorted(..., side="left")`, `vaep/labels.py`) |
| In | The secured window of `add_packing` (`tracking/_packing.py:446`, with `1e-9`), `EmpiricalTurnoverValue` (`xtgk/_turnover.py:80`), `add_pre_shot_gk_context` (`spadl/utils.py:763`, a look-back), the set piece before a shot in `xg_features` (`xg/_features.py:95`, a look-back), `compute_corner_chance_quality` (`corners/_effectiveness.py:72-76`, both ends) |

**The check** (`formw.out`, `toys.out`; exploratory). A sweep over 46,726 places on the sample, for `retains`, VAEP `scores` and `concedes` by time and the secured window of `add_packing`:

| | The sample, 30 matches | 640 made tables, 307 with two R in one gap, 4,850 rows for each function |
|---|---:|---:|
| The rule keeps a value that the sweep does not give | 0 | 0 |
| The rule says "open" and the sweep has one answer | 0 other rows, and the label of 1 R | 94 |
| The two ends agree and the sweep differs | 0 | 395 |

So the counts of 3.4 that were made at two ends hold for the sample, and the made tables say why the build does not use them.

**Form G with the brief merge.** `add_possessions` has two arguments that are off by default, `merge_brief_opposing_actions` and `brief_window_seconds`. They take away the start of a possession when the first team is back in a short time. That time is between two rows, so it is read with the shortest and the longest distance of form W: the two rows are within the time for certain, or can be. A start is sure if the gap makes it for certain, or if the team changes and no merge can take it away. A start is possible if the gap can make it, or if the team changes and no merge takes it away for certain. On the sample 7 of 48,908 pairs of neighbours with a time are open with 2 actions and 2.0 s, 8 with 3 and 3.0 s, and 0 with the defaults. A sweep gives the same pairs (`brief.out`).

**A fault of the release in the same merge.** It compares the first row of a period with the last row of the period before. So it can take away the start of the team that comes back in the second half: 5 starts in the 30 matches, with 2 actions and 2.0 s as with 3 and 3.0 s. The merge then needs a row before it in the same game and period. The atomic twin has the same line and the same repair (`atomic/spadl/utils.py:452-500`). The option is off by default, and no caller in the library or the scripts sets it. Each twin gets a test that is red before the repair, and the CHANGELOG names the repair as a fix.

**The table in the docstring** (`spadl/utils.py:1126-1138`) gives precision and recall of this option on 64 matches of the World Cup 2018. It is older than the repair, and this cycle does not measure it again. The repair gives back at most one start at a break, and the sample has 5 in 30 matches. So its means with two decimals hold by estimate and not by a measure. The docstring gets one sentence that says so.

With no R in the table each function takes the path of today, once, and makes no second table.

### 3.4 The table of the functions

"Changed" is the number of other rows with another value on the sample (`l2_table_r2.md`). "Missing" is a row whose value the rule sets missing. For the two functions of section 12 it is a row with an open figure. "Wrong today" is a value with no mark that is another one at each place of R. "Sure and missing" is a value that is missing today and the same at each place of R; the cell names it where it is not 0. One row can be in two of these classes by two columns. A cell that names another file has its count from there. The table has 34 rows, and one row can hold up to three functions. 24 rows show another value in a row with a time. `EmpiricalPossessionValue.fit` changes for R alone, `stoppage_summary` is a count of a training record, and `boundary_metrics` raises today.

| Function | Form | What changes | Changed: missing / wrong today |
|---|---|---|---|
| `resolve_next_touch_receiver` | O | R is a touch, so it can be the next one. Today it is left out | 0 / 2 of 48,938, and 5 sure and missing (`l2_rule.out`) |
| `EmpiricalTurnoverValue.fit` | O, W; through the possession | The search for the opponent's first shot keeps R in its place. It reads the possession of each row (3.4.6). With a finite `window_seconds` its window is form W; `scripts/validate_xtgk_v2.py:198` sets 10 s | 0 / 1 with no window; 0 / 0 with 5, 10 and 15 s (`l2_possession_readers.out`) |
| `EmpiricalPossessionValue.fit` | through the possession | Today a row with a missing possession enters the mean of its cell with a known 0. After the change it is in no mean. The rows before it follow 3.4.6 | 0 / 0 of 48,938, and 8 of the 101 R: 6 are open and 2 are in 3.4.8 (`l2_two_readings.out`) |
| `identify_corners` | O | A corner with no time gets the number of its place, not the last number of its period. No other column changes | 0 / 14 of 266, and 7 of the 9 corners with no time themselves, in 6 matches (`facts.out`) |
| `add_packing` | O, W | The receiver by order; the secured window of 3 s | 11 / 10, and 3 sure and missing (`l2_rule.out`, three places). The secured window alone has 14 open rows by its exact form (`formw.out`) |
| `retains` | W | The window of 10 s | 138 / 0 |
| VAEP `scores` and `concedes` (the atomic ones look ahead by rows alone) | W; by possession through `add_possessions` | The time window, or the possession | by time 52 / 0; by possession 36 / 0 of 48,938 (`l2_turn.out`), and 2 more in the built form (3.4.8) |
| `compute_corner_chance_quality` | W | A shot with no time can be in the window of a corner | 0 / 0 of 195 (`l2_turn.out`) |
| `add_gk_role`, standard and atomic | O | R counts as one step of the look-back (section 3.9) | 0 / 0 of 48,938 (`l2_turn.out`); atomic 0 / 0 of 75,286 (`l2_turn_atomic.out`) |
| `add_pre_shot_gk_context`, standard and atomic | O, W | R counts as one row of the look-back, and in its 10 s by its range (section 3.9) | 0 / 0 of 48,938 (`l2_turn.out`); atomic 0 / 0 of 75,286 (`l2_turn_atomic.out`) |
| `xg_features` | W | A shot after a set piece with no time reads an earlier set piece today | 0 / 0 of 707 shots (`l2_turn.out`) |
| `add_ball_contacts` | W | The window of the row before R ends at R. A contact before the latest second of R is open | 85 / 0 |
| `add_possessions`, standard and atomic | G | R gets its possession where the order or the gap decides it. From an open limit to the next sure one the possession is missing | 0 / 0 of 48,938 (`l2_turn.out`); atomic 10 / 0 of 75,286, in 1 match (`l2_turn_atomic.out`) |
| `value`, `offensive_value`, `defensive_value` | G | The gap of 10 s to the action directly before, by its shortest and its longest length | 93 / 0 of 48,938: the rows right after an R. The other 8 have the same value both ways (`l2_value_seen.out`) |
| `compute_defensive_credits`, `add_defensive_credit` | through `add_possessions` | A chain that reads a missing possession has no credit | 7 / 0 of 48,938 actions. 7 credit rows are there at some places alone, beside 15,704 |
| `possession_windows_from_actions` | through `add_possessions` | A window whose edge is R has no such edge (line B) | 119 of 8,195 windows |
| `compute_team_coordination` | through the windows; F | The same. It also reads the dead-ball intervals of SkillCorner from the times of the actions (`_event_intervals`, `coordination/_windows.py:544`). An interval whose edge is R is open, and so is each row that reads a segment that it can cut (below) | by family: 238 to 13,627 / 0 to 805 (table below) |
| `compute_match_outcome` | through `add_possessions` | Sections 3.4.1 and 12 | 2 / 12 of 60 |
| `compute_rest_defense` | through `add_possessions` | Section 3.4.2 | 33 / 0 of 21,947, and 1 more in the built form (3.4.8) |
| `compute_team_kpis` | through `add_possessions` | Section 12 | 58 / 35 of 60 |
| `add_off_ball_run_values` | through the next touch | The receiver | 0 / 1 of 48,938, and 3 sure and missing (`l2_seven_xt.out`) |
| `prepare_receiver_training_data` | through the next touch | The label | 0 / 12 of 211,984: 10 rows of today are gone at each place, and 2 have another label. 30 rows come |
| The score at a frame (both ghosts, xCross, `build_opportunities`) | F | A frame between the two limits of a goal has no score | 1,538 / 0 of 180,119 frames |
| The phase at a frame (both ghosts) | F | A frame whose last set piece can be R has a phase only when each place of R gives it | 6,141 / 0 of 180,119 |
| The xShot label at a frame | F | An open shot makes a label 0 missing. A label 1 stays | 1,635 / 0 of 360,238 |
| The xCross label at a frame | F | The same code | 0 / 0 of 360,238 |
| `build_opportunities` | F | A spell with an open score or outcome is no opportunity | 5 / 0 of 8,390 spells |
| `event_stoppage_spans` | F | A span whose edge is R is `unknown` between the two limits | 94 of 2,431 spans |
| `stoppage_summary` | F | Today a label with no time is searched as the last frame of its period (`tracking/_stoppages.py:399-407`). It goes out of `labels_in_dropped` and into a new count, `labels_no_time`. Both stand in the record of a training | at most 8 labels of xShot, 0 of xCross (`l2_rows.out`). Who reads its keys: 3.4.7 |
| `boundary_metrics` | through the possession | Today it raises `TypeError` for an `Int64` column with a missing number (`spadl/utils.py:1373`). So it fails for each SkillCorner table with an R. A pair of rows with a missing number goes out of all three figures | 30 of 30 matches raise: each has an R with no number (the error: `l2_possession_readers.md`; the matches: `formw.out`) |
| `WinProbabilityModel.fit` | F | A goal or a red card whose limits hold the edge of an interval: the row is left out | 58 / 0 of 5,802 rows, in 7 matches (`l2_turn.out`) |
| `compute_win_probability` | F | Section 3.4.3 | 0 / 0 of 48,938 |
| `goal_leverage` | through `compute_win_probability` | The same | 0 / 0 of 48,938 |
| `add_elastic_sync` | Section 3.4.4 | The alignment | 15 / 46, and 21 sure and missing (`l2_rule.out`) |

**`compute_team_coordination`, rows of each family** (`l2_exact_edges.out`, five places: both ends, 0.001 s inside them, and the middle). A window whose edge is R has open edges, so each of its rows is touched. The first draft had larger numbers for "wrong today": R stood 0.001 s inside its range there, and a window of today that begins or ends exactly at a neighbour of R then stood at no place.

| Family | Rows | Missing by the rule | Wrong today |
|---|---:|---:|---:|
| `pair` | 151,320 | 13,627 | 805 |
| `cluster_player` | 434,600 | 6,284 | 0 |
| `pair_phase` | 344,190 | 5,108 | 0 |
| `spectral` | 206,425 | 2,975 | 0 |
| `cluster_team` | 33,028 | 656 | 4 |
| `team_sync` | 16,514 | 240 | 0 |
| `rsi` | 16,514 | 238 | 0 |

The dead-ball intervals of the 30 matches with the limit of 25 s are 1,325. 92 of them exist at some places of R alone, and none is wrong at each place. Of the 8,195 windows 79 exist at some places alone, and 40 at none.

**Which rows an open dead-ball interval reaches.** The sample has one R in a gap alone, so the case of two has its own check below. An interval cuts the series of the teams and the players into parts: the segments of a team and the runs of a player. The filter and the phase read a whole part at once (`coordination/_signals.py:556-586`, `:739`). So R can change a window that does not hold the interval. A rule that opens only the windows that hold the interval keeps a value that changes in 450 rows of the sample (`coord_rule_r1.out`).

The built form:
1. An interval whose edge is R is open as a whole, from the earliest second of its start to the latest second of its end, if that is longer than the limit. `StoppageEvidence` gets the field `open_intervals`, of the form of `intervals` and empty by default. `intervals`, `dead_seconds` and `n_splits` hold the certain intervals alone. The report gets the count `n_open_stoppages`.
2. The parts are made twice: with the certain intervals, and with the certain and the open ones. A run is equal if its two edges are the same in both. A segment is equal if its edges are the same and each run of its players that it reads is equal: a team signal reads the filtered positions of its players, the estimated ones too. A part that is equal in both is the same at each place of R, because each place cuts away no less than the first set and no more than the second. In the sample 0 of 3,306 segments with the same edges read a run that differs.
3. A row is open if a part that it reads and that lies in its window is not equal in both. A row of teams reads their segments, a row of players their runs, a row of a cluster the runs of the players of its team.
4. The value comes from the certain intervals. An open row with a score loses its values, and its source says `stoppage_open`. An open row with no score keeps its token and loses its three counts, `coord_duration_s`, `coord_n_samples` and `coord_n_segments`. In both `coord_stoppage_source` says `events_open`. The two tokens are new.

**The check** (`coord_rule5.out`, exploratory): the 8,138 windows of the 30 matches whose edges are the same at nine places of each R. The nine are both ends, 0.001 s inside them, the middle, and half the limit and the whole limit from each end.

| Family | Rows with a score that go missing | Of these the same at nine places | Kept, and another value at one of the places |
|---|---:|---:|---:|
| `cluster_player` | 340 | 0 | 0 |
| `pair_phase` | 173 | 0 | 0 |
| `pair` | 59 | 0 | 0 |
| `cluster_team` | 32 | 0 | 0 |
| `rsi` | 4 | 2 | 0 |
| `team_sync` | 4 | 0 | 0 |
| `spectral` | 0 | 0 | 0 |

**Two R in one gap** (`coord_two.out`, exploratory). In the 30 matches 120 pairs of a stop and its restart lost both times, and each gap was read at 17 places. The rule keeps 0 rows that have another value at one of the places, in each of the seven families. A rule by the window alone keeps 1,947. The ground: the true set of intervals lies between the certain set and the set with the open ones, for any number of R in a gap. Point 2 above needs no more than that.

No row of a whole half has a score in these matches, with R or without one, so no figure of a half is lost. The rows with no score that lose their counts are 32,925 of `pair`, 29,647 of `pair_phase`, 18,800 of `spectral`, 15,898 of `cluster_player`, 1,500 of `rsi`, 1,500 of `team_sync` and 1,210 of `cluster_team`.

**How the list was made.** The gate of the missing values has 78 cases whose other rows change. 51 of them can change by an action with no time. Each is a function of this table, or it calls one, or it stands in section 3.5. A method is no entry of that gate, and `xg_features` is younger than the list. So each library file that reads an action time was read too. That gave five functions more: `WinProbabilityModel.fit`, `xg_features`, `compute_corner_chance_quality`, `add_gk_role` and `add_pre_shot_gk_context`. Their counts are in the table.

**What the counts do not see:**
- Some functions were counted at three places of R alone: its earliest second, the middle and the latest. They are `add_packing`, `add_ball_contacts`, `add_elastic_sync`, `compute_rest_defense`, `compute_win_probability`, the credits, `add_off_ball_run_values`, `prepare_receiver_training_data` and `build_opportunities`. For them "missing" is a lower limit. "Wrong today" and "sure and missing" are upper limits. The same holds for the 35 of `compute_team_kpis`. `compute_team_coordination` and `possession_windows_from_actions` were counted at five places, and the same limits hold for them. `goal_leverage` and `compute_match_outcome` were counted at each whole second. At nine places 17,043 rows of `pair` change in the windows with the same edges, and at five places 11,961 (`coord_rule5.out`, `coord_rule_r1.out`). So the numbers of the families are lower limits. None of these 5,082 rows has a score.
- The others were counted at each whole second of the range and at its two ends. For a value at a frame this misses some open frames: on the rows that the trainers extract it misses 8 of 5,084 open phases of the ghost keeper and 5 of 53 open labels of xShot (`l2_open_rows.out`). So the counts of form F are lower limits too. The build uses the closed form of 3.3, which misses none.
- An R with no row with a time after it in its period has no latest second. The sample has 0 of 101 of them, and 0 with none before it (`kpi_range.out`). So no count says what such a row does. The registry of the plan holds a made case for each function.

#### 3.4.1 `compute_match_outcome`, a fault of the release

`collapse_team_xgs` groups the shots of a team by `possession_id` (`match_outcome/_collapse.py:29`). A `groupby` drops a missing key, so a shot with no possession loses its xG. `n_shots_with_xg` still counts it.

After the change:
1. A shot whose possession is decided has it, so it is combined with the other shots of that possession.
2. A shot whose possession is open: the four outputs of the team row have a value, a mark and their range (section 12).
3. A caller's own table can hold a shot with a missing `possession_id` for another reason. Such a shot is an opportunity of its own. It never disappears.

Its own test fails on the base: a team with two shots, one of them with no time, gives the same result as the same table with the time in it.

#### 3.4.2 `compute_rest_defense`

`is_possession_loss` of the last action before R says "yes" today when the next row with a time is another team's. No `rd_*` value of another row changes (`l2_rest.out`: 0). 80 rows are in some of the tables alone (`l2_rule.out`). They are the rows of R itself, which has no frame without a time. The column becomes nullable `boolean` in a table with an open value. It is a value at one moment, so an open one is missing. The count `n_losses` of the summary is in section 12.3.

#### 3.4.3 `compute_win_probability`

The end of the match is the last row with a time (`win_probability/_state.py:78-83`), and it is at least the regular 90 minutes. If R stands after that row, the end is open, and `minutes_remaining` is open for each row of the match. The probabilities are figures of the whole match in that case. Section 12.3 says what they give. `WinProbabilityModel.fit` reads the same end in each row of the match (`final_min - m0`, `win_probability/_model.py:139`). There an open end leaves out the match, in the warning that counts a match with no known end today. On the sample 0 of the 30 matches end with an action that has no time (`kpi_range.out`).

R's own row has a value when both ends of its range fall into the same interval of the model: the probabilities read the minute through the number of the interval alone (`win_probability/_compute.py:60`).

#### 3.4.4 `add_elastic_sync` and `link_actions_to_frames_elastic`

The alignment runs over all events of a period at once, so no closed form says what R can change. The period is aligned three times: R at its earliest second, in the middle and at its latest. A row on which the three agree gets that value. A row on which they differ gets no frame, with the confidence missing, as an unaligned row today.

**Its limit:** three places show agreement at three places. They do not prove it for each place. The docstring says so. A test compares the three places with a sweep of each second on a small table.

#### 3.4.5 The numbers `possession_id`, `window_id` and `corner_id`

These numbers are names. The rule of section 3.1 holds for the question which rows belong together: the answer is sure, or it is missing with a mark. The number itself follows one convention, and no number is missing because another place of R gives another number.

**The convention: each action counts at its place in the order.**

| Number | How it is counted |
|---|---|
| `possession_id` | Between two rows with a time it goes up by the least number of starts that each place of R gives. If one place gives no start and another gives one, the possession is open until the next sure start. R has the number of its possession where that is sure |
| `window_id` | By the start time in its game, period and kind, as today. A window with no edge has no number, as today (`coordination/_windows.py:149-153`) |
| `corner_id` | The place of the corner in the order of its period |

A `possession_id` never goes down within a game. The docstring promises it (`spadl/utils.py:1083`), and `test_possession_id_monotonic_within_game` holds it for both tables.

**A number is equal only within one call.** A caller who compares two calls compares the members: which rows belong together. The docstrings of `add_possessions`, `possession_windows_from_actions` and `identify_corners` say so.

**It is a breaking change of three ids.** The CHANGELOG says it with these counts of the sample (`l2_numbers_r2.out`, `facts.out`):

| Number | Another number than today | In matches |
|---|---:|---:|
| `possession_id` of `add_possessions` | 14,841 of 48,938 rows with a time | 17 of 30 |
| `possession_id` of the atomic `add_possessions` | 42,569 of 73,182 | 26 of 29. One match has other rows at another place of R and is not counted |
| `possession_id` of `compute_rest_defense` | 6,718 of 21,947 | not counted |
| `corner_id` | 21 of 275 | 6 of 30 |
| `window_id` | not counted. Task A15 of the plan counts it on the built code | not counted |

In the standard table the members of a possession change for 0 rows with a time. In the atomic one 10 of 75,286 rows get a missing possession, all in the one match that the table leaves out (section 3.4). The cause of the moved numbers: 32 of the 101 R are a possession of their own at each place, and each possession after them gets the next number. None of the 32 joins the possession of another row.

**The way not taken:** each number of today stays. Its price: the 32 have no number, or one outside the order, and the promise of the docstring is broken for them.

**Who holds or joins on `possession_id` or `window_id`** (for `corner_id` see section 4):

| Where | What it does with it | After the change |
|---|---|---|
| The staged corner set | 0 of its 2,458 parquet files have one of the three columns (`staged_ids.out`) | nothing |
| The other staged sets | No file of `scripts/hf_jobs/` names one of the columns | nothing |
| The 76 parquet and csv files of `main` | One has `possession_id`: `tests/restdefense/golden_rest_defense_layer2.parquet`, 3 rows of a made match in which each action has a time (`tree_ids.out`) | nothing |
| `scripts/_coordination_hypotheses.py:97`, `scripts/derive_coordination_params.py:469-475` | They join and group the rows of one run on `window_id` | Each run makes the numbers new |
| `scripts/validate_team_kpi_reliability.py:132` | It compares where two number columns change. `boundary_metrics` reads no number as a value (`spadl/utils.py:1307-1309`) | nothing |
| `scripts/validate_xtgk_v2.py:83-85` | **It reads the number as a value:** the rows with an even number are its training half, and the others are its test half. It reads the number of an outside table (`scripts/_loader_databricks.py:187`) and calls `add_possessions` alone when the column is not there | **The script stays as it is.** When that table is made again with this release, a new run on SkillCorner has other halves. Both are still whole possessions, which is what the split needs. The committed results stay as the record of their runs |
| `scripts/validate_xtgk_possession_value.py`, `scripts/_loader_databricks.py:187` | They read a stored column of an outside table | nothing: no call of `add_possessions` |
| `docs/research/tf60_layer3_construct_validity/harness/predictive_validity.py:60-97` | It groups and joins the rows of one run | Each run makes the numbers new |
| `docs/research/bridge-frames/results.py:133`, `:427` | It writes both numbers outside the repository to compare two trees of an older release | It is the record of that release and is not run again |
| A table that a user stored | It can join on the number | The user calls the function again and joins on the new numbers. The CHANGELOG says so |

#### 3.4.6 The readers of a possession

A reader asks: is there a shot, or a goal, or a loss **in my possession**? A row whose possession is missing can belong to the possession before it. So "no" is not sure. Today each reader takes a missing number as "another possession", and the answer is a 0 with no mark.

**The rule.** A row with no number can belong to the possession before it, to the one after it, or to none of them. Example for the one after: an action of team 1, a goal kick of team 2 with no time, and a pass of team 2, 9 s after the action of team 1. The rows of a possession stand together in the order of the actions. So one thing is open: the row at which a possession starts or ends. This needs the column alone, so a table that brings its own numbers has the same rule.

A **run** is a group of rows with no number that stand together in a game and period. The column is read three times:
- **Apart:** each row with no number is a possession of its own. So each row has its shortest possession.
- **In turn, two times:** one reading joins the first run to the possession before it, the second run to the one after it, the third to the one before, and so on. The other reading does the reverse. So each row has its longest possession in one of the two. A run with no possession on that side is one possession of its own.

An answer that is equal in the three is kept. Another one is missing, with the mark of the function. What this proves depends on the question of the reader:

| The reader | Its question | What it does |
|---|---|---|
| `EmpiricalPossessionValue`, the VAEP labels by possession, `resulting_shot_in_possession` | What comes after me in my possession? A longer possession can add an answer and never take it back | The three readings. The shortest and the longest possession are the two ends, so nothing between them can differ |
| `EmpiricalTurnoverValue`, with a window and without one | What comes after the end of my possession? The answer can come and go as the end moves | The scan of form W. It holds one answer for each row at which the possession can have ended |
| `is_possession_loss` | Which team has most rows of my possession, and is this its last row? Both the start and the end count | The three readings. They hold each case if one row with no number can join the possession. If more than one can, the rows of that possession are missing |
| `retains`, the secured window of `add_packing` | Are two rows in one possession? | The scan of form W, with the first and the last row at which the possession can have ended |

**The check** (exploratory). On the sample the built form keeps 0 wrong values in each of the five readers (`readings_sample.out`). The sweep holds each whole second for the outcomes and for the labels without xG, and five places for the others. Each row has the answer that it has in the form of round 2: 0 of 48,938 rows with a time and 0 of the 101 R differ. 45 answers of `is_possession_loss`, 36 of `scores` and 15 anchors of `resulting_shot_in_possession` go missing for a good ground among the other rows. 5 of `is_possession_loss` and 2 of `scores` are the price. The form of round 2 read the column apart, joined before and joined after.
The sample cannot show a table with more than one such row beside a possession. So 4,000 made tables of 6 to 11 actions do, 1,463 of them with R in two gaps (`readings3.out`). Each reader has 24,936 answers there. Wrong values that stay:

| Reader | Apart, before, after | The built form |
|---|---:|---:|
| `EmpiricalPossessionValue`, each aggregation | 23 | 0 |
| `scores` by possession | 16 | 0 |
| `concedes` by possession | 0 | 0 |
| `resulting_shot_in_possession` | 3 | 0 |
| `EmpiricalTurnoverValue` | 4 | 0 |
| `is_possession_loss` | 10 | 0 |

This shows the count 0 on these tables. It is no proof for each table, as "the same at nine places" is none in 3.4.8. The registry of the build holds made tables of these forms (section 13).

| Reader | A missing answer is |
|---|---|
| `EmpiricalPossessionValue.fit`, `EmpiricalTurnoverValue.fit` | a row that is in no mean, as a shot with no xG today. No stored model rests on a fit of the first one; one stored result does (section 9) |
| VAEP `scores` and `concedes` by possession | `<NA>`, or NaN for the form with xG |
| `resulting_shot_in_possession`, for the credits | the way "undetermined" that the credits have today (`tracking/defensive_credit/_orchestration.py:343`): the credit is missing, not 0 |
| `is_possession_loss` of `compute_rest_defense` | `<NA>` |
| `retains`, the secured window of `add_packing` | one more possible answer in the scan of form W |
| `collapse_team_xgs` | section 3.4.1 |
| The windows | a missing edge, as line B |

**The order of the possessions.** A possession of R that is decided has no start time. So a reader that sorts the possessions by their first second puts it last in its period, and its neighbours are wrong. On the sample 21 right windows would go this way (`l2_lost_windows.out`). The windows sort by the number, which never goes down in a game (3.4.5). `compute_team_kpis` needs no change for it, because each R has a time in the table that it computes from (section 12.2).

**Two readers with nothing to do.** `validate_possession_value_input` checks that the column is there. `summarize_rest_defense(by="possession")` puts the rows with no number of one game, period and team into one row. A row with no frame does not reach it, and on the sample no other row has a missing number. Its docstring says so.

**The turnover search ends with the period.** `EmpiricalTurnoverValue` searches the first shot of the other team in the same game (`xtgk/_turnover.py:78-81`), and nothing ends the search at the end of a period. A time counts from the start of its period, so a range says nothing across a break. The search then ends with the period. On the 47 matches 0 of 8,124 turnovers get their shot from the next period, with no window and with 10 s (`half.out`). So no value of the sample changes.

**The scripts.** `scripts/validate_match_outcome_calibration.py:222` calls `collapse_team_xgs` and gets its repair. `scripts/validate_xtgk_v2.py` stays as it is (3.4.5): at `:50` it reads a missing number as "no shot", and at `:85` it raises for a table that it makes with an R. The table that it reads has no such row, because its loader takes the rows with a frame alone.

#### 3.4.7 The new key in the record of a training

`STOPPAGE_SUMMARY_KEYS` (`tracking/_stoppages.py:354`) gets the key `labels_no_time`. The trainers of xShot and xCross write each key into two records of a model.

| Place | What happens |
|---|---|
| `silly_kicks/tracking/_xshot_weights/{default,position_only}/{metadata,metrics}.json` and the same four files of `_xcross_weights` | The fits of section 9 write them new, with the new key |
| The entries of the four models in `docs/artifacts/observed.json` | `adopt` writes them new |
| `TwoArmTraining.stoppage_side_columns` and `stoppage_block` (`tracking/_two_arm_training.py:437-481`) | They take the keys from the constant. No line changes. An extract that an older release made has no column for the new key, and `stoppage_block` then gives no provider at all. The staged sets of both models are made new, so no such extract is read |
| `tests/scripts/test_trainer_stoppage.py:32`, `tests/tracking/test_frame_key_any_row.py`, `tests/test_numeric_text_sites.py` | They take the keys from the constant or read one key by name. They stay green |
| `scripts/_two_arm_trainer.py:592`, `:648` | They carry the block and read no key |

`load()` keeps the block as a fact on the origin of the model and reads no key of it.

#### 3.4.8 Values that are certain and that the built form leaves out

By 3.1 a value stays when each place of R gives it. In these places the built form sets such a value missing.

| Reader | Certain, and missing in the built form | File |
|---|---:|---|
| `is_possession_loss`, the table of `compute_rest_defense` | 1 of 21,947 rows | `l2_rest_price.out` |
| `is_possession_loss`, the table of `select_rest_defense_samples` | 5 of 48,938 rows with a time, and 24 of the 101 R | `readings_sample.out` |
| `scores` by possession, without xG | 2 of 48,938 | `readings_sample.out` |
| `EmpiricalPossessionValue.fit` | 2 of the 101 R | `readings_sample.out` |
| `is_possession_loss` of a possession that more than one row with no number can join | 0 rows of the sample: it has no such possession. On the 4,000 made tables the price for the rows with a time goes from 1,447 to 2,921 of 24,936 answers | `readings_sample.out`, `readings3.out` |
| `retains` | 1 of the 101 R | `formw.out` |
| `compute_team_coordination`, rows with a score | at most 2, both of `rsi`: the same at nine places | `coord_rule5.out` |
| `compute_team_coordination`, the three counts of a row with no score | not counted by column. 84,296 of the 101,480 such rows are the same at nine places | `coord_rule5.out` |

For the coordination, "the same at nine places" is no proof that a value is certain: another place can give another value. So these two counts are upper limits.

**Why the exact form is not built.** The first five rows of the table come from the readings of a possession column (3.4.6). The one of `retains` comes from form W, which reads the range of each row on its own. A reading can stand for a case that no place of R gives. To leave such a case out, a reader must know for each R which of the readings a place gives. The column does not hold that. So `add_possessions` would need a second output, each reader would have to take it, and a table that brings its own numbers would still need the three readings. For the coordination the exact form is a computation at each place of R. The price of neither is measured.

### 3.5 Where R cannot change another row

| Function | The line, and why |
|---|---|
| `add_game_state` | `spadl/utils.py:2146`, `:2155-2156`: the row keeps its place, and the score is a sum over the order |
| `add_off_ball_runs` | `tracking/_off_ball_runs.py:133`: each action reads its own time and window |
| `detect_off_ball_runs` | `tracking/_run_values.py:278`: each action has its own slice of the frames |
| `link_actions_to_frames` | `tracking/utils.py:571-588`: each action takes its own nearest frame. Only the rates of the report count R |
| `add_restart_coordinates`, two forms | `tracking/_gk_geometry.py:77`: it reads the place of the next row, not its time |
| VAEP features, `gamestates` | `vaep/features/temporal.py:82`, `context.py:57`: the value of the next row is missing already |
| VAEP labels by actions, and the atomic labels | `vaep/labels.py:150`, `atomic/vaep/labels.py:19`, `:70`: a shift by rows. The atomic ones have no other window |
| Atomic `value`, `offensive_value`, `defensive_value` | `atomic/vaep/formula.py:55`, `:112`: the gap of 10 s stands there as a comment alone, so they read no time |
| `convert_to_atomic` | `atomic/spadl/base.py:177`: the row made between the two has a missing time already |
| `extract_duels`, on SkillCorner | A duel needs a take-on or a tackle winner. The SkillCorner converter gives neither, so there is no count |
| `coverage_metrics` (standard and atomic), `diagnose_coordinates`, `match_goal_counts`, `detect_input_convention`, `validate_input_convention`, `compute_territorial_dominance`, `ExpectedThreat.zone_counts` | They read no time. The gate's list names them because it was made against a table without R |
| `validate_time_base` | It gives a report on the table and no value of a row |
| `add_corner_windows`, `add_corner_gk` | They read the frames and the contacts after the kick, not the next action |

### 3.6 A time that is a limit

`time_source` is `reception` where the kick is not seen: the time is the first touch less 0.02 s, and the kick was earlier. By ruling 4 such a row keeps its value, and the mark on the row says what it is. The rule of this section reads it as a row with a time. `measured_times` stays the reader for a function that needs the moment.

**The reach of this limit** (`l2_table_r2.md`): if the rule read these rows as rows with no time, it would change other rows in 17 of the counted functions. The largest: the phase at 10,642 of 180,119 frames, 2,108 of 48,938 rows of `add_elastic_sync`, 827 of `resolve_next_touch_receiver` and 344 of `add_packing`. `docs/context/providers.md` gets one sentence on it.

### 3.7 The marks, and R's own row

**The marks of other rows:**

| Kind of output | Mark |
|---|---|
| A served model that reads the score or the phase | Missing, never the value of the learned side of a split (ADR-143 point 7). Both ghosts give the token `score_or_phase_unknown`. It is a new value of two public columns, `ghost_gk_source` and `ghost_outfield_source`, and the CHANGELOG says so. `add_ghost_gk` reads `incomplete_frame` to tell such a frame from one with no keeper (`tracking/features.py:5252-5262`, `:5348-5362`), so it reads the new token in the same two places. The rest defence and GKDV give their servers no actions, so they never meet it. `compute_xcross_attempt` has no such column: the frame is skipped and counted in its one warning, as a frame with a missing row today. A caller of it who gives no actions gets today's values |
| A value with a source, state or confidence column | The token that the function has for "not known"; a missing confidence |
| A `bool` column | nullable `boolean`, only in a table with an open value |
| An `int` column | `Int64`, only in a table with an open value |
| A training row | Left out, and counted in one warning (`warn_left_out`) |
| A label function | NaN, and the series is `float64`, only with an open label |

**R's own row** keeps line B: an output that needs the time is missing, and another output is computed. An output that is the same at each place of R does not need the time. So R gets these values, which are missing or wrong today:

| Output of R | Rows of the sample | Today | After | File |
|---|---:|---|---|---|
| `n_candidate_frames` (both linkers, and each function that joins the column) | 101 | 0, as if the frames had been searched | missing | `l2_rule.out`, `l2_candidates.out` |
| `possession_id` (`add_possessions`) | 32 of 101; atomic 76 of 241 | missing | its possession. Each of the 32 is a possession of its own. The other 69 and 165 stay missing | `l2_turn.out`, `l2_turn_atomic.out` |
| The receiver (`resolve_next_touch_receiver`) | 2 | missing | the next touch | `l2_rule.out` |
| `retains` | 22 | missing | the label. One more is certain and stays missing (3.4.8) | `formw.out` |
| `add_defensive_credit` | 96 | missing | the credits | `l2_seven_xt.out` |
| The targets of `EmpiricalTurnoverValue.fit` | 55 | left out | a row of the fit | `l2_rule.out` |
| `after_set_piece` (`xg_features`) | 8 of 8 shots | missing, so the shot has no xG | the value | `l2_turn.out` |
| VAEP `scores` and `concedes` by time | 101 of 101 | missing | the label | `l2_rule.out` |
| `game_state` (`add_game_state`) | 101 of 101 | missing, on purpose | the state at its place (section 3.9) | `l2_rule.out` |
| `offensive_value` | 15 | missing | the value. They are the 9 corners and the 6 penalties among the R: for these two types the function takes a fixed chance before the action and does not read the gap (`vaep/formula.py:96-102`). `defensive_value` and `value` have 0 such rows | `l2_seven.out`, `l2_rows.out` |
| `compute_win_probability` and `goal_leverage` | 13 | `unresolved` | the probabilities. The other 88 stay `unresolved` | `l2_rule.out`, `l2_seven.out` |
| `add_elastic_sync` | at most 6 | no frame | the frame on which the three alignments agree (section 3.4.4) | `l2_rule.out` |
| `add_off_ball_runs` | at most 33 | missing | the runs, where each moment of the range gives the same: the function is read at each time at which its window gains or loses a frame (`tracking/_off_ball_runs.py:133`) | `l2_rule.out`, at three places |
| VAEP `scores` and `concedes` by possession | 9 | 0, "no goal" | 8 get the label, 1 is missing | `l2_turn.out` |

**The same count for an action with a limit.** 1,812 rows of the sample have the mark `reception`. Their time is a limit and no measure, so `link_actions_to_frames` searches no frame for them (`measured_times`, `tracking/utils.py:549`) and gives 0. They get a missing count too. So the count of `link_actions_to_frames` is missing where it did not search because it had no measured time, and a 0 says that it searched and found none. Together 1,913 of the 49,039 rows change (`l2_candidates.out`).

**The elastic linker** searches at the time that a row has, also at a limit (`tracking/utils.py:805`, `:840`). So its count is missing for the 101 R alone, with a player or without one. A row with a time and no player keeps its 0. That is the owner's ruling of 2026-12-01: "an action with no player gets no candidate frame, and the call returns". The code cites it as ruling 140, its number in the list of the refit spec. It names no action with no time, so the missing count of the 93 R with no player does not go against it. The 1,812 rows with the mark `reception` have no player, so they keep it. A 0 there counts the candidate frames that hold the player of the action, and it does not say "no frame": 240 of the 46,576 rows with a measured time and a player have the count 0 and a linked frame (`l2_elastic_limit.out`). This cycle does not change them. The docstring says so.

**A missing `n_candidate_frames` makes the column `Int64`,** and other functions copy it into their own output. The docstrings that promise `int64` change with it. The callers are in the plan by file and line (Task A8). With no R the column stays `int64`.

**Three outputs of R stay as they are, each for a reason in the code:**
- The linked frame of R (`link_actions_to_frames`): each place of R has another frame, so no frame is sure.
- `convert_to_atomic`: 241 made rows have a missing time, because the time itself is not known.
- `add_restart_coordinates`: 3 rows of the event form and 10 of the frame form differ from a row with a time. The next action after such a goal is the kick-off, so its start is not the end of the shot (`tracking/_gk_geometry.py:478-482`, ADR-146). A value that is the same at each place would be wrong at each place.

### 3.8 The declared rows of the gate

**The list of line B.** `tests/id_gate/missing_value_line_b.txt` declares 90 cases that do not hold line B. 67 of them name this cycle.

| Group | Rows | After this cycle |
|---|---:|---|
| An action with no time (tables `actions`, `actions_for_context`) | 16 | The row leaves the file. The gate fails if a repaired case is still declared. A case that needs a refusal or a report stays with a reason that names no cycle |
| `first_contact_in_window` (tables `contacts`, `ball_gaps`) | 2 | Stays: a row of a contact table with no time does not occur, because each contact has its frame's time |
| A missing period in `actions` or `events` | 19 | Stays. The reason becomes: "No action of the sample has no period, so no rule is built (0 of 193,017)" |
| A missing period in a table of frames | 20 | Stays, with the count of the frame rows: 0 of 97,524,082 |
| A frame row with no time | 10 | Stays, with the same count |

The gate tries R at both ends of six ranges of its period, not only between its neighbours (`tests/id_gate/_line_b.py:265`). By the rule of 3.1 only the range between the neighbours counts. So the first task of the plan bounds the completions of an action time by `time_range`. Without that, a right value would fail the gate.

**The list of the other rows.** `tests/id_gate/missing_value_other_rows.txt` declares 17 cases. Six are by an action time. `convert_to_atomic` stays (its made row has a missing time, which is right). `compute_rest_defense` is repaired, and its row leaves the file. The other four are refusals with a name of their own (`linked_frame_rows`, `pointers_by_action_row`, `add_sync_score`, `validate_time_base`): they refuse the input, so no value is wrong, and they stay.

A new test reads the file and fails if a reason names a cycle that is over.

### 3.9 The turn of three released answers

4.159.0 answered in ADR-146: a look-back leaves R out, and R has no possession number. ADR-141 answered that a row with no time has no `game_state`. The ground of all three was point 2c of ADR-141: "it has no place in a time order". R now has a place, so the ground is gone.

**One rule for each reader:** R was played, and its place is known. So it counts as an action in a look-back, and it can be the next touch. It has a possession where the order or the gap decides it. With the old answers R would be the next touch in one function and would not exist in the look-back of another.

| Released test that turns round | What it holds after |
|---|---|
| `test_an_action_with_no_time_is_not_the_previous_action_of_another_row` (`tests/id_gate/test_missing_value_gate.py:599`) | Five throw-ins with no time before each action count as five actions |
| `test_a_row_with_no_time_changes_no_possession_of_another_row` (`tests/spadl/test_consumer_chronology.py:93`) | The throw-in has the possession that its place gives. A table with no time at all still has none. That is an exception to 3.1, because a change of team starts a possession at each place. Its ground: in such a table no gap can be read, so a possession would hold its first row alone, and the released answer tells the caller that the times are missing |
| `test_a_row_with_no_period_or_no_time_has_no_possession` (`tests/spadl/test_possession_missing_place.py:49`) | The case of a missing period stays. The case of a missing time turns round |
| `test_a_row_with_no_period_or_time_has_no_game_state` (`tests/spadl/test_game_state_no_place.py:47`) | The same: the period stays, the time turns round |

`test_a_row_with_no_time_keeps_its_place` and the answers of `tests/spadl/test_goal_with_no_time.py` for the score by time stay as they are or get the limits of 3.2. The plan's first task runs these files against the new rule and names each case that changes.

**The amendments:** point 2c of ADR-141 and point 3 of ADR-146 each get a dated amendment. The old text stays.

**The measure on the sample** (`l2_turn.out`; atomic from `l2_turn_atomic.out`):

| What the turn reaches | Result |
|---|---|
| The two look-backs, `add_gk_role` and `add_pre_shot_gk_context`, standard and atomic | 0 rows change |
| `possession_id` of R | 32 of 101 get one; atomic 76 of 241 |
| Possessions with other members at another place of R, R included | 110 of 8,251; atomic 262 of 9,010 |
| The possession of another row, by its members | It gets missing for 0 of 48,938; atomic 10 of 75,286. The numbers move (section 3.4.5) |
| The readers of a possession | Their counts stand in section 3.4. Each of them is in that table |
| Trainers | `scripts/train_gk_retention.py` is the only one that calls `add_possessions`. No trainer reads `gk_role` or a column of `add_pre_shot_gk_context` |
| Model input | 5 of the 1,900 training rows of `gk_retention`, SkillCorner, in 3 matches lose their label (1,900 from `l2_open_rows.out`). Section 9 names the fit |
| Stored sets and `corner_id` | The staged sets hold actions and no possession, so none changes (section 3.4.5). `identify_corners`: 14 of the 266 corners with a time and 7 of the 9 with none get another number (`facts.out`). No committed file holds a `corner_id` value (section 4) |

So the turn reaches no function outside the table of section 3.4.

## 4. The kick of a corner in the action row

**Today.** `bridge.to_actions` finds the kick of a SkillCorner corner on the frames in which the ball was detected. Where it finds none, the row has the first touch as a limit (`reception`) or no time. `bridge.to_estimated_corner_kicks` searches again on each ball row, and `identify_corners(..., estimated_kicks=)` takes the result with the mark `kick_estimated`.

**After.** `to_actions` makes the second search itself. The corner row gets the time, the start and the side of that kick, and `time_source` is `kick_estimated`. `identify_corners` reads it from the row.

| | |
|---|---|
| Corner rows of the sample | 275: 205 `kick`, 61 `reception`, 9 with no time |
| Rows that change | 33: 31 of the 61 and 2 of the 9. All 33 have no side today |
| The limit of today lies after the new kick by | 1.71 / 2.67 / 5.51 s (quantiles 10 / 50 / 90) |
| Order | No row moves before the row that stands before it |

Source: table `E` of `l2_moves2.out`.

**Three other rows get another time.** The converter puts a made dribble (`derived`) in the middle between its two neighbours. Where the row after it is one of the 33 corners, its time moves too: 3 rows in 3 matches. The built form of `to_actions` gives the same 33 corner rows cell by cell, and no row comes or goes (`l2_built_row.out`). The table below counts the corners and these 3 rows together.

**The other values that change with the whole row** (time, start, end and type; `l2_corner_row_r2.out`). A function that is not named here changes nothing:

| Function | Other rows | The 33 rows themselves |
|---|---:|---:|
| VAEP features | 69: 66 after the corners, and `time_delta` at the 3 dribbles | 33 |
| VAEP labels by time | 0 | 2 |
| `value`, `offensive_value`, `defensive_value` | 3 | 3 |
| Links to frames; `add_off_ball_runs` | 3; 3 | 18; 12 |
| `detect_off_ball_runs` | 1 run | |
| `add_ball_contacts` | 3 | 33 get a state, and 10 of them a first contact |
| `add_restart_coordinates` | 0 | 33 |
| `compute_defensive_credits`, `add_defensive_credit` | 7 | 0 and 2 |
| `retains` | 1 | 5 |
| `add_possessions` (atomic); `add_game_state` | 0 | 2 (4); 2 |
| `add_packing` | 3 | 18, and 7 of them get the three packing values |
| `compute_corner_chance_quality` | 0 | 33 corners come |
| `compute_win_probability`, `goal_leverage` | 0 | 4 each |
| `add_elastic_sync` | 2 | 0 |
| `convert_to_atomic` | 76 of 75,527 atomic rows | |
| `compute_team_kpis` | 34 of 60 team rows | |
| The phase at a frame | 204 of 180,119 frames | |
| `possession_windows_from_actions` | 55 of 8,195 windows | |
| `event_stoppage_spans` | 33 of 2,431 spans | |
| `compute_rest_defense` | 3 | 18 rows come |

- The 7 credits go from missing to a value. By code, the rule reads the next row of the opponent after a failed pass as the recovery (`recovery_after_pass`, `defensive_credit/_chaining.py`). Here that row is the corner, and today it has no side (`l2_corner_credit.out`).
- `compute_team_coordination` has other windows, so rows of each family change: `pair` 7,250, `cluster_player` 2,918, `pair_phase` 2,319, `spectral` 1,375, `cluster_team` 320, `team_sync` 110, `rsi` 110.
- **No training row of the two trainers that read a corner or a keeper's pass changes:** 0 of 1,900 for `gk_retention`, and 3,168 of 3,168 places for `corner_routines` with the 33 rows left out by their mark.

**What the corner table keeps** (`corner_after.out`; the action rows got the time, the start, the end and the type of the second search):

| Call after the change | Against the call of today with `estimated_kicks=` |
|---|---|
| `identify_corners(..., possessions=...)` | No column of the 275 corners changes. No corner changes between short and direct, and each `corner_id` is the same |
| `identify_corners(...)` with no `possessions` | One column changes: `t_kick_latest`, the first touch, is missing for the 31 corners with a limit today |

The cause: the first touch comes from the limit in the row today, and the row then has the kick in its place. For a detected kick it comes from `possessions` alone, today too (205 of 205 have none without it, 200 have it with it). So after the change one rule holds for each kick. A caller that passes nothing gets `t_kick` for the 33 corners, which is missing for that caller today, and loses the upper limit of 31 of them. The docstring of `identify_corners`, `docs/context/corners.md` and the CHANGELOG say this with the numbers of the sample: without `possessions`, 31 of 275 corners lose the upper limit and 33 get `t_kick`.

**What `add_corner_gk` gives for a corner with a kick, no `first_contact_time` and no `t_kick_latest`** (`corners/_keeper.py:155-163`):

| Output | Value |
|---|---|
| `gk_touch_*`, `gk_change_*`, `gk_displacement_m` | missing, with `gk_touch_source` `moment_not_known` |
| `gk_setup_*` | the reading at the kick |
| `gk_detected_fraction` | a value: the window lies around the time 2 s after the kick (`CornerKeeperParams.no_touch_s`) in place of the touch |

The last one has no mark in its own column. `gk_touch_source` of the same row tells it, and the glossary has the sentence. The 205 detected kicks have this state today for a caller that passes nothing. After the change 33 more corners of the sample take it: 31 that have a touch and no kick today, and 2 that have neither. The docstring of `add_corner_gk` gets two sentences: the touch of a SkillCorner corner needs `possessions=`, and the window of the fraction without it. `scripts/validate_corner_gk.py` passes `possessions`.

**The end of the row.** The end changes in 2 of the 33 rows (`corner_after.out`). These are the 2 corners with no time. Such a corner has no possession of its own, so its row ends where it starts. When the start gets its side, the end gets the same side (`spadl/_restart_kicks.py:236`). `_first_touch` (`corners/_identify.py:189`) reads the end of a corner row and needs that: an end that equals the start means "no first touch". The functions that read the end of each action read these 2 rows too, for example the VAEP features `endlocation`, `endpolar` and `movement`. Today the side is missing there.

`scripts/train_corner_routines.py` and `scripts/validate_corners.py` call it with no `possessions` and do not read `t_kick_latest`. The trainer leaves the new kicks out (section 6). `validate_corners.py` reads them when somebody runs it again; its committed result does not change.

**The accuracy is not measured on SkillCorner,** because the provider codes no kick. On 125 Gradient Sports corners the rule lies within 0.5 s of the coded kick on 74 % and within 1 s on 92 %.

- `kick_estimated` is a moment and no limit, so `measured_times` keeps it. A user who wants detected kicks alone reads the mark.
- **`corner_id` changes for some corners. It is a breaking change of an id.** It is the number of a corner in the order of time. Today a corner with no time gets the last number of its period, so each corner after it has a wrong number with no mark. By section 3 it gets the number of its place: 7 of the 9 corners with no time and 14 of the 266 others get another number, in 6 of the 30 matches (`facts.out`). The CHANGELOG says this with these numbers. The four comparisons that exist do not contradict each other:

| What is compared | Corners with another number | File |
|---|---|---|
| The new action rows of this section, against the call of today with `estimated_kicks=`. Both sides sort as today | 0 of 275 | `corner_after.out` |
| The call of today with `estimated_kicks=`, against the call with no more argument | 2 of 275, in 1 match | `facts.out` |
| The number of its place (section 3), against the call of today with no more argument | 21 of 275, in 6 matches | `facts.out` |
| The number of its place, against the call of today with `estimated_kicks=` | 19 of 275, in 5 matches | `facts.out` |

- **Who holds or joins on a `corner_id`:**

| Where | What it does with it | How it is made again |
|---|---|---|
| Committed files | None holds a value. The two `metrics.json` of the corner models and `docs/artifacts/observed.json` name the column alone | not needed |
| The staged corner set | 0 of its 2,458 parquet files have the column (`staged_corner_id.out`) | not needed |
| `scripts/train_corner_routines.py` | It makes the numbers in its extract stage and joins the rows of one run on them | Each run makes them new. No fit of it is in this cycle |
| `scripts/validate_corners.py` | It joins the features, the windows and the quality of one run on them | Each run makes them new. Its committed result has no number and stays |
| `docs/research/bridge-frames/compare.py`, `corners.py`, `results.py` | They compare two trees of an older release and write outside the repository | They are the record of that release and are not run again |
| A table that a user stored | It can join on `(game_id, corner_id)` | The user calls `identify_corners` again and joins on the new numbers. The CHANGELOG says so |

- **The fits.** Four staged sets hold SkillCorner actions: the corner set (895 matches), `tc3` (108), `xshot115` (108) and `xshot17` (10). By code no fit is forced: no test compares a staged set with the converter of today. Section 9 names the fits.
- **`bridge.to_estimated_corner_kicks` and the argument `estimated_kicks=` of `identify_corners` go.** The action row then holds what they give, and one fact has one source. It is a breaking change of two names that came with 4.162.0. The CHANGELOG names the break and the change for a caller: `identify_corners(actions, provider="skillcorner")` with no more argument.

**The files that call or name them:**

| Where | Files |
|---|---|
| Library | `silly_kicks/bridge.py:134`, `:447-481`; `silly_kicks/corners/_identify.py:70-88`, `:113-116`, `:136-144` |
| Scripts | none |
| Tests | `tests/spadl/test_restart_kicks.py` (the cases of the second search move to `to_actions`), `tests/corners/test_identify.py:191`, `tests/id_gate/_inputs.py:278`, `tests/id_gate/test_id_gate.py:79`, `tests/id_gate/test_missing_value_gate.py:222-243`, `tests/test_add_star_purity.py:42`, `:225`, with the counts that those gates pin |
| Docs | `docs/context/corners.md:14`, `:27`; `docs/context/ingest.md:37`; ADR-146 (an amendment); `docs/c4/architecture.dsl:153-156` and the page made from it. The CHANGELOG entry and the spec and plan of 4.162.0 stay as history |

### 4.1 The angle to the goal of an action with no place

**The fault.** Three VAEP features give the angle to the goal: `startpolar` (`vaep/features/spatial.py:104`), `endpolar` (`:137`) and the atomic `polar` (`atomic/vaep/features.py:255`). Each computes `np.nan_to_num(np.arctan(dy / dx))`. The call is there for one case: an action in the centre of the goal gives 0 / 0, and its angle is 0. But the call also turns a missing place into the angle 0. That is the angle of an action on the centre line of the pitch. The distance beside it is missing for the same row, which is right.

**On the sample** (`l2_corner_credit.out`): 150 of 49,039 rows have no `start_y`, and 10 have no `end_y`. Each of them has the angle 0. After section 4 it is 117 and 8. The atomic form is not counted.

**After.** The angle is missing where the place is missing. The angle in the centre of the goal stays 0, and each other value stays the same to the last bit.

**Why here.** Section 4 gives 33 corners a side. So their angle goes from a wrong 0 to a real value, in their own rows and in 66 rows after them (`l2_corner_row_r2.out`). Without this part the other rows with no side keep the wrong 0.

**Who reads the three functions.** They are in the default lists of `VAEP`, `HybridVAEP` and `AtomicVAEP`. No trainer of the repository reads them (searched by name in `scripts/` and `silly_kicks/`), and the library ships no fitted VAEP model. `xsuccess` has a column `angle_to_goal` from its own code, where a missing start gives a missing row (`xsuccess/_features.py:55-63`). A user's own VAEP model meets no new kind of input: the distance is missing in the same rows today.

**Stored baselines that hold one of the three columns: none.** The search read each tracked file: the names of the columns in all text files, in the 62 `.parquet` files and in the bytes of the `.csv`, `.json`, `.npz` and `.h5` files. `docs/research/bridge-frames/results.py` calls `startpolar`, and it writes outside the repository.

The CHANGELOG names the change of value with 150 and 10 of 49,039 rows of the sample.

## 5. The DFL penalties and direct free kicks

**Today.** The DFL file nests the shot inside the `Penalty` or `FreeKick` event. The parser does not name the outcome of a nested shot. The converter then makes no row for a penalty, and a `freekick_short` with the result `success` for a direct free kick. The 7 matches hold 3 penalties with a shot, each a goal, and 4 direct free kicks with a shot, none a goal. The actions hold 16 of the 19 goals (`facts.out`).

**After.** The parser and the bridge read the outcome of a nested `ShotAtGoal`. The converter makes the row a `shot_penalty` or a `shot_freekick` with its real result and goal.

- A nested shot with no outcome keeps its event type, with one warning. A guess would be a wrong result.
- A bronze table of 4.163.0 or earlier has no nested outcome. The warning names `parse_dfl_events` as the way out.
- The patch exists and fits the base: `l2_dfl_shots_r2.patch`, +38 / −10 lines in the library and +32 / −2 in the tests. No test ran on it yet.

**What reads the new rows.** The score of a match and each reader of it; `add_possessions`; the xShot label; `compute_match_outcome` and `compute_shot_stopping` when the caller gives an xG. The build counts the changed rows of each on the 7 matches.

## 6. The time sources of a trainer

**The values of `time_source` today:** `event`, `derived` (a dribble between two rows), `kick`, `reception` (a limit), `elastic` (the frame that the alignment gives), and missing. `kick_estimated` joins them in section 4. Only the SkillCorner and DFL actions have the column.

Each trainer has an `ADAPTER = TrainerAdapter(...)` (`scripts/hf_jobs/registry.py:154`). It gets one field:

```python
time_sources: tuple[str, ...] | None  # the marks whose rows this trainer learns from; None: its corpus has no mark
```

- The field has no default, so a new trainer must name its sources.
- **How it works.** One helper in `scripts/` takes the actions of a match before the trainer reads them. It sets `time_seconds` missing for each action whose mark the trainer does not name. An action with no mark keeps its time. After that, one rule holds for each training row:
- **The rule for a training row** is the rule of section 3, and there is no second one. An action whose source is not named and an action with no time are the same case. A row whose score, phase and label are the same at each place of such an action stays. A row with an open one is left out and counted. A row whose own action has no time is left out.
- **The declarations.** The actions of the base have the first five marks of this table alone. Each of the six trainers names all five. So on the actions of the base the helper blanks nothing for any of them, and one test for each declaration proves it.

| Trainer | `time_sources` |
|---|---|
| `ghost_gk`, `ghost_outfield`, `gk_retention`, `xshot_occurrence`, `xcross_attempt` | `event`, `derived`, `kick`, `reception`, `elastic`, `kick_estimated` |
| `corner_routines` | `event`, `derived`, `kick`, `reception`, `elastic` |
| The other six | `None` |

  `corner_routines` names `reception`, although no corner with a limit reaches its rows: the corner table gives such a corner no kick time. Without that mark each goal kick and each corner with a limit would be an action with no time for this trainer alone.
- The trainer writes into its metrics the number of actions by mark and the number of rows left out by cause.
- The functions that score a model for the owner read the action files on their own (`_owner_eval_*` of the ghosts and of `gk_retention`, and `_owner_eval_classifier` of `scripts/_two_arm_trainer.py:683` for xShot and xCross). They call the same helper. Else a score would rest on other rows than its fit.
- The helper refuses a SkillCorner or DFL table that has no column `time_source`: such a table would pass with no filter at all. Each SkillCorner and DFL match of the four staged sets has the column today (`stage_facts.out`).
- 6 of the 12 can meet a mark: the two ghosts, `gk_retention`, `xshot_occurrence`, `xcross_attempt` and `corner_routines`. The other 6 declare `None`.
- The later cycle that fits these models again can leave a source out with one edit. That is the purpose of the ruling.
- A limit: a `derived` time is the middle of its two neighbours. If the time of a neighbour is blanked, the `derived` time still rests on it. No trainer reads it as the time of its own row.

**Why a row goes and does not stay with a missing field.** What the learner does with a missing value decides if there is a choice:

| Trainer | Missing field | What the learner does with it | So |
|---|---|---|---|
| `xshot_occurrence`, `gk_retention` | the label | It has no form for it: both cast the label to a whole number (`tracking/_xshot_occurrence.py:557`, `xtgk/_retention.py:63`) | "goes" is the only form |
| `ghost_gk`, `ghost_outfield` | the score, the phase | `HistGradientBoostingRegressor` takes it: each split learns a side for a missing value (`tracking/_ghost_gk.py:2098`, `_ghost_outfield.py:746`) | a choice, ruled by the supervisor on 2026-12-26: it goes |
| `xcross_attempt` | the score | `XGBClassifier` takes it in the same way (`tracking/_xcross_attempt.py:717`) | a choice, ruled the same: it goes. 0 rows on the sample |

The ground of the ruling:
- It is the released rule for a missing position or velocity. The ghosts leave such a sample out of the fit and serve it as missing, "so the booster never learns a missing branch from it" (ADR-143 point 7, `tracking/_ghost_gk.py:1403-1405`). By section 3.7 the server gives no value for an open score or phase, so no server would read a side that a fit learned.
- For xCross a caller may give no actions. Then the score of each frame is missing, and the model still gives a probability. In the shipped fit each row had a score (`score_differential_range_probe`: coverage 1.0). With open rows in the fit, the frames beside a goal with no time would decide the side for all those callers.

Its price is the last column of the table below. These rows are no random part: an open phase lies beside a set piece with no time, and an open score beside such a goal. Which form gives the better model is not measured. The ruling does not wait for that measure, because the server gives no value for such a frame, so no caller would read what a fit learned from these rows.

The `metrics.json` of each new fit holds the number of rows that went by this rule, by cause. For `ghost_gk` it is the number in the extract, before the trainer takes the rows with a seen keeper, and the file says so. So the count on all matches of the fit stands in the launch record and in the model card.

**Two trainers need one more change each** (read by code, `l2_open_rows.out`):
- `gk_retention`: the row is the action itself. A row leaves today for a missing length, destination or label alone (`scripts/train_gk_retention.py:67`), and a missing pressure is filled with the mean (`xtgk/_retention.py:68`). After section 3, 9 of the 41 distributions with no time have a sure label, so they would come in with a filled pressure. One more condition leaves out a row whose own action has no time.
- `xshot_occurrence`: the trainer gives the library a table of shots alone (`scripts/train_xshot_occurrence.py:204`). Then the neighbours of R are shots, and 2,826 rows are open in place of 53. The trainer passes the whole table. `build_xshot_labels` filters by type itself. In the library both label functions read `time_range` before that filter.

**What each trainer reads on the sample.** The first two counts are what the rows of today rest on (`l2_sources.out`). The last is what the rule takes out (`l2_open_rows.out`; `gk_retention` from `l2_turn.out`). Both use the trainer's own extract function at `f5ce0527`:

| Trainer, SkillCorner | Training rows | Rest on an action with a limit (`reception`) | Rest on an action with no time | Go by the rule |
|---|---:|---:|---:|---:|
| `ghost_gk`, default grid | 246,452 frames of the extract | phase: 20,380 (and 4,027 on a `kick`) | score: 14,148 | 5,553 (score 469, phase 5,084) |
| `ghost_gk`, sweeper grid | 255,593 frames of the extract | phase: 20,958 (and 5,511) | score: 14,739 | 5,934 (score 469, phase 5,465) |
| `ghost_outfield` | 420,431 frames | phase: 36,601 (and 9,092) | score: 22,863 | 6,441 (score 379, phase 6,062) |
| `xshot_occurrence` | 160,500 frames | none (2 of 715 shots) | none (8 of 715 shots) | 53 (label) |
| `xcross_attempt` | 91,876 frames | none | score: 5,515 | 0 |
| `gk_retention` | 1,900 distributions | 401 own actions, and 15 rows with such an action in the 10 s of the label | none. 41 distributions of the domain are left out today and stay out | 5 (label) |
| `corner_routines` | 195 corners, 3,168 places | none: it reads `kick` alone | none | 0 |

- **`ghost_gk` takes its training rows from the extract later** (`scripts/train_ghost_gk.py:577-578`). The two sweeper variants train on each row. Each other variant trains on the rows whose keeper is seen: 47,002 on the default grid, and 1,089 of them go by the rule (`l2_value_seen.out`). That is 2.3 % in both cases.
- Most rows that rest on a goal with no time stay: the frame lies after the latest second of the goal, so the score is sure.
- No row stays with another score, phase or xShot label than today.
- No row is open only because no action with a time follows R.
- The owner hears the count of the rows of a fit before its launch. The staged sets are larger than the sample, so the staging counts them again.

**The 401 own actions of `gk_retention` are goal kicks:** the sample has 401 goal kicks with a limit (`l2_moves.out`), and the numbers are equal. Their time is the first touch less 0.02 s, so the kick was earlier. How much earlier is not measured. The 10 s of their label start too late by that. A search for the goal kick is a cycle of its own by the owner's ruling 12 (b) of 2026-12-07.

On the 7 DFL matches each training row rests on `elastic` or `event`. The committed weights come from other matches and from earlier releases, so this table does not describe them.

**`corner_routines` reads `kick` alone on SkillCorner,** because a corner with a limit has no kick time in the corner table. After section 4 the estimated kick gives 33 corners of the sample a kick time. The declaration does not name `kick_estimated`, so these 33 stay out of the training rows. 3,168 of 3,168 places rest on `kick` before and after (`l2_corner_row_r2.out`), and the corner models need no new fit. To take them in would add 33 corners (195 to 228) and 451 places (`l2_corner_row_r2.out`) and would need a fit. The accuracy of these kicks is not measured on SkillCorner.

## 7. The four raw reads

| Read | After, from the typed tables | Estimate |
|---|---|---:|
| `scripts/_loader_pining.py:637`, the stoppage spans of SkillCorner | `events`, `events_skillcorner` | 5 to 15 lines |
| `scripts/validate_gk_decision.py:302`, passing options and keepers | `events`, `events_skillcorner`, `players`, `match_information_skillcorner` | 15 to 30 |
| `scripts/stage_corner_gk_inputs.py:38`, the StatsBomb keepers by time | `events`, `events_statsbomb`, `tactics_lineup_players_statsbomb` | 20 to 40 |
| `scripts/validate_shape_graph_roles.py:304`, roles and home team | `players`, `players_skillcorner`, `metadata` | 5 to 15 |

- The typed tables hold each column that the four need. Some have another name there: `event_type` is `events.type`, `frame_start` is `events.frame_id`, the role of a player is `players.position`, and `match_id` is `game_id` (`ingest/skillcorner/_tables.py:242-245`, `_map.py:349`). So `raw_reads.out` has 12 lines "NOT FOUND": it searched the provider tables by the raw name. No cause for another result was found by the read. **Equality is not measured.**
- Each of the four gets a check that the old and the new form give equal results: on the sample, on the 20 SkillCorner matches that the match list marks as public (the open data of SkillCorner, under the MIT licence), and on 10 StatsBomb matches of the cache. The supervisor gave the word for the 30 matches outside the sample. If one differs, the difference goes to the supervisor before the old form goes.
- The part touches scripts alone. It has its own task in the plan, so it comes out in one piece.
- `regenerate_gs_et_native_gk.py` stays. It makes a test file and must make it byte for byte.

## 8. The test for the kick search

The repair shipped in 4.159.0. On the released code the first corner of item 13 gets the later kick, from the flight of the ball (`cases.out`, `case1.out`). The second and the third get none (section 2.3).

**What the released tests hold.** `test_the_last_rest_at_the_flag_is_the_kick` (`tests/spadl/test_restart_kicks.py:335`) has two rests with the ball in view. `test_a_ball_at_the_flag_again_had_a_later_kick` (`:303`) has a rest that is refused. The real first corner is another case: the ball stays at the flag, the camera leaves, and no frame shows a rest that a kick follows. The flight of the ball gives the kick (`cases.out`). No test has a stay at the flag before a flight.

**The new test** has that form: the ball is at the flag from 12.0 s to 15.0 s, the frames after it do not show it, it is at the flag again for three frames at 17.6 s, and then its flight is in view. The kick is the one of the flight, at 18.0 s, and not the end of the first stay.

It passes on the base. Two changes of the code make it red (`kicktest/probe.out`): the fault of before 4.159.0, in which the first stay is the kick, and a search that reads the flight only if no ball was at a flag. The second change leaves the two released tests green, so the new test holds something that they do not.

## 9. The fits

| Model | Why |
|---|---|
| Ghost keeper and ghost outfield | They learn from the score and the phase at a frame. Both change by section 3, and the phase also by section 4 (204 of 180,119 frames, `l2_corner_row_r2.out`) |
| xShot | Its label changes by section 3 (1,635 of 360,238 frames of the sample; 53 of its 160,500 training rows go) and by the DFL shots of section 5 |
| xCross | It learns from the score. Section 3 takes 0 of its 91,876 training rows on the sample. The cause is section 5: the 3 penalty goals change the score of the DFL frames after them |

- **Decision 195 names three fits.** These are the three families. One new fit at the end serves sections 3, 4 and 5.
- **The corner models:** no fit. On SkillCorner `corner_routines` reads detected kicks alone, and on DFL its corners rest on `elastic` (46) and `event` (7) (`l2_sources.out`). None of its training rows changes (section 6).
- **A fourth fit, the keeper retention model, variant `skillcorner`.** The supervisor took it in by the principle of decision 195: a model that learns from changed rows is fit again. The owner decides it at the launch.
  - 5 of its 1,900 training rows on the sample, in 3 matches, lose their label, because it depends on the place of R (`l2_turn.out`). No label turns from 0 to 1 or back.
  - The shipped variant learned from 6,205 rows of 108 matches (`silly_kicks/xtgk/_retention_weights/skillcorner/metrics.json`). The staging makes that set new for the ghosts in any case. It gives the count of changed training rows on the 108 matches before the launch. **With 0 there is no fit.** The launch question names the fit as the fourth one, with that count.
  - Its gate stands in the trainer and does not change (`scripts/train_gk_retention.py:71`): on matches that the fit did not see, the calibration error is at most 0.1, and the slope of the reliability line lies within 0.25 of 1. A failed gate writes no model. The run stops, the shipped variant stays, and the failure goes to the owner. There is no second fit with a changed gate.
  - The variant `default` learned from Gradient Sports, which has no R in the sample, so it stays.
- **The receiver model:** no fit. It takes the Gradient Sports matches of `tc3` alone as its second source, they hold no R, and its gate left them out of the shipped fit (`tracking/_receiver_weights/default/metrics.json`, `keep_pool` false).
- The fits are Hugging Face jobs in the `karstenskyt` space, from a committed campaign file. Three staged sets are made new first.

**A stored result, not made again.** `docs/research/xtgk_possession_value/gate.json` is of 2026-07-10 and 4.42.0. Its cross-check rests on two fits of `EmpiricalPossessionValue`, and one of them has 134,192 SkillCorner actions. That cohort did not authorise the gate (`authorising` false), and its cross-check failed. The file does not say how many of its actions had no possession, so the effect of section 3 on it is not known. On the sample the rows of 8 of the 101 R go out of such a fit, and no other row changes (`l2_two_readings.out`). Its actions are tables of the lakehouse, which this cycle does not write, and its script reads Databricks, which is no approved source. `TODO.md:61` holds the new build of the script, and that row does not change. The note at the head of `docs/research/xtgk_possession_value/GATE_FINDINGS.md` gets a second dated paragraph: the cross-check is older than this rule, and how much the rule would change it is not known. A reader of the result starts there.

**The staged sets.** The times are those of the last staging on the DGX (`stage_tc3_2026-12-21.log`; the set `corners` from the log of 2026-12-23). Each set names the commit that made it, and each of the two commits is in `main`.

| Set | Matches with SkillCorner or DFL actions | Who reads it in this cycle | Commit today | Made new | Last staging |
|---|---:|---|---|---|---:|
| `tc3` | 108 and 7, beside 64 of Gradient Sports | both ghosts, `gk_retention` | `8caec7b6` | yes | 1,225 s |
| `xshot115` | 108 and 7 | xShot, xCross | `8caec7b6` | yes | 328 s |
| `xshot17` | 10 and 7 | xShot, the public variant | `8caec7b6` | yes | 181 s |
| `corners` | 895 and 7, beside 327 of StatsBomb | nobody | `fd2037e2` | **no** | 2,075 s (`stage.log`) |

The set `xcross_probe` holds two Gradient Sports matches alone. No part of this cycle changes a Gradient Sports action, so it is not made new.

**What stays old in the set `corners`:**
- Corner rows whose kick only the estimated ball shows. On the sample they are 33 of 275 corner rows, or 33 of the 70 that have a limit or no time. The set has 8,551 SkillCorner corner rows, and 2,340 of them have a limit or no time (`stage_corner_rows.out`). How many of these get a kick is not counted. By the part of the sample it is about 1,100, which is inferred.
- The made dribbles directly before such a corner (3 on the sample).
- The 3 penalties and 4 direct free kicks of its 7 DFL matches. The set has 0 rows of either type.

No training row of the corner models rests on them (section 6). The same facts stand as a comment above `[datasets.corners]` in `scripts/hf_jobs/datasets.toml`. The next reader of the set must name it there, so that is the place where the reader looks.

- The price is not measured. The launch question gives the number of jobs from the dry run of the campaign.
- Each family has the gates that its last fit had, with the limits written before the run. A model that fails a gate does not ship. The failure goes to the supervisor and the owner before a next step.
- Each upload, each launch and each fetch is a question of its own to the owner.

## 10. The order, the commits and the gates

1. The build runs on one branch, test first, with the stops of section 11.
2. The reviews of the build by A, B and the supervisor.
3. The guards of the repository by path, then a full CI run of the finished tree on a throwaway branch, after the owner's yes.
4. `/final-review` and `/c4` with a written record.
5. The gate of commit 1, the code. Then its push with a draft pull request to `main`, after the owner's yes.
6. The staging of the three sets of section 9 from commit 1, the upload after the owner's yes, and the record of the sets.
7. A full CI run of that tree on a throwaway branch, after the owner's yes. Then `/final-review` and `/c4` with a written record.
8. The gate of commit 2, the record of the data, and its push. CI runs for a push to `main` and for a pull request to `main` alone (`.github/workflows/ci.yml:3-7`). So the draft pull request of step 5 gives commit 2 its own CI run, and that is the green run that the launch needs.
9. The preflight, the launch and the fetch of the fits from commit 2, each after the owner's yes.
10. The review of the fitted part, and a full CI run on a throwaway branch after the owner's yes. Then `/final-review` and `/c4` with a written record.
11. The gate of commit 3, the models, and its push.
12. The merge, the tag and the release, each after the owner's yes.

**Each of the three commit gates has `/final-review` and `/c4` with a written record directly before it.** The supervisor reads that record against the final diff before a gate goes.

**Three commits, each with its ground.** The rule of the owner is one commit, and one more only where provenance needs it.

| Commit | What it holds | Why it cannot be in the commit before |
|---|---|---|
| 1, the code | The library, the scripts, the tests, the documents, this spec and its plan | |
| 2, the record of the data that commit 1 made | `scripts/hf_jobs/datasets.lock.json`, the campaign file under `scripts/hf_jobs/campaigns/`, the comments in `scripts/hf_jobs/datasets.toml` and in `scripts/_toy_corpora.py:37-38` (the dates of the staging), the tests that pin the lock (`tests/scripts/hf_jobs/test_datasets_lock.py`, `test_hf_per_model_characterization.py`), one entry of the CHANGELOG | The staging refuses a tree with changes and writes its commit into the set (`scripts/materialize_tc3_frames.py:256-257`). So the data name commit 1, and the lock comes after it |
| 3, the models that were fit from commit 2 | The weights with their metrics, cards and hashes, `docs/artifacts/`, the tests that pin them, the results in the CHANGELOG | A launch needs a pushed commit with a green CI run and no change in the tree (`scripts/hf_jobs/preflight.py:74-94`), and that commit must hold the lock. So the models name commit 2 |

The last three cycles with new data have the same second commit (`244e1bad`, `12df2a92`, `de6f6d73`). Two commits are possible in one way: the staging runs from the commit of the throwaway branch. The data would then name a commit that no branch holds, and a change after the staging would make the staging void.

The question for each commit names the count, three, and which one it is. The version, the release number and the CHANGELOG are fixed at the gate of commit 1. The change is breaking for a user who reads a value that becomes missing.

## 11. The size

| Part | Library | Scripts and tests | Basis |
|---|---:|---:|---|
| The derived results (score, phase, labels, opportunities) | at most 220 | not measured | the net lines of the diff of two trees of 2026-12-09, +265 / -45 (`k29c_k29r1x.diff`) |
| The labels with the match states | at most 325 | not measured | the same, +418 / -93 (`k27_k26.diff`). It holds the labels over ten actions, which are not built. By how much the part gets smaller is not measured |
| The other functions with a count or a cell | 102 to 221 | 85 to 170 | estimate, 6 to 13 and 5 to 10 lines for each of 17 |
| The five functions of the last sweep | 30 to 65 | 25 to 50 | the same estimate |
| Found in the first review round: the readers of a possession (3.4.6), form W in full, the brief merge with its repair, `boundary_metrics`, the dead-ball intervals, `stoppage_summary`, the frame count of a row with a limit | 60 to 110 | 70 to 120 | estimate |
| The rows that read an open dead-ball interval (3.4) | 25 to 45 | 30 to 50 | estimate |
| Found in the second review round: the readers of a possession beside more than one row with no number (3.4.6), at most 20; the places of the range for two R in one gap (12.2), at most 8; the end of the turnover search, at most 2 | at most 30 | at most 40 | estimate |
| The figures of a whole match (section 12) | 90 to 130 | 60 to 100 | estimate. The first estimate was 30 to 50, before the range was computed |
| The action row | at most 40 | at most 60 | estimate |
| The off-ball runs of R (section 3.7) | at most 15 | at most 15 | estimate |
| The angle | at most 6 | at most 30 | estimate |
| The DFL rows | 38 | 32 | the patch |
| The trainers, the kick test, the raw reads | 0 | at most 180 | estimate |

- Upper limits together: 1,245 library lines, and 847 script and test lines without the tests of the first two parts. The owner first heard "at most about 1,050 library lines" and then about 1,170, each time as an estimate. The 110 lines that made 1,170 are the row "Found in the first review round". The 45 lines after that are the rows that read an open dead-ball interval: a check of the second round showed that a rule by the window alone keeps wrong values. The owner heard 1,215 with them. The last 30 are the row "Found in the second review round".
- 4.162.0 added 2,577 lines and 4.163.0 added 3,124 lines in the library and the Python files, each in one cycle (`git diff --numstat` between the tags, `silly_kicks` and `*.py`). On that ground this is one cycle.
- **These are upper limits and estimates, and no measure.** The first two parts have their limit from two old diffs, whose rule was another one. A measure needs the built part itself, so it does not exist before the build. The count comes at three stops in the build, after the tasks A3, A5 and A7 of the plan. The first stop comes before the first two parts of the table are built. The limit of each stop is in the plan.
- A count above its limit stops the build. It goes to the owner as one question on a split, through the supervisor, with the measured count.

## 12. The figures of a whole match

### 12.1 What the owner chose between

A team row of `compute_team_kpis` has 44 figures. Most are counts, means or shares over the whole match. An action with no time leaves some spells (possessions) of the match open. On the sample 27 of the 44 figures can differ, and 58 of 60 team rows have at least one of them (`kpi_time2.out`).

| Form | What a user gets | What it costs on the 60 team rows (`kpi_forms.out`) |
|---|---|---|
| **The value with its range.** The owner chose it | The figure for the action in the middle of its time range. The row has a mark: the number of its open spells. The report gives the lowest and the highest value of each figure that can differ | No figure is lost. The value rests on an assumed time, and the range says how much that can matter |
| Strict | A figure that can differ is missing | 58 rows lose at least one figure. A row loses 4.5 in the middle and 13 at most |
| The sure spells | A mean or a share leaves the open spells out. A count that can differ is missing | No mean and no share is lost. 28 rows lose at least one count, 5 at most. A row leaves out 6 spells in the middle and 24 at most. The figure moves, see the last column below |

**The doubt,** highest less lowest in % of the value. Each number is the largest of the 60 rows. The owner chose with the numbers of three places. The computed range of 12.2 came after that and is larger for some figures:

| Figure | Rows that can differ | Computed range (`kpi_legs2.out`) | Three places (`kpi_spread.out`) | The move when the open spells go out (`kpi_forms.out`) |
|---|---:|---:|---:|---:|
| `pass_tempo`, `defensive_intensity` | 42 each | 3.650 | 0.063 | 1.500; 6.495 |
| `time_to_defensive_action_s` | 48 | 6.896 | 4.861 | 6.342 |
| `time_to_recovery_s` | 34 | 10.07 | 10.050 | 10.917 |
| `recoveries_within_ns_pct`, `counterpress_regain_pct` | 19 each | 20 | 14.286 | 3.876 |
| `counterpress_regains`, a count | 19 | 20 | 14.286 | missing |
| `possessions_retained_after_ns_pct` | 13 | 5.455 | 0.885 (2 rows) | 0.885 (2 rows) |
| `turnover_line_height_m` | 11 | 0.3759 | 0.376 | 1.090 |
| `post_regain_second_pass_pct` | 10 | 2 | 2.000 | 0.000 |
| `shots_post_recovery`, a count | 6 | 33.33 | 33.333 | missing |
| `box_to_shot_pct` | 5 | 38.46 | 38.462 | 10.000 |
| 15 more figures | 1 to 4 each | at most 33.33 | in the file | in the file |

A large percent stands for a figure of few events: one shot more or less.

### 12.2 The design, for `compute_team_kpis` and `compute_match_outcome`

**The range comes on request (decision 229).** The value and the mark come with each call. The lowest and the highest value come with `with_range=True`.

```python
# silly_kicks/_missing.py
class OpenFigure(NamedTuple):
    game_id: Any
    team_id: Any
    figure: str
    lowest: float
    highest: float
    can_be_missing: bool

def figures_over_range(actions, figures, limits) -> tuple[OpenFigure, ...]: ...
```

A user gets `OpenFigure` from the report. Its public name is `silly_kicks.team_metrics.OpenFigure`, and `silly_kicks.match_outcome` exports the same class.

**The value.** Each R stands in the middle of its own time range (3.2), between its neighbours. The function computes all its figures from that one table. So counts stay whole, and a share fits its count. "The middle of the possible range" is the middle of the time and not the centre of the figure. The two differ: in 214 of the 297 open pairs of team row and figure the value is the lowest or the highest one itself (`kpi_legs2.out`), because a count has two possible values in most rows. With no latest second, R stands at its earliest.

**The lowest and the highest value.** A figure is made of counts and of sums of seconds. It can jump only where R passes a time limit of the function: the time of another row plus or minus 0, 5, 7 or 10 s. The limit of 0 s is for two R in one gap: `time_to_defensive_action_s` takes the first defensive action strictly after a loss (`team_metrics/_pressing.py:154-167`), so it jumps where the two stand on one second. Between two such places it moves in one direction. So:
1. For each gap with R, the figures are computed with R at each such place, 1 ms to each side of it, and at the two ends of the range. The limit itself is a place of its own: where two limits fall on one second, that second can give a value that neither side gives. The R of other gaps stand in the middle. Two R in one gap take each pair of places in their order. The distance between the two has the same limits. So for each place of one of them, the other also stands at each limit from it, with 1 ms to each side.
2. For each figure and team, the places that gave the lowest value in each gap go together into one more table. The same for the highest.
3. The lowest and the highest value are taken over all these tables. Each is a value that a possible table gives.
4. A figure that has a value at one place and none at another keeps the lowest and the highest of its values. Its field `can_be_missing` says so.

**What the range proves.** With R in one gap of a match, the search reads each place at which a figure can jump. The check below misses no value by more than 0.01 %, a count per minute with no highest value apart. With R in more than one gap the range is no proof of the lowest and the highest value.

**What it does not prove.** In these cases a further value is possible, and the range can be narrower than the true one:
- Two gaps near each other, also for a count. A count can read a possession with the one before or after it (`team_metrics/_buildup.py:119-121`, `_possession.py:95-99`), or the rows up to 10 s after the start of a possession (`_compute.py:122`). So one R can change a count only where the other R stands at some place. Step 1 moves one R at a time and does not see that. The count then leaves the range, or it is no open figure at all. In 1,045 made tables of 8 to 12 rows, 81 of the 651 with gaps at most 10 s apart have such a count, and 0 of the 394 with gaps further apart (`pairs_made.out`). It is possible there too: a made table with gaps 13 s apart has the range 0 to 0 and a true highest value of 1. On the sample no count does: for each of the 59 pairs of neighbouring gaps, each place of one R was read with each place of the other, and each count is the sum of the two effects (`pairs_sample.out`). The nearest two gaps are 11.3 s apart (`neigh2.out`).
- A mean, a share or a probability over more than one gap, because there the best place of one gap can depend on the others. On the sample a second search started from each found table and tried each place of each gap again. It moved 1 of the 297 open pairs, `time_to_defensive_action_s`, by 0.015 % of the value.
- Three or more R in one gap. The search gives them two places. The sample has none.
- A count per minute (`pass_tempo`, `defensive_intensity`) of a team whose minutes go to 0 at a place of R. It has no highest value: 1 ms from that place it is 60,000 or more, and at the place it has none. The field `highest` then depends on the step of 1 ms alone, and `can_be_missing` is true. It needs a team whose whole time in possession hangs on R. The sample has 0 such figures (`kpi_legs2.out`), and the made matches of 17 rows have 23 (`range4_1.out`).

Each value of the range is a value that a possible table gives. The docstring says all of this, and so does the CHANGELOG.

With no latest second, the places end where R has passed the last limit. A figure that counts seconds can then be higher still. The docstring says so.

**Why not three places.** The measure of 2026-12-26 before the decision put all R together at the earliest, the middle and the latest second. It misses 95 of the 297 open pairs (`kpi_range.out`): a sum of seconds is the same at both ends and another one between them.

**The check** (`kpi_legs2.out`, its record written before the run): 300 random tables for each match. In them an R stands on one of the places of step 1 or at any second between. 0 of the 2,940 pairs of team row and figure leave the computed range. No figure of the sample has a value at one place and none at another. These draws were made with the limits of 5, 7 and 10 s. On the sample the limit of 0 s changes no lowest and no highest value by more than 1e-9 of the value: 0 of the 2,640 pairs of team and figure of `compute_team_kpis`, 297 of them open, and 0 of the 300 of `compute_match_outcome`, 8 of them open (`kpi_same.out`). 2 pairs differ below that, in the last digits.

**The check on made matches** of 17 or 18 actions against a sweep with each limit in it (exploratory, `range4_1.out`, `range4_2.out`). It counts the pairs of team and figure that the range misses. A pair with no highest value (above) stands apart.

| | Open pairs | The limits 5, 7 and 10 s | With the distance of the two R, without 0 s | The built form |
|---|---:|---:|---:|---:|
| 192 matches with one R, missed by any amount | 1,426, of which 23 have no highest value | 180, and 16 with no highest value | the same | 180, and 12 with no highest value |
| The same, by more than 0.01 % of the value | | 0, and 14 with no highest value | the same | 0 |
| 64 matches with two R in one gap, missed by any amount | 800, of which 12 have no highest value | 38, and 10 with no highest value | 8 | 0 |
| The same, by more than 0.01 % of the value | | 26, at most 8.1 % of the value, and 6 with no highest value | 5, at most 7.0 % of the value | 0 |

With one R the built form is not exact: it misses 180 real pairs by less than 0.01 % of the value. The likely cause is the step of 1 ms: a place of the sweep can be nearer to a limit than that. Nobody measured it. The limit of 0 s changes no real pair with one R.

**The marks and the range:**

| Output | What it is |
|---|---|
| `compute_team_kpis`: new column `n_open_spells` (`Int64`) | The number of spells of the match, of either team, that have other actions, another team or another first or last second at another place of R. It stands on both team rows, because the figures of a row read the spells of both teams. 0 with no R. On the sample 1 to 22 of 223 to 328 spells, 5 in the middle (`kpi_range.out`) |
| `compute_match_outcome`: new column `n_open_shots` (`Int64`) | The number of shots with an xG of the match, of either team, that share their possession with other shots at another place of R |
| `TeamKpiReport.open_figures`, `MatchOutcomeReport.open_figures` | With `with_range=True`: a tuple of `OpenFigure`, one for each figure for which the search found more than one answer (a value and no value are two answers), and `()` if it found none. A figure that is not in it can still be open in the cases above. Without it: `None`, which says that nobody asked. It is the last field |

**The mark needs no range** (`kpi_mark.out`, its record written before the run). As R moves later, the gap before it grows and the gap after it shrinks. So the start of a possession that is the same at both ends of the range is the same at each place. The possessions are computed with R at the two ends, beside the middle. On the sample this gives the same open spells as a count over each place, in 30 of 30 matches (187 spells), and the same 2 open shots. With two or more R in one gap, the gaps between them are zero at both ends, so the two ends do not show it. There form G of 3.3 says which starts are open.

`compute_match_outcome` computes its range with the 7 s of its possession. The four outputs differ in 2 of 60 rows, by at most 0.586 % of the value. The expected goals do not differ. With `same_possession` not `"collapse"` it reads no possession, so nothing is open.

**The cost** on one core of the DGX, for a match with R:

| | One call of today | With the value and the mark (`kpi_mark.out`) | With the range (`kpi_zero.out`) |
|---|---:|---:|---:|
| `compute_team_kpis`, in the middle and at most | 0.084 s, 0.319 s | 0.087 s, 0.317 s | 12.0 s, 57.1 s |
| `compute_match_outcome` | 0.006 s, 0.018 s | 0.011 s, 0.033 s | 0.21 s, 0.87 s |

The range computes 218 tables in the middle and 943 at most for a match. The owner had 9 s and 42 s, from the first form of the range, and then 11.6 s and 56.1 s, from the form without the limit of 0 s.

A table with no R takes the path of today, once.

### 12.3 The figures that cannot take the form by their kind

For these the supervisor ruled another form than decision 228, because a middle or a range does not exist or is no fact of one row (2.2).

**`n_losses` of `summarize_rest_defense`.** The summary reads the table of samples alone, and that table has no times to move. So the row itself holds the range:
- `n_losses` counts each sample that is or can be a loss. It is the number of today.
- A new column `n_losses_open` says how many of them are open. The lowest value is `n_losses` less `n_losses_open`, and the highest is `n_losses`.
- On the sample the sum is 4,005, and 34 of them have the mark, in 26 of 60 team rows (`l2_rest_price2.out`). 33 of the 34 are open, and 1 is certain and has the mark all the same (3.4.8). So the lowest sum is 3,971. In 60 of 60 rows the number of today is also the number with R in the middle (`kpi_range.out`). The owner had 33, a count at places of R (`kpi_range.out`).

**`compute_win_probability` with an open end of the match.** The end has no latest second. So there is no middle and no highest value. The probabilities are computed with the end that the rows with a time give, as today, and `win_prob_source` is `scored_end_unknown`. There is no range: with no latest second nobody can give a highest value. `goal_leverage` passes the mark on. On the sample it is 0 of 30 matches (`kpi_range.out`), and the function can have it, so it is in the full form.

**`n_open_spells`.** It is one number for both teams of a match, because a spell that is open can belong to either of them.

The rates in the reports of `link_actions_to_frames` and `validate_time_base` count R, and no figure of them is open.

### 12.4 Who reads these tables

| Reader | What changes |
|---|---|
| `scripts/validate_team_kpi_reliability.py` | It takes the figures of `TEAM_KPI_METRIC_COLUMNS` (`:339`). The new column is a mark and stands outside that list, so nothing changes. Its committed result (`docs/research/tf52_team_kpi_reliability/`) rests on StatsBomb and Wyscout, which have no R in the sample. It is not made again |
| `scripts/train_match_outcome_dependence.py`, `docs/research/tf53_match_outcome_calibration/` | They do not call `compute_match_outcome` |
| `scripts/train_win_probability.py` | It names `WinProbabilityModel`, whose fit is in the table of 3.4 |
| `METRIC_CONTRACTS` (`team_metrics`, `match_outcome`), `TEAM_KPI_COLUMNS`, `MATCH_OUTCOME_COLUMNS`, the glossary | They get the new columns, last in the row. `TEAM_KPI_METRIC_COLUMNS` and `MATCH_OUTCOME_METRIC_COLUMNS` do not: a mark is no figure, as `duel_winner_source` in the family of the duels |
| A table that a user stored | It has no `n_open_spells` or `n_open_shots`. The CHANGELOG names them |

## 13. What changes for a user who upgrades, and the tests that fail first

**A user of VAEP features** sees a missing angle in place of 0 for an action with no place, for each provider.

**A user of SkillCorner** sees missing values beside an action with no time, a mark that says so, and `Int64` or `boolean` in the columns of section 3.7. The frame count of an action whose time is a limit is missing too. A frame with an open score or phase has no ghost, and its source column says `score_or_phase_unknown`. A user of another provider with no such action sees no change from section 3. The count on the sample compares both trees on tables with no R, value by value, and a test holds that such a table takes the path of today with one scan.

**A user who stored a `possession_id`, a `window_id` or a `corner_id` of SkillCorner** makes them again: other numbers name the same possessions (section 3.4.5).

**A user of DFL** sees new shots, goals and scores. A stored bronze table must be parsed again.

**A user of the team figures** gets the columns `n_open_spells`, `n_open_shots` and `n_losses_open` for each provider. They are 0 with no such action.

| Test that fails on the base | Section |
|---|---|
| `time_range`: between two rows, two R in one gap, at the start, at the end, ids out of time, no period, a game id in two spellings | 3.2 |
| One test for each function of the table in 3.4: R in a table whose answer is sure, and in one whose answer is open. The sure one equals the table with the time in it | 3.4 |
| Form W and form G against a sweep in which each R moves alone, on drawn tables, half of them with two R in one gap. Three made tables hold a case in which the two ends agree and a place between them does not: `retains`, the secured window of `add_packing`, and `scores` beside a second R | 3.3 |
| A row at exactly the limit of the window, in a table with an R at another place: it is on the side on which it is today, for each function of form W | 3.3 |
| `scores` with an xG: a sure goal with a low xG and an open one with a higher xG make the label missing. A goal of R itself counts for R | 3.3 |
| R as the last row of its period, for each function of form W | 3.3 |
| Form G with the brief merge: one table in which the merge is sure, and one in which it is open | 3.3 |
| Two goals with no time for two teams in one gap: the score is missing, although both ends give the same score | 3.3 |
| `compute_match_outcome` keeps the xG of a shot with no time | 3.4.1 |
| Each reader of a possession: a shot whose number is missing, right after a possession, makes the answers of that possession missing and not 0. A column that a caller brings gives the same | 3.4.6 |
| A foul with no time, then the free kick and the shot of the other team: the target of the turnover before them is open. An R in each of two gaps with one possession between them: the labels, the outcomes, the credits and the losses keep no wrong value. The registry holds made tables of both forms: two R in one gap, and two gaps that can join one possession | 3.4.6 |
| A turnover late in the first half with a shot of the other team early in the second: no target from that shot | 3.4.6 |
| A decided possession of R with no start time keeps its place among the windows | 3.4.6 |
| A dead-ball interval whose edge is R is open; a window that does not hold it and reads a segment that it can cut loses its score; a window beside it whose segments are equal keeps it; a label with no time is in `labels_no_time` | 3.4 |
| `n_candidate_frames` of `link_actions_to_frames` is missing for R and for a row with the mark `reception`; the one of the elastic linker is missing for R alone; an action with a time and no frame in the tolerance has 0 | 3.7 |
| The brief merge takes no start away across the break of two periods | 3.3 |
| The figures of a whole match: a made match whose figures are known by hand, with one R; one with two R in one gap; one whose last row is R; one with two limits on one second; one with a limit on an end of the range; one with two R on one second, and with the second directly after the first; one in which the whole time in possession of a team hangs on R; one with two R in a gap of 27 s, of which the second is just inside 7 s after the first; one figure that has no value at one place; one with an R in each of two gaps, whose count is outside the range. **With one R,** in a gap of at most 10 s, the lowest and the highest value stand against a sweep of 10 ms that also holds each limit itself and each place of the range. A count is equal. A figure of seconds, a rate and a mean may be inside the sweep by at most 0.01 % of the value, the largest miss of 12.2. **With two R in one gap** a sweep of 10 ms has 3.6 million pairs, so it cannot run. The sweep there holds each pair of whole seconds and, from each whole second, the other R at each limit with 1 ms to each side: 702 tables for the gap of 27 s (`sweep_two.out`). None of its values lies outside the range by more than 0.01 % of the value. The range may be wider, because whole seconds miss some values. **The match with an R in each of two gaps** has no such comparison: its true count is outside the range, and the test holds that | 12 |
| The declared rows of the gate: the repaired cases leave the two files, and no reason names a cycle that is over | 3.8 |
| Each declaration of a trainer blanks no action of the base | 6 |
| The look-back counts R, and R has its possession | 3.9 |
| R in a gap in which a possession starts at each place, but not at the same row: the two rows with a time stay in two possessions | 3.4.5 |
| The action row of a corner whose kick only the estimated ball shows. The corner table made from it with `possessions` equals that of today with `estimated_kicks` in each column | 4 |
| The angle of an action with no place is missing, for each of the three functions. In the same test: the centre of the goal gives 0, and each other value equals the old formula to the last bit | 4.1 |
| The four DFL tests of the patch | 5 |
| Each adapter names its time sources; a trainer with none is refused | 6 |
| Old and new form of each raw read | 7 |

The kick test of section 8 passes on the base by its nature.

**Cost.** The scale guards run for each function that gets a second scan. A table with no R makes no second scan, and a call counter proves it.

## 14. Sources

| File | sha256, first 16 | What |
|---|---|---|
| `l2_rows.out` | `502499ff603cec54` | The rows with no time or no period |
| `l2_rule.out` | `50ab20c2974933f8` | The other rows that change |
| `l2_table_r2.md` | `e8d4e16be8bf59aa` | The table of all counted functions, made from `l2_rule.out`, `l2_moves2.out`, `l2_seven.out` (`1d3f92585cff9458`) and `l2_seven_xt.out` (`a0193a9d9bbaaf85`) |
| `l2_turn.out` | `2ceb63d9362ec2ad` | The five functions that came last, the turn of section 3.9, the rows of `gk_retention` |
| `l2_turn_atomic.out` | `601460cfcab5701a` | The three atomic functions of the turn |
| `l2_sources.out` | `026021d0b1756aee` | The training rows by time source |
| `l2_value_seen.out` | `14bde92e519a36dc` | The rows right after an R in `value`, and the rows of `ghost_gk` whose keeper is seen |
| `l2_open_rows.out` | `124d3e1fbc773d25` | The rows that the rule takes out. Its two label lines of `gk_retention` are not used: the script held the possessions of today. `l2_turn.out` has them |
| `l2_moves2.out` | `24aaa5fa67763fc3` | The limits, and the estimated kick (table `E`) |
| `l2_moves.out` | `d0d8058c5d4b70dd` | The goal kicks with a limit |
| `l2_corner_row_r2.out` | `b190c31d46c29eb7` | The estimated kick with the whole action row and the 3 made dribbles |
| `l2_built_row.out` | `9299bb9473f0202d` | The same rows from the built form of `to_actions` |
| `l2_numbers_r2.out` | `2c35e334781e6da9` | The numbers of the possessions by the convention of section 3.4.5 |
| `staged_ids.out`, `tree_ids.out` | `5292eef01f74929a`, `c0bcf19c65f3e361` | The files with one of the three number columns |
| `l2_corner_credit.out` | `5d7fa53ddd283af0` | The 7 credits, and the rows with no side and their angle |
| `l2_rest.out` | `4b094e87ca20de39` | The rows of `compute_rest_defense` |
| `collapse_check.out` | `ec5770984f5fab77` | The fault of `compute_match_outcome` |
| `corner_after.out` | `11fb06ad2dc77a52` | The corner table made from the new action rows |
| `cases.out`, `case1.out` | `8e69aafcab6efad1`, `325f47a8892397cf` | The three corners of item 13 |
| `kpi_range.out` | `9ea267d279e2878f` | The team figures at three, at eleven and at random places; the open spells; the losses; the ends of the periods and matches |
| `kpi_legs2.out`, `kpi_time2.out` | `f4b9a54a4bd7f672`, `eebe40e063a3ff7b` | The computed range of section 12.2 with its check and its second search; the time of a call with the range, and the 58 of 60 team rows (in `kpi_time2.out` alone) |
| `kpi_zero.out` | `b29d7fb4d8681e83` | The range with the limit of 0 s on the sample: the open pairs, the tables, the seconds |
| `kpi_same.out` | `46075b4cd8376950` | The lowest and the highest value with and without the limit of 0 s, compared pair by pair |
| `range4_1.out`, `range4_2.out` | `95fe7612a3a40e0d`, `38e2e22943ac5728` | The range on made matches with one R and with two R in one gap, with the pairs that have no highest value apart |
| `kpi_legs.out` | `5c83ffe511da71da` | The first form of that range, without the limits themselves. The owner had its numbers |
| `kpi_mark.out` | `aa3b76a27c78e5f3` | The mark at the speed of one call |
| `kpi_spread.out` | `83e99f105c8c148a` | How far a team figure moves at three places |
| `kpi_forms.out` | `ff2fdd8624d00a6d` | The three forms of the team figures |
| `sweep_two.out`, `sweep_fixed.out` | `a17cc17aab559f39`, `320c93372b436bbb` | The sweep of the tests for two R in one gap, on 59 made matches and on the table of the test |
| `pairs_made.out`, `pairs_sample.out` | `16dabc791f899583`, `ffd586ec9a94e76c` | The range of a count with an R in each of two gaps, on made tables and on the 59 pairs of the sample |
| `neigh2.out` | `edfd51c573747070` | The distance between the gaps with an R, and the sure starts between them |
| `half.out` | `1c4d9ac58d5e1e8b` | The turnovers whose shot lies in the next period |
| `ids_time.out` | `8a0ca2f18a97ee89` | The actions whose time is before that of the row before them |
| `readings_sample.out` | `776cef29f0e205cc` | The built form to read a possession column on the sample, beside the form of round 2 and the sweep |
| `readings3.out` | `a9c305fa7c2baeb4` | The forms to read a possession column on 4,000 made tables |
| `stage.log` | `e8811fba0b2b1ad2` | The log of the staging of `corners` on 2026-12-23. It is not in the two folders: it is `nc/c4/stage_corners/stage.log` on the DGX, and its copy is `bridge/c4/b2/stage_corners.log` |
| `facts.out` | `5e63e2c6fc835407` | The DFL shots inside another event, and the numbers of the corners |
| `k29c_k29r1x.diff`, `k27_k26.diff` | `de85afa8ec992225`, `81a5969bb1793749` | The two parts of 2026-12-09 |
| `staged_corner_id.out` | `b08f3a4cbde92c04` | The columns of the staged corner set |
| `raw_reads.out` | `3e9ba9bc71c5eb2d` | The columns of the four raw reads |
| `formw.out`, `toys.out`, `brief.out` | `0bcb01e5f5365195`, `54e88bdf405ee05f`, `fa7c0f26b62056b9` | Form W and the brief merge against a sweep of the places |
| `l2_possession_readers.out`, `l2_possession_readers.md` | `78f617a183c1dd14`, `8055809f1cb16ab9` | The readers of a possession |
| `l2_two_readings.out`, `toy_two_readings.out` | `6b066f9d135f3107`, `7ce3d1ff2b77a7bd` | The three readings of a possession column against the places of R |
| `l2_exact_edges.out`, `l2_exact_edges.md` | `95fb519daf77551a`, `c6fde79c0abd336c` | The families of `compute_team_coordination`, the windows and the dead-ball intervals at five places |
| `coord_two.out` | `28ff9cd09b86f5fe` | The built form for the rows that an open dead-ball interval reaches, with two R in one gap |
| `coord_rule_r1.out`, `coord_rule5.out` | `0eeb496ba16e214f`, `e2bb92720ff3156e` | The rows that an open dead-ball interval reaches: a rule by the window alone at five places, and the built form at nine |
| `l2_rest_price.out`, `l2_rest_price2.out` | `0c172709ea190316`, `9c6b40fa40dd095e` | The open losses with the three readings |
| `l2_seconds_args.md`, `l2_candidate_joins.md`, `l2_candidates.out`, `l2_elastic_limit.out` | `20734adb72285ce0`, `dd17a34eb33a1fc8`, `d59f43a64daf7596`, `18eef4d770a4164b` | The arguments in seconds, and the places that join `n_candidate_frames` with its counts |
| `l2_lost_windows.out` | `fc334d3e81e95c06` | The windows that a possession with no start time moves |
| `stage_facts.out`, `stage_corner_rows.out`, `stage_tc3_2026-12-21.log` | `812b65ce8eccebfe`, `5be3572c341eb936`, `97b2282af17ada83` | The staged sets |
| `kicktest/probe.out` | `8efea2e3aa22fa99` | The new test of section 8 against two changes of the code |
| `by_name.out` | `06769e92a65eacbf` | The 78 cases of the gate |
| `l2_dfl_shots_r2.patch` | `4f466a845db63b81` | The DFL patch |

The counts of the second builder are in `D:\Temp\sk-extra\l2\`. The others are in `D:\Temp\refactor-c6\bridge\c8\`.
