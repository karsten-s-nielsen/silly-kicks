# Corner cycle: the limit of the start of a run, the marks, the source of the kick, the estimated kick, the keeper at corners, and the refit of the corner pair: design

| | |
|---|---|
| Date | 2026-12-24 |
| Status | Accepted, 2026-12-24 (r8: r7 with the tests and the words that the reviews of the built tree asked for) |
| Base | `main` at `5da2fe22` (the release 4.161.0), branch `feat/corners-start-limit-and-keeper` (local only, no commit) |
| Commits | Two: the code, then the weights with their memo (section 5.1). Each commit has its own gate |
| New records | ADR-151 (the keeper at corners). Amendment: ADR-146 (the limit of the start, the marks, the source of the kick, the estimated kick) |

**This file is not a part of a commit** unless the owner says "commit the spec". No message id, no finding id and no section of this file goes into the library, the tests or the docs.

**Words of this file**

- "Measured" means a count from a named result file (section 10). "By code" means that somebody read the named lines and ran nothing. "Calculated" means arithmetic on measured numbers. "Not known" means that no number exists.
- "The sample" is the SkillCorner part of the standing sample: 30 matches. 16 of them are dated before 2025-07-01 and hold 155 corners. A count with no other word is over these 16 matches. From the 14 later matches this file gives sums over matches alone.
- "DFL", "Gradient Sports" and "StatsBomb" beside a count mean the 7 DFL and the 10 Gradient Sports matches of the standing sample, and 22 StatsBomb matches (each 12th folder of the stored ones).
- "The draft" is a scratch copy of the base with the drafted parts in it. It is the basis of the build, not the build. Each line lands through this spec, failing test first.
- "The first touch" is the start of the first possession after a corner. SkillCorner shows no contact with the ball.
- "A restart row" is a row that the SkillCorner converter makes from a restart marker (ADR-146). A SkillCorner action table that holds them has the column `time_source`.
- "Provider estimate" is a place that SkillCorner gives for a player or a ball that no camera saw at that time.
- A line number with no other word is a line of the base.

**Each number of this cycle is exploratory.** The fits read every held match, also the season 2025/26 (decisions 72 and 89). No value of a single corner or of a single match of that season goes into a message, a paper or a file of the repository.

## 1. What a user gets

1. **A run vector starts at its start.** `compute_corner_run_encoding` takes the frame nearest to a time, at any distance. On 1,341 of the 3,196 corners with a run vector in 467 SkillCorner matches the start picture is late, by a median of 1.59 s. The camera saw none of the 14,738 attacker places in those pictures. After this cycle a start or an end that is more than 0.2 s from its time gives no run vector, and the row says why.
2. **Each place of a run says if a camera saw it.** The corner fit can learn from all places, or from the seen places alone, and its record says what it left out.
3. **Each corner names the source of its kick, the bounds of a kick that no camera saw, and its own action row.**
4. **A corner whose kick only the provider estimate shows can have that kick, with its own mark.** This is an option that the caller asks for. On the sample it gives a kick to 21 of the 42 corners that have none.
5. **`add_corner_gk` describes the defending keeper at a corner:** depth, side, displacement, near attackers, intervention and the detected share, at the kick and at the first touch.
6. **The two corner models are fitted again** on the repaired runs, in the form that the owner chooses after a comparison.
7. **No action table, no frame and no other model changes.** No stored data set is made again.

## 2. What is in and what is not

### 2.1 The owner's words

**Decision 172.** The question named four forms of the next cycle. Its last line: "Which form do you want: 1, 2 in the cleaner form, 3 or 4?" The answer: **"2 in the cleaner form"**.

Form 1, in the words of the question: "one corner cycle with both builders. It repairs the corner layer on SkillCorner and adds the keeper at corners." Form 2: "form 1 plus a kick time from the estimated ball, for corners, now." The cleaner form: "No stored data set is made again, there is no upload, and the action table gets no new column. The fit and the memo never get an estimated kick, because neither script passes it. So no model trains on one."

The same text told the owner two things, and the answer did not change them: "Three rules of your corner study go into the public library with the keeper function: the keeper is the one roster keeper with tracking rows, a keeper more than 4 m from his line gets a mark, and the count of attackers within 2 m has a lower and an upper bound. No study code and no study number goes with them." And: "the fits read all 895 SkillCorner matches, 2025/26 included, by your "use every match" of 12/16."

The source is the supervisor's record `2026-12-15-bridge-cycle-owner-decisions-verbatim-C.md`.

### 2.2 In

| Part | Section |
|---|---|
| The start of a run has a limit in time of 0.2 s | 3.1 |
| Each place says detected or estimated; the fit has an option; its record says what a fit left out | 3.2 |
| The corner table names the source of the kick time and its bounds, and leads back to the action row; the first touch comes from `bridge.to_possession_starts` | 3.3 |
| The estimated kick of a corner, from a function of the bridge, as an optional argument of `identify_corners` | 3.4 |
| The keeper at corners, `add_corner_gk`, by the design of 2026-10-19, with six further parts | 3.5 |
| The comparison of the two forms of the fit | 3.6 |
| One fit of the chosen form, the memo and the adoption | 3.7 |

### 2.3 Not in

By the question of decision 172: L2 with its three debts, item 12b, L3, the campaign cycle, 3b, the library xG, the id-gate cycle, the 37 old drivers with the move of the memo script to the stage contract (`TODO.md` line 60), and the keeper probe of xCross. Also not in, by a ruling of the supervisor that the owner was told of: the rule for a pick-up on Gradient Sports (`silly_kicks/spadl/gradientsports.py:234-238`), which fires on 0 of 412 rebound rows of ten matches.

No action column is new. No action row gets an estimated kick. L2 decides if an action row ever gets one.

## 3. The parts

### 3.1 The limit of the start of a run

**What a user gets.** A run vector shows the run from its start to its end, or it is missing and three marks say why.

**The defect.** `FrameSnapshots.canonical` takes the frame nearest to a time, at any distance. SkillCorner often has no player row between the end of play and the corner. So the "start" of a run was a place from near the kick, and the run was too short.

**The rule.** `FrameSnapshots.canonical` gives `None` when the frame nearest to the asked time lies more than 0.2 s from it. The compare is in whole microseconds: 0.2 s is inside, 0.201 s is outside. 0.2 s is the tolerance of `link_actions_to_frames` (ADR-004). The encoder, the corner fit and `scripts/validate_corners.py` read `canonical`, so they agree.

**New columns of `compute_corner_run_encoding`,** after the two keys and before the run columns:

| Column | Type | Meaning |
|---|---|---|
| `init_frame_time` | float64, seconds | the time of the frame that gives the start |
| `init_detected_share` | float64, 0 to 1 | the share of the team's players in that frame whom the camera detected |
| `target_detected_share` | float64, 0 to 1 | the same for the frame of the end |

**New method:** `FrameSnapshots.shown(period, t, team_id) -> tuple[float, float]`: the time of the nearest frame, and the detected share there.

**Edge cases**

| Case | What the function does |
|---|---|
| The start or the end is too far | the run vector is missing. The three marks stand |
| A corner that is short or has no kick time | the vector and the marks are missing, as on the base for the vector |
| A provider with no detection flag | the share is 1.0 |
| `FrameSnapshots.nearest` | no limit, as before: a caller can ask for the nearest frame at any distance. It reads the detection mark too, so SkillCorner or Gradient Sports frames with no `visibility` value raise |

**Measured**

| The limit | Vectors that stay, of 3,196 (467 SkillCorner matches) |
|---:|---:|
| 0.2 s (this spec) | 1,855 |
| 0.5 s | 1,946 |
| 1.0 s | 2,165 |
| 1.5 s | 2,466 |
| 2.0 s | 2,882 |

- The frame of the end lies within 0.2 s on all 3,196.
- On the sample 54 of 107 vectors stay. A vector that stays is equal to the one of the base.
- DFL loses no vector: on 53 of 53 direct corners both frames lie within 0.2 s. Gradient Sports loses none: no frame lies farther than 0.2 s from its time on 69 direct corners. 22 of them have no time for the end, so they have no vector on the base too.
- StatsBomb has no run vector, on the base too (ADR-146).
- The corner fit loses 14,738 start places of these 467 matches, and no end place. No camera saw one of the lost start places. The trainer reads the start and the end of a corner each by itself, so a corner with a late start keeps its end places. An end place is right without its start, because its own frame lies within 0.2 s of its time. Only a run needs both. So the start zones come from 1,855 corners and the end zones from 3,196.

Sources: `n1_reach.log` (`1dd05d17eaa2a616`), `n1_effect.log` (`cd1f0abfc43f2ee1`), `start_other.log` (`1cd6a6966d167742`).

**Not known:** how far the fitted zones move. The comparison of section 3.6 shows it.

### 3.2 Detected or estimated

**What a user gets.** Each place of a run says if a camera saw it. An estimated place stays in the run vector. A fit can leave the estimated places out, and its record says so.

**The marks.** `FrameSnapshots.canonical` gives one new column, `detected` (bool). `canonical_pair` gives two, `detected_i` for the start and `detected_t` for the end. The mark comes from `detected_mask` (ADR-109). It is True for each player of a provider with no detection flag. SkillCorner or Gradient Sports frames with no `visibility` column raise a `KeyError`. A frame with positions and no value in it raises a `ValueError` (ADR-109). In `FrameSnapshots` one such frame is enough. `add_corner_gk` reads the flag once for the frames of a game, so there the `ValueError` needs a game with no value at all.

**The option.** `scripts/train_corner_routines.py` gets the parameter `--places all|detected`.

- `all` is the form of today, and the default until the owner chooses (section 3.6).
- `detected` fits the zones and the routines on the detected places alone. A run then needs both of its places detected. It leaves out the one place that StatsBomb codes for a corner taker (section 3.6).
- The `fit` stage declares `params=("places",)`, so the two forms have two keys. The `snapshots` stage has the same key in both forms, because it stores each place with its mark.
- The row schema goes to `corner-snapshots-5`, with the new column `detected`.

**The record.** `metrics.json` of a fit gets five values, and `acceptance` gets a third gate, `no_zone_is_a_point` (section 3.6):

| Value | Type | Meaning |
|---|---|---|
| `n_places_estimated` | integer | the estimated places in the rows of the run, in both forms |
| `n_places_left_out` | integer | the places that the fit did not read: 0 for `all`; for `detected` the estimated places and the coded place of section 3.6 |
| `fit_on_detected_places_alone` | true or false | the form |
| `cv.zone_loglik_detected` | number | the zone score on the held-out detected places, without the coded place of section 3.6 |
| `cv.narrowest_zone_m` | number | the smallest spread of a zone in any direction, in metres |

**Measured, 467 matches, with the limit of 3.1**

| | All | Detected |
|---|---:|---:|
| Start places | 20,380 | 9,083 |
| End places (by calculation) | 35,118 | 22,392 |
| Runs with both ends | 14,321 | 7,160 |
| Corners with 2 or more such runs | 1,855 | 1,332 |
| Corners with each run detected at both ends | 1,855 | 155 |

Source: `n1_reach.log` (`1dd05d17eaa2a616`).

**A limit.** `scripts/validate_corners.py` and `compute_corner_run_encoding` give a run vector from all places in both forms. Only the fit has the option.

### 3.3 The source of the kick, the keys and the first touch

#### What the corner table gets

`identify_corners` reads each column from the action row of the corner. A table without one of the columns gives a missing value.

| Column | Meaning |
|---|---|
| `kick_time_source` | where `t_kick` comes from. SkillCorner: `kick` (the detected ball shows it), `kick_estimated` (section 3.4), `reception` (no kick is seen; the row's time is a limit), or missing (no kick and no touch of its own). Other providers: the row's `time_source`, where it has one |
| `t_kick_earliest` | SkillCorner, a corner whose kick no detected ball shows: the end of the possession before it |
| `t_kick_latest` | SkillCorner: the first touch after the corner |
| `action_id`, `original_event_id`, `action_provenance` | the keys of the action row |
| `source_provider` | the argument `provider` |
| `touch_x`, `touch_y` | SkillCorner: where the first touch is, in the direction of the corner's team. The keeper function reads it (section 3.5) |

On the sample 113 corners have a detected kick, 21 an estimated one, 20 the limit alone, and one corner has no time.

#### The keys

- In one build of the actions, `(game_id, action_id)` names the row.
- Across builds, `(game_id, original_event_id, action_provenance)` names it, **after the reader takes the corner rows alone**. On 155 corners this key is unique among the corners in 155, and unique in the whole action table in 113. The docs say this in one sentence.
- `corner_id` and `t_kick` are no key between a table with `estimated_kicks` and one without it. A corner with no time in its row gets its place in the order from the estimate, so the numbers of later corners can change. On the sample 2 of 155 rows have another `corner_id`, and 21 another `t_kick`. Four places hold the old key `(game_id, period_id, t_kick)`. `docs/context/corners.md:12` and the comment at `corners/_columns.py:15` call it the key across tables: this cycle puts the key above in both. `corners/_identify.py:147` joins the `gi` rows of the caller on it inside one call, and `corners/_windows.py:170` finds the first possession of a corner in them in the same way. These two do not change.
- **`gi` and `estimated_kicks` never meet in `identify_corners`.** `gi` belongs to the older actions with no `time_source`, and `identify_corners` refuses it for the others today (`corners/_identify.py:95`). `estimated_kicks` belongs to actions with `time_source`, and it is refused for the others (section 5.2, point 2). So no corner with an estimated kick loses a mark of `gi`. `add_corner_windows` takes `gi` with no refusal. A corner with an estimated kick had no `t_kick` before, so it found no row of `gi` then and it loses nothing now (by code).

#### The first touch

The row of a possession has the time of its end (ADR-133). So the action table does not hold the start of the first possession after a detected kick. A new function of the bridge gives it:

```python
# silly_kicks/bridge.py, in __all__
def to_possession_starts(tables: Mapping[str, pa.Table]) -> pd.DataFrame: ...
    # game_id (text), original_event_id (text), period_id, time_seconds (float64, relative to the period)

# silly_kicks/corners/_identify.py: the present signature plus two keyword-only arguments
def identify_corners(actions, *, provider, gi=None, possessions=None, estimated_kicks=None) -> pd.DataFrame: ...
```

- **The place of the first touch is the end of the corner's own row.** The converter puts it there: the corner row ends at the start of the first possession.
- **A corner whose row ends at its start, or has no end, has no touch of its own.** Another restart follows it. It then has no time and no place of a first touch. On the sample these are 5 of 155 corners, so 150 have a first touch.
- **The time** comes from the limit in the row where no detected ball shows the kick, and else from `possessions`.
- Without `possessions`, a corner with a detected kick has no `t_kick_latest`. Nothing else changes.
- **The table says its period,** because its time is relative to the period. The missing-value gate asks for this too: it stops with `KeyError: 'period_id'` on a table that has a time and no period.

#### One reader of the possessions

The converter and the two new functions of the bridge must read the same possessions, in the same order, on the same clock. Two copies of that rule would drift apart. So the converter's own steps become two private functions of `silly_kicks/spadl/skillcorner.py`:

- `_possessions(events)`: the possessions that have a player and a team, their period clock, in the order of their start.
- `_places(possessions, pitch_length, pitch_width)`: what `infer_restarts` reads of them.

`convert_to_actions` calls both. In the bridge, `_skillcorner_events(tables, meta)` becomes the one function that turns the typed tables into the rows of the events file, with the records that have no period or no time. `to_actions`, `to_possession_starts` and `to_estimated_corner_kicks` read it.

**This moves lines of the converter, and no value.** The draft gives equal actions on 30 of 30 matches of the sample: 49,039 of 49,039 rows, each column and each dtype. The build runs this comparison again on its final tree.

#### Rules

| Case | What the function does | Ground |
|---|---|---|
| Tables of another provider | `ValueError`: `to_possession_starts has no rule for the provider '<name>'; it reads ['skillcorner']` | the form of `to_frames` and `to_actions` |
| `possessions` or `estimated_kicks` with actions that have no restart rows (another provider, or SkillCorner actions of an older release) | `ValueError` that names both arguments | the function refuses `gi` in the same way where it does not fit. A table that is silently not read would hide a wrong call |
| Ids of another type | equal answers: the join goes through `canonical_id_series` | ADR-019. In the first draft a number as `game_id` gave no touch and no warning |
| Actions in another row order | equal answers: the end of the possession before follows the shared order of the actions, `_chronological_order`: period, time, then `action_id` (ADR-065). So a table stored before ADR-065, with action ids out of order, gives the same answer too | in the first draft the lower bound of 42 of 42 corners changed with turned rows |
| A table of two matches that repeats an index label | equal answers: the function reads by position | the first draft raised `ValueError: cannot reindex on an axis with duplicate labels`. The base does not |
| No `action_id` or no `action_provenance` in the table | the lower bound is missing, and nothing else changes | the base reads such a table |
| A repeated event id | no build. `possessions` with one raises pandas' own `ValueError` | 0 of 30 matches and 0 of 30,010 possession rows have one. The other held matches are not counted |
| A missing id, period or time | the id gate and the missing-value gate decide (section 3.8) | ADR-003, ADR-141 |

### 3.4 The estimated kick of a corner

SkillCorner gives the ball a place also when no camera saw it. The converter does not read such a place, so a corner whose kick only the estimate shows has no kick time. A second function of the bridge searches it:

```python
# silly_kicks/bridge.py, in __all__
def to_estimated_corner_kicks(tables: Mapping[str, pa.Table], frames: pd.DataFrame) -> pd.DataFrame: ...
    # game_id, original_event_id (of the corner row), period_id, time_seconds, start_y (the side, as the team attacks)
```

1. It takes the corners whose kick no detected ball shows.
2. It searches each of them again with `restart_kicks`, by the same rules, on each ball row.
3. `identify_corners(..., estimated_kicks=...)` puts the found time and side into the corner table, with the mark `kick_estimated`. The two bounds stay.

**What it does not do**

- It never changes an action. `to_actions` does not call it.
- It never replaces a detected kick. If the table names a corner with a detected kick, `identify_corners` keeps the detected one.
- It does not change the kind of a corner (short or direct). The action row decides that. On the sample 0 of 21 corners would get another kind from the side of the estimate.
- **It has no mark in the encoding.** A caller that passes `estimated_kicks` also gets run vectors and routine values that rest on such a kick: 5 on the sample, with 42 of their 55 start places estimated. `kick_time_source` of the corner table is the mark, and the docs say so. The accuracy below is coarser than the limit of 0.2 s in section 3.1.
- The fit and the memo do not give the argument (`scripts/train_corner_routines.py:48`, `scripts/validate_corners.py:269` and `:347`). So no model learns from an estimated kick. A test holds this for each of the three calls.

**Counts on the sample**

| | With no `estimated_kicks` | With it |
|---|---|---|
| Corners with a kick time | 113 of 155 | 134 of 155 |
| Keeper readings at the kick | 71 | 75 |
| Keeper readings at the first touch, with a side | 87 of 120 | 104 of 120 |
| Corners with a reading at both moments | 62 | 65 |

- 20 of the 21 estimated kicks lie inside both of their bounds. The other one lies after its lower bound. It has no upper bound, because its corner has no touch of its own.
- The slowest of the 30 matches takes less than 0.4 s.

**The limit, which the docstring and the docs say.** The accuracy of an estimated kick on SkillCorner cannot be measured, because SkillCorner has no coded kick. On Gradient Sports the same rule lies within 0.5 s of the coded kick on 0.744 of 125 corners, and within 1 s on 0.920. On the sample 18 of the 21 kicks have no detected ball within 0.5 s.

**Rules**

| Case | What the function does |
|---|---|
| Tables of another provider | the refusal of section 3.3 |
| Frames of another match | `ValueError`, as `to_actions` gives |
| A match with a corner and no ball row in the frames | no build. 0 of 30 matches of the sample is such a match |
| A corner with no time in its row (another restart follows it) | it can get an estimated kick, and that kick gives the corner its place in the order of the table |
| A caller that has only the stored actions | no estimated kick. The function needs the tables and the frames of the match |

### 3.5 The keeper at corners

#### What a user gets

For each corner: where the defending keeper stands at the kick and at the first touch, how many attackers are near, how far the keeper moved, how far the first touch was, if the keeper claimed or punched the ball, and how much of this the camera saw. Each missing reading has a source value that says why.

#### The functions

```python
# silly_kicks/corners/_keeper.py, exported by silly_kicks.corners
def add_corner_gk(corners, frames, *, actions=None, params=CornerKeeperParams()) -> pd.DataFrame: ...
def compute_corner_gk_coverage(keeper, *, min_fraction=0.5) -> pd.DataFrame: ...
```

`corners` is the table of `identify_corners`, with or without the columns of `add_corner_windows`. `add_corner_gk` keeps the rows, their order and their index. It changes no input.

#### The columns

`<m>` is `setup` (the kick) or `touch` (the first touch).

| Column | Type | Meaning |
|---|---|---|
| `gk_<m>_depth_m` | float64 | metres from the goal line that the corner's team attacks |
| `gk_<m>_lateral_m` | float64 | metres from the middle of the goal, positive toward the near post |
| `gk_<m>_n_attackers_within_2m` | Int64 | detected attackers within 2 m of the keeper: a lower bound. The own keeper of the corner's team does not count, here and in the two columns below |
| `gk_<m>_n_attackers_within_2m_max` | Int64 | the upper bound: hidden attackers counted too |
| `gk_<m>_nearest_attacker_m` | float64 | metres to the nearest detected attacker |
| `gk_<m>_to_contact_m` | float64 | metres from the keeper at `<m>` to the place of the first touch |
| `gk_<m>_source` | category | why the reading is there or missing |
| `gk_change_depth_m`, `gk_change_lateral_m` | float64 | touch minus kick |
| `gk_displacement_m` | float64 | the length of that change |
| `gk_detected_fraction` | float64, 0 to 1 | the share of the frames in which the camera shows the keeper, from 3 s before to 1 s after the first touch. A corner with no first touch has this window around the time 2 s after its kick. The whole is the number of frames that the frame rate gives for the window: a frame with no player row counts as one that does not show the keeper |
| `gk_intervention` | boolean | a claim, a punch or a pick-up from the kick to `t_outcome` |
| `gk_intervention_type` | category | `claim`, `punch`, `pick_up` or `none` |

`compute_corner_gk_coverage` gives one row for each `game_id`: `n_corners`, `n_corners_with_fraction`, `gk_detected_fraction_median`, and `gk_detected_corner_share` (of the corners that have a fraction, the share with at least `min_fraction`; a corner with no fraction is not in it, and `n_corners_with_fraction` counts the others).

The function reads the first touch, which comes after the kick. So it ships no `*_xfns` factory (ADR-030, ADR-049).

#### How a place is read

1. A reading takes the 6 frames nearest to the moment, none farther than 0.5 s.
2. The place of a player is the median over those frames in which the camera detected the player. It needs 3 such frames. Else the player has no place.
3. The provider estimate is never read as a place. It enters the upper bound alone.
4. A row has the time of its frame: the median time of the rows with the same period and `frame_id`. So a row with no time stays in its frame (ADR-141, part 1 (1b)).
5. A corner reads the frames of its own game. A table of several games gives the same as each game alone.
6. The direction comes from the frames, by the seam that the run encoder uses (ADR-028).
7. The window of the detected fraction ends where the frames of the period end. With no `frame_rate` the fraction is missing.
8. The frame rate is one number for a match: the median of `frame_rate` over the rows of that match. In a table of several matches each match has its own rate. Two rates inside one match are not supported, and no mark says so: a window of the slower part then reads too low, and a gap in the faster part can stay hidden. Each of the 33 matches of the sample (SkillCorner, DFL, Gradient Sports) has one rate.

**The kick** is the kick that the ball shows, where `add_corner_windows` reads one (DFL), and else `t_kick`. A DFL event comes before its kick: by more than 0.2 s on 5 of 57 corners, and by more than 1 s on 4. The attackers run in that time and the keeper stands. So with the time of the event the nearest attacker would be wrong by more than 1 m on those 4, and the place of the keeper by less than 0.5 m on each corner. `add_corner_windows` finds this kick today and does not name it. It gets one new column, `t_kick_ball`, which is missing where no ball is read. No other column of that table changes. The ball shows the kick on 50 of the 57 corners. The other 7, and a corner table with no window columns, give the time of the event. The intervention counts from `t_kick`, because `t_outcome` stays on the event.

**The callers of `add_corner_windows`** are `scripts/train_corner_routines.py:53` and `scripts/validate_corners.py:273` and `:348`. Each reads columns by name and none of them reads the new one, so no result of the fit or of the memo changes. No script stores the window table: the rows of the fit and of the memo hold columns of their own, and the run encoding passes no window column on. `verify` and `adopt` read the model bundles. Two scripts of a closed measurement (`docs/research/bridge-frames/corners.py:43`, `results.py:97`) call the function too. They are a record, and nobody runs them again in this cycle.

**The first touch** is `first_contact_time` of `add_corner_windows` where there is one, else `t_kick_latest` of `identify_corners`. Its place is the ball at the contact, else `touch_x`, `touch_y` (section 3.3).

#### The source values

| Value | When |
|---|---|
| `computed` | a reading |
| `computed_off_line` | a reading, and the keeper is more than 4 m from the goal line |
| `keeper_undetected` | the keeper has rows, and the camera detected them in fewer than 3 of the frames |
| `keeper_absent`, `keeper_ambiguous` | no roster keeper of the other team has rows at the moment, or two or more have |
| `keeper_clamped` | Gradient Sports holds the depth of a keeper at 27.5 m (ADR-083) |
| `moment_not_known` | the corner has no kick time, no first touch or no period |
| `direction_unresolved` | the frames do not say where the corner's team attacks |
| `no_tracking` | no frame within 0.5 s; or the first touch of a StatsBomb picture, because an event has one picture |

#### The rules with a premise

| Rule | Premise, and what a user must know | Published source |
|---|---|---|
| The keeper is the one roster keeper of the other team with rows at the moment. It is never found by position | the roster mark of the provider is right. At a corner that mark can sit on another player. Then the reading is of that player | none |
| A keeper more than 4 m from the goal line has a mark | at a kick a keeper is near the line, so a far keeper can be a wrong mark. At the first touch the keeper can also have come out for the ball. The reading stays in both cases. A wrong mark at a usual depth is not seen | a default of the library; no published source. The value is the one of the owner's own study; the library, the tests and the docs do not name it |
| The count of near attackers has a lower and an upper bound | the camera does not show each attacker. The lower bound counts detected attackers within 2 m. The upper bound adds a hidden attacker whom the provider estimates within 2 m plus a margin of 2 m | the 2 m of the margin: a default of the library; no published source. The value is the one of the owner's own study; the library, the tests and the docs do not name it. The error of the estimate is not measured |
| A place needs 3 of 6 frames | one frame can miss a player whom the next frame shows | a default of the library; no published source. The value is the one of the owner's own study; the library, the tests and the docs do not name it. On the sample it gives 71 of 113 readings at a detected kick, and one frame alone gives 65. On the 65 corners that both read, the depth differs by a median of 0.01 m |

A short web search on 2026-12-24 (two queries) found no published rule for one of them. That is no proof that none exists. `NOTICE` gets no line.

**Equal bounds on the sample,** for a margin of 1 m, 2 m and 3 m:

| Reading | 1 m | 2 m | 3 m |
|---|---|---|---|
| SkillCorner, kick (71) | 65 | 55 | 45 |
| SkillCorner, touch (120) | 113 | 109 | 99 |
| Gradient Sports, kick (42) | 40 | 37 | 32 |
| Gradient Sports, touch (42) | 40 | 39 | 38 |
| DFL, kick and touch (57 each) | 57 | 57 | 57 |

#### What each provider gives

| Readings | SkillCorner | DFL | Gradient Sports | StatsBomb |
|---|---|---|---|---|
| Matches / corners | 16 / 155 | 7 / 57 | 10 / 87 | 22 / 202 |
| Place of the keeper at the kick | 71 | 57 | 42 | 122 |
| Place at the first touch / with a side | 120 / 87 | 57 / 57 | 42 / 42 | 0 |
| Both moments: the change and the displacement | 62 | 57 | 31 | 0 |
| Distance to the first touch, from the kick / at the touch | 68 / 120 | 57 / 57 | 35 / 42 | 0 / 0 |
| Detected fraction / at least half | 153 / 107 | 57 / 57 | 79 / 53 | 0 |
| The middle match by its fraction (the value of the column) | 0.63 | 1.00 | 0.66 | none |
| Intervention: True / False / missing | 0 / 0 / 155 | 2 / 0 / 55 | 0 / 0 / 87 | 28 / 174 / 0 |

Each source value with its count, at the kick / at the first touch:

| Value | SkillCorner | DFL | Gradient Sports | StatsBomb |
|---|---|---|---|---|
| `computed` | 71 / 119 | 57 / 54 | 42 / 41 | 122 / 0 |
| `computed_off_line` | 0 / 1 | 0 / 3 | 0 / 1 | 0 / 0 |
| `keeper_undetected` | 42 / 30 | 0 / 0 | 37 / 8 | 0 / 0 |
| `keeper_absent` | 0 / 0 | 0 / 0 | 0 / 0 | 5 / 0 |
| `keeper_ambiguous`, `keeper_clamped`, `direction_unresolved` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `moment_not_known` | 42 / 5 | 0 / 0 | 0 / 37 | 0 / 0 |
| `no_tracking` | 0 / 0 | 0 / 0 | 8 / 0 | 75 / 202 |

The three values with no case on the sample have a made case in the tests.

- **The first touch is missing on 5 SkillCorner corners** (another restart follows them) and on 37 Gradient Sports corners (no contact is found). They have no reading at the touch. The detected fraction has its window from the kick there.
- **The detected fraction is missing** on 2 SkillCorner corners, which have no first touch and no kick, and on 8 Gradient Sports corners. These 8 lie in the extra time of 2 matches, where the provider gives the two team lists swapped. The format keeps those positions with no certain player (ADR-142), so nothing says which one is the keeper, and the source is `no_tracking`. A StatsBomb event has one picture, so it has no fraction.
- **The lateral place is missing on 33 of the 120 SkillCorner readings at the touch.** No kick is seen there, so the side is not known. With `estimated_kicks` it is missing on 16 (section 3.4).
- **StatsBomb:** a picture gives the reading at the kick alone, and no upper bound, because a picture does not say whom it leaves out. How much of the 2 m circle the camera saw is not known.
- **The keeper's intervention.** Only StatsBomb names each claim and each punch in its events, so `False` stands there alone. The DFL actions of 7 matches hold 74 pick-ups, no claim and no punch. Two of the pick-ups lie in the window of a corner. On one of the 57 corners the first contact is the defending keeper's, and no action of the keeper lies within 1.5 s of it. So DFL does not name each one, and the other 55 corners are missing and not `False`. The SkillCorner and Gradient Sports actions of the sample hold no claim, punch or pick-up. On 3 Gradient Sports corners the first contact is the defending keeper's.

Quartiles in metres, over the readings of the table above:

| | SkillCorner | DFL | Gradient Sports | StatsBomb |
|---|---|---|---|---|
| Depth at the kick | 1.00, 1.46, 1.81 | 1.27, 1.54, 2.07 | 1.24, 1.86, 2.27 | 0.96, 1.32, 1.86 |
| Depth at the first touch | 0.75, 1.21, 1.74 | 0.55, 0.95, 1.30 | 0.76, 1.26, 1.59 | |
| Displacement | 0.66, 1.21, 1.84 | 1.11, 1.45, 1.92 | 0.80, 1.68, 2.25 | |
| From the kick to the first touch | 7.23, 12.76, 26.07 | 6.09, 7.89, 10.23 | 10.32, 16.29, 24.86 | |
| At the touch, to the first touch | 6.86, 9.80, 25.13 | 6.39, 7.81, 10.05 | 11.40, 17.69, 23.88 | |

On SkillCorner the first touch is the start of the first possession and not the first contact with the ball. So its distances do not compare with those of DFL and Gradient Sports.

Sources: `gk_parts_m13.log` (`b076c9f1466327fb`), `fraction_count_c.log` (`1d0efa77fe8c932a`), `window_count.log` (`5f22c035a51d32fb`), `window_split.log` (`6154926a778faa20`), `gs8.log` (`e31c0d3c07492fd7`), `gs_empty.log` (`57e71bda04808c68`), `gk_dfl_m14.log` (`a7bd747c75ded320`, the DFL cells), `dfl_kick.log` (`ff2a8bf9ad51f5a6`), `dfl_cross.log` (`0fbe374fba524583`), `touch_count_m6.log` (`69d8337968c4a7e3`), `corner_c4.log` (`f5bf575da0be1cb8`), and `corner_p345.log` (`573aa1509832ec38`) for the rule of 3 of 6 frames.

#### More edge cases

| Case | What the function does |
|---|---|
| A player row with no period | it is in no frame (ADR-141, part 1 (1a)). No source value marks that |
| Rows of the caller in another order, or with repeated index labels | equal answers |
| Two interventions at one time | the lower `action_id` is first |
| A save, or an action of the attacking team's keeper | no intervention |
| A corner with no `t_outcome`, no period or no team | the intervention is missing |
| A corner table with no `t_outcome` (no window columns) | the two intervention columns are missing |
| A corner table with no `source_provider` | an intervention that is found counts, and `none` becomes missing |
| A StatsBomb corner table with no `original_event_id` | the source is `no_tracking`: nothing says which picture belongs to the corner |
| No `actions` argument | the two intervention columns are missing |

#### What it does not measure

The quality of a position, a deterrence, or the skill to claim a cross. No validity gate ran on these columns, and the docstring says so. The depth on Gradient Sports is not valid at 27.5 m and beyond (ADR-083).

#### Where this differs from the design of 2026-10-19

| The design | This spec | Reason |
|---|---|---|
| `add_corner_gk(windowed, frames, actions, *, goal_map=None)` | `actions` is a keyword and can be left out; no `goal_map` | the one call shape of ADR-078. The direction comes from the seam of the run encoder |
| `gk_contact_*`, `gk_at_contact_to_contact_m` | `gk_touch_*`, `gk_touch_to_contact_m` | SkillCorner shows no contact (ADR-146) |
| `gk_depth_change_m`, `gk_lateral_change_m` | `gk_change_depth_m`, `gk_change_lateral_m` | one pattern for the names |
| one count of near attackers and one nearest distance | both at each moment, and an upper bound for the count | a hidden attacker must not read as "nobody near" |
| one `gk_source` with six values | one for each moment, with `computed_off_line`, `moment_not_known` and `direction_unresolved` too | the two moments fail for different reasons |
| the place at the kick | a median over up to 6 frames | more readings, and the same depth |
| the setup moment is `t_kick` | the kick that the ball shows, else `t_kick` | on DFL `t_kick` is the time of the event, and the attackers run before the ball leaves |
| the window of the detected fraction lies around `t_end`: the first contact of TF-79, else kick + 2 s | around the first touch, else kick + 2 s | `add_corner_windows` does not look for a contact on SkillCorner (`_windows.py:51` and `:181`; 0 of 155 corners have one). So the design puts each SkillCorner window around kick + 2 s. This spec takes the start of the first possession where it is known. No corner that the design covers is lost |
| the seams `resolve_detected_keeper_xy` and `keeper_detected` | `detected_mask`, which both seams read | a seam gives the place in one frame and no reason. A median over 6 frames and a source value need each row |

| | The design's rule | The first touch alone | This spec |
|---|---|---|---|
| SkillCorner, 155 | 113 / 85 / 0.76 | 150 / 104 / 0.63 | 153 / 107 / 0.63 |
| DFL, 57 | 57 / 57 / 1.00 | 57 / 57 / 1.00 | 57 / 57 / 1.00 |
| Gradient Sports, 87 | 79 / 53 / 0.66 | 50 / 35 / 0.78 | 79 / 53 / 0.66 |
| StatsBomb, 202 | 0 | 0 | 0 |

The middle match on SkillCorner is lower here because of the added corners, and not because of the other moment. On the 113 corners that both rules cover it is 0.75 here and 0.76 under the design's rule. The 40 added corners have no detected kick, and the camera shows the keeper less there: 23 of 40 reach one half, against 84 of 113.
8 of the 87 Gradient Sports corners have no fraction under each rule. They lie in the extra time of 2 matches whose player rows have no position, by the owner's decision of 2026-12-13 (ADR-142). Their source is `no_tracking`.

No column of section 5 of the design is left out, and no corner that it covers.

### 3.6 The comparison of the two forms of the fit

**The run names no form, in any case.** It shows how far the two forms lie apart, and where. The owner chooses.

**The order.** The comparison runs on the DGX before commit 1. The reason: `adopt` refuses a campaign with an instance that the manifest does not name. So a comparison on Hugging Face would cost one more commit, one more CI run and a second launch if the detected form wins.

**What runs**

- **Two full fits:** `--places all` and `--places detected`. All else is equal: one tree, one set of staged files (1,229 matches: 895 SkillCorner, 327 StatsBomb, 7 DFL), one machine. Each fit has the five folds of `cross_validate` in it.
- The tree has no commit at that time. So the trainer runs with `--allow-dirty`. It then names the content of the tree in place of a commit, and its record holds `run_tree_dirty: true`. No file of the comparison ships.
- The record holds each command, the hash of the tree, and the hash of each output file.

**Why no number of the run can choose.** Three measures were tried on made corners, before any run on real places, and each one failed. The counts are exploratory.

- `zone_loglik_detected` is taken on detected places, and the form `detected` is fitted on detected places alone. So this score favours `detected`. `zone_loglik` is taken on all places, and the form `all` is fitted on all places. So this score favours `all`. On made corners with a known answer each of them named its own form in 64 of 64 runs, right or wrong. So neither can choose, and a rule that asks both to agree never names a form.
- A StatsBomb or a DFL place always counts as detected. So these places weigh more in the fit and in the score of `detected`.
- **DFL cannot judge.** Its tracking shows each player, so its places are true places. But the attackers who stay back decide such a vote, and no run vector holds them. On made corners where a player keeps one role, the vote named the wrong form in 396 of the 616 runs in which `detected` was right. A vote on the counted players alone was wrong in 91 of 1,120 runs and named no form in 565. With DFL corners of the same kind as those of the fit it never named `all`, also with perfect estimates (0 of 16).
- "Better" has no single meaning here. The made corners have two fair truths: how well the zones describe the places, and how much they say about the role of a player. The table has the number of pairs of fits in which each one named `detected`. The rest named `all`.

| The truth names `detected` | 160 pairs, the number of zones fixed | 60 pairs, the number of zones chosen by the fit, as in the real run |
|---|---|---|
| By the places | 88 | 34 |
| By the role | 143 | 35 |
| Both truths name the same form | 83 (77 `detected`, 6 `all`) | 17 (13 `detected`, 4 `all`) |

- **What the table does not say.** The mix of errors in the test is made, and nobody knows the real one. With an error of at most 1 m, the places named `all` in 32 of 32 pairs and the role named `detected` in 28 of 32. So the counts do not show that `detected` is better.
- The cause is the same each time. On SkillCorner nobody knows the hidden players, and each form decides which players its zones describe.

**What the owner gets**

| Number | What it says |
|---|---|
| A picture of the zones of both forms on the pitch. A table by area (the limits stand below) with the number of zones and their share in each form, and one sentence in football words | **where** the choice changes the zones |
| The number of zones of each form, and how far each zone centre lies from the nearest one of the other form, in metres | how much the choice changes |
| The three acceptance gates of each form (`zones_beat_one_zone`, `routines_beat_rank_one`, `no_zone_is_a_point`) | if a form can ship at all |
| `zone_loglik_detected` and `zone_loglik` of each form, from the record of the trainer, with the one-zone floor of `zone_loglik` | how well the zones describe held-out places. Each one favours its own form, and the table says so beside the number |
| `routine_recon` with its floor `routine_recon_one` | the error of the routines. Each form counts the runs in zones of its own, so the two values do not compare |
| Corners, corners with a run vector, places, estimated places | what each fit has read |

**The areas.** A zone belongs to the first area of this list that holds its centre. The near side is the side of the corner kick.

1. The goal area, near half and far half (two areas).
2. The rest of the penalty area: the middle, which is at most 3.66 m to each side of the middle of the goal, then the near side, then the far side (three areas).
3. The edge: outside the penalty area, and at most 25 m from the middle of the goal.
4. Deeper: each other place.

The picture and the table come from a scratch script on the DGX. It is no part of the repository, and the record holds its hash.

| Case | What follows |
|---|---|
| `detected` fails an acceptance gate | the supervisor gets it before any other step. The option would then ship with a fit that fails its gate, so the owner decides |
| `all` fails a gate, or both forms do | the same, and no fit ships before a decision of the owner |
| A fold has no score | its form fails the gate (the trainer's own rule) |

- **The recommendation, written before the run:** `all` stays the default, because it is the form of today. No number shows that `detected` is better, and no number shows that `all` is better either. On the made corners more pairs named `detected`, and the question to the owner says so. `detected` ships as an option. Only a failed gate of `all` changes this recommendation.
- **The owner chooses.** The choice sets the default of `--places` and the form of the one shipped fit. The owner chose `all` on 2026-12-24.
- **The coded place, found by the first run.** One start zone of `detected` was a point beside the corner flag, with a spread of 0.001 m. StatsBomb gives a corner taker one coded place, 0.06 m from the flag, and 1,667 places of the run are that place. No camera measured it. The two gates of that time did not see the point. The owner chose the repair with a gate on 2026-12-24: `detected` leaves out each place within 0.1 m of the flag, and a third acceptance gate, `no_zone_is_a_point`, holds when each zone spreads at least 0.1 m in each direction, in both forms. `all` keeps the coded places, because the zones that ship learned from them. Both fits ran again with it. The two limits of 0.1 m are constants of the training script; no published source.
- **The other answer** to the question before the run: no comparison. `all` stays the default, and `detected` is an option.
- **Limits.** The encoder and the memo read all places in both forms (section 3.2). The note in `docs/research/corner_routines/` says that the comparison is exploratory and one run, and that it cannot name the better form.
- **Time.** On 16 matches a fit took 11.1 s with 2 workers. A full fit from the raw files took 2,332 s with 6 workers and the old script. A full fit from the staged files is not measured. The report gives its time when the first one ends.

### 3.7 The shipped fit, the memo and the adoption

1. The chosen form becomes the default of `--places` before commit 1. There is no second variant and no new campaign file.
2. The shipped fit is one run of `cycle6_refit.toml` with `--jobs corner_routines`, from commit 1. The last run of this job had 13 jobs and 0.65 job hours, for about 0.02 dollars.
3. `verify` in refit mode passes on the three acceptance gates of the trainer. It reports the comparison with the released pair, and that comparison does not gate. The parity tolerance of zero (decision 145) holds for a rematerialize run, and this is a refit.
4. **The memo run** on the DGX: `scripts/validate_corners.py` with the new pair and with the released pair, 8 workers each. The last run took 43 minutes. Its two row schemas get new names (`corner-validity-7`, `corner-divergence-3`), because the key of a stored row does not hold the commit.
5. **The memo gives the spread between the DGX fit and the Hugging Face fit** of the chosen form. That is the first measure of a corner fit on arm64 against x86.
6. `keep_numbers` keeps the released numbers of the zones and routines. The memo and the CHANGELOG name each new number. If the fit has another count of zones or routines, no number is kept, and a stored vector then has another width. The CHANGELOG says so if it happens.
7. The pair ships in the wheel. There is no upload to the Hub.

**The files of the adoption:** the two weight folders of `silly_kicks/corners/` (five files each), `docs/artifacts/manifest.toml` (the training commit by `adopt`, a new `refit_event` by hand), `docs/artifacts/observed.json`, `docs/research/corner_routines/`, `CHANGELOG.md`, `docs/context/corners.md`.

### 3.8 The shared files and the gates

| File or gate | What changes |
|---|---|
| `tests/test_public_api_examples.py` | an entry for the new module `corners/_keeper.py`. The bridge is on the list today, so its two new functions need an example in their docstring alone |
| `tests/test_add_star_purity.py` | `add_corner_gk` and `to_estimated_corner_kicks`. `to_possession_starts` gets no entry: its one input is a mapping of Arrow tables, which cannot change in place, and the check compares pandas and numpy inputs alone. So its entry could never fail |
| `silly_kicks/feature_glossary.py`, `tests/invariants/glossary_emitted_columns.py` | one entry for each new column that a function derives. `action_id`, `original_event_id`, `action_provenance` and `source_provider` of the corner table are copies of the action row or of an argument, and the glossary documents derived columns alone. The text for the coverage names `min_fraction` |
| `silly_kicks/metric_contracts.py`, `tests/test_metric_contracts.py` | the family of `compute_corner_gk_coverage` |
| `silly_kicks/corners/_reflect.py` | the columns that a reflection must know |
| `tests/id_gate/_inputs.py` | a builder for each new function and argument. `to_estimated_corner_kicks` takes a table of frames, so it is in the population. Its input is a made match, because the committed SkillCorner match has no estimated kick. `to_possession_starts` takes no table of pandas, so it is not |
| The pins `CASE_COUNT, NO_CASE_COUNT = 909, 10` (`test_missing_value_gate.py:73`) and `639, 9` (`test_key_spelling_gate.py:42`) | new numbers. The draft with the base of the keeper gives 918, 10 and 644, 9 (measured). The coverage and the intervention of the keeper add two cases to each and one function with no case to the first, so 920, 11 and 646, 9 (calculated, from this side and from the draft of the second builder: 914, 11 and 644, 9 with each keeper part and without the two tables and the function of section 3.4). `possessions` and `estimated_kicks` are optional tables with a period and a time, so each gives two cases to the first gate. The built tree gives 920, 11 and 646, 9 (measured) |
| The pin `PICKED_COUNT = 176` (`test_flag_gate.py:24`) | 178 on the built tree: `to_estimated_corner_kicks` and `add_corner_gk` read a flag column |
| `tests/id_gate/test_id_gate.py:77-81` | `to_estimated_corner_kicks` refuses the frames of another match by contract. The gate has this entry for `to_actions` and `on_pitch_view` today, and the function joins the second one |
| `tests/id_gate/still_red.txt:8` | the line numbers of `corners/_identify.py`, which move |
| `tests/_scale_guarded.py`, `tests/test_scale_guards.py` | the growth guard of `add_corner_gk`. A repository guard asks for it, because the function calls `group_rows` |
| `tests/sb360/` | an entry for `add_corner_gk` in the hand-made list `BOUNDARY_ENTRY_POINTS`, and a better corner for the entry of `add_corner_windows`. `NOT_EXERCISED_BUDGET` stays at 79 |
| `docs/research/sb360_coverage/behaviour_matrix.md` | made again on the final tree by `scripts/render_sb360_matrix.py` |

#### The declared row

One case of the keeper gets one new row on a list of the missing-value gate. **The list only shrinks (ADR-056), so this row is an exception.**

| Part | Case | Answer |
|---|---|---|
| The detected fraction | `frames.time_seconds` of `add_corner_gk` | **no row.** Each row takes the time of its frame (section 3.5), so one row with no time changes no answer. On the sample no reading of any provider changes by this rule. It loses nothing: 0 of 84,791,583 frame rows of the sample have no time |
| The intervention | `actions.period_id` of `add_corner_gk` | **one row** in `missing_value_line_b.txt` |

- **Why the row is needed.** An action with no period counts in no period (ADR-141, part 3), so a corner says `none`. One check of the gate wants that answer to be missing. The other wants it equal to the answer without that action, which is `none`. No form that says `none` can pass both.
- **The other form** gives found interventions alone. It passes both checks, and it loses the 174 `False` of the 202 StatsBomb corners.
- **The reach:** 0 of 96,676 action rows of the sample have no period.
- **Who decided.** The supervisor ruled for the row. The ground is the owner's word of 2026-12-09 on this class of cases, "1+2 as recommended" (ADR-141, "The limit until L2"): no rule for other rows before L2, and L2 builds the full form. The list holds rows of this class today. The supervisor told the owner on 2026-12-24: the row, its ground, the counts above and the other form. The owner has not overruled. The question of the first commit gate names the row as a fact.
- The text of the row names that word and L2.

#### The register of the StatsBomb 360 audit

`add_corner_gk` gets an entry. 16 of its columns are readings of a keeper, and the roster `gk_absent` removes both keepers, so no call can exercise them there. That adds 16 to the entries that nothing exercises. The entry of `add_corner_windows` gets a better corner, so 16 older entries of that kind are exercised now. `NOT_EXERCISED_BUDGET` stays at 79. A trade, in plain words: 16 entries that cannot be exercised come in, and 16 that can be go out.

## 4. The named changes

Each goes into the CHANGELOG with its count.

| # | Change | Who sees it | Count |
|---|---|---|---|
| 1 | A run vector needs a frame within 0.2 s of its start and of its end | a reader of `compute_corner_run_encoding` and `FrameSnapshots.canonical` | 1,341 of 3,196 vectors (467 matches) become NaN; a vector that stays does not change: on the sample 54 of 107 stay, and the 54 are equal |
| 2 | The encoding has three new columns before the run columns | a reader by position | `init_frame_time`, `init_detected_share`, `target_detected_share` |
| 3 | `canonical` and `canonical_pair` give the mark of each place | a reader of their columns | one and two new columns |
| 4 | The corner table has nine new columns | a reader of `identify_corners` | section 3.3 |
| 5 | `identify_corners` takes `possessions` and `estimated_kicks` | new | off by default |
| 6 | `add_corner_windows` has one new column, `t_kick_ball` | a reader by position | missing but for DFL |
| 7 | `bridge.to_possession_starts`, `bridge.to_estimated_corner_kicks` | new | two functions |
| 8 | `add_corner_gk`, `compute_corner_gk_coverage` | new | section 3.5 |
| 9 | New weights of the corner pair | each user of `RunZoneModel` and `CornerRoutineModel`. A stored run vector or routine value is not made again by itself | two bundles |
| 10 | The rows of `scripts/validate_corners.py` have new keys | a person with stored rows | two schemas |
| 11 | `FrameSnapshots.nearest`, `FrameSnapshots.canonical` and `compute_corner_run_encoding` refuse SkillCorner and Gradient Sports frames with no `visibility` (section 3.2) | a caller with frames of its own | the frames of `bridge.to_frames` have the column |

**What does not change:** each action table, the frames, `FRAMES_FORM`, each stored data set, `scripts/hf_jobs/datasets.lock.json`, each campaign file, and each other model. No trainer but the corner trainer calls the corner layer.

## 5. Design points

### 5.1 Told to the owner

1. **Two commits.** The question of decision 172 named the commits and the fit between them, and not their number. The supervisor tells the owner the number. The weights name the commit that made them, so they come after the code. The owner's rule is one commit for one cycle, with more only where provenance needs it. This is that case.
2. **The comparison runs before commit 1** (a ruling of the supervisor; the owner can overrule it).
3. **The first touch needs the match tables.** A caller that has only the stored actions gets no first touch after a detected kick.
4. **One declared row in a gate list** (section 3.8), by a ruling of the supervisor. The question of commit 1 names it.
5. **Three settings of the keeper have the values of the owner's own study** (section 3.5): the 4 m line, the margin of 2 m, and 3 of 6 frames. They are defaults that a caller can change. If the owner asks for a commit of this file, the question names this sentence, because the committed library, tests and docs do not name the study.
6. **The comparison names no form** (section 3.6), by a ruling of the supervisor. It shows how far the two forms lie apart and if each passes its gates. The owner chooses, and the recommendation is written before the run.
7. **`add_corner_windows` has one new column, `t_kick_ball`** (section 3.5), by a ruling of the supervisor of 2026-12-24. The owner was told on that day. The question of decision 172 did not name it, so the question of commit 1 names it.

### 5.2 For A and B

| # | Point | Recommended | The other form |
|---|---|---|---|
| 1 | One reader of the possessions (3.3) | the converter's own steps become two private functions, and the bridge reads them | a second copy in the bridge, with a test that ties the two. It leaves `spadl/skillcorner.py` as it is, and keeps one rule in two places |
| 2 | `possessions` or `estimated_kicks` for actions with no restart rows (3.3) | a refusal | ignore them, as the function does with `gi` for another provider. A wrong call then shows nothing |
| 3 | The name `kick_estimated` | a fourth word beside `kick`, `reception` and missing, in the corner table alone | a flag column of its own. One more column that says the same |
| 4 | The place of the first touch (3.3) | the end of the corner's own row | the start from the typed possession table. The same place within 0.05 m on the sample, and one more argument to read |
| 5 | The denominator of `gk_detected_fraction` (the supervisor ruled for the recommended form; the owner can overrule it) | the frames that the frame rate gives for the window. SkillCorner has stretches with no player row, and the keeper is not seen in that time | the frames that hold a player row. On SkillCorner 50 of 153 windows have a gap. This form then says 117 corners at one half or more and not 107, and 0.84 for the middle match and not 0.63. DFL and Gradient Sports have no gap, so both forms agree there |

## 6. Prices

| What | Price | State |
|---|---|---|
| Limit of the start (3.1) | library +84 -8, `validate_corners.py` +2 -2, tests +36 -4 | measured on its draft |
| Marks and option (3.2) | library +15 -15, `train_corner_routines.py` +49 -24, tests +38 | measured on its draft |
| Kick source, first touch, estimated kick (3.3, 3.4), with one reader | `bridge.py` +86 -6, `spadl/skillcorner.py` +39 -35, `corners/_identify.py` +77 -1, `test_restart_kicks.py` +150, three files of `tests/id_gate/` +37 -2. Not in the draft: `touch_x`, `touch_y` and a part of the tests of section 8 | measured on the draft |
| Keeper (3.5) | files of the second builder: library +353 (`_keeper.py` +312, `_config.py` +41), tests +335 (`test_keeper.py` +303, `test_corner_column_liveness.py` +32). Shared files: library +309 (`_columns.py` +55, `__init__.py` +13, `_reflect.py` +2, `metric_contracts.py` +23, `feature_glossary.py` +216); tests: `_inputs.py` +20, `test_scale_guards.py` +21, `test_add_star_purity.py` +13 -1, `glossary_emitted_columns.py` +8 -2 (with the marks of 3.1), `test_metric_contracts.py` +6, `_scale_guarded.py` +1, `test_public_api_examples.py` +1, `missing_value_line_b.txt` +1, and `tests/sb360/` +116 -44 with the better corner for `add_corner_windows` | measured on the draft |
| The kick of a DFL corner (3.5) | `_windows.py` +5 -2, `_columns.py` +1, `test_windows.py` +1. The lines of `_keeper.py` and `test_keeper.py` are in the row above | measured on the keeper draft |
| Run time of `add_corner_gk` | not measured | |
| Documents, ADR-151, CHANGELOG, C4 | not counted | counted at the gate of commit 1 |
| Comparison on the DGX | two full fits; the time is not measured. The report script is scratch, with no line in the repository | the first fit measures it |
| The shipped fit | 13 jobs, 0.65 job hours, 8 minutes, about 0.02 dollars | the last run |
| The memo run | 43 minutes with 16 workers | the last run |
| **The sum of the drafts** | the plan holds it (section "The sizes"), counted by file on one tree of both drafts. The rows above were measured part by part, on earlier states of the drafts, so they do not add up to it | measured |
| Stored data, uploads | none | by code |

## 7. The order, and what proves each step

Each line in bold is a gate: one question to the owner in the builder's session. An answer covers that step alone.

| Step | What | What proves it |
|---|---|---|
| 1 | This spec, then the plan. A, B and the supervisor read both | no open finding |
| 2 | The build on the branch, failing test first. The kick source and the first touch come first, because the keeper reads them. At its end the repository guards run once, by path | the tests by path on pandas 2 and 3; ruff check, ruff format and pyright at the scope of CI; the guards by the command of `docs/context/ci.md` |
| 3 | The sample run on the final tree: the actions against the base on 30 matches; the counts of sections 3.3 to 3.5 | 0 different action values; the counts of this file, or a named cause |
| 4 | **The comparison of the two forms on the DGX** (3.6). The question says what is shown already, what the run adds, what its answer changes, the number of fits, and the choice to stop with no comparison | the record of the run |
| 5 | **The choice of the form.** Then its default goes into the tree | the owner's words |
| 6 | The documents. `/final-review` and `/c4`, each with a written record. The reviews of the working tree by A and B | no open finding; the supervisor reads the record before gate 1 |
| 7 | **One full CI run of the finished tree** on a throwaway branch | green on all legs |
| 8 | **Commit 1**, its push and a draft pull request | CI green |
| 9 | **Preflight, launch and retrieve of the one fit** | each unit done; the checksums |
| 10 | `verify`. **The memo run on the DGX** | the acceptance gates; the memo |
| 11 | `adopt`, the cards and the documents. `/final-review` and `/c4`, each with a written record. The reviews by A and B | no open finding; the supervisor reads the record before the gate of commit 2 |
| 12 | **CI of the tree of commit 2** on a throwaway branch | green |
| 13 | **Commit 2** and its push | CI green |
| 14 | **The merge** | |
| 15 | **The tag and the release**, after the CI of `main` is green | the wheel holds the new pair |

The spec proposes no release number as fixed. The release takes the next free number at the commit gate.

**Who builds what.** Two builders work, and no file is on both lists. The first builder holds the one tree, the branch and each gate. The second builder gives its files as patch files, and each patch names its base by hash. The first builder checks the hash and the clean apply of each patch, and runs its tests, before the patch goes in.

## 8. The tests that fail first

| Part | Test | Red on the base because |
|---|---|---|
| 3.1 | a frame 0.2 s from the start or the end gives the vector; 0.201 s gives none, and the marks stand. Both ends, both signs | the base takes a frame at any distance |
| 3.1 | the marks: the time of the start frame, the share of detected players at each end, 1.0 with no flag, missing for a short corner | the columns do not exist |
| 3.1 | a made corner whose frames begin 0.3 s after the start of its window gives its end places to the fit, and no start place. With 0.2 s it gives both | the base gives a start place in both cases |
| 3.2 | `canonical_pair` gives `detected_i` and `detected_t` for each player | the same |
| 3.2 | the estimated places are moved far away: the fit on all places changes, and the fit on detected places does not. The record says the form and the count | the parameter does not exist |
| 3.2 | the coded place of a corner taker is in the rows of `all` and not in the rows of `detected`; a place 0.11 m from the flag is in both | `detected` reads it |
| 3.2 | the refusal: no `visibility` column and no value in it, in the encoder and in the keeper; one frame with positions and no flag in `FrameSnapshots` | no test held it on the first built tree |
| 3.2 | the record of `detected` counts each place that the fit left out, and the score on detected places reads no coded place | the first count left the coded places out |
| 3.5 | each limit of `CornerKeeperParams` from both sides, the clamp, the start of the intervention window, and the own keeper of the corner's team | no test held them on the first built tree |
| 3.6 | the third gate: a spread of 0.1 m passes, 0.099 m and no value fail. A fit on made corners that share one place at the start, or at the end, fails this gate | the gate does not exist |
| 3.2 | the two forms share the key of `snapshots` and have two keys of `fit` | the same. With no `params` on the stage, the second fit read the result of the first |
| 3.5 | the place, the near attackers with both bounds, the change and the displacement, on a made corner | the function does not exist |
| 3.5 | the reading does not depend on the direction of the frames or on the side of the corner. The made keeper stands off the middle, so a missed turn changes the value | the same |
| 3.5 | `t_kick_ball` comes before `t_kick`, and a missing one gives the reading of `t_kick`. With no first touch, the window of the fraction starts from the same kick. `add_corner_windows` names the kick of the ball for DFL alone, and none more than 5 s from the event | the column does not exist |
| 3.5 | 3 detected frames give a place, and 2 give `keeper_undetected` | the same |
| 3.5 | each source value has a case, `keeper_clamped`, `moment_not_known` and `direction_unresolved` too | the same |
| 3.5 | the detected fraction, from both sides of its window; a gap in the frames lowers it; a window with no gap reads 1.0, also when its length is no whole number of frames; a window that the period cuts; no `frame_rate` | the same. The gap reads 1.0 on an earlier draft |
| 3.5 | corners of two periods give the distance to the first touch that each gives alone | red on an earlier draft, which stopped with an error |
| 3.5 | the distance to the first touch, from the ball and from `touch_x`, `touch_y`, in both directions | the same |
| 3.5 | the first intervention: its window, its team, a save, a provider that does not name each one, two at one time, turned rows | the same |
| 3.5 | a corner table without `t_outcome`, `source_provider` or `original_event_id` gives the answers of section 3.5, with frames and with a picture | an error on an earlier draft |
| 3.5 | a corner with no first touch reads the window around the time 2 s after its kick, and its source at the touch stays `moment_not_known`. A corner with no kick and no touch has no fraction | the function does not exist |
| 3.5 | a picture gives the reading at the kick, no upper bound and no reading at the touch | the same |
| 3.5 | two games in one table give what each gives alone; a corner of a game with no frames has `no_tracking` | red on an earlier draft, which mixed the two games |
| 3.5 | two games with two frame rates in one table: the detected fraction of each corner is the one that its game gives alone | the function does not exist |
| 3.5 | a row of the keeper with no time changes no value; the same table without that row does | red on an earlier draft |
| 3.5 | `compute_corner_gk_coverage`: the median and the share, and a match with no fraction. The id gate covers one game id in two spellings | the function does not exist |
| 3.5 | liveness (ADR-056): on two made corners each column of `add_corner_gk` has a value, and each `float64` column has two different ones, so none is empty or constant. `compute_corner_gk_coverage` gives its four numbers on three made matches, one of them with no fraction | the functions do not exist |
| 3.5 | the work of `add_corner_gk` grows less than quadratically with games, periods and corners | red on a form that masks the frame table for each game (exponent 1.739, limit 1.5) |
| 3.3 | `to_possession_starts` on a small made match: the exact times in both halves, relative to the period; one row for each possession, and none for another event type or for a possession with no player | the function does not exist |
| 3.3 | tables of a DFL match give the refusal, with the provider in the text; the same for `to_estimated_corner_kicks` | the same |
| 3.3 | each value of `kick_time_source` with its own bounds, from both sides: a detected kick has no lower bound, and a corner that another restart follows has no upper bound | the columns do not exist |
| 3.3 | a possession that starts at one place and ends at another: the touch is where it starts | the same |
| 3.3 | with and without `possessions`: only `t_kick_latest` of a corner with a detected kick differs | the argument does not exist |
| 3.3 | equal answers for ids as numbers and as text, for turned rows, and for a table that repeats its index labels | the same |
| 3.3 | a table without the optional columns gives missing values and no error, `action_provenance` among them | the columns do not exist |
| 3.3, 3.4 | the key of section 3.3 names the same corners with `estimated_kicks` and without it, on a made match where `corner_id` changes | the columns do not exist |
| 3.3 | `possessions` and `estimated_kicks` for another provider, and for SkillCorner actions with no `time_source`, give the refusal | the arguments do not exist |
| 3.3 | the possessions that `to_possession_starts` gives are those of the native rows of `to_actions`, one for one, on the typed match of the tests | the function does not exist |
| 3.4 | a rest at the flag that only the estimate shows, whole or with a hole of undetected frames, is an estimated kick of the corner table. The actions are equal with it and without it | the same |
| 3.4 | the detected kick stays when the table names another time for it | the argument does not exist |
| 3.4 | a corner with no time gets its place in the order from the estimated kick | the same |
| 3.4 | frames of another match are refused | the function does not exist |
| 3.4 | no call of `identify_corners` under `scripts/` passes `estimated_kicks` | it is green on the base. A mutant shows that it can fail |

## 9. Documents

| Document | What |
|---|---|
| `docs/superpowers/adrs/ADR-151-…` | the keeper at corners: what each column says, the four rules of section 3.5 with their premises, what it does not measure |
| ADR-146 | an amendment: the limit of 0.2 s, the marks, the source and the bounds of the kick, the first touch, the estimated kick outside the action table |
| `docs/context/corners.md` | the new steps, the keys, the option of the fit, the numbers of the new pair |
| `docs/context/ingest.md` | the two new functions of the bridge |
| `docs/context/gk-metrics.md` | one line that points to the keeper at corners |
| `AGENTS.md` | the corner line names `add_corner_gk`, and the ingest line names `to_possession_starts`. The two other new functions stand in the two context files: the file has 28,212 of 28,228 bytes, and the ceiling does not change |
| `NOTICE` | no change: no rule of section 3.5 has a published source |
| `docs/c4/` | the text of the corner container, the relations of the bridge that name its functions, and the counts of feature columns and of enrichers that two tests read from the model |
| `CHANGELOG.md` | the changes of section 4. The heading has the day of the tag |
| `TODO.md` | the keeper part of the TF-46 row goes out. Line 28: 16 cases, 11 functions and 8 places become 14, 9 and 7, which is what the list holds today |

## 10. Sources

| What | File (sha256, first 16) |
|---|---|
| Decision 172 | the supervisor's record of the owner's decisions |
| The design of the keeper, approved 2026-10-19 | `2026-10-19-tf46-arm2-corner-defence-parked-design.md` (`3e88e24acc9e5698`), section 5 |
| Prices and counts of 3.1, 3.2, 3.4; the 5 run vectors on an estimated kick, with 42 of 55 start places estimated | the price paper (`3b571d2988721ebb`) |
| Counts of 3.5 | the logs that section 3.5 names, the report on the keeper parts (`13c72d0050b6d7b2`), `missing_count.log` (`79dd53f7f061d339`) |
| The two denominators of the detected fraction | `fraction_count_c.log` (`1d0efa77fe8c932a`), `round_check.log` (`3fb880d0e8aa10ec`). Both logs also give 0.62 for the middle match: their own frame grid holds one frame more on 46 corners. This file takes the value of the column, 0.634 |
| The kick that the ball shows on 50 of 57 DFL corners, and its distance from the event | `kick_seen.log` (`477bb477be7be593`) |
| The interventions on DFL and Gradient Sports | `dfl_names.log` (`b8216835b6d71c29`) |
| The late start pictures | `n1_reach.log` (`1dd05d17eaa2a616`), `n1_effect.log` (`cd1f0abfc43f2ee1`), `start_other.log` (`1cd6a6966d167742`) |
| The first touch after the repair | `touch_count_m6.log` (`69d8337968c4a7e3`), `corner_c4.log` (`f5bf575da0be1cb8`) |
| The place of the first touch | `touch_place.log` (`b17e8c227f3e0d70`) |
| The repeated event ids | `repeat_ids.log` (`d0e64b832a681acb`) |
| One reader: equal actions, the estimated kicks, the row order | `one_reader_r1.log` (`c1b70c6e8cd8de4c`, first draft), `one_reader.log` (`35c5b2ebc7a813be`, repaired draft), `one_reader.py` (`722d17ecb3c26188`) |
| The key with and without the estimated kick: 21 of 155 rows with another `t_kick`, 2 with another `corner_id` | `corner_id_join.log` (`6946f0b58ddccf4f`), `corner_id_join.py` (`552345a3387484b0`) |
| The three measures on made corners | the two scores: `judge_made.log` (`b311378a9e78f221`), `measure_lean.log` (`82673db9943b72ab`). DFL as the judge: `judge_made3.log` (`80ebe8b82d5f78f6`; its made players have no role, so it does not show the fault), `judge_made5.py` (`fe286e4eea389a34`), `judge_made5.log` (`7ee3240dcddd7708`), `sum5.log` (`027c5a8ec2addd32`), `truths5.log` (`3835f3ab96255565`) |
| The places that the trainer reads | `fit_places.log` (`d90e79c902d4a3ba`) |
| The accuracy on Gradient Sports | `2026-12-06-data-repairs-spec.md` (`603cf56518e5908b`), lines 409 to 412 |
| The last fit and memo run | `nc/fit/corner.log`, `nc/vcor/run.log` |
| The staged files | `nc/c4/stage_corners/out` |
