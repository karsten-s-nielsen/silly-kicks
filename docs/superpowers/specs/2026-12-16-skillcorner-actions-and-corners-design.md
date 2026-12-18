# SkillCorner actions and corners on the bridge: design

| | |
|---|---|
| Date | 2026-12-16 |
| Status | Approved by both reviewers. Changed after that: the results of section 6 and what they decide (3.2, 3.3, 3.4), the sites of 3.6 as built, and the owner's decisions (section 10) |
| Base | `main` at `8f494c99` (4.158.0), branch `refactor/bridge-actions-corners` |
| Commits | Two: the code, then the new model weights, because the weights name the commit of the code. Each has its own gate |
| New record | ADR-146. It amends ADR-145, ADR-141 and ADR-069 |

Each line count below comes from a trial patch on a scratch copy. It counts library lines, with their docstrings and without tests and documents. Where no trial exists, the text says so. Section 10 lists what the owner decided.

## 1. What a user gets

1. **A SkillCorner restart is a row of its own**, for the team that takes it. Today the first possession after the restart has the type of the restart, with the time, the place and the player of the receiver. On the 30 SkillCorner matches of the standing sample, 1,729 such rows stand for 2,462 restarts.
2. **Each SkillCorner action says where its time comes from.** A reader that needs the moment of the kick gets a missing value where nobody measured it. Section 3.4 names each reader that we found, and its rule.
3. **More corners have the time of their kick:** 205 of 275 on these 30 matches, from 118 today.
4. **A StatsBomb 360 record has the right direction, the right teams and the right place.** Today 46,838 of 814,454 records (5.8%) show the other team's direction. 25,857 of them also name the wrong team for each player. Each place of the loader is 0.39 m off in x and 0.38 m in y.
5. **The corner window starts at the kick and ends at the first contact of another player**, for each provider that can show it.
6. **A keeper position that Gradient Sports estimated is no longer read as seen.** In the coordination metrics, the series of a single player leaves out the positions that are not seen. The other readers of outfield positions do not change.
7. **New fits of 13 bundled models** on all of this.

## 2. What is in and what is not

**In:**

- the six parts of the `TODO.md` row "SkillCorner restarts", and the move of the SkillCorner actions to the typed tables
- whole microseconds, and the corner window
- StatsBomb frames through the bridge, the repair of the 360 records, and the repair of their fidelity
- the detection flag of Gradient Sports
- the stored frame data sets, made again with the frames of the bridge
- the new fit of the two corner models and of the 11 other models that learned from SkillCorner actions
- each goal of a SkillCorner match as a row, with its scorer, before the new fits; a score by time that counts a goal with no time; and the score of xCross for each period
- three small items of the reviews: the receiver count of the cover shadows, the unused function `load_retention_cohort`, and seven old end-to-end tests

**Not in:** the other repairs on the bridge (row "Missing reads as missing", but for its StatsBomb corner items), and the actions of DFL and Gradient Sports.

## 3. The parts

### 3.1 The SkillCorner actions come from the typed tables

- `silly_kicks.bridge.to_actions(tables, frames=None)` joins `events` with `events_skillcorner` and calls `spadl.skillcorner.convert_to_actions`. The converter stays the one place with the event vocabulary.
- **No value moves.** The trial gives 46,023 of 46,023 actions equal in each column on the 30 matches, to the last bit. 28 lines.
- `read_skillcorner_match` takes `tracking_path=None`. The load that wants events alone then reads no tracking file, as today. On 30 of 30 matches the event tables, the metadata, the teams and the players are equal with and without the tracking file. It takes 0.7 s a match, and the whole read 4.9 s. 6 lines in, 4 out.
- The alternative was to put the event tables in the store of `scripts/_typed_store.py`. It does not work: the key of the store is the content of all raw files, and a load of the events alone has no tracking file.
- **An event with no period stays** (ADR-141). The typed tables move such a record to `left_out` whole. `to_actions` reads it back from there, with no period, last in its game. The sample holds no such event, so a fixture must prove it. No line count.

Site: `scripts/_loader_pining.py`, `_skillcorner_actions` and `_build_skillcorner`.

### 3.2 A row for each restart

The rule starts from the trial patch `rows_in_the_action_table.patch`: 448 lines in, 34 out. The patch also holds a second rule for the corner kick. That part does not go in, so the count falls.

| | Rule |
|---|---|
| Which rows | One for each marker: corner, free kick, goal kick, throw-in, penalty. The marker after one possession and the one before the next are one restart. A marker at the end of a period is none |
| Team | The side that the marker names |
| Player | None. The files do not name the taker |
| Place of a corner, kick seen | The flag at which the ball shows the kick: the flag of the rest, or of the flight |
| Place of a corner, kick not seen | The goal line for x. y is missing, because the side is not known |
| Place of the others | The place that the rule gives. 42 throw-ins and 35 free kicks of the 30 matches have none. A throw-in or a free kick after a penalty has none too (2 rows): the possession before it ended before the penalty |
| End and result | The start of the first possession, and if that possession is the taker's team |
| Short or crossed | Short when the first possession is the taker's team and starts less than 15 m from the flag. With no known side, the nearer of the two flags counts |
| The first possession | It keeps its own type. 1,769 of 30,010 actions of a player change their type, 1,655 of them to `pass` |

**Why the flag comes from the ball.** The trial took the side from the place where the possession before ended. That side is the kick's side on only 85% of the corners with a seen kick. On the ten public matches 8 of 43 such corners got the other side. A wrong side mirrors each run of the corner.

**What the missing y costs.** 70 of the 275 corners on the 30 matches have no seen kick. Their rows have an x and no y. These readers lose a value there: the VAEP features that read the start place. `add_restart_coordinates` still estimates the side from the place of the first touch, in its own columns and with its source named. The alternative is the side of the possession before, which is wrong on about one corner in seven with no sign.

**No dribble ends at a restart.** `_add_dribbles` would make a carry from the last pass to the place of the restart, while the ball is out of play. On the 30 matches 55 of 11,409 dribbles end at a restart row that is the next row (50 throw-ins, 3 goal kicks, 1 free kick, 1 corner). 38 of them belong to a restart whose kick is not seen. So no dribble goes before a restart row. A dribble after a restart starts at the first touch, which is measured, and keeps the mark `derived`. After a restart with no time no dribble starts (3 in the trial), because half of its time would come from nothing.

- **The rule also holds in `convert_to_atomic`.** It calls `_add_dribbles` again on its own rows (`atomic/spadl/base.py:105`), between its `out` row and the throw-in.
- **For which tables: one rule for each provider** (owner). The condition acts in the shared step, so in each converter that calls it. Measured: the 7 DFL matches go from 575 to 569 dribbles, and 20 open StatsBomb matches outside the World Cup from 16,256 to 16,217. Gradient Sports does not call the step, so only its atomic rows move: 525 to 513 on 4 matches. Opta, Wyscout, Metrica and kloppy call the same step and were not measured. No bundled model outside the 13 reads a dribble row.
- A dribble after a restart with no time exists only where a table has `time_source`, so that half of the rule reads the mark.

**The time of the restart from the ball.** The converter runs these rules itself, before it sorts the rows: `convert_to_actions(..., frames=)`. It knows the gap of each restart exactly, from the end of the possession before to the start of the one after. The rules stand in `spadl/_restart_kicks.py`, and `corners/_restarts.py` goes.

| Restart | Rule | The kick counts only when the first touch follows within | Section 6 |
|---|---|---:|---|
| Corner | 1. The rest and the release of 4.158.0. 2. The flight (3.3) | 10 s, as today | Built |
| Free kick | The rest and the release at the place of the restart | 5 s | Built |
| Throw-in | The moment when the ball crosses the touchline into the pitch. No other rule | 5 s | Built (owner), though section 6 found too few |
| Goal kick, penalty | The rest and the release at the place of the restart | 5 s | Not built: it failed section 6 |
| Corner, a second stop | See below | 10 s | Not built: it failed section 6 |

- **The throw-in has no rule of the rest.** That rule has 71% of its times within 1 s on ten Gradient Sports matches, which is under the limit of section 6. The thrower holds the ball and walks, so a rest is often the moment when the ball boy puts it down. Without the limit of 5 s, 43 of 186 times of the rest are wrong by more than 5 s.
- **The rule of the touchline, measured before on 62 matches** (2,500 throw-ins, first touch within 5 s):

| Ball rows of Gradient Sports | Found | Within 0.5 s | Within 1 s |
|---|---:|---:|---:|
| All, the estimated ones too | 717 (29%) | 64% | 84% |
| Seen only | 46 (2%) | 13% | 46% |

- **Each share above, but for the last line, reads all ball rows:** the 71%, the 43 of 186 and the 84%. SkillCorner will read the seen ball only. It shows the ball at a throw-in more often: the older measure found 28% of 2,909 SkillCorner throw-ins with the seen ball. So neither line says how good the rule is on SkillCorner. Section 6 measures that.
- **Each kind is judged on its own** (section 6). A kind that fails keeps the mark `reception`, unless the owner decides otherwise. The owner did for the throw-in.
- The touchline rule takes 38 lines in, 1 out. It is the judged rule, word for word. It gives the answer of the judged script on 4,000 made throw-ins, and on each of the 264 throw-ins that the script timed on the 30 matches. It times two more: they follow a penalty and have no place, so the rule looks at both lines.

**The known failure of the kick rule.** The ball stops a second time 3.5 to 6 m from the flag and is kicked from there (3 of 40 kicks on ten Gradient Sports matches, all ball rows). The repair: a rest that starts within 3 m of a flag, and is followed by a later rest within 6 m of the same flag before the first possession, gives the kick to the later rest. The place stays the flag. The two numbers come from those failures, so only other matches can prove the rule. They did not (section 6), so the failure stays known.

**One corner rule.** The corner table of SkillCorner reads these rows, and the marker part of `corners_from_events` goes. `identify_corners` then works like this on an action table with the column `time_source`:

| | Contract |
|---|---|
| Kick seen | `t_kick`, the place and the side come from the row |
| Kick not seen, or no time | `t_kick`, the side and the window are missing. So the corner has no run vector and no shot count, and it does not enter the fit. This is the rule of 4.158.0 |
| `corner_source` | `skillcorner_restart_marker`, as 4.158.0 writes it. The window reads it to take the cap (3.7) |
| `corner_kind` | From the type of the action, as for each other provider |
| `events=`, `frames=` | Both arguments go |
| `gi=` | Refused with a `ValueError`, as `events=` refuses it today: its tokens no longer share a time with a corner row |
| `params=`, `short_corner_max_m` | They have no reader left, so both go. The 15 m stay in the rule of the rows |

A SkillCorner table with no `time_source` is an old table. It keeps today's path and today's warning, with the new way in its text.

Callers of `events=`: `scripts/build_corner_routines.py:38`, `scripts/validate_corners.py:333` and `:417`. `docs/research/bridge-frames/corners.py:42` is a study that names its own commit, so it gets a note. The proof of the step: for each corner that 4.158.0 finds, the rows give the same side and the same kick, or a named rule says why not.

### 3.3 The flight of the ball gives a lost corner kick

The first three detected frames in a row that go straight away from a flag are the flight. The kick is where their line comes back to the corner arc. 42 lines in, 1 out. On all 275 corners of the 30 matches the small form gives the same times as the maintainer's exploratory corner study of 2026-11 (largest difference 0.0 s).

The choice and the limits were written down before the first run.

| | Limit | 30 matches (choice) | 67 other matches (judgement) |
|---|---|---:|---:|
| Found kicks with a real loss laid over them: accepted | none | 334 of 863 | 592 of 1,981 |
| Wrong by more than 0.5 s | 10% | 16 (4.8%) | 27 (4.6%, interval 1.9 to 8.2%) |
| Median error, absolute | 0.15 s | 0.13 s | 0.12 s |
| Real lost corners that get a kick | none | 87 of 157 | 177 of 356 |
| Side of the kick against the side on which the possession before ended | at most 10 points under the found corners | 74 of 87 (85%); found corners 85% | 151 of 177 (85%); found corners 84% |

**What these lines prove, and what they do not:**

- The truth in the first three lines is the kick rule itself and not a clock. The side in the last line says nothing about the time.
- So the time had one more test, on the coded time of Gradient Sports (section 6). The flight passed it.
- **The seasons.** All 67 matches of the judgement were played on 2025-08-01 or later (44 of the Premier League, 23 of the Champions League). 14 of the 30 matches of the choice were played on 2025-07-01 or later.

Corners with a kick on the 30 matches: 118 before, 205 after, of 275.

### 3.4 The mark on the time

A column `time_source` in `SKILLCORNER_SPADL_COLUMNS`, beside `result_source`:

| Value | Meaning | Rows on the 30 matches |
|---|---|---:|
| `event` | the event of the provider | 35,230 |
| `derived` | a dribble between two rows | 11,346 |
| `kick` | a restart whose kick the ball shows | 550 (205 corners, 79 free kicks, 266 throw-ins) |
| `reception` | a restart whose kick is not seen. Its time is a limit: the first touch, less 0.02 s | 1,812 |
| missing | a restart with no possession of its own after it. It has no time | 100 |

Counted on the build.

- **The last line uses ADR-141.** The next possession after such a row belongs to a later restart, so its time says nothing about this one. A row with no time already opens no window and links to no frame.
- **Its place in the order.** It stands after each action of the possession before it, and before the other restart of its gap, also when the ball shows the kick of that one. All 99 such gaps on the 30 matches have this order, and all 133 on 36 other matches. The first build had 77 and 105 of them right. **What reads the order:** 2,112 rows get another `action_id`, five dribbles come back that the wrong row hid, and the VAEP features of 88 rows move. Each other value of the 49,033 rows is equal, and so are the 275 rows of the corner table.
- **A sort by time keeps that place.** A missing time sorts last, so nine functions gave such a row back at the end of its period, in 30 of 30 matches: `add_gk_role`, `add_gk_distribution_metrics`, `add_pre_shot_gk_context` and `add_possessions`, standard and atomic, and `add_restart_coordinates`. The links of a caller then fit no more, so the second stage of `scripts/calibrate_tracking_defaults.py` stopped. `_chronological_order` now reads the time of the row before it in `action_id` order, as `convert_to_atomic` did before. `add_game_state` and `derive_match_states` use the same function.
- **The possessions leave the row out.** Before, 13,025 of 48,938 rows with a time had another possession number than in the table without the 100 rows. Now 0 have, and 0 of 75,287 atomic rows. The lookbacks of `add_gk_role` and `add_pre_shot_gk_context` leave it out too. A restart with a time still takes a step of them.
- **One reader of the mark:** `_missing.measured_times(actions)` gives `time_seconds`, and missing where the mark says `reception`. The trial uses it in three places: 38 lines in, 15 out, with the column.

**The readers that take the measured time:**

| Reader | Site | A `reception` row then has |
|---|---|---|
| The linker | `tracking/utils.py` | No frame. On one public match 51 of 51 such rows got the frame of the first touch before |
| VAEP `time_delta` and `speed` | `vaep/features` | Missing. The time to the next row would be about 0.02 s in place of the flight |
| The corner table | `corners/_identify.py:134` | No kick, no side, no window (3.2) |
| `add_off_ball_runs` | `tracking/_off_ball_runs.py:152` | Missing counts, not 0 runners |
| `slice_around_event`, and through it the run values, the window of the actor and the shot's goal mouth | `tracking/utils.py:1907` | No rows |
| `resolve_restart_geometry` with `distrust_native_origin` | `tracking/_gk_geometry.py:180` | The rule point, not the keeper's place at the first touch |
| `add_ball_contacts`, the start of a window | `tracking/_ball_contact.py:630` | No contact of its own. The first touch belongs to the next row |
| The labels of xShot and xCross | `tracking/_occurrence_labels.py` | No label. Of 7 penalties on 36 matches 4 have a limit, and the frames before that limit got the label of the shot |

**The readers that keep the limit, and why.** These are the ones that we found; a later one takes `measured_times` or says why not:

| Reader | Why the limit is right |
|---|---|
| `add_ball_contacts`, the end of the window of the action before | No contact of the next possession lies before the limit |
| The set-piece phase of the ghost models | It asks if a restart is near, in seconds. Today the same phase starts at the end of the first possession, a median of 3.4 to 6.7 s after the kick |
| The window of `retains`, and the VAEP labels | They count what comes after the restart. The limit leaves out only the flight |
| `possession_windows_from_actions` (`coordination/_windows.py`) | A possession that starts with a restart starts at the limit. The time before it is the stoppage or the flight |
| The keeper by nearest time (`tracking/_gk_resolve.py`) | The keeper of the team at that time, and the limit is near enough to name one |
| `add_obso` and `add_pausa` | They need a link to a frame first, and a limit has none |
| `align_events_to_frames` (`tracking/_elastic_sync.py`) | A restart row has no player, so it gets no frame there. Its time only ends the window of the `out` event before it |

- **The eight other converters get no column.** Each of their times is an event of the provider or lies between two of them. A table with no column has measured times only, and `measured_times` says so.
- **Atomic actions.** `convert_to_atomic` keeps only its own columns, so it carries `time_source` where the input has it. A row that it makes itself has the mark `derived`.
- **A load of the events alone** has no ball, so each of its restarts says `reception`. The same match then has two tables, and the mark shows the difference.

### 3.5 Whole microseconds

Each comparison of two times reads whole microseconds (`whole_micros` in `_missing.py`), and the switch `match_clock` of the bridge goes. 18 functions in 12 modules, 111 lines in, 97 out.

**The form of the stored frames gets a new name.** The times of SkillCorner frames change in their last bits: by at most 2.3e-13 s, on 7,291 of 18,607 shared rows of the fixture match. So `FRAMES_FORM` (`scripts/_loader_pining.py`) becomes `typed-2`. This is computed again because of it:

| | What happens |
|---|---|
| Each driver that loads frames through `pining_source` | Its stored results of the old form do not count as done. They are computed again at its next run |
| The stored frame trees (`tc3`, `xshot115`, `xshot17`, `xcross_probe`) and the local frame cache | A tree has one form. 3.10 makes the four again, and the cache needs a new folder |

No stored result is computed again in this cycle for this reason alone.

### 3.6 StatsBomb 360: the direction, the teams, the place, and the bridge

**The fault.** Events of one moment share one picture. The provider turned the picture for one of the events and gave it to the others too. The library takes each record as if it were turned for its own event.

**The rule, in words.** The actor of a record stands at the place of one event. That event owns the picture. Distances are in StatsBomb units (120 by 80 for the pitch).

1. The actor is within 2 units of the place of the record's own event: the record is as that event's team sees it. Near the centre spot both directions fit, and the record still counts as its own. That is 13 of 32,694 records on 11 matches. For 2 of them an event of the other team has a record at that moment.
2. Otherwise, look at the events of the same period and time that own their picture, in the order of the file. Take the first one whose picture has the same players (each within 0.5 units) and whose team is the other team. An event with a different picture does not count.
   - More than 90% of the players have the same mark: the marks are of that event's team.
   - Less than 10%: the marks are of the record's own team.
   - Between the two: the rule goes to the next event. On 11 matches this is 0 of 2,864 pairs of equal pictures.
3. Otherwise the direction is not known. The record has no positions and no marks, and it gives no frame. The whole record goes to `left_out` with the new reason `direction_not_known`. Nothing is guessed.

| 263 matches, no World Cup match | Records |
|---|---:|
| Its own picture | 765,537 |
| The other team's picture, with that team's marks | 25,857 |
| The other team's picture, with its own marks | 20,981 |
| Not known | 2,079 |

These are the counts of the build. The trial knew one record less: it stopped at the first picture that fits, and the build tries the next event of the moment when the marks are mixed. 299 of the 2,079 show another picture of their own team. The keepers agree with that reading on only 87.9%, so the rule does not use it. In the trial the other 1,781 were 1,696 ball receipts, 79 carries and 6 others.

**The check.** The rule reads no keeper mark. A keeper more than 20 m from the half line stands at the own end, so the keepers judge the rule. After it the mark agrees with the end for 99.4%, 99.3% and 99.3% of the keepers in the first three groups. The third group had 0.7% before. For the second group the keepers prove nothing: there the direction and the marks are both wrong today, so the keeper's mark agrees with the end before and after. Its proof is the picture itself. It is equal, player by player and mark by mark, to the record of the event that owns it.

**The actor.** In a record of another picture the actor is the player of the other event. The mark `actor` is then missing.

**A picture of one team.** A picture can show players of the away team only (73 of 50,357 pictures on 16 matches show one team). Three functions refused a frame that has only the direction `rtl`, because the old frames said `ltr` for each player. The shared check `validate_ltr_labels` now refuses it only when two teams carry it.

**The visible area** is turned with its record: the players lie inside the area as given in 23,150 of 24,118 turned records, and in 20 after a turn.

- **One stated direction.** The table `visible_area` of the loader stays as it is today: one area for each action, with the acting team to the right. The visibility companions (`tracking/_fov_registry.py`, `restdefense/_fov.py`) and the keeper decision (`gk_decision/_reconstruct.py`) read it that way.
- **One reader compares it with places in the frame:** `_classify_one` in `territorial_defense/_engine.py`. It turns the area to the direction of the frame first. Without that step the defense of each team that attacks to the left is judged at the wrong end, with no error.

**The fidelity.** `parse_metadata` in `scripts/_sb_raw.py` reads `xy_fidelity_version` and `shot_fidelity_version` at the top of the match file. In each of the 263 files they stand one level lower, in `metadata`, with the value 2. The loader then takes 1 for both.

| | What moves with the repair |
|---|---|
| Events that are not shots, and the 360 players | 0.39 m in x and 0.38 m in y. Both move by the same step, so their distances hold |
| Shots | x by the same step. y stays for a shot with a height, because its correction is fixed |
| A file with no value at either level | Nothing. It stays 1 |

It moves each stored StatsBomb result of that loader by this step. It is one function, and the fit reads these places. Section 5 has the second repair of the fidelity.

**The sites:**

- `picture_teams(records, events)` in `providers/statsbomb/parse.py` holds the rule. The typed reader uses it. 72 lines in, 15 out, with a column `direction_team_id` in `three_sixty_frames_statsbomb`.
- `to_frames(tables)` reads StatsBomb: one frame for each event with a record, and the `sequence` of the event as `frame_id`. 52 lines in, 1 out. Both teams get their own direction (today one direction for both). On 12 matches each player of each action that has a frame stands where the released build puts that player, after the turn (largest difference 3.8e-06 m). That compare uses the fidelity that the loader takes today.
- **An action finds its frame by the event.** The frames carry `original_event_id` and `is_actor`. `link_actions_to_frames` joins by that id where both tables have it: an action gets the frame of its own event, or none. So each `add_*` gets the right frame with no new argument. Where the frames are such pictures and the actions have no column `original_event_id`, the linker refuses them by name: the nearest frame in time can be the picture of another event. On the match 3788741, 1,922 links go to the own event and 0 to another.
- **The area for each action** is `silly_kicks.bridge.to_visible_area(tables, actions)`. It lies beside `to_frames`, because it reads the same tables and the same cell centres.
- `scripts/_loader_pining.py` calls both, and needs the match file of each StatsBomb match. The two readers that took the action id as the frame id take the links: `territorial_defense` and the bridge of the actor in `keeper_identity.py`.
- **The frame convention.** `compute_territorial_defense` and `ReconstructedOptionSet` take `match_ltr` as their default. The two scripts that validate them follow.
- **Frames of the old form.** `snapshot_to_tracking_frames` stays public, for users with their own snapshots. Its frames give both teams one direction. With `match_ltr` such a table can give one goal map for the match, which is wrong for one team. So both functions refuse a table whose directions do not fit the argument, with a `ValueError` that names the right one. `silly_kicks/_frame_convention.py` (45 lines) holds the test, and `corners/_encode.py` reads it there.
- **`shape_snapshots` goes** (owner). It has the same fault, and nothing in the library or the scripts calls it. With it go `JoinReport`, `ACTING_TEAM_ID` and `OPPONENT_TEAM_ID`. Each check of its tests that the new reader needs moves to the tests of the bridge. A user who calls it takes `read_statsbomb_match`, `to_frames` and `to_visible_area`, and needs the match file, the events file and the lineups file beside the 360 file.
- **`polygon_to_spadl` goes too** (owner). Nothing calls it after that. `to_visible_area` keeps the fact that its text held: an area takes the same step to the centre of the cell as the players, and it is not clipped. A test puts a player on the edge of an area.

**Counted on the build, 263 matches outside the World Cup:** 461,952 actions have the frame of their own event, and none has another. Of the areas 367,382 hold each player as given. Another 91,139 hold more of their players as given than after a turn, 1,317 as many, and 839 fewer. Over all records, with those of no action, 1,365 hold fewer as given than after a turn. 1,314 of them are of their own picture, so no turn explains them. 290,927 of 292,658 keepers more than 20 m from the halfway line stand at their own end.

**What read the wrong records:**

| | Effect |
|---|---|
| Receiver model (30 matches, 7,230 passes) | Passes only. 38 of 220,327 pass records are of another picture |
| The two corner models | The frames after the kick. They get the new fit here |
| Stored results that name 360 data: `gk_decision_construct_validity`, `territorial_defense_construct_validity`, `sb360_coverage`, `sb360_licensed_coverage`, `corner_routines` | `corner_routines` is made again here. The other four: see the next table |

**The records of another picture, by the type of the action**, on 196 of the 263 matches. The four stored results read almost none of them:

| Action | Records | Of another picture | Defending keeper in the record, before and after |
|---|---:|---:|---:|
| Shot | 4,738 | 0 | 91.3%, 91.3% |
| Cross | 3,206 | 0 | 71.6%, 71.6% |
| Goal kick | 976 | 0 | 2.9%, 2.9% |
| Keeper save | 1,088 | 0 | 0%, 0% |
| Pass | 155,732 | 6 | 14.2%, 14.2% |
| Tackle, interception, clearance | 18,783 | 23 | 4.3%, 4.3% |
| Records with no action | 269,656 | 39,697 | 15.1%, 17.7% |

- `gk_decision_construct_validity` reads goal kicks and passes. `territorial_defense_construct_validity` reads passes, tackles, interceptions and clearances. `sb360_coverage` and `sb360_licensed_coverage` read each type.
- **What happens to them** (owner). `territorial_defense_construct_validity` (321 matches) and `sb360_coverage` run again on their own matches after the code commit, and their files go into the last commit. `gk_decision_construct_validity` and `sb360_licensed_coverage` get a note in their folder.

**The two readers of 360 frames, counted on the build.** The released build with its old frames, against the new one, on 20 open matches outside the World Cup. The step of the fidelity is in each number.

| Value | Values before | After | Moved by more than 10% of the old spread | Rank correlation | Mean before | Mean after |
|---|---:|---:|---:|---:|---:|---:|
| Keeper decision, `decision_value` | 474 | 470 | 6 of 470 | 0.999 | 0.1220 | 0.1208 |
| Keeper decision, `decision_pct` | 474 | 470 | 6 moved at all | 0.997 | 0.5524 | 0.5502 |
| Territorial defense, `a_threat_suppressed` | 401 | 404 | 32 | 0.942 | 0.0260 | 0.0284 |
| Territorial defense, `b_threat_suppressed` | 215 | 224 | 81 of 211 | 0.864 | 2.3486 | 2.7955 |

- **The cause in the territorial defense** is the step of the fidelity, not the turned records. It was looked for on 16 of the 20 matches. There the mean of the second arm goes from 1.7633 to 2.3413. The new build with the old places gives 1.7637, with a rank correlation of 1.000. So a step of 0.39 m moves that arm by a third.
- The first arm scores more frames, because the seen area now has the right direction (3.53 to 3.86 for each defender on the 16).
- Two of the 20 matches have no xT fit in either build, so the lines of the territorial defense hold 18 matches.

### 3.7 The corner window

| Provider | Start | End |
|---|---|---|
| DFL | The kick from the ball, at most 5 s from the event (50 of 57 corners). Otherwise the event | The first contact that is not the kicker's |
| Gradient Sports | The event, with its coded time | The first contact that is not the kicker's |
| SkillCorner | The kick (3.2, 3.3). With no seen kick there is no window | The fixed cap of 2 s. The first contact cannot be measured there, so a corner has no winner |
| StatsBomb 360 | The picture of the kick. With none, the corner has no window | Of the frames after the kick, the one nearest to the cap of 2 s, if it is at most 1 s from it. With none, there is no second frame |

- **Gradient Sports keeps the coded time** (owner, 2026-12-16). This changes the earlier choice, which gave it the kick from the ball. The ball shows the kick on 31 of 87 corners in the sample and on 40 of 100 on ten other matches. On 54 of these 71 it agrees with the coded time within 0.5 s. On the other 17 it is further off, by 4 s at worst.
- **The limit of 3 m from the flag goes.** The `TODO.md` row asked for it beside the rule of the kicker. On 144 corners of DFL and Gradient Sports, 48 contacts lie within 3 m of the flag, and all are the kicker's. So the limit changes no first contact.
- **A ball with no position.** The search for the first contact runs from the kick to 6 s, as today. A contact before the first frame with no ball position is known, and it stays. With such a frame between the kick and the contact, the first contact is not known: the window takes the cap and has no winner. Of 28 such windows on Gradient Sports, the contact comes after the gap on 15 and before it on 7, and 6 have none.
- **The kicker:** `identify_corners` gives a new column, `kicker_player_id`, from the row of the corner. It is missing on SkillCorner.
- **The outcome window of DFL stays on the event.** `t_outcome` is the event time plus 6 s, also where the window starts at the kick from the ball. So the shots of a corner are counted as today.
- **A StatsBomb frame is never read two times.** The kick frame cannot be its own second frame. Of 1,414 corners with a kick frame on the 263 matches, 81 have no later frame and 36 have one more than 1 s from the cap. The other 1,297 keep a second frame. The encoder and the fit read the same rule, because `add_corner_windows` sets the time of the second frame.

**The run vectors, counted on the build** (47 matches, the released build against the new one, the same model):

| Provider | Corners | With a vector before | After | Of the corners with both, moved |
|---|---:|---:|---:|---:|
| DFL | 57 | 53 | 53 | 48 of 53 |
| Gradient Sports | 87 | 62 | 62 | 14 of 62 |
| SkillCorner | 275 | 113 | 195 | 56 of 112 |

- Each of the 118 SkillCorner kicks of 4.158.0 stays at its time. 83 of the 195 vectors belong to a kick that the new rules find. One vector is lost: that corner is now `corner_short`, and a short corner has no run vector.
- The vectors that move on SkillCorner move by their end alone, because the window now has the fixed cap. On DFL the start moves on 50 corners and the end on 48.
- On Gradient Sports 37 of 87 corners have an unknown first contact, and the corners with a winner go from 69 to 50. On DFL they go from 57 to 56.

**A user loses** `winner_team_id` and `winner_player_id` on SkillCorner corners. The best rule had them right on 56 corners and wrong on 55.

### 3.8 StatsBomb corners give places and no runs

A StatsBomb record names no player, so a run from the kick to the second frame needs a pairing. The owner asked for a search for a better method, and then for one final test of it. On 2026-12-16 the owner decided: no runs from StatsBomb.

**The final test** ran one time, on 73 corners of 32 development matches of the World Cup, with 270 true pairs. Its limit was that the run vector keeps 90%. "Kept" is one minus the squared error of the run vectors, divided by their squared distance to the mean corner.

| | Run vector keeps | True pairs found |
|---|---:|---:|
| The method, each pair by its chance | **84.4%** (79.3 to 88.3) | 76.3% (69.8 to 83.0) |
| The nearest player | 80.6% (71.4 to 87.8) | 75.6% (69.0 to 81.8) |
| The true pairs, with the error of the places alone | 95.5% (93.3 to 96.9) | |

The limit is not met. The gain over the nearest player is 3.8 points (-1.2 to 10.0), so it is not certain. The true pairs keep 95.5%, so the missing part comes from the pairing.

**The shipped routines learned from corners with no run.** The fit of October has 701 StatsBomb corners, 96 of them of the World Cup. The stored rows of the other 605 outside the World Cup hold 4,392 players, and none of them moves: the old build read one picture two times. On DFL each of the 53 stored corners has a movement. The new fit learns from the tracked corners only, and the CHANGELOG names the fault.

**The form:**

- A StatsBomb corner has no run vector. The numbers of the players count the rows of the match, so no player is in two frames.
- Its places still feed the fit of the zones. `RunZoneModel.fit` learns the start zones and the end zones from places alone and reads no pair.
- The routines learn from DFL and SkillCorner only, because a routine needs the runs.
- `scripts/build_corner_routines.py` writes the places and the runs apart, so its stored form gets a new version. No line count.
- `docs/context/corners.md` says in two sentences why a StatsBomb corner has no run vector, with the number of the final test.

### 3.9 The detection flag of Gradient Sports

The provider says for each position if it is seen or estimated. Since 4.158.0 the frames hold that flag, but the library still lists Gradient Sports as a provider that sees each player. The two lists in `tracking/_provider_visibility.py:25` and `:30` change. On 64 matches 10.0% of the keeper positions and 40.1% of the outfield positions are seen.

**A row with no flag and no position is a player whom nobody saw.** Its value is missing, and nothing raises. If no row with a position has a flag, the call still raises, because there the flag was lost. That is today's rule for SkillCorner: one row with no flag among rows that have one counts as not seen.

- Why this is needed: on match 10506 the 118,466 keeper rows of periods 3 and 4 have no flag and no position. With the two lists alone, `add_gk_influence` raises a `ValueError` for the whole match.
- The rule stands in one place. `detected_mask` takes an optional `x`, and the refusal then looks only at rows that have a position. Three callers give it: the keeper verdict, `tracking/utils.py:1768` and `coordination/_signals.py:857`.
- Trial: 16 lines in, 7 out, with the two lists. On 10506 `add_gk_influence` runs again. Periods 1 and 2 have a value on 23 of 120 actions, where all positions together give 116. With each flag taken away it still refuses. The text of the refusal names the reader of each provider, where today it names only the one of SkillCorner. That change is not in the trial, so it is not in the 16 lines.

**Only the keeper features and the player series of coordination leave out a position that is not seen.** Pitch control, the defensive line, the team shape, the team signals of coordination and the other readers of outfield positions still read the 59.9% of them that are estimated. SkillCorner is the same today.

The rule for the readers below: no row goes out in silence. Each one does one of these things with a position that is not seen.

| Reader | What it does |
|---|---|
| Keeper features at an action (`tracking/features.py:3549`, `:3819`, `:4043`, `tracking/utils.py:1781`) | The value is missing, the row stays |
| Rest defense (`restdefense/_danger.py:78`, `_structure.py:85`, `:94`) | The value is missing, the row stays |
| Place of a goal kick (`tracking/_gk_geometry.py:150`) | The rule point, with its source named |
| Coordination (`coordination/_signals.py:844`) | The series of each player leaves out the positions that are not seen. The team signals still use each position, and report the share that is seen |
| Keeper value and keeper decision (`gkdv/_engine.py:330`, `gk_decision/_reconstruct.py:209`) | The case goes out and is counted, as on SkillCorner today |
| The fit of the ghost goalkeeper (`train_ghost_gk.py:489`) | The row leaves the fit: an estimated place is no label |
| The fit of the ghost outfield (`tracking/_ghost_outfield.py`) | Nothing today: it learns from estimated places. See below |

- **What a user loses:** a keeper value on each Gradient Sports frame where the keeper is not seen. At shots the keeper is seen in 86.2%. The player series of coordination lose about six in ten outfield positions, and the team signals lose none. The CHANGELOG says this.
- **The fit of the ghost goalkeeper** keeps 1,539 of 8,844 rows on one match and 832 of 7,751 on another. The 64 matches stay.
- **The labels of the ghost outfield are seen players only** (owner, 2026-12-16). The trainer has no switch for it. The goalkeeper fit drops estimated labels, and the outfield fit keeps them, on SkillCorner too. One match gives these label rows at one frame a second, for both teams:

| Match | Label rows | Rows of a player who is seen | All label rows with a seen ball |
|---|---:|---:|---:|
| SkillCorner 1021404 | 25,436 | 15,791 (62.1%) | 86.8% |
| SkillCorner 1036527 | 26,656 | 14,540 (54.5%) | 86.2% |
| Gradient Sports 3828 | 19,496 | 11,225 (57.6%) | 66.4% |
| Gradient Sports 3830 | 19,652 | 9,857 (50.2%) | 74.5% |
| DFL, 2 matches | 36,640 | all | all |

  - **The labels:** 5 lines in, 1 out, in one file, `tracking/_ghost_outfield.py`. The back line and the rank of each player in it stay as they are. Only the row of a player who is not seen leaves the fit. One test with three cases builds frames with no flag and needs one.
  - **The serve does not read the flag.** The same function serves the model. It knows the serve by `with_incomplete=True`, so one condition keeps the refusal in the fit alone, with no more lines. A served model takes estimated places as inputs, so the flag changes none of its values, and a refusal there would take a value from a user for no gain. A test serves frames that lost their flag and gets the values of the same frames with the flag.
  - **The inputs stay** (the ball, the opponents): the model meets the same estimated places when it serves.
  - **The check of 3.10** compares the old and the new model on the same seen labels.
- **The tests:** of 53 test files, 4 hold the 7 tests that state the old list. Nine of the 53 files hold only slow tests, and the CI runs those.
- **The height of the ball says `estimated`** (owner, 2026-12-16). ADR-125 gives one source for a match, and Gradient Sports says `measured`. Of its ball rows 41.6% are seen, 26.0% are estimated and 32.4% have no ball. A ball above 1.5 m is 0.13% of the seen rows and 46% of the estimated rows. Of 2,505 contacts in the air 2 have a seen ball. So each Gradient Sports row says `estimated` (`ingest/gradientsports/_map.py:315`, and the words of ADR-125). One reader follows: `tracking/_ball_contact.py:429`. Its answer to "was this touch in the air" is then missing.

### 3.10 The new fits

**Why 13.** Draft 1 left 11 of them open. The owner chose the new fit for all 11 (2026-12-16). Their stored training actions are of 2026-10-18. On the ten public matches these hold 841 crosses, where the library gives 144 since the one cross definition (ADR-133). This cycle changes their input again.

| Models in the library | Data | What changes in their input |
|---|---|---|
| Corner run zones, corner routines (2) | Loaded by the driver | 3.2, 3.3, 3.6, 3.7, 3.8 |
| Ghost goalkeeper (4) | `tc3`, 179 matches | The set-piece phase on 5.3% of the SkillCorner seconds, the score on 6.2%; the detection flag (3.9) |
| Ghost outfield (2) | `tc3` | The same phase and score. Its labels held estimated places, on SkillCorner and on Gradient Sports. The new labels are seen players only (3.9) |
| xShot (2) | `xshot17` | Ten public matches: 254 shots become 259 |
| xCross (2) | `xshot17`, and `xcross_probe` for its probe | Ten public matches: 144 crosses become 141 |
| Keeper retention, `skillcorner` (1) | The staged actions and frames | 286 goal kicks become 442 on the 30 matches. The team keeps 58% of the old ones and 45% of the new ones |

**Also fit, for the Hub only:** the ghost goalkeeper `full`, and the extended xShot and xCross on `xshot115`. Each upload is its own gate of the owner.

**The source of the retention model.** `scripts/train_gk_retention.py` takes its rows from the library's own actions and frames: 55 lines in, 33 out, in a script. `databricks_blocked` goes for this trainer. A restart row has no player, so the pressure on the taker of a goal kick is missing there. The 55 lines hold no scorer for the check below: the trainer says `scorer=None`. It gets one, as xCross has it. **As built:** the source, the scorer and the rows of its check are in the first commit. The trainer reads the stored actions and frames of a data set, one unit for each match. A test runs it on a made data set.

**The data sets.** The frames and the actions are made again with the bridge, in one generation.

| Data set | Matches today | Matches in the new one | Size today |
|---|---|---|---:|
| `tc3` | 179: 108 SkillCorner, 64 Gradient Sports, 7 DFL | The same | 15.70 GB |
| `xshot115` | 115: 108 SkillCorner, 7 DFL | The same | 4.75 GB |
| `xshot17` | 17: 10 SkillCorner, 7 DFL | The same | 1.27 GB |
| `xcross_probe` | 10502 and 10503 | The same | not measured |

- The writer needs no new line. Several processes write separate matches into one generation through a small script outside the repository. One last pass then checks the whole. The evidence file names that script with its hash.
- One match takes about 16 s on SkillCorner, 60 s on DFL and 82 s on Gradient Sports. That is about 2 hours for the 179 in one process. Eight processes fit in the memory (5.7 GB for the largest match).
- The writing runs on the maintainer's machine, because no token for the raw data goes to the job service. Each upload is its own gate.

**The lists of matches.** Each fit reads the matches that the fit of October read (owner). No match is left out for its date.

| Corner fit | Matches |
|---|---:|
| SkillCorner | 895 |
| StatsBomb 360 | 327 |
| DFL | 7 |

- Each fit takes its list as an input file with a hash. The driver refuses a match that is not in its list.
  - *The trainers* read the list of their data set in `scripts/hf_jobs/datasets.lock.json`: the number of matches, one sha256 of the whole list, the generation and the revision. They refuse another list.
  - *The two corner drivers* read `--match-ids-json` and write its sha256 into `metrics.json`. A provider that the list does not name stops the run. Until now it gave each match of the manifest.
- The cross-validation, `scripts/validate_corners.py` and the check of each new model read the same lists.
- The fit of October had left out 14 more SkillCorner matches, because their ball leaves the pitch too often. They stay out.
- **`sb360` is not written again.** Only the receiver model learned from it, and that model gets no new fit here.

**The order.** Three commits: the code; the goals with the record of the training data and the job settings; the weights. The fits start after the second commit and read its clean state. The weights go into the last commit and name the commit of their fit. The two corner models were fitted on the first commit, and the second changes no row of their corner table.

**The check of each new model** is fixed here, before any fit:

| Models | The new model against the shipped one, on the same rows with the new labels | Limit |
|---|---|---|
| Ghost goalkeeper | Mean distance error | at most 0.05 m worse |
| Ghost outfield | Mean error | at most 0.10 m worse |
| xShot, xCross | Area under the precision-recall curve | at most 0.01 worse |
| Keeper retention | Calibration error | at most 0.01 worse |
| Corner run zones | Mean log-likelihood of the places of the matches that the new fit leaves out, in five parts by match | not lower, see below |
| Corner routines | No fair number: the terms of a routine change with the zones | The result of `scripts/validate_corners.py` stands beside the stored one, and the owner decides |

- The limits of the first four lines are the ones that each trainer already declares (`delta`). They are not new.
- For these four the rows lie in the training data of both models, so the check finds a broken model and proves no skill. The proof of skill is the cross-validation of each trainer. xShot and xCross also pass their gate of ADR-131 and ADR-132.
- **The line of the run zones favours the shipped model.** It learned in October from many of the matches that the new fit leaves out. So a sound new model can be lower by a little. The new model alone, on the same parts, stands beside it.
- **The ghost outfield:** if estimated places are no labels (3.9), the check compares the old and the new model on the same seen labels.
- A model that fails does not replace the shipped one. It goes to the owner with its number and its reason.

## 4. The list of the bundled models

13 bundled models learned from SkillCorner data, not 14. `TODO.md` is corrected. The fourteenth folder, the default keeper retention model, learned from Gradient Sports only, and this cycle does not fit it.

## 5. The fidelity of each place

`_infer_xy_fidelity_versions` in `spadl/statsbomb.py` returns the shot value first, and its caller reads the other value first. The two are equal when all places of a match have decimals, or none. They differ only in a match with whole numbers for its events and decimals for its shots. On 3,897 open matches outside the World Cup this is 0 matches, so no stored value is wrong. This count read each open match, also those of 2025-07-02 or later. It is not a test of a rule.

**The converter gave each place the correction of the shots**, also the places of the other events. So the two names alone change no place. The build repairs both: three lines, with a test for an inferred and for a stated pair.

- **Who is touched:** a caller whose two versions differ. The places of the events that are no shots move by half a cell there (0.39 m in x).
- **A file that states nothing:** `parse_metadata` gives no version, and the converter reads it from the places. Of the 3,897 matches 3,654 state 2 for both, 197 state nothing, and 46 state 2 for the shots only. All 46 have decimals in their other events, so a version of 1 would be wrong there.
- **The frames of the bridge take whole cells where the file states nothing.** All 263 matches with 360 records state 2.

The supervisor ruled both into this cycle.

## 6. The order, and what proves each step

| Step | Content | Proof |
|---|---|---|
| 1 | 3.1, the move | Each action equal on the 30 matches |
| 2 | 3.5, whole microseconds | Links equal on the 47 matches, but for SkillCorner edges that the rule names |
| 3 | 3.2, 3.3, 3.4, the restart rows and their time | Each changed row has its rule and its count. The limits below |
| 4 | 3.6 and 5, StatsBomb | Places equal after the turn and the step of the fidelity. Each feature column equal for records of their own picture, but for that step |
| 5 | 3.7, 3.8, the window and the places | Each moved vector has its rule |
| 6 | 3.9, the detection flag | Each value that goes missing belongs to a position that is not seen |
| 7 | 3.10, the data sets and the fits, then `scripts/validate_corners.py` | The limits of 3.10, and the evidence file |

**The matches:**

- **Counts run on the standing sample:** 30 SkillCorner, 7 DFL and 10 Gradient Sports matches.
- **The counts on StatsBomb read 263 matches** with 360 records, outside the World Cup.
- **The rules of the ball are judged on the 32 Gradient Sports matches** of the development part of the World Cup split that are not in the sample.
- **The second stop has 25 judging matches.** Seven of the 32 were in the control of the kick rule for 4.158.0, and two of the three known failures are in them. Their result stands beside the 25 and decides nothing.
- **The touchline rule is not new to these matches.** It was measured on 62 of the 64 World Cup matches, so at least 30 of the 32 are among them.

**The limits, fixed now, against the coded time of Gradient Sports:**

| Rule | Share within 1 s | Wrong by more than 5 s | Least number found |
|---|---:|---:|---|
| Throw-in, the touchline | at least 80% | at most 1% | 20% of the throw-ins |
| Free kick | at least 80% | at most 1% | 50 |
| Goal kick | at least 80% | at most 1% | 50 |
| Penalty | at least 80% | at most 1% | 10 |

**Which ball frames the rules read.** SkillCorner shows the rules the seen ball only, and its track has holes. So each kind gets three lines, and only the first one decides:

1. **The holes.** All ball rows of Gradient Sports, thinned to the 10 frames a second of SkillCorner, with the holes of real SkillCorner restarts of the same kind laid over them.
2. All ball rows, as the older measures read them.
3. The seen ball alone.

- **Where the holes come from:** the 120 SkillCorner matches of 2024/25 that the search for a pairing used. Each restart of the kind that has a first possession of its own gives a hole, also one where the rule finds nothing. With the found ones alone the judgement would be too kind. A restart with no first possession of its own (`order_only`) has no first touch, and the rules give it no time.
- **How they are laid:** each Gradient Sports restart gets 40 holes, drawn with a fixed seed. Both tracks count their time back from the first touch.
- **How the shares count:** the limits ask how many of the found times are right. So a share is the right draws of all restarts, divided by the draws of all restarts that give a time. One lucky draw of a restart does not count like 40. The same share with one weight for each restart stands beside it and decides nothing. The number found is the sum over the restarts of the share of draws that give a time. Each interval draws whole matches.
- **What this line cannot show.** The places of the estimated ball are the provider's own fill. The clock is independent, but the track is not a SkillCorner track. The place of a Gradient Sports restart is coded, where SkillCorner has the end of the possession before. The "first touch" is the next event of a player, so it can be later than the touch.

Fifty found kicks give a share of 80% an interval of about 11 points to each side.

- **Penalties will probably keep the mark `reception`.** The 32 matches hold about 12 of them, so ten found ones are hardly in reach. That says nothing about the rule.
- **The second stop, on the 25 matches, all ball rows.** No kick that was within 0.5 s gets worse than 0.5 s or loses its time. At least half of the kicks with a second stop come within 0.5 s. A wrong kick that only loses its time does not count as repaired. The line with the holes stands beside it. If the 25 matches hold no second stop, the rule has no proof on new matches. It then goes to the owner before it is built.
- **The flight, on the 32 matches.** The holes of real SkillCorner corners lie over the ball, 40 for each corner. The compared corners are the ones where both methods give a time: the kick rule with no hole, and the flight in at least one draw in which the kick rule finds nothing. A corner counts by its draws with a flight, and the kick rule gets the same weight on that corner.
  - The coded time is the clock, and it is no perfect clock: the kick rule differs from it by more than 0.5 s on 17 of 71 corners. So the flight is judged beside the kick rule on the same corners.
  - Its share over 0.5 s is at most 10 points higher, and its median error is at most 0.15 s higher. Its own share over 0.5 s stands beside the difference.
  - At least 50 corners must be compared.
- **One look at real SkillCorner data, with no limit and no choice from it:** the time from the found release to the first touch, as median, 10% and 90% point, on the 120 matches. The same time on Gradient Sports, from the coded release, stands beside it. If a rule finds the true moment, the two look alike.
- **For each rule** the result also names the number of SkillCorner rows that it changes on the 30 matches.
- **One run.** The rules stand in the script as they are here. One reviewer reads it, and its hash goes into the study's ledger before it starts. A rule that fails goes to the owner with its number and is not built.

**The results.** One run, on 2026-12-16 from 23:17Z to 23:25Z. `result.txt` has the sha256 `de351042132a8c17d220007842c4ca83cd281db2c9de40e10812f6f674e1134d`. No second run reads these 32 matches with other rules.

| Rule | Right within 1 s (interval) | Wrong by more than 5 s | Found | Verdict |
|---|---:|---:|---:|---|
| Free kick | 84.6% (79.9 to 88.4) | 0.3% | 182 of 914 | Passes |
| Throw-in, the touchline | 80.7% (74.5 to 86.7) | 0.3% | 143 of 1,277 (11%) | Meets both limits on accuracy. Misses the limit on the number, 20% found, which stood before the run. The owner chose to build it |
| Goal kick | 69.4% (54.9 to 82.6) | 1.0% | 21 of 486 | Fails |
| Penalty | 80% (30 to 100) | 0% | 2 of 21 | Fails: too few found |

- **The flight passes.** 105 corners compared: over 0.5 s on 12.4% (7.8 to 17.1) against 24.2% for the kick rule. The median errors are 0.21 s and 0.20 s.
- **The second stop fails both limits.** The 25 matches hold 10 such corners. One was right before and 2 are right now, where the limit is 5, and 3 lose their time. One kick that was right before gets worse. The 7 control matches hold 9: none right before, 5 now.
- **Two facts on real SkillCorner data stay open**, because no clock exists there:
  1. The free kick. From the found release to the first touch the median is 1.7 s on SkillCorner, and 2.67 s from the coded release on Gradient Sports. The rule can be late there, or it finds more of the short kicks.
  2. The throw-in. The rule finds 26% of the throw-ins on SkillCorner (264 of 1,011 on the 30 matches, 982 of 3,781 on the 120) and 11% in the test. So the test is stricter in the number found than the real track, and it does not say why.

**The evidence file** is one JSON file with sums only: no value of a single corner, no result for a single match.

## 7. The tests that fail first

1. A 360 record whose actor stands at the other event's place: the direction, the marks, the actor and the area, for both kinds of marks. A record that fits no event. A record with another picture of its own team, which is not known.
2. A restart whose first possession is the other team's: today no row.
3. A penalty, a corner at the end of a period, and two restarts with no possession between them.
4. A corner whose possession before ended on the other side: the row and the table have the side of the ball, for a rest and for a flight.
5. A corner with the mark `reception`: an x and no y in the row, and no kick, no side, no window and no vector in the table.
6. A row with the mark `reception`: one case for each reader in the first table of 3.4. The same table with no column gives a link.
7. No dribble ends at a restart row, and no dribble has a missing player for that reason. The same after `convert_to_atomic`. The same for a table of another provider.
8. A possession with no period through `to_actions`.
9. A typed read with no tracking file: equal event tables.
10. A corner with a lost kick and a visible flight, and one with a flight that the error limit refuses.
11. A free kick by its place, and one whose first touch comes later than 5 s. The same for a throw-in and the touchline.
12. The kicker's own touch is not the first contact. A contact before the first gap of the ball stays, and one after it does not.
13. Both teams of a StatsBomb frame have their own direction. An action with no 360 record links to none.
14. A StatsBomb corner whose nearest frame to the cap is the kick frame: no second frame. A corner with frames at 1.1 s and at 2.0 s: the second one counts.
15. A defender of the away team inside the seen area: `scored`.
16. Frames of the old form with `match_ltr`, and new frames with `per_action_ltr`: both refused by name.
17. A match file with the fidelity in `metadata`, and one with none.
18. A Gradient Sports keeper that is not seen: each row of the table in 3.9. A keeper with no flag and no position: the value is missing. A call in which no row with a position has a flag: refused, with the reader of the provider in the text.
19. `action_id` stays in time order with a measured action just before the restart: one case for the rest and one for the flight. `convert_to_atomic` runs on each.
20. A StatsBomb match with whole numbers for its events and decimals for its shots: each place gets its own correction.
21. An action with no time, in each function that takes actions. The list comes from the code (`tests/id_gate`). A function that gives the caller's rows back keeps their order, and each other row is as in the table without that action.

The guards of the repository for ids, missing values, mirror, purity and liveness run by path at the end. One full CI run on a throwaway branch comes before the first gate.

## 8. The size

| Part | In | Out |
|---|---:|---:|
| 3.1 Adapter | 28 | 0 |
| 3.1 Read with no tracking file | 6 | 4 |
| 3.2 Restart rows | 448 | 34 |
| 3.3 Flight | 42 | 1 |
| 3.4 Time mark | 38 | 15 |
| 3.5 Whole microseconds | 111 | 97 |
| 3.6 The 360 rule | 72 | 15 |
| 3.6 StatsBomb frames | 52 | 1 |
| 3.6 `shape_snapshots` | 0 | 161 |
| 3.7 Window | 58 | 5 |
| 3.9 Detection flag, with the rows that nobody saw | 16 | 7 |
| 3.9 Labels of the ghost outfield | 5 | 1 |
| 5 The fidelity | 3 | 3 |
| **Together** | **879** | **344** |

**As built, before the new fits:** the library has 1,309 lines in and 851 out, in 57 files. The scripts have 324 in and 369 out, in 17 files. 97 and 41 of them are the retention trainer, and its made test data and the list of the corner drivers are the next part. The parts in the next paragraph make the difference to the trials.

**Not counted, because no trial exists:** the event with no period, the corner table from the rows, the second corner rule that leaves the 448 lines, the other readers of the time, the dribbles, the atomic column, the links of the StatsBomb readers, the check of the frame convention, the area for each action, the fidelity, the gap rule, the StatsBomb second frame, the places for the zones, the tests and the documents. The build counts them. The supervisor hears it when the library lines pass 1,300 in.

**Removed or changed for a user:**

- `identify_corners(events=..., frames=...)`, `short_corner_max_m`, and `gi=` on a table with `time_source`
- `shape_snapshots`, `JoinReport`, `ACTING_TEAM_ID`, `OPPONENT_TEAM_ID` and `polygon_to_spadl`
- no dribble before a restart, in each table that a converter or `convert_to_atomic` makes
- the default of `frame_convention` in two functions, and the refusal of frames that do not fit it
- the `winner_*` values on SkillCorner corners
- the types of SkillCorner restarts and receptions, and 2,462 new rows with no player on the 30 matches. 100 of them have no time, 44 throw-ins and 35 free kicks have no place, and 70 corners have an x and no y
- the run vector of each StatsBomb corner is missing
- the frame ids of StatsBomb frames, and each StatsBomb place by the step of the fidelity
- keeper values on Gradient Sports frames where the keeper is not seen, and the player series of coordination where the player is not seen
- 13 models

## 9. Documents

- ADR-146, and its lines in ADR-069, ADR-141 and ADR-145. ADR-125, if the height of the ball changes.
- `docs/context/providers.md`, `corners.md`, `ingest.md`, `tracking-features.md` and `trained-models.md`. `AGENTS.md` where it names `shape_snapshots`.
- `NOTICE` for the flight method, if its source needs it. The model cards of the 13 models.
- `CHANGELOG.md` and the version at the first gate.
- `TODO.md`: three rows go. They are "SkillCorner restarts", "Compare times in whole microseconds", and the part of "The stored frame datasets hold the frames of 4.157.0" that this cycle does. The number 14 becomes 13. The first row gives the 84% of the touchline rule and does not say that it reads the estimated ball too. The right numbers (3.2) go into ADR-146.

## 10. What the owner decided

| Date | Section | Decision |
|---|---|---|
| 2026-12-16 | 2 | Both halves in one cycle. Two commits: the code, then the weights |
| 2026-12-16 | 3.8 | No run vector for a StatsBomb corner. Its places still feed the zone model |
| 2026-12-16 | 4 | A new fit for the 11 other models, one upload of training data, and a check of each new model |
| 2026-12-16 | 3.7 | Gradient Sports keeps its coded time for a corner |
| 2026-12-16 | 3.9 | The height of the Gradient Sports ball says `estimated`, and the labels of the ghost outfield are seen players only. Both in this cycle |
| 2026-12-17 | 3.2 | The touchline rule of the throw-in is built. It met both limits on accuracy and missed the one on the number |
| 2026-12-17 | 3.6 | `shape_snapshots` goes |
| 2026-12-17 | 3.2 | No dribble leads to a restart, in one shared rule for each provider |
| 2026-12-17 | 3.6 | `polygon_to_spadl` goes |
| 2026-12-17 | 3.10 | Library work uses every match: each fit, each count and each stored result. Two stored 360 results run again, and two get a note. This replaces a limit of 2026-12-16 |
| 2026-12-17 | 3.2 | The goal kick, the penalty and the second stop of a corner are not built and get no row in `TODO.md`. ADR-146 keeps the rules and their results |
| 2026-12-17 | 2 | Three small items join the first commit: the receiver count of the cover shadows, the unused function `load_retention_cohort`, and the repair of seven old end-to-end tests |
| 2026-12-17 | 2, 3.10 | Three commits, not two. A small one between the code and the weights records the training data and the job settings |
| 2026-12-17 | 2 | All SkillCorner goals are in the actions before the new fits. So the second commit also holds library code |
| 2026-12-17 | 2 | The match file names the own goals and the scorers. Both go into the second commit |
