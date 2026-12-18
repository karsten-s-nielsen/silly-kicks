# The bridge, cycle 1: tracking frames from the typed tables — design

Status: r5, 2026-12-16, for review. Base: `main` at `b2d1c658` (silly-kicks 4.157.0). Branch: `refactor/bridge-frames`,
one branch off `main`. Nothing is built. This file sets no release number.

**What r5 changes.** The owner's cut stands: each truth change stays in this cycle, with each calculation edit that it needs (section 2). There are fourteen edits, as in r4.

- Edit 13 had a fault: a period whose frames all hold nothing stopped `possession_windows_from_actions` with a `KeyError`. Both functions that ask for the tracked periods now have one rule, and step 5h has the case (section 6).
- The token of the three drivers that read a stored frame tree names the tree by its content (section 5). r4 had this gap in the `TODO.md` text. It is closed in this cycle now.
- The count of edit 14 is made with the edit in place. It is the same: 139 actions. The text names the second case in which the 0 is true (section 6).
- Part (f) of edit 9 needs edit 14, and the text says so (sections 6 and 11).
- Lists that did not follow r4: the table of the edits (section 6), the research folders (section 10, point 8), the id gate (section 11), and the evidence files (section 13).

## 1. Intent

The typed tables of ADR-142 hold each provider's match in one format. No calculation reads them. The research loader
(`scripts/_loader_pining.py`) still reads the raw files a second time, with one build function for each provider. Each
build function sets the direction, the units, the ids and the flags in its own way.

This cycle adds one reader: from the typed tables to the 20 frame columns that the calculations take. The loader uses
it for the three tracking providers. Each rule then stands in one place, and the three old converters go.

The calculations keep their signatures. Fourteen edits go into them (section 6). Edits 1 to 4, 9 and 12 read a missing value that the released frames hid behind a made one. Edit 5 writes a right label. Edits 6 and 8 leave out a frame that holds nothing. Edits 10 and 13 take the end of a period from the frames that hold something. Edit 11 fills a short gap as before. Edit 7 gives no run vector
for a team whose positions are not known. Edit 14 gives no pass lane to an action with no start position.

## 2. Scope

| In this cycle | Not in this cycle, and where it goes |
|---|---|
| `silly_kicks.bridge.to_frames` (section 3) and its rules (section 4) | `to_actions`, and the one result with the links, the visible area and the stoppage spans: the actions half |
| Three build sites of the loader: DFL, SkillCorner, GS (section 5) | The fourth build site, `build_statsbomb_match`: the StatsBomb frames, with the corner cycle |
| Fourteen edits in calculations (section 6) | The rule for ties and window edges in whole microseconds: the time-base step of the next cycle |
| The store of the typed tables (section 5.1) | The staged datasets of the Hub jobs: the refit |
| The check for each provider (section 7) | The mark for held positions, `on_pitch_view`, the rows of the site table: the repairs on the bridge |
| The old converters of DFL, SkillCorner and GS go, with the code and tests that only serve them (section 8) | The converters of Metrica and of kloppy stay: no typed reader exists for them |
| The form of the frames in each token, and the name of a stored frame tree in the token of the three drivers that read one (section 5) | |
| ADR-145, and the amendments of ADR-142 point 11 and ADR-144 point 4 (section 10) | The list of detection-aware providers: the refit. The DFL clock: before the DFL actions move; the frames half does not touch it |

### Who decided what

| Item | Decided by |
|---|---|
| The cut by layer, tracking first; DFL, SkillCorner and GS; one check for each provider | The owner, 2026-12-15 |
| The three converters go in this cycle, "if safe to do so" | The owner, 2026-12-15. Section 8.1 says what "safe" needs |
| A missing value reads as missing (ADR-143); the typed format repairs a wrong GS period (ADR-142 point 9) | The owner, 2026-12-13 |
| The cut: the truth changes of section 7.4 stay in this cycle, each with its edits | The owner, 2026-12-15. The supervisor and the author had recommended a cycle with the move only |
| The GS detection flag belongs to the refit (section 9) | The owner, 2026-11-20 |
| Edit 14 is in this cycle: "Do not defer this with a Todo without my explicit approval, if minimal effort, we do not defer" | The owner, 2026-12-15. The supervisor applies these words to each small repair that this cycle finds |
| The name of a stored frame tree in three tokens (section 5); one rule for a tracked period in edit 13 (section 6) | The supervisor, 2026-12-16. The supervisor tells the owner, and the owner can overrule each |
| The fourteen calculation edits; the released time, the order of the rounding and the order of the rows | The supervisor, 2026-12-15. **The owner sees the fourteen edits at the commit gate** and can overrule each |
| No keeper derived from the positions (section 4.6); no link to an empty frame, and the price of rule 9a on GS 10513 (section 4.7) | The supervisor, 2026-12-15. The supervisor tells the owner the price, and the owner's word can change it |
| The narrowing of ADR-144 point 4 | The supervisor, 2026-12-15. **The owner sees the new sentence at the commit gate** |
| The words `finalize_orientation` and `GRADIENTSPORTS_TRACKING_FRAMES_COLUMNS` leave the required list of `AGENTS.md` (section 8.2) | The owner, 2026-12-15 |
| The typed tables are stored in this cycle (section 5.1) | The owner, 2026-12-15 |

## 3. The function

```python
# silly_kicks/bridge.py
def to_frames(tables: Mapping[str, pa.Table]) -> pd.DataFrame: ...
```

- **Input.** The `tables` of one `MatchTables`. It takes the mapping, not the object, so tables that were stored and
  read back from Parquet work too. It reads `metadata`, `players`, `periods`, `tracking`, `tracking_absent` and
  `tracking_unidentified`.
- **Output.** The 20 columns of `TRACKING_FRAMES_COLUMNS`, in that order, with the dtypes of the variant for text ids
  (`KLOPPY_TRACKING_FRAMES_COLUMNS`). Rows are in the order period, frame, then the released order of the
  players, with the ball last (section 4.5).
- **It is pure.** It reads no file, changes no input, and gives no warning for a state that a column already states.
- **It refuses** tables of a provider that has no rule here (StatsBomb, Wyscout), and names the provider.
- **Where the providers differ, one small record for each provider says so:** the released clock (4.1), the order of the rounding
  (4.2) and the order of the rows (4.5). All three are on for SkillCorner only. No other rule tests the provider.
- **A new module, not a part of `ingest`.** `ingest` turns files into tables and knows no calculation. The bridge knows
  both sides: it imports the table names from `ingest` and the frame schema from `tracking`. Neither of them imports
  it. `tests/test_no_import_cycles.py` gets the module.
- **The name.** `to_frames` and later `to_actions` stand beside `ingest.to_pandas`. A function with the name `frames`
  would hide the most common variable name of this library.

## 4. The rules

"Released" is the frame table that the loader of 4.157.0 gives. The counts come from seven matches: SkillCorner
1242274, 2054731 and 1666921 (its pitch is 100 x 65), in this order; DFL J03WMX and J03WN1; GS 3815 and 10517.

| # | Column or rows | The rule | Against released |
|---|---|---|---|
| 1 | `player_id`, `team_id` | The text id of the tables. The ball row has no id | Form only (GS: integers). Section 5 gives the loader's form |
| 2 | `game_id` | The text id of `metadata` | Form only (DFL: `DFL-MAT-J03WMX` against `J03WMX`) |
| 3 | `source_provider` | The library's provider name. Only DFL differs: `dfl` becomes `sportec` | Equal |
| 4 | `x`, `y` | Centred metres to 105 x 68, stored as float32 | Equal bit for bit. The order of the rounding is in section 4.2 |
| 5 | `time_seconds` | DFL and GS: `timestamp` in whole microseconds, divided by 1,000,000. SkillCorner: section 4.1 | Equal bit for bit |
| 6 | `frame_rate` | `metadata.fps`. Where it is missing: one divided by the median time step for one frame number in a period | Equal (10, 25, 29.97) |
| 7 | `team_attacking_direction` | Home team `ltr`, away team `rtl`. Missing for the ball, for a row with no team, and in a period whose direction is missing. The column `periods.home_attacks_right` is not the label: it records the source's direction, and the rows are already turned | Equal, except rule 9b |
| 8 | Ball rows with no position | Keep them | New rows. SkillCorner: 14,760 / 19,817 / 17,673, each in a frame that released does not have. GS: 58,768 / 101,684, each in a frame that released has with no ball row. On SkillCorner such a frame is empty, and no action links to it: section 4.7 |
| 9a | A player whom the codes put on the pitch and who has no row (`tracking_absent`) | One row with the id, the team and no position, in each frame that holds a player record, identified or not. No row in a frame with no player record. The row takes the `ball_state` of its frame | DFL: 148 / 405 new rows. GS 3815: none. GS 10517: section 4.3. SkillCorner: none of 324,521 / 435,778 / 388,696. The largest case of the 47 matches is GS 10513: section 4.7 |
| 9b | GS extra time whose player lists stand under the wrong teams (10506 and 10517, periods 3 and 4) | Players: id, no position, as released. Ball: its typed position. Each player row: its direction | Section 4.3 |
| 10 | `ball_state` | The typed value, or missing. GS and SkillCorner give none. It is a fact of the frame: each row of a frame has the same one | Released writes "alive" on each row. Section 6 |
| 11 | `visibility` | `is_detected`, on players and on the ball | GS: released is missing; the flag is now on each row with a position (10517: 2,612,932 of 4,352,293 are false). SkillCorner: the ball gets its flag (44,791 / 42,114 / 42,499 rows); players are equal |
| 12 | `z` | The typed value, or missing | GS players: missing, not 0.0 (4,134,576 and 5,593,066 rows). The ball is equal |
| 13 | `is_goalkeeper`, `is_goalkeeper_source` | From `players`. The ball is no keeper and has no source. A team with no keeper in `players` gets none: section 4.6 | The flag is equal. The ball of DFL and GS had the source `native` (145,967 / 141,561 and 129,156 / 152,558 rows) |
| 14 | `speed`, `speed_source` | The typed speed with `native`, or both missing | Section 4.4 |
| 15 | `z_source` | `metadata.z_source` | Equal |

**Why rule 9a takes the state of the frame.** Each of the 148 / 405 DFL rows is in a frame whose state is "dead". With no state on the
row, `with_stoppage_state(frames, spans=None)` gives it another word than "dead" ("live" today, `unknown` with edit 12), and 142 / 370 frames then hold two stoppage states.

### 4.1 Time: the bridge gives the released SkillCorner time

**The cause of the question.** The SkillCorner converter takes the running match clock (45:00 and more in period 2) and subtracts the
start of the period in floating point. The frame time 100.1 s then reads 100.09999999999991. The converter of the actions subtracts the
same number in the same way. So a frame and an action at the same moment have the same bits, and a window edge falls on the right frame.

**What a clean frame time would do.** I counted on the three matches, with the released actions. The truth is the same question asked in
whole microseconds. "Wrong window" means: the first or the last frame of the 0.5 s before the action is not the true one. "Wrong link"
means: the action is halfway between two frames, and the link is not the earlier one, which is the stated rule.

| | 1242274 | 2054731 | 1666921 |
|---|---:|---:|---:|
| Actions | 1,585 | 1,651 | 1,522 |
| Wrong windows, released frames | 41 | 56 | 47 |
| Wrong windows, clean frames and released actions | 396 | 396 | 338 |
| ... of these, with a wrong last frame | 197 | 228 | 180 |
| Wrong windows, both sides clean | 1 | 1 | 0 |
| Actions halfway between two frames | 167 | 152 | 147 |
| Wrong links, released frames | 34 | 32 | 40 |
| Wrong links, clean frames and released actions | 51 | 50 | 56 |
| Wrong links, both sides clean | 44 | 40 | 50 |

A clean frame time beside released actions makes right results wrong. So the two sides must become clean in the same step.

**The rule.** For SkillCorner, `time_seconds` is (microseconds + start of the period) / 1,000,000 minus the start of the period in seconds, in
floating point. This gives the released bits on each of the 129,404 shared frames. It is one condition on the provider, with the reason in
the code and in ADR-145. It goes when the actions of SkillCorner move and the whole-microsecond rule arrives (the next cycle). A committed
test pins that 0 frame times differ in a bit on the SkillCorner fixture.

### 4.2 Position: the order of the rounding

Scaled positions are stored as float32. Released turns a period (105 minus x, 68 minus y) at two different moments:

- DFL and GS turn in float64 and then store. Scaling the already turned table values gives the same bits (0 rows differ).
- SkillCorner stores first, and then turns the float32 values. Scaling the already turned table values then differs in the last bit on
  109,519 to 173,052 values for each match and axis, by 0.0000076 m at most. All of them are in the turned period.

That last bit moves results with no gain in truth: `off_ball_xt_opponent` on 81 / 64 / 34 actions, `off_ball_xt_diff` on 126 / 71 / 38,
`n_blocked_receivers` on 11 / 17 / 5, and a few each in seven other columns. (The counts for 2054731 come from a run that also held other
causes.) **So the bridge keeps the order of each provider:** for SkillCorner it scales in the source's direction, stores as float32, and then
turns the periods whose `periods.home_attacks_right` is false. With this order, 0 positions differ on the three matches.

### 4.3 Gradient Sports 10506 and 10517, extra time

Released blanks the whole period, the ball too, because its keepers disagree with the direction flag. The typed format finds that the
player lists stand under the wrong teams and that the flag is right (ADR-142 point 9). Two of the 10 GS matches of the sample have the case.

| What changes in periods 3 and 4 | Rows, 10506 | Rows, 10517 | Cause |
|---|---:|---:|---|
| The ball has its position | 44,180 | 34,853 | The direction of the period is known |
| A player row has its direction label | 1,302,410 | 1,393,331 | The same |
| `stoppage_state` and `stoppage_source` differ | 74,912 | 93,357 | They read the ball's position |
| Player rows that only released has | 778 | 630 | The typed mark does not say "on the pitch" there, so the tables give no absent row. 180 and 630 rows are within 1 s of a coded substitution, where the mark is "not known". 598 rows of 10506 are one player, coded off the pitch for 18 s |

The players keep their ids and no position, because the tables do not know which player is which. The positions with a team
and no id (`tracking_unidentified`) are not used.

### 4.4 Speed

- SkillCorner: released derives a speed in its converter. The tables have none, so `speed` is missing (1,030,137 / 968,567 /
  977,423 rows had one).
- GS: the raw files of 10506 and 10517 give a speed on 3,823,500 and 4,199,735 rows, which the released loader drops. The tables keep it. The other
  8 matches have none.
- The preprocess step (`derive_velocities`) writes `speed` again and leaves `speed_source` as it was. DFL rows then say
  `native` on a derived speed. On the bridge, those two GS matches would get the same wrong label, and SkillCorner would lose its right
  one. Section 6, edit 5.

### 4.5 The order of the rows inside a frame

Some results depend on this order: a sum in float, and a tie in a cluster. The random search of `compute_positioning_gap` also does: it picks a player by the place in the list. So the bridge gives the released order:

- DFL and GS: the order of `tracking`, then the absent players, with the ball last.
- SkillCorner: the player id as text, with the ball last.

On the 47 matches each row that both sides have is at its released place in its frame. The one exception is periods 3 and 4 of GS 10506 and 10517: there each player row comes from `tracking_absent`, which has another order than the provider's file.
No player has a position in those periods, and the 164 features of both matches do not change with that order (section 7.4).

**What another order would do.** One order for all three providers, the id as text, needs no condition. But it changes `positioning_gap` by up to 0.49, on 7 scored frames of GS 10517 and 18 of J03WMX. It also changes 13 to 28 features in the last bits.
Released frames in the text order give the same changed values (`check_left.py`), so the order is the only cause. The change has no gain in truth.

### 4.6 A team with no keeper

The frames give the keeper of the typed `players` table, which is the role that the provider gives. A team with no keeper there gets none, and the warning of
section 8.3 for a team with 0 or more than 2 keepers says so. It runs for each of the three providers.

**A behaviour that goes with the SkillCorner converter:** it derived a keeper from the positions for such a team (`derive_goalkeepers`, source `derived`). On the 30
SkillCorner matches of the sample, 0 of 60 teams need it: 59 teams have one native keeper, and one team has two. The supervisor decided on 2026-12-15 that the bridge
does not build it. The owner is told, and can bring it back. `derive_goalkeepers` stays: the Metrica and kloppy converters use it.

### 4.7 Two effects that only the 47 matches show

**An empty frame is no frame to link to (rule 8, SkillCorner; edit 6).** The file has frames in which it shows no player and no ball. The bridge keeps them: 11,575 to 26,696 for each match,
with 0 player rows and a ball row with no position. Released leaves them out. With the link step of today, 7 of 46,023 actions link to such a frame (1, 1, 3, 1 and 1 on 1534700, 1913641, 1997066, 2004172 and
2012598). All 7 are dribbles that the converter makes between two events, each in a gap of 7.3 to 9.4 s. The next frame of released is 2.95 s away or more, so released has no link. Two things then go wrong:

- `add_space_creation` raises for a frame without two teams. One such action costs the family on the whole match: each of the 5 matches lost its three columns on all actions.
- Ten columns of the 7 actions read 0, where released has no value: `receiver_zone_density`, `defenders_in_triangle_to_goal`, `actor_reachable_area_m2`, `pressure_on_actor__andrienko_oval`,
  the three `off_ball_xt_*` and the three `reachable_area_*`. These are made values. The three `sync_score_*` columns then call the link a good one.

Edit 6 (section 6) takes an empty frame out of the candidates of the link step. The frames stay in the table, so a gap in the ball's track stays visible. With edit 6 the pointer table of each match
equals the released one in each column: 20 of 20 matches. The features and models of the 5 matches ran again: no family is
lost, 11 of 157 features change as on the base matches (section 7.3), and no model value changes.

**A substitute whom the file never shows (rule 9a, GS 10513).** The file codes a substitution in period 2 at 2,005.94 s. It gives no row for the player who came on, who has 5
events. It keeps the rows of the player who went off until the end, with a position in each of 39,572 frames (4,355 of them detected). In each of these frames the bridge gives the
player who came on a row with no position. It keeps the rows of the player who went off, as released does. So that team has 12 player rows there, 11 with a position. The typed mark says that the
player who went off is off the pitch; the 20 columns have no place for it until `on_pitch_view` comes.

The price: a function that needs each player of the frame gives a missing value there. The largest such function is `infer_ball_carrier`: it gives no carrier for a frame in which a player has no position (ADR-143 point 7). 15,407 of the 39,572 frames have a ball position. Released names a carrier in 8,631 of them, and
the bridge in none. So values go to missing on the actions and frames of that half; section 7.3 has the counts. No value becomes another value for this reason. The evidence that the released values were wrong there is small: the
5 events of the player who came on fall at two moments (2,872 to 2,874 s, and 2,960.6 s). At both, a player of that team under another id is 0.5 to 1.5 m from the ball, and the old id is 19 to 26 m away. The file cannot say
who is who, so the result says "not known".

The other matches with absent rows lose little. On the 7 DFL matches the ball is dead in each such frame, and released names no carrier there either: 0 frames change. On SkillCorner 1969492 the carrier is lost in 7 of 30,807 frames.

**One rule holds for 10513 and for 10506 (section 4.3).** The bridge keeps each player row of `tracking`, and reads no mark to drop one. It adds a row only from `tracking_absent`:
a player who is coded on the pitch and has no row. In 10513 the player who went off has rows in `tracking`, so they stay. In periods 3 and 4 of 10506 no player has a row in `tracking`,
because the tables do not know who is who. Each player row there comes from `tracking_absent`, and a player who is coded off is not in it. That is why the 598 rows are not there.

## 5. The loader

`scripts/_loader_pining.py` builds frames at four sites. Three move.

| Site | Today | After |
|---|---|---|
| `_build_idsse` | `parse_dfl_tracking`, `shape_tracking_to_native`, `convert_to_frames` | `read_dfl_match`, `to_frames` |
| `build_skillcorner_frames` | `_skillcorner_bronze`, `convert_to_frames` (it finds the direction from the keepers' positions) | `read_skillcorner_match`, `to_frames`, then the geometry gate and the two warnings of section 8.3 |
| `_build_gradientsports` | a row loop, `add_gradientsports_player_ids`, `convert_to_frames` | `read_gradientsports_match`, `to_frames`, then the keeper-clamp warning |
| `build_statsbomb_match` | as released | as released |

1. **The order after `to_frames` does not change:** the frame cap, `_preprocess`, `with_stoppage_state`. The spans come from
   the same sources as today.
2. **The id form follows the actions.** The actions stay as released in this cycle, and their ids have the released form. One
   small function gives the frames that form: the bare `game_id` on DFL, integer ids on GS, nothing on SkillCorner. Its part
   for a provider goes away when the actions of that provider move.
3. **The geometry gate of SkillCorner stays.** `geometry_rate_gate` gives a match's off-pitch rates, and `load_match` refuses
   a match over the limit. The gate divides by the number of rows, so the new ball rows with no position would make the
   ball's rate smaller. The gate therefore gets only the rows with a position. Its rates are then the released ones.
4. **The frame cap (`tracking_limit`) has one rule:** the first N frames, in the order period and frame, that hold a player
   record. Released has three: the first N records (GS), the first N records with players (SkillCorner), the first N frame
   numbers (DFL). The cap bounds the work after the read, not the read: a capped load still reads the whole match.
   **So a capped load costs more than today.** Two repeats, one process, alone on the DGX:

   | Match | Cap 400, released / bridged | Cap 40,000, released / bridged | Of the bridged load, the read |
   |---|---|---|---:|
   | SkillCorner 1242274 | 1.0 and 1.1 / 5.8 and 5.7 s | 11.4 and 11.2 / 13.7 and 13.7 s | 4.8 to 4.9 s |
   | DFL J03WMX | 17.9 and 18.3 / 35.1 and 37.5 s | 23.8 and 24.1 / 41.0 and 40.8 s | 32.7 to 35.1 s |
   | GS 3815 | 15.5 and 15.2 / 51.1 and 51.4 s | 23.4 and 21.8 / 57.0 and 56.7 s | 49.1 to 49.5 s |

   No driver passes a cap by itself: each one takes it from `--tracking-limit`, whose default is no cap. The committed research records three caps: 1 (`docs/research/gs_input_convention`), 3,000 (a first run of
   `measure_rc4_orientation.py`, later made again with no cap) and 40,000 (`docs/research/cover_shadow_identity`). The drivers with the option are `_loader_pining_to_cache`, `_pass_completion_pining`, `_tf23b_g1_dump`,
   `build_gkdv_arm_values`, `build_layer2_spells`, `build_tf19_instrument_responsiveness`, `build_tf56_positioning_validity`, `build_tf60_layer3_arm_values`, `calibrate_tracking_defaults`, `derive_opengoal_range`,
   `measure_cover_shadow_argmax_agreement`, `measure_rc4_orientation`, `run_signoff_power`, `validate_shot_goalmouth_sb`, `validate_xcross_causal`, `validate_xs_probe` and `validate_xshot_causal`. The store of section 5.1 takes this
   cost away from each load after the first.
5. **Extra time with no direction flag (GS).** Released drops the frames of such a period. The typed reader takes the direction
   from the keepers, or gives the period no positions. The bridge keeps the frames. Released still drops the actions of such a
   period, so no action links to them. No held match has this case: of 64 held matches, 5 have extra time, and each has the flag
   (`gs_extra_time.json`).
6. **Code that goes away**, because the typed readers hold the same rule: `_skillcorner_bronze`, `_sc_timestamp_seconds`,
   `_head_with_player_data`, `_dedupe_gs_frame_records`, and the row loop of GS. Section 8.4 names the test that holds each rule.
   One rule changes its form. Released drops a SkillCorner row whose player is not on the team sheet. The typed reader refuses such a file
   by name (ADR-142). It read each of the 909 held SkillCorner matches in the format cycle.
7. **Stored results: the form of the frames is a part of each token.** See the next part.
8. **Stored frame datasets.** The frame trees that the trainers read on Hugging Face (`scripts/materialize_tc3_frames.py`,
   `scripts/hf_jobs/datasets.toml`) are not made again in this cycle. They hold the released frames until the refit makes them on the bridge.
   `materialize_tc3_frames.py --reference-parquet` compares a new tree with a released one. For the three providers it now stops with its
   error, which is right: the two trees have another form.

**Stored results, in full.** `for_each` keeps the result of each match under a token made from `token_inputs`, and skips a match whose result
exists. The skip comes before the match is loaded. So old results beside new ones would give no error. A rule that looks for calls by name does
not reach a driver that gets its source from a wrapper (the four coordination drivers through `corpus_source`). So the source itself says its
form, and `for_each` checks it:

- The loader gets one constant, `FRAMES_FORM = "typed-1"`. Each `load` that `for_each` takes has the attribute `frames_form`: the constant, or
  `None` for a source whose frames did not change or that gives no frames. `pining_source` sets the constant when its providers hold DFL, SkillCorner or
  GS. `events_only_loader`, `pining_events_source`, the open-data source, the xT pass and the dataset sources set `None`. `corpus_source` gives the attribute of
  the source inside it.
- A driver that writes its own `load` carries the attribute with one small helper: `build_skillcorner_s1_event_validity.py` (one pass with frames, one
  without), `build_sb360_coverage.py`, `validate_gk_decision.py`, `validate_territorial_defense.py`, `validate_corners.py`, `validate_shot_goalmouth_sb.py`,
  `validate_das_native_parity.py`, `validate_sb360_licensed_corpus.py`, `validate_team_kpi_reliability.py` (open data, so `None`) and `materialize_tc3_frames.py`.
- Each driver that gets frames writes `"frames_form": load.frames_form` in its `token_inputs`. This holds for the drivers that call `pining_source`, and for the four
  that call `corpus_source`: `calibrate_coordination.py`, `derive_coordination_params.py`, `validate_coordination_numerics.py` and `validate_team_coordination.py`
  (10 tokens).
- `for_each` checks at its start, before the first skip. A `load` with no attribute stops the run. A form that is not `None` and is not equal to
  `token_inputs["frames_form"]` stops the run. The error names the line to add. So a driver that gives a `load` and that somebody forgets stops in its first second, through any wrapper.
  **A call with no `load` passes.** Its items are already loaded, so `for_each` cannot ask them. The exact list of such calls is a test (below).
- `for_each` does not add the form by itself. `scripts/_partition.py`, `scripts/_stages.py` and `build_tf19_instrument_responsiveness.py` compute
  the same token from the same `token_inputs`, so the form must be in the dict that the driver writes.
- **A pipeline stage.** `ItemStage` gets one field, `frames_form`, with the default `None`. `_run_item` puts its value on the `load` that it gives to `for_each`. `compute_tokens` writes the
  form at the top level of the stage's token inputs, and only where it is not `None`. So the form changes the token of no other stage. One of the 17 item stages gets changed frames: the stage `match` of `validate_shape_graph_roles.py`, which calls `build_skillcorner_frames`. It
  declares `FRAMES_FORM`. The other 16 read a staged dataset, whose identity is in their token, or open data.
- **An edit of section 6 can change a result on frames of the released form too.** The form of the frames cannot show that. So the key of each stored result that reads such an edit gets a new value:

  | Edit | Stored results that read it on frames with no form | The key |
  |---|---|---|
  | 4, pausa | None. No script imports or calls it | |
  | 5, the speed label | None. It changes a label of Metrica and kloppy only, and the pining loader gives neither. StatsBomb does not go through the velocity step | |
  | 9, the receiver model | The stages `extract` and `pool` of `train_receiver_model.py`, over a dataset that was staged before this cycle. They have a `cross_commit_version`, so a new commit does not change their token. On released frames 2,500, 2,180 and 230 training rows go out on GS 10506, 10517 and 10513 | `receiver-rows-2` becomes `receiver-rows-3` in both, and in the constant beside them |
  | 10, the seconds left | `build_layer2_spells.py`, `run_signoff_power.py` | `"join_layer2_confounders"`: `"v1"` becomes `"v2"` |
  | 14, the pass lanes | None. `validate_sb360_licensed_corpus.py` stores the share of filled rows of each column on StatsBomb. There the ball row of a freeze frame is the start of the action, so an action with no start has no value today | |

  `fit` and `deploy` of the receiver have the commit in their token. `build_rq_pass_scores.py` has no commit in its token. It reads GS only, through the loader, so its token gets the form and changes with this cycle. Edits 1 to 3, 6 to 8 and 11 to 13 change no result on released frames, so the shards of the other stages with a `cross_commit_version` stay valid.
- **A pass over a stored frame tree.** Three drivers give `for_each` the paths of stored frames and no `load`: `check_stage1_argmax.py`, `measure_box_constant_delta.py` and
  `measure_f1b_feature_delta.py`. There the tree says its form, and one tree holds one form:
  - The two scripts that write a tree (`materialize_tc3_frames.py` and the prefetch cache, `_loader_pining_to_cache.py`) write the file `frames_form.json` at the root of `--out`, before the first
    match. A tree with no such file holds released frames.
  - A writer stops when `--out` holds frames of another form, and its error asks for a new `--out`. So the prefetch cache never skips a match of the old form, and never mixes two forms.
  - The three readers hold three equal copies of one function, `frame_parquets`. They become one function in `scripts/_driver_sources.py`, which gives the paths. The form of a file is
    the mark in its nearest parent folder that has one. Files of two forms stop the run.
  - **Each of the three drivers names its tree in the token.** Today it does not: two trees with the same file names share a token, so a second run with the same `--out` skips each match and gives the results of the first tree. `measure_f1b_feature_delta.py` has a digest of the match names only, and the other two have nothing.
    `tree_identity(data_dir, frames)` in `scripts/_driver_sources.py` gives one digest over the relative path and the content of each file that the readers take: the frames, `_actions/*.parquet` and `_home/*.json`. A copy of a tree in another folder has the same name. A path, a file size or the manifest of the writer would not see each change of content. A tree of another form has other
    content, so these three tokens need no form beside the name.
    With `--max-matches` the name covers the frames that this run takes, so a run with a limit has its own results.
  - The cost: one read of the tree for each start of a driver. A tree of 13.3 GB (162 files) took 18 s on the DGX with one thread. Only `measure_f1b_feature_delta.py` has workers. Each of its K workers and the step that joins their results name the whole tree, so one job reads the tree K + 1 times.
    A worker then also reads the files of matches that other workers take, which it does not do today. On a tree that is not on a local disk, each of these reads goes over the network.
  - The size: 12 code lines in four scripts, with 3 lines that go, and 57 lines of tests. It ran as a patch beside the repository (section 13). The new test is red on each of the three drivers without it. Five test files of these drivers pass with it on both pandas versions, and the gates on dataset reads, tokens and provenance too.
- **Tests.** On `for_each`: a source through `corpus_source` without the form in the token stops; an events-only source passes; a `load` with no attribute
  stops; a finished result under the old token is not skipped. On a stage: the form is in the token of a stage that declares it, and the token of a stage with none is the released one
  (a fixed value, for a stage that no edit of section 6 reaches). The two stages of the receiver model have a new token. On a tree: a writer stops on a tree of the old form; a reader stops on two forms; the same `--out` with a tree of the new form gives new results. On the name of a tree: a copy has the same one; a change in a frame file, an action file or a home file gives another one, also at the same size; a result file in the tree changes nothing; each of the three drivers has a new token for a second tree. On the drivers, in CI: each script that imports
  `pining_source` or `corpus_source` and calls `for_each` names the key in each of its tokens. The rule goes by import, so `train_pass_completion.py`, which has a
  parameter with the name `pining_source` and reads events only, is not in it. The test asserts the exact list of scripts. Two more lists are exact: the scripts that have an item stage and import
  `_loader_pining` (one: it declares the form), and the calls of `for_each` that can have no `load` (six: the three drivers above, and three that take no frames from the loader: `validate_match_outcome_calibration.py`, the Wyscout way of
  `validate_team_kpi_reliability.py`, and the way `--fixture-only` of `validate_sb360_licensed_corpus.py`, which gives `load=None` for a committed StatsBomb slice). The test sees a missing argument and also a name that can hold `None`. A new call with no `load` fails this test until somebody adds it to the list with its reason. The tests of
  `for_each` that give their own `load` get the attribute too.

**Who calls the changed functions** (whole repository at `b2d1c658`):

| Function | Callers | Effect |
|---|---|---|
| `build_skillcorner_frames` | `_build_skillcorner`; `scripts/validate_shape_graph_roles.py:302`; tests: `tests/calibration/test_loader_pining.py`, `tests/scripts/test_loader_skillcorner_native.py`, `tests/tracking/test_gk_skillcorner_roster_e2e.py`, `test_validate_shape_graph_roles.py` | Gets the keyword `store=None` (section 5.1); `validate_shape_graph_roles.py` gives its match folder. Keeps its pair `(frames, report)`. The report holds the four fields that its readers use |
| `_build_idsse` | `_build_match`; tests: `test_loader_pining_events_only.py`, `test_loader_pining_stoppage.py`, `test_calibration_invariance_e2e.py`, `test_kloppy_y_identity_golden.py` | Gets the keyword `store=None` |
| `_build_gradientsports` | `_build_match`; tests: `test_loader_pining_events_only.py`, `test_loader_pining_stoppage.py` | Gets the keyword `store=None` |
| `_build_match` | `_build_match_with_retry`; `scripts/_tf23b_g1_dump.py:61` | Gets the keyword `store=None` and keeps its result. `_build_match_with_retry` gives it the match's cache folder, or nothing where there is no cache folder |
| `_dedupe_gs_frame_records` | `tests/calibration/test_loader_pining.py`. `scripts/regenerate_gs_et_native_gk.py` has its own copy | Deleted |
| the report | `load_match` (`geometry_excluded`, `geometry_reason`, two rates); `scripts/build_skillcorner_s1_event_validity.py:296` (two rates) | Same names |
| the conventions of the build functions | `tests/scripts/test_loader_orientation.py` pins one `convert_to_frames` call for each | Replaced: no build function of the three calls a converter, and each player row of a period with a direction has a label |

**Cost.** One match in one process, alone on the DGX, three repeats of the load and two of the read (the first
reads of SkillCorner and DFL ran beside small runs):

| Match | Released | Bridged | Peak memory | Read of the typed tables | Read of only the needed tables |
|---|---|---|---|---:|---:|
| SkillCorner 1242274 | 12.7 / 13.0 / 12.7 s | 14.6 / 15.0 / 15.0 s | 1.9 to 1.7 GB | 4.8 / 4.9 s | 4.1 / 4.1 s |
| DFL J03WMX | 39.5 / 40.9 / 39.0 s | 57.6 / 57.7 / 56.0 s | 4.1 to 5.2 GB | 36.1 / 32.8 s | 32.9 / 29.4 s |
| GS 3815 | 50.9 / 50.9 / 51.1 s | 81.0 / 79.8 / 80.5 s | 11.4 to 5.7 GB | 48.7 / 48.9 s | 38.0 / 37.6 s |

A load takes 2, 17 and 30 s more. The last column is a measure: the same reader without the tables that the frames do not use (for GS the smoothed
positions and the events inside the frames; for DFL the provider's extra columns and the officials; for SkillCorner the events). The needed
tables are equal in both reads. It saves 0.8, 3 and 11 s, which is 5, 6 and 14 % of a load through the bridge.
Most of the cost stays, because the readers build the needed rows one by one in Python.

**The owner's decision (2026-12-15): the typed tables are stored, in this cycle.** The table above is then the cost of the first load of a match. Section 5.1 has the store and the cost of each later load.

### 5.1 The store of the typed tables

A load with a cache folder converts a match once and keeps the typed tables beside the raw files. Each later load reads them. One new module, `scripts/_typed_store.py`, with one public function:

```python
typed_tables(provider, paths, *, store) -> Mapping[str, pa.Table]
```

`paths` are the raw files of the match, as the loader has them today. `store` is the match's cache folder, or `None`. The three build functions call it and give the result to `to_frames`.

**What is stored.** One file for each match: `<cache root>/<provider>/<match id>/typed_tables.zip`. It holds `key.json` and one Parquet file for each table that `to_frames` reads. `silly_kicks.bridge` names these tables in one constant, `FRAME_TABLES`
(`metadata`, `players`, `periods`, `tracking`, `tracking_absent`, `tracking_unidentified`). The zip adds no compression, because Parquet already has it. The store holds the typed tables and not the frames. `to_frames` runs at each load, so a change of the bridge needs no new store.

**The key.** `key.json` is a plain dictionary. A store is read only if its key is equal to the key that the load computes. The parts:

| Part | Content | What it catches |
|---|---|---|
| `raw` | The sha256 of the content of each raw file that the reader takes, by role | A changed, replaced or cut raw file. Size and date are not enough: a copy can keep both |
| `reader` | One sha256 over the source files of the reader: `silly_kicks/ingest/*.py`, the provider's own folder under it, and the modules outside `ingest` that this provider's reader imports (three in all) | A changed reader, also in a build where the release number does not change |
| `versions` | Python, numpy, pandas and pyarrow | Another environment |
| `tables`, `layout`, `provider` | `FRAME_TABLES`, the number 1, the provider | A bridge that needs another table; another form of the store |

The three modules outside are `providers/sportec/_dfl_tables.py` and `providers/sportec/_event_derivation.py` for DFL, and `spadl/skillcorner.py` for SkillCorner (one constant, `_PERIOD_START_SECONDS`). GS has none. The key leaves out the folders of the other providers: a change there cannot change these tables, and it would convert 909 SkillCorner matches again for nothing.
A CI test guards this, once for each provider. It reads the imports of the provider's reader and of the shared files of `ingest` from the source. **Each `silly_kicks` module that they import must be in the key of that provider**, with the names that they take. So a new import fails the test until the key has the module.

**The cost of the key**, the hash of all raw files of one match, on the DGX beside nine other processes (`key_cost.py`; the first reading after the file's pages left the memory):

| Match | Raw files | From disk | From memory |
|---|---:|---:|---:|
| SkillCorner 1242274 | 5.7 MB | 0.01 s | 0.01 s |
| DFL J03WMX | 419 MB | 0.53 s | 0.24 s |
| GS 3815 | 60.6 MB | 0.08 s | 0.03 s |

**A write is whole, or it is not there.** The bytes go to a temporary file with a name of its own, and `os.replace` puts it in place. The helper exists: `_write_bytes_atomically` in `scripts/_driver.py`. One file for six tables is the reason that one rename is enough.

- A process that stops during the write leaves a temporary file. No load reads that name.
- Two workers that load the same match both convert it. Both write the same tables, and the last one stays.
- A store with another key, a damaged zip (each part has a checksum, and the read checks it) or a table that fails `assert_schema` is not read. The load converts the match and replaces the file. A damaged file gives a warning with its name; another key gives none, because that is the normal case after a change.
- There is one file for a match, so old stores do not pile up. Two versions of the code that use one cache folder in turn replace each other's file. Each gets its right tables, and pays the conversion.
- If the folder does not take the write (read only, or full), the load goes on with the converted tables and warns once, with the file and the cause.

**No cache folder, no store.** The load converts the match, as it does in the released loader, and writes nothing.

**The cost of a later load.** The measure of the stored tables without the code of this section (`bridge_store.py`, two repeats, from memory):

| Match | Convert | Write | Read back | `to_frames` | Size of the stored tables |
|---|---:|---:|---:|---:|---:|
| SkillCorner 1242274 | 4.8 to 4.9 s | 0.2 s | 0.04 s | 0.8 s | 4.7 MB |
| DFL J03WMX | 34.0 to 34.4 s | 0.6 s | 0.06 to 0.07 s | 2.8 to 2.9 s | 20 MB |
| GS 3815 | 50.2 to 50.5 s | 0.7 s | 0.07 s | 3.0 s | 22 MB |

So a later load loses the whole cost of the conversion. The load then takes about 10, 23 and 32 s, where the released one takes 13, 40 and 51 s. These three numbers are a calculation: the bridged load, less the typed read, plus the read of the store and the key. The build measures the whole load, from
disk and from memory, and the build report has the numbers.

**How the store stands beside the other stored things.** Three things can be on disk, and each has its own folder:

- **The store** is in the raw cache (`--cache-dir`). It is an input of `to_frames`. No result depends on whether it is there, so no token names it.
- **The prefetch cache** (`scripts/_loader_pining_to_cache.py`) and the trees of `materialize_tc3_frames.py` are in `--out`. They hold finished frames, after `to_frames`, the smoothing and the velocities. A change of the bridge makes them old, so they carry the form of the frames (above).
- **The results of a driver** are in its shard folder, and their token has the form of the frames. A change of a typed reader that changes the frames needs a new value of `FRAMES_FORM`, as a change of the bridge does. The key of the store cannot do this, because a finished result skips the load.

**No upload.** The staged datasets of the Hub jobs are made from frame trees and not from the raw cache, and they do not change in this cycle. `.gitignore` gets the name `typed_tables.zip`.

## 6. Fourteen edits in calculations

Each edit answers one truth change of section 7.4, or a fault that released frames show too. T1: the empty frames of SkillCorner. T2: the GS ball row with no position. T3: the row of an absent player. T4: the repaired extra time of GS 10506 and 10517.

| Edit | Where | What calls for it |
|---|---|---|
| 1, 2, 3 | GKDV, rest defense, xShot | The missing ball state (rule 10). With "alive" on each row no result moves |
| 4 | `_pausa.py` | T1 and T2 make more of the wrong zeros. 4.157.0 has them too |
| 5 | `derive_velocities` | The typed speed label (rule 14) |
| 6 | `link_actions_to_frames` | T1 |
| 7 | `FrameSnapshots.canonical_pair` | T4 |
| 8 | `_downsample` | T1 |
| 9 | The receiver model | T3. 4.157.0 has the fault on GS 10506 and 10517, and for an action with no start position |
| 10 | `_time_remaining` | T3 makes it large on GS 10513. 4.157.0 has the fault in each period |
| 11 | `resample_frames` | T1 and T2 |
| 12 | `with_stoppage_state` | The missing ball state (rule 10). No result of this repository moves |
| 13 | `_period_bounds` and `_actions_with_tracking` | T1 |
| 14 | The pass lanes | No truth change. 4.157.0 has the fault on DFL, and `lane_control` has it on GS too |

**One helper for edits 6, 8, 10 and 13.** `rows_with_content(frames)` in the new module `silly_kicks/tracking/frame_checks.py` (section 8.3) gives one bool for each row: true for a player row, and for a ball row with a position. A frame holds something when one of its rows is true. A table with no `is_ball`, `x` or `y` gets true on each row. The condition stands there once.

Released GS and SkillCorner frames say "alive" on each row. The source has no such field, so the bridge gives a missing state
(ADR-143). I ran 19 calls that read the column, once on "alive" and once on missing, on the three SkillCorner and two GS matches. 15 give
the same result. 4 calls in three functions lose everything. (The slow calls, `prepare_xshot_training_data` among them, ran on the first
600 s of period 1; the two domains ran on the whole match.)

| # | Reader | Today | Result with a missing state |
|---|---|---|---|
| 1 | `gkdv/_engine.py`, the frame domain | A missing state counts as "no ball row" | 718 / 533 / 535 eligible frames (SkillCorner) and 2,005 / 2,003 (GS) become 0 |
| 2 | `restdefense/_counterfactual.py`, the frame domain | The same | 14,943 / 12,869 / 13,001 (SkillCorner) and 33,582 / 32,184 (GS) become 0, for the keeper and for the rearguard |
| 3 | `tracking/_xshot_occurrence.py`, `prepare_xshot_training_data` with no stoppage columns | Keeps only "alive" rows | 1,039 / 515 / 1,063 and 1,434 / 1,140 rows become 0. The loader always adds the stoppage columns, so only other callers reach this path |

**Edits 1 to 3, one rule: a missing state reads as "not known", and the frame stays.**

- "No ball row" means that the frame has no ball row. The two domains test the row, not the state.
- "Not alive" means that the state is known and says so (edit 1: a known state that is not "alive"; edit 2: "dead", as today).
- `GkdvReport` and `RestDefenseGhostReport` get the count `n_ball_state_unknown`, with the default 0: the frames with a ball row and
  no state. It is no drop reason, so scored plus dropped still equals the frames in.
- `prepare_xshot_training_data` gives arrays and no report, so it has no place for a count. Its docstring says that rows with
  a missing state stay.
- To drop dead frames by `stoppage_state` in these places would change results. It is not built.

**The scored frames are the released ones.** With the rule of edits 1 and 2, each domain gives the same set of eligible frames on the seven base matches. (GS 10513 has fewer, by rule 9a: section 7.3.)
The drop reasons move as follows, and nowhere else:

| Frames | Reason on released frames | Reason on bridged frames | Count |
|---|---|---|---|
| GS frames with no ball row | `ball_row_missing` | `ball_coordinates_missing` | 58,768 (3815), 101,684 (10517) |
| GS 10517, periods 3 and 4, the ball had no position | `ball_coordinates_missing` | `no_possession` (the ball is known, the players have no position) | 34,853 |
| SkillCorner frames that only the bridge has | not in the input | `ball_coordinates_missing` | 14,760 / 19,817 / 17,673; the count of the frames in rises by them |
| DFL | | no move | 0 |

**Edit 4, `compute_pausa_batch` and its scalar twin `compute_pausa` (`tracking/_pausa.py`): a missing input gives a missing score.** Both
forms have the same fault, and `tests/tracking/test_pausa.py` pins them as equal. Today a missing `obso_peak` gives
`pausa_temporal` 0.0 and `pausa_composite` 0.0: a made value that reads as "the worst moment". `obso_peak` is already missing when
one frame of its window has no ball position (ADR-143). On bridged frames the wrong zero stands on 10 / 18 / 16 actions (SkillCorner) and 70 / 168 (GS). It is
not new: on released GS frames it stands on 23 / 104. Released frames of these three SkillCorner matches have none.
Each of the three scores is missing when an input that it reads is missing, and the composite when one of the two
scores is missing. A peak or an optimum of exactly 0 keeps its score of 0.0.

**Edit 5, `derive_velocities` (`tracking/preprocess/_velocity.py`): the label follows the speed.** Where the step writes a speed, it
writes `speed_source = "derived"`. Where it leaves no speed, the label is missing. The word `unavailable` stays. A table with no
`speed_source` column gets none: the step does not add a label that the caller did not have.

- In the loader, no result changes. The readers of the label in the library and in the drivers test for the word `unavailable`.
- **The converters of Metrica and kloppy change for a caller who gives `preprocess=`:** their frames then say `derived` on a speed that this step
  wrote. Kloppy made its count `derived_speed_rows` before the step, so the count stays. Metrica makes it after the step, so the count then holds each
  speed that the step wrote. A test pins both. The CHANGELOG names it.

**Edit 6, `link_actions_to_frames` (`tracking/utils.py`): an empty frame is no candidate.** The function makes its candidate frames in one place, the table `frame_index`. One condition goes there, the helper above: a row of the ball with no
position makes no candidate. So a frame with a player row, or with a ball that has a position, is a candidate as today, and a frame with neither is not.

- The nearest frame and `n_candidate_frames` come from the same table, so both leave the empty frames out. The report and the coverage guard count from the links.
  One field does not: `LinkReport.n_frame_rows_left_out` counts the frame rows with no period or no time. It keeps this meaning, and its docstring says that the ball rows with no position of edit 6 are not in it.
  These rows are still rows of their frame for each other reader, and a match has 11,575 to 101,684 of them, so adding them would hide the count that the field has now.
- A player row with no position keeps its frame a candidate. So the repaired extra time of 10506 and 10517 keeps its links. The wider condition, "no row with a position", would take away
  11 of 1,831 links on 10506 and 31 of 1,792 on 10517.
- A table with no `is_ball`, `x` or `y` keeps each frame: the function does not ask for these columns today, and committed tests link to such tables.
- `link_actions_to_frames_elastic` needs no edit. Each of its candidates needs a ball position, so an empty frame is never one.
- No released frame of the checked matches is empty, so the edit changes no link on released frames: 20 of 20 matches.
- `add_space_creation` keeps its guard: a frame with one team or with three still raises.
- The callers: 44 calls in 18 modules of the library and 13 calls in 12 scripts. None of them changes. Each gets another result only from a table that holds an empty frame. A table of the Metrica or the kloppy
  converter can hold one. The rule is the same there, and I did not count such frames on held matches.

**Edit 7, `FrameSnapshots.canonical_pair` (`corners/_encode.py`): a corner with a missing position has no run vector.** The method gives the players of the attacking team at two times. It now gives `None` when a player row
of this team has no position in one of the two snapshots. The encoder then writes a missing vector, as it does today for a snapshot that is not there. No new warning.

- **What goes wrong without it.** On GS 10506 and 10517, periods 3 and 4, no player has a position (section 4.3). Released knows no direction there, so the vector of the 7 direct corners is missing. The bridge knows the
  direction (rule 9b). The encoder leaves out each player with no target position, so it leaves out all 11, and each of the 42 values is 0. The next step, `compute_corner_routine_features`, and a new fit would read "nobody ran".
- **The rule** is the one of ADR-143 point 7 and ADR-144 point 4: a value that needs each player is not known when one of them has no position. A vector of 10 players would look like a vector of 11.
- A player with no row changes nothing, as today: the file does not say that this player was on the pitch.
- **The readers of the pair** are the encoder, `_snapshot_rows` in `scripts/build_corner_routines.py` and `_divergence_rows` in `scripts/validate_corners.py`. Each asks for the attacking team only, so no reader takes the defending team from it.
- On the 47 matches the edit reaches these 7 corners and no other one. On released frames their vector is missing with and without it, because no direction is known there.

**Edit 8, `_downsample` of `compute_positioning_gap` (`positioning/_compute.py`): an empty frame is no frame to sample.** The function keeps the first frame of each second. It now takes the first frame that holds something, by the helper above.

- **What goes wrong without it.** On SkillCorner the first frame of a second can be one in which the file shows nobody. The second then has no score, although its next frames hold everything. On four matches, 506 scored frames become 495, 354 become 352, 410 become 404 and 543 become 538.
- With the edit each match has its released frames again: 506, 354, 410 and 543 scored frames, and the same ones. On 1969492 one frame that is not scored has another reason, by rule 9a (section 7.3).
- A frame with a player row and no ball position stays in the sample, as a frame with no ball row does today. It gets its drop reason.
- `sample_fps` of 0 takes each frame, as today.

**Edit 9, the receiver model (`tracking/_receiver.py`): a candidate or an opponent with no position gives no lane pressure, no ranking and no training rows.** The lane pressure adds a term for each opponent in the corridor from the passer to the candidate. With a missing position no distance is in the corridor, so the sum is 0.0: a made value that reads as "nobody in the lane".
The model then fills the other missing features with the mean of its training.

- **What goes wrong without it.** The bridge makes the case on GS 10513: the model gives 1,246 rankings, 153 of them for a frame in which a player has no position, and 3 of them name that player. 54 passes with 552 training rows are in the same case.
- On GS 10506 and 10517 the case exists in the released frames: 452 and 389 rankings, and each one names a player with no position.
- A second input can be missing: the action's own start position. Then each candidate gets 0.0 today. This fault is in the released function too, and the edit closes it.
- With the edit:

| Match | Rankings: released / bridged with the edit | No ranking, a player has no position | No ranking, the action has no start position | Training rows: released / bridged with the edit |
|---|---|---:|---:|---|
| GS 10513 | 1,246 / 1,049 | 153 | 44 | 7,281 / 6,561 |
| GS 10506 | 1,806 / 1,290 | 452 | 64 | 9,790 / 7,290 |
| GS 10517 | 1,778 / 1,296 | 389 | 93 | 8,990 / 6,810 |
| DFL J03WMX | 1,376 / 1,357 | 0 | 19 | 6,720 / 6,720 |
| SkillCorner 1969492 | 1,611 / 1,610 | 1 | 0 | 7,320 / 7,320 |
| SkillCorner 1242274, 2054731, 1666921 | 1,585, 1,651, 1,522; the same with the edit | 0 | 0 | 7,310, 7,740, 6,930; the same with the edit |

- No other ranking changes its first name, and no training row that stays changes a value.
- The parts. (a) `_lane_pressure` gives missing where the passer, the candidate or an opponent on the field has no position. (b) `ReceiverModel.rank` gives its empty ranking if a candidate has no lane pressure. `scripts/_receiver_validation.py` skips such a pass already. `scripts/_rq_corpus.py` does not: part (f). (c) `prepare_receiver_training_data` leaves the pass out.
  (d) `geometric_proxy_receiver` gives `None` if a teammate has no position, because that teammate can be the receiver. The count: on GS 10513 this takes 45 of 990 names away, and none on the other matches. (e) The passer's own row counts as found only with a position. Otherwise the rule "leave out a teammate within 1 m of the release" does not start, and the
  passer, whom the file shows under another id, becomes a candidate.
  (f) `extract_played_passes` (`scripts/_rq_corpus.py`) gives an intercepted pass with an empty ranking no target, and the source word `no_ranking`. Today it falls back to the end point of the pass, under the word `end_xy_legacy`. That point is the interception: the leaked target that the model replaces.
  181 passes on 9 of the 10 GS matches of the sample have no ranking with parts (a) to (e) (156 on released frames). `lane_control` refuses the frame of 132, so these have no lane result in any case. 44 have no start position. On 5 the pass ends where it starts. These 49 have a lane result today: zeros, which read as "not blocked". Part (f) changes their target and their source word.
  **Part (f) needs edit 14.** `build_rq_pass_scores.py` gives the missing target to `lane_control`. Without the refusal of edit 14 the answer is zeros again, so the 49 passes would still say "not blocked". With both, they have no lane result.
- **What a user sees:** an empty ranking, or a `None`, where a name was. The bundled weights do not change. The next fit of the model gets a smaller training table, by the counts of the last column: that is on the list of the refit.

**Edit 10, `_time_remaining` (`causal/_confounders.py`): the end of a period comes from the frames.** `join_layer2_confounders` gives each spell `time_remaining_s`. The function takes the end of the period from the last spell of the table. It now takes the time of the last frame that holds something, by the helper above.
`join_layer2_confounders` has the frames already, so no signature changes.

- **What goes wrong without it.** On GS 10513, period 2, the absent player has no row from 2,005.9 s. No carrier is known after that, so there is no later spell. The last spell ends at 1,927.8 s and not at 3,305.1 s. 174 spells then say 1,377.2 s too little. Their frames are complete, and nothing marks the value. The column cannot be missing: `fit_propensity` raises on a missing value.
- **The older part of the fault.** The last spell is not the end of the period on released frames either. The edit adds one constant to each spell of a period. This is the repair of an older fault, and not an effect of a truth change:

| Match | Added in period 1 | Added in period 2 | Other periods |
|---|---:|---:|---|
| SkillCorner 1242274 | 28.0 s | 0.3 s | none |
| SkillCorner 2054731 | 11.2 s | 24.5 s | none |
| SkillCorner 1666921 | 15.0 s | 0.0 s | none |
| SkillCorner 1969492 | 53.1 s | 0.3 s | none |
| DFL J03WMX | 7.5 s | 7.2 s | none |
| DFL J03WN1 | 12.7 s | 3.9 s | none |
| GS 3815 | 141.9 s | 1.3 s | none |
| GS 10506 | 2.1 s | 3.4 s | no spell in periods 3 and 4 |
| GS 10513 | 62.8 s | 22.2 s | none |
| GS 10517 | 9.4 s | 0.9 s | no spell in periods 3 and 4 |

- **After the edit** the value is equal on released and on bridged frames for each of the 5,363 spells that both sides have, on the ten matches.
- **Why the author took the spells.** The plan of that cycle (`docs/superpowers/plans/2026-07-25-tf19-s64-signoff-package.md`) has the line and no reason for it. The spec asks for "time remaining" from "match context". The test has the name `test_time_remaining_is_measured_from_the_periods_own_maximum`: the value must not mix two periods.
  The frames keep that: each period has its own end. The function had the spells as its only argument, and that is the whole reason that I can find. It does not hold, because the caller has the frames.
- **The end is the last frame of the file, and not the whistle.** The file can stop some seconds before or after it.
- **The readers.** `causal/opportunities.py` names the column in `LAYER2_CONFOUNDERS`, the list of the design matrix. It computes nothing with it. `scripts/build_layer2_spells.py` and `scripts/run_signoff_power.py` call the join. Their tokens have `"join_layer2_confounders": "v1"`, and this becomes `"v2"`.

**Edit 11, `resample_frames` (`tracking/preprocess/_butterworth.py`): a row with no position is no sample.** The function puts each track on an even time grid. It interpolates over a gap of up to 0.5 s (`max_gap_seconds`), and it keeps only the grid points with a value. It now leaves out the rows with no position before it looks for the gaps.

- **What goes wrong without it.** On released frames a gap of the ball has no rows. On bridged frames it has rows with no position, and the function interpolates from a missing value.
  - On GS each lost row lies inside a gap of 0.47 s or less, which released fills: 32 rows on 10513 and 33 on 10517, at 5 Hz.
  - On SkillCorner each lost row lies at the edge of a gap longer than 0.5 s: 9 rows on 1242274 and 13 on 1969492. The grid time and the time of the last sample differ in their last bits there, so the function reads across to the missing value.
  - On DFL J03WMX no row goes out. No player row goes out on the five matches, and no value changes.
- **With the edit** no released row is lost on the five matches, and no value changes. On four of them the result is the released one. On 10517 there are 5,810 ball rows more, from the repaired extra time. On released frames the edit changes nothing.
- **The result holds only rows with a position.** A gap longer than `max_gap_seconds` and a player with no position at all have no row in the result. This is so today. The docstring and the CHANGELOG say it now.
- No function of the library and no script calls it, only tests and users.

**Edit 12, `with_stoppage_state` (`tracking/_stoppages.py`): with no spans, a missing ball state gives `unknown`.** Today it gives `live`, with `ball_state` as the source. This is the same missing state as in edits 1 to 3.

- **What goes wrong without it.** `training_frame_mask` keeps a frame with no state as a live one, so xShot and xCross can train on it. `stoppage_summary` counts it as live.
- **The readers need no edit,** because each one knows the word `unknown` already. The mask leaves such a frame out, and also the frames whose label time reaches it. The summary counts it under `frames_unknown`. `require_stoppage_state` only asks whether the column is there.
- **The word is `unknown` and not a missing value.** A missing value in this column stops `training_frame_mask` with a TypeError, on pandas 2.3.3 and on 3.1.2.
- **No result of this repository changes.** The loader passes `spans=None` for DFL only, and DFL has a state on each row (rule 9a). It passes spans for GS and SkillCorner.
- The size is 3 code lines in place of 2, and one sentence in the docstring. The edit ran as a patch beside the repository: the 43 tests of `tests/tracking/test_stoppages.py` pass with it on both pandas versions.

**Edit 13, `_period_bounds` and `_actions_with_tracking` (`coordination/_windows.py`): the first and the last frame of a period are frames that hold something, and a period with no such frame has no tracking.** `period_windows` and `possession_windows_from_actions` take the edges of a period from the first function. Today it takes the first and the last frame of the file. This is the rule of edit 10, so the library has one rule.

- **What goes wrong without it.** T1 keeps the empty frames of SkillCorner. The edges then move on all 30 SkillCorner matches of the sample: the end by 0.1 to 48.0 s (median 4.35 s over the 30 matches, the larger period of each, with more than 5 s on 14; median 1.35 s over the 58 period ends that move), and the start on 3 matches, 11.4, 10.9 and 2.0 s earlier. With windows of 120 s and a step of 60 s, 8 matches get one more window, and on 2 matches all windows of one half move (51 and 47).
- **With it** each window is the released one on the 47 matches. Released frames hold no empty frame, so the edit changes nothing on them.
- **Both functions need the rule.** `_actions_with_tracking` says which actions stand in a period that the frames cover. r4 changed `_period_bounds` only. Then the first function still counts a period whose frames all hold nothing, the second one does not have it, and the last possession of that period raises a `KeyError`. With one rule such a period is a period with no tracking: its actions get no window, and `CoordinationCoverageWarning` names it (ADR-111). Released frames give the same, because they do not have the period at all.
- None of the 47 matches has such a period. The docstring of `_actions_with_tracking` names GS 10510 and 10511, whose tracking stops after the second period. They are not in the sample, and I did not read them. The result does not depend on it: no frames and empty frames give the same windows and the same warning, and the test compares the two.
- The size is three code lines and one import, where one line goes, and one sentence in each of two docstrings. The edit ran as a patch beside the repository: four test files of the coordination pass with it on both pandas versions, 128 tests (127 pass, 1 is skipped).
- **Three other readers of the first or last frame of a period get no edit.** The grid of the coordination signals gets longer at its end, and no window reads that part. `validate_time_base` compares clocks, and the clock of an empty frame is right. The counter of the model integrity gate divides the number of frames by the seconds, and both now count the empty frames.

**Edit 14, the pass lanes (`tracking/_cover_shadows.py`): an action with no start position has no lane.** `add_cover_shadows` counts the receivers whose pass lane a defender blocks. Each lane starts at the start of the action. Where the action has none, the lane gives zeros today, and the row says "0 blocked receivers". This is the fault that edit 9 repairs in the receiver model.

- **The count, on the 47 matches.** DFL: 160 of 8,581 actions have no start position, and each one says 0. With the edit in place, the lane values of 139 of them go from 0 to missing: both values with `detailed=False`, and the count with `detailed=True`. 21 keep the 0, because no receiver is ahead of the ball. No other value of the six columns changes. No played pass is among them. GS: 732 of 14,385 actions. The public function gives them no value already, because the ball has no position there. SkillCorner: none of 46,023.
- **`lane_control` on its own** gives the same zeros, and it says "not blocked". `build_rq_pass_scores.py` calls it: 315 of 9,835 played GS passes have no start position. 288 have the zeros, and 27 are refused already.
- **Why here.** The check of this cycle compares `add_cover_shadows` on bridged and released DFL frames. It would sign these rows as equal.
- **The edit.** `lane_control` raises `IncompleteFrameError` where the passer or the receiver has no position. Its two callers catch this error already: the pass keeps its row with no lane result. In `add_cover_shadows`, its atomic twin and `cover_shadow_xfns` the two values that read the lanes go missing: `n_blocked_receivers`, and `max_single_defender_blocking_score` with `detailed=False`. The other values come from the frame and stay: the potential receivers, the blocking score, the threat share, and the defender of `detailed=True`. This is the rule of ADR-143 point 7: a value is missing where a row that it reads is incomplete. The 0 is true and stays in two cases. No receiver is ahead of the ball (21 of the 160). Or each defender marks a man, so nobody is left to block a lane: the function returns before it reads the start (none of the 160).
- **The size** is 5 code lines and one type. The build adds one sentence to the docstring of `add_cover_shadows`. No caller changes. The edit ran as a patch beside the repository: nine test files that read the lanes pass with it on both pandas versions, 174 tests.
- **One test said more than it showed.** `test_score_masks_non_finite_margins` says that a pass with a missing target is dropped from the calibration of the lanes. Its margin was 0.0, and it stayed in. With the edit the calibration drops a pass with a missing target or start, and the test asserts the missing margin. No fitted parameter set of the library changes.
- A pass that ends where it starts keeps its zero result. That is the documented rule of `lane_control`.

**No other calculation edit is in this cycle.** A further finding comes to the supervisor first, with its count and with what goes wrong without it.

## 7. The check for each provider

### 7.1 Committed tests

**The stored frames.** Before any converter goes, the released build functions write the frames of the three committed fixtures once: the DFL slice
(751 frames), the cut of SkillCorner 1886347 (811 frames) and the made GS match 99998 (440 frames). They go to `tests/datasets/bridge/`, with a README that
names the release (4.157.0), the commands and the tag, because the code that made them does not stay. The test compares `to_frames` with them, on each
column and each row. It names each rule of section 4 that makes a difference, and asserts its count. A difference with no rule fails.
The test also asserts the value of `FRAMES_FORM` beside these counts, with one comment: new counts need a new form. So the author of a later change of the bridge sees the constant when the counts move.

**The store (section 5.1)**, in `tests/scripts/test_typed_store.py`, on the same three fixtures:

- Each table comes back equal, with its schema and the metadata of each column, and `to_frames` gives equal frames.
- A second load does not call the reader. Four changes make it call the reader again: one byte in a raw file (same size, same date), a source file of the reader, a version, the list of tables.
- A cut file, a file with a damaged part and a temporary file of a stopped write are not read. The load gives the right tables and replaces the file. The first two warn.
- Two writers at the same time: both get equal tables, and the file that stays is whole.
- With no cache folder nothing is written. A folder that takes no write gives the tables and one warning.
- The imports of `silly_kicks/ingest/` that leave the package are the exact list of the key. The modules of the key outside `ingest` have their own exact lists: `_event_derivation.py` imports `_dfl_tables.py` and nothing else of the library that runs, `_dfl_tables.py` imports nothing of it, and the SkillCorner reader takes one constant from `spadl/skillcorner.py`. A new import fails the test until somebody puts its module in the key.

**What the fixtures cannot show** has its own small made table in `tests/test_bridge_frames.py`: an absent player (no row in the DFL slice), the repaired extra
time, a team with no keeper, a missing direction.

### 7.2 On held matches

The check runs before a converter goes. Its results go to `docs/research/bridge-frames/`: one table, and the
scripts that made them. With the tag v4.157.0, a later reader can then make the numbers again.

1. **The frame level, on the 47 matches of the standing sample** (10 GS, 7 DFL, 30 SkillCorner): each row, each column raw and after the preprocess
   step and the stoppage step, and the link of each action. **A difference with no rule of section 4 fails.** In a track that got a row with no position, only
   `accel*` and the three filter variances can differ. The pointer table must equal the released one in
   each column.
2. **The features, the models and the readers of section 6, on ten matches:** the seven of section 4, GS 10506, GS 10513 and SkillCorner 1969492. These are the matches with each known class: an empty frame, a ball row with no position, an absent player and the repaired extra time.
   The actions are the released ones. A feature that changes with no rule fails. A match of the 47 that shows a new class at the frame level joins this run.
3. **The corner functions, on the 47 matches.** The path is the one of the two corner drivers: `_match_rows` of `scripts/validate_corners.py` and `_snapshot_rows` of `scripts/build_corner_routines.py`, with the two bundled models.
   The direction of a changed first contact comes from the events: the player and the team of the next action.
4. **The other public functions that take frames, on five matches** (DFL J03WMX, GS 10513 and 10517, SkillCorner 1242274 and 1969492): the table of section 7.3.
5. **The proof of the causes.** Legs 1 to 4 run a second time with the truth changes taken out of the frames (section 7.4). **There, a result that differs fails.** The check script takes the rows out. The library gets no switch for it.
6. **The store, on the 47 matches.** The whole load runs once with a new conversion and once from the store. **The frames must be equal, or the leg fails.** The build also measures the whole load of one match of each provider three ways: with the conversion, from the store on disk, and from the store in memory.

Legs 1 to 5 ran for this spec. Leg 6 needs the built store. At the build, legs 1 to 5 run again with the built functions.

### 7.3 What changes, with cause, count and direction

The final rules ran as a throwaway function, in the released row order and with the edits of section 6. Edits 1 to 3 stood in as the state "alive", which has the same effect. Edits 9 and 10 had runs of their own. The features are 161 on SkillCorner and 164 on DFL and GS, the columns of xShot and xCross among them.
"Changed" means: the value differs by more than 0.001, or only one side has a value, or the word differs. No feature differs in the last bits only. The actions are the released ones.

**Frame level.** The 47 matches: 10 GS, 7 DFL and 30 SkillCorner, 68,989 actions. Each row that both sides have is equal, apart from the rules of section 4. No dtype differs. No link moves to another
frame. With the link step of today 7 actions get a link. With edit 6 none does (section 4.7).

| | GS, 10 matches | DFL, 7 | SkillCorner, 30 |
|---|---:|---:|---:|
| Rows that both sides have | 43,930,606 | 22,876,878 | 29,538,449 |
| New ball rows with no position (rule 8), for each match | 38,126 to 101,684 | 0 | 11,575 to 26,696 |
| New rows of an absent player (rule 9a) | 39,572 on one match | 97 to 1,853 for each match | 10 on one match |
| Rows that only released has (rule 9b) | 778 and 630 | 0 | 0 |
| After the preprocess step, outside the periods of rule 9b: rows with another `accel` | 13 | 203 | 22 |
| ... and rows with another filter variance (the largest of the three) | 0 | 2,723 | 150 |

The last two lines are in tracks that got a row with no position: the new row is a gap in the track. Keeper flags are equal on each row.

**DFL.** 0 links and 0 of 164 features change on both matches. After the preprocess step `accel` is
missing on 25 / 40 more rows, and the filter variances differ on 74 to 79 rows: an absent row (rule 9a) is a gap in the player's track. The truth is the
file: the player has no record in that frame, and released joined the track over it.

**SkillCorner.** 0 links change. 11 of 161 features change, all from one cause: the ball rows with no position (rule 8). The other 150 are equal to the last bit.

| Column | 1242274 (1,585 actions) | 2054731 (1,651) | 1666921 (1,522) | Direction, and the truth |
|---|---:|---:|---:|---|
| `obso_peak`, value to missing | 10 | 18 | 16 | A frame of the window has no ball position in the file. The value was a peak over the other frames. A made value goes to missing (ADR-143) |
| `pausa_temporal`, `pausa_composite`, value to missing with edit 4 (without it: the wrong zero) | 10, 10 | 18, 18 | 16, 16 | The same |
| `first_contact_time` | 258 | 197 | 199 | See below |
| the other first-contact columns: `confidence`, `x`, `y`, `velocity_change_ms`, `player_id`, `source`, `aerial_source` | 261, 257, 257, 252, 95, 61, 21 | 199, 197, 196, 191, 78, 42, 15 | 201, 196, 198, 196, 76, 43, 14 | See below |

**Gradient Sports.** 0 links change. 3815: 29 of 164 features change. 10517: 34 of 164 change. Two causes, A and B. GS 10506 has the same two causes, and the same 34 columns change: cause A on 3 to 192 actions, and cause B on the 452 actions with a known direction now. There `n_defensive_credits` changes on 87 actions, 4 of them to missing.

A. Ball rows with no position (rule 8). The file has the frame and gives the ball no position. Released has no ball row there. So a function took the frame for
one without a ball, and gave a value of its base model. The truth is the file: a value that needs the ball is not known, so it is
missing (ADR-143). Each "to missing" below is a made value that goes.

| Column | 3815 (1,432 actions) | 10517 (1,802) |
|---|---:|---:|
| `obso_peak`, value to missing | 70 | 100 |
| `pausa_temporal`, `pausa_composite`, value to missing: the input is missing / the wrong zero that edit 4 turns into missing | 93: 23 / 70, of the 70 are 23 on released frames too | 204: 36 / 168, of the 168 are 103 on released frames too |
| `obso_actual`, `obso_optimal`, `obso_epv_source`, `pausa_spatial`, value to missing | 23 each | 36 each |
| `ghost_gk_x`, `ghost_gk_y`, value to missing | 53 | 93 |
| `gk_pitch_control_share_weighted`, `off_ball_xt_team`, `off_ball_xt_opponent`, `off_ball_xt_diff`, `space_created_m2`, `space_denied_m2_opponent`, value to missing | 53 each | 85 each |
| `pitch_control_at_target__spearman`, value to missing | 44 | 65 |
| `run_value_target`, value to missing | 2 | 4 |
| `run_value_disruptive_sum`, `n_valued_disruptive_runs`: the runs that had such a value go out of the sum and out of the count | 7, 7 | 18, 18 |
| `ghost_gk_source`, from `computed` to `incomplete_frame` | 53 | 93 |
| `first_contact_time` | 275 | 228 |
| the other first-contact columns: `confidence`, `x`, `y`, `velocity_change_ms`, `player_id`, `source`, `is_aerial`, `aerial_source` | 283, 274, 275, 251, 101, 71, 47, 29 | 243, 227, 227, 214, 88, 69, 31, 21 |

B. The direction of the repaired extra time (rule 9b), 10517 only. Released knows no direction for the 393 actions of periods 3 and 4.

| Column | 10517 | Direction, and the truth |
|---|---:|---|
| `n_defensive_credits` | 46 | 35 actions get the credits that the rule gives (0 before), 11 go from 0 to missing because the actor has no position. Periods 1 and 2 give 335 credits on 1,393 actions, so 0 on 393 actions was no count; it was "direction not known" |
| `defensive_credit_plus`, `defensive_credit_net`, `defensive_credit_minus` | 40, 40, 11 | The same actions |
| `ghost_gk_source`, from `direction_unresolved` to `goal_end_unresolved` | 389 | The direction is known now. The keepers have no position, so there is still no ghost |
| `space_opponent_source`, from missing to `resolved` | 389 | The opponents are known now. The space value itself stays missing, because the players have no position |

**The first contact: the direction.** The contact detector handles each unbroken part of the ball's track alone: a gap splits the track (`_segments`). Released frames do not show
the gaps, so it joined the track over them. Two truths:

1. **The ball's track.** The detector reads the ball's speed 0.12 s on each side of a contact. Where the file gives no ball position in that time, nobody saw the contact.
2. **The events.** The first contact after an action is made by the action's player or by the next action's player.

| | 1242274 | 2054731 | 1666921 | 3815 | 10517 |
|---|---:|---:|---:|---:|---:|
| Contacts in the match, released / bridged | 3,845 / 3,785 | 3,569 / 3,503 | 3,550 / 3,480 | 4,216 / 4,111 | 4,728 / 4,598 |
| ... of these with a gap within 0.12 s, released / bridged | 75 / 0 | 52 / 0 | 48 / 0 | 126 / 21 | 173 / 35 |
| First contacts that agree with the events, released / bridged | 1,130 / 1,140 | 1,140 / 1,134 | 1,042 / 1,048 | 882 / 891 | 746 / 740 |
| Wrong becomes right / right becomes wrong | 28 / 18 | 19 / 25 | 21 / 15 | 33 / 24 | 18 / 24 |

In the same order, 9 / 8 / 8 / 18 / 18 actions lose their first contact and 12 / 7 / 6 / 11 / 3 get one.

By truth 1 the bridge is right: 474 contacts that nobody saw become 56. By truth 2 there is no clear direction: 119 actions become right and 106 become wrong. The other
changed contacts move by 0.13 to 0.2 s (median), because the detector now simplifies each part of the track alone, and no longer the whole period.

**Gradient Sports 10513 and SkillCorner 1969492: the matches with an absent player in play (rule 9a).** No link changes. On 10513, 87 of 164 features change on 1,262 actions. 163 actions link to a frame that holds the
substitute's row with no position, and 44 more to a frame whose ball has no position.

| Columns, 10513 | Value to missing | Frame with an absent player (rule 9a) | Only the ball has no position (rule 8) |
|---|---:|---:|---:|
| `ghost_gk_x`, `ghost_gk_y`, `gk_pitch_control_share_weighted`, the three `off_ball_xt_*` (and `ghost_gk_source`: `computed` to `incomplete_frame`) | 201 | 157 | 44 |
| `space_created_m2`, `space_denied_m2_opponent` | 197 | 153 | 44 |
| `pitch_control_at_target__spearman` | 190 | 150 | 40 |
| the three `reachable_area_*`, `n_attackers_behind_line` | 157 | 157 | 0 |
| `actor_reachable_area_m2` | 148 | 148 | 0 |
| `obso_peak`. It reads the frames from 3 s before the action to 1 s after. Each of the 147 windows holds a frame of one of the two kinds | 147 | not split | not split |
| the five columns of the blocked pass lanes | 141 | 141 | 0 |
| `obso_actual`, `obso_optimal`, `obso_epv_source`, `pausa_spatial` | 104 | 87 | 17 |
| 23 columns that read the defending team: its shape, its back line, its graph, the keeper's reachable area, the receiver's zone | 87 | 87 | 0 |
| `nearest_defender_distance`, `pressure_on_actor__andrienko_oval` | 79 | 79 | 0 |
| 13 columns that read the attacking team: its shape and its graph | 70 | 70 | 0 |
| the four columns of runs before the action | 66, 66, 55, 55 | all | 0 |
| `packing_goal_threat`, `run_value_target`, `n_disruptive_runs` | 44, 14, 11 | 44, 12, 11 | 0, 2, 0 |

The other columns of 10513:

- `run_value_disruptive_sum` and `n_valued_disruptive_runs` change on 24 and 31 actions: a run with no value goes out of the sum and out of the count.
- `pausa_temporal` and `pausa_composite`: 104 values go to missing, and the wrong zero that edit 4 turns into missing stands on 46 actions, 3 of them on released frames too.
- The nine first-contact columns change on 18 to 229 actions, by rule 8 as on the other matches.
- Two words change on 4 actions, the four of the player who came on. `space_opponent_source` goes from missing to `resolved`, and `press_commitment_source` from `unlinked` to `no_pressing_defender`,
  because that player has a row now. No number comes with them.
- xShot and xCross: 74 of 786 values go to missing. DAS: 106 to 110 of about 1,000. The frame domains: `gkdv` has 1,665 eligible frames for 1,969, and rest defense 30,008 for 34,006, each lost frame to the reason
  `no_possession`.

On 1969492, 57 of 161 features change. One action links to a frame with an absent player. It loses its value in 45 features, xShot and xCross among them, and in DAS, and its word in `ghost_gk_source` changes. The frame domain of rest defense has 13,776 eligible frames for 13,781, and the one of `gkdv` has the same 735.
The 11 other features are the 11 of the table for SkillCorner, with the same cause (rule 8): `obso_peak` and the two pausa scores on 19 actions, the first-contact columns on 18 to 224.

The truth is the file. It says that a player was on the pitch, and it does not say where. So a value that needs each player of the frame, or that needs the ball carrier, is not known (ADR-143, ADR-144 point 4). This does not show
that the released values were wrong: the evidence for that is small (section 4.7).

**The corner functions.** They ran on the 47 matches, through the code of the two corner drivers, with edit 7. SkillCorner 1666921 is not in the sample. It has one corner, and nothing changes on it.

| | SkillCorner, 30 matches | GS, 10 | DFL, 7 |
|---|---:|---:|---:|
| Corners / of these direct | 105 / 63 | 87 / 69 | 57 / 53 |
| First contact, changed time: to another value / to missing | 13 / 0 | 9 / 2 | 0 |
| ... nearer to the next action / farther | 8 / 5 | 7 / 2 | 0 |
| First contact, changed player: to another / to missing | 6 / 0 | 3 / 2 | 0 |
| The player is the one of the next action, released / bridged | 38 / 39 | 11 / 10 | 4 / 4 |
| First contact, changed team: to another / to missing | 3 / 0 | 3 / 2 | 0 |
| The team is the one of the next action, released / bridged | 69 / 72 | 40 / 38 | 36 / 36 |
| Target time, changed value | 12 | 4 | 0 |
| Source of the target time, changed word | 0 | 2 | 0 |
| Run vector, changed value, because the target time moved (7 of the 69 direct GS corners have no vector on either side) | 8 of 63 | 4 of 62 | 0 |
| Routine with the highest weight, changed | 2 of 63 | 0 | 0 |
| Number of shots, number of goals | 0 | 0 | 0 |
| Corners whose window holds a frame where the ball has no position | 0 of 105 | 34 of 87 | 0 of 57 |

No value goes from missing to a value. The direction against the events: SkillCorner gets better in the player (one corner) and in the team
(three corners). GS gets worse in the player (one corner) and in the team (two corners): two contacts go to missing, because the ball has no position beside them. The counts are small.
Edit 7 reaches 7 corners, the ones of GS 10506 and 10517 in extra time, and no other. Released gives them no vector because it knows no direction there. The bridge knows the direction, and edit 7 keeps the vector missing.

**The cause of each of the 24 changed corners** (`corner_cause.py`; it takes out one truth change at a time). The cause is always the ball rows with no position: T1 on SkillCorner, T2 on GS. With these rows out, 0 corners change. With T3 or T4 out, the same 24 change. No edit moves one.

| The way | SkillCorner, 13 corners | GS, 11 corners |
|---|---:|---:|
| A gap of the ball outside the window, or at its first 0.2 s, cuts the track. The detector simplifies each part alone, so the points of the simplified line lie elsewhere. A light contact then moves by 0.06 to 0.2 s, or one appears or goes before the old one | 13 | 7 |
| The released contact is the first or the last sample beside a gap. The released track jumps over the gap, and the detector reads the jump as a touch. The bridge has no such contact | 0 | 4 |
| An absent player (T3), the repaired extra time (T4), an edit of section 6 | 0 | 0 |

So a SkillCorner window holds no gap, and its contact still changes: the cut is 1.1 s or more before the kick, or after the window. This is the detector's own rule: a gap splits the track into parts (`_segments`).

**The team of the first contact on GS: the five changes.** The team is right when it is the team of the next action.

| Match, period, kick | Released | Bridged | What happens |
|---|---|---|---|
| 10513, 1, 591.9 s | 2.24 s after the kick, right | 0.03 s, wrong | No gap in the window; the last one ends 2.3 s before the kick. The new contact is the taker's own kick. The next action is a clearance by the other team at 0.94 s, so the released contact was not that one either |
| 10517, 1, 501.2 s | 0.57 s, right | 0.63 s, wrong | No gap in the window; the last one ends 1.9 s before the kick. The contact moves by two frames, and another player is the nearest one there. The released contact named the player of the next action |
| 3831, 1, 594.1 s | 4.44 s, right | none | The released contact is the last sample before a gap that starts at 4.50 s. The next action is at 1.47 s |
| 3831, 2, 1,116.8 s | 4.07 s, wrong | none | The same: the gap starts at 4.14 s and lasts past the end of the window |
| 3823, 1, 2,928.0 s | 1.63 s, wrong | 1.50 s, right | No gap in the window; the last one ends 2.7 s before the kick |

**`first_contact_in_window` looks across a gap.** It takes the first contact of the list that names a player, from the kick to 6 s after it. It reads no frame, so it does not know that the ball was out of sight for a part of the window. The 28 GS windows with a gap, outside the extra time with no player positions (`corner_gap.py`):

| First contact on bridged frames | Windows | The team is the one of the next action |
|---|---:|---:|
| after a gap | 15 | 10 |
| before the gap | 7 | 3 |
| none | 6 | |
| for comparison: a contact in a window with no gap | 47 | 25 |

In all 15 the ball is out of sight at the kick or one frame after it. The frames do not say whether a touch was missed in the gap.

**A limit of this check:** the time of a corner is its event time. On SkillCorner that is the first possession after the corner, by design. On DFL it is before the kick in the frames. Section 7 of `2026-10-16-tf46-corner-offence-design.md` holds the rule for each provider.

**The open item on corner windows is a Gradient Sports item.** 6 of the 34 corners of the last line are in the extra time with no player positions. The other 28 are of 79. This is the same count as on released frames: the same windows then held no ball
row, and now they hold a ball row with no position. 5 of the 11 changed corners are in such a window. No SkillCorner and no DFL corner is in this class.

**xShot, xCross and DAS.** They ran on the seven base matches. xShot and xCross: 0 changed values. DAS: 0 values change by more than 1.2e-13.

**The other public functions, five matches** (SkillCorner 1242274 and 1969492, GS 10513 and 10517, DFL J03WMX), and some on one to three more. T1 to T4 are the truth changes of section 7.4.

Equal on the five matches: the territorial defense, the keeper identity, the restart coordinates, the pre-shot goalkeeper context, the goalkeeper decision, the shape graphs of all frames, and the two arms of GKDV (60 frames for each match). In the report of the territorial defense, 12 of the 107 dropped frames on 1969492 have another reason: `missing_frame` is now `incomplete_frame` (T3). Its table is equal.
The training rows of xShot and xCross are equal on four matches. The checks of the time base, the source of the ball's height and the keeper clamp find no new problem.

| Function | Match | What changes | Cause | Edit, or why none |
|---|---|---|---|---|
| `compute_positioning_gap` | four SkillCorner matches | Without the edit 2 to 11 of the 354 to 543 scored frames go out. With it none does | T1 | **Edit 8** |
| the same | 10513; 1969492; J03WMX | No carrier is known, so the source says `unresolved_geometry`: 264 of 1,265 rows, 1 of 912, 1 of 1,169. Scored frames on 10513: 63 to 54 | T3 | No: the answer is not known |
| The receiver model: rankings, names, training rows | 10513, 10517, 10506 and others | The table of section 6 | T3, and 4.157.0 frames too | **Edit 9** |
| Causal spells: `time_remaining_s` | 10513 | 174 of 450 spells say up to 1,377.2 s too little | T3 | **Edit 10** |
| Causal spells: the number | 10513 | 525 to 450 | T3 | No: no carrier is known, so there is no spell |
| the same | 2054731; 1666921 | 525 to 527; 464 to 466. The bridge ends two spells at an empty part of the file, and a new one starts after each. Two `end_time` and two durations differ | T1 | No: the same reason as in the next row |
| the same | 1242274; 1969492 | 483 on each side; 537 to 538. The file shows nobody for 20.9 s and 9.8 s inside one spell. The bridge ends the spell there, and a new one starts after it. On 1242274 released cut that spell at 30 s, so the next one now starts 7.2 s earlier. On the other 482 and 537 spells one `end_time` and one duration differ | T1 | No: nobody knows who had the ball, so the new form is right |
| Causal spells | 3815, 10506, 10517, J03WMX, J03WN1 | Nothing: 584, 662, 604, 537 and 518 spells on each side, and each column is equal | | |
| Coordination, player pairs | 10513 | To missing: 800 of 6,070 rows, and 2,348 of 15,330 rows by phase. Another value: 10 rows. New: 48 rows | T3 | No: the series of the absent player has a gap, and a window that it cuts too short has no value |
| Coordination, team tables | 10513 | To missing: 124 of 734 windows. Another value: 2 windows, whose series is shorter | T3 | No: the same |
| Coordination, player phases | 10513; J03WMX | 10513: 1,364 of 17,756 rows to missing, 22 another value, 402 new rows. J03WMX: `coord_on_pitch_s` on 24 of 21,660 rows, 2.2 s at most | T3 | No: the same |
| `add_cover_shadows` | The 7 DFL matches | `n_blocked_receivers` and `max_single_defender_blocking_score`: from 0 to missing on 139 of 8,581 actions, which have no start position | None: an older fault | **Edit 14** |
| Coordination, windows | The 30 SkillCorner matches | Without an edit the last window of a period ends later on each match, by 0.1 to 48.0 s, and on 3 matches the first one starts earlier, by 2.0 to 11.4 s. With it no window changes on the 47 matches | T1 | **Edit 13** |
| Coordination, tables | The 30 SkillCorner matches | With edit 13 the tables are equal on 29. On 1969492 the share of detected rows changes, on 2 to 39 rows, 0.003 at most | T3 | No: the player is absent |
| `compute_collective_variables` | 10513; 1969492; J03WMX | To missing: 39,572, 10 and 142 team rows | T3 | No: the shape of a team with an unknown player is not known |
| Possession windows from frames | 10513; 1969492 | 1,153 to 984. The start of one window | T3 | No: no carrier is known |
| Rest defense, and its ghosts for the keeper and the outfield | 10513 | To missing: up to 69 of 591 rows. Scored frames of the ghosts: 571 to 504 | T3 | No: a needed row has no position |
| GKDV ghost frames | 10513 | Scored frames: 1,966 to 1,662. In the provenance table 5,064 dropped frames name another `defending_team_id`. All of them now have the reason `no_possession` (before: 4,105 `ball_far_from_attacked_goal`, 959 `stride_skipped`) | T3 | No: the same. With no known possession both teams are candidates, and the table keeps the first one. The column means nothing on such a frame |
| GKDV and rest defense, the reason of a dropped frame | all but DFL | Another word for the same frame: `ball_row_missing` is now `ball_coordinates_missing` | T1, T2, T4 | Edits 1 and 2 |
| Training rows, the keeper's ghost | 3815, 10517, 10513 | 12,489 to 8,599, 12,453 to 7,777, 12,576 to 6,810 | T2, T3 | No: see below |
| the same | 1242274, 1969492 | The same size (8,607 and 8,599; 8,056 and 8,058), but other frames: the sample takes each tenth frame, and the empty frames count. Of the shared rows, 13 of 1,616 and 5 of 673 have another speed of the line or of the team, or none, because the frame before them in the sample is another one: 0.75 m/s at most | T1 | No: each row is right, and no row is lost |
| the same; the outfield ghost | J03WMX; 10513; 1969492 | Keeper: 12 of 10,472 rows go out, and 4 rows lose two speeds. Outfield: 68,968 of 630,836 and 56 of 246,428 | T3 | No: an incomplete frame is no training row (ADR-143) |
| Training rows, xShot and xCross | 10513 | 13,319 to 11,679; 7,487 to 6,903 | T3 | No: no carrier is known |
| VAEP features with frames | 10513; 1969492 | To missing: 77 to 87 actions in nine columns; 1 to 3 actions | T3 | No: the nearest defender is not known |
| `compute_ghost_gk` | 10517; 10513 | To missing: 70,412 and 48,210 rows | T2, T3 | No: the model reads the ball |
| `slice_around_event` | all but DFL | More rows: 28, 37, 6,437 and 3,437 | T1 to T4 | No: they are the new rows |
| `link_actions_to_frames_elastic` | 1242274, 1969492 | The links are equal. `n_candidate_frames` differs by 1 on 19 and 6 actions | T1 | No: it is a count for diagnosis |
| `resample_frames` | 1242274, 1969492, 10513, 10517 | 9, 13, 32 and 33 ball rows of 487,370 to 720,252 rows go out, at 5 Hz | T1, T2 | **Edit 11** |

**Why no spell starts in a frame with a missing position.** A spell starts in a frame with a known carrier. A frame that holds a player with no position has no carrier (ADR-143). The ten matches hold 162,679 such frames, 39,572 of them on GS 10513, and no spell starts in one. So the search for the nearest player at the start of a spell (`_pressure_at_entry`) never meets a missing position.

**The training rows of the keeper's ghost on GS.** They lose 31 to 46 in 100. The ball of the lost frames has no position. Released had no ball row there, and it made a training row without the ball. An incomplete frame is no training row (ADR-143), so the loss is the rule and not a fault.
The bundled model was fitted on such rows. The next fit reads fewer rows, and the CHANGELOG says so.

**Rows with no position in the functions that give frames back.** `frames_back.py` ran each of them on 80 s of bridged frames of GS 10513, with 1,438 ball rows and 1,741 player rows with no position.

| Function | Does a row with no position stay in the result? |
|---|---|
| `interpolate_frames`, `smooth_frames`, `derive_velocities`, `apply_plausibility_guard` | Yes. `interpolate_frames` gives a position to a row in a gap of 0.5 s or less, which is its task: 152 of 71,432 ball rows on GS 10513, 224 of 101,684 on 10517, and none on 1242274, 1969492 and J03WMX. No loader calls it |
| `play_left_to_right`, `orient_frames_to_ltr`, `orient_frames_to_ltr_by_geometry`, `filter_extratime_frames`, `with_stoppage_state` | Yes |
| `derive_team_in_possession`, `derive_goalkeepers`, `zero_velocity_if_unavailable`, `apply_keeper_identities_to_frames` | Yes |
| `compute_ghost_gk`, `compute_xshot_occurrence`, `compute_xcross_attempt` | Yes |
| `build_ghost_frames`, `build_restdefense_ghost_frames`, `impose_defending_keeper_dose`, `impose_rearguard_dose` | Yes |
| `slice_around_event` | Yes, inside its windows |
| `resample_frames` | **No.** It gives rows with a position only (edit 11) |

### 7.4 The proof of the causes

The bridge changes the rows for four reasons. These are the four truth changes of this cycle:

| | The truth change | Rule | Taken out in the second measure |
|---|---|---|---|
| T1 | SkillCorner: a frame in which the file shows nobody is in the table | 8 | The ball rows with no position |
| T2 | GS: a frame whose ball has no position has a ball row | 8 | The same |
| T3 | A player whom the codes put on the pitch, and whom the file does not show, has a row | 9a | These rows |
| T4 | The repaired extra time of GS 10506 and 10517 has its direction, and the ball has its position | 9b | The direction and the ball rows |

I ran each leg of section 7.2 again with the four taken out (`form2.py`, `corner_path_f2.py`). **Each result is then the released one.** So each difference of section 7.3 has one of the four causes, or it comes from an edit of section 6.

| Leg | Matches | Result with the four taken out |
|---|---:|---|
| Frame level: rows, order, links | 47 | 96,345,933 rows equal. 1,408 rows of released are not in the tables (section 4.3). No link moves |
| Features: 161 on SkillCorner, 164 on DFL and GS (this measure has the four columns of xShot and xCross too) | 10 | 0 changes, and none in the last bits |
| xShot, xCross and DAS; the frame domains of `gkdv` and of rest defense | 10 | 0 changes; the same frames and the same drop reasons |
| The corner path: the windows, the run vectors, the routines, the player pairs, the outcomes | 47 (249 corners) | Each output table is exactly equal, with the released library |
| The other public functions | 5 | 169 of 205 tables are equal. The other 36 give the frames back, or one value for each frame row. They differ only in the columns of rules 10 to 14. On 10517 three of them also lack the 630 rows of section 4.3 |

Six columns of the frames still differ in this measure, and no result reads the difference: `ball_state` (rule 10), `visibility` (rule 11), `z` (rule 12), `is_goalkeeper_source` (rule 13), and `speed` with `speed_source` (rule 14). Two diagnoses show it in their counts:
`validate_velocity_regime` counts another `speed_source` (before edit 5), and the coordinate check of 10517 reads 630 fewer rows. The corner path is also a control: the same comparison finds 24 changed corners with the four changes in.

## 8. The old converters go

The owner's choice of 2026-12-15: one form of frames remains, and the tests build frames through the bridge.

### 8.1 What "safe" needs

For each of the three providers, all five before its converter goes. Deletion is the last code step.

1. The check of section 7.2 passed for that provider, and the stored frames of section 7.1 are written and green.
2. No library code and no script needs the converter after the loader moved (8.2). A name that is still used stays or moves (8.3).
3. Each rule of the old converter tests has a test in `tests/ingest/` or in the bridge tests, or the old test moves (8.4).
4. The committed check compares with the stored frames, not with the converter.
5. The converters of Metrica and kloppy stay, with their tests.

An item that is not safe goes to the supervisor with the file, the caller and what breaks.

### 8.2 What goes

| File | What goes | What stays |
|---|---|---|
| `silly_kicks/tracking/sportec.py`, `silly_kicks/tracking/skillcorner.py` | The file | Section 8.3 |
| `silly_kicks/tracking/gradientsports.py` | `convert_to_frames`, `EXPECTED_INPUT_COLUMNS` | `add_gradientsports_player_ids` and its report |
| `silly_kicks/tracking/direction.py` | `finalize_orientation`: its two callers in the library are the DFL and GS converters | `orient_frames_to_ltr_by_geometry`, `require_et_direction` and the rest |
| `silly_kicks/providers/sportec/parse.py` and its `__init__.py` | `parse_dfl_tracking`, `shape_tracking_to_native`, the type `SportecTrackingBronze`, and the private code that only they use (the positions parse, the ball-state step, their constants) | The match information and the events: the DFL actions still use them. The import of `_SECTION_TO_PERIOD` also stays, although no code in the file uses it then: the lakehouse reads it there (`docs/PRIVATE_CONSUMERS.md`), and a test holds it |
| `silly_kicks/tracking/__init__.py` | The submodule names `sportec` and `skillcorner` | `gradientsports` |
| `scripts/_loader_databricks.py` | `load_matches`, `_convert`, `_native_team_id` | The rest: the xT and keeper scripts use it |
| `scripts/calibrate_tracking_defaults.py` | The choices `databricks` and `auto` of `--source` | `--source pining`, so each documented command still runs |
| `scripts/probe_action_context_baselines.py` | The file: one run on 2026-05-01 wrote the committed slim fixtures, and nothing starts it | The fixtures `action_context_slim/*`. The three skip messages name the tag `v4.157.0` as the place of the generator |
| `scripts/measure_rc4_orientation.py` | Its docstring names `finalize_orientation`; the words change | The script |

**Names with no use after this go in the same commit** (the supervisor, 2026-12-15; the owner can keep a name). The CHANGELOG lists them under "Removed".

- `SPORTEC_TRACKING_FRAMES_COLUMNS`, `SKILLCORNER_TRACKING_FRAMES_COLUMNS` and `GRADIENTSPORTS_TRACKING_FRAMES_COLUMNS`: three public names for the schema of a converter's
  output. Each is another name for `KLOPPY_TRACKING_FRAMES_COLUMNS` or `TRACKING_FRAMES_COLUMNS`, and those two stay.
- The value `on_disagreement="blank"` of `orient_frames_to_ltr_by_geometry`, with its warning category `OrientationDisagreementWarning`. The GS converter was the only caller. One value is then left,
  so the parameter goes too. The signature after it:

  ```python
  orient_frames_to_ltr_by_geometry(frames, *, home_team_id, source="", game_id=None, on_missing_home="raise", copy=True)
  ```

  It does what `on_disagreement="reflect"` (the default) does today. Its callers after this cycle are the Metrica converter and `silly_kicks/mcp/server.py`. Neither passes `on_disagreement`.

**Two of the names are in the gate of `AGENTS.md`.** `tests/fixtures/agents_md_invariant_inventory.json` requires the words `GRADIENTSPORTS_TRACKING_FRAMES_COLUMNS` and `finalize_orientation` in
`AGENTS.md`. Its field `dropped_with_owner_approval` lets an entry go. The owner approved it for these two words, and for no other (2026-12-15). The field works on a whole entry, so the build divides each of the two entries:

- The dropped word gets an entry of its own, with `"dropped_with_owner_approval": "the owner, 2026-12-15"`. The gate reads the field as true or false, so a text with the date works as the `true` of the one older case does.
- The other words stay required: `_cast_to_declared_schema` and `IntCastingNaNError` in `tracking-frame-nullable-ids`, `orient_frames_to_ltr_by_geometry` in `tf23b-geometric-backstop`.

**The place that the rule moved to becomes a required word.** The check of each period's direction is in the typed readers now: `anchor_periods` in `silly_kicks/ingest/_anchor.py`, with its tests in `tests/ingest/test_anchor.py`. The entry `tf23b-geometric-backstop` gets the word `anchor_periods`, and
the sentence in `AGENTS.md` names it. One step is needed for it. A test asserts that each required word stands in the old `CLAUDE.md` of the pinned commit, and `anchor_periods` is newer than that file. So the word goes in a new optional field, `moved_to`. `test_per_invariant_completeness`
asks for the words of both fields. The test on the old file asks for `required_tokens` only, as today.

The new text of the frame-LTR line (the part on the DFL extra time): "the keepers check each period's direction: `anchor_periods` in the typed readers (ADR-142), `orient_frames_to_ltr_by_geometry` on other frames (ADR-035); a missing `home_team_start_left_extratime` fails loud (ADR-010)."

The build repeats the search for names with no caller after the deletion, and each further name goes to the supervisor first.

### 8.3 What moves

| From | To |
|---|---|
| `skillcorner.py`: `geometry_rate_gate`, `GeometryGateReport`, the off-pitch count and their limits | A new module, `silly_kicks/tracking/frame_checks.py` |
| `skillcorner.py`: the warning for rows far off the pitch, and the warning for a team with 0 or more than 2 keepers | The same module, as `validate_off_pitch_rows` and `validate_keeper_count`, in the form of the other `validate_*` functions: a diagnosis, and one warning |
| `gradientsports.py`: the call of `validate_gk_position_clamp` (keeper held at 27.5 m) | The function stays where it is, in `tracking/utils.py` |
| `sportec.py`: `_resolve_output_convention` | `tracking/kloppy.py`, its only user |
| `gradientsports.py`: `EXPECTED_INPUT_COLUMNS` | `scripts/regenerate_gs_et_native_gk.py`, its only user. The script makes the fixture `gs_et`, which the typed reader's tests read |

The loader calls the three warnings after `to_frames`: the rows far off the pitch on SkillCorner, the clamp on GS, as today, and **the keeper count on all three providers**. Released GS has a
warning of its own for a match in which no player is a keeper (`add_gradientsports_player_ids`). The loader no longer calls that function, so without this the warning would be lost. On the 47 matches it gives no false warning:
each of the 94 teams has a keeper with a row, 93 teams have one and one team has two (`keeper_count.py`).
`to_frames` gives no warning.

### 8.4 The tests

| Test file | Class | What happens |
|---|---|---|
| `tests/test_tracking_sportec.py` (7) | tests the DFL converter | Goes. Shape, bounds and ball rows: the stored-frames test. Direction: `tests/ingest/test_anchor.py` (`test_the_home_keeper_corrects_a_mirrored_period`). The report of the converter: the subject is gone |
| `tests/test_tracking_gradientsports.py` (10) | tests the GS converter | Goes. Shape, dtypes, bounds: the stored-frames test and the loader's id-form test. The flag against the keepers: `test_gs_tables.py` (`test_a_disagreement_in_a_read_with_no_events_file_has_no_direction` and the swap tests). Extra time with no flag: `test_a_period_with_no_provider_direction_takes_the_keepers_direction` |
| `tests/tracking/test_skillcorner_builder.py` (12), `test_skillcorner_pitch_dims.py` (5) | test the SkillCorner converter | Go. Scale, ball z, clock, ids, schema, direction: the stored-frames test. Pitch size: `to_frames` on the pitch of 100 x 65 in `tests/test_bridge_frames.py`, and the typed reader's damaged-file test for a missing size. `assume_standard_pitch`: the subject is gone (no caller but tests) |
| `tests/tracking/test_skillcorner_gk_roster_trust.py` (4) | tests the converter | The native keeper is used, also in a part of a match: the bridge tests. The count warning moves to the tests of `frame_checks`. The keeper derived from the positions: the subject is gone (4.6) |
| `tests/tracking/test_skillcorner_s1_gate.py` (6), `test_skillcorner_within_pitch_invariant.py` (5) | 5 test the gate, 6 the converter | Become `tests/tracking/test_frame_checks.py`, on the module of section 8.3 |
| `tests/tracking/test_adapter_extra_time_orientation.py` (5) | tests the DFL and GS converters | Goes. The rule is in `tests/ingest/test_anchor.py` (periods 1 to 4) and `test_gs_tables.py` |
| `tests/tracking/test_finalize_orientation.py` (6), two tests of `test_point_reflection_invariance.py` | test `finalize_orientation` | Go. Two rules stay and move to `test_orient_by_geometry.py`: a text period reads as its number, and the turn negates a velocity |
| `tests/tracking/test_orient_frames_to_ltr.py` (1 of 13) | compares with the DFL converter | That test goes; 12 stay |
| `tests/test_tracking_converter_preprocess_kwarg.py` (6) | tests `preprocess=` through the GS converter | Moves to the Metrica converter, which has the same argument |
| `tests/tracking/test_gradientsports_player_ids.py` (3 of 16), `test_gradientsports_player_ids_e2e.py` (1) | 13 test the id function | 13 stay. The end-to-end join and the owner-run test take their frames from `read_gradientsports_match` and `to_frames`. The two tests on the form of the home team id: the subject is gone (the typed ids are text) |
| `tests/regressions/extratime/`: `_builders.py`, `capture_goldens.py`, `test_et_guard_parity.py`, `test_rt_no_regress.py`, `test_real_et_roundtrip.py` | cases for each converter | The DFL and GS tracking cases go, with `golden_gs_tracking_rt.parquet` and `golden_sportec_tracking_rt.parquet`. The three GS tests on match 10517: `test_gs_tables.py` (`test_the_extra_time_window_of_10517_with_no_events_file_has_no_certain_direction`). The Metrica and event cases stay |
| `tests/test_tracking_cross_provider_parity.py` (3) | needs frames | The DFL, SkillCorner and GS frames come from the fixtures through `to_frames` |
| `tests/test_tracking_realistic_fixtures.py` (5 of 12 and two cases of one more) | tests the DFL and GS converters | Those go. The rule for a player off the pitch: `tests/ingest/` keeps the position and the bridge scales it (a made table). The Metrica and kloppy tests stay |
| `tests/tracking/test_builder_kloppy_parity_e2e.py` (2 of 3), `test_builder_event_anchored_gate.py` (1) | need SkillCorner frames | The comparison with kloppy and the ball height read the open match 1886347 through `to_frames`. The check of the ball against the events uses the same match and its events |
| `tests/tracking/test_xshot_occurrence_real_data.py` (1), `tests/tracking/test_action_context_real_data_sweep.py`, `tests/test_tracking_real_data_sweep.py` | need frames | GS frames come from the made match 99998 or from the owner's local folder, through `to_frames`. The tests on lakehouse rows: below |
| `tests/providers/sportec/`: `test_parse_port_parity.py` (2 of 6), `test_parse_positions_array.py` (1), `test_parse_single_pass.py` (1), `test_parse_hardening.py` (8 of 14) | test the DFL tracking parse | Go, with the two golden files of the tracking parse. The positions: `test_dfl_tables.py` (`test_t4_frame_positions_are_reflected_and_speed_is_native`). The ball state: the typed reader refuses a value that is not 0 or 1 |
| `tests/scripts/test_loader_orientation.py` (9) | tests the conventions of the build functions | Replaced by the test of section 5 |
| `tests/scripts/test_loader_skillcorner_native.py` (12), `tests/calibration/test_loader_pining.py` (3) | test the functions of section 5, point 6 | Parquet against JSON lines, detection, ball z, the clock, an empty prefix, a repeated frame: `test_sc_tables.py` (`test_forms_b_and_c_give_the_tables_of_form_a`, `test_a_repeated_record_goes_to_tracking_repeats_and_never_moves_its_periods_bounds`) and `test_gs_tables.py`. The game id, the place of the action and its frame, and the cap move to the loader's new tests |
| `tests/scripts/test_loader_databricks_batch.py` (1), one test of `tests/calibration/test_loader_databricks.py`, one of `tests/test_scale_guards.py` | test `load_matches` | Go. The other tests of the file stay |
| `tests/scripts/test_script_class_switches.py` (1), `tests/test_tracking_kloppy.py` (2) | match the text of a message that names a converter that goes | Stay, with the new text (section 10, point 4) |
| `tests/tracking/test_orient_by_geometry.py` (3 of its tests) | test `on_disagreement="blank"` | Go. The rule (a disagreement gives no positions) is in `test_gs_tables.py` (`test_a_disagreement_in_a_read_with_no_events_file_has_no_direction`) |
| `tests/test_tracking_schema.py` (2), `tests/tracking/test_gk_identification.py` (4) | test the three schema names | The test of the GS id dtypes stays, on `TRACKING_FRAMES_COLUMNS`. The others go: the same file tests the fact on the two names that stay |
| `tests/test_reflection.py`, `tests/tracking/test_point_reflection_invariance.py` (the velocity test of the schemas) | read the schema names in a list | Stay, with the two lists on the names that stay |
| lists: `tests/fixtures/agents_md_invariant_inventory.json` (section 8.2), `tests/invariants/conftest_id_scalar.py`, `tests/invariants/link_population_registry.py`, `tests/test_public_api_examples.py`, `tests/id_gate/*.txt`, `tests/_scale_guarded.py`, `tests/scripts/test_script_population_call_graph.py`, `tests/scripts/test_no_private_library_import.py`, `tests/tracking/test_public_surface_tf23.py`, `pyproject.toml` (one line), `.test_durations` | name a thing that goes | Their entries go |
| `tests/tracking/test_keeper_position_reader_gate.py` | the list of the modules that name the keeper flag, by path | The entries of the files that go are taken out, and `bridge.py` gets one with its reason |
| comments: `tests/regressions/extratime/README.md`, `tests/spadl/test_gk_fallback_integration.py`, `tests/tracking/test_line_breaking.py`, `tests/tracking/_mirror_entries/misc.py` | name a converter or a schema name that goes | Stay, with the name that stays, or with the release of the old one |

**The tests on lakehouse rows** (one committed, four that only the owner can run):

| Test | Its rule | Where the rule is held after this |
|---|---|---|
| `test_tracking_realistic_fixtures.py::test_sportec_lakehouse_derived_round_trips` (committed) | DFL frames have the columns and the bounds | The stored-frames test on the DFL slice |
| `test_tracking_real_data_sweep.py::test_idsse_real_data_sweep` | The same on a real sample | The same test, and section 7.2 on seven whole DFL matches |
| `test_action_context_real_data_sweep.py::test_idsse_action_context_sweep` | The bounds of `add_action_context`, link rate 0.95 | Stays, as a committed test: its frames come from the DFL slice through `to_frames` |
| the same file, `test_idsse_pre_shot_gk_pipeline_smoke` | The keeper columns exist, and are missing on actions that are no shot | The same |
| the same file, `test_idsse_off_ball_context_lakehouse_smoke` | The run and line-break columns have values | The same |

### 8.5 What a user outside this repository does

The typed readers take the files of the provider: `read_dfl_match`, `read_skillcorner_match`, `read_gradientsports_match`, then `to_frames`. A user who holds only a
table of rows, and no files, has no converter for these three providers after this cycle. The release 4.157.0 keeps the old one. The CHANGELOG says both, under
"Removed".

## 9. Not in this cycle: the detection flag of Gradient Sports

Rule 11 fills `visibility` on GS. `DETECTION_AWARE_PROVIDERS` stays `{"skillcorner"}`, so the provider gates do not take the GS flag into account, and
the bundled models see what they saw in training. One reader has no provider test: `_tracking_gk_xy_detected` (`tracking/_gk_geometry.py:215`). It runs only when a caller
gives `distrust_native_origin=True` to `resolve_restart_geometry`. No caller in the library or in `scripts/` does. With that argument on GS, the origin of a goal kick now
comes from a detected keeper, where it was the rule point. This is accepted with no edit.

No calculation reads the `visibility` of the ball (by a reading of the code). A run with only the flags changed gives 0 changed links and 0 changed features on each of
the three SkillCorner matches.

The GS fix is a debt of the refit cycle, by the owner's word of 2026-11-20. It has three parts: the list, the new input columns, and the masks of xShot and xCross.

## 10. Documents

1. **ADR-145, "The bridge from the typed tables to the calculations".** It holds the rules of section 4, the reading of a missing ball
   state, the reason for the released SkillCorner time and when it ends, the store and its key, the end of the three converters, and the two amendments below.
2. **ADR-142 point 11, new wording.** "The calculations read the common tables through one bridge (`silly_kicks.bridge`, ADR-145). What
   moves is a provider, one at a time, and the tracking frames move before the actions. A calculation keeps its signature. In each step
   the results on released and on bridged input are compared, and each change is listed with its rule." The owner sees this sentence at
   the commit gate.
3. **ADR-144 point 4, narrowed.** New wording: "An absent player gets a row in each frame that holds a player record, identified or
   not." The reason: on SkillCorner the broadcast often shows no player. The old contract would add 324,521 to 435,778 rows to a match of
   about 1,000,000 rows, all in frames with no player. Such a frame stays visible by its ball row (rule 8). The cost: a calculation cannot
   see from the frames which players are missing there. `tracking_absent` still says it. The owner sees this sentence at the commit gate.
   The contract also asks for `on_pitch` true on the added row. The 20 columns have no such column, so the frames carry no mark until
   `on_pitch_view` comes.
4. **Documents that name a converter:** `docs/context/orientation.md`, `providers.md`, `trained-models.md`, `velocity-fov.md`, `tracking-features.md` (the line on the nullable ids, and its first line, "native Sportec + Gradient Sports adapters"); `docs/c4/architecture.dsl` (two lines, and one
   container for the bridge); `AGENTS.md` (the ingest line, the frame-LTR line, the line on the nullable ids; point 5); `NOTICE:130`; the category in `tracking/_warnings.py` (it goes, section 8.2); the docstring examples in `atomic/spadl/utils.py`,
   `spadl/utils.py`, `tracking/schema.py` and `tracking/utils.py`; the messages in `corners/_encode.py`, `tracking/_action_orientation.py`, `tracking/_provider_visibility.py`,
   `tracking/kloppy.py`, `scripts/_corpus_visibility.py` and `scripts/materialize_tc3_frames.py`. The docstring of `tracking/metrica.py` explains four parameters with "As in `tracking.skillcorner.convert_to_frames`".
   It gets the four explanations itself. The comment at `scripts/_coordination_corpus.py:534` names `geometry_rate_gate`, which stays but moves (section 8.3): the comment gets the new place.
5. `docs/context/ingest.md` (the bridge and the store) and `corpus-drivers.md` (the form of the frames in each token, and the store beside the prefetch cache). `scripts/README_calibration.md` and `docs/howto/corpus-drivers-runbook.md` name `--source databricks`: they
   keep the Databricks variables for `--xt-corpus-source databricks` only.
   **`AGENTS.md` has 28,220 bytes, and its ceiling is 28,228.** With the drafts of the three changed lines it has 28,220 bytes. The ingest line names the bridge in place of "no calculation reads it yet".
   The frame-LTR line names `anchor_periods` in place of `finalize_orientation`, and the line on the nullable ids loses `GRADIENTSPORTS_TRACKING_FRAMES_COLUMNS`. No other required word is lost.
6. **`CHANGELOG.md`, the breaking changes by name:** the three converters and each public name that goes with them (section 8.2). Under "Removed" also stand the parameter `on_disagreement` of `orient_frames_to_ltr_by_geometry` and the category `OrientationDisagreementWarning`: a call with `on_disagreement="reflect"` raises from then on; no converter for a caller who holds only a table of rows;
   no keeper derived from the positions on SkillCorner (section 4.6); the `speed_source` label of Metrica and kloppy with `preprocess=` (edit 5); no link to an empty frame (edit 6); the missing scores of pausa (edit 4);
   no run vector for a corner whose attacking team has a player with no position (edit 7); no ranking and no training rows of the receiver model
   where a position is missing (edit 9); the seconds left in the period, now to the last frame (edit 10); each training table that changes (section 7.3): the receiver model on GS; the keeper's ghost on GS, which gets smaller; the keeper's ghost on SkillCorner, which keeps its size and takes other frames; the outfield ghost; xShot and xCross on GS 10513; `resample_frames` gives no row for a long gap and for a player with no position (edit 11); the coordination windows of a file with empty frames start and end at a frame that holds something (edit 13); no count of blocked receivers for an action with no start position (edit 14); `lane_control` raises `IncompleteFrameError` for a passer or a receiver with no position, where it gave zeros (edit 14); `with_stoppage_state` with no spans gives `unknown` for a missing ball state (edit 12).
7. **`TODO.md`:** a change of the bridge row, and two new rows. The exact text is a file beside this spec for the supervisor. It is a proposal until the owner approves it.
8. **Research numbers.** Committed numbers in `docs/research/` that read a changed column were made on the frames of their time. This cycle makes none of them again. The list is below. Whether one of them is made again, and when, is the owner's decision. Until the owner's word no document gets a line about it.

The list comes from a reading of each script. I did not run one of them on the new frames.

| Study in `docs/research/` | Script | Corpus | What it reads that this cycle changes |
|---|---|---|---|
| `tf19_signoff_power` | `build_layer2_spells.py`, `build_gkdv_arm_values.py`, `run_signoff_power.py` | 64 GS | `time_remaining_s` (edit 10), the number of causal spells, the scored frames of GKDV. The only result that reads `time_remaining_s` |
| `tf19_instrument_responsiveness` | `build_tf19_instrument_responsiveness.py` | 64 GS, 108 SkillCorner, 7 DFL | The ball carrier, the scored frames of GKDV |
| `tf19_pr3b`, `tf19_pr3b_xs_v2` | `validate_xs_probe.py` | 64 GS | The ghost frames of GKDV |
| `tf19_entanglement` | `validate_xshot_causal.py` | 64 GS, 108 SkillCorner, 7 DFL | The causal spells |
| `xcross_causal` | `validate_xcross_causal.py` | The three providers | The causal spells |
| `tf60_layer3_construct_validity` | `build_tf60_layer3_arm_values.py` | 64 GS, 108 SkillCorner, 7 DFL | The scored frames of the ghosts of rest defense (571 to 504 on GS 10513). ADR-089 rests on this study |
| `gs_keeper_clamp` | The labels of `train_ghost_gk.py` | 179 matches of the three providers | The training rows of the keeper's ghost. The limit of 27.5 m itself is in the raw data and does not change |
| `tf19_pr2` | `train_xcross_attempt.py` | The training corpora of xCross | The training rows |
| `tf24_stage1_confirmation` | `check_stage1_argmax.py` | 179 matches of the three providers | The ball carrier |
| `tf24_stage2_refresh` | `calibrate_tracking_defaults.py` | 64 GS, 108 SkillCorner, 7 DFL | The tracking features of the actions, with the cover shadows of edit 14. No constant of the library comes from this run |
| `box_constant_delta` | `measure_box_constant_delta.py` | 179 matches of the three providers | The training rows of the keeper's ghost and of xCross |
| `f1b_float32` | `measure_f1b_feature_delta.py`, `validate_receiver_widening.py` | 179 matches of the three providers; 10 public matches for the receiver | The training rows of the models, the receiver model |
| `position_only_variants` | `compare_position_only_variants.py` | The training corpora of the ghost, xShot and xCross | The training rows |
| `ball_contact_detection` | `measure_ball_contact_validation.py` | 966 matches of the three providers | The first contacts |
| `corner_routines` | `validate_corners.py` | 909 SkillCorner, 7 DFL, 327 StatsBomb | The corner windows and the run vectors |
| `cover_shadow_rq1`, `pass_risk_calibration`, `cover_shadow_sigma_lambda_retune` | `build_rq_pass_scores.py` and the two `validate_` scripts | 64 GS | The frames of the passes, the receiver model. The first and the third also read the lanes of passes with no start position (edit 14; 288 of 9,835 passes on the ten GS matches of the sample) |
| `cover_shadow_identity` | `measure_cover_shadow_argmax_agreement.py` | 3 GS | The frames of the passes |
| `das_native_parity` | `validate_das_native_parity.py` | 980 matches of the three providers | DAS in a frame with an absent player |
| `tf56_positioning` | `build_tf56_positioning_validity.py` | 966 matches of the three providers | The scored frames of the positioning gap |
| `tf58_team_coordination` | `validate_team_coordination.py` | GS and DFL | The coordination tables |

`covariate_invariance` names `time_remaining_s` in its list "not measurable by this driver". It computes no value of it, so it does not change. `shape-graph-positions` reads the shape graphs of 20 SkillCorner matches, and these tables are equal in the check.
`gk_decision_construct_validity` (875 SkillCorner matches), `skillcorner_keeper_origin` (108) and `tf57_elastic_scoring_tuning` (3 DFL) read functions that are equal in the check: the goalkeeper decision, the restart coordinates and the elastic links on DFL. The check has two SkillCorner matches for the first two, and not the whole corpus.
`skillcorner_s1_event_validity` reads the two off-pitch rates of the SkillCorner gate, which keep their values (section 5, point 3). `adr028_rc4_orientation`, `tracking-compute-perf` and `data_repairs_l1_proof` are records of one release, before and after, and are not made again.

I looked at each folder of `docs/research/`. The 23 that this section does not name above read no column that this cycle changes:

- **StatsBomb or Wyscout only (10):** `sb360_coverage`, `sb360_cross_blocked`, `sb360_licensed_coverage`, `territorial_defense_construct_validity`, `territory_counterfactual_construct_validity`, `territory_ranking_census`, `tf52_team_kpi_reliability`, `tf53_match_outcome_calibration`, `tf63_ximpact`, `xsuccess_vaep_adjusted`.
- **Events only (1):** `gs_input_convention` counts the shots of 64 GS matches. Its script reads the actions and no frame, and the actions do not change in this cycle.
- **The keeper value xT-GK (3):** `xtgk_possession_value` and `xtgk_v2_construct_validity` read lakehouse tables. `xtgk_comparability` is a report of version 1, and its script is no longer in the repository.
- **No number from frames of this library (5):** `pressure-conditioning`, `research-batch-2026-10`, `skillcorner_corpus`, `trained_artifact_integrity`, `pr5_platform_atol` (built probes).
- **Own input (3):** `tf60_ghost_gk_in_possession_validity` reads committed fixtures. `gk-observability` reads raw public SkillCorner files with its own script. `ghost_gk_spread_aggregates` is about the stored form of one model file.
- **One record of one release (1):** `cross-definition` counts events, and its table of moved links compares two releases with scripts that are not in the repository.

## 11. Tests and the order of the build

Each step starts with its failing test. The test files run by path. No step runs the suite or a test directory.

| Step | Test that fails first | Then |
|---|---|---|
| 1 | `tests/test_bridge_frames.py` (new): one test for each rule of section 4 on small made tables. Also: text ids; the input is equal before and after; StatsBomb and Wyscout refused by name; a row with no team has no direction; a missing `fps`; a period with no direction; an absent row has the state of its frame; a turned SkillCorner period gives the released bits; a team with no keeper gets none; the order of the rows for each provider | `silly_kicks/bridge.py` |
| 2 | The stored frames are written with the released code. Then the test of section 7.1, one for each provider; 0 SkillCorner times differ in a bit | fixes in the rules |
| 3 | `tests/gkdv/test_engine.py` and `tests/restdefense/test_counterfactual.py`: a frame with a ball row and no state stays and is counted; a frame with no ball row drops; a dead state drops. `tests/tracking/test_xshot_occurrence.py`: a missing state keeps the row | edits 1 to 3 |
| 4 | `tests/tracking/test_pausa.py`: a missing peak, a missing optimum, a missing actual value; a peak of exactly 0 | edit 4 |
| 5 | `tests/test_derive_velocities.py`: the label where a speed is written, where none is left, `unavailable`, and a table with no label column | edit 5 |
| 5a | `tests/test_tracking_utils_link.py`: an action whose nearest frame is empty stays unlinked; it links to the next frame within the tolerance when there is one; a frame with a player row and no position stays a candidate; a frame with only a ball that has a position stays one; a table with no ball or position columns. `tests/tracking/test_frame_checks.py` (new): the helper on a player row, a ball row with and with no position, and a table with no such columns. `tests/tracking/test_space_creation.py`: one action near an empty frame, and the family still runs | the helper, and edit 6 |
| 5b | `tests/corners/test_encode.py`: a team with known direction and no position has a missing vector (today: 42 zeros); one player of 11 with no position in one snapshot, the same; a player with no row changes nothing | edit 7 |
| 5c | `tests/positioning/test_compute.py`: the first frame of a second holds nothing, and the next one is sampled; a frame with a player row and no ball position stays in the sample with its reason; a second with only empty frames has no sample | edit 8 |
| 5d | `tests/tracking/test_receiver_features.py`: the lane pressure is missing for a passer, a candidate and an opponent with no position (three cases), and for an action with no start position; a complete frame gives today's value. `tests/tracking/test_receiver_model.py`: `rank` gives the empty ranking; the training table leaves the pass out; the proxy gives `None`; the passer's row with no position, and the same player at the release under another id, who is no candidate. `tests/scripts/test_rq_corpus_deleak.py`: an intercepted pass with an empty ranking has no target and the word `no_ranking`, also when the pass ends where it starts | edit 9 |
| 5e | `tests/causal/test_confounders.py`: the existing `test_time_remaining_is_measured_from_the_periods_own_maximum` calls `_time_remaining` with the spells alone, so it gets frames too. Its frames end with the last spell of each period, so its three values stay, and it still shows that two periods do not mix. New cases: a period whose last spell ends long before its last frame; a period whose last frames hold no player row and no ball position; two periods with their own ends | edit 10 |
| 5f | `tests/tracking/test_preprocess_butterworth.py`: a gap of rows with no position of up to 0.5 s is filled; a longer one stays a gap, and the samples at its two edges keep their rows; a player with no position gives no row | edit 11 |
| 5g | `tests/tracking/test_stoppages.py`: with no spans, a missing state gives `unknown`; a known state, and a call with spans, give today's result | edit 12 |
| 5h | `tests/coordination/test_windows.py`: an empty frame before the first and after the last frame that holds something moves no edge, for `period_windows` with and without a length and for `possession_windows_from_actions`; a frame with a player row and no position is an edge; a period with only empty frames gives the windows and the warning of a period with no frames | edit 13 |
| 5i | `tests/tracking/test_cover_shadows.py`: `lane_control` raises for a passer and for a receiver with no position; with no start position the two lane values are missing and the other values equal the ones of the action beside it, with `detailed` off and on, and in `cover_shadow_xfns`; with no receiver ahead of the ball the 0 stays, and also where each defender marks a man. `tests/atomic/tracking/test_cover_shadows_atomic.py`: the twin. `tests/calibration/test_cover_shadow_objective.py`: a pass with a missing target has a missing margin | edit 14 |
| 6 | `tests/tracking/test_frame_checks.py`: the gate and the two warnings on their new module | the moves of section 8.3 |
| 7 | The loader tests of section 5: the id form; the gate (a match just over the limit stays refused when ball rows with no position are added); the cap; the stoppage columns; the label on each player row; the three warnings | DFL, then SkillCorner, then GS |
| 7a | `tests/scripts/test_typed_store.py` (section 7.1) | `scripts/_typed_store.py`, the keyword `store` of the build functions, `.gitignore` |
| 8 | The tests of section 5 on the form: in a driver's token, in a stage's token, and in a stored tree. The tests of section 5 on the name of a tree | `for_each`, the sources, `_stages.py`, the two writers and three readers of a tree, the drivers |
| 9 | | The check on held matches (7.2), with the built function |
| 10 | Each rule of section 8.4 has its new test green | **The deletion of section 8, one provider at a time** |
| 11 | | The documents |

A test that states how pandas reads a value runs on pandas 2.3.3 and on pandas 3.1.2 before CI.

**The steps that can be reviewed alone.** The commit stays one. But most steps do not need the others, so a reviewer can read them one at a time:

- **Steps 1 and 2, the function.** Nothing calls `to_frames` yet. The stored frames are the measure.
- **Steps 3 to 5i, the fourteen edits.** Each one stands alone, with its test, but for two points. Edits 8, 10 and 13 also need the helper of step 5a. Part (f) of edit 9 needs edit 14: between step 5d and step 5i a pass with no target still says "not blocked". On the released frames of the three providers nine of them change no result. Edit 4 changes the wrong zeros of pausa on GS. Edit 5 changes a label of Metrica and kloppy. Edit 9 takes rankings away where a position is missing today. Edit 10 adds a constant to `time_remaining_s` in each period. Edit 14 takes the wrong zeros of the pass lanes away on DFL.
- **Step 6, the moves of code.** No result changes.
- **Step 7, one provider at a time.** This is the step that changes results. Section 7.3 is its measure, and section 7.4 is the proof.
- **Step 7a, the store.** It touches `scripts/` only. No result depends on it, and section 5.1 says everything that a reviewer needs.
- **Step 8, the form of the frames in the tokens.** It touches `scripts/` only.
- **Step 10, one provider at a time.** It only takes code away.

**The end of the cycle, each step by name.** The repository guards once, by path. The list of the id gate for each repaired function
(edits 1 to 14). The reviews of the build by A and B. `/final-review` and `/c4`. One full CI run of the finished tree on a throwaway
branch, with the owner's word for that push. Then the commit gate: one commit, with the owner's word. The owner sets the release number there: public names go away.

## 12. Choices for the reviewers to test

1. **The conditions of one provider in the bridge (sections 4.1, 4.2 and 4.5).** The clock, the order of the rounding and the order of the rows are each on for SkillCorner only. Without them, results change with no gain in truth.
2. **The typed ball and label in the repaired extra time (section 4.3).** The other form blanks a known ball to match a converter that could
   not know it.
3. **The form of the frames as an attribute of the source, checked in `for_each` (section 5).** The other forms are a rule on the source code, which misses
   a wrapper, and a new version in each driver by hand.
4. **One rule for a row: the bridge keeps each row that the file gives, also where the mark says "off the pitch" (section 4.7).** The other form drops such a row. It
   needs the mark in the frames, so it belongs to `on_pitch_view`.
5. **The empty frame is left out at the link step and at one sampler, not in each reader and not at the bridge (edits 6 and 8).** A repair in `add_space_creation` alone leaves the made zeros in ten other columns. A bridge without these frames
   hides the gaps in the ball's track again, and the made peaks of `obso_peak` come back.
6. **The key of the store reads the whole content of each raw file, at each load (section 5.1).** Size and date would cost nothing, but they miss a changed file that kept both. The price is 0.5 s at most.
7. **One store file for a match, replaced when its key is old (section 5.1).** The other form has one file for each key. Nothing would then clean up the old ones, and two versions of the code would not replace each other's store.
8. **A store that does not take the write gives a warning, and not an error (section 5.1).** The tables of the load are right without it. An error would stop a run on a read-only cache folder, which works today.
9. **The end of a period is its last frame that holds something (edits 10 and 13).** The last frame of the file can be empty: 3.2 s later on SkillCorner 1242274. The whistle would be the best end, but the function has no events of that kind for each provider.

## 13. Evidence

Library pin: 696 files of the release 4.157.0. pandas 3.1.2. The scripts and their results are in `D:\Temp\refactor-c6\bridge\`, with
copies on the DGX in `~/refactor-c6/fmt/s3/bridge/`. The final rules are in `bridge_final.py`; the older scripts are the prototype and its parts.

| Script | sha256, first 16 | Results | Used in |
|---|---|---|---|
| `bridge_final.py` r1, r2 | `3af038dc7e695924`, `746ce05e6a8936a8` | `fin1/` (r1: 7 matches, 4 modes), `f47/` (r2: 47 matches, frame level) | sections 4, 6 and 7.3: the final rules |
| `bridge_final.py` r3, r4 | `0c0bb0a5e56cc451`, `c40e5d441822a6be` | `fin2/` (r3: GS 10513 and SkillCorner 1969492; the models of the 5 matches), `fin3/` (r4: the features of the 5 matches) | section 4.7: with the link step of today |
| `bridge_final.py` r5, with `wayc_patch.py` | `9a5c309829ac017e`, `b25c986cf6cd4d73` | `fin4/` (the 5 matches), `fin5/` (the three base matches) | sections 4.7 and 7.3: with edit 6 |
| `links_wayc.py` | `a4ea4549f733930e` | `wc1/` | section 6, edit 6: the links |
| `carrier_loss.py`, `dfl_absent_state.py` | `c06ab7eb29865560`, `69ace64a298919ce` | `cl1/` | section 4.7, the ball carrier |
| `why_10513.py`, `words_10513.py`, `peak_window.py` | `04aa3a1e99849091`, `a1562f9af41ddbf3`, `f35b8feee9c26fbb` | `abc1/why_10513.json`, `en1/` | section 7.3, GS 10513 |
| `et_rows.py` | `0e5ccba25d03e05d` | `abc1/*.et.json` | section 4.7, the rows of periods 3 and 4 |
| `contact_truth.py` r3 | `6000655117ae941e` | `ct3/` | section 7.3, the first contact |
| `bridge_windows.py` | `cb9d391a959d1e52` | `win1/` | section 4.1 |
| `derived_keepers.py` r2 | `a374fc2a60043cda` | `derived_keepers.json` | section 4.6 |
| `bridge_absent_state.py` | `085d8f3c783a4e10` | `abs1/` | rule 9a, the state |
| `gs_extra_time.py` | `c250645b47ead572` | `gs_extra_time.json` | section 5, point 5 |
| `bridge_cost.py`, `bridge_partial.py` | `3c115dffd289418e`, `728afabcc0ea3eff` | `cost2/`, `part1/` | section 5, the cost |
| `ball_state_count.py` | `5d151012e059bf9e` | `bs1/` | section 6, the 19 calls |
| `bridge_bits.py` | `486ec7f596cda467` | `bits1/` | section 4.2 |
| `bridge_ablate.py` r1, r3 to r6 | `b5625d8d60913086`, `f6725475c9aa0ed7`, `c9cf972b304ed2bc`, `ddaf0b0f55c7dca9`, `f085c39a5e07bd10` | `ab1/` to `ab7/` | sections 4.2, 4.5 and 9: one part at a time |
| `bridge_facts.py`, `bridge_proto.py` r1, r2 | `6f147142d1944182`, `f0fe2cd7c4364724`, `f10f932ef3e7d78f` | `facts1/`, `p1/`, `fam1/` | section 4, the row counts. r1 of the prototype is only on the DGX |
| `bridge_small2.py`, `bridge_630.py` | `32e6d647d89b51d3`, `1045b6323f0f13d3` | `small2.json`, `c630.txt` | section 4.3 |
| `bridge_credit.py` | `6779ac8117e912ad` | `credit.txt` | section 7.3, the defensive credits |
| `bridge_order.py` | `7ee11962317d9000` | `ord1/` | section 4.5 |
| `link_new.py`, `absent_cause.py`, `absent_cause2.py` | `23f9c829a4384539`, `341e536673e8f229`, `4b577cd4b41dbcec` | `ln1/`, `abc1/` | section 4.7 |
| `only_a_blocks.py` | `89598314a45df21d` | `blk1/` | section 4.3, the rows that only released has |
| `gs_words.py` | `43ce7726a6fc0b8f` | `words1/` | section 7.3: the words, and the wrong zeros of edit 4 |
| `f1.py` with `edits.py` | `a858b54df0e14e79`, `39336d5e80a863bf` | `f1/frm/` (47 matches), `f1/res/` (the features, the models and the domains of ten matches) | section 7.3: the rules and the edits of r3, in the released row order |
| `families_rest_f1.py`, `families_more_f1.py` | `7bb1fae967cd3ca5`, `d55b2345fbd42abb` | `f1/fam/` (5 matches) | section 7.3: the other public functions |
| `corner_path_f1.py`, `sample_loss_f1.py` | `cf29ad4b42af42a9`, `97d89914690d8f2c` | `f1/cor/` (47 matches), `f1/sam/` (1242274), `f1/sam2/` (2054731, 1666921, 1969492) | section 7.3, the corners; section 6, edit 8, with the edit |
| `sample_loss.py` | `c0e7cff814f9cf90` | `sl1/` (the same 4 matches) | section 6, edit 8, without the edit |
| `keeper_count.py` | `07084052ed2eabe3` | `kc1/` (47 matches) | section 8.3, the 94 teams |
| `stoppage/with_stoppage_state.patch`, `dry_run.py` | `6724b5ce39a45bd3`, `0b66a75dab13d56a` | beside the spec | section 6, edit 12 |
| `b_points.py`, `coord_bounds.py` | `efa9d9c666f7d4fe`, `c0a1d6fecfee1430` | `bp1/` (47 matches), `cb1/` (the 30 SkillCorner matches) | section 6, edit 13; section 7.3 |
| `b_points2.py` | `23fa123baea6aca0` | `bp2/` (9 GS matches) | section 7.3, the row of GKDV: the 4,105 and 959 rows and their reason with the edits. `bp1/` gives `ball_row_missing` for the same rows, because that run had no edit 1 |
| `b_points3.py` | `b494c0a62ba469b0` | `bp3/` (9 GS matches) | section 6, edit 9, part (f) |
| `bounds/period_bounds_r5.patch` | `81d9a258bb974300` | beside the spec; tests by path | section 6, edit 13. The runs `bp1/` and `cb1/` had `bounds_patch_plugin.py` (`2e4766634cfefca1`), which changes `_period_bounds` only. No match of the sample has a period with only empty frames, so the second function changes nothing there |
| `no_start.py`, `no_start_control.py` | `63699c7481312784`, `cdb064f49cf612ec` | `ns1/` (47 matches) | section 6, edit 14 |
| `no_start_edit14.py` | `948597e53ff961b0` | `ne14/` (the 7 DFL matches) | section 6, edit 14: each column before and after the edit |
| `treename/tree_name.patch`, `hash_cost.py` | `75f8a99a3149c36a`, `4a1ea0adaab5f37d` | beside the spec; one stored tree of 13.3 GB | section 5, the name of a tree |
| `lane_start.patch` | `79424aae3c46c34f` | beside the spec | section 6, edit 14 |
| `receiver_check_r4.py` with `edits_r2.py` | `5ad3adf353996a86`, `635751a66f3866cb` | `rc4r/` (8 matches) | section 6, edit 9 |
| `spells_check.py` | `fcdc48bd7957a268` | `sp1/` (10 matches) | section 6, edit 10; section 7.3: the causal spells |
| `resample_check_r2.py`, `resample_where.py` | `06231d9d91ba91ee`, `ebbad225e8212f0b` | `rs2/` (5 matches), `rw1/` (4) | section 6, edit 11 |
| `corner_cause.py`, `corner_gap.py` | `8652b3d53efb75f7`, `e178309150c27f9f` | `cc1/` (the 19 matches with a changed corner), `cg1/` (10 GS) | section 7.3: the cause of each changed corner, and the gaps in the windows |
| `frames_back.py`, `frames_back_r2.py`, `interp_check_r2.py` | `5d93e838d5aa2146`, `8ed29c47da925703`, `45cfcec232e131b4` | `fb1/` (10513), `ic2/` (5) | section 7.3: rows with no position in the functions that give frames back |
| `key_cost.py`, `bridge_store.py` | `7861edc2a7cbe0f9`, `d8036d1950751e99` | the table of section 5.1, `store1/` | section 5.1 |
| `form2.py`, `form2_r2.py` | `4ef02521556ec910`, `bfed3b0752751145` | `f2/`, `f2o/`, `f2m/`, `f2et/` | section 7.4 |
| `families_rest_f2.py`, `families_more_f2.py`, `corner_path_f2.py` | `5a4e34240df6a8fc`, `d6427a0a689212bb`, `a88f72ee40d56309` | `f2fam/` (5 matches), `cpf2/` (47 matches) | section 7.4 |
| `order_look.py`, `check_left.py` | `a04073539048d6e3`, `4bf7968972cf570f` | `ord2/`, `cl2/` | section 4.5 |
| `called.py` | `1776efb9ff8f47c6` | `cal/` (SkillCorner 1242274) | which functions ran |

**What is not measured.** 64 of the 203 public functions that take frames did not run on their own in the measure of section 7.3:

| Group | Functions | What ran in their place |
|---|---:|---|
| One-column forms in `tracking.features`: the team shape, the defensive line, the keeper's reach, the reachable areas, OBSO, the expected threat off the ball, the pressure on the target, DAS and the ball carrier at the action | 21 | The kernel, through `run_tracking_features` |
| One-column forms in `atomic.tracking.features` (13), and its `compute_defensive_credits` | 14 | The same kernels on the standard actions |
| Pitch control: the index, the batch forms and the form at points | 4 | `add_pitch_control` |
| `get_das`, `get_xc`, `estimate_das_cost`, `compute_obso_surface` | 4 | `add_das`, `add_obso` |
| GKDV: the two probes, `provenance_to_targets`, `select_gkdv_scored_frames` | 4 | The frame domain and the ghost frames |
| Keepers and identity: the two functions that write a resolved identity into the frames, `derive_goalkeepers`, `keeper_detection_mask` | 4 | `resolve_keeper_identities`. The bridge does not call `derive_goalkeepers` (section 4.6) |
| Calibration: `enrich_full`, `enrich_invariant`, `patch_trial_columns` | 3 | The `add_*` functions that they call |
| Coordination: `compute_coordination_series`, `rsi_switch_times` | 2 | `compute_team_coordination` |
| Corners: `compute_corner_run_encoding`, `first_contact_in_window` | 2 | Both ran in the corner path of section 7.3 |
| Helpers: `detect_line_breaking`, `extract_ball_features`, `lane_control` | 3 | Their kernels, through `add_line_break`, `add_elastic_sync` and `add_cover_shadows` |
| Helpers: `resolve_intended_receiver` | 1 | Itself: the check of edit 9 calls it on eight matches, with the bundled model and with none |
| Helpers: `orient_frames_to_ltr`, `validate_id_dtypes` | 2 | Nothing. They read no column that differs |

`add_visible_area_coverage` did not run either: no tracking provider gives a visible area.

**The places that read a column that differs.** A trace on SkillCorner 1242274 (`called.py`) shows that each such place in the library ran, apart from four:

- `_ball_state_intervals` (`coordination/_windows.py`) runs only for a provider that gives a ball state. That is DFL, where the column is equal and the coordination tables are equal.
- `_substitute_defending_keeper` (`gkdv/_probe.py`) names `speed`: it only writes a 0.0 there.
- `_tracking_gk_xy` (`tracking/_gk_geometry.py`) reads the keeper's `visibility` on SkillCorner only, and there it is equal.
- `_tracking_gk_xy_detected` (the same file) runs only with the argument `distrust_native_origin=True` (section 9).

`keeper_detection_mask` takes the keeper's `visibility` as an argument. It uses the values on SkillCorner only, where they are equal.

## 14. Amendment of 2026-12-16, at the end of step 9

Sections 1 to 13 are r5 (sha256 `afce0aa476fee53f…`), which A, B and C approved. They stay byte for byte.
This section lists each place where the built code, or a number that the built code gives, differs from their letter.

### 14.1 The numbers of the check on the built code

The check of section 7.2 ran on the built library: the 47 matches of the standing sample, and SkillCorner 1666921, which point 2 of section 7.2 names.
Scripts and table: `docs/research/bridge-frames/`. The JSON file of each match is not in the repository; the scripts make it again.

**Result.** Each of the 48 matches ran. The table of `docs/research/bridge-frames/README.md` has one line for each. Its numbers come from a second run, on a clean checkout of commit 656f3144, and each result is equal to the one of the first run, apart from the commit and the load times.

| What | Spec | Built code |
|---|---|---|
| Links that change, 47 matches, 68,989 actions | 0 | 0 |
| Rows that both sides have: GS, DFL, SkillCorner | 43,930,606; 22,876,878; 29,538,449 | the same |
| New ball rows, absent rows, rows that only 4.157.0 has | section 7.3 | the same, each number |
| After the preprocess step: rows with another `accel`, and with another filter variance | 13, 203, 22; 0, 2,723, 150 | the same |
| Corners that change, and each count of the corner table | section 7.3 | the same on the three providers |
| Feature columns that change, GS 3815, 10506, 10517, 10513 | 29, 34, 34, 87 of 164 | the same, and each count of the tables |
| Feature columns that change, SkillCorner 1242274, 2054731, 1666921, 1969492 | 11, 11, 11, 57 of 161 | the same, and each count of the tables |
| Feature columns that change, DFL J03WMX, J03WN1 | 0 of 164 | **2 of 164: see below** |
| The rankings of edit 9, each match | section 6 | the same |
| `add_cover_shadows` on DFL, from 0 to missing | 139 of 8,581 actions | the same |
| The stored load against the load from the files | equal | equal, 48 matches |

**The one difference is on DFL.** On J03WMX and J03WN1 `n_blocked_receivers` and `max_single_defender_blocking_score` go from 0 to missing, on 17 and 20 actions.
The cause is edit 14 alone: the repaired library gives the same values on the frames of 4.157.0. The new frames change 0 features, as section 7.3 says.
The spec measured the features without edit 14 in the library, and it gives the count of that edit apart.

**Causal spells.** Section 7.3 says that each column is equal on 3815, 10506, 10517, J03WMX and J03WN1. That run had no edit 10 in the library. With it `time_remaining_s` gets one constant for each period, which section 6 gives.

**The check script had one fault, and the library did not change for it.** Gradient Sports 10517 has a penalty shoot-out: its actions are in period 5, and no frames are.
`validate_time_base` refuses such a match, on the old library too. The check script stopped the comparison there. It now writes the refusal as a result, and the refusal is the same text on each side.

**The proof of section 7.4 also takes out the order of the rows.** Section 3 gives the rows by period and frame. 4.157.0 had the SkillCorner rows of a period one player after the other.
The proof side now gets the old order: the rows then stand as in 4.157.0, row for row, on the two matches where I compared the order. The 27 SkillCorner matches with no features ran again with it: each result is the one of 4.157.0.

**A correction of section 7.3: the 6 actions of SkillCorner 1969492.** The table of the other public functions gives T1 as the cause of another `n_candidate_frames` in `link_actions_to_frames_elastic`, on 19 actions of 1242274 and 6 of 1969492.
For the 19 that is right: with T1 taken out, they are gone. The 6 stay with T1 to T5 taken out, and they are gone when the proof also has the old order of the rows. So the order of the rows is their cause. The function fits the frame number against the time, and the fit moves in its last bits with the order. No link moves.
No other result of the check moves by the order of the rows alone.

**The parts of the first run.** The ten matches with features ran again with edit 15 in the library. Each of the ten is clean, and no count of the table above moved.
The other 38 matches ran before edit 15. Their functions do not call `build_ghost_frames`, the one function that it changes. 27 of them, the other SkillCorner matches, ran again with the old order of the rows in the proof.
In the second run all 48 matches ran with edit 15, on commit 656f3144.

### 14.2 Code that differs from the letter of the spec

| Section | The spec says | The code does | Why |
|---|---|---|---|
| 5, point 3 | `geometry_rate_gate` gets only the rows with a position | It gets each row, and leaves the rows with no position out itself | Each caller gets the same verdict. No result differs |
| 5, "Stored results" | `pining_source` sets `frames_form` when its providers hold DFL, SkillCorner or Gradient Sports | It sets it always, for a StatsBomb load too | A run in parts gives each worker its own list of providers. With the rule of the spec, a worker with StatsBomb alone writes another token than the whole run, and the parts do not fit together. The price: each stored StatsBomb result is made again one time |
| 6, edit 9, part (e) | The rule "leave out a teammate within 1 m of the release" starts when the passer's row has no position. The spec does not say what it does with a teammate who has no position either | That teammate stays a candidate: the test is `~(d <= 1.0)`, where it was `d > 1.0` | The old test took such a teammate out and said nothing. Part (a) of the edit must see the missing position, and then it gives no ranking |
| 8.3 | `_resolve_output_convention` and `EXPECTED_INPUT_COLUMNS` move in step 6 | They move in step 10, in the same change that takes their old file away | In step 6 both files still used them |

### 14.3 Three repairs that the spec does not have

#### 14.3.1 T5: the DFL speed is in metres per second

- **The fault.** The typed tables gave the value of the DFL file, in km/h, in a column that the other two providers fill in m/s. The schema named no unit.
- **The evidence.** The file's speed against the speed from the positions: median ratio 3.600, 3.599 and 3.597 on three held matches, 3.603 on the committed slice. Gradient Sports 10506: 0.936.
- **The code.** One helper (`_values._metres_per_second`) at the two places of the DFL map that write `speed`, and the unit in the docstring of the schema.
- **The frames.** This is a fifth truth change, T5. The proof of section 7.4 takes it out as well.
- **The stop rule does not fire.** No load without a velocity step reaches a reader of speed. The four such loads are `build_corner_routines.py:152`, `validate_corners.py:464` and `:492`, and `validate_shape_graph_roles.py:303`.
  The corner package and the shape graphs read no speed. Each other load runs the velocity step, which writes `speed` again in m/s.
  No committed table that a fit read has km/h: the ratio is 3.599 only in three golden files of the old DFL parser, two of which go in step 10. Nothing reads the speed of the third.

#### 14.3.2 The two kloppy gateways turned period 2

- **The fault.** Both gateways gave kloppy `Orientation.HOME_AWAY`. With it kloppy changes the ends at half time, so each even period came out turned by 180 degrees.
- **How it was found.** The comparison of the bridge with the gateway on the open SkillCorner match 1886347, in both periods. The old test read period 1 only.
- **The code.** `Orientation.STATIC_HOME_AWAY` in `spadl/kloppy.py` and `tracking/kloppy.py`, and an amendment of ADR-006.
- **The guards.** `tests/spadl/test_kloppy.py::test_each_team_shoots_at_the_right_goal_in_both_periods` and `test_skillcorner_frames_match_kloppy_oracle`, both periods.
- **The golden file** `tests/spadl/fixtures/reorder_golden/kloppy.parquet` did not change. Its test turns the five rows of period 2.
- **The Metrica comparison** now reads both periods. It needs the network, so CI does not run it. Ragna ran it on the DGX on 2026-12-16: 3 passed on pandas 3.1.2 and on 2.3.3.
  The largest difference of the ball was 0.0 m in period 1 (819 frames) and 0.000008 m in period 2 (947 frames).

#### 14.3.3 Edit 15: no defending team where none is known

This edit replaces the answer of section 7.3, in the line "GKDV ghost frames". The line names the value and says "No: ... the column means nothing on such a frame".

- **The fault.** `build_ghost_frames` gives one provenance row for each dropped frame, with a `defending_team_id`. Where nobody is in possession, `_apply_domain` (`gkdv/_engine.py`) kept both teams as candidates and named the first one in the order of the rows. No team defends there. 4.157.0 does this on every match.
- **Why it is repaired now.** The value follows the order of the rows, and the bridge has another order on two matches. 30,489 dropped frames of GS 10506 (period 3) and 6,171 of SkillCorner 1666921 then name the other team, with each truth change taken out.
- **The second case of the same fault.** A team is in possession, and two or more other teams are on the pitch. The frame is dropped as `no_defending_team`, and its row named the first of them. The review of the code found it with a made frame. On the ten feature matches 0 of 1,392,486 frames have it: each period holds two teams, and the carrier is of one of them. So no match ran again for it.
- **The rule.** A dropped frame names a defending team only when exactly one team is the candidate.
- **The code.** Two lines: a candidate needs a known possession team, and a frame with more than one candidate takes none of them (`keep=False`). The test is `tests/gkdv/test_engine.py::test_a_frame_with_no_known_defending_team_names_none`: both cases, each in both orders of the rows. The case of the two candidates fails without the second line. With two teams on the pitch, each of the two lines alone is enough for the case of nobody in possession. So the first line has its own test, with one team on the pitch: `test_with_nobody_in_possession_the_one_team_on_the_pitch_is_not_named`.
- **Each column that moves, on a frame with nobody in possession:**

| Column | Before | Now | In a public result |
|---|---|---|---|
| `defending_team_id` | a team | missing | Yes: the provenance table of `build_ghost_frames`. On GS 10506: 150,442 of the 231,086 dropped frames |
| `n_defending` | 2 | 0 | No: a column of the work table in `_apply_domain` |
| `defended_goal_x`, `attacked_goal_x` | the goal of that team | missing | No: the same |
| `has_defending_gk`, `has_detected_defending_gk` | the state of that team's keeper | false | No: the same |

- **What does not move.** No drop reason: `no_possession` is decided before any of these columns is read, and `no_defending_team` reads the number of the candidates, which stays. No scored frame, and so no value of GKDV. The readers of the column take the scored rows only.

There are fifteen edits now. They stand on the list for the owner at the commit gate.

### 14.4 Additions to the lists of sections 8.2 and 8.4

**Section 8.2, names that go:**

1. `silly_kicks.tracking.direction._flip_frames_by_flag` (private). Its only caller was `finalize_orientation`.
2. Six fields of the public class `TrackingConversionReport`. Only the SkillCorner converter filled them. Each fact has a new place in `silly_kicks.tracking.frame_checks`:

| Field | Where the fact is now |
|---|---|
| `geometry_excluded`, `geometry_reason`, `player_off_pitch_rate`, `ball_off_pitch_rate` | the same names in the result of `geometry_rate_gate` |
| `n_gross_off_pitch` | `n_rows` of `validate_off_pitch_rows` |
| `n_implausible_gk_teams` | `over` and `none` of `validate_keeper_count` |

These six are public, so they stand on the list for the owner at the commit gate.

**Section 8.4, test data with no reader after the deletion.** The search ran after the test part of the script.

3. `tests/datasets/tracking/sportec/` (the whole folder), `tests/datasets/tracking/gradientsports/tiny.parquet` and `realistic.parquet`. Their generator writes `medium_halftime.parquet` only, which stays.
4. The folder `sk_metrica_builder/`, and `lakehouse_to_sportec_input` with its list of columns.
5. The DFL line of `scripts/build_lakehouse_ci_fixtures.py`.

**Section 8.4, tests that moved to another place than the table says:**

6. The end-to-end join of Gradient Sports ids is in `tests/scripts/test_loader_typed_frames.py`, for SkillCorner and Gradient Sports: the id form is the loader's work.
7. The owner-run id test of Gradient Sports reads through the loader of the scripts.
8. `tests/test_tracking_real_data_sweep.py` needs the folders `Metadata/` and `Rosters/` beside the folder of its variable.
9. Two rules of the old converter tests had no new test. They are in `tests/test_bridge_frames.py`: a body off the pitch keeps its place, and the detection flag stays through the smoothing and the velocity step.
10. Two lists got an entry or a lower ceiling: `frame_checks.py` in the keeper gate, and the private imports of the scripts (264 to 262 pairs).

**Tests that changed after the first review of the code:**

11. The referees of the DFL fixture stand still in each frame, so the test of their speed compared 0 with 0. It now gives each referee frame a speed, and it fails without the division by 3.6.
12. A second start on a stored frame tree leaves a right mark as it is, and a new mark is written in one step (`test_a_writer_never_mixes_two_forms_in_one_tree`).
13. Three functions read `is_ball` now, by edits 6 and 13: `link_actions_to_frames`, `period_windows` and `possession_windows_from_actions`. So they refuse flag text with no meaning (ADR-139), and the flag gate no longer lists them as functions that read no flag. The gate has 170 functions, where it had 167.

**Section 10, documents outside the list:**

14. `docs/research/adr028_rc4_orientation/README.md:143` named the old loader test as the durable guard. The sentence now keeps it "until 4.157.0" and names the new one.
15. Two other rows of `TODO.md` name code that goes. The proposed words are in section 3 of the text for `TODO.md`. The file itself waits for the owner.
16. ADR-031 names `HOME_AWAY` for the two kloppy gateways. One line there points to the amendment of ADR-006.

### 14.5 Notes for the build report

1. **One constant for the form of the frames of all providers** (`FRAMES_FORM`). A later change of one provider's frames makes each stored result new, also the ones of the other providers.
2. **The load of a match through the store**, with the actions and the preprocess step, alone on the DGX. First load: DFL J03WMX 59.1 s, Gradient Sports 10513 85.5 s, SkillCorner 1242274 15.9 s. From the store: 26.2, 34.2 and 10.8 s. The count of the keepers takes 1.3, 1.1 and 0.4 s of it.
3. `_with_action_ids` writes `game_id` as an object column on pandas 3 too. An array of objects became the new text type there. The check on held matches found it.

## 15. Second amendment of 2026-12-16: the corners of SkillCorner

This section adds one step to the cycle. Sections 1 to 13 stay byte for byte. One sentence of section 14.3.3 is corrected in place (15.8).

### 15.1 The fault

The files of SkillCorner have no corner event. A corner is a marker on a possession: `game_interruption_after` on the one before the stoppage, or `game_interruption_before` on the one after it.
The converter makes a corner action from the first possession after the corner. `identify_corners` reads that action. On the 30 matches this has three effects:

1. **The time is late.** The action has the end of the first possession as its time. On the 45 corners where the kick can also be read from the ball, the action is late on each one: by 1.1 to 10.3 s, median 4.0 s.
2. **Corners are missing.** An action is a corner only when the taking team has the first possession and that possession has no shot. That gives 105 corners. The markers give 275.
3. **The side can be wrong.** The action starts where the ball is received. On 14 of the 45 corners that place is on the other half of the pitch than the kick.

### 15.2 The change: three parts, one step

| Part | Rule | Code |
|---|---|---|
| The rows | Each restart marker of a corner is one corner. A marker after one possession and the marker before the next one are the same corner. A marker at the end of a period is none: the period ended before the kick (1 on the 30 matches) | `corners/_restarts.py::corners_from_events` |
| The kick | The last frame of a rest of the ball at a corner flag that a release toward the centre spot follows. A rest: 0.5 s or more within 1 m. A release: more than 3 m away within 1.5 s. At the flag: within 3 m. Only detected ball frames count. The corner is the only restart of the gap: the last rest at a flag counts, the ball is not at a flag again after the release, and the first possession starts 10 s or less after the kick. Another restart follows in the same gap: the corner has the first rest, and a second rest must follow. If one of these fails, the corner has no time. Section 15.10 says where the limits come from | `_rests`, `_kick` |
| A missing kick | A corner whose kick the ball does not show keeps its row. Its time, place, side and window are missing, and its counts are missing and not 0. It gets no run vector, and no reflection | `_windows.py`, `_effectiveness.py`, `_reflect.py` |

**The three parts are one change.** With the rows alone, 170 new corners would have no time, or the late one. With the kick alone, 170 corners would still be absent. Without the third part, a corner with no kick would show 0 shots, as if somebody had looked.

### 15.3 Who takes the new path, and what a user gets with no extra argument

`identify_corners` has two new keywords: `events` (the `dynamic_events` table of one SkillCorner match) and `frames` (the tracking frames of that match).

| Caller | Gives `events` and `frames`? | SkillCorner result |
|---|---|---|
| A user who calls `identify_corners(actions, provider="skillcorner")` | No | **The old table stays the default: 105 corners, late times.** New: a `UserWarning` says that the time is not the time of the kick and that not each corner has an action, and names the two arguments |
| A user who gives both tables | Yes | The new table: 275 corners, 118 with a kick |
| `scripts/build_corner_routines.py::_snapshot_rows` | Yes | The new table |
| `scripts/validate_corners.py::_match_rows` | Yes | The new table |
| `scripts/validate_corners.py::_divergence_rows` | Yes | The new table |

- **Why the function cannot do it alone.** The actions do not hold the markers or the ball. A caller must give both tables. The three functions of the two scripts are all the callers in this repository.
- **The other providers.** Nothing changes for them. The two scripts give them `events=None`.
- **Wrong use is refused** with a `ValueError`: `events` with another provider, with `gi`, without `frames`, with frames of more than one match, or with events whose `match_id` is absent, missing in a row, or not the `game_id` of the frames.
- **A stored table says which one it is.** `corner_source` is `skillcorner_restart_marker` in the new table. It stays `skillcorner_gi` in the old one.
- **The loader of the scripts** hands the events table on as `LoadedMatch.events`. It reads the file one time, for the stoppages and for the corners. It is `None` for each other provider.
- **A join of two corner tables.** The documents name `(game_id, period_id, t_kick)` as the key across tables. A corner with no `t_kick` has no such key, and pandas pairs a missing key with each missing key. No code of the repository joins so. `_columns.py` and `docs/context/corners.md` tell a user to leave these corners out first.
- **The actions do not change.** The SPADL table of a SkillCorner match has the same corner rows as before, with the same time.

### 15.4 What moves, measured with the built code

The 30 SkillCorner matches of the sample. Script: `docs/research/bridge-frames/corners.py`. Result: `skillcorner_corners.json` in that folder. These are the numbers of the final rule of the kick (15.10). The first build found 94 kicks.

| | From the actions | From the markers |
|---|---:|---:|
| Corners | 105 | 275 |
| with a `t_kick`, a side and a window | 105 (late) | 118 |
| kind direct / short | 63 / 42 | 254 / 21 |
| with a first contact | 104 | 115 |
| with a run vector | 63 | 113 |
| with counts of shots and goals | 105 | 118 |
| with a shot / goals | 19 / 1 | 25 / 7 |
| corners / player rows for a fit | 63 / 693 | 113 / 1,243 |

- **The rows.** All 105 old corners are among the 275. The 170 new ones: 54 whose first possession has a shot, 102 whose first possession is the other team's, and 14 with a marker only on the possession before.
- **`t_kick`.** On the 45 shared corners with a kick: see 15.1. The first possession starts a median of 2.15 s after the kick, on all 118.
- **The side.** 31 of the 45 stay, 14 change.
- **The kind.** Short means: the taking team has the first possession, and it receives the ball within `short_corner_max_m` (15 m) of the flag. The old kind did not read the flag. It asked whether the next possession of the same team starts within 15 m of the first one.
- **The run vectors.** 113 of the 118 corners with a kick get one. None of the 113 is all zeros.

### 15.5 What is missing, what can be wrong, and how good the time is

**157 of the 275 corners have no `t_kick`.** In their gap the detected ball frames do not show the kick. They have no place, side, window, first contact or run vector, and their counts of shots and goals and their xG are missing.
Of the 105 old corners, 45 get the time of the kick. The other 60 lose their late time and get none.

**The 118 windows are whole.** In each one, from the kick to 6 s after it, each frame has a ball position.

**A found kick can be wrong.** Gradient Sports gives the time of each corner in its events, so it is the control. The numbers are the time of the rule minus the coded time.

| Control matches | Corners | Kicks found | Within 0.5 s | Within 1 s | Median | Worst |
|---|---:|---:|---:|---:|---:|---:|
| **Ten matches outside the sample**, all ball frames | 100 | 40 | 27 | 36 | -0.18 s | -4.04 s |
| The same ten, detected ball frames only | 100 | 3 | 2 | 2 | -0.33 s | +1.57 s |
| The ten matches of the sample, all ball frames | 87 | 31 | 27 | 30 | -0.23 s | -2.34 s |
| The same ten, detected ball frames only | 87 | 3 | 3 | 3 | +0.07 s | +0.23 s |

**The first row is the accuracy of the rule on Gradient Sports.** The limits were chosen on the sample, which was seen first. The ten others were run after that, one time, with the final rule.
They are the 54 matches outside the sample in the order of their numbers, each fifth one, chosen before the run: 3812, 3818, 3824, 3829, 3835, 3841, 3847, 3852, 3858 and 10507.
The rows with detected frames use the provider's own flag for each ball position (visible or estimated).
**How good the time is on SkillCorner is not measured.** SkillCorner gives no coded time, and there the rule reads detected ball frames only. In that condition the control has 6 kicks on 20 matches, 5 of them within 0.5 s. That is too few for a statement, so the control on all ball frames is the only measure.

The ten others were also the judge between three forms of the rule. Each form was fixed before these matches were seen:

| The ten matches outside the sample, all ball frames | Kicks found | Within 0.5 s | Within 1 s | Worst |
|---|---:|---:|---:|---:|
| The final rule | 40 | 27 | 36 | -4.04 s |
| The rule of the owner's corner study (clean and undetected kicks) | 39 | 25 | 34 | -4.04 s |
| The rule of the first build with two more conditions, at its tighter limits | 30 | 16 | 23 | -5.54 s |
| The rule of the first build | 36 | 16 | 23 | -36.44 s |

On the 28 kicks that the first and the third form both find, the final rule has 21 within 0.5 s, and the third form has 16. The 12 kicks that only the final rule finds are weaker: 6 within 0.5 s and 10 within 1 s.

**The known failure.** The ball goes 3.5 to 6 m from the flag, stops again, and is kicked from there. The rule then gives the time at which the ball left the flag. It is 3 of the 40 kicks: -4.04 s (3829), -1.77 s (3835) and -1.03 s (3858). The ball positions of the move are partly or all estimated in each of the three. This step does not repair it: a limit that is chosen on the control matches would spoil the control.
A fourth kick is more than 1 s off, +1.57 s (3841). There the detected ball lies at the flag until the time that the rule gives, so the track supports the rule and not the coded time.

**The coded time is itself not exact.** An exploratory record of the owner has the coded time of a shot about 0.1 s late against the ball of the tracking in this data. The tables have no correction for it.

**The time is a little early, and nothing corrects it.** The owner's corner study has a record of 0.10 s for its own rule. That record has a correction of +0.2 s in it. Without the correction its rule is about as early as this one: a median of -0.27 s on the ten others.

**Each kick of SkillCorner was checked a second way.** 97 of the 118 are also found by the rule of that study, 95 of them within 0.5 s. The other 21 were looked at one by one in the ball track. Two kicks are not clear:

- 2037363, event 8_32: the ball leaves the flag, and the track then goes out of the field.
- 1242274, event 8_274: the ball goes 9 m, and lies still there for about 3 s before the first possession. The rule of the study gives the same time.

**The final rule loses two real kicks** that a form with tighter limits finds: 1681564, event 8_483, and 1800191, event 8_304.

**The first contact of a window can be the kick itself.** `add_corner_windows` leaves no player out, as in 4.157.0. Measured on the 47 matches of the sample, with the final code:

| | Gradient Sports | DFL | SkillCorner |
|---|---:|---:|---:|
| Corners with a time of the kick | 87 | 57 | 118 |
| with a first contact | 69 | 57 | 115 |
| at most 0.2 s after the time of the kick | 9 | 1 | 37 |
| the first contact is the taker's | 16 | 48 | no event names the taker |
| `t_target` less than 1.5 s after the time of the kick | 17 | 6 | 56 |

A run then ends up to 1.0 s early, a quarter of its window of 4.0 s.
On DFL the time of the event is early: 43 of the 57 corners have a contact at the flag, a median of 1.52 s after it. `t_target` comes before that contact on 13 of the 43.
**The owner decided on 2026-12-16:** this step ships as built. The full repair comes in the bridge, before the one new fit of the corner models.

### 15.6 The two bundled corner models

The run-zone model and the routine model are the fit of 2026-10-18. Their SkillCorner corners entered at the late time. No weight changes in this cycle: the one new fit of the corner models comes after the repairs (an earlier decision of the owner).
Until then both model cards, `docs/context/corners.md` and the change log say: do not read routines of SkillCorner corners from these two bundles. A new fit takes 113 SkillCorner corners of these matches, where it took 63.
The shards of the two scripts have a new version, so no old row enters a new result.

### 15.7 What is not in this step

The owner took the corners only. These parts of the same subject are not built. The row of the SkillCorner restarts in `TODO.md` holds them, by the owner's word of 2026-12-16:

1. Rows of their own for free kicks, goal kicks, throw-ins and penalties from the markers. The corner rows of the SkillCorner **action** table also stay as released: 105 of the 275 corners, at the end of the first possession.
2. A mark on each action that says where its time comes from.
3. The first contact of a corner window, with the time of the kick from the ball on DFL and Gradient Sports (15.5). Their events give a time.
4. The method of the ball's flight, from the maintainer's corner study of 2026-11, for the 157 of 275 corners with no time of the kick.

**The owner decided on 2026-12-16:** the other restarts, and the corner rows of the action table, are repaired in the bridge, together with the SkillCorner actions.

### 15.8 The points of the second review of the code

Both reviewers approved the second handover. Their five points are in this step:

1. The test of edit 15 has the case that its first line repairs: nobody in possession and one team on the pitch (`test_with_nobody_in_possession_the_one_team_on_the_pitch_is_not_named`). **The last sentence of "The code" in 14.3.3 is corrected for it.** It said that each case of the first test failed before its line. That is not so for the case of nobody in possession.
2. `docs/research/bridge-frames/README.md` says what the pass mark leaves out, and gives both numbers of the moved time offsets.
3. 19 entries of `.test_durations` that name no test are gone.
4. Two workers that start together on one stored frame tree no longer stop each other. `mark_frames_form` looked a second time for the mark; the test fails with that look.

### 15.9 What the early run of CI found

The run was on the tree of the second handover. Its causes, and the repairs:

1. Two test files gave a load, or a stored tree, with no form of its frames: `test_reduce_split.py` and `test_loader_pining_cache_skip.py`. The library refuses that by design. The tests give the form now.
2. The made SkillCorner match of `scripts/_toy_corpora.py` had a number as its clock and no team names. The typed reader refuses such a file. The made match has the form of a real file now.
3. `tests/scripts/test_artifact_provenance_output.py` asks each committed result under `docs/research/` for the commit that made it. The results of the check had none, because the check ran before any commit. `compare.py` and `corners.py` write `run_commit` and `run_tree_dirty` now.

**So the cycle has two commits**, as the owner's rule allows where provenance needs it. Commit 1 holds everything but the results. The check then runs on a clean checkout of commit 1. Commit 2 holds the results, which name commit 1.

### 15.10 The points of the third review of the code, and the word on the studies

1. **Some times were not the kick.** The first build took the last detected rest at a flag, also when the real kick came later in frames with no detected ball. On at least five of its 94 corners the time was too early, by up to 35 s. The rule of 15.2 has two new conditions for it: the release goes toward the centre spot, and the ball is not at a flag again after it.
   Its limits are wider now, and there is a limit of 10 s to the first possession. Three of the limits (3 m to the flag, 3 m within 1.5 s, 10 s) are those of the owner's corner study. The 1 m of the rest is the middle one of its three candidates. The 0.5 s of the rest is of this step: with 1.0 s, and the other limits as they were before, the rule finds 51 kicks on the sample where 0.5 s finds 88.
2. **The report of `validate_corners.py`** gives the number of corners behind each mean, pooled and for each provider. It gave `n` = 275 beside the mean of the corners with a kick.
3. **Each rule and each limit of the kick has a test that fails without it.** So has the rule that a corner with no side is not reflected, and the two rules about a short corner and about another restart in the gap.
4. The head of `_effectiveness.py` says the same as its function: a corner with no window has `<NA>`, not zeros.
5. **The events of another match are refused**, and the new table has its own source token (both in 15.3).
6. **An integer id stays an integer** in `attacking_team_id` and `winner_team_id`, for each form in which the frames can hold it. It came back as 1.0 for 1. The other id columns of the corner tables already kept their type. No result on the three providers changes, because the bridge gives text ids. `winner_team_id` had the fault before this cycle.
7. An events table with a repeated index, as a join of parts gives it, is read. It stopped with an error of pandas.
8. **The owner's word of 2026-12-16 on section 10, point 8: each of the 23 listed studies gets one line.** It says that the study was made on the frames of its time, what this release changes of the things that it reads, and that it was not made again. Whether one is made again stays a later decision of the owner.
   `position_only_variants` and `tf56_positioning` had no document; each has a short README now. The corner step adds no study to the list. The line of `corner_routines` also says that 2,993 of its 6,082 corners are SkillCorner corners at the late time, and that its verdict on `n_shots` and its check 12.6 rest on them.
