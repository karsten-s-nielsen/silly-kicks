# ADR-148: Missing reads as missing, each cause solved once at the bridge

| Field | Value |
|---|---|
| **Date** | 2026-12-19 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): the order of the work, the seam after `to_frames`, the fill of held samples at the bridge with no mark on the row, the provider's speed in the fill. The supervisor of the cycle: the rule of the line, the forms of the repairs, the limits named below. |
| **Amends** | ADR-143 (the sites of point 7); ADR-144 (the off-pitch mark is read); ADR-145 (decision 3: the fill makes the position, height and speed of a held sample); ADR-093 (the rate of the alignment); ADR-124 (the three answers of the first contact) |

## Context

A function that reads tracking frames can read a row with no position, a frame that holds the wrong players, a frame
rate that is not the frames' rate, or a position that the provider only copied from an earlier sample. Up to 4.159.0,
many functions turned such input into a value that looks measured and is not: a 0, a count of the other rows, the
nearest of the rows that remain, a speed of 0 between two copies.

The approved order of the work: solve each cause once at the bridge (missing rows, the time base, held positions),
with one check for each provider. Then show each site repaired by its count on real matches. A site that still gives a
made value after that gets its own failing test and its own repair.

A **made value** is a value where ADR-143 point 7 gives missing: the value of a site on an action whose frame holds a
needed row with no position.

## Decision

Each cause has one place in the bridge. Each reader of the bridge frames reads the result. A site that still reads a
row with no position gives a missing value, with a reason where the function reports reasons.

### 1. Missing rows

| Cause | The one place | Since |
|---|---|---|
| A ball with no position | `bridge.to_frames` writes a ball row for each frame, with no position where the file has none | 4.158.0 |
| A player on the pitch whom the file does not show | `bridge.to_frames` writes a row with no position for each player of `tracking_absent` in each frame that holds a player record | 4.158.0 |
| A player whom the typed tables mark off the pitch | `on_pitch_view(frames, tables)`, one call after `to_frames` | this release |

**The seam** `on_pitch_view(frames, tables)` (`silly_kicks/bridge.py`, public) returns the frames without the player
rows that the typed mark puts off the pitch:

- A player row goes where the `tracking` table of the match has `on_pitch` false for its period, frame and player.
- A row whose mark is true or null stays. A null mark is the band of ADR-144 rule 1 (within 1 s of a coded change of
  the player). It means "not known", so the row stays.
- A row of an absent player has no mark. By the format contract such a player is on the pitch, so the row stays.
- The ball rows always stay.
- Tables with no `tracking` table (StatsBomb 360) hold no mark, so the frames come back with equal values.
- The seam adds no column and keeps the dtypes of its input. It compares ids through `id_compat.canonical_id_series`.
  It is pure and idempotent.
- A row with no period or no frame (ADR-141) has no mark, so it stays. `is_ball` is read with the flag reader (ADR-139).

The loader applies the seam in `_frames_of`, for the three tracking providers. The DFL branch of `to_actions` applies it
to the frames that the caller gives (ADR-147). Every reader of those frames reads them after the seam, so the set of
sites that read the mark is every reader of the frames.

### 2. The time base of the frames

`to_frames` writes the `frame_rate` column: the `fps` of the typed `metadata`, or the median step of the typed times
where `fps` is null. Every reader of a rate reads it. The ball kinematics of the elastic alignment
(`_ball_kinematics`, `extract_ball_features`, `align_events_to_frames`, `link_actions_to_frames_elastic`) have four
rules:

- **The rate.** `ElasticSyncParams.frame_rate` is `None` by default. The rate of each game and period is the frames'
  `frame_rate` column, else the median positive step of `time_seconds`. A frame's rate and time come from any of its
  rows that holds one (ADR-141). A given rate is taken where it agrees with the frames' rate within 1 %, or where the
  frames give none. A given rate that differs by more is refused. A period whose frames give no rate, with no rate
  given, is refused with a `ValueError` that names the game and the period.
- **The neighbour.** Two ball samples are neighbours where they share the game and the period and their frame ids
  differ by 1. The step of a speed is the clock step of the period (`1 / rate`), never the step of the ids. A sample
  with no neighbour before it has no speed, so a period start and a gap give no speed.
- **The grain.** `extract_ball_features` gives one row for each frame, with no speed where the frame has none.
- **One game spelled two ways** (`7` and `"7"`) is one game (ADR-019). An action with no `action_id` is no event of
  the alignment: it gets no row and moves no other link.

The time base of the DFL actions is ADR-147.

### 3. Held positions: the fill at the bridge

Some feeds send a new position only every few frames and copy it in between. The Gradient Sports feed holds each
sample of x, y and the ball's height for 2 frames on 24 of 24 ball tracks and 515 of 515 player tracks of the standing
sample. A copy is a phantom observation: a speed of 0 between two copies, then a jump.

`bridge.to_frames` fills each held sample (a private `_fill_held`). The rule is in
`silly_kicks/tracking/preprocess/_dedup.py`, with no provider branch:

- `repeats_previous(*coords, tol_m=0.0)` is the one definition of a repeated position. A sample repeats the sample
  before it when its position is known in both and moved no more than `tol_m`, and each other coordinate (a height, a
  speed) is equal in both or missing in both. `trajectory_dedup_mask` and `_collapse_held_samples` read it, each with
  the coordinates that it reads.
- `feed_mask` finds the feed samples of one track in one period. A run is a known sample and the repeats that follow
  it. The hold count `h` is the most frequent run length, the smaller on a tie. A feed sample is the first of each
  block of `h` samples of a run. With `h = 1` each known sample is a feed sample, so a still ball keeps each of its
  samples.
- `fill_held_samples` puts each held sample on the line between the feed sample that it copies and the next feed
  sample of the track: x and y, the ball's `z`, and the provider's `speed`.
- **The rule of the line.** The line exists only when no row with no position lies between the two feed samples, their
  frames follow without a gap, and, for each coordinate, both feed samples have a value. Where the line does not exist,
  the held sample keeps the provider's value.
- A held speed is a copy of the same feed sample as the held position, so the fill covers it. A row whose position
  repeats and whose speed is new is a feed sample. So the bridge replaces a copy, and no value that the provider gave
  new.
- No column marks a filled row. `speed_source` stays as `to_frames` writes it. The provider's value stays on record in
  the typed tracking table (ADR-142).
- **The order.** The bridge fills before the seam. So a held sample next to a player's rows off the pitch is filled
  toward a feed sample that the seam then drops. The seam does not fill again.
- A second fill on filled frames moves 0 rows. So no fill is built in `smooth_frames` or in `_ball_kinematics`.
- The StatsBomb 360 freeze frames do not pass the fill: each freeze frame is one sample.

**The hold count of the fill and the collapse of `detect_ball_contacts`.** Both read `repeats_previous`, and they ask
different questions. The fill keeps the time base: it finds the hold count `h` of each track and moves only the
samples inside a block of `h`, so a still ball (a run longer than `h`) keeps a sample at each block. `detect_ball_contacts`
removes each repeat of the ball position with `trajectory_dedup_mask` (`tol_m = 1e-6` m), whatever the run length,
before it takes any difference, and keeps the frame ids of the samples that stay. On filled frames it reads the filled
positions, so on Gradient Sports it removes only a ball that stands still.

### 4. The sites that still read a row with no position

After the three causes, each site of the table below reads a needed row with no position on real matches, or a named
path leads a real match to it. Each gives a missing value, and each has its own test. The release of this ADR builds
the repair of each row, except a part for which the row names an earlier release.

| Site | The repair |
|---|---|
| The press cue (`tracking/_press_commitment.py`) | an actor, or an opponent that the cue reads, with no position: both values missing, source `unlinked` (its meaning widened to "the linked frame does not hold a position that the cue reads"); a missing end sample gives a missing closing speed |
| The defensive credit: the opponents within a radius, the lane blocker, the line-break signal | a needed opponent with no position puts the action in the undetermined ids, or makes the blocker or the signal missing, not "not blocked" (built in 4.155.0: the route of a missing signal to the undetermined ids) |
| The defending totals of an action whose direction does not resolve | the route of an action with no linked frame; its rows keep the `frame_id` of the linked frame |
| `detect_line_breaking`, `_packing`, `_structural_pass` | a line defender or a defender with no position makes the result missing, not a count of the rest; a pass with no start or end position gets no line-break value (built in 4.156.0: `packing_goal_threat`) |
| The expected receiver (`_receiver.py` `rank`) | a frame with no positions gives the empty ranking (built in 4.158.0; this release adds its tests alone) |
| Positioning (`positioning/`) | a movable defender with no position: the frame is not scored (built in 4.156.0; this release adds its test alone); with no velocity: `velocity_unavailable`; a ball with no position: `unresolved_geometry`; `_nearest_to_ball_player_id` gives `None` |
| gkdv (`gkdv/_engine.py`) | with a caller's own carrier, a keeper row with no position drops the frame with the reason `defending_gk_position_missing` |
| gk_decision (`gk_decision/_reconstruct.py`, `_compute.py`) | a read row with no position: `player_position_missing`; the keeper with no position: `keeper_position_missing`; a keeper of a detection-aware provider that the provider did not detect: `keeper_undetected` (the drop was built in 4.135.0; this release counts it in the report) |
| Rest defence (`restdefense/_windows.py`) | a ball with no x: `ball_coordinates_missing`, before `not_committed_forward`; the token joins `GATE_DROP_REASONS` |
| The first contact (`first_contact_in_window`, `add_ball_contacts`) | three answers: `contact`, `no_contact`, `not_known`; a ball sample with no position before the first contact makes the answer `not_known` (ADR-124) |
| The corner run vector (`corners/_zones.py`) | a snapshot row with no position gives a missing run vector (ADR-143 point 7) |
| The causal carrier (`causal/_confounders.py`) | a team row with no position: the carrier of that frame is missing |

**The two `np.argmin` places.** `np.argmin` over distances with a missing value returns the index of the first missing
value. So the "nearest" row was a row with no position:

- `gk_decision/_reconstruct.py`: the presumed receiver among the keeper's teammates. A read row with no position now
  drops the decision (`player_position_missing`) before the call.
- `causal/_confounders.py`: the carrier of the entry frame of a spell. A team row with no position now makes the carrier
  missing before the call.

## Measured

On the standing sample (48 items: 10 Gradient Sports, 7 DFL, 31 SkillCorner), with 0 errors.

**The seam.** Team-frames with more than 11 players: Gradient Sports 41,831 before, 2,188 after; DFL 4,105 before,
0 after; SkillCorner 10 before and 10 after (0 false marks on its 31 items). The SkillCorner units of the training data
hold 370 false marks in 14 of 108 units. The seam takes 1.5 to 4.1 s per match.

**The fill.** On the 10 Gradient Sports items, in the frames of `to_frames` (4e655c1f with the fill, no seam), the fill
moves x or y on 20,584,812 of 44,586,576 frame rows (46 %), z on 318,250 ball rows, and the speed on 3,981,174 of the
8,023,235 rows with a provider speed (median 0.027 m/s, the 95th percentile 0.149 m/s, the largest 42.65 m/s). In the
frames after the seam (the final tree), x or y is moved on 20,562,423 of 44,541,671 rows (46 %) and the speed on
3,980,393 of the 8,021,635 rows with a provider speed. The fill's own counts below are
equal on both trees, and the frames after the seam hold 44,905 Gradient Sports rows and 7,067 DFL rows fewer, the
seam's own count. Each moved row is a held row. Of 20,596,134 held rows, 20,594,527 lie on
a line that exists; 1,383 ball rows have a row with no position before the next feed sample, and 224 rows come after
the last feed sample of their track; these keep the provider's value. On DFL (22,883,085 rows) and SkillCorner
(31,049,571 rows) 0 rows change: `h` is 1 on each of their tracks. A held sample was off its line by a median 0.158 m
(ball) and 0.052 m (players).

**The order of the fill and the seam.** Positions filled before and after the seam differ on 54 player rows (12 above
0.1 m, the largest 0.62 m) and on 0 ball rows. The derived speed against the reference (the seam first, then the fill)
differs by more than 0.5 m/s on 60 player rows and 0 ball rows (22 by more than 1 m/s, the largest 7.22 m/s). Each of
the 60 rows lies within 10 frames of a row of the same track that the seam drops. The owner chose this order with these
60 rows.

**The ball kinematics.** The rate rule alone changes the start link of 2,932 of 14,385 Gradient Sports actions and of
1,572 actions on 3 SkillCorner items; the neighbour rule alone 55 Gradient Sports start links; the grain adds rows and
changes no link; DFL changes no link (its rate is 25.0). With the rate of the frames, the median ball speed of a
SkillCorner match is 4.2 m/s, against 10.5 m/s with 25.

## Limits

- **2,188 Gradient Sports team-frames keep more than 11 players.** All lie in a substitution band, where the typed mark
  is null and the seam keeps the row by rule. A count of players on these frames is high by the player who comes on or
  goes off.
- **Frames numbered in steps of more than 1** (a kloppy load with a sample rate below 1) give no ball speed, so no link
  of the alignment. The value is missing, never wrong.
- **A kloppy or Metrica load whose source gives no rate** carries a made 25.0 in `frame_rate` (`tracking/kloppy.py`,
  `tracking/metrica.py`), and the rate rule reads that column first.
- **A Gradient Sports match with a null direction flag.** `to_frames` takes the direction from the keepers.
  `to_actions` reads no Gradient Sports frames, and reads the null flag as "the home team starts on the left". So the
  actions and the frames of such a match can have opposite directions. 0 of the 134 held Gradient Sports tracking
  periods have no direction from the provider.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. A 21st column of the frames that marks a held sample or an off-pitch row | the provider's value stays in the frames | `TRACKING_FRAMES_COLUMNS` is named in 26 library and 28 test files | Hyrum's law; the fill repairs the value, so it needs no mark |
| B. A held sample written as a row with no position | no made value | it makes a known position missing | it throws away a value that the provider gave |
| C. A mark in `DataFrame.attrs` | no new column | no contract; many pandas operations drop it | not a contract |
| D. The off-pitch edge inside `to_frames`, or the tables passed to each site | no extra call | breaks the bridge rule that it keeps each row of the typed tables; or each site needs its own read | one place after `to_frames` is simpler |
| E. A hold rule in `_ball_kinematics` | local to the speed | a second fill moves 0 rows; each other reader of the frames would still read the copies | one fill at the bridge serves every reader |
| F. A speed derived from the filled positions at the bridge | a speed on each row | the bridge makes no speed (ADR-145) | the provider's speed on its line is a better value |
| G. Each cause at the bridge, then a repair for each site that still reads a row with no position (chosen) | one place per cause; each site measured on real matches | more readers change values | — |

## Consequences

### Positive

- A value from a frame that cannot give it is missing, with a reason, not a number that looks measured.
- The Gradient Sports frames hold no copied sample, so a speed or a contact read from them is not a phantom.
- Each provider has one check of each cause.

### Negative

- Many outputs change on Gradient Sports and on frames with rows off the pitch. A store of old outputs must be built
  again, and the models that read the frames are fitted again. The stored frames have a new form name, `typed-3`
  (ADR-145, ADR-146), so no stored result of the old frames is read as a result of these.
- New drop reasons and new missing values appear where a caller counted on a number.

### Neutral

- The typed tables are not changed. A user who wants the provider's copies reads the typed tracking table.

## Related

- **Specs:** `docs/superpowers/specs/2026-12-18-bridge-repairs-actions-times-design.md`
- **ADRs:** ADR-019, ADR-093, ADR-124, ADR-139, ADR-141, ADR-142, ADR-143, ADR-144, ADR-145, ADR-147
- **Code:** `silly_kicks/bridge.py` (`to_frames`, `on_pitch_view`, `_fill_held`),
  `silly_kicks/tracking/preprocess/_dedup.py`, `silly_kicks/tracking/_elastic_sync.py`
- **Tests**, for each section of the decision:
  - 1 (missing rows): `tests/test_bridge_on_pitch_view.py`
  - 2 (the time base): `tests/tracking/test_elastic_sync.py`, `tests/test_bridge_frames.py`,
    `tests/test_bridge_frames_per_provider.py`
  - 3 (the fill): `tests/test_bridge_hold.py`, `tests/test_bridge_frames_per_provider.py`,
    `tests/test_bridge_released_frames.py`
  - 4 (the sites), in `tests/tracking/`: `test_press_commitment.py`, `test_opponent_resolution.py`,
    `test_defensive_credit_lane_blocker.py`, `test_defensive_credit_rules.py`, `test_defensive_credit_orchestration.py`,
    `test_line_breaking.py`, `test_packing.py`, `test_structural_pass.py`, `test_receiver_model.py`,
    `test_ball_contact.py`; and `tests/positioning/test_compute.py`, `tests/positioning/test_objectives.py`,
    `tests/gkdv/test_missing_position_sites.py`, `tests/gk_decision/test_reconstruct.py`,
    `tests/restdefense/test_windows.py`, `tests/corners/test_zones.py`, `tests/causal/test_confounders.py`
