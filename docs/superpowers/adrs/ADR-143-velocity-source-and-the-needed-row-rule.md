# ADR-143: One velocity mark, a one-sided fit at a gap edge, and the needed-row rule for a frame DAS

| Field | Value |
|---|---|
| **Date** | 2026-12-13 |
| **Status** | Accepted |
| **Deciders** | Per point. Points 1 and 2 (the mark; the one-sided value at a player gap edge): Karsten Nielsen, the owner's decision of 2026-12-13; the ball gap edge is a ruling of the supervisor under that decision. Acceleration at a gap edge stays NaN: a ruling of the supervisor, told to the owner as a fact. Point 3 (the needed-row rule): a ruling of the supervisor under the owner's decisions of 2026-12-13 (a result that needs a missing value is missing; the needed rows; the velocity of the ball), told to the owner as a fact, not objected, not approved by him. Point 4 (the offside set): the builder's choice, so that both engines name the same frames. Its count over every frame of the held matches (64 Gradient Sports, 11,849,815 frames; 7 Sportec, 1,002,644 frames), frames with fewer than two defenders that have a finite position: on 4.155.0, 0 and 0; on the cycle's library of 2026-12-14, 122,585 Gradient Sports frames (59,233 of match 10506 and 63,352 of match 10517, each with two or more defender rows) and 0 Sportec frames. On these frames a call of either engine raises `DasUnscoreableError` (the engine reads no team in possession), and each frame alone also raises in both engines, so the two engines differ on none. SkillCorner was not counted. Point 5: the gkdv sum is the owner's decision of 2026-12-13; the two gkdv probe sites (the imposed keeper position, the nearest defender) and the ghost-drop form are the builder's design under the owner's decision of 2026-12-13, read by reviewers A and B. Point 6 (the xShot and xCross model edge): a frame with no defending keeper row is the owner's decision of 2026-12-13 ("Missing", xShot and xCross; "A" for the StatsBomb 360 frames); a row with no position is the design note that reviewers A and B read and the supervisor adopted, and a ball with no velocity is a ruling of the supervisor, each under the owner's decision of 2026-12-13. Point 7 (the frame features): a design read by reviewers A and B under the owner's decisions of 2026-12-13; the selector form and the token `incomplete_frame` are rulings of the supervisor. The supervisor; reviewers A and B |
| **Amends** | ADR-120 Decision point 1 (line 24 at 4.155.0, the clause "gap-adjacent edge-NaN only") and its Negative consequence "edge-NaN near gaps" |

## Context

ADR-120 made `derive_velocities` work on a dense frame grid. Each player track is cut into segments at a gap longer
than `max_gap_seconds`, and the rows within half a Savitzky-Golay window of a gap edge got no velocity ("gap-adjacent
edge-NaN only"). The natural start and end of a track already got a one-sided fit, with no mark. So two rows with the
same derivation were served differently: a track end got a value, and a gap edge got NaN.

A reader could not tell how a velocity was made. A centred fit, a one-sided fit, a finite difference and a Kalman
state all landed in the same `vx`/`vy` columns.

The frame-level DAS (ADR-107/108) places each player of a frame on the pitch with a position and a velocity. The pack
checked the ball only. A placed player row with no position, or with a position and no velocity, still went to the
kernel. Measured on SkillCorner match 1021404 (the served frames, no blanking): at 232 frames where each placed player
was unreachable, the numba engine raised `ZeroDivisionError` (`player_poss / num_max` with `num_max` 0.0), so
`add_das`, `get_das`, `get_individual_das` and `das_at_action` failed for the whole call. The numpy engine gave 136
NaN and 96 positive partial values at those frames.

## Decision

1. **One mark.** `derive_velocities` writes one column, `velocity_source`, on every row: a `pandas.Categorical` over
   the closed domain `VELOCITY_SOURCE_VALUES = ("savgol_centred", "one_sided_fit", "finite_difference", "kalman")`.
   It is written after `apply_plausibility_guard`, and it is `<NA>` on every row whose `vx` is NaN: no velocity, no
   mark. There is no separate gap-edge mark. `reflection.py` declares it `invariant` (a provenance mark).

   | Value | Rows |
   |---|---|
   | `savgol_centred` | savgol: a row with a full centred window ("centred fit") |
   | `one_sided_fit` | savgol: the first and last `r` rows of a fitted segment, at a track end or a gap edge ("one-sided fit") |
   | `finite_difference` | a segment shorter than the window, or method `butterworth`/`ema`, away from a gap ("simple difference": `np.gradient` of the positions as the smoother left them, raw where the group was too short) |
   | `kalman` | method `kalman` (the Kalman/RTS state, "smoother") |
   | `<NA>` | no velocity: the guard, a position NaN (except under `kalman`), `length < 2`, a finite-difference gap edge |

2. **A gap edge of a fitted segment gets a one-sided value.** Under savgol, the `r` rows next to a gap of a segment
   at least one window long get the one-sided polynomial fit that a track end already gets. Every other row keeps its
   value bit for bit. **Acceleration at a gap edge stays NaN**, as released; this decision names velocity only.
   Under `butterworth` and `ema` a gap edge stays missing. Under `kalman` the smoother's value is served, as released;
   this includes a row that is present with no position (the smoother's state, marked `kalman`). The four provider
   defaults use savgol, so the held count for these two limits is 0 rows. A row next to a small bridged gap
   (`<= max_gap_seconds`) is `savgol_centred` over the interpolated positions, as in ADR-120.

3. **The needed-row rule for a frame DAS.** A frame-level DAS needs the position and the velocity of each player that
   it places. "Placed" is the kernel's own set: every player row except the excluded passer (`exclude_passer`) and an
   offside attacker (`respect_offside`). Two new pack reasons name such a frame non-scoreable before either engine
   runs: `PLAYER_POSITION_MISSING` (a placed row with no position) and `PLAYER_VELOCITY_MISSING` (a placed row with a
   position and no velocity). They apply only to a frame that passed the earlier reasons, and the velocity reason is
   not applied when the frame source declares velocity unavailable by design (ADR-063). A backstop,
   `NORMALISATION_UNDEFINED`, sits in both engines: when the per-angle normalisation maximum of any angle is not a
   positive finite number, the whole frame cannot be scored, and no value from the live angles is kept. Never a raise,
   never 0. Each public function gives its existing result for a non-scoreable frame: `get_das` and
   `get_individual_das` give NaN, `das_at_action` gives NaN, and `add_das` gives NaN with `das_source` =
   `unscoreable_frame`. `DasUnscoreableError` stays the whole-call signal. xC applies the same two reasons to the
   pass's frame (no offside in xC); the pass gets NaN (D-XC-FRAME).

4. **The offside set for the reasons.** With fewer than two finite defenders, the numpy engine draws no offside line,
   and the numba kernel draws it at the ball, so the released engines can differ on such a frame. The reasons use the
   numpy set (the smaller offside set, so the larger placed set). Both engines then name the same frames
   non-scoreable (`test_das_frame_reasons.py::test_engines_agree_on_every_reason`). The kernel's own offside rule is
   not changed by this ADR.

5. **gkdv reads missing as missing.** The gkdv DAS sum `team_das` is NaN when no attacking player has a DAS value (the
   frame cannot be scored), never the `0.0` of an empty sum. In the probe, a NaN imposed keeper position gives the
   keeper no position (never the actual position, a made dose of 0), and with no keeper position or a defender row
   with no position the nearest-defender control frame gets a row with no position (missing), never a made pick. In
   `build_ghost_frames`, a frame whose defending keeper's served ghost has no position is dropped and counted as
   `no_ghost_served`, never scored with the actual keeper in the ghost's place (a made Delta of 0) and never a raise.
   The attacking keeper's ghost is never written back, so its NaN is carried in the provenance as served and does not
   drop the frame. `no_ghost_served` counts both a frame with no served ghost and a frame whose defending keeper's
   ghost was served with no position.
6. **The xShot and xCross model edge reads missing as missing.** `add_xshot_occurrence`,
   `compute_xshot_occurrence`, `add_xcross_attempt` and `compute_xcross_attempt` give NaN for a frame whose
   features need a row that is missing: a non-ball row with no position, no row of the defending team's keeper,
   or, for every variant except `position_only`, a ball row with a position and no velocity (xShot `speed`, xCross
   `ball_speed`). A caller who names a velocity model (for example `model="default"`) on frames with no `vx`/`vy`
   column gets NaN for every frame, where 4.155.0 gave values; auto-select serves `position_only` on those frames
   instead (ADR-067). The frame
   goes through the existing frame-skip path, and one `UserWarning` per call counts these frames. 4.155.0 passed
   the NaN feature to the booster, whose learned missing branch made a probability: for the keeper features that
   branch was learned from no fit row (0 of 156,106 and 0 of 91,999); for `speed` and `ball_speed` it was learned
   from real fit rows (438 and 335), and the answer is still missing. The `position_only`
   variant reads no velocity, so a ball with no velocity does not change it. A frame whose rows are all present
   but whose feature is NaN for a defined state keeps the booster's probability: `openGoal` is NaN when the ball
   is on or behind the goal line, which is the cause of all 1,352 `openGoal` NaN fit rows.
7. **The frame features read missing as missing** (the owner's decision of 2026-12-13: a result that needs a missing
   value is missing).
   A needed row is a row the value reads; a needed row with no position, or (for a method that reads velocity) no
   velocity, makes the value missing. It is never a value from the other rows, a velocity of 0, or a NaN compare
   that reads "not blocked", "outside" or "inside".
   - **The selectors** (`compute_defensive_line`, `compute_team_shape`, `compute_collective_variables`,
     `select_back_line_players`, the shape-graph selection, `_pre_index_frames`): the mask comes from one helper in
     `silly_kicks._missing`. `compute_defensive_line` and `compute_team_shape` keep the frame's row with NaN geometry.
     `select_back_line_players` returns no rows, the public form that a frame with no outfield row of the team
     already has (no new public name); the package's callers read the private twin and its mask.
   - **The ball carrier:** `infer_ball_carrier` (both engines) gives no carrier for a frame with a player row that
     has no position, or, when `beta != 0`, a candidate within `tolerance_m` with no velocity.
   - **Pitch control:** a frame with a player row that has no position (or, for spearman and Fernández-Bornn, no
     velocity) gives a surface that is all NaN; the uniform 0.5 stays for a complete frame with no player row. Each
     reader of the surface (`at_point`, the threat, space creation, OBSO, run values, cover shadows,
     `pitch_control_at_target`) gives NaN through it.
   - **The action kernels:** an action whose defending rows hold one with no position gets NaN from the nearest
     defender, the zone density, the triangle count, andrienko and link, as `bekkers_pi` already did; `bekkers_pi`
     also gives NaN for a defender with no speed. The same holds for an action whose direction is unresolved: the
     shared context nulls its defending rows (ADR-051), and 4.155.0 read them as no defender (0, or every defender in
     the triangle). Under
     `use_ball_carrier_max`, a ball row that is present with no position or no velocity gives NaN; a linked frame
     with no ball row keeps the base model (3.30.0). The actor pre-window is a track:
     one blank sample makes the arc NaN; the displacement is NaN only when its first or last sample is blank.
   - **The off-ball runs:** a candidate with a window sample that has no position, or a measured peak with a missing
     speed sample, has an unknown peak. When its known samples decide both gates (a known displacement at or above
     its gate, and a known peak at or above its gate, because a missing sample can only raise the peak), it is a run
     with `peak_speed_source = "run_by_known_samples"` and `peak_speed_ms` NaN; its run value and its count are read
     as for a complete run. Otherwise it is a record with `peak_speed_source = "incomplete_frame"`: no run value, and
     the disruptive run count of its action is `pd.NA`. A known displacement below its gate is no run. A runner
     with no speed sample at all gates on `displacement / duration` (`displacement_rate`), which reads only the first
     and last sample, so a blank middle sample leaves its record complete.
   - **Player influence and keeper influence:** no position on a player row makes every value of the frame NaN; a
     NaN velocity no longer reads as 0.
   - **Shape graphs and territorial defence:** the frame takes the source value `incomplete_frame` (a needed
     row of the frame has no position or no velocity) in `SHAPE_GRAPH_SOURCE_VALUES` and in the territorial-defence
     domain; its metrics are NaN. The released values keep their meaning.
   - **The ghost GK:** a served row reads each outfield player, the defending keeper and the
     ball, and the ball's velocity for a model that reads it. An incomplete row is served NaN with
     `ghost_gk_source = "incomplete_frame"` and left out of training. A defending team with a row that has no position
     has NaN compactness, line width and defenders behind the ball, and leaves no velocity state: the next frame reads
     it as a frame with no predecessor. `predict_density` gives a missing density where no KDE is
     fitted, never the uniform grid.
   - **The ghost outfield:** a ball or an opponent with no position (or, for a model that reads it, no
     velocity) makes the slot `incomplete_frame`: served NaN, left out of training. The model has no cross-frame
     state.
   - **Rest defence:** `count_goalside` gives `pd.NA` for a counted row or a ball with no `x`, and its
     readers pass it on. The counterfactual drops a frame with a needed row of A that has no position as
     `incomplete_frame`, and a frame with a served ghost that has no position as `no_ghost_served`. A frame with no
     row of A at all keeps its released reason: an absent team is not a row with no position.

## Documented divergences from the reference (ADR-107)

The DAS golden scenes S08 (one player with NaN `x`/`y`) and S09 (one player with NaN `vx`/`vy`) were scored by
accessible-space 2.0.15 (the recorded reference values in `reference_das_team.csv`). Under point 3 these frames cannot
be scored: both engines give NaN, with `PLAYER_POSITION_MISSING` (S08) and `PLAYER_VELOCITY_MISSING` (S09). They move
from `NORMAL_SCENES` to `PLAYER_REASON_SCENES`; `test_das_divergences.py` asserts both sides on both engines.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Keep the gap edge NaN (ADR-120 as released) | No value change | A track end and a gap edge with the same derivation are served differently; rows are lost for no measured error | The owner chose the one-sided value |
| B. A separate gap-edge mark beside the velocity | Names the gap edge | Two marks for one fact; a reader must combine them | One mark names every derivation |
| C. Score a frame DAS from the live players only | More frames scored | A number made with a player whose velocity is missing; the numba engine raised on the same input | A ruling of the supervisor under the owner's decisions of 2026-12-13: missing |
| D. One mark + one-sided gap edge + the needed-row rule (chosen) | One reading of each velocity; no made DAS value; no raise | A value change at the gap edges and at the frames named non-scoreable | — |

## Consequences

### Positive

- Each velocity says how it was made, in one closed vocabulary.
- A gap edge of a fitted segment gets the same one-sided value as a track end.
- A frame DAS is never a number made with a placed player that has no position or no velocity, and the numba engine
  no longer raises at such a frame.
- An xShot or xCross probability is never made from a missing keeper, a player with no position, or (velocity
  variants) a ball with no velocity.

### Negative

- Value changes (Hyrum): the savgol gap-edge rows go from NaN to a value (5 rows in the savgol preprocess golden); the
  frames named non-scoreable go from a value (or a raise) to NaN; the xShot and xCross frames of point 6 go from a
  value to NaN. The CHANGELOG gives the counts. On the StatsBomb 360 freeze-frames the defending keeper is often
  not in the frame, so those frames lose their xShot and xCross value.
- `velocity_source` is a new observable column with a closed domain (a new Categorical in every `derive_velocities`
  output).

### Neutral

- Butterworth, ema and kalman outputs keep every released value; only the new column is added.

## Amendment (2026-12-19): the sites of point 7 that the bridge still reaches (ADR-148)

After the three causes at the bridge (ADR-148), the sites below still read a needed row with no position on real
matches, or a named path leads a real match to them. Each gives a missing value by point 7, with a reason where the
function reports reasons. The sites: the press cue, the defensive credit (the opponents within a radius, the lane
blocker, the line-break signal, the defending totals of an action whose direction does not resolve),
`detect_line_breaking`, packing, the structural pass metrics, the expected receiver, positioning, gkdv
(`defending_gk_position_missing`), gk_decision (`player_position_missing`, `keeper_position_missing`,
`keeper_undetected`), the rest-defence gate (`ball_coordinates_missing`), the first contact (ADR-124), the causal
carrier, and the corner run vector: a snapshot row with no position gives a missing run vector (`corners/_zones.py`).
The release of ADR-148 builds these repairs, except these parts of earlier releases: the drop of an undetected keeper
(4.135.0), the route of a missing line-break signal to the undetermined ids (4.155.0), `packing_goal_threat` and the
movable defender with no position (4.156.0), and the expected receiver (4.158.0). ADR-148 holds the table of the sites.

## Amendment (2026-12-27): a removed speed or acceleration has a mark

`apply_plausibility_guard` sets a speed above 40 m/s and an acceleration above 10 m/s² to missing. One warning gave the
sums, and no row said it. The column `kinematics_removed` says it now: `speed`, `acceleration`, `speed_and_acceleration`,
and missing where nothing was removed.

**The acceleration of the ball has no bound.** 10 m/s² is a bound for a player, and a kicked ball is above it. On the
47 matches of the sample 522,392 rows (Gradient Sports), 335,610 (SkillCorner) and 162,448 (DFL) have their value back.
A ball above 40 m/s still loses its speed, keeps its acceleration and has the mark `speed`. No function of the library
makes a value from a stored acceleration, so no metric and no fit changes.
