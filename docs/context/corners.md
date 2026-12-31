# Corners (TF-46 Arm 1)

The `silly_kicks/corners/` family implements the Shaw & Gopaladesikan corner-kick playbook ("Routine
Inspection", 42 Analytics) as **raw primitives** (ADR-110): tactical blends, archetype naming and
which-routine-wins rankings stay consumer-side. Arm 1 is offence (unsupervised, label-free); Arms 2
(defence coupling) and 3 (role-conditioned valuation) are later cycles. The keeper of Arm 2 is here (step 7, ADR-151).

## Pipeline

**Each id is text or missing** (`silly_kicks.typed_ids`), as the bridge gives it, and the package compares ids with a plain
`==`. A public function refuses a table with another form (`TypeError`). Give such a table to `to_typed_ids` one time,
before the first call: the actions, the frames, the contacts, `gi` and `possessions`. The ids in each output are text too.

1. `identify_corners(actions, provider=)` — the direct/short/unclear corner table, from the corner rows of the actions
   (ADR-146). `corner_id` is a within-table per-match chronological `int64` grain key. **The keys across tables:** in one
   build of the actions `(game_id, action_id)` names the row of a corner. Across builds
   `(game_id, original_event_id, action_provenance)` names it, after the reader takes the corner rows alone. `corner_id`
   and `t_kick` are no such key: `corner_id` is the place of the corner in the order of its game, and in another build a
   corner can have a time and another number. `kicker_player_id` comes from the row.
   **SkillCorner:** its files have no corner event, so the converter makes a row from each restart marker and takes
   the time of the kick from the ball. On 30 matches the detected ball shows the kick of 205 of 275 corners (118 in
   4.158.0), and the provider's estimate of the ball alone shows 33 more. With no kick the corner stays with no
   `t_kick`, place, side or window, and its shot and goal counts are `<NA>`. `kicker_player_id` is missing there,
   because the files do not name the taker. A table with no column `time_source` is of an older release: its corners
   are the first possession after the corner, and a `UserWarning` says so. `corner_source` tells the two apart
   (`skillcorner_restart_marker`, `skillcorner_gi`).
   **What the table says of a SkillCorner kick** (ADR-146, the amendment of 2026-12-24). `kick_time_source` is `kick`
   (the detected ball shows it), `kick_estimated` (only the provider's estimate of the ball shows it), `reception` (no
   kick is seen, and the time of the row is a limit) or missing. `t_kick_earliest` is the end of the possession before
   such a corner, and `t_kick_latest` is the first touch. `touch_x`, `touch_y` are the place of that touch. For a
   corner with a kick, detected or estimated, the first touch comes from `possessions=to_possession_starts(tables)`
   alone: without it none of the 238 corners with a kick has a `t_kick_latest`, and `add_corner_gk` then says
   `moment_not_known`. The estimated kick stands in the action row (ADR-146, the amendment of 2026-12-26). It is
   coarse: on Gradient Sports the same rule lies within 0.5 s of the coded kick on 0.744 of 125 corners. It has no
   mark in the encoding, so read `kick_time_source` before you use a run vector that rests on it. `corner_routines`
   does not learn from it.
2. `add_corner_windows(corners, frames, contacts)` — per-corner timing: `t_init`, `t_target`
   (`min(first_contact + lead, t_kick + cap)`) and the winner of the first contact of another player than the kicker.

   | Provider | `t_init` | `t_target` |
   |---|---|---|
   | Sportec (DFL) | the kick from the ball, at most 5 s from the event (50 of 57 corners); otherwise the event | the first contact, or the cap |
   | Gradient Sports | the event, with its coded time | the first contact, or the cap |
   | SkillCorner | the kick | the cap of 2 s. The first contact cannot be measured there: the best rule named the winner right on 56 corners and wrong on 55. So a corner has no winner |
   | StatsBomb 360 | the picture of the kick | of the later pictures, the nearest to the cap, if it is at most 1 s from it |

   On each source but SkillCorner and StatsBomb 360, the first contact is not known where a ball frame with no position
   can hide it, or where no frame shows the window (ADR-124). Such a corner has no target time and no winner, and its
   `target_snapshot_source` is `first_contact_not_known`. `first_possession_time` is a GI diagnostic. `t_kick_ball` is the
   kick that the ball shows on DFL; `t_kick` stays the time of the event there.
3. Put every corner in the canonical corner frame, so one orientation: the corner's team attacks toward x = 105
   (ADR-028), and the corner is on the canonical side (Y-flip for right-flag corners). The frames of a match show
   each team in one direction for a period, so one of the two teams attacks toward x = 0 in them. The direction comes
   from the frames' `team_attacking_direction`, through the library's seam `acting_team_attacks_rtl`; the positions
   of a team that attacks right to left are turned by 180 degrees (x to 105 - x, y to 68 - y). A team with no
   direction in the frames gets no snapshot, so its corner gets a NaN run vector, and the seam warns
   (`OrientationUnresolvedWarning`) when no direction resolves at all. A direction is never guessed. Where both teams
   of a period carry one direction, the label does not say where one team attacks: each corner of the period gets a
   NaN run vector, with the same warning. The frames of
   `snapshot_to_tracking_frames` are this case. The StatsBomb frames of the bridge give each team its own direction.
4. `compute_corner_run_encoding(windowed, frames, model=RunZoneModel)` — each attacker's run encoded as
   (initial zone × target zone) via Gaussian responsibilities → the per-corner run vector (the NMF term
   matrix). Occupancy rule: only players whose target lands in the goal-centre-radius region
   (`goal_radius_m = 25.0`: box + top-of-box + second-ball edge) contribute (spec §16; a stationary
   second-ball holder counts, no displacement threshold). The snapshots come from the public `FrameSnapshots`: one
   (period, team) index per match, built once per call and only when a corner needs it (ADR-068; short or unclear
   corners alone read no frames). **A run needs a frame within 0.2 s of its start and of its end**; else its vector is
   missing. `init_frame_time`, `init_detected_share` and `target_detected_share` say which frame gave the start, and how
   many of the team's players the camera saw at each end. An estimated place stays in the vector.
   `canonical_pair(period, team_id, side, t_first, t_second)` gives the team's
   players at two times in the canonical corner frame (step 3). It is the one snapshot path: the encoder, the rows of a
   fit (`prepare_corner_routine_training_data`) and the validity script (`scripts/validate_corners.py`) all call it,
   so a fit reads a corner as the encoder does (`test_the_encoder_and_the_corner_scripts_read_one_snapshot_path`).
   It reads `nearest(period, t, team_id)` per lookup; its answers for a
   missing period or time are ADR-141's; it reads the period and time of every player row once, so a text with no
   number in any of them is refused (`ValueError`). A corner with no period stays in the whole chain (ADR-141's
   amendment of 4.155.0): `identify_corners` keeps it last in its game with `period_id` `<NA>`, the encoding gives it a
   NaN row, `add_corner_windows` gives it no window, and `compute_corner_chance_quality` gives it `<NA>` counts and NaN
   xG; every other corner keeps its values. The corner scripts build one index per match the same way. The
   index keeps no copy of the frame table (a few numbers per frame row): the encoding's peak memory above its inputs
   is about 0.7 of the frames table on a 15-column table of 2.76 million rows (about 0.5 on 4.153.0), by the
   supervisor's probe and the guard `test_frame_snapshots_copies_no_frame_table`.
   **A StatsBomb corner has places and no run vector.** A 360 picture names no player, so a run needs a pairing of two
   pictures. The best pairing that we found kept 84.4% of the run vector on a final test, and the limit was 90%.
5. `compute_corner_routine_features(encoding, model=CornerRoutineModel)` — NMF routine-feature
   coefficients; `cluster_corner_routines` groups corners (agglomerative, raw assignments only).
6. `compute_corner_chance_quality(windowed, actions, xg_column=)` — descriptive per-corner `n_shots` /
   `n_goals` (model-free, always) + provider-native `sum_xg` (honest-NaN where absent — silly-kicks
   ships no fitted xG model, ADR-152; `silly_kicks.xg` makes one).
7. `add_corner_gk(windowed, frames, actions=)` — where the defending keeper stands at the kick (`gk_setup_*`) and at the
   first touch (`gk_touch_*`), how many attackers are within 2 m (a lower and an upper bound), how far the keeper moved,
   and if the keeper claimed or punched the ball (ADR-151). A place that the camera saw goes first.
   Where too few frames show the keeper, the provider's estimate is read and `gk_*_reads_estimate` is true.
   `gk_*_source` says why a reading is missing. `compute_corner_gk_coverage` gives the camera's share for each match. On
   16 SkillCorner matches 71 of 155 corners have a reading at the kick, 120 at the first touch and 62 at both
   (exploratory). It does not measure the quality of a position. The settings are in `CornerKeeperParams`.

## Fitted models (ADR-011 params-only, bundled in the wheel)

- `RunZoneModel` (GMM): `_run_zone_weights/default` — init (6) + target (13, BIC-selected over the
  goal-radius region) Gaussian mixtures; `encode_runs` serves pure-numpy. Fail-closed load: SHA256 +
  chirality fingerprint + feature contract (`goal_radius_m`).
- `CornerRoutineModel` (NMF): `_routine_weights/default` — rank-elbow basis (`alpha = 0.0`);
  orientation-NEUTRAL (no chirality — it factors already-oriented run vectors). Fail-closed load: SHA256.
- Both carry a `training_commit` stamp (fit on a clean tree, `require_clean_tree`, ADR-037) and a
  wheel `MODEL_CARD.md` (receiver pattern — wheel-bundled, not HF-published; the xy-encoder modality
  does not fit the frame-scorer Hub harness). Classified `frame_geometry` in `WEIGHTS_CLASSIFICATION`
  (ADR-106 float32 policy) and carried by the corner-scoped `tests/corners/test_bundled_weights.py`.
- **Both bundles are the fit of 4.162.0 (`519ef0b`)**, on 895 SkillCorner, 327 StatsBomb and 7 Sportec matches
  (ADR-146). The zones learned from 8,220 direct corners, and the routines (rank 14 of 78 run columns) from the 3,367
  tracked ones whose start a frame shows. A StatsBomb corner gives places alone. **Compute each stored run vector, routine
  feature and group again.** Since 4.159.0 the end zones have the same numbers, and here they are equal to those of
  4.161.0. The start zones move by 0.3 m to 3.7 m. Routines 2, 11 and 13 are new, and 5 and 12 keep their number with a
  weak match (cosine 0.77 and 0.71). A column of 4.158.0 or earlier (42 columns) means something else. The fit script
  and the validity script read the encoder's own path, and their shard versions changed, so a run never resumes from a
  shard of the old path.
- **The form of a fit:** `--places all` (the default) learns from each place, and `--places detected` from the detected
  places. `detected` leaves out the one place that StatsBomb codes for the corner taker, 0.06 m from the flag: no camera
  measured it, and it made a start zone that was a point. `metrics.json` holds `fit_on_detected_places_alone`,
  `n_places_estimated`, `n_places_left_out` and `cv.zone_loglik_detected`.
  On 467 SkillCorner matches the camera saw 9,083 of 20,380 start places and 22,392 of 35,118 end places.
- **The rows of a fit come from the library** (ADR-140): `prepare_corner_routine_training_data(actions, frames, provider=)`
  gives the place of each attacking player at the start and at the end of each direct corner. It leaves out a corner with
  no match, no period, no kick time or a kick that only the estimated ball shows, and counts it (`return_left_out=True`).
  `corner_places_and_runs` joins the two places, and `corner_term_matrix` makes the table that `CornerRoutineModel.fit`
  reads.
- **The fit is a trainer** (ADR-128): `scripts/train_corner_routines.py` declares a `PIPELINE` and an `ADAPTER`, and one
  HF job, `corner_routines`, gives both bundles (`run_zone/` and `routine/`, each named by `output_dir` in
  `docs/artifacts/manifest.toml`). Its W1N1 against W2N2 parity test is `tests/scripts/test_parity_corner_routines.py`.
  Three gates judge the fit: the zones against one zone, the routines at the chosen rank against rank 1 on the same
  zones, and no zone that is a point (each spreads at least 0.1 m in each direction; `cv.narrowest_zone_m`). The trainer
  writes both bundles and records the three answers (`acceptance`); the `verify` step of a refit campaign
  reads them. They are floors that catch a broken fit; no skill claim rests on them. The parity tolerance of the job is
  zero (owner, 2026-12-23): three fits of one data revision on the HF machines gave equal numbers. So a rematerialize
  run with a worse value stops. One fit on another kind of machine (arm64) gave each weight of 4.162.0 within 3e-12, so
  its score can be worse in the last digits.
- **A refit keeps the released numbers** (since 4.160.0; `keep_numbers` in the trainer). A run column and a routine column
  are numbered by the place of the zone or the routine in the model, and a fit gives its parts in any order. So the
  trainer compares the fit with the pair of the wheel. A start zone, an end zone (by its mean) or a routine (by the
  direction of its basis row) takes the number of the released one when each is the nearest of the other. A part with no
  partner takes a free number, and `metrics.json` lists that number in `new_numbers`: a stored value of it means something
  else. With another count of parts no number is kept, because a stored vector then has another width. A routine with a
  partner also takes the length of the released basis row: the fit leaves this length free, and a row that is c times
  longer gives values 1/c times as large. A row that then equals the released one within 1e-12 is the released row, so a
  refit on equal data gives the released file again (since 4.161.0). The rule changes the order of the parts and these
  lengths, not the fit. The trainer refuses a pair with an inactive end zone, because the run columns skip it.

## sportec `corner_crossed` (ADR-127)

`sportec`/IDSSE `corner_crossed` discriminates via the DFL `play_height` qualifier (`high` → crossed),
replacing a fictional target/placing vocabulary that matched 0/57 corners. VALUE-CHANGING (~93% of DFL
corners flip `corner_short` → `corner_crossed`); SemVer minor; measured consumer blast radius (the
`type_corner_crossed`/`_short` one-hots, `defensive_credit` bravery) shifts toward correctness, no
retrain.

## Construct validity (§12)

`docs/research/corner_routines/` (README + `metrics.json`): **it is not shown that teams differ in `n_shots` net of the
opponent** (orders of whole matches inside one season of the opponent, p = 0.166). 4.162.0 said that the signal survives the
opponent; its test also finds an effect on made data with none. The memo reads no `sum_xg` of SkillCorner: the level of the
own xG after a corner is not shown to be right. The table describes corners and is no team ranking;
season-to-season transfer is not established. Reported, not gated; §12.7 says how far the StatsBomb start places are
from those of a tracked corner. The check of §12.6 is out: it compared two match clocks. No check shows which division
into routines is better.

**The keeper columns:** `scripts/validate_corner_gk.py` runs the validity gates on the columns of `add_corner_gk`, for each
provider alone. The unit is all corners of one keeper in one match. Each answer has two readings, with and without the
places that the library marks, and the main claim (the depth at the kick on SkillCorner) has a third one, without the
Premier League 2024/25. **On SkillCorner the depth at the kick separates the keepers of one team in one season,** with all
readings (p = 0.003) and without the marked places (p < 0.001). **Without the Premier League 2024/25 this is not shown**
(p = 0.078). That is the season of the owner's earlier analysis, so the memo does not show the claim outside it. These are
the numbers of the second run, of 2026-12-29. The first run had p = 0.039 there, below the limit of 0.04. The second run has
199 more depths, each at a kick that only the provider's estimate of the ball shows. How exact these kicks are is not
measured on SkillCorner. Neither run shows that the keeper is the cause, or that one depth is better. The start depth of the
keeper is the main claim because of an earlier analysis of the owner on one league season. 369 of the 895 SkillCorner
matches of the memo are of that season. The analysis also read a part of the next season, by team, and 267 of the matches
are of that one. So the answer of the memo on the difference between keepers, and on the same keeper in another season, is a
repeat in part. The words of the other columns: `docs/research/corner_gk_construct_validity/`. Both runs read seen keepers
alone, and a next run does the same (`readings_of_seen_keepers`).

**The xG of the corner routines:** the level of the variant `players` in `docs/research/corner_routines/` rests on shots with
a seen keeper alone. A next run also has the shots with an estimated keeper, and `xg_coverage` counts them.

## References

- Spec: `docs/superpowers/specs/2026-10-16-tf46-corner-offence-design.md`.
- Plan: `docs/superpowers/plans/2026-10-16-tf46-corner-offence.md`.
- ADRs: ADR-110 (raw primitives), ADR-011 (trained-model lifecycle), ADR-037 (clean-tree provenance),
  ADR-127 (sportec corner-crossed), ADR-146 (the restart rows, the window, no run from StatsBomb), ADR-151 (the keeper).
  `NOTICE`: Shaw & Gopaladesikan
  attribution (ADR-005).
