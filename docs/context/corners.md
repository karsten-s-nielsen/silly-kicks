# Corners (TF-46 Arm 1)

The `silly_kicks/corners/` family implements the Shaw & Gopaladesikan corner-kick playbook ("Routine
Inspection", 42 Analytics) as **raw primitives** (ADR-110): tactical blends, archetype naming and
which-routine-wins rankings stay consumer-side. Arm 1 is offence (unsupervised, label-free); Arms 2
(defence coupling) and 3 (role-conditioned valuation) are later cycles.

## Pipeline

1. `identify_corners(actions, provider=)` — the direct/short/unclear corner table (per-provider; the SkillCorner GI
   `start_type` / `game_interruption_before` tokens, the sportec/IDSSE DFL corner, the SB360 freeze-frame corner).
   **SkillCorner: give `events=` (the `dynamic_events` table) and `frames=`** (ADR-145). Its files have no corner
   event, so the corner of the actions is the first possession after the corner: 105 of 275 corners on 30 matches,
   with the end of that possession as `t_kick` (late by 1.1 to 10.3 s, median 4.0 s, on the 45 that can be checked)
   and the other side on 14 of these 45. With the two tables each restart marker is one corner, and `t_kick` is the
   last frame in which the ball rests at the flag before it goes into the field (the limits and the control: ADR-145,
   point 12). Where the ball does not show the kick (157 of 275) the corner stays with no `t_kick`, place, side or
   window, and its shot and goal counts are `<NA>`. With no `events` the corners come from the actions, and a
   `UserWarning` says so. `corner_source` tells the two tables apart: `skillcorner_restart_marker` and
   `skillcorner_gi`. Both corner scripts give the two tables (`LoadedMatch.events`). The counts:
   `docs/research/bridge-frames/`. `corner_id` is a within-table per-match chronological `int64` grain key — join
   cross-table on the stable natural key `(game_id, period_id, t_kick)`, never on `corner_id`. A corner with no
   `t_kick` has no such key: leave it out before a join, because pandas pairs a missing key with each missing key.
2. `add_corner_windows(corners, frames, contacts)` — per-corner timing: `t_init` (`t_kick - 2 s`),
   `t_target` (`min(first_contact + lead, t_kick + cap)`), the first-contact winner from the shipped
   TF-79 `first_contact_in_window` (NaN when unresolved — NO GI fallback); SB360 freeze corners take the
   kick frame. `first_possession_time` is a GI diagnostic.
   **The first contact can be the kick itself**, because the window leaves no player out (measured on 47 matches with
   4.158.0). On SkillCorner it comes at most 0.2 s after the kick on 37 of 115 corners. `t_target` is then too early:
   it is less than 1.5 s after the kick on 56 of 118 corners. Such a run loses up to a quarter of its time. On
   Sportec the time of the event is early, and the first contact is the taker's on 48 of 57 corners. 43 of the 57
   have a contact at the flag, and on 13 of these `t_target` comes before it. On Gradient Sports the first contact is
   the taker's on 16 of 69 corners. So `winner_team_id` and `winner_player_id` can name the taker. The repair is
   planned in the bridge, before the new fit of the two models (`TODO.md`).
3. Put every corner in the canonical corner frame, so one orientation: the corner's team attacks toward x = 105
   (ADR-028), and the corner is on the canonical side (Y-flip for right-flag corners). The frames of a match show
   each team in one direction for a period, so one of the two teams attacks toward x = 0 in them. The direction comes
   from the frames' `team_attacking_direction`, through the library's seam `acting_team_attacks_rtl`; the positions
   of a team that attacks right to left are turned by 180 degrees (x to 105 - x, y to 68 - y). A team with no
   direction in the frames gets no snapshot, so its corner gets a NaN run vector, and the seam warns
   (`OrientationUnresolvedWarning`) when no direction resolves at all. A direction is never guessed. Where both teams
   of a period carry one direction, the label does not say where one team attacks: each corner of the period gets a
   NaN run vector, with the same warning. StatsBomb freeze frames are this case (`snapshot_to_tracking_frames`: each
   frame is in the direction of its own event's team). On 20 StatsBomb matches, 43 of 148 direct corners had a vector
   in 4.156.0 (18 from the right end, 25 all 0 from an opponent's frame), and now none has. A turn by the team of the
   frame's event is planned (`TODO.md`).
4. `compute_corner_run_encoding(windowed, frames, model=RunZoneModel)` — each attacker's run encoded as
   (initial zone × target zone) via Gaussian responsibilities → the per-corner run vector (the NMF term
   matrix). Occupancy rule: only players whose target lands in the goal-centre-radius region
   (`goal_radius_m = 25.0`: box + top-of-box + second-ball edge) contribute (spec §16; a stationary
   second-ball holder counts, no displacement threshold). The snapshots come from the public `FrameSnapshots`: one
   (period, team) index per match, built once per call and only when a corner needs it (ADR-068; short or unclear
   corners alone read no frames). `canonical_pair(period, team_id, side, t_first, t_second)` gives the team's
   players at two times in the canonical corner frame (step 3). It is the one snapshot path: the encoder, the fit
   script (`scripts/build_corner_routines.py`) and the validity script (`scripts/validate_corners.py`) all call it,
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
5. `compute_corner_routine_features(encoding, model=CornerRoutineModel)` — NMF routine-feature
   coefficients; `cluster_corner_routines` groups corners (agglomerative, raw assignments only).
6. `compute_corner_chance_quality(windowed, actions, xg_column=)` — descriptive per-corner `n_shots` /
   `n_goals` (model-free, always) + provider-native `sum_xg` (honest-NaN where absent — silly-kicks
   ships no xG model, ADR-110).

## Fitted models (ADR-011 params-only, bundled in the wheel)

- `RunZoneModel` (GMM): `_run_zone_weights/default` — init (6) + target (7, BIC-selected over the
  goal-radius region) Gaussian mixtures; `encode_runs` serves pure-numpy. Fail-closed load: SHA256 +
  chirality fingerprint + feature contract (`goal_radius_m`).
- `CornerRoutineModel` (NMF): `_routine_weights/default` — rank-elbow basis (`alpha = 0.0`);
  orientation-NEUTRAL (no chirality — it factors already-oriented run vectors). Fail-closed load: SHA256.
- Both carry a `training_commit` stamp (fit on a clean tree, `require_clean_tree`, ADR-037) and a
  wheel `MODEL_CARD.md` (receiver pattern — wheel-bundled, not HF-published; the xy-encoder modality
  does not fit the frame-scorer Hub harness). Classified `frame_geometry` in `WEIGHTS_CLASSIFICATION`
  (ADR-106 float32 policy) and carried by the corner-scoped `tests/corners/test_bundled_weights.py`.
- **Both bundles are the fit of 2026-10-18, made before the direction repair of the encoder.** That fit read a
  team's positions as the frames showed them. Three of the six initial zones are images of the other three under a
  turn by 180 degrees (0.47 of the initial weight). On the repaired encoder the 21 run columns of the image zones
  hold at most 0.0001 of a corner's vector (178 direct corners of 47 Gradient Sports, Sportec and SkillCorner
  matches); no vector sum changed for a corner whose team attacks toward x = 105 in the frames (0 of 95). The two
  model cards say the same. No new fit is made yet. 787 of the 2,702 corners of the fit are StatsBomb corners (438
  from the wrong end); a fit through the repaired path takes none of them. Its SkillCorner corners were read at the late
  time above, so do not read routines of SkillCorner corners from these two bundles. The encoder gives a vector for 113
  of the 275 corners, and a new fit takes these 113 (63 before). The fit script and the validity script
  read the repaired path, and their shard versions changed, so a run never resumes from a shard of the old path.

## sportec `corner_crossed` (ADR-127)

`sportec`/IDSSE `corner_crossed` discriminates via the DFL `play_height` qualifier (`high` → crossed),
replacing a fictional target/placing vocabulary that matched 0/57 corners. VALUE-CHANGING (~93% of DFL
corners flip `corner_short` → `corner_crossed`); SemVer minor; measured consumer blast radius (the
`type_corner_crossed`/`_short` one-hots, `defensive_credit` bravery) shifts toward correctness, no
retrain.

## Construct validity (§12)

`docs/research/corner_routines/` (README + `metrics.json`): the per-routine chance-quality metric
**discriminates teams on `n_shots` (p = 0) and survives net-of-team** (opponent leave-one-out +
routine fixed-effect) — a corner shot-generation instrument, not a team-quality ranking. `n_goals` /
`sum_xg` are underpowered; season-to-season transfer is not established. Reported, not gated; §12.6
convergent timing (TF-79 vs GI) and §12.7 SB360 init-divergence bound the serve error. **The memo was not made again
after ADR-145.** 2,993 of its 6,082 corners are SkillCorner corners, taken from the actions at a late time (a median of
4.0 s on the 45 corners of a 30-match sample where the kick is known). A SkillCorner corner whose first possession has a
shot, or is the other team's, is not among them. The verdict on `n_shots` and check 12.6 rest on these corners.

## References

- Spec: `docs/superpowers/specs/2026-10-16-tf46-corner-offence-design.md`.
- Plan: `docs/superpowers/plans/2026-10-16-tf46-corner-offence.md`.
- ADRs: ADR-110 (raw primitives), ADR-011 (trained-model lifecycle), ADR-037 (clean-tree provenance),
  ADR-127 (sportec corner-crossed). `NOTICE`: Shaw & Gopaladesikan attribution (ADR-005).
