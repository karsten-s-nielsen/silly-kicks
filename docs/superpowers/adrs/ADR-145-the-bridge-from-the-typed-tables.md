# ADR-145: The bridge from the typed tables to the calculations

| Field | Value |
|---|---|
| **Date** | 2026-12-16 |
| **Status** | Accepted |
| **Deciders** | Per point. The cut by layer (tracking frames first), the three providers, the end of the three converters, the stored tables, and the place of each truth change in this cycle: Karsten Nielsen (owner), 2026-12-15. The calculation edits, the released SkillCorner time, the row order, no keeper derived from positions, no link to an empty frame, the DFL speed in m/s: rulings of the supervisor, told to the owner as facts. Supervisor; reviewers A and B |
| **Amends** | ADR-142 point 11; ADR-144 point 4; ADR-006 (the kloppy orientation); ADR-004 (the adapter table); ADR-034 (the SkillCorner builder); ADR-035 (`finalize_orientation`); ADR-115 (the place of the geometry gate) |

## Context

The typed tables (ADR-142) hold each provider's match in one format. No calculation read them. The calculations take
pandas frames with the 20 columns of `TRACKING_FRAMES_COLUMNS`, and for Sportec (DFL), SkillCorner and Gradient Sports
these frames came from three converters and from three build functions of the research loader. Each of them set the
direction, the units, the ids and the flags in its own way, and each read the raw files a second time.

Two things made a direct switch unsafe. First, a result can read the last bit of a time or of a position, and the order
of the rows in a frame. Second, the released frames hid missing facts behind made ones: a ball that the file does not
place had no row, a ball state that the file does not give was "alive", and a speed had no common unit.

## Decision

1. **One pure function is the bridge.** `silly_kicks.bridge.to_frames(tables)` gives the frames of one match from its
   typed tables, for `dfl`, `skillcorner` and `gradientsports`. It reads no file and changes no input. `ingest` and
   `tracking` do not import it. It refuses a provider that has no rule, by name. A calculation keeps its signature.
   *Amended 2026-12-17 (ADR-146).* It also reads `statsbomb`, and `to_actions` gives the SkillCorner actions.
2. **What moves is a provider, and the frames move before the actions.** The old and the new frames are compared on
   held matches before a converter goes, and each changed result is listed with its rule
   (`docs/research/bridge-frames/`).
3. **A value that the tables do not have is missing.** No ball state, no height, no speed and no keeper is made.
   `speed_source` is `native` with a speed and missing without one. `visibility` is the detection flag of the
   provider (`is_detected`). A missing ball state is "not known": the reader of a stoppage says `unknown`, and a filter
   on dead balls keeps the frame.
4. **A ball row with no position stays**, also in a frame in which the file shows nobody. So a gap in the ball's track
   is visible to a reader. A frame that holds nothing is no frame to link to, and it does not move the edge of a period:
   `silly_kicks.tracking.frame_checks.rows_with_content` is the one test for it.
5. **An absent player gets a row with no position** in each frame that holds a player record, identified or not. This
   narrows ADR-144 point 4 (below). The row has the time and the ball state of its frame.
6. **The speed is in metres per second, for each provider.** The unit is a fact of the typed format, so the typed
   reader sets it: the DFL file gives km/h, and `read_dfl_match` divides by 3.6. The typed tables of 4.156.0 and 4.157.0
   gave the DFL speed in km/h.
7. **Three released forms stay for SkillCorner**, each behind one named switch of its provider record:
   - *The time.* `time_seconds` is the match clock minus the start of the period, in floating point. The SkillCorner
     actions have the same arithmetic. With a clean time on the frames alone, 338 to 396 of about 1,600 windows of a
     match got a wrong edge; with the released time 41 to 56 do; with both sides clean 0 or 1. This switch goes when the
     SkillCorner actions move and both sides count whole microseconds. *Amended 2026-12-17 (ADR-146).* It is gone.
   - *The rounding.* A position is stored as float32 in the source's direction and then turned.
   - *The order of the players* in a frame is the order of their ids as text. DFL and Gradient Sports keep the order of
     the file. An absent player stands after the others, and the ball is last.
8. **The keeper comes from the typed `players` table.** A team with no keeper there gets none, and
   `validate_keeper_count` warns for a team with 0 or more than 2 keepers. No keeper is derived from positions for these
   three providers.
9. **The research loader reads the bridge, and it stores the typed tables.** `typed_tables.zip` lies beside the raw
   files of a match. Its key holds the content of the raw files, the source of the reader and the versions of the
   packages. A file with another key is replaced. The store holds the tables and not the frames: every table of
   the read, one Parquet file each, with `tables.json` (their names) and `key.json`. So a hit, a miss and a load with
   no store give the same tables, for the actions as for the frames. No result depends on whether there is a store,
   so no token names it.
10. **The form of the frames is a part of each token.** A driver that reads the frames of the loader has
    `frames_form` in its token, and a driver that reads a stored frame tree has the name of the tree's content. So no run
    resumes from a shard that was made on other frames. There is one constant for all providers: a later change of the
    form of one provider makes each generation new.
11. **The three converters go.** `silly_kicks.tracking.sportec`, `silly_kicks.tracking.skillcorner` and the
    `convert_to_frames` of `silly_kicks.tracking.gradientsports` have no caller in the library after the move. A user
    who holds only a table of rows, and no files, has no converter for these three providers; 4.157.0 keeps the old
    ones. The converters of Metrica and of kloppy stay, because no typed reader exists for these sources.

12. **A SkillCorner corner comes from its restart marker, and its kick from the ball.** The files have no corner
    event, and the marker does not say when the ball was kicked. `identify_corners(events=, frames=)` makes one corner
    from each marker. `t_kick` is the last frame of a rest at the corner flag that a release into the field follows,
    in detected ball frames only. A rest: 0.5 s within 1 m, 3 m or less from the flag. A release: more than 3 m away
    within 1.5 s. Where no other restart is between the two possessions, the ball is not at a flag again before the
    first possession, and that possession starts 10 s or less after the kick. Most limits come from the maintainer's
    corner study of 2026-11. The control is Gradient Sports, whose events give the time: on ten matches that had no
    part in the choice of the limits the rule finds 40 of 100 kicks, 27 of them within 0.5 s and 36 within 1 s (median
    -0.18 s, worst -4.04 s). On the ten matches where the limits were chosen it finds 31 of 87, 27 and 30. So the time
    is a little early, and it stays as measured. SkillCorner gives no coded time, so the accuracy there is not
    measured. The known failure: the ball stops again 3.5 to 6 m from the flag and is kicked from there, and the rule
    gives the time at which it left the flag. Where the ball does not show the kick, the corner stays with no time,
    side and window. The corners of the actions stay for a caller without the two tables, and a warning says that
    their time is late. The other restarts get no rows of their own, and the actions do not change.
    *Amended 2026-12-17 (ADR-146).* Each restart is a row of the actions, and the corner table reads these rows. The
    arguments `events=` and `frames=` are gone. The flight of the ball gives more kicks.

### The edits in the calculations

A calculation that read the hidden missing value gets the reading of ADR-143, in the same cycle as the truth change
that shows it. There are fifteen edits. The CHANGELOG entry of the release names each one with its effect.

### The amendments

- **ADR-142 point 11** now reads: "The calculations read the common tables through one bridge (`silly_kicks.bridge`,
  ADR-145). What moves is a provider, one at a time, and the tracking frames move before the actions. A calculation
  keeps its signature. In each step the results on released and on bridged input are compared, and each change is
  listed with its rule."
- **ADR-144 point 4**, its contract, now reads: "An absent player gets a row in each frame that holds a player record,
  identified or not." On SkillCorner the broadcast often shows no player. The old contract would add 324,521 to 435,778
  rows to a match of about 1,000,000 rows, all in frames with no player. Such a frame stays visible by its ball row. The
  cost: a calculation cannot see from the frames which players are missing there; `tracking_absent` still says it.
  The 20 columns have no `on_pitch` column, so the added row carries no mark.
- **ADR-006**: the two kloppy gateways pass `Orientation.STATIC_HOME_AWAY`. The comparison of the bridge with the kloppy
  gateway on one open match found that period 2 came out turned.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Each calculation reads the typed tables | no second form of the data | each signature changes; about 60 functions move in one step | no step could be checked alone |
| B. The frames hold no truth change; each one waits for its own cycle | a pure move, and each result is equal | the bridge must make the hidden values again (a made "alive", a dropped row), and then lose them | the owner's rule: a small repair is not deferred |
| C. The frames hold the row order and the time of one common rule | no switch for a provider | results move in the last bits, and a SkillCorner window loses its right edge, with no gain in truth | the order has no truth in it; the time is right only when both sides move |
| D. Store the frames and not the tables | the fastest load | each change of the bridge makes the store old | the conversion of the raw file is the cost, not the bridge |
| E. The chosen: one pure function, the released forms behind named switches, the tables stored | one place for each rule; a change of a result has a cause that a reader can name | three switches until the actions move | — |

## Consequences

### Positive

- Each rule on direction, unit, id and flag stands in one place for three providers.
- A missing fact is visible to the calculations as missing.
- A load reads the stored tables and not the raw file, after the first one.

### Negative

- More values are missing: on the matches with an absent player, and where the ball has no position. The research
  folder gives the counts.
- A capped load still converts the whole file the first time.
- A user with a table of rows of these three providers has no converter.

### Neutral

- The frames half is done; the actions, the links, the visible area and the stoppage spans keep their sources.
  *Amended 2026-12-17 (ADR-146).* The SkillCorner actions come from `bridge.to_actions`, the StatsBomb 360 visible
  area from `bridge.to_visible_area`, and a StatsBomb 360 action links to its frame by `original_event_id`.
- The list of detection-aware providers does not change. `visibility` is filled on Gradient Sports, and no gate reads
  it there yet. *Amended 2026-12-17 (ADR-146).* Gradient Sports is in the list, and each gate reads the flag.

## Amendment (2026-12-19): the actions of three providers; the fill of held samples

- **Point 2, the actions move.** `bridge.to_actions` gives the actions of DFL and Gradient Sports from the typed
  tables, as it did for SkillCorner. Their ids take the form of the typed tables (ADR-146). The DFL branch with frames
  sets the times from the tracking (ADR-147).
- **Decision 3, a held sample.** The bridge makes no ball state, no keeper and no speed. It does make the position, the
  height and the speed of a held sample: `to_frames` puts each sample that the feed only copied on the line between the
  feed sample that it copies and the next one, or keeps the provider's copy where that line does not exist (ADR-148).
  The typed tracking table keeps the provider's values.

## Amendment (2026-12-23, ADR-150): the actions of five providers; the form of a load covers the actions

- **Point 2, the actions move.** `bridge.to_actions` gives the actions of StatsBomb and Wyscout too. So no provider is
  outside the bridge, and no script calls a converter of these two.
- **Point 10, the form of a load.** `frames_form` covers the actions as well as the frames. An events-only load of the
  pining loader names it. A count pass hands it on, and each driver with such a load has it in its token. The
  open-data loader names no form: its readers have a version by hand.
