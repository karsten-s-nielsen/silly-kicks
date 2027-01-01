# Ingestion: one typed format

Class-2 context for `silly_kicks/ingest/` and `silly_kicks/bridge.py`. The decisions are in ADR-142 (the format),
ADR-144 (the off-pitch mark), ADR-145, ADR-146 and ADR-150 (the bridge) and ADR-141 (a missing period or time). The rules of each adapter are in its `_map.py` module docstring.

## What it is

- `silly_kicks.ingest` reads each supported provider's files once into typed Arrow tables. Each table has one declared
  `pyarrow.Schema` in `silly_kicks/ingest/schema.py` (`declared_schemas`).
- The readers: `read_dfl_match` (Sportec / IDSSE), `read_gradientsports_match`, `read_skillcorner_match`,
  `read_statsbomb_match` (with SB360), and `read_wyscout_match` / `read_wyscout_matches` (Wyscout v2). Each returns
  `MatchTables`: the tables and an `IngestReport`.
- Each adapter has one file read (`_read.py`, the only I/O) and one pure map (`_map.py`: records in, tables out), as
  the `providers/` parse ports.
- The calculations read these tables through one bridge (below), one provider at a time (ADR-142 point 11).

## The bridge

- `silly_kicks.bridge.to_frames(tables)` gives the tracking frames of one match: the 20 columns of
  `TRACKING_FRAMES_COLUMNS`, with text ids, 105 x 68 m, the home team from left to right in each period. It is pure. It
  reads the tables of `FRAME_TABLES`, and for StatsBomb the events and the 360 tables. It has a rule for `dfl`,
  `skillcorner`, `gradientsports` and `statsbomb`.
- **StatsBomb 360:** one frame for each event with a record, and two more columns, `is_actor` and `original_event_id` (22 in all).
  `link_actions_to_frames` joins by that id, so an action gets the picture of its own event, or none. The players have
  no id: their numbers count the rows of the match. A record of another event's picture gets the direction and the teams
  of that event (`direction_team_id`, ADR-146 point 10). A record whose direction is not known is in `left_out` with the
  reason `direction_not_known` (2,079 of 814,454 records on 263 matches).
- `silly_kicks.bridge.to_visible_area(tables, actions)` gives the seen area of each action, with the acting team to the
  right. The frames have the direction of the match, so a reader that compares the two turns the area first.
- `silly_kicks.bridge.to_actions(tables, frames)` gives the actions of a match of each provider, with the ids of the
  typed tables: DFL `game_id` "DFL-MAT-...", and the Gradient Sports ids (the four tackle id columns
  among them) as text. `original_event_id` of Gradient Sports and Wyscout is the text of the converter's number (ADR-155). SkillCorner: with no `frames` the ball is not known, so no restart has the time of its kick. DFL:
  with `frames`, each action takes the time of the frame that the elastic alignment gives it, and `time_source` says
  `"elastic"`, `"event"` or `"derived"` (ADR-147); with no `frames` the times are those of the events file.
- **One more table of a SkillCorner match** (ADR-146), which `identify_corners` reads. It changes no action:
  `silly_kicks.bridge.to_possession_starts(tables)`, the start of each possession. Its action row has the time of its end.
- **The kick of a SkillCorner corner, free kick or throw-in that only the provider's estimate of the ball shows** is in
  the action row, with `time_source` `"kick_estimated"`. Its accuracy cannot be measured on SkillCorner.
- **StatsBomb and Wyscout actions** (ADR-150): `to_actions(tables)` gives the converter the facts of the typed tables in
  the form of the provider's file, so the converter keeps each rule. Frames change nothing. An event of `left_out` gives
  no action. A Wyscout action whose player the file does not name (`playerId` 0) has a missing player. The converters
  called directly give the same text ids (ADR-155).
- `silly_kicks.bridge.on_pitch_view(frames, tables)` gives the frames without the player rows that the typed `on_pitch`
  mark puts off the pitch. A null mark and an absent player keep their rows; the ball rows stay. Call it once after
  `to_frames`: `on_pitch_view(to_frames(tables), tables)` (ADR-148).
- `to_frames` puts each sample that the feed only copied (a Gradient Sports position held for 2 frames) on the line
  between the feed sample that it copies and the next one, or keeps the provider's copy where that line does not exist.
  No column marks a filled row; the typed tracking table keeps the provider's values (ADR-148).
- A value that the tables do not have is missing in the frames: the ball state of SkillCorner and Gradient Sports, the
  height of a Gradient Sports player, a speed that the file does not give.
- A ball row with no position stays. A player whom the codes put on the pitch and who has no record gets a row with no
  position, in each frame that holds a player record.
- `silly_kicks.tracking.frame_checks` has the checks on a table of frames: `rows_with_content` (does the row hold
  something), `validate_off_pitch_rows`, `validate_keeper_count`, `geometry_rate_gate`.
- **Adding a provider**: one entry in the `_PROVIDERS` table of the module, and its frames compared with the released
  ones on held matches. A difference of a provider is a named field of `_Provider`, with its reason beside it.
- The research loader stores the tables that the bridge reads beside the raw files of a match
  (`scripts/_typed_store.py`, `docs/context/corpus-drivers.md`).

## The tables

- The common tables: `metadata`, `teams`, `players`, `persons`, `periods`, `events`, `tracking`, `tracking_absent`,
  `tracking_repeats`, `tracking_unidentified`, `officials_tracking`, `left_out`. Each provider adds its own tables
  (for example `events_wyscout`), so each source field has one typed column.
- Tracking follows the typed table of UnravelSports. Events use our own table. Times are `duration[us]` from the zero
  of each period.
- Each column has a kind (`Kind`), and the kind gives its Arrow type. Each integer is `int64` and each real is
  `float64`, in every table. A column may hold a list of values of its kind; its type is then the list of the
  kind's type. One column does: `events_statsbomb.related_events`, `list<string>`.
- Positions are CDF metres, centred on the pitch. The orientation is `static_home_away`: the home team attacks to
  positive x in each period.
- `speed` is in metres per second. A DFL file gives km/h, and its reader converts the value (ADR-145).
- `periods.home_attacks_right` holds the direction that the adapter applied to the period. `periods.direction_source`
  states its source (`silly_kicks.ingest._anchor`): `provider`, `keeper_anchor`, `provider_unchecked` or
  `keeper_only`.
- A period with no provider direction and no keeper to check it has no direction: both columns are null (StatsBomb,
  Wyscout). An adapter with tracking gives null positions in such a period and counts it in
  `IngestReport.unoriented_periods`.
- Every tracking row carries `on_pitch` and `on_pitch_source` (ADR-144), set once by `_on_pitch.py`. `on_pitch` is
  true, false or null on each player row. A false row stays in the table, and no function counts it as a player.
- A null `on_pitch` is a state that the codes do not decide: a result that needs the frame's players is missing. The
  ball row and each `tracking_unidentified` row are null. `on_pitch_source` is `provider_code` or `own_action`, and
  null exactly where `on_pitch` is null.
- `tracking_absent` lists each frame and player whom the codes put on the pitch and who has no row in `tracking`. The
  bridge adds each such player as a row with no position, in each frame that holds a player record (ADR-144 point 4,
  amended). So a result that needs the frame's players is missing for that frame.

## The rules for every adapter

- **One text form per id.** An id column is `string`. An integer id is written as `integer_id_text` gives it: `1`,
  `1.0` and `"1"` all give `"1"`. A value with no integer form is never rounded: its record goes to `left_out` with
  the reason `id_not_integer`.
- **Each record is a row or a `left_out` row.** A record with no period, no time, or a period outside the domain goes
  whole to `left_out` with its reason, and the report counts it. A record with a field that the declared structure
  does not know keeps its rows, and a `left_out` row (`undeclared_field`) holds it whole.
- **A damaged file stops the read.** Each provider raises its subclass of `ProviderFileError` (for example
  `WyscoutFileError`) and names the file, the record and the field.
- **Four checks run on each table before an adapter returns it** (`check_tables`): the schema, the domain of each
  code, the key, and the id form. A failure raises `IngestCheckError`, which names the table and the check.

## Provider notes

- **Gradient Sports.** The keepers of a period can disagree with its direction flag. The reader takes the event records
  and repairs both causes (ADR-142; `docs/context/orientation.md`):
  - A period with swapped team lists gets its lists put back under the right teams (`periods.team_lists_swapped`).
  - A period with a wrong flag is corrected by the keeper anchor (`direction_source` `keeper_anchor`).
  - A period that the test cannot decide (no events file, or fewer than 30 votes) has no certain direction. Its
    direction and positions are null, and `unoriented_periods` counts it.
- **Wyscout v2.** Each row is in its acting team's frame, so the adapter reflects each away row to
  `static_home_away`. The 17 `PLACEHOLDER_SLOTS` (an event type and a slot that the provider fills with a fixed
  number) give no position in `events`. `events_wyscout` keeps the given numbers. In each text of the matches file
  and of the shared files, each non-ASCII character is escaped a second time (`\uXXXX` as six characters). The
  adapter reads each such escape as its character. The event labels stay as given.

## Tools and tests

- pyarrow is a core dependency. The extra `silly-kicks[polars]` installs polars for a reader who works in it
  (`polars.from_arrow`); the library imports no polars. `to_pandas` gives the pandas form.
- The format tests T1 to T11 (ADR-142) run on the committed fixtures under `tests/ingest/`. T7 runs in its own CI job,
  `spark-types` (`docs/context/ci.md`).
