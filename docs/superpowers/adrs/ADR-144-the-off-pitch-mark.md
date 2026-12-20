# ADR-144: The off-pitch mark: one typed fact on every tracking row of the ingestion format

| Field | Value |
|---|---|
| **Date** | 2026-12-14; 2026-12-16 (the contract of point 4, ADR-145) |
| **Status** | Accepted |
| **Deciders** | Per point. The mark, its three values and its sources in order: Karsten Nielsen (owner), 2026-12-13. The pair rule for a SkillCorner clock time that fits two periods: the owner, 2026-12-14. The provenance domain without a `ball` value, the 1 s band for Sportec (DFL), the SkillCorner reading (frames first, then the clock; null for a player with neither) and the `tracking_absent` contract: rulings of the supervisor, told to the owner as facts. Supervisor; reviewers A and B |
| **Amends** | none (ADR-142 defines the format; this ADR adds two columns and one table to it) |

## Context

A tracking frame of a provider holds the players whom the provider tracks. The provider does not say, row by row,
whether the player is on the pitch. A substituted player can keep rows after the substitution (walking off, or a
tracker that keeps the id), and a substitute can have rows before coming on. A function that counts the players of a
frame (team shape, the defensive line, the carrier, pitch control) then counts a player who is not playing.

The providers do code the changes: Gradient Sports in its game events (`SUB`, `OFF`, `ON`), Sportec (DFL) in its
`Substitution` and `Caution` events, SkillCorner in the match file (`playing_time.by_period` frames, or the
`start_time` and `end_time` clock). A code's time and the tracking clock agree only to a precision: a row near a code
instant cannot be put on one side of it with certainty.

The owner's rule for marks is "certain or missing": a value that the data does not decide is missing, never a
guess.

## Decision

1. **One typed fact on every tracking row, set once at ingestion.** The common tables `tracking`, `tracking_repeats`
   and `tracking_unidentified` carry `on_pitch` (`Kind.FLAG`, nullable: true, false or null) and `on_pitch_source`
   (`Kind.CODE`, nullable, domain `ON_PITCH_SOURCES = ("provider_code", "own_action")`, null exactly where
   `on_pitch` is null). One shared helper, `silly_kicks/ingest/_on_pitch.py`, sets them. Each provider module states
   only its players' codes (`PlayerCodes`: the team, the decided spans, the coded instants, the own actions).
2. **The rule, in order.** (1) A row within `TOLERANCE_US` (1 s) of a coded instant of its player, in the instant's
   period, is null: its order against the instant is not certain. A change at a break (`Instant.banded` false) makes
   no row null. (2) Else a row inside a coded span takes the span's value, source `provider_code`. (3) Else a row at
   or after an own action of the player, with no coded instant of the player between the action and the row, is
   true, source `own_action`. (4) Else null. The ball row is null. A row of a player with no codes is null. A repeat
   row has the mark of its first copy; every `tracking_unidentified` row is null (no player id).
3. **The codes of each provider.**
   - Gradient Sports (`gradientsports/_spans.py`): `SUB` (off and on), `OFF` (`R`: off to the end; `I`: off until
     the next on-code; no later on-code, or another `playerOffType`: not decided), `ON`. A code's instant is the frame
     nearest by video time to the event's `startTime`; a gap over 1 s puts the code in a break. The lineup is the
     roster's `started`. Own actions: the other game events, mapped the same way, within 1 s of a frame. No events
     file: no codes, every row null.
   - Sportec (DFL) (`dfl/_spans.py`): `Substitution@PlayerIn` and `@PlayerOut`; a `Caution` whose `CardColor` is in
     `SENT_OFF_COLORS` (`red`, `directRed`, `secondYellow`: the colours that `spadl.sportec` reads as a red card).
     The instant is the event's period clock. The lineup is `Player@Starting`. Own actions: the other events.
   - SkillCorner (`skillcorner/_spans.py`): a player with `playing_time.by_period` frames is on over those frames
     (over their union where two entries overlap). An edge within `HALF_TIME_BAND_US` (2 s) of its period's first or
     last frame time snaps to that frame and is a change at the break; every other edge has a band. A player with no
     frames is read from the match clock (`start_time`, `end_time`). A clock time within 2 s of a period's last
     clock time, or of a later period's first clock time, is read as a change at the break first, even where it also
     fits another period's clock range. A clock time that fits two periods' clock ranges (added time runs past the
     nominal start of the next period) is decided by the pair rule: the exit and the entry of one substitution (same
     team, same clock time, exactly one partner each) take the one reading under which neither player has a row on
     its off side; with two readings left, the rows between the readings stay null. A player whose codes are not in
     time order under the readings that the file allows (an end before the start, or a start and an end that both
     fit two ranges) has no codes: every row is null, and the read of the match goes on. A player with neither
     frames nor a start time has no codes: every row is null. `is_starter` is not used (the files do not state it).
     No own actions are read.
   - StatsBomb writes no tracking rows: its `tracking_absent` is empty.
4. **`tracking_absent`.** A new common table, key (`game_id`, `period_id`, `frame_id`, `player_id`), field `team_id`:
   one row per frame and player whom the codes put on the pitch (rule 2 true, outside every band) and who has no row
   in that frame. A frame with only the ball row counts as a frame. The `tracking` table stays "one row per object
   that the provider gives": the format does not invent a row. **The contract:** an absent
   player gets a row in each frame that holds a player record, identified or not. The row has no position, so a
   function that needs that player's row gives a missing result (ADR-143 point 7).
   *Amended 2026-12-16.* The contract of 4.156.0 asked for the row in each frame, with `on_pitch` true. On SkillCorner
   the broadcast often shows no player: that contract would add 324,521 to 435,778 rows to a match of about 1,000,000
   rows, all in frames with no player. Such a frame stays visible by its ball row. The cost: a calculation cannot see
   from the frames which players are missing there; `tracking_absent` still says it. The frames have no `on_pitch`
   column, so the added row carries no mark.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. No mark; each consumer drops the rows it thinks are off the pitch | no format change | each consumer guesses again, differently; no provenance | the guess is silent, against "certain or missing" |
| B. Drop the off-pitch rows at ingestion | consumers need no change | the rows are provider data and are lost; a wrong code deletes data | the format keeps every row the provider gives |
| C. A two-valued mark (on or off), with near-instant rows put on one side | simpler readers | the side of a row within the code's precision is a guess | a row whose order is not certain is null ("certain or missing") |
| D. The chosen: a three-valued mark with its source, set once, one helper | one rule for all providers; a reader can see why a row is true or false | readers must handle null | — |

## Consequences

### Positive

- Every tracking row says, with its reason, whether the player is on the pitch, or that the data does not decide it.
- One helper holds the rule; a new provider states only its codes.
- `tracking_absent` names the frames where a player whom the codes put on the pitch has no row.

### Negative

- Null rows: a row near a code instant, a row of a player with no codes (SkillCorner: also a clock player whose
  codes are not in time order), and the rows of an undecided SkillCorner pair. A consumer that needs to know who is
  on the pitch gets a missing result there.
- SkillCorner, held data (909 matches): 5,925 players have neither frames nor a start time, in 600 matches, so their
  rows are null (a lower bound on all-null players). The count of their rows is not measured.

### Neutral

- In this release no library function reads `on_pitch`, `on_pitch_source` or `tracking_absent`; the library frames
  are built from the provider adapters, not from the format.
- The mark adds two nullable columns to three common tables and one table. A reader that selects columns by name is
  not affected; a reader that compares the whole schema sees the new columns (ADR-142's schema test pins them).

## Amendment (2026-12-19): the library reads the mark

The Neutral consequence "no library function reads `on_pitch`" no longer holds. `silly_kicks.bridge.on_pitch_view(frames,
tables)` drops the player rows whose `on_pitch` is false, one call after `to_frames`. A null mark keeps its row, and the
rows that `to_frames` adds from `tracking_absent` stay. The loader and the DFL branch of `to_actions` apply it (ADR-147,
ADR-148). The rows stay in the typed tables.
