# ADR-142: One typed format at ingestion

| Field | Value |
|---|---|
| **Date** | 2026-12-12 (the format); 2026-12-13 (the Gradient Sports adapter amendment); 2026-12-16 (point 11, ADR-145) |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): the format (decisions of 2026-12-10 and 2026-12-12, below), the width, the id rule, and the Gradient Sports adapter (2026-12-13 03:23 EST). The rules that the owner did not decide himself are rulings of the supervisor of the cycle, named as such below. |
| **Amends** | ADR-019 for each table that this ADR adds (below); ADR-035 for the Gradient Sports tracking adapter (Decision point 9) |
| **Amended by** | ADR-155 (2026-12-30): the event id of `bridge.to_actions` is text for each provider, and a calculation of a strict package reads the id form of these tables alone |

## Context

The library read each provider's files in each calculation. Each reader learned the provider's spelling of an id, a
time, a period and a position again, and a reader that learned it wrong gave a wrong value with no error. ADR-019
(2026-06-06) rejected "Force one dtype at converter output" and chose tolerance in every comparison. The bugs of
`1`, `1.0` and `"1"` that ADR-019 tolerates kept coming back in new readers.

The owner's words (2026-12-10, verbatim):

| # | His words |
|---|---|
| W1 | "If we do that once, we should not have to deal with any id/wrong parameter formats anywhere else, every single metric should be able to simply rely one the once converted parquet format." |
| W2 | "Some columns may have to be nullable/sparse if not used by all providers, but this constant rediscovery of "bad id bugs/conversions that have been latent some release who-know-when" should simply not exist anywhere downstream." |
| W3 | "... converting to a single format (parquet, polars, or anything with types) should be possible at ingestion, after which any calculation we perform should be able to only worry about that format (eliminating variations on 1, 1.0, "1" and whatever else has come up)" |
| W4 | "The way I see it, the lakehouse can then update it's internal tables to accept provider data and once and for all convert all the data and store it in the common format, before it does any calculations (which then will need no further conversions downstream)" |
| W5 | "yes, using their typed table for tracking, and our own typed table for events (consistent with tracking as possible and makes sense) is good." |
| W6 | "Ideally, I would like to consolidate to CDF and meters now on ingestion/load especially if consistent with unravelsports" |
| W7 | Period and time are required for each event and each frame (his rule as the supervisor relayed it; not his words). |

His conditions on the form of the tables (2026-12-12, verbatim; the omission is a detail of a downstream store):

- "3: if IDs are strings they cannot be variations "1" "1.0" etc, only known true strings are idsse, anything and
  everything that can be an int must be rounded. [...]"
- "3: if different subtitles per provider, they must use consistent data types, there cannot be room for 1, 1.0, "1"
  or some using variations on 32 bit others 64 bit, etc"

## Decision

1. **One package, one schema in code.** `silly_kicks.ingest` reads each supported provider's files into typed Arrow
   tables. `silly_kicks/ingest/schema.py` declares one `pyarrow.Schema` per table: the common tables (`tracking`,
   `tracking_absent`, `tracking_repeats`, `tracking_unidentified`, `officials_tracking`, `persons`, `metadata`,
   `teams`, `players`, `periods`, `events`, `left_out`) and each provider's own tables. Each adapter has one file read
   (`_read.py`, the only I/O) and one pure map (records in, tables out), as the `providers/` parse ports (ADR-031,
   ADR-054). Adapters: DFL (Sportec / IDSSE), Gradient Sports, SkillCorner, StatsBomb (with SB360) and Wyscout v2.
2. **Tracking takes the typed table of UnravelSports; events take our own table** (W5). The owner approved three
   departures (2026-12-12) from their tables: times as `duration[us]`, one id type for `period_id` and frame ids, and
   the added columns and tables. Each provider field that no common column holds has one typed column in its provider
   table, so each source field and each record has a home (W2).
3. **Each column has a kind, and the kind gives its Arrow type** (his first condition above). Kinds: id, code, text,
   flag, count, frame number, period number, real number, time, instant, date and time with no zone, and date. The
   source's own type never gives a column's type. One width serves every number (the owner's answer of 2026-12-12 15:41
   EST, "A"): each integer is `int64` and each real is `float64`, in every table. A column may hold a list of values
   of its kind; its type is then the list of the kind's type. One column does: `events_statsbomb.related_events`,
   `list<string>`.
4. **One text form per id.** An id column is `string`. Where the provider's form is an integer, the value is written in
   the one form `0|-?[1-9][0-9]*` (`silly_kicks.ingest.ids.integer_id_text`): `1`, `1.0` and `"1"` all give `"1"`. An id
   value with no integer form (`7.5`, `"007"`, an exponent) is never rounded (the owner's answer of 2026-12-12, "as
   recommended"): the whole record goes to `left_out` with the reason `id_not_integer`, and `IngestReport` counts it.
   Rounding could make two ids one with no error. An id with no integer form by nature keeps the provider's text, which
   must not be a number in another spelling. The owner named the DFL (IDSSE) ids as the known text ids. That the
   StatsBomb event UUIDs and the SkillCorner event ids (`8_0`) are text ids too is a ruling of the supervisor under his
   first condition: neither has an integer form, so neither can be rounded. The `string` type for every id is a ruling
   of the supervisor under the owner's words.
5. **A record with no period, no time, or a period outside the domain has no row** (W7, ADR-141). The whole record goes
   to `left_out` with its reason, and the report counts it. Each record is a row or a `left_out` row; a file that does
   not read as its declared structure is a damaged file and raises the provider's subclass of
   `silly_kicks.ingest.errors.ProviderFileError`.
6. **One time base, one coordinate system, one orientation rule** (W6). Times count from the zero of each period.
   Positions are CDF metres, centred on the pitch. The orientation rule is `static_home_away`: the home team attacks to
   positive x in each period. `periods.home_attacks_right` holds the direction that the adapter applied to the
   period, and `periods.direction_source` names its source: `provider`, `keeper_anchor`, `provider_unchecked` or
   `keeper_only`. Each adapter with tracking checks a tracking period's source direction by the home keepers' median
   `x` (`silly_kicks.ingest._anchor`).
7. **Four checks run on each table before an adapter returns it** (`silly_kicks.ingest.checks.check_tables`): the
   schema (names, types, nullability), the domain of each code, the key, and the id form. A failure raises
   `IngestCheckError`, which names the table and the check.
8. **pyarrow is the core dependency; polars is an extra** (the owner's approval of 2026-12-12). The extra `polars`
   installs polars for a reader who works in it: a format table goes to polars with `polars.from_arrow`. The library
   imports no polars. `silly_kicks.ingest.report.to_pandas` gives the pandas form. The format tests T1 to T11
   (below) run on the committed fixtures in CI; T7 runs in its own job, `spark-types` (`docs/context/ci.md`).
9. **The Gradient Sports tracking adapter detects and does not correct** (the owner's decision of 2026-12-13
   03:23 EST; amends ADR-035). The event records of 10506 and 10517 show that the cause in periods 3 and 4 is player
   lists given under the wrong teams, and that the direction flag is right. `convert_to_frames` reads no event
   records, so it cannot tell a wrong flag from such lists. It passes `on_disagreement="blank"`: a period whose keepers
   disagree with the flag gets missing positions and velocities, not reflected ones. The ingestion format repairs both
   causes from the event records (`docs/context/orientation.md`).
10. **ADR-019 for the new tables.** The owner overrules ADR-019's choice for each table that this ADR adds: each such
    table holds one type per column and one form per id, so a reader of these tables needs no tolerance. ADR-019's
    tolerance stays in force for each calculation until that calculation reads the common tables.
11. **The calculations read the common tables through one bridge** (`silly_kicks.bridge`, ADR-145). What moves is a
    provider, one at a time, and the tracking frames move before the actions. A calculation keeps its signature. In
    each step the results on released and on bridged input are compared, and each change is listed with its rule.
    (Amended 2026-12-16. Release 4.156.0 had the tables only: no calculation read them.) The calculation repairs of
    4.156.0 are their own decisions: ADR-143 (missing
    as missing, the velocity mark, the needed-row rule) and ADR-144 (the off-pitch mark), with point 9 above.

## The format tests

The test files of `tests/ingest/` name these tests by their label.

| Test | What it checks |
|---|---|
| T1 | Schema: each table equals its declared schema (`assert_schema`), for each provider and table. |
| T2 | Domain: each coded column with a declared domain holds only that domain. |
| T3 | Completeness: each source field has a column, and each record is a row or a `left_out` row. |
| T4 | Values against the source: each position, time and code equals the source by the adapter's maps. |
| T5 | Parquet round trip: a table written and read again, with pyarrow and with the pandas view, is equal. |
| T6 | The left-out rule: no period, no time, or a period outside the domain gives a `left_out` row with the whole record. |
| T7 | Spark round trip: the type that Spark SQL reads for each column. |
| T8 | Time base: each period's zero, and each linked event and frame pair within its provider's bound. |
| T9 | Keys: each table's key is unique, and each tracking frame has one `timestamp`. |
| T10 | Orientation, per match: of the event and frame pairs read within 3 m, at least 0.95 agree with the rule, and at least 50 pairs are read. |
| T11 | Kinds and ids: each field of each declared schema carries its kind and its kind's type, and each id column holds one text form. |

## Alternatives considered

- **One wide event table, each provider field a nullable column**: rejected by the owner for one common `events`
  table and one typed table per provider. The wide table makes a column for each field of each provider.
- **A common event vocabulary at ingestion**: rejected. The released `spadl/` converters own that map; it moves
  when they read the provider tables.
- **The `fast-forward-football` loader**: rejected by the owner for our own adapters.
- **32 bit for every number**: rejected by the owner ("A", 64 bit). `float32` does not hold 36,539 held StatsBomb
  values. A mix of widths is the variation that his second condition rules out.
- **Round an id with no integer form**: rejected by the owner. Two players `7.4` and `7.5` would both become `"7"`.
- **Refuse a file with a record that has no period or no time**: rejected by the owner. It would refuse each of the 909
  held SkillCorner matches.

## Consequences

- Positive: a reader of the common tables reads one type per column and one form per id (W1, W3). A new provider
  spelling fails a check at ingestion, by name, and not in a calculation in a later release (W2).
- Positive: each record has a home. The report counts each `left_out` reason, so a reader can see what the tables do
  not hold.
- Negative: memory and file size grow at 64 bit. Measured on the tracking table: memory +45 % (Gradient Sports 10502)
  and +23 % (DFL J03WN1); Parquet within 4 % either way.
- Negative: two forms of each provider read exist until the calculations move: the released converters, and the
  adapters of this ADR.
- Hyrum's Law: the tables of this ADR are new, so no released reader depends on them. Released values change in
  this release by point 9 (those Gradient Sports periods now give missing positions) and by ADR-143 and ADR-144;
  `CHANGELOG.md` states each change and its measured count.
