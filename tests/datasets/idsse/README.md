# IDSSE (Sportec/DFL) production-shape fixture

`sample_match.parquet` is a subset of one DFL DataHub match (`idsse_J03WMX`)
sourced from luxury-lakehouse production `soccer_analytics.bronze.idsse_events`,
retained at the bronze schema level (no aggregation, no enrichment).

## Provenance

- Source: DFL DataHub free-sample data, parsed by the luxury-lakehouse
  ingestion pipeline into `soccer_analytics.bronze.idsse_events`.
- Source match_id: `idsse_J03WMX` (Bundesliga; full match_id is a public
  DFL competition identifier — no PII).
- Subset rule: every Play event with non-null `play_goal_keeper_action` plus
  a stratified sample of other event types, capped at ~400 rows. Designed
  to exercise the throwOut + punt qualifier paths fixed in silly-kicks
  1.10.0 (PR-S10 Bug 2).
- Extracted: 2026-04-29 via `scripts/extract_provider_fixtures.py --provider idsse`.
- Row count: 308 (158 Play + 49 TacklingGame + 48 OtherBallAction + smaller
  type counts; 7 throwOut + 1 punt GK-distribution rows).
- File size: ~166 KB (DFL bronze has ~140 columns; per-row size is large
  even when most are NULL).

## License

The match is part of the published DFL data set: Bassek, M., Rein, R., Weber, H., & Memmert, D. (2025).
"An integrated dataset of spatiotemporal and event data in elite soccer." Scientific Data 12, 195.
doi:10.1038/s41597-025-04505-y. Data set: figshare, doi:10.6084/m9.figshare.28196177 (version 1), licensed
CC BY 4.0 (corrected in 4.144.0: an earlier text named a non-commercial free-sample licence). This fixture is
included **only for testing** the silly-kicks open-source library. Test fixtures are excluded from the published `silly-kicks` wheel
via `[tool.hatch.build.targets.wheel] packages = ["silly_kicks"]` in
`pyproject.toml`.

## Regenerating

The file was drawn from the lakehouse bronze by a warehouse query that is gone (refit 4.144.0). The extractor
now builds the sample from the approved source -- the raw DFL files of J03WMX (the pining cache's copies of the public
files) through this library's parser -- with the same subset rule (every keeper `Play` row plus 300 other rows, drawn
with `numpy.random.default_rng(42)`):

```bash
uv run python scripts/extract_provider_fixtures.py --provider idsse     --match-info idsse_DFL-MAT-J03WMX_metadata.xml --events idsse_DFL-MAT-J03WMX_events.xml
```

The committed file is kept; it differs from that build, and
`tests/scripts/test_extract_provider_fixtures.py::IDSSE_SAMPLE_DIFFERENCES` names each difference with its cause:
the 300 drawn rows (a Spark `rand(42)` draw), `_ingested_at` (lakehouse only), the `idsse_` prefix of `match_id`, the
object columns with None (the parser gives the nullable string dtype), and 6 first-half rows that the lakehouse bronze
put in period 2 with negative times. The test runs where `SILLY_KICKS_IDSSE_RAW_DIR` names the raw files' folder.

---

## `per_period_match.parquet` (PR-S23 / silly-kicks 3.0.1)

Full match `idsse_J03WMX` retained at the bronze schema level. Exists
specifically to exercise the per-(team, period) direction-of-play
invariant (`tests/invariants/test_direction_of_play.py::test_per_team_per_period_shots_attack_high_x`)
that the 2-shot `sample_match.parquet` fixture cannot physically support.

### Provenance

- Source: the public match J03WMX of Bassek, M., Rein, R., Weber, H. & Memmert, D. (2025). "An integrated dataset
  of spatiotemporal and event data in elite soccer". Scientific Data 12, 195. doi:10.1038/s41597-025-04505-y. Data
  set: figshare, doi:10.6084/m9.figshare.28196177 (version 1, 2025-02-02), CC BY 4.0. See `NOTICE`.
- Built by this library's parser (ADR-135): `scripts/build_idsse_per_period_fixture.py` runs
  `parse_dfl_match_info` and `parse_dfl_events` on the two raw files and writes the bronze as it is, with no step
  after the parse, so `match_id` is the parser's `J03WMX`.
- Raw files (public name; size; md5 as on the figshare record; sha256):
  - `DFL_02_01_matchinformation_DFL-COM-000001_DFL-MAT-J03WMX.xml`; 11,930 bytes;
    md5 `bc5d5b21dbcf36aa30f4cd0428309f6b`; sha256 `a884728647a564cf8b20e5223a1d04a5da6f6725e1e506c8651505327c197ba9`
  - `DFL_03_02_events_raw_DFL-COM-000001_DFL-MAT-J03WMX.xml`; 776,578 bytes;
    md5 `2d88e180a1f63c7e4157feb980fc7255`; sha256 `6f9741ea62e9dee35b604942e1dad2ac0a4dc3fce14ef2f3858aa12b74dafe00`
- Fetch path of record: the pining cache on the DGX holds the same two files as `idsse_DFL-MAT-J03WMX_metadata.xml`
  and `idsse_DFL-MAT-J03WMX_events.xml`, byte-equal to the public files (sha256 checked 2026-11-21). The match
  information file is also committed as `tests/datasets/sportec/idsse_slice/info.xml`.
- Built file (sha256): `b6360284669b30b06ccbee0c89aaba222ee5ace566d5e2fe1cc56700e8e5cb55`; 1,715 events, 246
  columns, including 20 shots and 1 penalty (scored, `shot_outcome_type` `successful`).
- The difference to the file it replaced (the lakehouse bronze of 2026-04-29, pulled through Databricks; its
  parser did not read the outcome of a penalty's nested shot): `match_id` on every row (`idsse_J03WMX` to
  `J03WMX`); the `_ingested_at` column (gone); the row order and the column order; 25 dtypes; 27 events moved from
  period 2 to period 1 (with their 27 `timestamp_seconds`); and the 5 outcome cells of the penalty
  (`shot_outcome_type`, `shot_outcome_current_result`, `shot_outcome_goal_zone`,
  `shot_outcome_ref_decision_evaluation`, `shot_outcome_solo`). Every other cell is equal.
- Row count: 1,715 events including 20 shots.
- Per-period orientation signature (raw, pre-conversion):
  - P1: 5 home shots cluster near x ≈ 14, 4 away shots near x ≈ 92.
  - P2: 3 home shots near x ≈ 92, 8 away shots near x ≈ 18.
  - Each team alternates side between periods → PER_PERIOD_ABSOLUTE.
  - Home attacks LEFT in P1 → `home_team_start_left=False`.
- File size: ~250 KB (full bronze 247-column schema).
- Citation: see `NOTICE` "Test Data Sources" section.

### Regenerating

```bash
uv run python scripts/build_idsse_per_period_fixture.py     --match-info DFL_02_01_matchinformation_DFL-COM-000001_DFL-MAT-J03WMX.xml     --events DFL_03_02_events_raw_DFL-COM-000001_DFL-MAT-J03WMX.xml
```

`scripts/extract_provider_fixtures.py --provider idsse --variant per_period` is refused.

---

## `paired_tracking.parquet` (PR-S42 / silly-kicks 3.15.0)

Tracking frames from match `J03WMX` covering two time windows aligned with
events in `per_period_match.parquet`. Enables paired events+tracking testing
for Bug #2 (GK fallback) and Bug #7 (end-coordinate derivation).

### Provenance

- Source: same DFL DataHub free-sample data, pulled from
  `soccer_analytics.dev_gold.fct_tracking_frames` via Databricks.
- Match identifier: `J03WMX` (Bundesliga; public DFL competition
  identifier).
- Time windows:
  - P1: 90.0 - 107.0s (4 events: 3 Play + 1 ShotAtGoal)
  - P2: 624.0 - 640.0s (9 events: 3 Play + 1 ThrowIn + 2 OtherBallAction + 1 TacklingGame + 1 ShotAtGoal)
- Row count: ~18,194 (22 players x ~827 frames).
- GK players: `DFL-OBJ-0002DR` (away), `DFL-OBJ-0002HE` (home).
- File size: ~518 KB.
- Extraction script: `scripts/extract_paired_idsse_fixture.py`.

### License

Same DFL DataHub free-sample license as `per_period_match.parquet`.
Test-only fixture excluded from the published wheel.
