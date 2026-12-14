"""SkillCorner dynamic events end to end on the open match 1886347 (form A, CSV) and its Parquet twin (form C), and on
made records (ADR-142, S3). The rulings that each test holds: the time zeros (C-386), the three position rules (C-384,
C-388) and the events-only period (C-386)."""

from __future__ import annotations

import csv
import json
from datetime import timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema
from silly_kicks.ingest.schema import EVENTS
from silly_kicks.ingest.skillcorner import EVENTS_SKILLCORNER, SkillcornerFileError, read_skillcorner_match
from silly_kicks.ingest.skillcorner._tables import (
    EVENT_TYPES,
    EVENTS_HELD_PATHS,
    FRAME_RELATIVE_COLUMNS,
    PROVIDER_EVENT_PATHS,
    REFLECTED_X_COLUMNS,
    REFLECTED_XY_COLUMNS,
)

OPEN = Path(__file__).resolve().parents[2] / "datasets" / "skillcorner" / "open_1886347"
MATCH, TRACKING, EVENTS_FILE = (
    OPEN / f"1886347_{k}" for k in ("match.json", "tracking_extrapolated_cut.jsonl", "dynamic_events.csv")
)
ZERO_S = {1: 0, 2: 2700, 3: 5400, 4: 6300, 5: 7200}
TABLES = {t.name: t for t in (EVENTS, EVENTS_SKILLCORNER)}


@pytest.fixture(scope="module")
def match():
    return read_skillcorner_match(MATCH, TRACKING, events_path=EVENTS_FILE)


def _teams() -> tuple[str, str]:
    meta = json.loads(MATCH.read_text(encoding="utf-8"))
    return str(meta["home_team"]["id"]), str(meta["away_team"]["id"])


def _rows() -> tuple[list[str], list[dict[str, str]]]:
    with EVENTS_FILE.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write(header: list[str], rows: list[dict[str, str]], tmp_path: Path) -> Path:
    path = tmp_path / "events.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _read(path: Path):
    return read_skillcorner_match(MATCH, TRACKING, events_path=path)


def _us(seconds: float) -> timedelta:
    return timedelta(microseconds=round(seconds * 1_000_000))


def _clock(text: str) -> float:
    minutes, seconds = text.split(":")
    return int(minutes) * 60 + float(seconds)


def _num(text: str) -> float | None:
    return float(text) if text else None


def _signed(point: tuple[float | None, float | None], sign: float) -> tuple[float | None, float | None]:
    """A given point in the frame of ``events``: no position where either value is missing."""
    x, y = point
    if x is None or y is None:
        return None, None
    return sign * x + 0.0, sign * y + 0.0


# ------------------------------------------------------------------------------------------------- the fixture


def test_the_fixture_holds_each_case_that_the_tests_read():
    _, rows = _rows()
    home, away = _teams()
    assert {r["team_id"] for r in rows} == {home, away}
    assert {r["event_type"] for r in rows} == EVENT_TYPES
    assert any(r["player_in_possession_x_start"] and r["team_id"] == away for r in rows)
    assert any(r["pass_angle"] and r["team_id"] == away for r in rows)


@pytest.mark.parametrize("name", sorted(TABLES))
def test_t1_t2_t9_each_event_table_has_its_schema_domains_and_key(match, name):
    table = match.tables[name]
    assert_schema(table, TABLES[name])
    assert_domain(table, TABLES[name])
    assert_key(table, TABLES[name])


def test_each_column_has_one_home_in_events_or_the_provider_table():
    provider = {name for name, *_ in PROVIDER_EVENT_PATHS}
    assert not provider & EVENTS_HELD_PATHS
    assert {"time_start", "x_start", "y_start", "x_end", "y_end"} <= provider  # the given values stay given
    assert len(provider) + len(EVENTS_HELD_PATHS) == 322


def test_t3_each_event_record_is_a_row_and_a_provider_row(match):
    _, rows = _records = _rows()
    events = match.tables["events"].to_pylist()
    provider = match.tables["events_skillcorner"].to_pylist()
    assert len(events) == len(provider) == len(rows)
    assert not [r for r in match.tables["left_out"].to_pylist() if r["source"] == "skillcorner_events"]
    assert [(r["event_id"], r["copy_index"]) for r in events] == [(p["event_id"], p["copy_index"]) for p in provider]
    assert [r["sequence"] for r in events] == list(range(len(rows)))


def test_t4_t8_the_event_values_and_times_against_the_source(match):
    _, rows = _rows()
    for record, row in zip(rows, match.tables["events"].to_pylist(), strict=True):
        assert (row["event_id"], row["type"], row["team_id"]) == (
            record["event_id"],
            record["event_type"],
            record["team_id"],
        )
        assert row["player_id"] == (record["player_id"] or None)
        assert row["frame_id"] == int(record["frame_start"])
        assert row["timestamp"] == _us(_clock(record["time_start"]) - ZERO_S[int(record["period"])])


def test_t4_each_row_of_the_away_team_is_reflected_and_the_provider_table_keeps_its_start_as_given(match):
    _, rows = _rows()
    home, away = _teams()
    provider = match.tables["events_skillcorner"].to_pylist()
    for record, row, given in zip(rows, match.tables["events"].to_pylist(), provider, strict=True):
        sign = -1.0 if record["team_id"] == away else 1.0
        start = (_num(record["x_start"]), _num(record["y_start"]))
        end = (_num(record["x_end"]), _num(record["y_end"]))
        assert (row["x"], row["y"]) == _signed(start, sign)
        assert (row["end_x"], row["end_y"]) == _signed(end, sign)
        assert (given["x_start"], given["y_start"]) == start
    assert {r["team_id"] for r in rows} == {home, away}  # non-vacuity: both signs are read


def test_an_away_row_has_its_positions_reflected_and_its_angles_and_codes_as_given(match):
    """C-388: the three position rules on one away row."""
    _, rows = _rows()
    _, away = _teams()
    provider = match.tables["events_skillcorner"].to_pylist()
    i = next(
        i
        for i, r in enumerate(rows)
        if r["team_id"] == away and r["player_targeted_x_pass"] and r["pass_angle"] and r["last_defensive_line_x_start"]
    )
    record, given = rows[i], provider[i]
    for x_name, y_name in REFLECTED_XY_COLUMNS:
        if record[x_name]:
            assert (given[x_name], given[y_name]) == (-float(record[x_name]) + 0.0, -float(record[y_name]) + 0.0)
    for x_name in REFLECTED_X_COLUMNS:
        assert given[x_name] == -float(record[x_name]) + 0.0
    for name in FRAME_RELATIVE_COLUMNS:
        expected = record[name]
        assert given[name] == (None if expected == "" else float(expected) if "angle" in name else expected)
    assert given["pass_angle"] is not None  # non-vacuity


def test_form_c_parquet_gives_the_same_tables_as_form_a_csv(match, tmp_path):
    """One map for each form: the CSV of form A and its Parquet twin (typed by pyarrow's inference) give equal
    tables."""
    table = pacsv.read_csv(EVENTS_FILE)
    assert table.schema.field("team_id").type == pa.int64()  # the precondition: a typed twin, not text
    pq.write_table(table, tmp_path / "events.parquet")
    twin = _read(tmp_path / "events.parquet")
    for name in TABLES:
        assert twin.tables[name].equals(match.tables[name]), name


def test_with_no_events_file_the_event_tables_have_no_rows():
    match = read_skillcorner_match(MATCH, TRACKING)
    assert all(match.tables[name].num_rows == 0 for name in TABLES)


# ------------------------------------------------------------------------------------------------- made records


def test_a_row_with_no_team_has_no_position_in_any_converted_column(tmp_path):
    """C-390: no team, no frame: ``events`` and the 10 converted columns of ``events_skillcorner`` are null; the
    given start and end stay."""
    header, rows = _rows()
    converted = [*(x for x, _ in REFLECTED_XY_COLUMNS), *REFLECTED_X_COLUMNS]
    i = max(range(len(rows)), key=lambda j: sum(bool(rows[j][name]) for name in converted))
    rows[i]["team_id"] = ""
    match = _read(_write(header, rows, tmp_path))
    event = match.tables["events"].to_pylist()[i]
    given = match.tables["events_skillcorner"].to_pylist()[i]
    assert (event["team_id"], event["x"], event["y"], event["end_x"]) == (None, None, None, None)
    for x_name, y_name in REFLECTED_XY_COLUMNS:
        assert (given[x_name], given[y_name]) == (None, None)
    for x_name in REFLECTED_X_COLUMNS:
        assert given[x_name] is None
    assert given["x_start"] == float(rows[i]["x_start"])  # the given start stays
    assert sum(bool(rows[i][name]) for name in converted) >= 4  # non-vacuity: the source held values


def test_period_5_counts_from_the_released_zero_and_an_events_only_period_has_its_own_row(tmp_path):
    """C-391: an events-only period starts at 0, its zero; its end is its latest event time; with no direction it is
    counted once, and its events keep their positions (each row is in its acting team's frame)."""
    header, rows = _rows()
    rows[3].update(period="5", time_start="121:00.5")
    rows[4].update(period="5", time_start="122:10.0")
    match = _read(_write(header, rows, tmp_path))
    events = match.tables["events"].to_pylist()
    assert (events[3]["timestamp"], events[4]["timestamp"]) == (_us(60.5), _us(130.0))
    period = next(p for p in match.tables["periods"].to_pylist() if p["period_id"] == 5)
    assert (period["start_frame_id"], period["zero_source"]) == (None, "match_clock")
    assert (period["start_timestamp"], period["end_timestamp"], period["duration"]) == (
        timedelta(0),
        _us(130.0),
        _us(130.0),
    )
    assert period["home_attacks_right"] is None and match.report.unoriented_periods == 1  # no side for period 5
    # Spec §3.2/§8.3 (C-429): each player by its own id, so the events-only row is false too, never null.
    assert period["team_lists_swapped"] is False and match.report.swapped_periods == 0
    assert events[3]["x"] is not None and events[4]["x"] is not None  # the event positions need no period direction


def test_a_later_copy_outside_the_first_copies_does_not_move_the_period_end(tmp_path):
    """Spec §7.3: only a first copy (``copy_index`` 0) sets its period's bounds; a later copy keeps its row."""
    header, rows = _rows()
    rows[3].update(period="5", time_start="121:00.5")
    rows[4].update(period="5", time_start="122:10.0")
    later = dict(rows[3], time_start="125:00.0")  # a second copy of rows[3]'s event_id, after the period's end
    match = _read(_write(header, [*rows, later], tmp_path))
    copies = [r for r in match.tables["events"].to_pylist() if r["event_id"] == rows[3]["event_id"]]
    assert [(r["copy_index"], r["timestamp"]) for r in copies] == [(0, _us(60.5)), (1, _us(300.0))]
    period = next(p for p in match.tables["periods"].to_pylist() if p["period_id"] == 5)
    assert period["end_timestamp"] == _us(130.0)


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("period", "", "no_period"),
        ("period", "6", "period_outside_domain"),
        ("time_start", "", "no_time"),
        ("event_type", "new_type", "type_outside_domain"),
        ("player_id", "12a", "id_not_integer"),
    ],
)
def test_t6_a_record_with_no_row_goes_whole_to_left_out(tmp_path, column, value, reason):
    header, rows = _rows()
    rows[10][column] = value
    match = _read(_write(header, rows, tmp_path))
    left = [r for r in match.tables["left_out"].to_pylist() if r["source"] == "skillcorner_events"]
    assert [(r["reason"], r["record_index"]) for r in left] == [(reason, 10)]
    assert match.tables["events"].num_rows == len(rows) - 1


def test_t6_a_new_column_with_a_value_keeps_its_row_and_goes_to_left_out(tmp_path):
    header, rows = _rows()
    for row in rows:
        row["new_column"] = ""
    rows[7]["new_column"] = "1"
    match = _read(_write([*header, "new_column"], rows, tmp_path))
    left = [r for r in match.tables["left_out"].to_pylist() if r["source"] == "skillcorner_events"]
    assert [(r["reason"], r["record_index"]) for r in left] == [("undeclared_field", 7)]
    assert match.tables["events"].num_rows == len(rows)


@pytest.mark.parametrize(
    ("column", "value", "field"),
    [
        ("match_id", "1", "match_id"),
        ("team_id", "99", "team_id"),
        ("lead_to_shot", "yes", "lead_to_shot"),
        ("x_start", "nan", "x_start"),
        ("time_start", "3.7", "time_start"),
        ("event_id", "", "event_id"),
    ],
)
def test_an_event_record_that_does_not_read_is_a_damaged_file(tmp_path, column, value, field):
    header, rows = _rows()
    rows[10][column] = value
    with pytest.raises(SkillcornerFileError, match=field):
        _read(_write(header, rows, tmp_path))


def test_a_csv_row_with_another_number_of_cells_is_a_damaged_file(tmp_path):
    path = tmp_path / "events.csv"
    lines = EVENTS_FILE.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([*lines[:5], lines[5] + ",extra", *lines[6:]]) + "\n", encoding="utf-8")
    with pytest.raises(SkillcornerFileError, match="cells"):
        _read(path)
