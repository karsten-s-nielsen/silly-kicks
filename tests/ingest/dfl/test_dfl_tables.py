"""DFL end to end on ``tests/datasets/sportec/idsse_slice``: T1-T4, T6, T8, T9 and T11 (ADR-142)."""

from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema, table_id_violations
from silly_kicks.ingest.dfl import EVENT_TYPES, EVENTS_DFL, TRACKING_DFL, DflFileError, read_dfl_match
from silly_kicks.ingest.dfl._read import read_events, read_positions
from silly_kicks.ingest.dfl._values import _instant
from silly_kicks.ingest.schema import (
    EVENTS,
    LEFT_OUT,
    METADATA,
    PERIODS,
    PLAYERS,
    TEAMS,
    TRACKING,
    TRACKING_ABSENT,
    TRACKING_UNIDENTIFIED,
    common_tables,
)

SLICE = Path(__file__).resolve().parents[2] / "datasets" / "sportec" / "idsse_slice"
INFO, EVENTS_XML, POSITIONS = SLICE / "info.xml", SLICE / "events.xml", SLICE / "positions.xml"

DECLARED = {
    "metadata": METADATA,
    "teams": TEAMS,
    "players": PLAYERS,
    "periods": PERIODS,
    "events": EVENTS,
    "events_dfl": EVENTS_DFL,
    "tracking": TRACKING,
    "tracking_absent": TRACKING_ABSENT,
    "tracking_dfl": TRACKING_DFL,
    "tracking_unidentified": TRACKING_UNIDENTIFIED,
    "left_out": LEFT_OUT,
}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_US = timedelta(microseconds=1)


@pytest.fixture(scope="module")
def match():
    return read_dfl_match(INFO, EVENTS_XML, POSITIONS)


def _us(text: str) -> int:
    return (datetime.fromisoformat(text) - _EPOCH) // _US


def _first_frame_us() -> int:
    framesets = read_positions(POSITIONS).framesets
    pairs = [
        (n, t)
        for fs in framesets
        for n, t in zip(fs.frames["N"], fs.frames["T"], strict=True)
        if n is not None and t is not None
    ]
    first = min(pairs, key=lambda p: int(p[0]))
    return _us(first[1])


# ---------------------------------------------------------------- T1, T2, T9, T11


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t1_each_table_has_its_declared_schema(match, name):
    assert_schema(match.tables[name], DECLARED[name])


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t2_each_coded_column_holds_only_its_domain(match, name):
    domains = {"type": EVENT_TYPES} if name == "events" else None
    assert_domain(match.tables[name], DECLARED[name], domains)


def test_t2_the_dfl_event_type_domain_is_the_32_measured_elements():
    assert len(EVENT_TYPES) == 32
    assert {"Delete", "RefereeBall", "KickOff", "Play", "ShotAtGoal", "TacklingGame"} <= EVENT_TYPES


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t9_each_table_key_is_unique(match, name):
    assert_key(match.tables[name], DECLARED[name])


def test_t9_a_repeated_event_record_gives_one_row_per_copy_in_both_event_tables(tmp_path):
    root = _root(EVENTS_XML)
    root.append(copy.deepcopy(list(root.iter("Event"))[3]))
    match = read_dfl_match(INFO, _write(root, tmp_path / "events.xml"), POSITIONS)
    keys = ["game_id", "event_id", "copy_index"]
    for name in ("events", "events_dfl"):
        assert match.tables[name].num_rows == 10
        assert_key(match.tables[name], DECLARED[name])
    assert sorted(match.tables["events"]["copy_index"].to_pylist()) == [0] * 9 + [1]
    assert match.tables["events"].select(keys).equals(match.tables["events_dfl"].select(keys))


def test_a_dfl_match_has_no_unidentified_row(match):
    # DFL gives each player by its own id: no list can be swapped (C-409).
    assert match.tables["tracking_unidentified"].num_rows == 0


def test_t9_each_tracking_frame_has_one_timestamp(match):
    frames = match.tables["tracking"].select(["game_id", "period_id", "frame_id", "timestamp"])
    groups = frames.group_by(["game_id", "period_id", "frame_id"]).aggregate([("timestamp", "count_distinct")])
    assert set(groups.column("timestamp_count_distinct").to_pylist()) == {1}


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t11_each_id_is_in_its_declared_form(match, name):
    assert table_id_violations(match.tables[name], DECLARED[name], "dfl") == {}


# ---------------------------------------------------------------- T3 completeness


def test_t3_each_event_attribute_path_has_a_column():
    columns = set(EVENTS_DFL.schema.names)
    paths = {path for record in read_events(EVENTS_XML).records for path in record.attributes}
    assert paths and sorted(paths - columns) == []


def test_t3_each_event_record_is_a_row_or_a_left_out_row(match):
    n_records = len(read_events(EVENTS_XML).records)
    taken = [r for r in match.tables["left_out"].to_pylist() if r["reason"] != "undeclared_field"]  # no row
    assert match.tables["events"].num_rows + len(taken) == n_records
    assert match.tables["events_dfl"].num_rows == match.tables["events"].num_rows


def test_t3_each_ball_and_player_frame_is_a_tracking_row(match):
    framesets = read_positions(POSITIONS).framesets
    n_frames = sum(fs.n_frames for fs in framesets if fs.attributes["TeamId"].lower() != "referee")
    assert match.tables["tracking"].num_rows == match.tables["tracking_dfl"].num_rows == n_frames
    assert match.report.records_read == len(read_events(EVENTS_XML).records) + n_frames


# ---------------------------------------------------------------- T4 values against the source


def test_t4_event_positions_are_cdf_metres_in_the_home_attacks_right_frame(match):
    # The home team (DFL-CLU-000008) is TeamRight at the first-half kickoff, so period 1 is reflected.
    assert match.tables["periods"].column("home_attacks_right").to_pylist() == [False]
    source = {r.attributes["Event@EventId"]: r.attributes for r in read_events(EVENTS_XML).records}
    for row in match.tables["events"].to_pylist():
        attributes = source[row["event_id"]]
        assert row["x"] == pytest.approx(-(float(attributes["Event@X-Position"]) - 52.5), abs=1e-12)
        assert row["y"] == pytest.approx(-(float(attributes["Event@Y-Position"]) - 34.0), abs=1e-12)


def test_t4_a_reflected_zero_is_zero_not_minus_zero(match):
    kickoff = match.tables["events"].to_pylist()[0]
    assert kickoff["type"] == "KickOff"
    assert str(kickoff["x"]) == "0.0"
    assert str(kickoff["y"]) == "0.0"


def test_t4_frame_positions_are_reflected_and_speed_is_native(match):
    tracking = match.tables["tracking"].to_pylist()
    first_player = next(r for r in tracking if r["player_id"] == "DFL-OBJ-0002DR" and r["frame_id"] == 10000)
    # positions.xml: <Frame N="10000" X="-46.73" Y="0.18" S="0.00"> for DFL-OBJ-0002DR.
    assert (first_player["x"], first_player["y"], first_player["speed"]) == (46.73, -0.18, 0.0)
    assert first_player["team_id"] == "DFL-CLU-00000G"


def test_t4_the_ball_row_carries_status_possession_and_z(match):
    ball = next(r for r in match.tables["tracking"].to_pylist() if r["player_id"] == "ball")
    assert ball["team_id"] == "ball"
    assert ball["ball_state"] in ("alive", "dead")
    assert ball["ball_owning_team_id"] in ("DFL-CLU-000008", "DFL-CLU-00000G")
    assert ball["z"] is not None


def test_t4_each_events_dfl_value_equals_its_source_text_by_kind(match):
    source = {r.attributes["Event@EventId"]: r.attributes for r in read_events(EVENTS_XML).records}
    for row in match.tables["events_dfl"].to_pylist():
        for path, text in source[row["event_id"]].items():
            value = row[path]
            if isinstance(value, datetime):
                assert value == datetime.fromisoformat(text), path
            elif isinstance(value, float):
                assert value == float(text), path
            elif isinstance(value, int):
                assert value == int(text), path
            else:
                assert value == text, path


def test_t4_an_actor_with_no_player_keeps_the_team_its_element_names(match):
    throw_in = next(r for r in match.tables["events"].to_pylist() if r["type"] == "ThrowIn")
    assert throw_in["player_id"] is None
    assert throw_in["team_id"] == "DFL-CLU-000008"


def test_t4_metadata_names_keep_their_text(match):
    row = match.tables["metadata"].to_pylist()[0]
    assert row["home_team"] == "1. FC Köln"
    assert row["source_file_id"] == "7f328859-5e48-4289-b2f9-cb7cfeff0b2f"
    assert (row["pitch_length"], row["pitch_width"], row["fps"]) == (105.0, 68.0, 25.0)


# ---------------------------------------------------------------- T8 time base


def test_t8_each_event_time_is_its_eventtime_minus_the_first_frame_t(match):
    zero = _first_frame_us()
    source = {r.attributes["Event@EventId"]: r.attributes for r in read_events(EVENTS_XML).records}
    periods = match.tables["periods"].to_pylist()
    assert [p["zero_source"] for p in periods] == ["first_frame"]
    for row in match.tables["events"].to_pylist():
        expected = _us(source[row["event_id"]]["Event@EventTime"]) - zero
        assert row["timestamp"] // _US == expected


def _with_final_whistle(tmp_path: Path, seconds_after_kickoff: float) -> Path:
    """The slice's events with a first-half ``FinalWhistle`` added (the 30 s cut has none)."""
    root = _root(EVENTS_XML)
    kickoff = next(e for e in root.iter("Event") if e.find("KickOff") is not None)
    moment = datetime.fromisoformat(kickoff.attrib["EventTime"]) + timedelta(seconds=seconds_after_kickoff)
    event = ET.SubElement(root, "Event", {"EventId": "1", "EventTime": moment.isoformat(timespec="milliseconds")})
    ET.SubElement(event, "FinalWhistle", {"GameSection": "firstHalf", "BreakingOff": "false", "FinalResult": "0:0"})
    return _write(root, tmp_path / "events.xml")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2023-05-27T15:30:06.4+02:00", "2023-05-27T13:30:06.400000+00:00"),  # 1 fraction digit (3.10 refuses it)
        ("2023-05-27T15:30:06.47+02:00", "2023-05-27T13:30:06.470000+00:00"),
        ("2023-05-27T13:30:06.123456Z", "2023-05-27T13:30:06.123456+00:00"),  # Z (3.10 refuses it)
        ("2023-05-27T13:30:06-01:30", "2023-05-27T15:00:06+00:00"),
    ],
)
def test_each_dfl_time_reads_by_one_rule_on_every_python(text, expected):
    assert _instant(text).isoformat() == expected


@pytest.mark.parametrize(
    "text",
    ["2023-05-27T13:30:06.1234567Z", "2023-05-27T13:30:06", "2023-05-27 13:30:06Z", "2023-05-27T13:30:06+0200", ""],
)
def test_a_dfl_time_with_no_offset_or_more_than_6_fraction_digits_does_not_read(text):
    with pytest.raises(ValueError, match="does not read"):
        _instant(text)


@pytest.mark.parametrize(
    ("kickoff", "expected"),
    [
        ("2023-05-27T23:30:00.0+02:00", date(2023, 5, 27)),  # the date as written, not the UTC date
        ("2023-05-27T13:30:00Z", date(2023, 5, 27)),  # Z reads on each Python
    ],
)
def test_the_game_date_is_the_kickofftime_date_read_by_the_one_time_rule(tmp_path, kickoff, expected):
    root = _root(INFO)
    next(root.iter("General")).set("KickoffTime", kickoff)
    match = read_dfl_match(_write(root, tmp_path / "info.xml"), EVENTS_XML, POSITIONS)
    assert match.tables["metadata"]["game_date"].to_pylist() == [expected]


def test_t8_an_event_can_be_before_its_period_zero_or_past_its_end(match, tmp_path):
    """The zero of a period is its first frame (the released period rule), not its kickoff: a kickoff ``EventTime``
    before the first frame has a negative ``timestamp`` (10 of the 11 such events in the 7 held matches), and an
    event after the last frame of its section (a half-time substitution, a late whistle) is past ``end_timestamp``
    (5 held events). Neither is moved or set aside."""
    kickoff = match.tables["events"].to_pylist()[0]
    assert kickoff["type"] == "KickOff" and kickoff["timestamp"] == timedelta(milliseconds=-370)
    root = _root(EVENTS_XML)
    last = list(root.iter("Event"))[-1]
    zero = _instant(next(root.iter("Event")).attrib["EventTime"]) + timedelta(milliseconds=370)
    last.set("EventTime", (zero + timedelta(seconds=35)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z")
    late = read_dfl_match(INFO, _write(root, tmp_path / "events.xml"), POSITIONS)
    (period,) = late.tables["periods"].to_pylist()
    row = late.tables["events"].to_pylist()[-1]
    assert (row["period_id"], row["timestamp"]) == (1, timedelta(seconds=35))
    assert row["timestamp"] > period["end_timestamp"] == timedelta(seconds=30)


def test_t8_without_positions_the_zero_is_the_kickoff_and_the_end_the_final_whistle(tmp_path):
    match = read_dfl_match(INFO, _with_final_whistle(tmp_path, 2700.5))
    (period,) = match.tables["periods"].to_pylist()
    assert period["zero_source"] == "kickoff"
    assert period["end_timestamp"] == period["duration"] == timedelta(seconds=2700.5)
    assert period["home_attacks_right"] is False  # the KickOff TeamLeft is the guest team
    assert match.tables["events"].to_pylist()[0]["timestamp"].total_seconds() == 0.0
    assert match.tables["tracking"].num_rows == 0


def test_without_positions_each_event_keeps_the_position_it_has_with_them(tmp_path):
    with_frames = read_dfl_match(INFO, EVENTS_XML, POSITIONS).tables["events"]
    events_only = read_dfl_match(INFO, _with_final_whistle(tmp_path, 2700.5)).tables["events"]
    kept = set(with_frames["event_id"].to_pylist())
    rows = events_only.filter(pa.array([event_id in kept for event_id in events_only["event_id"].to_pylist()]))
    assert rows["x"].null_count == rows["y"].null_count == 0
    assert rows.select(["event_id", "x", "y"]).equals(with_frames.select(["event_id", "x", "y"]))


# ---------------------------------------------------------------- T5 on the DFL tables


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t5_each_dfl_table_comes_back_from_parquet_equal(match, name, tmp_path):
    path = tmp_path / f"{name}.parquet"
    pq.write_table(match.tables[name], path)
    assert pq.read_table(path).equals(match.tables[name], check_metadata=True)


# ---------------------------------------------------------------- T6 the left-out rule


def _edited_events(tmp_path: Path) -> Path:
    """The slice's events with three records broken: no EventTime, a time before every kickoff, a fractional id."""
    root = _root(EVENTS_XML)
    events = root.findall("Event")
    del events[1].attrib["EventTime"]
    events[2].set("EventTime", "2023-05-27T15:00:00.000+02:00")
    events[3].set("EventId", "18226500000009.5")
    return _write(root, tmp_path / "events.xml")


def test_t6_each_broken_record_goes_whole_to_left_out(tmp_path):
    match = read_dfl_match(INFO, _edited_events(tmp_path), POSITIONS)
    left = match.tables["left_out"].to_pylist()
    assert [(r["record_index"], r["reason"]) for r in left] == [(1, "no_time"), (2, "no_period"), (3, "id_not_integer")]
    assert all(r["source"] == "dfl_events" for r in left)
    assert '"Event@EventId": "18226500000009.5"' in left[2]["record"]
    assert match.report.left_out == {"no_time": 1, "no_period": 1, "id_not_integer": 1}
    assert match.tables["events"].num_rows == 6
    assert_schema(match.tables["left_out"], LEFT_OUT)


# ---------------------------------------------------------------- undeclared content: set aside, never a stop


def _write(root: ET.Element, path: Path) -> Path:
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def _root(path: Path) -> ET.Element:
    return ET.parse(path).getroot()  # noqa: S314  # a repository fixture


def _player_frameset(root: ET.Element) -> ET.Element:
    return next(fs for fs in root.iter("FrameSet") if fs.get("TeamId") not in ("BALL", "referee"))


def _strict_json(text: str) -> object:
    def refuse(name: str) -> object:
        raise ValueError(name)

    return json.loads(text, parse_constant=refuse)


def test_case_1_an_event_with_an_undeclared_attribute_keeps_its_row_and_is_also_left_out_whole(tmp_path):
    root = _root(EVENTS_XML)
    next(root.iter("Play")).set("Unknown", "1")
    match = read_dfl_match(INFO, _write(root, tmp_path / "events.xml"), POSITIONS)
    assert match.tables["events"].num_rows == match.tables["events_dfl"].num_rows == 9
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == ("dfl_events", "undeclared_field", 0)
    assert _strict_json(row["record"])["attributes"]["KickOff/Play@Unknown"] == "1"  # type: ignore[index]
    assert match.report.left_out == {"undeclared_field": 1}
    assert_schema(match.tables["events_dfl"], EVENTS_DFL)


@pytest.mark.parametrize("edit", ["new_type", "no_type"])
def test_case_2_an_event_outside_the_type_domain_has_no_row_and_is_left_out_whole(tmp_path, edit):
    root = _root(EVENTS_XML)
    event = list(root.iter("Event"))[4]  # OtherBallAction
    if edit == "new_type":
        event[0].tag = "NewEventType"
    else:
        event.remove(event[0])
    match = read_dfl_match(INFO, _write(root, tmp_path / "events.xml"), POSITIONS)
    assert match.tables["events"].num_rows == 8
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == ("dfl_events", "type_outside_domain", 4)
    assert _strict_json(row["record"])["type"] == (None if edit == "no_type" else "NewEventType")  # type: ignore[index]
    assert match.report.left_out == {"type_outside_domain": 1}
    assert_domain(match.tables["events"], EVENTS, {"type": EVENT_TYPES})


def test_case_1_a_frame_with_an_undeclared_attribute_keeps_its_row_and_is_also_left_out_whole(tmp_path):
    root = _root(POSITIONS)
    frame = _player_frameset(root).find("Frame")
    assert frame is not None
    frame.set("Q", "7")
    match = read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml"))
    assert match.tables["tracking"].num_rows == 23 * 751
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == ("dfl_positions", "undeclared_field", 0)
    record = _strict_json(row["record"])
    assert record["Frame"]["Q"] == "7" and record["FrameSet"]["PersonId"] == "DFL-OBJ-0002DR"  # type: ignore[index]
    assert match.report.left_out == {"undeclared_field": 1}


def test_case_1_a_frameset_with_an_undeclared_attribute_gives_one_row_with_its_attributes_only(tmp_path):
    root = _root(POSITIONS)
    _player_frameset(root).set("Extra", "x")
    match = read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml"))
    assert match.tables["tracking"].num_rows == 23 * 751  # each frame keeps its row
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == ("dfl_positions_framesets", "undeclared_field", 0)
    assert list(_strict_json(row["record"])) == ["FrameSet"]  # type: ignore[arg-type]
    assert match.report.left_out == {"undeclared_field": 1}


def test_case_1_a_frame_with_a_child_element_keeps_its_row_and_goes_whole_to_left_out(tmp_path):
    root = _root(POSITIONS)
    frame = list(_player_frameset(root))[2]
    ET.SubElement(frame, "Extra", {"v": "1"})
    match = read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml"))
    assert match.tables["tracking"].num_rows == 23 * 751
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"]) == ("dfl_positions", "undeclared_field")
    assert _strict_json(row["record"])["children"] == [{"element": "Extra", "attributes": {"v": "1"}}]  # type: ignore[index]


def test_case_a_a_frameset_with_a_child_other_than_frame_gives_one_row_with_that_child(tmp_path):
    root = _root(POSITIONS)
    ET.SubElement(_player_frameset(root), "Note", {"v": "1"})
    match = read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml"))
    assert match.tables["tracking"].num_rows == 23 * 751
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == ("dfl_positions_framesets", "undeclared_field", 0)
    assert _strict_json(row["record"])["children"] == [{"element": "Note", "attributes": {"v": "1"}}]  # type: ignore[index]


@pytest.mark.parametrize("file", ["events", "positions"])
def test_an_element_beside_the_declared_root_child_goes_whole_to_left_out(tmp_path, file):
    source = EVENTS_XML if file == "events" else POSITIONS
    root = _root(source)
    extra = ET.SubElement(root, "Annex", {"v": "1"})
    ET.SubElement(extra, "Item").text = "kept"
    path = _write(root, tmp_path / source.name)
    match = read_dfl_match(INFO, path, POSITIONS) if file == "events" else read_dfl_match(INFO, EVENTS_XML, path)
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == (
        f"dfl_{file}_file",
        "undeclared_field",
        len(root) - 1,
    )
    assert _strict_json(row["record"]) == {
        "element": "Annex",
        "attributes": {"v": "1"},
        "children": [{"element": "Item", "attributes": {}, "text": "kept"}],
    }
    assert match.tables["events"].num_rows == 9 and match.tables["tracking"].num_rows == 23 * 751


def _with_pitch_metadata(root: ET.Element, match_id: str = "DFL-MAT-J03WMX", x: str = "105.00") -> ET.Element:
    """Put the held pitch-size ``<MetaData>`` first in ``<Positions>``, as each delivered positions file has it."""
    meta = ET.Element("MetaData", {"MatchId": match_id, "Type": "pitch-size"})
    ET.SubElement(meta, "PitchSize", {"X": x, "Y": "68.00"})
    next(root.iter("Positions")).insert(0, meta)
    return root


def test_the_pitch_size_metadata_and_the_delivery_attributes_give_no_left_out_row(tmp_path):
    """The pitch-size ``<MetaData>`` has its homes by a check, and the root and ``Positions`` attributes are columns of
    ``match_information_dfl``: no ``left_out`` row and no error."""
    positions = _with_pitch_metadata(_root(POSITIONS))
    match = read_dfl_match(INFO, EVENTS_XML, _write(positions, tmp_path / "positions.xml"))
    assert match.tables["left_out"].num_rows == 0
    assert match.tables["tracking"].num_rows == 23 * 751


def test_each_pitch_size_metadata_is_checked_and_an_absent_match_id_is_not(tmp_path):
    root = _with_pitch_metadata(_with_pitch_metadata(_root(POSITIONS)))  # two: each is checked
    del next(root.iter("MetaData")).attrib["MatchId"]  # an absent MatchId is not checked
    assert read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml")).tables["left_out"].num_rows == 0
    list(root.iter("PitchSize"))[1].set("Y", "70.00")
    with pytest.raises(DflFileError, match="PitchSize@Y"):
        read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml"))


def test_file_level_text_and_a_second_positions_element_are_new_content(tmp_path):
    positions = _root(POSITIONS)
    positions.text = "junk"
    positions.append(ET.Element("Positions", {"EventTime": "2023-05-27T13:30:12.600+00:00"}))
    events = _root(EVENTS_XML)
    next(events.iter("Event")).tail = "loose"
    match = read_dfl_match(INFO, _write(events, tmp_path / "events.xml"), _write(positions, tmp_path / "positions.xml"))
    rows = {
        (row["source"], row["record_index"]): cast(dict, _strict_json(row["record"]))
        for row in match.tables["left_out"].to_pylist()
    }
    assert rows[("dfl_positions_root", 0)]["text"] == "junk"
    assert rows[("dfl_positions_element", 1)] == {
        "element": "Positions",
        "attributes": {"EventTime": "2023-05-27T13:30:12.600+00:00"},
    }
    assert rows[("dfl_events_root", 0)]["text"] == "loose"
    assert len(rows) == 3


def test_the_text_of_an_event_or_a_frame_is_an_undeclared_field_of_its_record(tmp_path):
    events, positions = _root(EVENTS_XML), _root(POSITIONS)
    list(events.iter("Event"))[1][0].text = "note"
    frameset = _player_frameset(positions)
    frameset[0].text = "note"
    match = read_dfl_match(INFO, _write(events, tmp_path / "events.xml"), _write(positions, tmp_path / "positions.xml"))
    rows = match.tables["left_out"].to_pylist()
    assert sorted((row["source"], row["reason"]) for row in rows) == [
        ("dfl_events", "undeclared_field"),
        ("dfl_positions", "undeclared_field"),
    ]
    assert match.tables["events"].num_rows == 9 and match.tables["tracking"].num_rows == 23 * 751


def test_an_undeclared_attribute_of_a_file_level_element_gives_one_row_with_its_attributes(tmp_path):
    events, positions = _root(EVENTS_XML), _root(POSITIONS)
    events.set("NewFlag", "1")
    next(positions.iter("Positions")).set("NewFlag", "2")
    positions.set("NewFlag", "3")
    match = read_dfl_match(INFO, _write(events, tmp_path / "events.xml"), _write(positions, tmp_path / "positions.xml"))
    rows = {row["source"]: row for row in match.tables["left_out"].to_pylist()}
    assert set(rows) == {"dfl_events_root", "dfl_positions_root", "dfl_positions_element"}
    assert {row["reason"] for row in rows.values()} == {"undeclared_field"}
    assert [rows[s]["record_index"] for s in sorted(rows)] == [0, 0, 0]
    assert _strict_json(rows["dfl_positions_element"]["record"]) == {
        "element": "Positions",
        "attributes": {**next(_root(POSITIONS).iter("Positions")).attrib, "NewFlag": "2"},
    }
    assert _strict_json(rows["dfl_events_root"]["record"]) == {
        "element": "PutDataRequest",
        "attributes": {**_root(EVENTS_XML).attrib, "NewFlag": "1"},
    }


def test_a_metadata_of_another_form_is_new_content(tmp_path):
    root = _with_pitch_metadata(_root(POSITIONS))
    next(root.iter("MetaData")).set("Type", "goal-size")
    match = read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml"))
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == ("dfl_positions_children", "undeclared_field", 0)


def test_a_child_of_positions_that_is_not_a_frameset_goes_whole_to_left_out(tmp_path):
    root = _root(POSITIONS)
    positions = next(root.iter("Positions"))
    block = ET.Element("NewBlock", {"V": "1"})
    ET.SubElement(block, "FrameSet", {"GameSection": "firstHalf"})  # not read: it is inside the new element
    positions.insert(1, block)
    match = read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml"))
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == ("dfl_positions_children", "undeclared_field", 1)
    assert _strict_json(row["record"]) == {
        "element": "NewBlock",
        "attributes": {"V": "1"},
        "children": [{"element": "FrameSet", "attributes": {"GameSection": "firstHalf"}}],
    }
    assert match.tables["tracking"].num_rows == 23 * 751


def test_t6_a_frame_with_no_time_and_a_frameset_outside_the_sections_go_to_left_out(tmp_path):
    root = _root(POSITIONS)
    framesets = list(root.iter("FrameSet"))
    second_frame = list(framesets[0])[1]
    del second_frame.attrib["T"]
    framesets[1].set("GameSection", "unknownSection")
    match = read_dfl_match(INFO, EVENTS_XML, _write(root, tmp_path / "positions.xml"))
    assert match.tables["tracking"].num_rows == 23 * 751 - 1 - 751
    left = match.tables["left_out"].to_pylist()
    assert (left[0]["record_index"], left[0]["reason"]) == (1, "no_time")
    assert [r["record_index"] for r in left[1:]] == list(range(751, 2 * 751))
    assert {r["reason"] for r in left[1:]} == {"period_outside_domain"}
    assert match.report.left_out == {"no_time": 1, "period_outside_domain": 751}


_INFO_DAMAGE = {
    # case: (the element, the attribute, the value or None to delete it)
    "starting": ("Player", "Starting", "maybe"),
    "shirt_number": ("Player", "ShirtNumber", "27.5"),
    "kickoff_time": ("General", "KickoffTime", "half past three"),
    "team_name": ("Team", "TeamName", None),
    "home_team_name": ("General", "HomeTeamName", None),
    "role": ("Team", "Role", "neutral"),
    "temperature": ("Environment", "Temperature", "warm"),
    "playing_time": ("OtherGameInformation", "PlayingTimeFirstHalf", "1510000.5"),
    "trainer_key": ("Trainer", "PersonId", None),
    "message_time": ("PutDataRequest", "MessageTime", "yesterday"),
}


def _damaged(tmp_path: Path, case: str) -> tuple[Path, Path, Path | None, str, str]:
    """One damaged file per case: (info, events, positions, the damaged file's name, the field named)."""
    info, events, positions = INFO, EVENTS_XML, POSITIONS
    if case == "no_final_whistle":  # a section with a kickoff, no frames and no FinalWhistle: no end
        return info, events, None, "events.xml", "FinalWhistle"
    if case in ("event_time", "event_key_no_time"):
        root = _root(EVENTS_XML)
        event = list(root.iter("Event"))[1]
        if case == "event_time":
            event.set("EventTime", "2023-05-27T15:30:12.2300001+02:00")  # 7 fraction digits: no whole microsecond
            field = "Event@EventTime"
        else:  # a record with no key and no time is a damaged file, before the no_time rule
            del event.attrib["EventId"]
            del event.attrib["EventTime"]
            field = "Event@EventId"
        return info, _write(root, tmp_path / "events.xml"), positions, "events.xml", field
    if case == "event_match":
        root = _root(EVENTS_XML)
        list(root.iter("Event"))[2].set("MatchId", "DFL-MAT-J03WN1")
        return info, _write(root, tmp_path / "events.xml"), positions, "events.xml", "MatchId"
    if case == "frameset_match":
        root = _root(POSITIONS)
        _player_frameset(root).set("MatchId", "DFL-MAT-J03WN1")
        return info, events, _write(root, tmp_path / "positions.xml"), "positions.xml", "MatchId"
    if case in ("metadata_pitch", "metadata_match"):
        pitch = case == "metadata_pitch"
        root = _with_pitch_metadata(
            _root(POSITIONS), "DFL-MAT-J03WMX" if pitch else "DFL-MAT-J03WN1", "100.00" if pitch else "105.00"
        )
        return (
            info,
            events,
            _write(root, tmp_path / "positions.xml"),
            "positions.xml",
            "PitchSize@X" if pitch else "MatchId",
        )
    if case.startswith("root_"):  # a root other than PutDataRequest: not a DFL delivery
        name = case.removeprefix("root_")
        path = {"info": INFO, "events": EVENTS_XML, "positions": POSITIONS}[name]
        root = _root(path)
        root.tag = "SomethingElse"
        written = _write(root, tmp_path / path.name)
        files = {
            "info": (written, events, positions),
            "events": (info, written, positions),
            "positions": (info, events, written),
        }
        return (*files[name], path.name, "SomethingElse")
    if case == "frame_time":
        root = _root(POSITIONS)
        next(root.iter("Frame")).set("T", "27.05.2023 15:30")
        return info, events, _write(root, tmp_path / "positions.xml"), "positions.xml", "T"
    if case in _INFO_DAMAGE:
        tag, name, value = _INFO_DAMAGE[case]
        root = _root(INFO)
        element = next(root.iter(tag))
        if value is None:
            del element.attrib[name]
        else:
            element.set(name, value)
        return _write(root, tmp_path / "info.xml"), events, positions, "info.xml", name
    if case in ("event_value", "event_key", "request_id"):
        root = _root(EVENTS_XML)
        event = list(root.iter("Event"))[1]
        if case == "event_value":
            event.set("X-Position", "abc")
            field = "Event@X-Position"
        elif case == "event_key":
            del event.attrib["EventId"]
            field = "Event@EventId"
        else:
            del root.attrib["RequestId"]
            field = "RequestId"
        events = _write(root, tmp_path / "events.xml")
        return info, events, positions, "events.xml", field
    if case in ("frame_value", "ball_status", "frame_key", "person_key"):
        root = _root(POSITIONS)
        framesets = list(root.iter("FrameSet"))
        if case == "frame_value":
            framesets[0][0].set("X", "abc")
            field = "X"
        elif case == "ball_status":
            ball = next(fs for fs in framesets if fs.get("TeamId") == "BALL")
            ball[0].set("BallStatus", "2")
            field = "BallStatus"
        elif case == "frame_key":
            del framesets[0][0].attrib["N"]
            field = "N"
        else:
            del framesets[0].attrib["PersonId"]
            field = "PersonId"
        positions = _write(root, tmp_path / "positions.xml")
        return info, events, positions, "positions.xml", field
    root = _root(INFO)
    environment = next(root.iter("Environment"))
    del environment.attrib["PitchX"]
    info = _write(root, tmp_path / "info.xml")
    return info, events, positions, "info.xml", "PitchX"


@pytest.mark.parametrize(
    "case",
    [
        "event_value",  # b: a value that does not read as its kind
        "frame_value",
        "ball_status",  # b: a coded value outside its domain
        "event_key",  # c: a record with no key value
        "frame_key",
        "person_key",
        "pitch_size",  # d: no file-level fact
        "request_id",
        "no_final_whistle",
        "event_time",  # b: a present time that does not read
        "frame_time",
        "event_key_no_time",
        "event_match",  # a record of another match
        "frameset_match",
        "metadata_match",
        "metadata_pitch",  # the positions pitch size is not the match information's
        "root_info",  # a root other than PutDataRequest
        "root_events",
        "root_positions",
        *_INFO_DAMAGE,  # b and c in the match information file; a team that is not home or guest
    ],
)
def test_a_damaged_file_stops_the_match_with_an_error_naming_the_file_record_and_field(tmp_path, case):
    info, events, positions, name, field = _damaged(tmp_path, case)
    with pytest.raises(DflFileError) as caught:
        read_dfl_match(info, events, positions)
    error = caught.value
    assert error.file is not None and Path(error.file).name == name
    assert error.field == field
    assert error.record and f"field {field}:" in str(error)


def test_the_match_holds_each_common_table(match):
    # Each adapter gives each table of common_tables(), with no rows where the provider has none (C-413).
    for table in common_tables():
        assert table.name in match.tables, table.name
        assert_schema(match.tables[table.name], table)


def test_each_period_has_a_false_swap_mark(match):
    # Spec §3.2 and §8.3 (C-429): a list swap cannot occur here (each player by its own id), so the mark is false
    # in each period, never null as in a GS period that the swap test did not decide.
    marks = match.tables["periods"]["team_lists_swapped"].to_pylist()
    assert marks and all(mark is False for mark in marks)
    assert match.report.swapped_periods == 0
