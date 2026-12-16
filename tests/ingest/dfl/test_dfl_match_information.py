"""The owner's answer A on the DFL fixtures: each held attribute of each file has a typed home (ADR-142).

The match information and persons tables, the officials' positions, the delivery facts, and the completeness
test: each attribute name of each file of each fixture has a column, a home by a check, or a ``left_out`` row.
"""

from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from silly_kicks.ingest import assert_schema, check_tables, declared_schemas
from silly_kicks.ingest.dfl import (
    EVENTS_DFL,
    MATCH_INFORMATION_DFL,
    OFFICIALS_TRACKING_DFL,
    PLAYERS_DFL,
    DflFileError,
    read_dfl_match,
)
from silly_kicks.ingest.dfl._match_information import INFO_ELEMENTS, INFO_HOMES
from silly_kicks.ingest.schema import OFFICIALS_TRACKING, PERSONS

DATA = Path(__file__).resolve().parents[2] / "datasets" / "sportec"
FIXTURES = ("idsse_slice", "idsse_t10")

# The home of each declared attribute of the events and positions files, outside the event paths (EVENTS_DFL).
EVENTS_FILE_HOMES = {
    "PutDataRequest@RequestId": "metadata.source_file_id",
    "PutDataRequest@DataStatus": "match_information_dfl.events_data_status",
    "PutDataRequest@MessageTime": "match_information_dfl.events_message_time",
    "PutDataRequest@TransmissionComplete": "match_information_dfl.events_transmission_complete",
    "PutDataRequest@TransmissionSuspended": "match_information_dfl.events_transmission_suspended",
}
POSITIONS_FILE_HOMES = {
    "PutDataRequest@RequestId": "match_information_dfl.positions_request_id",
    "PutDataRequest@MessageTime": "match_information_dfl.positions_message_time",
    "PutDataRequest@TransmissionComplete": "match_information_dfl.positions_transmission_complete",
    "PutDataRequest@TransmissionSuspended": "match_information_dfl.positions_transmission_suspended",
    "PutDataRequest/Positions@EventTime": "match_information_dfl.positions_event_time",
    "PutDataRequest/Positions/MetaData@MatchId": "check: metadata.game_id",
    "PutDataRequest/Positions/MetaData@Type": "check: the pitch-size form",
    "PutDataRequest/Positions/MetaData/PitchSize@X": "check: metadata.pitch_length",
    "PutDataRequest/Positions/MetaData/PitchSize@Y": "check: metadata.pitch_width",
    "PutDataRequest/Positions/FrameSet@GameSection": "tracking.period_id",
    "PutDataRequest/Positions/FrameSet@MatchId": "check: metadata.game_id",
    "PutDataRequest/Positions/FrameSet@TeamId": "tracking.team_id",
    "PutDataRequest/Positions/FrameSet@PersonId": "tracking.player_id",
}
FRAME_HOMES = {
    "N": "tracking.frame_id",
    "T": "tracking.timestamp",
    "X": "tracking.x",
    "Y": "tracking.y",
    "Z": "tracking.z",
    "S": "tracking.speed",
    "BallStatus": "tracking.ball_state",
    "BallPossession": "tracking_dfl.BallPossession",
    "A": "tracking_dfl.A",
    "D": "tracking_dfl.D",
    "M": "tracking_dfl.M",
}
OFFICIAL_FRAME_HOMES = {
    "N": "officials_tracking.frame_id",
    "T": "officials_tracking.timestamp",
    "X": "officials_tracking.x",
    "Y": "officials_tracking.y",
    "S": "officials_tracking.speed",
    "A": "officials_tracking_dfl.A",
    "D": "officials_tracking_dfl.D",
    "M": "officials_tracking_dfl.M",
}


def _files(name: str) -> tuple[Path, Path, Path]:
    return DATA / name / "info.xml", DATA / name / "events.xml", DATA / name / "positions.xml"


@pytest.fixture(scope="module", params=FIXTURES)
def fixture(request):
    files = _files(request.param)
    return request.param, files, read_dfl_match(*files)


def _attribute_names(element: ET.Element, path: str = "") -> Iterator[tuple[str, ET.Element]]:
    path = f"{path}/{element.tag}" if path else element.tag
    for name in element.attrib:
        yield f"{path}@{name}", element
    for child in element:
        yield from _attribute_names(child, path)


def _column_exists(home: str) -> bool:
    if home.startswith("check: "):
        return True
    table, name = home.split(".", 1)
    names = {t.name: set(t.schema.names) for t in declared_schemas()}[table]
    return all(part in names for part in name.split("/"))


# ---------------------------------------------------------------- the completeness test


def test_each_attribute_name_of_each_fixture_file_has_a_home_and_no_row_is_left_out(fixture):
    _, (info, events, positions), match = fixture
    assert match.tables["left_out"].num_rows == 0  # so no attribute name has only a left_out row
    homeless = []
    for name, _ in _attribute_names(ET.parse(info).getroot()):  # noqa: S314  # a repository fixture
        if name not in INFO_HOMES:
            homeless.append(name)
    for name, _ in _attribute_names(ET.parse(events).getroot()):  # noqa: S314
        if name.startswith("PutDataRequest/Event/") or name.startswith("PutDataRequest/Event@"):
            path = name.removeprefix("PutDataRequest/").removeprefix("Event/")
            if path not in EVENTS_DFL.schema.names:
                homeless.append(name)
        elif name not in EVENTS_FILE_HOMES:
            homeless.append(name)
    root = ET.parse(positions).getroot()  # noqa: S314  # a repository fixture
    for name, _ in _attribute_names(root):
        if not name.startswith("PutDataRequest/Positions/FrameSet/Frame@") and name not in POSITIONS_FILE_HOMES:
            homeless.append(name)
    for frameset in root.iter("FrameSet"):
        homes = OFFICIAL_FRAME_HOMES if frameset.get("TeamId") == "referee" else FRAME_HOMES
        homeless += sorted({f"Frame@{n}" for frame in frameset for n in frame.attrib} - {f"Frame@{n}" for n in homes})
    assert homeless == []


def test_each_declared_home_is_a_column_of_a_declared_table():
    homes = [*INFO_HOMES.values(), *EVENTS_FILE_HOMES.values(), *POSITIONS_FILE_HOMES.values()]
    homes += [*FRAME_HOMES.values(), *OFFICIAL_FRAME_HOMES.values()]
    assert [home for home in homes if not _column_exists(home)] == []
    assert sorted(INFO_HOMES) == sorted(f"{p}@{a}" for p, attributes in INFO_ELEMENTS.items() for a in attributes)


def test_each_new_table_passes_the_four_checks_and_its_schema(fixture):
    _, _, match = fixture
    new = (MATCH_INFORMATION_DFL, PERSONS, PLAYERS_DFL, OFFICIALS_TRACKING, OFFICIALS_TRACKING_DFL)
    for declared in new:
        assert_schema(match.tables[declared.name], declared)
    check_tables({t.name: match.tables[t.name] for t in new}, {t.name: t for t in new}, "dfl")


# ---------------------------------------------------------------- the values against the source


def _info_root(name: str) -> ET.Element:
    return ET.parse(_files(name)[0]).getroot()  # noqa: S314  # a repository fixture


def test_the_match_information_row_holds_each_value_as_its_kind(fixture):
    name, (_, events, positions), match = fixture
    (row,) = match.tables["match_information_dfl"].to_pylist()
    root = _info_root(name)
    general = next(root.iter("General")).attrib
    environment = next(root.iter("Environment")).attrib
    other = next(root.iter("OtherGameInformation")).attrib
    assert row["kickoff_time"] == datetime.fromisoformat(general["KickoffTime"]).astimezone(timezone.utc)
    assert row["match_day"] == int(general["MatchDay"])
    assert row["result"] == general["Result"]
    assert row["temperature"] == float(environment["Temperature"])
    assert row["sold_out"] == (environment["SoldOut"] == "true")
    assert row["playing_time_first_half"].total_seconds() * 1000 == int(other["PlayingTimeFirstHalf"])
    assert row["match_information_request_id"] == root.get("RequestId")
    teams = {t.get("Role"): t.attrib for t in root.iter("Team")}
    assert row["home_line_up"] == teams["home"].get("LineUp")
    assert row["away_player_shirt_type"] == teams["guest"]["PlayerShirtType"]  # the DFL guest is away
    events_root = ET.parse(events).getroot()  # noqa: S314
    positions_root = ET.parse(positions).getroot()  # noqa: S314
    assert row["events_data_status"] == events_root.get("DataStatus")
    assert row["positions_request_id"] == positions_root.get("RequestId")
    event_time = next(positions_root.iter("Positions")).get("EventTime")
    assert row["positions_event_time"] == datetime.fromisoformat(str(event_time)).astimezone(timezone.utc)


def test_a_match_with_no_positions_file_has_null_positions_columns():
    info, events, _ = _files("idsse_t10")
    (row,) = read_dfl_match(info, events).tables["match_information_dfl"].to_pylist()
    assert [v for k, v in row.items() if k.startswith("positions_")] == [None] * 5
    assert row["events_message_time"] is not None


def test_each_person_has_one_row_and_each_value_one_home(fixture):
    """A player is a row of ``players`` and ``players_dfl``; each other person is a row of the common ``persons``."""
    name, _, match = fixture
    root = _info_root(name)
    persons = {row["person_id"]: row for row in match.tables["persons"].to_pylist()}
    kinds = {"Trainer": "coach", "Official": "team_official", "Referee": "referee"}
    expected = {e.get("PersonId"): kinds[e.tag] for e in root.iter() if e.tag in kinds}
    assert {p: row["person_kind"] for p, row in persons.items()} == expected
    leaders = {row["player_id"]: row["team_leader"] for row in match.tables["players_dfl"].to_pylist()}
    players = {row["player_id"] for row in match.tables["players"].to_pylist()}
    assert set(leaders) == players == {e.get("PersonId") for e in root.iter("Player")}
    assert not players & set(persons)  # one home for each person
    for element in root.iter():
        if element.tag == "Player":
            assert leaders[element.attrib["PersonId"]] == (element.get("TeamLeader") == "true")
        elif element.tag in kinds:
            row = persons[element.attrib["PersonId"]]
            assert (row["first_name"], row["last_name"], row["short_name"], row["role"]) == (
                element.get("FirstName"),
                element.get("LastName"),
                element.get("Shortname"),
                element.get("Role"),
            )
    teams = {row["team_id"] for row in match.tables["teams"].to_pylist()}
    for row in persons.values():
        assert row["team_id"] is None if row["person_kind"] == "referee" else row["team_id"] in teams


def test_each_referee_frame_is_an_officials_row_in_the_frame_of_tracking(tmp_path):
    info, events, positions = _files("idsse_t10")
    root = ET.parse(positions).getroot()  # noqa: S314  # a repository fixture
    source = {
        (fs.get("PersonId"), int(f.attrib["N"])): f.attrib
        for fs in root.iter("FrameSet")
        if fs.get("TeamId") == "referee"
        for f in fs
    }
    for i, frame in enumerate(source.values(), start=1):
        frame["S"] = f"{1.8 * i:.2f}"  # each referee of the fixture stands still, and 0 km/h is 0 m/s
    match = read_dfl_match(info, events, _write(root, tmp_path / "positions.xml"))
    officials = match.tables["officials_tracking"].to_pylist()
    natives = match.tables["officials_tracking_dfl"].to_pylist()
    assert len(officials) == len(natives) == len(source) == 6
    directions = {p["period_id"]: p["home_attacks_right"] for p in match.tables["periods"].to_pylist()}
    referees = {r["person_id"] for r in match.tables["persons"].to_pylist() if r["person_kind"] == "referee"}
    for row, native in zip(officials, natives, strict=True):
        frame = source[(row["person_id"], row["frame_id"])]
        sign = 1 if directions[row["period_id"]] else -1
        assert row["x"] == pytest.approx(sign * float(frame["X"]))
        assert row["y"] == pytest.approx(sign * float(frame["Y"]))
        assert row["speed"] == pytest.approx(float(frame["S"]) / 3.6)
        assert (native["A"], native["D"], native["M"]) == tuple(float(frame[k]) for k in "ADM")
        assert row["person_id"] in referees
    n_frames = sum(1 for _ in root.iter("Frame"))
    assert match.report.records_read == match.tables["events"].num_rows + n_frames  # T3: the referee frames count


# ---------------------------------------------------------------- new content of the match information file


def _write(root: ET.Element, path: Path) -> Path:
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def test_new_content_of_the_match_information_file_goes_to_left_out_and_the_match_goes_on(tmp_path):
    info, events, positions = _files("idsse_slice")
    root = ET.parse(info).getroot()  # noqa: S314  # a repository fixture
    next(root.iter("General")).set("Weather", "sunny")  # an undeclared attribute of a declared element
    next(root.iter("Environment")).text = "note"  # non-whitespace text
    next(root.iter("MatchInformation")).append(ET.Element("Broadcast", {"Channel": "1"}))  # an undeclared element
    player = next(root.iter("Player"))
    player.set("Nickname", "x")  # a person: keeps its row and goes whole
    match = read_dfl_match(_write(root, tmp_path / "info.xml"), events, positions)
    rows = [(r["source"], r["reason"], json.loads(r["record"])) for r in match.tables["left_out"].to_pylist()]
    assert {source for source, _, _ in rows} == {"dfl_match_information"}
    assert {reason for _, reason, _ in rows} == {"undeclared_field"}
    records = {record["element"]: record for _, _, record in rows}
    assert set(records) == {"General", "Environment", "Broadcast", "Player"}
    assert records["General"]["attributes"]["Weather"] == "sunny" and "children" not in records["General"]
    assert records["Environment"]["text"] == "note"
    assert records["Player"]["attributes"]["Nickname"] == "x"
    assert player.get("PersonId") in match.tables["players_dfl"].column("player_id").to_pylist()
    assert match.tables["match_information_dfl"].num_rows == 1


def test_a_person_with_no_person_id_is_a_damaged_file(tmp_path):
    info, events, positions = _files("idsse_slice")
    root = ET.parse(info).getroot()  # noqa: S314  # a repository fixture
    del next(root.iter("Referee")).attrib["PersonId"]
    with pytest.raises(DflFileError, match="PersonId"):
        read_dfl_match(_write(root, tmp_path / "info.xml"), events, positions)


def test_dl_provider_id_is_in_the_integer_form(fixture):
    name, _, match = fixture
    field = MATCH_INFORMATION_DFL.schema.field("dl_provider_id")
    assert field.metadata[b"id_form"] == b"integer"
    (row,) = match.tables["match_information_dfl"].to_pylist()
    assert row["dl_provider_id"] == next(_info_root(name).iter("General")).get("DlProviderId")


@pytest.mark.parametrize(("given", "stored"), [("182265.0", "182265"), ("1822.5", None), ("0182265", None)])
def test_a_dl_provider_id_with_no_integer_form_is_set_aside_and_the_match_goes_on(given, stored, tmp_path):
    """As an event id (the owner's decision of 2026-12-12): the column is null and ``General`` goes to ``left_out``,
    counted."""
    info, events, positions = _files("idsse_slice")
    root = ET.parse(info).getroot()  # noqa: S314  # a repository fixture
    general = next(root.iter("General"))
    general.set("DlProviderId", given)
    general.set("Weather", "sunny")  # new content too: still one row for General
    match = read_dfl_match(_write(root, tmp_path / "info.xml"), events, positions)
    (row,) = match.tables["match_information_dfl"].to_pylist()
    assert row["dl_provider_id"] == stored
    left = match.tables["left_out"].to_pylist()
    assert len(left) == 1 and left[0]["source"] == "dfl_match_information"
    record = json.loads(left[0]["record"])
    assert record["element"] == "General" and record["attributes"]["DlProviderId"] == given
    expected = "undeclared_field" if stored else "id_not_integer"
    assert left[0]["reason"] == expected and match.report.left_out == {expected: 1}


@pytest.mark.parametrize("tag", ["General", "Environment", "OtherGameInformation"])
def test_a_one_per_file_element_held_twice_is_a_damaged_file(tag, tmp_path):
    info, events, positions = _files("idsse_slice")
    root = ET.parse(info).getroot()  # noqa: S314  # a repository fixture
    parent = next(root.iter("MatchInformation"))
    parent.append(copy.deepcopy(next(root.iter(tag))))
    with pytest.raises(DflFileError, match=f"{tag}.*held 2 times"):
        read_dfl_match(_write(root, tmp_path / "info.xml"), events, positions)


def test_a_second_team_of_one_role_is_a_damaged_file(tmp_path):
    info, events, positions = _files("idsse_slice")
    root = ET.parse(info).getroot()  # noqa: S314  # a repository fixture
    for team in root.iter("Team"):
        team.set("Role", "home")
    with pytest.raises(DflFileError, match="Role of two teams"):
        read_dfl_match(_write(root, tmp_path / "info.xml"), events, positions)


def _with_early_referee_frame(tmp_path: Path, section: str | None = None) -> Path:
    """``idsse_t10`` positions with one referee frame 25 frames (1 s) before the first frame of its FrameSet."""
    _, _, positions = _files("idsse_t10")
    root = ET.parse(positions).getroot()  # noqa: S314  # a repository fixture
    frameset = next(fs for fs in root.iter("FrameSet") if fs.get("TeamId") == "referee")
    first = frameset[0]
    early = copy.deepcopy(first)
    early.set("N", str(int(first.attrib["N"]) - 25))
    moment = datetime.fromisoformat(first.attrib["T"]) - timedelta(seconds=1)
    early.set("T", moment.isoformat(timespec="milliseconds"))
    frameset.insert(0, early)
    if section is not None:
        frameset.set("GameSection", section)
    return _write(root, tmp_path / "positions.xml")


def test_a_referee_frame_never_sets_a_period_bound_or_zero(tmp_path):
    info, events, positions = _files("idsse_t10")
    plain = read_dfl_match(info, events, positions)
    early = read_dfl_match(info, events, _with_early_referee_frame(tmp_path))
    for name in ("periods", "events", "tracking"):
        assert early.tables[name].equals(plain.tables[name]), name
    officials = early.tables["officials_tracking"].to_pylist()
    assert len(officials) == len(plain.tables["officials_tracking"]) + 1
    assert officials[0]["timestamp"] == timedelta(seconds=-1)  # outside the period's frames: its row stays


def test_a_referee_frame_in_a_section_with_no_period_is_a_damaged_file(tmp_path):
    info, events, _ = _files("idsse_t10")
    with pytest.raises(DflFileError, match="no ball or player frame"):
        read_dfl_match(info, events, _with_early_referee_frame(tmp_path, section="extraTimeFirstHalf"))


def test_a_referee_frame_with_an_attribute_of_a_ball_frame_is_new_content(tmp_path):
    """``Z``, ``BallPossession`` and ``BallStatus`` are declared for ball and player frames, not for a referee's."""
    info, events, positions = _files("idsse_t10")
    root = ET.parse(positions).getroot()  # noqa: S314  # a repository fixture
    frameset = next(fs for fs in root.iter("FrameSet") if fs.get("TeamId") == "referee")
    frameset[0].set("Z", "0.00")
    match = read_dfl_match(info, events, _write(root, tmp_path / "positions.xml"))
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"]) == ("dfl_positions", "undeclared_field")
    assert json.loads(row["record"])["Frame"]["Z"] == "0.00"
    assert match.tables["officials_tracking"].num_rows == 6  # it keeps its row


@pytest.mark.parametrize("team", ["referee", "player"])
def test_a_frameset_whose_person_is_not_of_its_kind_is_a_damaged_file(team, tmp_path):
    info, events, positions = _files("idsse_t10")
    root = ET.parse(positions).getroot()  # noqa: S314  # a repository fixture
    referee = [fs for fs in root.iter("FrameSet") if fs.get("TeamId") == "referee"]
    player = next(fs for fs in root.iter("FrameSet") if fs.get("TeamId") not in ("BALL", "referee"))
    if team == "referee":
        referee[0].set("PersonId", player.attrib["PersonId"])  # a player is not a referee
    else:
        player.set("PersonId", "DFL-OBJ-UNKNOWN")
    with pytest.raises(DflFileError, match=f"is not a {team} of the match information"):
        read_dfl_match(info, events, _write(root, tmp_path / "positions.xml"))


def test_a_referee_with_the_id_of_a_player_keeps_the_frames_of_each(tmp_path):
    """A person is keyed by kind and id: one id of two kinds hides neither kind's frames."""
    info, events, positions = _files("idsse_t10")
    info_root = ET.parse(info).getroot()  # noqa: S314  # a repository fixture
    root = ET.parse(positions).getroot()  # noqa: S314  # a repository fixture
    player = next(fs for fs in root.iter("FrameSet") if fs.get("TeamId") not in ("BALL", "referee"))
    referee_sets = [fs for fs in root.iter("FrameSet") if fs.get("TeamId") == "referee"]
    referee_id, shared = referee_sets[0].attrib["PersonId"], player.attrib["PersonId"]
    for element in [*info_root.iter("Referee"), *referee_sets]:
        if element.get("PersonId") == referee_id:
            element.set("PersonId", shared)
    match = read_dfl_match(_write(info_root, tmp_path / "info.xml"), events, _write(root, tmp_path / "positions.xml"))
    assert ("referee", shared) in {(p["person_kind"], p["person_id"]) for p in match.tables["persons"].to_pylist()}
    assert shared in set(match.tables["players"].column("player_id").to_pylist())
    assert match.tables["officials_tracking"].num_rows == 6


def test_a_player_frameset_of_another_team_than_the_players_is_a_damaged_file(tmp_path):
    """A player's frames under the other team's TeamId would give that player rows in both teams."""
    info, events, positions = _files("idsse_t10")
    root = ET.parse(positions).getroot()  # noqa: S314  # a repository fixture
    players = [fs for fs in root.iter("FrameSet") if fs.get("TeamId") not in ("BALL", "referee")]
    home = players[0]
    away = next(fs for fs in players if fs.get("TeamId") != home.get("TeamId"))
    home_person, away_person = home.attrib["PersonId"], away.attrib["PersonId"]
    home.set("PersonId", away_person)  # the swap that A's probe made: each person is a player, of the other team
    away.set("PersonId", home_person)
    with pytest.raises(DflFileError, match="is not the team of player"):
        read_dfl_match(info, events, _write(root, tmp_path / "positions.xml"))
