"""Wyscout v2 end to end on a made-value fixture: T1-T6, T9, T11, the pair check and the damaged-file cases (ADR-142).

No record of the public Wyscout v2 set enters the repository (the owner's option A): each test writes the seven files
of one made competition, in the source shape, with made values only (each id, name, date and position is made).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema, table_id_violations, to_pandas
from silly_kicks.ingest.checks import IngestCheckError
from silly_kicks.ingest.schema import declared_schemas
from silly_kicks.ingest.wyscout import WyscoutFileError, read_wyscout_match, read_wyscout_matches
from silly_kicks.ingest.wyscout._map import (
    DECLARED_COMPETITION,
    DECLARED_EVENT,
    DECLARED_MATCH,
    DECLARED_PERSON,
    DECLARED_PLAYER,
    DECLARED_TEAM,
    DECLARED_TEAM_DATA,
    to_cdf,
)
from silly_kicks.ingest.wyscout._tables import EVENT_CODE_PAIRS, EVENT_TYPES, PLACEHOLDER_SLOTS

DECLARED = {t.name: t for t in declared_schemas()}
HOME, AWAY = 10, 20
M1, M2 = 1001, 1002


def _area(area_id: object = 380, a2: str = "MA", a3: str = "MAD", name: str = "Made Land") -> dict[str, Any]:
    return {"id": area_id, "alpha2code": a2, "alpha3code": a3, "name": name}


def _player(wy_id: int, code2: str, **extra: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "wyId": wy_id,
        "shortName": f"P. Made{wy_id}",
        "firstName": f"Made{wy_id}",
        "middleName": "",
        "lastName": f"Player{wy_id}",
        "role": {"code2": code2, "code3": {"GK": "GKP", "FW": "FWD", "MD": "MID", "DF": "DEF"}[code2], "name": code2},
        "birthDate": "1990-01-02",
        "birthArea": _area(),
        "passportArea": _area("380"),
        "height": 180,
        "weight": 75,
        "foot": "right",
        "currentTeamId": HOME,
        "currentNationalTeamId": "null",
    }
    record.update(extra)
    return record


def _person(wy_id: int, **extra: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "wyId": wy_id,
        "shortName": f"C. Made{wy_id}",
        "firstName": f"Made{wy_id}",
        "middleName": "",
        "lastName": f"Coach{wy_id}",
        "birthDate": None,
        "birthArea": _area(),
        "passportArea": _area(),
        "currentTeamId": 0,
    }
    record.update(extra)
    return record


def _item(player_id: int, **stats: Any) -> dict[str, Any]:
    item: dict[str, Any] = {"playerId": player_id, "goals": "0", "ownGoals": "0", "yellowCards": "0", "redCards": "0"}
    item.update(stats)
    return item


def _team_data(team_id: int, side: str, coach: int, lineup: list[Any], bench: list[Any], subs: Any) -> dict[str, Any]:
    return {
        "teamId": team_id,
        "side": side,
        "score": 2 if side == "home" else 1,
        "scoreHT": 1,
        "scoreET": 0,
        "scoreP": 0,
        "hasFormation": 1,
        "coachId": coach,
        "formation": {"lineup": lineup, "bench": bench, "substitutions": subs},
    }


def _matches() -> list[dict[str, Any]]:
    first = {
        "wyId": M1,
        "competitionId": 900,
        "seasonId": 9001,
        "roundId": 90001,
        "gameweek": 1,
        "label": "Home Made - Away Made, 2 - 1",
        "venue": "Made Park",
        "status": "Played",
        "winner": HOME,
        "duration": "Regular",
        "date": "May 20, 2018 at 8:45:00 PM GMT+2",
        "dateutc": "2018-05-20 18:45:00",
        "referees": [{"refereeId": 601, "role": "referee"}, {"refereeId": 602, "role": "firstAssistant"}],
        "teamsData": {
            str(HOME): _team_data(
                HOME,
                "home",
                501,
                [_item(101), _item(102, goals="2", ownGoals="2", assists="1", yellowCards="34")],
                [_item(103, goals="null")],
                [
                    {"playerIn": 103, "playerOut": 102, "minute": 80, "assists": "0"},
                    {"playerIn": 0, "playerOut": 101, "minute": 90},
                ],
            ),
            str(AWAY): _team_data(AWAY, "away", 502, [_item(201, redCards="88"), _item(202)], [_item(299)], "null"),
        },
    }
    second = {
        "wyId": M2,
        "competitionId": 900,
        "seasonId": 9001,
        "roundId": 90001,
        "gameweek": 2,
        "groupName": "",
        "label": "Away Made - Home Made, 0 - 0",
        "venue": "",
        "status": "Played",
        "winner": 0,
        "duration": "Regular",
        "date": "May 27, 2018 at 3:00:00 PM GMT+1",
        "dateutc": "2018-05-27 14:00:00",
        "referees": [],
        "teamsData": {
            str(AWAY): _team_data(AWAY, "home", 0, [_item(201)], [], []),
            str(HOME): _team_data(HOME, "away", 501, [_item(101)], [], []),
        },
    }
    return [first, second]


def _event(event_id: int, match: int, period: str, sec: float, team: int, player: int, e: int, s: Any, **extra: Any):
    record: dict[str, Any] = {
        "id": event_id,
        "matchId": match,
        "matchPeriod": period,
        "eventSec": sec,
        "teamId": team,
        "playerId": player,
        "eventId": e,
        "subEventId": s,
        "eventName": f"Made event {e}",
        "subEventName": "" if s == "" else f"Made sub-event {s}",
        "positions": [{"x": 50, "y": 50}, {"x": 60, "y": 40}],
        "tags": [],
    }
    record.update(extra)
    return record


def _events() -> list[dict[str, Any]]:
    return [
        _event(1, M1, "1H", 2.0257, HOME, 102, 8, 85, tags=[{"id": 1801}]),
        _event(2, M1, "1H", 10.5, AWAY, 201, 3, 34, positions=[{"x": 0, "y": 0}, {"x": 55, "y": 30}]),
        _event(3, M1, "1H", 20, HOME, 102, 6, "", positions=[{"x": 80, "y": 20}]),
        _event(
            4,
            M1,
            "2H",
            5e-07,
            AWAY,
            202,
            10,
            100,
            positions=[{"x": 90, "y": 50}, {"x": 100, "y": 50}],
            tags=[{"id": 101}, {"id": 1801}],
        ),
        _event(5, M1, "2H", 1.0000015, HOME, 0, 5, 50, positions=[{"x": -1, "y": 101}, {"x": 0, "y": 0}]),
        _event(6, M2, "1H", 30.0, AWAY, 201, 1, 10),
        _event(7, M2, "2H", 1500.25, HOME, 101, 9, 90),
    ]


def _write(folder: Path, change: Callable[[dict[str, Any]], None] | None = None, **skip: bool) -> dict[str, Path]:
    """Write the made competition; ``change`` edits the records first (a dict of file name to records)."""
    files: dict[str, Any] = {
        "matches": _matches(),
        "events": _events(),
        "players": [
            _player(101, "GK"),
            _player(102, "FW", height=0, foot="null"),
            _player(103, "MD"),
            _player(201, "GK", currentTeamId="null"),
            _player(202, "DF", birthArea=_area(0, "", "XWO", "")),
        ],
        "teams": [
            {
                "wyId": HOME,
                "name": "Home Made",
                "officialName": "Home Made FC",
                "city": "Made",
                "type": "club",
                "area": _area("380"),
            },
            {
                "wyId": AWAY,
                "name": "Away Made",
                "officialName": "Away Made FC",
                "city": "Made",
                "type": "club",
                "area": _area(250),
            },
        ],
        "competitions": [
            {"wyId": 900, "name": "Made league", "format": "Domestic league", "type": "club", "area": _area("0", "")}
        ],
        "coaches": [_person(501)],
        "referees": [_person(601)],
    }
    if change is not None:
        change(files)
    paths = {}
    for name, records in files.items():
        if skip.get(name):
            continue
        path = folder / f"{name}.json"
        path.write_text(records if isinstance(records, str) else json.dumps(records), encoding="utf-8")
        paths[name] = path
    return paths


def _read_all(paths: dict[str, Path], **kwargs: Any) -> list[Any]:
    return list(
        read_wyscout_matches(
            paths["matches"],
            paths["events"],
            paths["players"],
            paths["teams"],
            paths["competitions"],
            coaches_path=paths.get("coaches"),
            referees_path=paths.get("referees"),
            **kwargs,
        )
    )


def _read(tmp_path: Path, change: Callable[[dict[str, Any]], None] | None = None, **skip: bool) -> list[Any]:
    return _read_all(_write(tmp_path, change, **skip))


@pytest.fixture(scope="module")
def matches(tmp_path_factory) -> list[Any]:
    return _read(tmp_path_factory.mktemp("wy"))


@pytest.fixture(scope="module")
def match(matches) -> Any:
    return matches[0]


def _rows(match: Any, name: str) -> list[dict[str, Any]]:
    return match.tables[name].to_pylist()


# ---------------------------------------------------------------- T1, T9, T11, T2


def test_t1_t9_t11_each_table_has_its_schema_its_key_and_its_id_forms(matches):
    for m in matches:
        for name, table in m.tables.items():
            assert_schema(table, DECLARED[name])
            assert_key(table, DECLARED[name])
            assert table_id_violations(table, DECLARED[name], "wyscout") == {}, name


def test_each_wyscout_table_has_rows_on_the_fixture(match):
    names = [n for n in match.tables if n.endswith("_wyscout") or n.endswith("_tags")]
    assert sorted(names) == sorted(t for t in DECLARED if t.endswith("_wyscout") or t == "events_wyscout_tags")
    assert [n for n in names if match.tables[n].num_rows == 0] == []


def test_t2_events_type_holds_the_code_pair_and_6_for_an_offside(match):
    assert_domain(match.tables["events"], DECLARED["events"], {"type": EVENT_TYPES})
    assert [r["type"] for r in _rows(match, "events")] == ["8/85", "3/34", "6", "10/100", "5/50"]
    assert len(EVENT_CODE_PAIRS) == 36 and len(EVENT_TYPES) == 37


# ---------------------------------------------------------------- T3


def test_t3_each_record_is_a_row(matches):
    assert [m.tables["events"].num_rows for m in matches] == [5, 2]
    assert [m.report.records_read for m in matches] == [6, 3]
    assert [m.tables["left_out"].num_rows for m in matches] == [0, 0]


def test_t3_the_declared_structures_hold_each_made_field():
    from silly_kicks.ingest._json_fields import undeclared

    files = {"matches": _matches(), "events": _events()}
    for record in files["matches"]:
        assert not undeclared(record, DECLARED_MATCH)
        for team in record["teamsData"].values():
            assert not undeclared(team, DECLARED_TEAM_DATA)
    assert not any(undeclared(e, DECLARED_EVENT) for e in files["events"])
    assert not undeclared(_player(1, "GK"), DECLARED_PLAYER)
    assert not undeclared(_person(1), DECLARED_PERSON)
    team = {"wyId": 1, "name": "n", "officialName": "o", "city": "c", "type": "club", "area": _area()}
    assert not undeclared(team, DECLARED_TEAM)
    competition = {"wyId": 1, "name": "n", "format": "f", "type": "club", "area": _area()}
    assert not undeclared(competition, DECLARED_COMPETITION)


# ---------------------------------------------------------------- T4


def test_t4_the_affine_scales_centres_and_negates_y():
    assert to_cdf(0.0, 0.0) == (-52.5, 34.0)
    assert to_cdf(50.0, 50.0) == (0.0, 0.0)
    assert to_cdf(100.0, 100.0) == (52.5, -34.0)


def test_t4_a_home_row_maps_as_given_and_an_away_row_is_reflected(match):
    rows = {r["event_id"]: r for r in _rows(match, "events")}
    assert (rows["1"]["x"], rows["1"]["y"]) == to_cdf(50.0, 50.0)
    assert (rows["1"]["end_x"], rows["1"]["end_y"]) == to_cdf(60.0, 40.0)
    sx, sy = to_cdf(90.0, 50.0)
    assert (rows["4"]["x"], rows["4"]["y"]) == (0.0 - sx, 0.0 - sy)
    assert rows["4"]["x"] < 0  # the away team's shot, in the frame where the home team attacks +x


def test_the_placeholder_slots_are_the_17_of_the_measure_of_record():
    """The (code pair, slot) whose every present slot is a placeholder in the public set."""
    assert PLACEHOLDER_SLOTS == frozenset(
        {
            ("10", "100", "end"),
            ("5", "50", "end"),
            ("5", "51", "start"),
            ("5", "51", "end"),
            ("6", "", "end"),
            ("9", "90", "start"),
            ("9", "91", "start"),
            ("4", "40", "start"),
            ("3", "34", "start"),
            ("3", "33", "end"),
            *(("2", str(sub), "end") for sub in range(21, 28)),
        }
    )


def test_t4_a_listed_slot_is_no_position_and_its_given_numbers_are_kept(matches):
    """By its code pair only, whatever its value: event 4's end (100, 50) is no placeholder value and is still null."""
    events = {r["event_id"]: r for m in matches for r in _rows(m, "events")}
    provider = {r["event_id"]: r for m in matches for r in _rows(m, "events_wyscout")}
    given = {
        k: (r["given_start_x"], r["given_start_y"], r["given_end_x"], r["given_end_y"]) for k, r in provider.items()
    }
    assert (events["2"]["x"], events["2"]["y"]) == (None, None)  # a goal kick start
    ex, ey = to_cdf(55.0, 30.0)
    assert (events["2"]["end_x"], events["2"]["end_y"]) == (0.0 - ex, 0.0 - ey)
    assert (events["4"]["end_x"], events["4"]["end_y"]) == (None, None)  # a shot end
    assert events["4"]["x"] is not None
    assert (events["5"]["end_x"], events["5"]["end_y"]) == (None, None)  # an interruption end
    assert (events["7"]["x"], events["7"]["y"]) == (None, None)  # a keeper save start
    assert events["7"]["end_x"] is not None
    assert given == {
        "1": (None, None, None, None),
        "2": (0.0, 0.0, None, None),
        "3": (None, None, None, None),  # an offside with one position: no end slot
        "4": (None, None, 100.0, 50.0),
        "5": (None, None, 0.0, 0.0),
        "6": (None, None, None, None),
        "7": (50.0, 50.0, None, None),
    }


def test_t4_an_offside_end_is_no_position_and_its_start_is_kept(tmp_path):
    two = [{"x": 70, "y": 30}, {"x": 100, "y": 100}]
    match = _read(tmp_path, lambda f: f["events"].append(_event(8, M1, "1H", 25.0, HOME, 101, 6, "", positions=two)))[0]
    event = {r["event_id"]: r for r in _rows(match, "events")}["8"]
    provider = {r["event_id"]: r for r in _rows(match, "events_wyscout")}["8"]
    assert (provider["eventId"], provider["subEventId"]) == ("6", None)  # the pair 6/: no subevent
    assert (event["x"], event["y"]) == to_cdf(70.0, 30.0)
    assert (event["end_x"], event["end_y"]) == (None, None)
    assert (provider["given_end_x"], provider["given_end_y"]) == (100.0, 100.0)


def test_t4_an_exact_corner_in_a_slot_not_listed_stays_as_given(tmp_path):
    """A corner kick starts at a real corner flag: a mixed slot keeps each value."""
    corner = [{"x": 100, "y": 100}, {"x": 90, "y": 50}]
    match = _read(tmp_path, lambda f: f["events"].append(_event(8, M1, "1H", 25.0, HOME, 101, 3, 30, positions=corner)))
    event = {r["event_id"]: r for r in _rows(match[0], "events")}["8"]
    provider = {r["event_id"]: r for r in _rows(match[0], "events_wyscout")}["8"]
    assert (event["x"], event["y"]) == to_cdf(100.0, 100.0)
    assert (provider["given_start_x"], provider["given_end_x"]) == (None, None)


def test_t4_an_escape_text_in_a_shared_file_reads_as_its_character(tmp_path):
    """The text of a second escape at the source: one rule for each text of each shared file."""
    escape = chr(92) + "u00e9"  # the six characters of the text: a backslash, u, 00e9

    def change(files):
        files["players"][1]["shortName"] = "P. Jos" + escape
        files["players"][0]["firstName"] = "Made" + chr(92) + "ud83d" + chr(92) + "ude00"  # a pair: one code point
        no_escape = chr(92) + "n" + chr(92) + "U00e9" + chr(92) + "u00"  # another backslash, a capital U, too short
        files["players"][4]["lastName"] = "Made" + no_escape  # no escape: as given
        files["players"][2]["birthArea"] = _area(name="Made Ar" + escape + "a")
        files["players"][2].update(lastName="Mad" + escape, middleName="Mid" + escape, foot="l" + escape + "ft")
        files["players"][2]["role"]["name"] = "Midfi" + escape + "lder"
        upper = chr(92) + "u00E9"  # the hex digits in either case
        files["teams"][1].update(name="Away Mad" + escape, officialName="Away Mad" + escape + " FC", city="C" + upper)
        files["competitions"][0].update(area=_area("0", "", name="Comp Ar" + escape + "a"), format="Lig" + escape)
        files["competitions"][0]["name"] = "Made Lig" + escape
        files["coaches"][0]["lastName"] = "Coach" + escape
        files["referees"][0]["shortName"] = "R. Mad" + escape
        files["matches"][0].update(groupName="Group " + escape, label="Home Mad" + escape, venue="Made Par" + escape)

    match = _read(tmp_path, change)[0]
    info = _rows(match, "match_information_wyscout")[0]
    assert (info["groupName"], info["label"], info["venue"]) == ("Group é", "Home Madé", "Made Paré")
    assert (info["competition.name"], info["competition.format"]) == ("Made Ligé", "Ligé")
    persons = {(r["person_kind"], r["person_id"]): r for r in _rows(match, "persons")}
    assert (persons[("coach", "501")]["last_name"], persons[("referee", "601")]["short_name"]) == ("Coaché", "R. Madé")
    players = {r["player_id"]: r for r in _rows(match, "players")}
    assert (players["102"]["name"], players["101"]["first_name"]) == ("P. José", "Made\U0001f600")
    assert players["202"]["last_name"] == "Made" + chr(92) + "n" + chr(92) + "U00e9" + chr(92) + "u00"
    assert players["103"]["last_name"] == "Madé"
    provider_103 = {r["player_id"]: r for r in _rows(match, "players_wyscout")}["103"]
    assert (provider_103["birthArea.name"], provider_103["middleName"]) == ("Made Aréa", "Midé")
    assert (provider_103["role.name"], provider_103["foot"]) == ("Midfiélder", "léft")
    meta = _rows(match, "metadata")[0]
    teams = {r["team_id"]: r for r in _rows(match, "teams")}
    assert meta["away_team"] == teams["20"]["name"] == "Away Madé"
    provider = {r["team_id"]: r for r in _rows(match, "teams_wyscout")}["20"]
    assert (provider["officialName"], provider["city"]) == ("Away Madé FC", "Cé")
    assert _rows(match, "match_information_wyscout")[0]["competition.area.name"] == "Comp Aréa"


def test_a_lone_surrogate_in_an_escape_text_is_a_damaged_file(tmp_path):
    def change(files):
        files["players"][0]["firstName"] = "Made" + chr(92) + "ud83d"

    with pytest.raises(WyscoutFileError, match="firstName"):
        _read(tmp_path, change)


def test_an_escape_text_in_a_code_field_stays_as_given(tmp_path):
    """A code field of the matches file and of each shared file reads as given: its escape text is not decoded."""
    escape = chr(92) + "u00e9"  # the six characters of the text: a backslash, u, 00e9

    def change(files):
        files["matches"][0]["status"] = "Play" + escape + "d"
        files["players"][2]["birthArea"] = _area(a2="M" + escape, a3="MA" + escape)
        files["players"][2]["role"]["code3"] = "MI" + escape

    match = _read(tmp_path, change)[0]
    assert _rows(match, "match_information_wyscout")[0]["status"] == "Play" + escape + "d"
    provider_103 = {r["player_id"]: r for r in _rows(match, "players_wyscout")}["103"]
    assert (provider_103["birthArea.alpha2code"], provider_103["birthArea.alpha3code"]) == ("M" + escape, "MA" + escape)
    assert provider_103["role.code3"] == "MI" + escape


def test_t4_one_position_has_no_end_and_a_value_outside_0_100_is_kept(match):
    events = {r["event_id"]: r for r in _rows(match, "events")}
    assert (events["3"]["end_x"], events["3"]["end_y"]) == (None, None)
    assert events["3"]["x"] is not None
    assert (events["5"]["x"], events["5"]["y"]) == to_cdf(-1.0, 101.0)  # no clip


def test_t4_time_is_the_exact_decimal_in_us_rounded_half_to_even(match):
    us = {
        r["event_id"]: r["timestamp"]
        for r in match.tables["events"]
        .cast(
            pa.schema(
                [
                    pa.field(f.name, pa.int64() if f.name == "timestamp" else f.type)
                    for f in match.tables["events"].schema
                ]
            )
        )
        .to_pylist()
    }
    assert us == {"1": 2_025_700, "2": 10_500_000, "3": 20_000_000, "4": 0, "5": 1_000_002}


def test_t4_time_reads_the_decimal_text_not_its_float(tmp_path):
    """1.0000005 s is 1,000,000.5 µs exactly, so half to even gives 1,000,000; its float times 10**6 is just above
    the half and would round to 1,000,001."""

    def change(files):
        files["events"][4]["eventSec"] = 1.0000005  # event 5; json writes its shortest text, "1.0000005"

    events = _read(tmp_path, change)[0].tables["events"]
    us = dict(zip(events["event_id"].to_pylist(), events["timestamp"].cast(pa.int64()).to_pylist(), strict=True))
    assert round(1.0000005 * 1_000_000) == 1_000_001  # non-vacuity: the float reading gives another value
    assert us["5"] == 1_000_000


def test_t4_an_escape_in_an_event_label_stays_as_given(tmp_path):
    """The event labels are a fixed list of English labels: six characters ``\\u00e9`` in one stay six characters,
    where a text of the matches file or a shared file would read as ``é``."""

    def change(files):
        files["events"][0]["eventName"] = "Made \\u00e9vent"
        files["events"][0]["subEventName"] = "Made \\u00e9 sub-event"

    rows = {r["event_id"]: r for r in _rows(_read(tmp_path, change)[0], "events_wyscout")}
    assert (rows["1"]["eventName"], rows["1"]["subEventName"]) == ("Made \\u00e9vent", "Made \\u00e9 sub-event")


def test_t4_copy_index_and_sequence_follow_the_file_order(tmp_path):
    """A record given a second time with its ``id`` is the next copy of that id; ``sequence`` is the place of each
    record among its match's records, in file order."""

    def change(files):
        files["events"].insert(5, _event(1, M1, "1H", 3.0, HOME, 102, 8, 85))  # the last record of the first match

    rows = _rows(_read(tmp_path, change)[0], "events")
    assert [(r["event_id"], r["copy_index"], r["sequence"]) for r in rows] == [
        ("1", 0, 0),
        ("2", 0, 1),
        ("3", 0, 2),
        ("4", 0, 3),
        ("5", 0, 4),
        ("1", 1, 5),
    ]


def test_t4_a_row_with_no_team_has_no_position(tmp_path, match):
    def change(files):
        files["events"][0]["teamId"] = None  # event 1 gives two positions

    with_team = {r["event_id"]: r for r in _rows(match, "events")}["1"]
    assert None not in [with_team[c] for c in ("x", "y", "end_x", "end_y")]  # non-vacuity: with its team, positioned
    rows = {r["event_id"]: r for r in _rows(_read(tmp_path, change)[0], "events")}
    assert rows["1"]["team_id"] is None
    assert [rows["1"][c] for c in ("x", "y", "end_x", "end_y")] == [None, None, None, None]


def test_t4_periods_map_and_each_period_ends_at_its_last_event(match):
    events = {r["event_id"]: r["period_id"] for r in _rows(match, "events")}
    assert events == {"1": 1, "2": 1, "3": 1, "4": 2, "5": 2}
    periods = match.tables["periods"].to_pandas()
    assert periods["period_id"].tolist() == [1, 2]
    assert [int(t.value // 1000) for t in periods["end_timestamp"]] == [20_000_000, 1_000_002]
    assert periods["zero_source"].tolist() == ["period_clock", "period_clock"]
    assert periods["home_attacks_right"].isna().all() and periods["direction_source"].isna().all()


def test_t4_ids_codes_and_the_player_0(match):
    rows = {r["event_id"]: r for r in _rows(match, "events")}
    assert (rows["1"]["team_id"], rows["1"]["player_id"]) == (str(HOME), "102")
    assert rows["5"]["player_id"] is None  # playerId 0 names no player
    provider = {r["event_id"]: r for r in _rows(match, "events_wyscout")}
    assert (provider["3"]["eventId"], provider["3"]["subEventId"], provider["3"]["subEventName"]) == ("6", None, None)
    assert (provider["1"]["eventName"], provider["1"]["matchPeriod"]) == ("Made event 8", "1H")
    tags = [(r["event_id"], r["tag_id"]) for r in _rows(match, "events_wyscout_tags")]
    assert tags == [("1", "1801"), ("4", "101"), ("4", "1801")]


def test_t4_metadata_teams_and_match_information(matches):
    meta = _rows(matches[0], "metadata")[0]
    assert (meta["provider"], meta["game_id"], meta["home_team_id"], meta["away_team_id"]) == (
        "wyscout",
        "1001",
        "10",
        "20",
    )
    assert (meta["home_team"], meta["pitch_size_source"], meta["orientation"]) == (
        "Home Made",
        "assumed",
        "static_home_away",
    )
    assert meta["game_date"] == date(2018, 5, 20)
    info = [_rows(m, "match_information_wyscout")[0] for m in matches]
    assert info[0]["dateutc"] == datetime(2018, 5, 20, 18, 45, tzinfo=timezone.utc)
    assert [i["utc_offset"] for i in info] == ["+02:00", "+01:00"]
    assert [i["winner"] for i in info] == ["10", None]  # 0 names no team: a draw
    assert [i["duration_given"] for i in info] == ["Regular", "Regular"]
    assert (info[1]["groupName"], info[1]["venue"]) == (None, None)
    assert (info[0]["competition.name"], info[0]["competition.area.id"]) == ("Made league", None)  # area id 0
    teams = {r["team_id"]: r for r in _rows(matches[0], "teams_wyscout")}
    assert (teams["10"]["hasFormation"], teams["10"]["coachId"], teams["20"]["area.id"]) == (True, "501", "250")
    assert [r["ground"] for r in _rows(matches[1], "teams")] == ["home", "away"]


def test_t4_players_their_statistics_and_the_bench_player_with_no_record(match):
    players = {r["player_id"]: r for r in _rows(match, "players")}
    assert sorted(players) == ["101", "102", "103", "201", "202"]  # 299 has no record: no players row
    assert (players["101"]["is_goalkeeper"], players["101"]["is_goalkeeper_source"]) == (True, "native")
    assert (players["102"]["is_goalkeeper"], players["103"]["is_starter"]) == (False, False)
    assert (players["102"]["name"], players["102"]["position"]) == ("P. Made102", "FW")
    stats = {r["player_id"]: r for r in _rows(match, "players_wyscout")}
    assert sorted(stats) == ["101", "102", "103", "201", "202", "299"]
    assert (stats["299"]["formation_list"], stats["299"]["team_id"], stats["299"]["birthDate"]) == ("bench", "20", None)
    assert stats["102"]["goals"] == 2 and stats["103"]["goals"] is None  # the text null is null
    assert (stats["102"]["assists"], stats["101"]["assists"]) == (1, None)  # absent: null, not 0
    assert (stats["102"]["yellowCards"], stats["101"]["yellowCards"], stats["201"]["redCards"]) == (34, None, 88)
    assert stats["102"]["ownGoals"] == "2"  # a code as given: no count is claimed
    assert (stats["102"]["height"], stats["102"]["foot"], stats["101"]["height"]) == (None, None, 180.0)
    assert (stats["201"]["currentTeamId"], stats["101"]["currentNationalTeamId"]) == (None, None)
    assert (stats["202"]["birthArea.id"], stats["202"]["birthArea.alpha2code"]) == (None, None)
    assert stats["101"]["passportArea.id"] == "380"


def test_t4_substitutions_and_persons(matches):
    subs = _rows(matches[0], "substitutions_wyscout")
    assert [(s["team_id"], s["index"], s["playerIn"], s["playerOut"], s["assists"]) for s in subs] == [
        ("10", 0, "103", "102", 0),
        ("10", 1, None, "101", None),
    ]
    persons = {(r["person_kind"], r["person_id"]): r for r in _rows(matches[0], "persons")}
    assert sorted(persons) == [("coach", "501"), ("coach", "502"), ("referee", "601"), ("referee", "602")]
    assert (persons[("coach", "501")]["last_name"], persons[("coach", "502")]["last_name"]) == ("Coach501", None)
    assert (persons[("referee", "602")]["role"], persons[("referee", "602")]["short_name"]) == ("firstAssistant", None)
    assert persons[("coach", "501")]["team_id"] == "10" and persons[("referee", "601")]["team_id"] is None
    second = {(r["person_kind"], r["person_id"]) for r in _rows(matches[1], "persons")}
    assert second == {("coach", "501")}  # coachId 0 gives no person row


def test_t4_without_the_referees_file_each_referee_keeps_its_id_and_role(tmp_path):
    match = _read(tmp_path, referees=True, coaches=True)[0]
    persons = {(r["person_kind"], r["person_id"]): r for r in _rows(match, "persons")}
    assert (persons[("referee", "601")]["role"], persons[("referee", "601")]["last_name"]) == ("referee", None)
    assert persons[("coach", "501")]["short_name"] is None


def test_t6_a_referee_given_twice_keeps_its_first_role_and_sets_the_second_item_aside(tmp_path):
    # The public set gives one referee id twice in one match, with two roles (held: 11 ids in 9 matches).
    second = {"refereeId": 601, "role": "fourthOfficial"}
    match = _read(tmp_path, lambda f: f["matches"][0]["referees"].append(second))[0]
    referees = [r for r in _rows(match, "persons") if r["person_kind"] == "referee"]
    assert sorted((r["person_id"], r["role"]) for r in referees) == [("601", "referee"), ("602", "firstAssistant")]
    left = _rows(match, "left_out")
    assert [(r["source"], r["reason"], r["record_index"]) for r in left] == [
        ("wyscout_match_person", "key_held_twice", 4)
    ]
    assert json.loads(left[0]["record"]) == {"referees[2]": second}
    assert sorted(r["person_id"] for r in _rows(match, "persons_wyscout") if r["person_kind"] == "referee") == [
        "601",
        "602",
    ]


def test_t6_a_coach_of_both_teams_keeps_the_home_row_and_sets_the_away_item_aside(tmp_path):
    match = _read(tmp_path, lambda f: f["matches"][0]["teamsData"][str(AWAY)].update(coachId=501))[0]
    coaches = [(r["person_id"], r["team_id"]) for r in _rows(match, "persons") if r["person_kind"] == "coach"]
    assert coaches == [("501", "10")]
    left = _rows(match, "left_out")
    assert [(r["source"], r["reason"], r["record_index"]) for r in left] == [
        ("wyscout_match_person", "key_held_twice", 1)
    ]
    assert json.loads(left[0]["record"]) == {f"teamsData.{AWAY}.coachId": 501}
    assert _rows(match, "teams_wyscout")[1]["coachId"] == "501"  # the team's own value stays


def test_the_report_counts_no_unoriented_period(matches):
    assert [(m.report.unoriented_periods, m.report.unchecked_periods) for m in matches] == [(0, 0), (0, 0)]


# ---------------------------------------------------------------- T5


def test_t5_each_table_comes_back_from_parquet_equal(match, tmp_path):
    for name, table in match.tables.items():
        path = tmp_path / f"{name}.parquet"
        pq.write_table(table, path)
        back = pq.read_table(path)
        assert back.equals(table), name
        assert to_pandas(back).equals(to_pandas(table)), name


# ---------------------------------------------------------------- T6


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("matchPeriod", None, "no_period"),
        ("matchPeriod", "3H", "period_outside_domain"),
        ("eventSec", None, "no_time"),
        ("subEventId", 99, "type_outside_domain"),
        ("eventId", None, "type_outside_domain"),
        ("id", "x1", "id_not_integer"),
        ("teamId", 1.5, "id_not_integer"),
    ],
)
def test_t6_a_record_with_no_row_goes_whole_to_left_out(tmp_path, field, value, reason):
    def change(files):
        files["events"][2][field] = value  # event 3, an offside of the home team in the first half

    match = _read(tmp_path, change)[0]
    left = _rows(match, "left_out")
    assert [(r["source"], r["reason"], r["record_index"]) for r in left] == [("wyscout_events", reason, 2)]
    assert json.loads(left[0]["record"])["eventName"] == "Made event 6"
    assert "3" not in {r["event_id"] for r in _rows(match, "events")}


def test_t6_new_content_keeps_its_row_and_its_record(tmp_path):
    def change(files):
        files["events"][0]["madeField"] = 1
        files["events"][1]["positions"].append({"x": 1, "y": 1})
        files["matches"][0]["teamsData"][str(HOME)]["madeTeamField"] = 1
        files["players"][0]["madeField"] = 1

    match = _read(tmp_path, change)[0]
    left = [(r["source"], r["reason"], r["record_index"]) for r in _rows(match, "left_out")]
    assert len(left) == 4
    assert set(left) == {
        ("wyscout_matches", "undeclared_field", 0),
        ("wyscout_events", "undeclared_field", 0),
        ("wyscout_events", "undeclared_field", 1),
        ("wyscout_players", "undeclared_field", 0),
    }
    assert {"1", "2"} <= {r["event_id"] for r in _rows(match, "events")}


# ---------------------------------------------------------------- the pair and the selection


def test_an_event_of_a_match_not_held_is_a_damaged_pair_named_at_the_call(tmp_path):
    paths = _write(tmp_path, lambda f: f["events"].append(_event(8, 7777, "1H", 1.0, HOME, 101, 8, 85)))
    with pytest.raises(WyscoutFileError, match=r"events\.json: the file, field matchId: .*no match.*1: 7777"):
        read_wyscout_matches(paths["matches"], paths["events"], paths["players"], paths["teams"], paths["competitions"])


def test_a_match_with_no_event_is_a_damaged_pair_named_at_the_call(tmp_path):
    paths = _write(tmp_path, lambda f: f.update(events=[e for e in f["events"] if e["matchId"] != M2]))
    with pytest.raises(WyscoutFileError, match=r"matches\.json: the file, field wyId: .*no event.*1: 1002"):
        read_wyscout_matches(paths["matches"], paths["events"], paths["players"], paths["teams"], paths["competitions"])


def test_the_error_names_at_most_ten_ids(tmp_path):
    def change(files):
        files["events"].extend(_event(100 + i, 5000 + i, "1H", 1.0, HOME, 101, 8, 85) for i in range(12))

    paths = _write(tmp_path, change)
    with pytest.raises(WyscoutFileError, match=r"12: 5000, 5001, .*5009, \.\.\.$"):
        read_wyscout_matches(paths["matches"], paths["events"], paths["players"], paths["teams"], paths["competitions"])


def test_match_ids_selects_in_file_order_and_the_one_match_reader_is_its_one_id_case(tmp_path):
    paths = _write(tmp_path)
    picked = _read_all(paths, match_ids=["1002", 1001])
    assert [m.tables["metadata"].column("game_id")[0].as_py() for m in picked] == ["1001", "1002"]
    one = read_wyscout_match(
        paths["matches"],
        paths["events"],
        paths["players"],
        paths["teams"],
        paths["competitions"],
        match_id="1002",
        coaches_path=paths["coaches"],
        referees_path=paths["referees"],
    )
    assert all(one.tables[n].equals(picked[1].tables[n]) for n in one.tables)
    assert _read_all(paths, match_ids=[]) == []


@pytest.mark.parametrize(
    ("match_ids", "problem"),
    [
        (["1001", "1001"], "ids given twice: 1: 1001"),
        (["9"], "ids of no match of the file: 1: 9"),
        (["1.5"], "has no integer form"),
    ],
)
def test_a_wrong_match_id_raises_at_the_call(tmp_path, match_ids, problem):
    paths = _write(tmp_path)
    with pytest.raises(WyscoutFileError, match=problem):
        read_wyscout_matches(
            paths["matches"],
            paths["events"],
            paths["players"],
            paths["teams"],
            paths["competitions"],
            match_ids=match_ids,
        )


def test_a_bare_text_as_match_ids_is_a_type_error_before_any_file_is_read(tmp_path):
    paths = _write(tmp_path, lambda f: f.update(events='[{"id": 1, "cut'))  # a read would raise WyscoutFileError
    with pytest.raises(TypeError, match="not one text"):
        read_wyscout_matches(
            paths["matches"], paths["events"], paths["players"], paths["teams"], paths["competitions"], match_ids="1001"
        )


def test_a_file_that_does_not_parse_raises_at_the_call_naming_the_file(tmp_path):
    paths = _write(tmp_path, lambda f: f.update(referees='[{"wyId": 601, "shortName": "cut'))
    with pytest.raises(WyscoutFileError, match=r"referees\.json: the file, field the file: is not JSON"):
        read_wyscout_matches(
            paths["matches"],
            paths["events"],
            paths["players"],
            paths["teams"],
            paths["competitions"],
            referees_path=paths["referees"],
        )


# ---------------------------------------------------------------- damaged files, at the match's build


def _damaged(tmp_path: Path, change: Callable[[dict[str, Any]], None], pattern: str) -> None:
    paths = _write(tmp_path, change)
    found = read_wyscout_matches(
        paths["matches"], paths["events"], paths["players"], paths["teams"], paths["competitions"]
    )
    with pytest.raises(WyscoutFileError, match=pattern):
        list(found)


def test_a_team_of_an_event_that_is_not_a_team_of_its_match_is_a_damaged_file(tmp_path):
    _damaged(tmp_path, lambda f: f["events"][0].update(teamId=30), r"events\.json: record 0, field teamId")


def test_a_date_whose_instant_is_not_dateutc_is_a_damaged_file(tmp_path):
    _damaged(
        tmp_path,
        lambda f: f["matches"][0].update(date="May 20, 2018 at 8:45:00 PM GMT+1"),
        r"matches\.json: record 0, field date",
    )


def test_a_duration_that_is_not_the_periods_of_the_events_is_a_damaged_file(tmp_path):
    _damaged(tmp_path, lambda f: f["matches"][0].update(duration="ExtraTime"), r"field duration: 'ExtraTime' is not")


def test_a_team_with_no_record_in_the_teams_file_is_a_damaged_file(tmp_path):
    _damaged(tmp_path, lambda f: f["teams"].pop(1), r"field teamsData\.20\.teamId: is no team of the teams file")


def test_an_event_with_no_id_is_a_damaged_file(tmp_path):
    _damaged(tmp_path, lambda f: f["events"][0].update(id=None), r"events\.json: record 0, field id: has no value")


def test_a_competition_with_no_record_in_the_competitions_file_is_a_damaged_file(tmp_path):
    _damaged(
        tmp_path,
        lambda f: f["matches"][0].update(competitionId=901),
        r"matches\.json: record 0, field competitionId: is no competition of the competitions file",
    )


@pytest.mark.parametrize("name", ["players", "teams", "competitions", "coaches", "referees"])
def test_an_id_held_twice_in_a_shared_file_is_a_damaged_file(tmp_path, name):
    def change(files):
        files[name].append(dict(files[name][0]))

    paths = _write(tmp_path, change)
    with pytest.raises(WyscoutFileError, match=rf"{name}\.json: record \d+, field wyId: .* is held twice \(record 0\)"):
        _read_all(paths)


def test_an_eventsec_that_is_not_a_number_is_a_damaged_file(tmp_path):
    _damaged(
        tmp_path,
        lambda f: f["events"][1].update(eventSec="10.5"),
        r"record 1, field eventSec: '10\.5' does not read as its kind",
    )


def test_a_player_id_held_twice_in_a_match_fails_the_key_check(tmp_path):
    def change(files):
        files["matches"][0]["teamsData"][str(HOME)]["formation"]["bench"].append(_item(101))

    paths = _write(tmp_path, change)
    with pytest.raises(IngestCheckError):
        _read_all(paths)


def test_each_match_s_records_leave_the_prepared_files_as_it_is_given(tmp_path):
    from silly_kicks.ingest.wyscout import _map
    from silly_kicks.ingest.wyscout._read import read_records

    paths = _write(tmp_path)
    prepared = _map.prepare(
        *(read_records(paths[n], f"wyscout_{n}") for n in ("matches", "events", "players", "teams", "competitions"))
    )
    assert sorted(prepared.events) == ["1001", "1002"]
    _map.map_match(prepared, 0)
    assert sorted(prepared.events) == ["1002"]


def test_an_event_id_written_as_a_whole_decimal_reads_as_its_integer(tmp_path):
    def change(files):
        files["events"][0].update(id=1.0, teamId=10.0, playerId=102.0)

    match = _read(tmp_path, change)[0]
    first = _rows(match, "events")[0]
    assert (first["event_id"], first["team_id"], first["player_id"]) == ("1", "10", "102")
    assert match.tables["left_out"].num_rows == 0
