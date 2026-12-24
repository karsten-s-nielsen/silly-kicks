"""StatsBomb events and 360 end to end on the delivered fixtures: T1-T6, T9, T11 and the damaged-file cases (ADR-142).

The fixtures are StatsBomb open data as delivered (``tests/datasets/statsbomb``: three event files and the 360 slice).
They hold no match object and no lineups file, so each test writes one with made values: the team ids are the
fixture's own, each name and each other id is made.
"""

from __future__ import annotations

import copy
import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import assert_key, assert_schema, table_id_violations, to_pandas
from silly_kicks.ingest._instants import DATE_TIME_PRECISIONS
from silly_kicks.ingest._json_values import clock_us
from silly_kicks.ingest.schema import common_tables, declared_schemas, field_domain
from silly_kicks.ingest.statsbomb import StatsbombFileError, read_statsbomb_match
from silly_kicks.ingest.statsbomb._event_paths import EVENT_PATHS, SHOT_FREEZE_FRAME_PATHS, TACTICS_LINEUP_PATHS
from silly_kicks.ingest.statsbomb._map import DECLARED_LINEUP_TEAM, DECLARED_MATCH, to_cdf
from silly_kicks.ingest.statsbomb._tables import EVENTS_HELD_PATHS
from tests.ingest._written_text import write_date_time

SB = Path(__file__).resolve().parents[2] / "datasets" / "statsbomb"
EVENTS_7298 = SB / "raw" / "events" / "7298.json"
SIXTY = SB / "three-sixty"
HOME, AWAY = 746, 971  # the teams of 7298: the first Starting XI event is the home team's

DECLARED = {t.name: t for t in declared_schemas()}


def _made_match(home: int = HOME, away: int = AWAY, match_id: int = 7298, **extra: Any) -> dict[str, Any]:
    country = {"id": 1, "name": "Made Land"}
    match: dict[str, Any] = {
        "match_id": match_id,
        "match_date": "2019-06-07",
        "kick_off": "21:00:00.000",
        "competition": {"competition_id": 72, "country_name": "Made Land", "competition_name": "Made Cup"},
        "season": {"season_id": 30, "season_name": "2019"},
        "home_team": {
            "home_team_id": home,
            "home_team_name": "Home Made",
            "home_team_gender": "female",
            "home_team_group": None,
            "country": country,
            "managers": [{"id": 501, "name": "Made Coach", "nickname": None, "dob": "1970-01-02", "country": country}],
        },
        "away_team": {
            "away_team_id": away,
            "away_team_name": "Away Made",
            "away_team_gender": "female",
            "away_team_group": None,
            "country": None,
            "managers": [{"id": 502, "name": "Made Other", "nickname": "Mo", "dob": None, "country": None}],
        },
        "home_score": 2,
        "away_score": 1,
        "attendance": 1000,
        "behind_closed_doors": False,
        "neutral_ground": True,
        "collection_status": "Complete",
        "play_status": "Normal",
        "match_status": "available",
        "match_status_360": "unscheduled",
        "last_updated": "2020-07-29T05:00",
        "last_updated_360": None,
        "metadata": {"data_version": "1.1.0", "shot_fidelity_version": "2", "xy_fidelity_version": "2"},
        "match_week": 1,
        "competition_stage": {"id": 1, "name": "Group Stage"},
        "stadium": {"id": 7, "name": "Made Park", "country": country},
        "referee": {"id": 900, "name": "Made Referee", "country": country},
    }
    match.update(extra)
    return match


def _write(path: Path, document: object) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _events() -> list[dict[str, Any]]:
    return json.loads(EVENTS_7298.read_text(encoding="utf-8"))


def _starting_xi(events: list[dict[str, Any]]) -> dict[int, list[int]]:
    return {
        e["team"]["id"]: [p["player"]["id"] for p in e["tactics"]["lineup"]]
        for e in events
        if e["type"]["name"] == "Starting XI"
    }


def _made_lineups(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A lineups file for 7298 with made values: the Starting XI players plus one made substitute per team."""
    teams = []
    for team_id, players in _starting_xi(events).items():
        lineup = [
            {
                "player_id": pid,
                "player_name": f"Made Player {pid}",
                "player_nickname": None,
                "jersey_number": i + 1,
                "country": {"id": 1, "name": "Made Land"},
                "cards": [],
                "positions": [
                    {
                        "position_id": 1 if i == 0 else 10,
                        "position": "Goalkeeper" if i == 0 else "Center Midfield",
                        "from": "00:00",
                        "to": None,
                        "from_period": 1,
                        "to_period": None,
                        "start_reason": "Starting XI",
                        "end_reason": "Final Whistle",
                    }
                ],
            }
            for i, pid in enumerate(players)
        ]
        lineup.append(
            {
                "player_id": team_id * 1000 + 99,
                "player_name": "Made Substitute",
                "player_nickname": None,
                "jersey_number": 30,
                "country": None,
                "cards": [{"time": "88:12", "card_type": "Yellow Card", "reason": "Foul Committed", "period": 2}],
                "positions": [],
                "stats": {"goals": 0, "assists": 0, "own_goals": 0},
            }
        )
        teams.append(
            {
                "team_id": team_id,
                "team_name": "Home Made" if team_id == HOME else "Away Made",
                "lineup": lineup,
                "formations": [{"period": 1, "timestamp": "00:00:00.000", "reason": "Starting XI", "formation": 433}],
                "events": [],
            }
        )
    return teams


@pytest.fixture(scope="module")
def match(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sb")
    events = _events()
    return read_statsbomb_match(
        _write(folder / "match.json", _made_match()),
        EVENTS_7298,
        lineups_path=_write(folder / "lineups.json", _made_lineups(events)),
    )


@pytest.fixture(scope="module")
def sixty(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sb360")
    events = json.loads((SIXTY / "events.json").read_text(encoding="utf-8"))
    home, away = sorted({e["team"]["id"] for e in events})
    made = _made_match(home=home, away=away, match_id=3893795)
    return read_statsbomb_match(
        _write(folder / "m.json", made), SIXTY / "events.json", three_sixty_path=SIXTY / "frames.json"
    )


def _read(tmp_path: Path, events: list[dict[str, Any]], **kwargs: Any):
    match = kwargs.pop("match", _made_match())
    return read_statsbomb_match(_write(tmp_path / "m.json", match), _write(tmp_path / "e.json", events), **kwargs)


def _small() -> list[dict[str, Any]]:
    """The two Starting XI events and the first pass of each team in 7298."""
    events = _events()
    xi = [e for e in events if e["type"]["name"] == "Starting XI"]
    passes = [next(e for e in events if e["type"]["name"] == "Pass" and e["team"]["id"] == t) for t in (HOME, AWAY)]
    return copy.deepcopy([*xi, *passes])


# ------------------------------------------------------------------------------------- T1, T2, T9, T11


@pytest.mark.parametrize("fixture", ["match", "sixty"])
def test_t1_t9_t11_each_table_has_its_schema_its_key_and_its_id_forms(fixture, request):
    tables = request.getfixturevalue(fixture).tables
    for name, table in tables.items():
        assert_schema(table, DECLARED[name])
        assert_key(table, DECLARED[name])
        assert table_id_violations(table, DECLARED[name], "statsbomb") == {}


def test_each_table_of_the_match_is_written(match):
    rows = match.report.rows_written
    for name in (
        "events",
        "events_statsbomb",
        "shot_freeze_frame_players_statsbomb",
        "tactics_lineup_players_statsbomb",
        "players",
        "players_statsbomb",
        "player_positions_statsbomb",
        "player_cards_statsbomb",
        "team_formations_statsbomb",
        "persons",
        "persons_statsbomb",
        "teams_statsbomb",
        "match_information_statsbomb",
    ):
        assert rows[name] > 0, name
    assert rows["tracking"] == rows["tracking_repeats"] == rows["officials_tracking"] == rows["tracking_absent"] == 0
    assert rows["tracking_unidentified"] == 0  # each player by its own id: no list swap


def test_the_360_slice_writes_its_players_and_areas(sixty):
    assert sixty.report.rows_written["freeze_frames_statsbomb"] == 103
    assert sixty.report.rows_written["visible_areas_statsbomb"] == 36  # 10 + 10 + 14 + 12 + 14 + 12 values / 2
    states = sixty.tables["three_sixty_frames_statsbomb"]["visible_area_state"].to_pylist()
    assert states == ["published"] * 6
    assert sixty.report.left_out == {}


# ----------------------------------------------------------------------------------------------- T3


def _leaf_paths(value: object, prefix: str = "") -> set[str]:
    if isinstance(value, dict):
        return set().union(*(_leaf_paths(v, f"{prefix}.{k}" if prefix else k) for k, v in value.items()))
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return {f"{prefix}[]." + p for item in value for p in _leaf_paths(item)}
    return {prefix}


@pytest.mark.parametrize("name", ["3754058", "7298", "7584"])
def test_t3_each_field_path_of_each_fixture_event_has_a_column(name):
    declared = {p for p, *_ in EVENT_PATHS}
    declared |= {f"shot.freeze_frame[].{p}" for p, *_ in SHOT_FREEZE_FRAME_PATHS}
    declared |= {f"tactics.lineup[].{p}" for p, *_ in TACTICS_LINEUP_PATHS}
    events = json.loads((SB / "raw" / "events" / f"{name}.json").read_text(encoding="utf-8"))
    found = set().union(*(_leaf_paths(e) for e in events))
    assert found - declared == set()


def test_t3_events_and_events_statsbomb_share_no_path():
    held = set(EVENTS_HELD_PATHS)
    provider = {c for c in DECLARED["events_statsbomb"].schema.names} - {"game_id", "event_id", "copy_index"}
    assert held & provider == set()
    assert {p for p, *_ in EVENT_PATHS} <= held | provider


def test_t3_each_record_is_a_row(match, sixty):
    assert match.report.rows_written["events"] == len(_events())
    assert match.report.left_out == {}
    assert match.report.records_read == len(_events()) + 2 + 1  # events, 2 lineups teams, the match object
    assert sixty.report.rows_written["events"] == 6


def test_t3_the_declared_match_and_lineups_structures_hold_each_made_field():
    from silly_kicks.ingest._json_fields import undeclared

    assert not undeclared(_made_match(), DECLARED_MATCH)
    for team in _made_lineups(_events()):
        assert not undeclared(team, DECLARED_LINEUP_TEAM)


# ----------------------------------------------------------------------------------------------- T4


def _row(table: pa.Table, column: str, value: object) -> dict[str, Any]:
    rows = [r for r in table.to_pylist() if r[column] == value]
    assert len(rows) == 1
    return rows[0]


def test_t4_the_affine_scales_centres_and_negates_y():
    assert to_cdf(0.0, 0.0) == (-52.5, 34.0)
    assert to_cdf(120.0, 80.0) == (52.5, -34.0)
    assert to_cdf(60.0, 40.0) == (0.0, 0.0)


def test_t4_a_home_event_maps_as_given_and_an_away_event_is_reflected(match):
    events = match.tables["events"]
    source = {e["id"]: e for e in _events()}
    checked = {HOME: 0, AWAY: 0}
    for row in events.to_pylist():
        record = source[row["event_id"]]
        if "location" not in record or record["type"]["name"] == "Starting XI":
            continue
        x, y = to_cdf(*record["location"][:2])
        sign = 1.0 if record["team"]["id"] == HOME else -1.0
        assert (row["x"], row["y"]) == pytest.approx((sign * x, sign * y), abs=0)
        checked[record["team"]["id"]] += 1
    assert min(checked.values()) > 1000  # non-vacuous: each side holds many positions


def test_t4_the_end_location_is_the_record_s_end_location(match):
    record = next(e for e in _events() if e["type"]["name"] == "Shot" and e["team"]["id"] == AWAY)
    row = _row(match.tables["events"], "event_id", record["id"])
    x, y = to_cdf(*record["shot"]["end_location"][:2])
    assert (row["end_x"], row["end_y"]) == (0.0 - x, 0.0 - y)


def test_t4_time_type_and_codes_equal_the_source(match):
    source = {e["id"]: e for e in _events()}
    for row in match.tables["events"].to_pylist()[:500]:
        record = source[row["event_id"]]
        given = clock_us(record["timestamp"])
        assert given is not None
        assert row["timestamp"] == timedelta(microseconds=given)
        assert row["period_id"] == record["period"]
        assert row["type"] == record["type"]["name"]
        assert row["team_id"] == str(record["team"]["id"])
        assert row["sequence"] == record["index"] - 1  # 7298 holds each record in index order


def test_t4_the_provider_fields_keep_their_kinds(match):
    shot = next(e for e in _events() if e["type"]["name"] == "Shot")
    row = _row(match.tables["events_statsbomb"], "event_id", shot["id"])
    assert row["shot.statsbomb_xg"] == shot["shot"]["statsbomb_xg"]
    assert row["related_events"] == shot["related_events"]
    assert row["duration"] == timedelta(microseconds=round(shot["duration"] * 1_000_000))
    assert row["type.id"] == str(shot["type"]["id"])
    assert row["index"] == shot["index"]


def test_t4_a_formation_is_its_integer_text(match):
    formations = {f for f in match.tables["events_statsbomb"]["tactics.formation"].to_pylist() if f is not None}
    assert formations >= {"433", "352"}
    assert match.tables["team_formations_statsbomb"]["formation"].to_pylist() == ["433", "433"]


def test_t4_a_shot_freeze_frame_is_reflected_as_its_event(match):
    shot = next(e for e in _events() if e["type"]["name"] == "Shot" and e["team"]["id"] == AWAY)
    rows = [r for r in match.tables["shot_freeze_frame_players_statsbomb"].to_pylist() if r["event_id"] == shot["id"]]
    assert len(rows) == len(shot["shot"]["freeze_frame"]) > 0
    for row, item in zip(rows, shot["shot"]["freeze_frame"], strict=True):
        x, y = to_cdf(*item["location"])
        assert (row["x"], row["y"]) == (0.0 - x, 0.0 - y)
        assert row["teammate"] == item["teammate"]
        assert row["player.id"] == str(item["player"]["id"])


def test_t4_the_360_positions_follow_the_event_team(sixty):
    frames = json.loads((SIXTY / "frames.json").read_text(encoding="utf-8"))
    events = {e["id"]: e for e in json.loads((SIXTY / "events.json").read_text(encoding="utf-8"))}
    home = min(e["team"]["id"] for e in events.values())
    areas = sixty.tables["visible_areas_statsbomb"].to_pylist()
    players = sixty.tables["freeze_frames_statsbomb"].to_pylist()
    for frame in frames:
        sign = 1.0 if events[frame["event_uuid"]]["team"]["id"] == home else -1.0
        mine = [a for a in areas if a["event_id"] == frame["event_uuid"]]
        flat = frame["visible_area"]
        assert [(a["x"], a["y"]) for a in mine] == [
            tuple(sign * v for v in to_cdf(flat[i], flat[i + 1])) for i in range(0, len(flat), 2)
        ]
        mine_players = [p for p in players if p["event_id"] == frame["event_uuid"]]
        assert [(p["actor"], p["keeper"], p["teammate"]) for p in mine_players] == [
            (f["actor"], f["keeper"], f["teammate"]) for f in frame["freeze_frame"]
        ]
    assert {1.0, -1.0} == {1.0 if e["team"]["id"] == home else -1.0 for e in events.values()}  # both sides read


def test_t4_metadata_teams_and_match_information(match):
    meta = match.tables["metadata"].to_pylist()[0]
    assert (meta["game_id"], meta["home_team_id"], meta["away_team_id"]) == ("7298", "746", "971")
    assert (meta["pitch_length"], meta["pitch_width"], meta["pitch_size_source"]) == (105.0, 68.0, "assumed")
    info = match.tables["match_information_statsbomb"].to_pylist()[0]
    assert (info["xy_fidelity_version"], info["shot_fidelity_version"], info["data_version"]) == (2, 2, "1.1.0")
    assert info["stadium_name"] == "Made Park"
    assert info["kick_off"] == timedelta(hours=21)  # the time of day as given, from midnight
    assert info["last_updated"] == datetime(2020, 7, 29, 5, 0)  # written to the minute: seconds 0, no zone
    assert info["last_updated_360"] is None
    assert info["last_updated_precision"] == "minute"  # the precision as written, kept beside the value
    assert info["last_updated_360_precision"] is None  # null where the field is null
    stamps = match.tables["match_information_statsbomb"].schema
    assert stamps.field("last_updated").type == stamps.field("last_updated_360").type == pa.timestamp("us")
    for name in ("last_updated_precision", "last_updated_360_precision"):
        assert stamps.field(name).type == pa.string()
        assert field_domain(stamps.field(name)) == frozenset(DATE_TIME_PRECISIONS)
    periods = match.tables["periods"].to_pylist()
    assert [p["period_id"] for p in periods] == [1, 2]
    assert {p["home_attacks_right"] for p in periods} == {None}
    assert {p["zero_source"] for p in periods} == {"period_clock"}
    assert match.report.unoriented_periods == 0  # event positions in the acting team's direction: not counted


def test_t4_lineups_starters_keepers_and_lists(match):
    players = match.tables["players"].to_pylist()
    xi = {str(p) for ps in _starting_xi(_events()).values() for p in ps}
    assert {p["player_id"] for p in players if p["is_starter"]} == xi
    assert {p["player_id"] for p in players if not p["is_starter"]} == {f"{HOME}099", f"{AWAY}099"}
    assert sum(p["is_goalkeeper"] for p in players) == 2
    cards = match.tables["player_cards_statsbomb"].to_pylist()
    assert [(c["time"], c["period"]) for c in cards] == [(timedelta(minutes=88, seconds=12), 2)] * 2
    positions = match.tables["player_positions_statsbomb"].to_pylist()
    assert {(p["from"], p["to"]) for p in positions} == {(timedelta(0), None)}
    formations = match.tables["team_formations_statsbomb"].to_pylist()
    assert {f["timestamp"] for f in formations} == {timedelta(0)}


def test_t4_persons_hold_the_managers_and_the_referee(match):
    persons = {(p["person_kind"], p["person_id"], p["team_id"]) for p in match.tables["persons"].to_pylist()}
    assert persons == {("coach", "501", "746"), ("coach", "502", "971"), ("referee", "900", None)}
    extra = {p["person_id"]: p for p in match.tables["persons_statsbomb"].to_pylist()}
    assert extra["501"]["birth_date"].isoformat() == "1970-01-02"
    assert extra["502"]["nickname"] == "Mo"


def test_a_referee_and_a_manager_with_one_number_are_two_persons(tmp_path):
    made = _made_match(referee={"id": 501, "name": "Made Referee", "country": None})
    match = _read(tmp_path, _small(), match=made)
    kinds = sorted(p["person_kind"] for p in match.tables["persons"].to_pylist() if p["person_id"] == "501")
    assert kinds == ["coach", "referee"]


def test_a_manager_whose_each_field_is_null_gives_no_person(tmp_path):
    made = _made_match()
    made["away_team"]["managers"] = [{"id": None, "name": None, "nickname": None, "dob": None, "country": None}]
    match = _read(tmp_path, _small(), match=made)
    assert ("coach", AWAY) not in {(p["person_kind"], p["team_id"]) for p in match.tables["persons"].to_pylist()}
    assert match.report.left_out == {}  # an absent manager (held 0), not a record with no key


def test_a_referee_whose_each_field_is_null_gives_no_person(tmp_path):
    made = _made_match(referee={"id": None, "name": None, "country": None})
    match = _read(tmp_path, _small(), match=made)
    assert "referee" not in match.tables["persons"]["person_kind"].to_pylist()
    assert match.report.left_out == {}  # an absent referee, not a record with no key (held: 2 pining matches)


def test_a_whole_float_count_reads_as_its_integer_and_a_fraction_is_a_damaged_file(tmp_path):
    """Held: 18 pining match objects give ``attendance`` as a whole float."""
    match = _read(tmp_path, _small(), match=_made_match(attendance=8157.0))
    assert match.tables["match_information_statsbomb"]["attendance"].to_pylist() == [8157]
    with pytest.raises(StatsbombFileError, match=r"attendance: 8157.5 does not read as its kind"):
        _read(tmp_path, _small(), match=_made_match(attendance=8157.5))


@pytest.mark.parametrize(
    ("written", "read", "precision"),
    [
        ("2020-07-29T05:00", datetime(2020, 7, 29, 5, 0), "minute"),  # held: 259 open and 0 pining last_updated values
        (
            "2021-06-11T19:47:11.274",
            datetime(2021, 6, 11, 19, 47, 11, 274000),
            "fraction_3",
        ),  # held: 125 open, 9 pining
        (
            "2025-02-20T11:41:45.243252",
            datetime(2025, 2, 20, 11, 41, 45, 243252),
            "fraction_6",
        ),  # 3,577 open, 318 pining
        ("2020-07-29T05:00:00", datetime(2020, 7, 29, 5, 0), "second"),  # made: the same value written to the second
    ],
)
def test_each_held_form_of_last_updated_reads_as_a_date_and_time_with_no_zone(tmp_path, written, read, precision):
    match = _read(tmp_path, _small(), match=_made_match(last_updated=written, last_updated_360=written))
    (info,) = match.tables["match_information_statsbomb"].to_pylist()
    assert info["last_updated"] == info["last_updated_360"] == read
    assert info["last_updated"].tzinfo is None
    assert info["last_updated_precision"] == info["last_updated_360_precision"] == precision
    assert write_date_time(info["last_updated"], info["last_updated_precision"]) == written  # rebuilt as written


@pytest.mark.parametrize(
    "written", ["2020-07-29T05:00Z", "2020-07-29T05:00:00+02:00", "2020-07-29", "2020-07-29 05:00"]
)
def test_a_last_updated_outside_the_no_zone_form_is_a_damaged_file(tmp_path, written):
    """Held 0: no StatsBomb ``last_updated`` states a zone or has another form."""
    with pytest.raises(StatsbombFileError, match=r"last_updated: .* does not read as its kind"):
        _read(tmp_path, _small(), match=_made_match(last_updated=written))


def test_a_person_with_a_name_and_no_id_goes_whole_to_left_out_as_no_key(tmp_path):
    manager = {"id": None, "name": "Made Coach", "nickname": None, "dob": None, "country": None}
    made = _made_match(referee={"id": None, "name": "Made Referee", "country": None})
    made["away_team"]["managers"] = [manager]
    match = _read(tmp_path, _small(), match=made)
    assert match.report.left_out == {"no_key": 2}
    left = match.tables["left_out"].to_pylist()
    assert {r["source"] for r in left} == {"statsbomb_match_person"}
    assert [(r["record_index"], json.loads(r["record"])) for r in left] == [
        (1, {"away_team.managers[0]": manager}),
        (2, {"referee": made["referee"]}),
    ]
    persons = {(p["person_kind"], p["person_id"]) for p in match.tables["persons"].to_pylist()}
    assert persons == {("coach", "501")}
    assert match.report.rows_written["events"] == len(_small())  # the match reads


# ----------------------------------------------------------------------------------------------- T5


def test_t5_each_table_comes_back_from_parquet_equal(match, sixty, tmp_path):
    for source in (match, sixty):
        for name, table in source.tables.items():
            path = tmp_path / f"{name}.parquet"
            pq.write_table(table, path)
            assert pq.read_table(path).equals(table), name
            assert to_pandas(table).shape == (table.num_rows, table.num_columns)


# ----------------------------------------------------------------------------------------------- T6


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda e: e.pop("period"), "no_period"),
        (lambda e: e.pop("timestamp"), "no_time"),
        (lambda e: e.update(period=6), "period_outside_domain"),
        (lambda e: e["type"].update(name="Made Type"), "type_outside_domain"),
        (lambda e: e.pop("type"), "type_outside_domain"),
        (lambda e: e["team"].update(id="9x"), "id_not_integer"),
        (lambda e: e["tactics"].update(formation="4-3-3"), "id_not_integer"),
    ],
)
def test_t6_a_record_with_no_row_goes_whole_to_left_out(tmp_path, change, reason):
    events = _small()
    change(events[0])
    match = _read(tmp_path, events)
    assert match.report.left_out == {reason: 1}
    left = match.tables["left_out"].to_pylist()[0]
    assert (left["reason"], left["record_index"], left["source"]) == (reason, 0, "statsbomb_events")
    assert json.loads(left["record"]) == events[0]
    assert match.report.rows_written["events"] == len(events) - 1


def test_t6_new_content_keeps_its_row_and_its_record(tmp_path):
    events = _small()
    events[2]["pass"]["made_new_field"] = 1
    events[0]["tactics"]["lineup"][0]["made_new_field"] = True
    match = _read(tmp_path, events)
    assert match.report.left_out == {"undeclared_field": 2}
    assert match.report.rows_written["events"] == len(events)


def test_t6_a_new_field_of_the_match_object_is_kept_whole(tmp_path):
    match = _read(tmp_path, _small(), match=_made_match(made_new_field=1))
    assert match.report.left_out == {"undeclared_field": 1}
    assert match.tables["left_out"]["source"].to_pylist() == ["statsbomb_match"]


# ----------------------------------------------------------------------------------------- the reads


def test_a_gzip_events_file_reads_as_the_plain_file(tmp_path, match):
    gz = tmp_path / "events.json.gz"
    gz.write_bytes(gzip.compress(EVENTS_7298.read_bytes()))
    again = read_statsbomb_match(_write(tmp_path / "m.json", _made_match()), gz)
    assert again.tables["events"].equals(match.tables["events"])


def test_a_match_id_reads_in_each_spelling_of_its_integer_form(tmp_path):
    listed = [[7298.0, _made_match(match_id=7298.0)], [1, _made_match(match_id=1)]]  # type: ignore[arg-type]
    match = read_statsbomb_match(_write(tmp_path / "list.json", listed), EVENTS_7298, match_id="7298")
    assert match.tables["metadata"]["game_id"].to_pylist() == ["7298"]


def test_a_pair_whose_id_is_not_its_match_s_is_a_damaged_file(tmp_path):
    listed = [[1, _made_match()]]
    with pytest.raises(StatsbombFileError, match="is not its pair's id"):
        read_statsbomb_match(_write(tmp_path / "list.json", listed), EVENTS_7298, match_id="7298")


def test_a_match_list_gives_the_match_of_its_id(tmp_path):
    listed = [[7298, _made_match()], [1, _made_match(match_id=1)]]
    match = read_statsbomb_match(_write(tmp_path / "list.json", listed), EVENTS_7298, match_id="7298")
    assert match.tables["metadata"]["game_id"].to_pylist() == ["7298"]
    with pytest.raises(StatsbombFileError, match="give the match_id"):
        read_statsbomb_match(tmp_path / "list.json", EVENTS_7298)


@pytest.mark.parametrize("name", ["synthetic_gk_sub", "synthetic_gk_sub_halftime"])
def test_an_event_with_no_id_is_a_damaged_file_named_in_the_error(tmp_path, name):
    events = SB / "raw" / "events" / f"{name}.json"
    made = _made_match(home=100, away=200, match_id=1)
    with pytest.raises(StatsbombFileError, match=rf"{name}\.json: record 0, field id: has no value"):
        read_statsbomb_match(_write(tmp_path / "m.json", made), events)


@pytest.mark.parametrize(
    ("raw", "problem"),
    [(b"\x1f\x8b\x08damaged", "does not read"), (b"[{]", "is not JSON"), (b'{"id": 1}', "list of objects")],
)
def test_an_events_file_that_does_not_read_is_a_damaged_file(tmp_path, raw, problem):
    path = tmp_path / "e.json"
    path.write_bytes(raw)
    with pytest.raises(StatsbombFileError, match=problem):
        read_statsbomb_match(_write(tmp_path / "m.json", _made_match()), path)


def test_an_event_with_two_end_locations_is_a_damaged_file(tmp_path):
    events = _small()
    events[2]["carry"] = {"end_location": [1.0, 2.0]}
    with pytest.raises(StatsbombFileError, match="second end location"):
        _read(tmp_path, events)


def test_a_team_of_another_match_is_a_damaged_file(tmp_path):
    events = _small()
    events[2]["team"]["id"] = 12345
    with pytest.raises(StatsbombFileError, match="is not a team of the match"):
        _read(tmp_path, events)


def test_a_home_team_with_no_event_is_another_match(tmp_path):
    events = [e for e in _small() if e["team"]["id"] == AWAY]
    with pytest.raises(StatsbombFileError, match="no team of the events"):
        _read(tmp_path, events)


def _frames() -> list[dict[str, Any]]:
    return json.loads((SIXTY / "frames.json").read_text(encoding="utf-8"))


def _sixty_events() -> list[dict[str, Any]]:
    return json.loads((SIXTY / "events.json").read_text(encoding="utf-8"))


def _sixty(tmp_path: Path, frames: list[dict[str, Any]], events: list[dict[str, Any]] | None = None):
    """The 360 slice with the frames (and events) given; the match object holds the slice's two teams."""
    home, away = sorted({e["team"]["id"] for e in _sixty_events()})
    return read_statsbomb_match(
        _write(tmp_path / "m.json", _made_match(home=home, away=away, match_id=3893795)),
        _write(tmp_path / "e.json", _sixty_events() if events is None else events),
        three_sixty_path=_write(tmp_path / "f.json", frames),
    )


def _of(table: pa.Table, event_id: str) -> list[dict[str, Any]]:
    return [row for row in table.to_pylist() if row["event_id"] == event_id]


@pytest.mark.parametrize(
    "change",
    [
        lambda area: area[:-1],  # an odd count of values
        lambda area: ["a", *area[1:]],  # a text
        lambda area: [None, *area[1:]],  # a null
        lambda area: [True, *area[1:]],  # a JSON true
        lambda area: {"x": area[0]},  # not a list
    ],
)
def test_a_malformed_360_area_keeps_its_frame_and_goes_to_left_out(tmp_path, change):
    """ADR-054/055: the released path keeps a published malformed area apart from no area; so does this one."""
    frames = _frames()
    frames[0]["visible_area"] = change(frames[0]["visible_area"])
    match = _sixty(tmp_path, frames)
    event_id = frames[0]["event_uuid"]
    assert [r["visible_area_state"] for r in _of(match.tables["three_sixty_frames_statsbomb"], event_id)] == [
        "malformed"
    ]
    assert _of(match.tables["visible_areas_statsbomb"], event_id) == []
    assert len(_of(match.tables["freeze_frames_statsbomb"], event_id)) == len(frames[0]["freeze_frame"])
    assert match.report.left_out == {"value_not_of_kind": 1}
    (left,) = match.tables["left_out"].to_pylist()
    assert (left["source"], left["record_index"]) == ("statsbomb_three_sixty", 0)
    assert json.loads(left["record"]) == frames[0]


@pytest.mark.parametrize(
    ("area", "state", "points"),
    [([], "empty", 0), (None, "absent", 0), ("pop", "absent", 0), ([60.0, 40.0], "published", 1)],
)
def test_each_360_area_state_is_its_own_value(tmp_path, area, state, points):
    frames = _frames()
    if area == "pop":
        frames[0].pop("visible_area")
    else:
        frames[0]["visible_area"] = area
    match = _sixty(tmp_path, frames)
    event_id = frames[0]["event_uuid"]
    assert [r["visible_area_state"] for r in _of(match.tables["three_sixty_frames_statsbomb"], event_id)] == [state]
    assert len(_of(match.tables["visible_areas_statsbomb"], event_id)) == points
    assert match.report.left_out == {}


def test_a_360_frame_with_no_players_and_no_area_keeps_its_row(tmp_path):
    frames = _frames()
    frames[0].update(freeze_frame=[], visible_area=[])
    match = _sixty(tmp_path, frames)
    assert match.report.rows_written["three_sixty_frames_statsbomb"] == len(frames)
    assert _of(match.tables["freeze_frames_statsbomb"], frames[0]["event_uuid"]) == []


@pytest.mark.parametrize("cause", ["no_such_event", "event_left_out"])
def test_a_360_frame_of_an_event_with_no_row_goes_to_left_out(tmp_path, cause):
    """The released path counts such frames and never refuses the match (3 of 22 open matches)."""
    frames, events = _frames(), _sixty_events()
    if cause == "no_such_event":
        frames[0]["event_uuid"] = "made-uuid"
        expected = {"reference_not_held": 1}
    else:
        next(e for e in events if e["id"] == frames[0]["event_uuid"])["type"]["name"] = "Made Type"
        expected = {"reference_not_held": 1, "type_outside_domain": 1}
    match = _sixty(tmp_path, frames, events)
    assert match.report.left_out == expected
    assert match.report.rows_written["three_sixty_frames_statsbomb"] == len(frames) - 1
    left = next(r for r in match.tables["left_out"].to_pylist() if r["reason"] == "reference_not_held")
    assert (left["source"], left["record_index"], json.loads(left["record"])) == (
        "statsbomb_three_sixty",
        0,
        frames[0],
    )


def test_a_second_360_frame_of_one_event_goes_to_left_out(tmp_path):
    frames = _frames()
    frames.append(copy.deepcopy(frames[0]))
    for player in frames[-1]["freeze_frame"]:
        player["location"] = [1.0, 1.0]  # the direction comes from the first record, not from this one
    match = _sixty(tmp_path, frames)
    assert match.report.left_out == {"key_held_twice": 1}
    assert match.report.rows_written["three_sixty_frames_statsbomb"] == len(frames) - 1
    assert match.report.rows_written["freeze_frames_statsbomb"] == 103
    plain = _sixty(tmp_path, frames[:-1])
    for name in ("three_sixty_frames_statsbomb", "freeze_frames_statsbomb"):
        assert match.tables[name].equals(plain.tables[name]), name


def test_a_360_frame_of_another_match_is_a_damaged_file(tmp_path):
    frames = _frames()
    frames[0]["match_id"] = 1
    with pytest.raises(StatsbombFileError, match="is another match"):
        _sixty(tmp_path, frames)


def test_a_360_frame_names_the_first_copy_of_its_event(tmp_path):
    frames, events = _frames(), _sixty_events()
    events.append(copy.deepcopy(next(e for e in events if e["id"] == frames[0]["event_uuid"])))
    match = _sixty(tmp_path, frames, events)
    event_id = frames[0]["event_uuid"]
    assert sorted(r["copy_index"] for r in _of(match.tables["events"], event_id)) == [0, 1]
    for name in ("three_sixty_frames_statsbomb", "freeze_frames_statsbomb", "visible_areas_statsbomb"):
        assert {r["copy_index"] for r in _of(match.tables[name], event_id)} == {0}, name


def test_the_360_rows_of_an_event_with_no_team_have_no_position(tmp_path):
    frames, events = _frames(), _sixty_events()
    next(e for e in events if e["id"] == frames[0]["event_uuid"]).pop("team")
    match = _sixty(tmp_path, frames, events)
    event_id = frames[0]["event_uuid"]
    areas = _of(match.tables["visible_areas_statsbomb"], event_id)
    players = _of(match.tables["freeze_frames_statsbomb"], event_id)
    assert len(areas) == len(frames[0]["visible_area"]) // 2
    assert len(players) == len(frames[0]["freeze_frame"])
    assert {(r["x"], r["y"]) for r in [*areas, *players]} == {(None, None)}
    assert match.report.left_out == {}


@pytest.mark.parametrize(("field", "reason"), [("period", "no_period"), ("timestamp", "no_time"), ("team.id", None)])
def test_an_event_that_lacks_a_field_does_not_stop_its_360_record(tmp_path, field, reason):
    """The owner of a picture reads the events before the reader has judged them."""
    frames, events = _frames(), _sixty_events()
    event = next(e for e in events if e["id"] == frames[0]["event_uuid"])
    (event["team"] if field == "team.id" else event).pop(field.removeprefix("team."))
    match = _sixty(tmp_path, frames, events)
    if reason is None:
        assert {r["x"] for r in _of(match.tables["freeze_frames_statsbomb"], event["id"])} == {None}
    else:
        assert match.report.left_out == {reason: 1, "reference_not_held": 1}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda r: r.pop("event_uuid"), "record 0, field event_uuid"),
        (lambda r: r["freeze_frame"][0].update(location="60, 40"), r"record 0, field freeze_frame\[0\].location"),
        (lambda r: r["freeze_frame"][0].update(location=[60.0]), r"record 0, field freeze_frame\[0\].location"),
        (lambda r: r["freeze_frame"].insert(0, None), r"record 0, field freeze_frame\[0\]"),
        (lambda r: r.update(freeze_frame={"location": [60.0, 40.0]}), "record 0, field freeze_frame"),
    ],
)
def test_a_damaged_360_record_is_refused_with_its_number_and_its_field(tmp_path, change, problem):
    frames = _frames()
    change(frames[0])
    with pytest.raises(StatsbombFileError, match=problem):
        _sixty(tmp_path, frames)


def test_a_360_player_location_with_a_third_value_keeps_x_y_and_goes_to_left_out(tmp_path):
    """Held 0 of 103 player locations of the slice hold a third value; no column holds one."""
    frames = _frames()
    plain = _sixty(tmp_path, frames)
    frames[0]["freeze_frame"][0]["location"] = [*frames[0]["freeze_frame"][0]["location"], 1.0]
    match = _sixty(tmp_path, frames)
    event_id = frames[0]["event_uuid"]
    assert _of(match.tables["freeze_frames_statsbomb"], event_id) == _of(
        plain.tables["freeze_frames_statsbomb"], event_id
    )
    assert match.report.left_out == {"undeclared_field": 1}
    assert match.tables["left_out"]["source"].to_pylist() == ["statsbomb_three_sixty"]


def test_a_new_field_of_a_360_record_or_a_lineups_record_is_kept_whole(tmp_path):
    frames = _frames()
    frames[1]["made_new_field"] = 1
    assert _sixty(tmp_path, frames).report.left_out == {"undeclared_field": 1}
    lineups = _made_lineups(_small())
    lineups[0]["made_new_field"] = 1
    match = _read(tmp_path, _small(), lineups_path=_write(tmp_path / "l.json", lineups))
    assert match.report.left_out == {"undeclared_field": 1}
    assert match.tables["left_out"]["source"].to_pylist() == ["statsbomb_lineups"]


@pytest.mark.parametrize(("field", "value"), [("team_id", 12345), ("team_name", "Made Other Name")])
def test_a_lineups_team_that_is_not_the_match_s_is_a_damaged_file(tmp_path, field, value):
    lineups = _made_lineups(_small())
    lineups[0][field] = value
    with pytest.raises(StatsbombFileError, match=field):
        _read(tmp_path, _small(), lineups_path=_write(tmp_path / "l.json", lineups))


def test_an_event_of_another_match_is_a_damaged_file(tmp_path):
    events = _small()
    events[2]["match_id"] = 1
    with pytest.raises(StatsbombFileError, match="is another match"):
        _read(tmp_path, events)


def test_an_event_with_no_team_has_no_position(tmp_path):
    events = _small()
    events[2].pop("team")
    row = _row(_read(tmp_path, events).tables["events"], "event_id", events[2]["id"])
    assert (row["team_id"], row["x"], row["y"], row["end_x"], row["end_y"]) == (None, None, None, None, None)


def test_a_late_copy_of_an_event_sets_no_period_bound(tmp_path):
    """Only a first copy sets its period's bounds, as in tracking."""
    events = _small()
    late = copy.deepcopy(events[2])
    late["timestamp"] = "03:00:00.000"
    match = _read(tmp_path, [*events, late])
    rows = _of(match.tables["events"], events[2]["id"])
    assert sorted(r["copy_index"] for r in rows) == [0, 1]
    (period,) = [p for p in match.tables["periods"].to_pylist() if p["period_id"] == 1]
    assert period["end_timestamp"] == max(timedelta(microseconds=clock_us(e["timestamp"]) or 0) for e in events)


@pytest.mark.parametrize(
    ("path", "extra"),
    [("pass.end_location", [0.5]), ("location", [1.5, 2.5])],  # 2 declared + 1; 3 declared + 1
)
def test_a_location_with_more_values_than_its_path_declares_keeps_x_y_and_goes_to_left_out(tmp_path, path, extra):
    """Held, only ``location`` (1,101) and ``shot.end_location`` (76,390) give a third value; none gives four."""
    events = _small()
    plain = _row(_read(tmp_path, events).tables["events"], "event_id", events[2]["id"])
    holder = events[2]["pass"] if path == "pass.end_location" else events[2]
    key = path.rsplit(".", 1)[-1]
    holder[key] = [*holder[key], *extra]
    match = _read(tmp_path, events)
    assert _row(match.tables["events"], "event_id", events[2]["id"]) == plain
    assert match.report.left_out == {"undeclared_field": 1}


def test_a_shot_freeze_frame_location_with_a_third_value_keeps_x_y_and_goes_to_left_out(tmp_path):
    shot = copy.deepcopy(next(e for e in _events() if e["type"]["name"] == "Shot" and e["shot"].get("freeze_frame")))
    plain = _of(_read(tmp_path, [*_small(), shot]).tables["shot_freeze_frame_players_statsbomb"], shot["id"])
    shot["shot"]["freeze_frame"][0]["location"] = [*shot["shot"]["freeze_frame"][0]["location"], 0.5]
    match = _read(tmp_path, [*_small(), shot])
    assert _of(match.tables["shot_freeze_frame_players_statsbomb"], shot["id"]) == plain
    assert match.report.left_out == {"undeclared_field": 1}


def test_a_location_of_one_value_is_a_damaged_file(tmp_path):
    events = _small()
    events[2]["location"] = [61.0]
    with pytest.raises(StatsbombFileError, match="2 or more numbers"):
        _read(tmp_path, events)


def test_a_third_location_value_is_its_own_column(tmp_path):
    events = _small()
    events[2]["location"] = [61.0, 40.0, 1.5]
    match = _read(tmp_path, events)
    row = _row(match.tables["events_statsbomb"], "event_id", events[2]["id"])
    assert row["location.z"] == 1.5
    event = _row(match.tables["events"], "event_id", events[2]["id"])
    assert (event["x"], event["y"]) == to_cdf(61.0, 40.0)


def test_the_match_holds_each_common_table(match):
    # Each adapter gives each table of common_tables(), with no rows where the provider has none.
    for table in common_tables():
        assert table.name in match.tables, table.name
        assert_schema(match.tables[table.name], table)


def test_each_period_has_a_false_swap_mark(match):
    # A list swap cannot occur here (each player by its own id), so the mark is false
    # in each period, never null as in a GS period that the swap test did not decide.
    marks = match.tables["periods"]["team_lists_swapped"].to_pylist()
    assert marks and all(mark is False for mark in marks)
    assert match.report.swapped_periods == 0
