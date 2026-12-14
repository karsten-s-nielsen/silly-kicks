"""Gradient Sports events end to end on the synthetic delivered match, and on made records (ADR-142, S3).

The rulings that each test holds: the shoot-out at ingestion (C-382, C-383, C-385), a missing start flag (C-382),
the player lists (C-384), the open fence points (C-386) and no keeper check on event positions (C-381)."""

from __future__ import annotations

import copy
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import IngestCheckError, assert_domain, assert_key, assert_schema
from silly_kicks.ingest.gradientsports import (
    EVENT_PLAYERS_GRADIENTSPORTS,
    EVENTS_GRADIENTSPORTS,
    GradientsportsFileError,
    read_gradientsports_match,
)
from silly_kicks.ingest.gradientsports._events import DECLARED_EVENT
from silly_kicks.ingest.gradientsports._map import map_match
from silly_kicks.ingest.gradientsports._read import read_metadata, read_roster, read_tracking
from silly_kicks.ingest.gradientsports._swap import MIN_VOTES
from silly_kicks.ingest.gradientsports._tables import EVENT_TYPES, EVENTS_HELD_PATHS, PROVIDER_EVENT_PATHS
from silly_kicks.ingest.schema import EVENTS

from ._swap_records import template_of, voters

DELIVERED = Path(__file__).resolve().parents[2] / "datasets" / "gradientsports" / "delivered"
STEM = DELIVERED / "gradientsports_99998"
META, ROSTER, FRAMES, EVENTS_FILE = (
    Path(f"{STEM}_{k}") for k in ("metadata.json", "roster.json", "tracking.jsonl.bz2", "events.json")
)
KICKOFF = {1: "FIRSTKICKOFF", 2: "SECONDKICKOFF", 3: "THIRDKICKOFF", 4: "FOURTHKICKOFF"}
TABLES = {t.name: t for t in (EVENTS, EVENTS_GRADIENTSPORTS, EVENT_PLAYERS_GRADIENTSPORTS)}


@pytest.fixture(scope="module")
def match():
    return read_gradientsports_match(META, ROSTER, FRAMES, events_path=EVENTS_FILE)


def _events() -> list[dict[str, Any]]:
    return copy.deepcopy(json.loads(EVENTS_FILE.read_text(encoding="utf-8")))


def _tracking() -> list[dict[str, Any]]:
    return [dict(record) for _, record in read_tracking(FRAMES)]


def _map(events: list[dict[str, Any]], tracking: list[dict[str, Any]] | None = None, meta: dict | None = None):
    return map_match(
        meta if meta is not None else dict(read_metadata(META)),
        [dict(r) for r in read_roster(ROSTER)],
        enumerate(tracking if tracking is not None else []),
        events,
    )


def _us(seconds: float) -> timedelta:
    return timedelta(microseconds=round(seconds * 1_000_000))


def _event_id(record: dict[str, Any]) -> str:
    return f"{record['gameEventId']}:{record['possessionEventId'] if record['possessionEventId'] is not None else ''}"


def _player(x: float, y: float, player_id: int = 1002) -> dict[str, Any]:
    return {
        "confidence": "HIGH",
        "jerseyNum": 2,
        "playerId": player_id,
        "positionGroupType": "GK",
        "speed": 1.5,
        "visibility": "VISIBLE",
        "x": x,
        "y": y,
    }


def _made(template: dict[str, Any], game_event_id: int, game_event_type: str, time_s: float, **changes) -> dict:
    """A made record from a fixture record: a game event with no possession event, at ``time_s`` (video time)."""
    record = copy.deepcopy(template)
    record.update(gameEventId=game_event_id, possessionEventId=None, startTime=time_s, eventTime=time_s)
    record["possessionEvents"] = dict.fromkeys(record["possessionEvents"])
    record["gameEvents"]["gameEventType"] = game_event_type
    record.update(changes)
    return record


# ------------------------------------------------------------------------------------------------- the fixture


def test_the_fixture_holds_each_case_that_the_tests_read():
    events = _events()
    assert {r["gameEvents"]["period"] for r in events} == {1, 2, 3, 4}
    assert {r["gameEvents"]["gameEventType"] for r in events} >= set(KICKOFF.values())
    assert all(len(r.get("ball") or []) == 1 for r in events)  # each record holds its ball


@pytest.mark.parametrize("name", sorted(TABLES))
def test_t1_t2_t9_each_event_table_has_its_schema_domains_and_key(match, name):
    table = match.tables[name]
    assert_schema(table, TABLES[name])
    assert_domain(table, TABLES[name])
    assert_key(table, TABLES[name])


def test_each_path_has_one_home_in_events_or_the_provider_table():
    provider = {name for name, *_ in PROVIDER_EVENT_PATHS}
    assert not provider & EVENTS_HELD_PATHS
    assert {"gameEvents.period", "eventTime", "ball[].x", "ball[].y"} <= provider  # the given values stay given


def test_t3_each_event_record_is_a_row_and_a_provider_row(match):
    events = _events()
    rows = match.tables["events"].to_pylist()
    provider = match.tables["events_gradientsports"].to_pylist()
    assert len(rows) == len(provider) == len(events) and match.report.left_out == {}
    assert [(r["event_id"], r["copy_index"]) for r in rows] == [(p["event_id"], p["copy_index"]) for p in provider]
    assert [r["sequence"] for r in rows] == list(range(len(events)))
    assert match.report.records_read == len(events) + len(_tracking())


def test_t4_the_event_values_against_the_source(match):
    for record, row in zip(_events(), match.tables["events"].to_pylist(), strict=True):
        possession = record["possessionEvents"]["possessionEventType"]
        assert row["event_id"] == _event_id(record)
        assert row["type"] == (possession or record["gameEvents"]["gameEventType"]) and row["type"] in EVENT_TYPES
        assert row["team_id"] == str(record["gameEvents"]["teamId"])
        assert row["player_id"] == str(record["gameEvents"]["playerId"])
        assert (row["end_x"], row["end_y"], row["frame_id"]) == (None, None, None)


def test_t8_the_timestamp_is_the_event_time_less_its_periods_kickoff(match):
    events = _events()
    kickoff = {
        r["gameEvents"]["period"]: r["startTime"]
        for r in events
        if r["gameEvents"]["gameEventType"] == KICKOFF[r["gameEvents"]["period"]]
    }
    for record, row in zip(events, match.tables["events"].to_pylist(), strict=True):
        assert row["timestamp"] == _us(record["eventTime"]) - _us(kickoff[record["gameEvents"]["period"]])


def test_t4_positions_are_oriented_by_the_final_period_direction_and_the_provider_table_keeps_them_as_given(match):
    direction = {p["period_id"]: p["home_attacks_right"] for p in match.tables["periods"].to_pylist()}
    assert set(direction.values()) == {True, False}  # the precondition: a period of each direction
    rows = match.tables["events"].to_pylist()
    provider = match.tables["events_gradientsports"].to_pylist()
    for record, row, given in zip(_events(), rows, provider, strict=True):
        ball = record["ball"][0]
        sign = 1.0 if direction[row["period_id"]] else -1.0
        assert (row["x"], row["y"]) == (sign * ball["x"] + 0.0, sign * ball["y"] + 0.0)
        assert (given["ball[].x"], given["ball[].y"], given["ball[].z"]) == (ball["x"], ball["y"], ball["z"])
        assert given["gameEvents.period"] == record["gameEvents"]["period"]


def test_t5_each_event_table_comes_back_from_parquet(match, tmp_path):
    for name in TABLES:
        pq.write_table(match.tables[name], tmp_path / f"{name}.parquet")
        assert pq.read_table(tmp_path / f"{name}.parquet").equals(match.tables[name])


def test_with_no_events_file_the_event_tables_have_no_rows():
    match = read_gradientsports_match(META, ROSTER, FRAMES)
    assert all(match.tables[name].num_rows == 0 for name in TABLES)


# ------------------------------------------------------------------------------------------------- the player lists


def test_the_player_lists_are_rows_oriented_as_their_record_with_their_side_as_given():
    events = _events()
    first, second = (next(r for r in events if r["gameEvents"]["period"] == p) for p in (1, 2))
    for record in (first, second):
        record["homePlayers"] = [_player(10.0, -3.0)]
        record["awayPlayers"] = [_player(-20.0, 4.0, player_id=2003), _player(5.0, 5.0, player_id=2004)]
    rows = _map(events, _tracking()).tables["event_players_gradientsports"].to_pylist()
    assert len(rows) == 6
    by_event = {(r["event_id"], r["side"], r["index"]): r for r in rows}
    one = by_event[(_event_id(first), "away", 1)]
    two = by_event[(_event_id(second), "away", 1)]
    assert (one["x"], one["y"], one["playerId"]) == (5.0, 5.0, "2004")  # period 1: home attacks right, as given
    assert (two["x"], two["y"]) == (-5.0, -5.0)  # period 2: reflected, as the record's ball
    home = by_event[(_event_id(second), "home", 0)]
    assert (home["confidence"], home["jerseyNum"], home["visibility"], home["speed"]) == ("HIGH", 2, "VISIBLE", 1.5)


# ------------------------------------------------------------------------------------------------- the shoot-out


def _with_shootout() -> tuple[list[dict[str, Any]], float]:
    """The fixture with a made shoot-out: an END of period 4 (ball (5, 6), one home player item), then 3 records of
    period 4 after it: the END ball and the END player item repeated, another ball, and no ball."""
    events = _events()
    last = max((r for r in events if r["gameEvents"]["period"] == 4), key=lambda r: r["startTime"])
    end_time = last["startTime"] + 5.0
    end_player = _player(30.0, 2.0)
    end = _made(last, 9_000_000, "END", end_time, ball=[{"visibility": "VISIBLE", "x": 5.0, "y": 6.0, "z": 0.0}])
    end["homePlayers"] = [end_player]
    kicks = [
        _made(last, 9_000_001, "OTB", end_time + 10.0, ball=copy.deepcopy(end["ball"]), homePlayers=[end_player]),
        _made(last, 9_000_002, "OTB", end_time + 20.0, ball=[{"visibility": "VISIBLE", "x": 1.0, "y": 2.0, "z": 0}]),
        _made(last, 9_000_003, "OTB", end_time + 30.0, ball=[]),
    ]
    return [*events, end, *kicks], end_time


def test_the_shoot_out_records_are_period_5_with_no_position_and_keep_the_providers_period():
    events, end_time = _with_shootout()
    match = _map(events, _tracking())
    rows = match.tables["events"].to_pylist()
    kicks = rows[-3:]
    assert [r["period_id"] for r in kicks] == [5, 5, 5] and rows[-4]["period_id"] == 4  # the END stays in period 4
    assert all((r["x"], r["y"]) == (None, None) for r in kicks)  # the END ball, another ball (no direction), no ball
    assert rows[-4]["x"] is not None  # non-vacuity: the END record itself keeps its position
    assert [r["timestamp"] for r in kicks] == [_us(0.0), _us(10.0), _us(20.0)]  # the zero: the first record
    provider = match.tables["events_gradientsports"].to_pylist()[-3:]
    assert [p["gameEvents.period"] for p in provider] == [4, 4, 4]
    assert (provider[1]["ball[].x"], provider[1]["ball[].y"]) == (1.0, 2.0)  # the provider's ball, as given
    assert end_time > 0


def test_the_shoot_out_player_items_have_no_position_and_keep_their_other_fields():
    events, _ = _with_shootout()
    rows = _map(events, _tracking()).tables["event_players_gradientsports"].to_pylist()
    end, kick = rows  # the END record's item, then its frozen copy on the shoot-out record
    assert (end["x"], end["y"]) == (30.0, 2.0)  # period 4: home attacks right in the fixture
    assert (kick["x"], kick["y"]) == (None, None)
    assert {
        k: kick[k] for k in ("playerId", "jerseyNum", "confidence", "visibility", "positionGroupType", "speed")
    } == {
        "playerId": "1002",
        "jerseyNum": 2,
        "confidence": "HIGH",
        "visibility": "VISIBLE",
        "positionGroupType": "GK",
        "speed": 1.5,
    }


def test_the_shoot_out_has_its_periods_row_with_no_direction_and_is_counted():
    events, _ = _with_shootout()
    match = _map(events, _tracking())
    period = next(p for p in match.tables["periods"].to_pylist() if p["period_id"] == 5)
    assert (period["home_attacks_right"], period["direction_source"]) == (None, None)
    assert (period["zero_source"], period["start_frame_id"], period["end_timestamp"]) == ("first_event", None, _us(20))
    assert match.report.unoriented_periods == 1


def test_with_no_record_after_the_last_end_nothing_moves(match):
    events = _events()
    last = max((r for r in events if r["gameEvents"]["period"] == 4), key=lambda r: r["startTime"])
    events.append(_made(last, 9_000_000, "END", last["startTime"] + 5.0))
    rows = _map(events, _tracking()).tables["events"].to_pylist()
    assert {r["period_id"] for r in rows} == {1, 2, 3, 4}


# ------------------------------------------------------------------------------------------------- periods, direction


def test_an_events_period_with_no_tracking_rows_has_its_own_unchecked_row():
    match = _map(_events())
    periods = match.tables["periods"].to_pylist()
    assert [p["period_id"] for p in periods] == [1, 2, 3, 4]
    assert all(p["direction_source"] == "provider_unchecked" and p["zero_source"] == "kickoff" for p in periods)
    assert all(p["start_frame_id"] is None and p["end_frame_id"] is None for p in periods)
    assert match.report.unchecked_periods == 4


def _mirrored(tracking: list[dict[str, Any]], period: int) -> list[dict[str, Any]]:
    """The tracking records with one period recorded mirrored: its keepers then contradict the flag."""
    for record in tracking:
        if record["period"] == period:
            for name in ("homePlayers", "awayPlayers", "balls"):
                for item in record.get(name) or []:
                    item["x"], item["y"] = -item["x"], -item["y"]
    return tracking


def _given(record: dict[str, Any]) -> tuple[float, float]:
    ball = record["ball"][0]
    return ball["x"], ball["y"]


def _players_given(record: dict[str, Any]) -> list[tuple[float, float]]:
    return [(p["x"], p["y"]) for side in ("homePlayers", "awayPlayers") for p in record.get(side) or []]


def _check_period(match, events: list[dict[str, Any]], period: int, sign: float | None) -> int:
    """Each event and event-player position of one period against the given ones: ``sign`` times the given position,
    or none with ``sign`` None. Returns the count of rows read (for non-vacuity)."""
    rows = match.tables["events"].to_pylist()
    players = match.tables["event_players_gradientsports"].to_pylist()
    by_key: dict[tuple[str, int], list[tuple[object, object]]] = {}
    for p in players:
        by_key.setdefault((p["event_id"], p["copy_index"]), []).append((p["x"], p["y"]))
    read = 0
    for record, row in zip(events, rows, strict=True):
        if row["period_id"] != period:
            continue
        read += 1
        expected = [_given(record), *_players_given(record)]
        got = [(row["x"], row["y"]), *by_key.get((row["event_id"], row["copy_index"]), [])]
        if sign is None:
            assert all(position == (None, None) for position in got)
        else:
            assert got == [(sign * x + 0.0, sign * y + 0.0) for x, y in expected]
    return read


def _with_voters(period: int, count: int, *, swapped: bool, first_id: int = 900_100) -> list[dict[str, Any]]:
    """The fixture events and ``count`` made records of ``period`` that vote in the swap test (C-398), each with an
    item in each list: so the branch tests hold event players too (A's C3 on handover 2b)."""
    events = _events()
    return [*events, *voters(template_of(events, period), period, count, swapped=swapped, first_id=first_id)]


def test_direction_branch_the_flag_checked_by_the_keepers_orients_the_events():
    """C-390, branch ``provider``: the keepers agree with the flag; events, event players and tracking by the flag."""
    events = _with_voters(1, 5, swapped=False)
    match = _map(events, _tracking())
    periods = {p["period_id"]: p for p in match.tables["periods"].to_pylist()}
    assert periods[1]["direction_source"] == "provider"
    sign = 1.0 if periods[1]["home_attacks_right"] else -1.0
    assert _check_period(match, events, 1, sign) > 0
    assert _player_rows(match, 1) == 10  # non-vacuity: the period holds event players


def test_direction_branch_keeper_anchor_reflects_the_events_with_the_tracking():
    """C-390, C-402, branch ``keeper_anchor``: a period whose keepers contradict the flag, and that the swap test
    decides as not swapped, is reversed in every table."""
    events = _with_voters(1, MIN_VOTES, swapped=False)
    flag = {p["period_id"]: p["home_attacks_right"] for p in _map(events, _tracking()).tables["periods"].to_pylist()}
    match = _map(events, _mirrored(_tracking(), 1))
    periods = {p["period_id"]: p for p in match.tables["periods"].to_pylist()}
    assert periods[1]["direction_source"] == "keeper_anchor" and periods[1]["team_lists_swapped"] is False
    assert periods[1]["home_attacks_right"] is (not flag[1])
    assert _check_period(match, events, 1, 1.0 if periods[1]["home_attacks_right"] else -1.0) > 0
    assert _player_rows(match, 1) == 2 * MIN_VOTES
    assert periods[2]["direction_source"] == "provider"  # non-vacuity: the other period stays by the flag
    assert (match.report.swapped_periods, match.report.unoriented_periods) == (0, 0)


def test_direction_branch_keeper_only_gives_the_events_their_positions():
    """C-390, branch ``keeper_only``: no flag, the keepers give the direction; the events take it. The swap test runs
    (C-405) but 5 votes do not decide it, and with no flag there is no disagreement to settle (C-402)."""
    meta = dict(read_metadata(META))
    meta["homeTeamStartLeft"] = None
    events = _with_voters(1, 5, swapped=True)  # votes "swapped", too few to decide
    match = _map(events, _tracking(), meta=meta)
    periods = {p["period_id"]: p for p in match.tables["periods"].to_pylist()}
    assert periods[1]["direction_source"] == "keeper_only" and periods[2]["direction_source"] == "keeper_only"
    for period in (1, 2):
        assert _check_period(match, events, period, 1.0 if periods[period]["home_attacks_right"] else -1.0) > 0
    assert _player_rows(match, 1) == 10
    assert (match.report.unoriented_periods, match.report.swapped_periods) == (0, 0)


def test_direction_branch_no_direction_nulls_the_event_positions_and_counts_the_period_once():
    """C-390, C-391: no flag and no keeper to read: no position in any table, and each period is counted once."""
    meta = dict(read_metadata(META))
    meta["homeTeamStartLeft"] = None
    events = _with_voters(1, 5, swapped=False)
    match = _map(events, meta=meta)
    periods = {p["period_id"]: p for p in match.tables["periods"].to_pylist()}
    assert periods[1]["home_attacks_right"] is None and periods[2]["home_attacks_right"] is None
    assert periods[3]["home_attacks_right"] is not None  # non-vacuity: the extra-time flag still gives its periods
    assert _check_period(match, events, 1, None) > 0 and _check_period(match, events, 2, None) > 0
    assert _player_rows(match, 1) == 10
    assert any(r["x"] is not None for r in match.tables["events"].to_pylist() if r["period_id"] == 3)
    assert match.report.unoriented_periods == 2


def _player_rows(match, period: int) -> int:
    periods = {r["event_id"]: r["period_id"] for r in match.tables["events"].to_pylist()}
    return sum(periods[p["event_id"]] == period for p in match.tables["event_players_gradientsports"].to_pylist())


# ------------------------------------------------------------------------------------------------- the swap test


def test_swap_branch_a_disagreement_with_too_few_votes_has_no_direction():
    """C-402, not decided (too few votes): the keeper check disagrees and the test cannot settle it, so the period has
    no direction, no position, and is counted once in ``unoriented_periods``. One vote more decides it (the band
    from both sides)."""
    events = _with_voters(1, MIN_VOTES - 1, swapped=False)
    match = _map(events, _mirrored(_tracking(), 1))
    periods = {p["period_id"]: p for p in match.tables["periods"].to_pylist()}
    assert (periods[1]["home_attacks_right"], periods[1]["direction_source"]) == (None, None)
    assert periods[1]["team_lists_swapped"] is None  # not decided: the mark is null (the owner, C-429)
    assert _check_period(match, events, 1, None) > 0
    assert all(r["x"] is None for r in match.tables["tracking"].to_pylist() if r["period_id"] == 1)
    assert match.report.unoriented_periods == 1
    assert periods[2]["direction_source"] == "provider"  # non-vacuity: the agreeing period is not touched
    decided = _map(_with_voters(1, MIN_VOTES, swapped=False), _mirrored(_tracking(), 1))
    assert decided.tables["periods"].to_pylist()[0]["direction_source"] == "keeper_anchor"


def test_swap_branch_an_events_only_period_with_swapped_lists_is_repaired_and_marked():
    """C-394: in a period with events and no tracking, the test decides from the event records; a swapped period has
    its lists put back under the right teams (``side``), keeps the provider's direction, and is marked."""
    events = _with_voters(1, MIN_VOTES, swapped=True)
    match = _map(events)
    periods = {p["period_id"]: p for p in match.tables["periods"].to_pylist()}
    assert periods[1]["team_lists_swapped"] is True
    assert periods[1]["direction_source"] == "provider_unchecked"  # the provider's direction stays
    assert [periods[p]["team_lists_swapped"] for p in (2, 3, 4)] == [None, None, None]  # no votes: not decided
    assert match.report.swapped_periods == 1  # true only: the null periods are not counted
    made = {f"{900_100 + i}:" for i in range(MIN_VOTES)}
    sides = [
        (p["side"], p["playerId"])
        for p in match.tables["event_players_gradientsports"].to_pylist()
        if p["event_id"] in made
    ]
    assert sides.count(("away", "1002")) == MIN_VOTES and sides.count(("home", "2002")) == MIN_VOTES
    assert _check_period(match, events, 1, 1.0 if periods[1]["home_attacks_right"] else -1.0) > 0
    not_swapped = _map(_with_voters(1, MIN_VOTES, swapped=False))
    assert not_swapped.tables["periods"].to_pylist()[0]["team_lists_swapped"] is False
    assert not_swapped.report.swapped_periods == 0


# ------------------------------------------------------------------------------------------------- the open points


def test_a_record_before_its_kickoff_keeps_its_row_with_a_negative_time():
    events = _events()
    kickoff = next(r for r in events if r["gameEvents"]["gameEventType"] == "FIRSTKICKOFF")
    early = next(r for r in events if r["gameEvents"]["period"] == 1 and r is not kickoff)
    early["eventTime"] = kickoff["startTime"] - 1.0
    rows = _map(events).tables["events"].to_pylist()
    assert next(r for r in rows if r["event_id"] == _event_id(early))["timestamp"] == _us(-1.0)


def test_a_period_with_rows_and_no_kickoff_is_a_damaged_file():
    events = _events()
    next(r for r in events if r["gameEvents"]["gameEventType"] == "SECONDKICKOFF")["gameEvents"]["gameEventType"] = (
        "OTB"
    )
    with pytest.raises(GradientsportsFileError, match="period 2 has no kickoff"):
        _map(events)


def test_a_repeated_id_has_its_copy_index_and_a_null_possession_id_ends_the_id():
    events = _events()
    events.append(copy.deepcopy(events[5]))
    events[7]["possessionEventId"] = None
    rows = _map(events).tables["events"].to_pylist()
    assert (rows[-1]["event_id"], rows[-1]["copy_index"]) == (rows[5]["event_id"], 1)
    assert rows[7]["event_id"] == f"{events[7]['gameEventId']}:"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r["gameEvents"].update(period=None), "no_period"),
        (lambda r: r["gameEvents"].update(period=0), "period_outside_domain"),
        (lambda r: r.update(eventTime=None), "no_time"),
        (lambda r: r["possessionEvents"].update(possessionEventType="ZZ"), "type_outside_domain"),
        (lambda r: r.update(possessionEventId="8001010x"), "id_not_integer"),
    ],
)
def test_t6_a_record_with_no_row_goes_whole_to_left_out(change, reason):
    events = _events()
    change(events[10])
    match = _map(events)
    assert match.report.left_out == {reason: 1}
    (left,) = match.tables["left_out"].to_pylist()
    assert (left["source"], left["reason"], left["record_index"]) == ("gradientsports_events", reason, 10)
    assert match.tables["events"].num_rows == len(events) - 1


def test_t6_new_content_keeps_its_rows_and_goes_to_left_out():
    events = _events()
    events[3]["newField"] = 1
    events[4]["possessionEvents"]["newCode"] = "X"
    match = _map(events)
    assert match.report.left_out == {"undeclared_field": 2}
    assert match.tables["events"].num_rows == len(events)
    assert "newField" not in DECLARED_EVENT


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda r: r.update(ball=[r["ball"][0], r["ball"][0]]), "ball"),
        (lambda r: r.update(gameId=1), "gameId"),
        (lambda r: r["gameEvents"].update(teamId=999), "gameEvents.teamId"),
        (lambda r: r.update(gameEventId=None), "gameEventId"),
        (lambda r: r.update(eventTime="later"), "eventTime"),
    ],
)
def test_an_event_record_that_does_not_read_is_a_damaged_file(change, field):
    events = _events()
    change(events[10])
    with pytest.raises(GradientsportsFileError, match=field):
        _map(events)


def test_the_attacking_direction_code_is_as_given_in_the_providers_frame_and_its_nan_text_is_null():
    """C-389: the provider's statement of the direction of its own frame stays as given, also in a period whose
    positions are reflected; the text ``nan`` is the provider's missing value."""
    events = _events()
    codes = ["L", "R", "nan"]
    for i, record in enumerate(events):
        record["stadiumMetadata"] = {"teamAttackingDirection": codes[i % 3]}  # the fixture gives []
    match = _map(events)
    direction = {p["period_id"]: p["home_attacks_right"] for p in match.tables["periods"].to_pylist()}
    rows = match.tables["events"].to_pylist()
    given = match.tables["events_gradientsports"].column("stadiumMetadata.teamAttackingDirection").to_pylist()
    assert given == [None if codes[i % 3] == "nan" else codes[i % 3] for i in range(len(events))]
    assert {direction[r["period_id"]] for r, g in zip(rows, given, strict=True) if g == "L"} == {True, False}


def test_an_attacking_direction_code_outside_l_and_r_fails_the_domain_check():
    events = _events()
    events[10]["stadiumMetadata"] = {"teamAttackingDirection": "X"}
    with pytest.raises(IngestCheckError, match="teamAttackingDirection"):
        _map(events)


# ------------------------------------------------------------------------------------------------- C-393


def test_a_record_that_the_provider_gives_as_period_5_counts_from_the_first_start_of_period_5():
    """C-393: as the released ``_period_anchors``, a period-5 row (moved or given) counts from the first ``startTime``
    of the period-5 rows; only a period of 1 to 4 with no kickoff is a damaged file."""
    events = _events()
    last = max(r["startTime"] for r in events)
    given = [
        _made(events[5], 900_001, "OTB", last + 20.0),
        _made(events[5], 900_002, "OTB", last + 10.0),
    ]
    given[0]["eventTime"] = last + 21.5
    for record in given:
        record["gameEvents"]["period"] = 5
    match = _map([*events, *given])
    rows = {r["event_id"]: r for r in match.tables["events"].to_pylist()}
    assert rows["900001:"]["period_id"] == 5
    assert rows["900001:"]["timestamp"] == _us(11.5)  # eventTime less the first start of period 5 (last + 10)
    assert rows["900002:"]["timestamp"] == _us(0.0)
    period = next(p for p in match.tables["periods"].to_pylist() if p["period_id"] == 5)
    assert period["zero_source"] == "first_event"


def test_a_period_with_two_kickoffs_counts_from_the_earliest():
    """The zero of a period is the earliest ``startTime`` of its kickoff game events (``_period_anchors``)."""
    events = _events()
    kickoff = next(r for r in events if r["gameEvents"]["gameEventType"] == "FIRSTKICKOFF")
    later = _made(kickoff, 900_003, "FIRSTKICKOFF", kickoff["startTime"] + 7.0)
    later["gameEvents"]["period"] = 1
    match = _map([*events, later])
    rows = match.tables["events"].to_pylist()
    for record, row in zip(events, rows, strict=False):  # the fixture rows come first, in file order
        if row["period_id"] == 1:
            assert row["timestamp"] == _us(record["eventTime"] - kickoff["startTime"])
    assert rows[-1]["timestamp"] == _us(7.0)  # non-vacuity: the later kickoff counts from the earlier one


def test_a_later_copy_outside_the_first_copies_does_not_move_the_period_end():
    """Spec §7.3: only a first copy (``copy_index`` 0) sets its period's bounds; a later copy keeps its row."""
    events = _events()
    original = _map(events)
    end = {p["period_id"]: p["end_timestamp"] for p in original.tables["periods"].to_pylist()}
    record = next(r for r in events if r["gameEvents"]["period"] == 1)
    copy_ = copy.deepcopy(record)
    copy_["eventTime"] = record["eventTime"] + 10_000.0
    match = _map([*events, copy_])
    rows = [r for r in match.tables["events"].to_pylist() if r["event_id"] == _event_id(record)]
    assert [r["copy_index"] for r in rows] == [0, 1]
    assert rows[1]["timestamp"] > end[1]  # the precondition: the copy lies after the period's end
    assert {p["period_id"]: p["end_timestamp"] for p in match.tables["periods"].to_pylist()} == end


def test_swap_branch_the_shoot_out_rows_follow_the_decision_of_the_period_they_come_from():
    """C-404: a shoot-out record's player items are frozen copies of the ``END`` record's items, so period 5 takes the
    decision of the provider's period its records come from: ``side`` repaired, the period-5 row marked, positions
    still null (no direction)."""
    events, _ = _with_shootout()
    events += voters(template_of(events, 4), 4, MIN_VOTES, swapped=True, first_id=900_100)
    match = _map(events)  # events only: periods 1 to 4 are tested from the event records
    periods = {p["period_id"]: p for p in match.tables["periods"].to_pylist()}
    assert (periods[4]["team_lists_swapped"], periods[5]["team_lists_swapped"]) == (True, True)
    assert periods[5]["home_attacks_right"] is None
    end, kick = [p for p in match.tables["event_players_gradientsports"].to_pylist() if p["playerId"] == "1002"][:2]
    assert (end["side"], kick["side"]) == ("away", "away")  # the END item and its frozen copy: one side
    assert (kick["x"], kick["y"]) == (None, None)
    assert match.report.swapped_periods == 2
    plain, _ = _with_shootout()
    unswapped = _map(plain).tables["periods"].to_pylist()
    assert [p["team_lists_swapped"] for p in unswapped] == [None] * 5  # non-vacuity: no votes, no repair
