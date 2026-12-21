"""Gradient Sports tracking end to end on the synthetic delivered match: T1-T6, T8 (each period's zero), T9, T11, and
the damaged-file cases (ADR-142). The events of the delivered form are tested in ``test_gs_events.py``."""

from __future__ import annotations

import bz2
import collections
import copy
import importlib.util
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema, table_id_violations, to_pandas
from silly_kicks.ingest.gradientsports import (
    FRAMES_GRADIENTSPORTS,
    MATCH_INFORMATION_GRADIENTSPORTS,
    TRACKING_GAME_EVENTS_GRADIENTSPORTS,
    TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS,
    TRACKING_SMOOTHED_GRADIENTSPORTS,
    TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS,
    GradientsportsFileError,
    read_gradientsports_match,
)
from silly_kicks.ingest.gradientsports._map import DECLARED_METADATA, DECLARED_ROSTER, DECLARED_TRACKING, map_match
from silly_kicks.ingest.gradientsports._read import read_metadata, read_roster, read_tracking
from silly_kicks.ingest.gradientsports._swap import MIN_VOTES
from silly_kicks.ingest.schema import (
    LEFT_OUT,
    METADATA,
    OFFICIALS_TRACKING,
    PERIODS,
    PERSONS,
    PLAYERS,
    TEAMS,
    TRACKING,
    TRACKING_ABSENT,
    TRACKING_REPEATS,
    TRACKING_UNIDENTIFIED,
    common_tables,
)
from tests._typed_matches import typed_match_with_false_mark

from ._swap_records import AT_BALL, AWAY, HOME, template_of, voters

GS = Path(__file__).resolve().parents[2] / "datasets" / "gradientsports"
DELIVERED = GS / "delivered"
STEM = DELIVERED / "gradientsports_99998"
META, ROSTER, FRAMES, EVENTS_FILE = (
    Path(f"{STEM}_{k}") for k in ("metadata.json", "roster.json", "tracking.jsonl.bz2", "events.json")
)

DECLARED = {
    t.name: t
    for t in (
        METADATA,
        TEAMS,
        PLAYERS,
        PERSONS,
        PERIODS,
        TRACKING,
        TRACKING_ABSENT,
        TRACKING_REPEATS,
        TRACKING_UNIDENTIFIED,
        OFFICIALS_TRACKING,
        FRAMES_GRADIENTSPORTS,
        TRACKING_SMOOTHED_GRADIENTSPORTS,
        TRACKING_SMOOTHED_UNIDENTIFIED_GRADIENTSPORTS,
        TRACKING_GAME_EVENTS_GRADIENTSPORTS,
        TRACKING_POSSESSION_EVENTS_GRADIENTSPORTS,
        MATCH_INFORMATION_GRADIENTSPORTS,
        LEFT_OUT,
    )
}


def _generator():
    spec = importlib.util.spec_from_file_location("_gs_generator", GS / "_generate_synthetic_match.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _generator()


@pytest.fixture(scope="module")
def match():
    return read_gradientsports_match(META, ROSTER, FRAMES)


def _records() -> list[dict]:
    return [dict(record) for _, record in read_tracking(FRAMES)]


def _map(
    records: list[dict], meta: dict | None = None, roster: list[dict] | None = None, events: list[dict] | None = None
):
    return map_match(
        meta if meta is not None else dict(read_metadata(META)),
        roster if roster is not None else [dict(r) for r in read_roster(ROSTER)],
        enumerate(records),
        events,
    )


def _not_swapped_events() -> list[dict]:
    """The fixture events and, in periods 1 and 2, enough records that vote "not swapped" for the swap test to decide:
    there the keeper check corrects a wrong flag."""
    events = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
    made = [
        record
        for period in (1, 2)
        for record in voters(template_of(events, period), period, MIN_VOTES, swapped=False, first_id=900_000 * period)
    ]
    return [*events, *made]


def _write_tracking(records: list[dict], tmp_path: Path) -> Path:
    path = tmp_path / "tracking.jsonl.bz2"
    path.write_bytes(bz2.compress("".join(json.dumps(r) + "\n" for r in records).encode("utf-8")))
    return path


def _us(seconds: float) -> timedelta:
    return timedelta(microseconds=round(seconds * 1_000_000))


# ------------------------------------------------------------------------------------------------- the fixture


def test_the_generator_reproduces_the_committed_delivered_form():
    """ADR-056: the committed files are the generator's output, byte for byte."""
    for name, data in GEN.build_delivered().items():
        assert (DELIVERED / name).read_bytes() == data, name


def test_the_generator_reproduces_the_committed_substituted_match():
    """ADR-056: the files of the second made match (ADR-148) are the generator's output, byte for byte."""
    made = GEN.SUBSTITUTED
    for name, data in GEN.build_delivered(made).items():
        assert (made.directory / name).read_bytes() == data, name


def test_the_substituted_match_marks_the_player_who_went_off_false():
    """The precondition of each test of a false mark (ADR-148): the player who went off stays in the tracking for 50
    frames after the change; the reader marks those after the band of 1 s false, and no other row."""
    sub = GEN.SUBSTITUTED.substitution
    t = typed_match_with_false_mark("gradientsports")["tracking"]
    columns = (t["player_id"].to_pylist(), t["period_id"].to_pylist(), t["on_pitch"].to_pylist())
    marked = [(player, period) for player, period, mark in zip(*columns, strict=True) if mark is False]
    assert collections.Counter(marked) == {(str(GEN.delivered_player_id("home", sub.off)), sub.period): 20}


def test_the_fixture_holds_each_case_that_the_map_reads():
    records = _records()
    assert sum(1 for r in records if not r["balls"]) > 0  # a record with no ball
    assert sum(1 for r in records if r["version"] is not None) == 1  # the delivery facts on one record
    keys = [(r["period"], r["frameNum"]) for r in records]
    assert len(keys) - len(set(keys)) == 1  # one repeated record
    assert {r["period"] for r in records} == {1, 2, 3, 4}
    smoothed = [p["jerseyNum"] for r in records for p in r["homePlayersSmoothed"]]
    raw = [p["jerseyNum"] for r in records for p in r["homePlayers"]]
    assert len(smoothed) > len(raw)  # a jersey twice in one smoothed list
    assert any("speed" in p for r in records for p in r["homePlayers"])
    assert any("speed" not in p for r in records for p in r["homePlayers"])


# ---------------------------------------------------------------------------------------------- T1, T2, T9


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t1_t2_t9_each_table_has_its_schema_domains_and_key(match, name):
    table = match.tables[name]
    assert_schema(table, DECLARED[name])
    assert_domain(table, DECLARED[name])
    assert_key(table, DECLARED[name])


def test_t9_each_frame_has_one_timestamp(match):
    tracking = match.tables["tracking"].to_pylist()
    stamps: dict[tuple[int, int], set] = {}
    for row in tracking:
        stamps.setdefault((row["period_id"], row["frame_id"]), set()).add(row["timestamp"])
    assert all(len(s) == 1 for s in stamps.values())


# ---------------------------------------------------------------------------------------------- T3


def test_t3_each_field_of_each_file_has_a_home():
    """Each key of each fixture record is in the declared structure, whose every leaf has a column (the map)."""

    def paths(value: object, declared: object, prefix: str = "") -> set[str]:
        out: set[str] = set()
        if isinstance(value, dict):
            assert isinstance(declared, dict), prefix
            for key, item in value.items():
                assert key in declared, f"{prefix}{key} has no home"
                out |= {f"{prefix}{key}"} | paths(item, declared[key], f"{prefix}{key}.")
        elif isinstance(value, list):
            for item in value:
                out |= paths(item, declared[0], prefix)  # type: ignore[index]
        return out

    seen = paths(dict(read_metadata(META)), DECLARED_METADATA)
    for item in read_roster(ROSTER):
        seen |= paths(dict(item), DECLARED_ROSTER)
    for record in _records():
        seen |= paths(record, DECLARED_TRACKING)
    assert "stadium.pitches.length" in seen and "game_event.home_ball" in seen and "homePlayers.speed" in seen


def test_t3_each_record_is_a_row_or_a_left_out_row(match):
    records = len(_records())
    assert match.report.records_read == records
    frame_rows = match.tables["frames_gradientsports"].num_rows
    tracking_left = sum(1 for r in match.tables["left_out"].to_pylist() if r["source"] == "gradientsports_tracking")
    assert frame_rows + tracking_left == records
    assert match.tables["tracking_repeats"].num_rows == 23  # the repeated record: ball and 22 players


# ---------------------------------------------------------------------------------------------- T4


def test_t4_positions_are_oriented_to_the_home_team_attacking_right(match):
    """Periods 2 and 3 are recorded right to left; the adapter reflects them back to the canonical position."""
    rows = {(r["period_id"], r["frame_id"], r["player_id"]): r for r in match.tables["tracking"].to_pylist()}
    for period, first, n_frames, _ in GEN.DELIVERED_PERIODS:
        for k in (0, 5, n_frames - 1):
            for side in ("home", "away"):
                row = rows[(period, first + k, str(GEN.delivered_player_id(side, 4)))]
                assert (row["x"], row["y"]) == pytest.approx(GEN.delivered_position(period, k, side, 4)), (period, k)
            ball = rows[(period, first + k, "ball")]
            if k % 15 != 7:
                assert (ball["x"], ball["y"], ball["z"]) == pytest.approx(GEN.delivered_ball(period, k))
    periods = {r["period_id"]: r["home_attacks_right"] for r in match.tables["periods"].to_pylist()}
    assert periods == {1: True, 2: False, 3: False, 4: True}


def test_t4_the_frame_values_against_the_source(match):
    records = {(r["period"], r["frameNum"]): r for r in reversed(_records())}  # the first copy of each key
    tracking = match.tables["tracking"].to_pylist()
    for row in tracking:
        record = records[(row["period_id"], row["frame_id"])]
        assert row["timestamp"] == _us(record["periodElapsedTime"])
        if row["player_id"] == "ball":
            assert row["team_id"] == "ball"
            if not record["balls"]:
                assert (row["x"], row["y"], row["z"], row["is_detected"]) == (None, None, None, None)
            else:
                assert row["is_detected"] == (record["balls"][0]["visibility"] == "VISIBLE")
            continue
        side = "home" if row["team_id"] == "100" else "away"
        jersey = int(row["player_id"]) - (1000 if side == "home" else 2000)
        source = next(p for p in record[f"{side}Players"] if int(p["jerseyNum"]) == jersey)
        assert row["confidence"] == source["confidence"].lower()
        assert row["is_detected"] == (source["visibility"] == "VISIBLE")
        assert row["speed"] == source.get("speed")
        assert row["z"] is None and row["ball_state"] is None and row["ball_owning_team_id"] is None


def test_t4_the_provider_frame_and_smoothed_rows(match):
    frames = {
        (r["period_id"], r["frame_id"], r["copy_index"]): r for r in match.tables["frames_gradientsports"].to_pylist()
    }
    record = _records()[0]
    first = frames[(1, 1000, 0)]
    assert first["video_time"] == timedelta(microseconds=round(record["videoTimeMs"] * 1000))
    assert first["game_event_id"] == "7001000" and first["possession_event_id"] == "8001000"  # from JSON floats
    assert frames[(1, 1001, 0)]["possession_event_id"] is None
    assert (1, 1050, 1) in frames  # the repeated record
    smoothed = match.tables["tracking_smoothed_gradientsports"].to_pylist()
    twice = [r for r in smoothed if (r["period_id"], r["frame_id"], r["player_id"]) == (1, 1000, "1005")]
    assert sorted(r["smoothed_index"] for r in twice) == [0, 1] and twice[0]["x"] != twice[1]["x"]
    missing = [r for r in smoothed if (r["period_id"], r["frame_id"], r["player_id"]) == (1, 1000, "2011")]
    assert missing == []  # the raw player that the smoothed list does not hold has no smoothed row


def test_t4_the_event_records_that_frames_carry(match):
    games = {r["game_event_id"]: r for r in match.tables["tracking_game_events_gradientsports"].to_pylist()}
    possessions = {
        r["possession_event_id"]: r for r in match.tables["tracking_possession_events_gradientsports"].to_pylist()
    }
    assert len(games) == len(possessions) == 220  # 60, 60, 50 and 50: at least 50 linked events per period
    kickoff = games["7001000"]
    assert (
        kickoff["game_event_type"] == "FIRSTKICKOFF"
        and kickoff["is_home_team"] is True
        and kickoff["shirt_number"] == 2
    )
    assert kickoff["start_time"] == _us(100.0) and kickoff["start_frame"] == 1000 and kickoff["end_frame"] == 1001
    assert possessions["8001000"]["game_event_id"] == "7001000"
    assert possessions["8001000"]["inserted_at"].isoformat() == "2030-06-01T20:00:01"  # as written: no zone
    assert kickoff["inserted_at"].isoformat() == "2030-06-01T20:00:00" and kickoff["inserted_at"].tzinfo is None
    for name in ("tracking_game_events_gradientsports", "tracking_possession_events_gradientsports"):
        schema = match.tables[name].schema
        assert schema.field("inserted_at").type == schema.field("updated_at").type == pa.timestamp("us")


def test_t4_the_match_information_metadata_teams_and_players(match):
    (info,) = match.tables["match_information_gradientsports"].to_pylist()
    assert (info["version"], info["home_short_name"]) == ("9.9.9", "SFC")
    assert "game_ref_id" not in info  # the match id: its home is metadata.game_id
    assert info["generated_time"].isoformat() == "2030-06-02T07:00:00.123456+00:00"
    assert info["date_time"].isoformat() == "2030-06-01T18:00:00+00:00"  # the kick-off: no offset written, read as UTC
    assert info["period1"] == timedelta(microseconds=round(0.0666666667 * 60_000_000))
    assert (info["home_team_start_left"], info["home_team_start_left_extra_time"]) == (True, False)
    (meta,) = match.tables["metadata"].to_pylist()
    assert (meta["game_id"], meta["pitch_length"], meta["pitch_width"], meta["fps"]) == ("99998", 105.0, 68.0, 29.97)
    assert (meta["speed_source"], meta["z_source"], str(meta["game_date"])) == ("native", "estimated", "2030-06-01")
    players = {r["player_id"]: r for r in match.tables["players"].to_pylist()}
    assert len(players) == 24
    assert players["1001"]["is_goalkeeper"] and players["1001"]["position"] == "GK"
    assert players["2012"]["is_starter"] is False and players["2012"]["jersey_number"] == 12
    assert match.tables["persons"].num_rows == 0 and match.tables["officials_tracking"].num_rows == 0


# ---------------------------------------------------------------------------------------------- T5


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t5_each_table_comes_back_from_parquet_and_the_pandas_view(match, name, tmp_path):
    path = tmp_path / f"{name}.parquet"
    pq.write_table(match.tables[name], path)
    back = pq.read_table(path)
    assert back.equals(match.tables[name])
    assert pa.Table.from_pandas(to_pandas(back), schema=back.schema, preserve_index=False).equals(back)


# ---------------------------------------------------------------------------------------------- T6


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"period": None}, "no_period"),
        ({"periodElapsedTime": None}, "no_time"),
        ({"period": 7}, "period_outside_domain"),
        ({"game_event_id": 7001000.5}, "id_not_integer"),
        ({"possession_event_id": "08001000"}, "id_not_integer"),
        ({"period": None, "extra": 1}, "no_period"),  # two reasons: the one that takes the row away
    ],
)
def test_t6_a_record_with_no_row_goes_whole_to_left_out(change, reason):
    records = _records()
    records[3] = {**records[3], **change}
    match = _map(records)
    (row,) = match.tables["left_out"].to_pylist()
    assert (row["source"], row["reason"], row["record_index"]) == ("gradientsports_tracking", reason, 3)
    assert json.loads(row["record"]) == json.loads(json.dumps(records[3]))
    assert match.report.left_out == {reason: 1}
    assert (1, 1003) not in {(r["period_id"], r["frame_id"]) for r in match.tables["tracking"].to_pylist()}


def test_t6_new_content_keeps_its_rows_and_goes_to_left_out():
    records = _records()
    records[4] = {**records[4], "frameQuality": 0.9}
    records[4]["homePlayers"] = [{**records[4]["homePlayers"][0], "heartRate": 150}, *records[4]["homePlayers"][1:]]
    meta = {**dict(read_metadata(META)), "referee": "X"}
    roster = [dict(r) for r in read_roster(ROSTER)]
    roster[0] = {**roster[0], "birthday": "2000-01-01"}
    match = _map(records, meta, roster)
    rows = {(r["source"], r["record_index"]): r["reason"] for r in match.tables["left_out"].to_pylist()}
    assert rows == {
        ("gradientsports_tracking", 4): "undeclared_field",
        ("gradientsports_metadata", 0): "undeclared_field",
        ("gradientsports_roster", 0): "undeclared_field",
    }
    assert (1, 1004) in {(r["period_id"], r["frame_id"]) for r in match.tables["tracking"].to_pylist()}


# ---------------------------------------------------------------------------------------------- the keeper anchor

ET = Path(__file__).resolve().parents[2] / "regressions" / "extratime" / "gs_et"


def _et_match():
    """The committed real 10517 extra-time window (period 3, 500 frames; ``tests/regressions/extratime``), in the
    delivered form, in memory: its recorded positions as given, a roster of its 22 players, and the metadata flags
    of the file (homeTeamStartLeftExtraTime ``True``, the placeholder of ADR-035)."""
    frames = pq.read_table(ET / "frames.parquet").to_pylist()
    (meta_row,) = pq.read_table(ET / "meta.parquet").to_pylist()
    home, away = str(meta_row["home_team_id"]), str(meta_row["away_team_id"])
    meta: dict[str, Any] = copy.deepcopy(dict(read_metadata(META)))
    meta.update(id="10517", homeTeamStartLeft=meta_row["home_start_left"])
    meta["homeTeamStartLeftExtraTime"] = meta_row["home_team_start_left_extratime"]
    meta["homeTeam"] = {**meta["homeTeam"], "id": home}
    meta["awayTeam"] = {**meta["awayTeam"], "id": away}
    names = {home: meta["homeTeam"]["name"], away: meta["awayTeam"]["name"]}
    players = sorted({(str(r["team_id"]), str(r["player_id"]), r["is_goalkeeper"]) for r in frames if not r["is_ball"]})
    jersey = {(team, pid): n for n, (team, pid, _) in enumerate(players, start=1)}
    roster = [
        {
            "player": {"id": pid, "nickname": pid},
            "positionGroupType": "GK" if keeper else "CM",
            "shirtNumber": str(jersey[(team, pid)]),
            "started": True,
            "team": {"id": team, "name": names[team]},
        }
        for team, pid, keeper in players
    ]
    by_frame: dict[int, list[dict]] = {}
    for row in frames:
        by_frame.setdefault(row["frame_id"], []).append(row)
    template = {k: None for k in _records()[0]}
    records = []
    for frame_id, rows in sorted(by_frame.items()):
        record = {**template, "frameNum": frame_id, "period": 3, "periodElapsedTime": rows[0]["time_seconds"]}
        for side, team in (("home", home), ("away", away)):
            record[f"{side}Players"] = [
                {
                    "jerseyNum": str(jersey[(team, str(r["player_id"]))]),
                    "confidence": "HIGH",
                    "visibility": "VISIBLE",
                    "x": r["x_centered"],
                    "y": r["y_centered"],
                }
                for r in rows
                if not r["is_ball"] and str(r["team_id"]) == team
            ]
            record[f"{side}PlayersSmoothed"] = []
        ball = [r for r in rows if r["is_ball"]]
        record["balls"] = [
            {"visibility": "VISIBLE", "x": b["x_centered"], "y": b["y_centered"], "z": b["z"]} for b in ball
        ]
        records.append(record)
    keepers = {pid for team, pid, keeper in players if keeper and team == home}
    return meta, roster, records, keepers


def test_the_extra_time_window_of_10517_with_no_events_file_has_no_certain_direction():
    """On the committed 10517 window the keeper check disagrees with the extra-time flag: the home keeper stands on
    the half that home attacks. In the held data this is the team-list swap (the flag is right), which only the
    events file can show. With tracking alone nothing settles it: period 3 has no direction and no position.
    The plain flip of ADR-035 (``keeper_anchor``) would be wrong here."""
    meta, roster, records, keepers = _et_match()
    recorded = [
        p["x"] for r in records for p in r["homePlayers"] if roster[int(p["jerseyNum"]) - 1]["player"]["id"] in keepers
    ]
    assert sorted(recorded)[len(recorded) // 2] > 30  # the precondition: the flag (attacks right) puts him at +x
    match = _map(records, meta, roster)
    (period,) = match.tables["periods"].to_pylist()
    assert (period["home_attacks_right"], period["direction_source"]) == (None, None)
    assert period["team_lists_swapped"] is None  # no events file: the test does not decide
    rows = match.tables["tracking"].to_pylist()
    assert rows and all(r["x"] is None and r["y"] is None for r in rows)
    assert match.report.unoriented_periods == 1


def test_the_keeper_anchor_keeps_a_right_direction_and_states_its_source(match):
    periods = match.tables["periods"].to_pylist()
    assert {(p["period_id"], p["direction_source"]) for p in periods} == {
        (1, "provider"),
        (2, "provider"),
        (3, "provider"),
        (4, "provider"),
    }


def test_the_keeper_anchor_reflects_each_positioned_table_of_a_wrong_period():
    """A wrong ``homeTeamStartLeft`` mirrors periods 1 and 2; the swap test decides "not swapped", so the anchor
    corrects both, and each positioned table (``tracking``, ``tracking_repeats``,
    ``tracking_smoothed_gradientsports``) equals the read with the right flag."""
    meta = dict(read_metadata(META))
    meta["homeTeamStartLeft"] = not meta["homeTeamStartLeft"]
    wrong = _map(_records(), meta, events=_not_swapped_events())
    # The read with the right flag has the same events: the off-pitch mark reads them (ADR-144).
    right = _map(_records(), events=_not_swapped_events())
    sources = {(p["period_id"], p["direction_source"]) for p in wrong.tables["periods"].to_pylist()}
    assert sources == {(1, "keeper_anchor"), (2, "keeper_anchor"), (3, "provider"), (4, "provider")}
    for name in ("tracking", "tracking_repeats", "tracking_smoothed_gradientsports"):
        periods = set(right.tables[name]["period_id"].to_pylist())
        assert {1, 2} & periods, name  # non-vacuity: the table holds rows of a corrected period
        assert wrong.tables[name].equals(right.tables[name]), name


def test_a_disagreement_in_a_read_with_no_events_file_has_no_direction(match):
    """Not decided (no events file): the keeper check disagrees with the flag and nothing settles it, so the
    period has no direction and no position in any positioned table, and is counted once."""
    meta = dict(read_metadata(META))
    meta["homeTeamStartLeft"] = not meta["homeTeamStartLeft"]
    wrong = _map(_records(), meta)
    periods = {p["period_id"]: p for p in wrong.tables["periods"].to_pylist()}
    for period in (1, 2):
        assert (periods[period]["home_attacks_right"], periods[period]["direction_source"]) == (None, None)
        assert periods[period]["team_lists_swapped"] is None  # no events file: not decided
    assert wrong.report.swapped_periods == 0  # true only: a null mark is not counted
    for name in ("tracking", "tracking_repeats", "tracking_smoothed_gradientsports"):
        rows = [r for r in wrong.tables[name].to_pylist() if r["period_id"] in (1, 2)]
        assert rows and all(r["x"] is None and r["y"] is None for r in rows), name
    assert (periods[3]["direction_source"], periods[4]["direction_source"]) == ("provider", "provider")
    assert (wrong.report.unoriented_periods, wrong.report.unchecked_periods) == (2, 0)


def _without_keepers(*sides: str) -> list[dict]:
    records = _records()
    for record in records:
        for side in sides:
            record[side] = [p for p in record[side] if p["jerseyNum"] != "1"]  # jersey 1: each team's keeper
    return records


def test_a_period_with_no_home_keeper_row_is_checked_by_the_away_keeper():
    """As the released guard (ADR-035): the away keeper decides where the home keeper has no row."""
    # Both reads have the same events: the off-pitch mark reads them (ADR-144).
    right = _map(_without_keepers("homePlayers"), events=_not_swapped_events())
    assert [(p["home_attacks_right"], p["direction_source"]) for p in right.tables["periods"].to_pylist()] == [
        (True, "provider"),
        (False, "provider"),
        (False, "provider"),
        (True, "provider"),
    ]
    meta = dict(read_metadata(META))
    meta["homeTeamStartLeft"] = not meta["homeTeamStartLeft"]
    wrong = _map(_without_keepers("homePlayers"), meta, events=_not_swapped_events())
    sources = {(p["period_id"], p["direction_source"]) for p in wrong.tables["periods"].to_pylist()}
    assert sources == {(1, "keeper_anchor"), (2, "keeper_anchor"), (3, "provider"), (4, "provider")}
    assert wrong.tables["tracking"].equals(right.tables["tracking"])
    assert (right.report.unchecked_periods, wrong.report.unchecked_periods) == (0, 0)


def test_a_period_with_no_keeper_of_either_team_keeps_the_provider_direction_and_is_counted():
    """The released guard warns; the read states ``provider_unchecked`` and counts the period in the report."""
    match = _map(_without_keepers("homePlayers", "awayPlayers"))
    periods = match.tables["periods"].to_pylist()
    assert [(p["home_attacks_right"], p["direction_source"]) for p in periods] == [
        (True, "provider_unchecked"),
        (False, "provider_unchecked"),
        (False, "provider_unchecked"),
        (True, "provider_unchecked"),
    ]
    assert match.report.unchecked_periods == 4


# ---------------------------------------------------------------------------------------------- T8, T11


def test_t8_a_repeated_record_never_moves_its_periods_bounds():
    """The rows of ``tracking`` alone set the bounds; a repeat (in ``tracking_repeats``) has no say."""
    records = _records()
    base = _map(records).tables["periods"].to_pylist()
    late = {**records[0], "periodElapsedTime": 9999.0}  # a later copy of the first record of period 1
    match = _map([*records, late])
    assert match.tables["tracking_repeats"].num_rows == 23 + 23
    assert match.tables["periods"].to_pylist() == base
    end = max(r["timestamp"] for r in match.tables["tracking"].to_pylist() if r["period_id"] == 1)
    assert base[0]["end_timestamp"] == end


def test_t8_each_period_starts_at_its_zero(match):
    tracking = match.tables["tracking"].to_pylist()
    for period in match.tables["periods"].to_pylist():
        stamps = [r["timestamp"] for r in tracking if r["period_id"] == period["period_id"]]
        assert min(stamps) == period["start_timestamp"] == timedelta(0)
        assert max(stamps) == period["end_timestamp"] == period["duration"]
        assert period["zero_source"] == "period_clock"


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t11_each_id_has_its_declared_form(match, name):
    assert table_id_violations(match.tables[name], DECLARED[name], "gradientsports") == {}


# ---------------------------------------------------------------------------------------------- damaged files


def _damaged(records: list[dict] | None = None, meta: dict | None = None, roster: list[dict] | None = None) -> str:
    with pytest.raises(GradientsportsFileError) as caught:
        _map(records if records is not None else _records(), meta, roster)
    return str(caught.value)


def test_a_frame_whose_event_copy_differs_from_the_first_copy_is_a_damaged_file():
    records = _records()
    records[1] = copy.deepcopy(records[1])
    records[1]["game_event"]["team_name"] = "Other"  # frame 1001 carries the game event of frame 1000
    assert "game_event.team_name" in _damaged(records) and "first copy of game_event_id 7001000" in _damaged(records)


def test_a_game_ref_id_of_another_match_is_a_damaged_file():
    records = _records()
    records[0] = {**records[0], "gameRefId": 1.0}
    assert "field gameRefId: 1.0 is not the match '99998'" in _damaged(records)


def test_a_second_other_value_of_a_delivery_fact_is_a_damaged_file():
    records = _records()
    records[9] = {**records[9], "version": "9.9.8"}
    assert "version" in _damaged(records)
    records[9] = {**records[9], "version": "9.9.9"}
    _map(records)  # the same value again is no damage


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda r: r["homePlayers"][0].update(jerseyNum="99"), "homePlayers[].jerseyNum"),
        (lambda r: r.update(balls=r["balls"] * 2), "balls"),
        (lambda r: r["awayPlayers"].append(dict(r["awayPlayers"][0])), "awayPlayers[].jerseyNum"),  # held 0
        (lambda r: r["homePlayers"][0].update(x="1.0"), "homePlayers[].x"),
        (lambda r: r["awayPlayers"][0].update(confidence="SURE"), "awayPlayers[].confidence"),
        (lambda r: r["balls"][0].update(visibility="HIDDEN"), "balls[].visibility"),
        (lambda r: r.update(frameNum=None), "frameNum"),
        (lambda r: r["game_event"].update(game_id=1), "game_event.game_id"),
        (lambda r: r.update(game_event_id=None), "game_event_id"),
    ],
)
def test_a_frame_record_that_does_not_read_is_a_damaged_file(change, field):
    records = _records()
    records[0] = copy.deepcopy(records[0])
    change(records[0])
    assert f"field {field}" in _damaged(records)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda m, r: m["stadium"]["pitches"].append(m["stadium"]["pitches"][0]), "stadium.pitches"),
        (lambda m, r: m.update(id=None), "id"),
        (lambda m, r: r[1].update(shirtNumber=r[0]["shirtNumber"]), "shirtNumber"),
        (lambda m, r: r[0]["team"].update(name="Other"), "team.name"),
        (lambda m, r: r[0]["team"].update(id="300"), "team.id"),
    ],
)
def test_a_metadata_or_roster_that_does_not_read_is_a_damaged_file(change, field):
    meta = copy.deepcopy(dict(read_metadata(META)))
    roster = [copy.deepcopy(dict(r)) for r in read_roster(ROSTER)]
    change(meta, roster)
    assert f"field {field}" in _damaged(meta=meta, roster=roster)


@pytest.mark.parametrize(
    ("field", "written"),
    [
        ("game_event.inserted_at", "2030-06-01T20:00:00+02:00"),
        ("game_event.updated_at", "2030-06-01T21:00:00Z"),
        ("possession_event.inserted_at", "2030-06-01T20:00:01+02:00"),
        ("possession_event.updated_at", "2030-06-01T21:00:01Z"),
        ("generatedTime", "2030-06-02T07:00:00.123456"),
        ("smoothedTime", "2030-06-03T07:00:00.654321"),
    ],
)
def test_a_stamp_in_the_form_of_the_other_kind_is_a_damaged_file(field, written):
    """Each stamp has one reader, and the reader of the kick-off (an offset or none) is not it. A record stamp
    (``inserted_at``, ``updated_at``) has no zone, so one with an offset is damage; a delivery time
    (``generatedTime``, ``smoothedTime``) is an instant, so one with no offset is damage. Held 0 of each."""
    records = _records()
    record = records[0] = copy.deepcopy(records[0])
    *parents, name = field.split(".")
    target = record[parents[0]] if parents else record
    target[name] = written
    assert f"field {field}: {written!r} does not read as its kind" in _damaged(records)


def test_the_read_names_the_damaged_file(tmp_path):
    records = _records()
    records[0] = {**records[0], "frameNum": "x"}
    with pytest.raises(GradientsportsFileError) as caught:
        read_gradientsports_match(META, ROSTER, _write_tracking(records, tmp_path))
    assert caught.value.file == str(tmp_path / "tracking.jsonl.bz2")


def test_an_event_object_with_no_game_id_has_nothing_to_check():
    """As a DFL event with no ``MatchId``: an event object with no ``game_id`` names no other match, so it reads; a
    ``game_id`` of another match is damage (above). Held: ``game_id`` null in 0 of 3,263,344 and 0 of 128,700."""
    records = _records()
    index = next(i for i, r in enumerate(records) if r.get("game_event"))
    records[index] = copy.deepcopy(records[index])
    del records[index]["game_event"]["game_id"]
    events = _map(records).tables["tracking_game_events_gradientsports"]
    assert records[index]["game_event_id"] is not None and events.num_rows > 0


@pytest.mark.parametrize("content", [b"BZh91AY&SYdamaged", b'{"frameNum": 1}\xff\n'])
def test_a_tracking_file_that_does_not_decompress_or_decode_is_a_damaged_file(tmp_path, content):
    path = tmp_path / "tracking.jsonl"
    path.write_bytes(content)
    with pytest.raises(GradientsportsFileError, match="does not read") as caught:
        read_gradientsports_match(META, ROSTER, path)
    assert caught.value.file == str(path)


def test_a_period_with_no_provider_direction_takes_the_keepers_direction(match):
    """The owner's decision of 2026-12-12 23:29 EST (option A): with a null extra-time flag the keepers alone orient
    periods 3 and 4 (``keeper_only``), to the positions of the read with the flag."""
    meta = {**dict(read_metadata(META)), "homeTeamStartLeftExtraTime": None}
    blank = _map(_records(), meta)
    periods = {
        r["period_id"]: (r["home_attacks_right"], r["direction_source"]) for r in blank.tables["periods"].to_pylist()
    }
    given = {r["period_id"]: r["home_attacks_right"] for r in match.tables["periods"].to_pylist()}
    assert periods == {
        1: (True, "provider"),
        2: (False, "provider"),
        3: (given[3], "keeper_only"),
        4: (given[4], "keeper_only"),
    }
    for name in ("tracking", "tracking_repeats", "tracking_smoothed_gradientsports"):
        assert blank.tables[name].equals(match.tables[name]), name
    assert any(r["period_id"] in (3, 4) and r["x"] is not None for r in blank.tables["tracking"].to_pylist())
    assert (blank.report.unchecked_periods, blank.report.unoriented_periods) == (0, 0)


def test_a_period_with_no_provider_direction_and_no_keeper_has_null_positions_and_is_counted():
    meta = {**dict(read_metadata(META)), "homeTeamStartLeftExtraTime": None}
    match = _map(_without_keepers("homePlayers", "awayPlayers"), meta)
    periods = {
        r["period_id"]: (r["home_attacks_right"], r["direction_source"]) for r in match.tables["periods"].to_pylist()
    }
    assert periods == {
        1: (True, "provider_unchecked"),
        2: (False, "provider_unchecked"),
        3: (None, None),
        4: (None, None),
    }
    rows = [r for r in match.tables["tracking"].to_pylist() if r["period_id"] in (3, 4)]
    assert rows and all(r["x"] is None and r["y"] is None for r in rows)
    assert (match.report.unchecked_periods, match.report.unoriented_periods) == (2, 2)


# ------------------------------------------------------------------------------- a swapped tracking period


def _swapped_events(period: int, *, swapped: bool = True) -> list[dict]:
    """The fixture events and, in ``period``, enough records that vote "swapped" (or, with ``swapped=False``, "not
    swapped") for the swap test to decide."""
    events = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
    return [*events, *voters(template_of(events, period), period, MIN_VOTES, swapped=swapped, first_id=910_000)]


def _made_id(row: dict) -> int:
    """The game event id of an event row (its id is ``gameEventId:possessionEventId``); -1 where it has none."""
    game_event = row["event_id"].split(":")[0]
    return int(game_event) if game_event else -1


def _raw_positions(match, table: str, team_of_row, label_of_row) -> collections.Counter:
    """The rows of period 1 of a table, as (frame, copy, team, label, x, y) in the provider's frame (each table
    oriented by its period's final direction)."""
    (row,) = [p for p in match.tables["periods"].to_pylist() if p["period_id"] == 1]
    sign = 1.0 if row["home_attacks_right"] else -1.0
    return collections.Counter(
        (r["frame_id"], r.get("copy_index", 0), team_of_row(r), label_of_row(r), r["x"] * sign, r["y"] * sign)
        for r in match.tables[table].to_pylist()
        if r["period_id"] == 1 and r.get("player_id") != "ball"
    )


def test_a_swapped_tracking_period_has_its_player_rows_under_the_right_team_with_no_player():
    plain = _map(_records(), events=_not_swapped_events())
    match = _map(_records(), events=_swapped_events(1))
    jersey = {p["player_id"]: p["jersey_number"] for p in plain.tables["players"].to_pylist()}
    team = {p["player_id"]: p["team_id"] for p in plain.tables["players"].to_pylist()}
    other = {HOME: AWAY, AWAY: HOME}
    # The precondition: period 1 has player rows, and a repeated frame record, in the plain read.
    assert any(r["period_id"] == 1 and r["player_id"] != "ball" for r in plain.tables["tracking_repeats"].to_pylist())
    expected = _raw_positions(plain, "tracking", lambda r: other[r["team_id"]], lambda r: jersey[r["player_id"]])
    expected += _raw_positions(
        plain, "tracking_repeats", lambda r: other[r["team_id"]], lambda r: jersey[r["player_id"]]
    )
    unidentified = _raw_positions(match, "tracking_unidentified", lambda r: r["team_id"], lambda r: r["label_in_frame"])
    assert unidentified == expected and len(expected) > 0
    for name in ("tracking", "tracking_repeats"):  # the period's ball rows stay; no player row stays
        rows = [r for r in match.tables[name].to_pylist() if r["period_id"] == 1]
        assert rows and {r["player_id"] for r in rows} == {"ball"}, name
    smoothed = [r for r in match.tables["tracking_smoothed_gradientsports"].to_pylist() if r["period_id"] == 1]
    assert smoothed and {r["player_id"] for r in smoothed} == {"ball"}
    plain_smoothed = [
        r
        for r in plain.tables["tracking_smoothed_gradientsports"].to_pylist()
        if r["period_id"] == 1 and r["player_id"] != "ball"
    ]
    moved = match.tables["tracking_smoothed_unidentified_gradientsports"].to_pylist()
    assert plain_smoothed and sorted(
        (r["frame_id"], r["copy_index"], other[team[r["player_id"]]], jersey[r["player_id"]], r["smoothed_index"])
        for r in plain_smoothed
    ) == sorted((r["frame_id"], r["copy_index"], r["team_id"], r["label_in_frame"], r["smoothed_index"]) for r in moved)
    # The other periods keep their rows by player.
    assert {r["period_id"] for r in match.tables["tracking_unidentified"].to_pylist()} == {1}
    assert any(r["period_id"] == 2 and r["player_id"] != "ball" for r in match.tables["tracking"].to_pylist())


def test_a_swapped_tracking_period_keeps_the_provider_direction_unchecked_and_is_marked():
    meta = dict(read_metadata(META))
    match = _map(_records(), meta=meta, events=_swapped_events(1))
    (row,) = [p for p in match.tables["periods"].to_pylist() if p["period_id"] == 1]
    assert (row["direction_source"], row["team_lists_swapped"]) == ("provider_unchecked", True)
    assert row["home_attacks_right"] is meta["homeTeamStartLeft"]  # period 1: home starts left, so attacks right
    assert match.report.swapped_periods == 1 and match.report.unchecked_periods >= 1
    # The ball rows and the event positions take the provider direction, as the tracking does.
    ball = [r for r in match.tables["tracking"].to_pylist() if r["period_id"] == 1 and r["x"] is not None]
    raw = {
        (r["period"], r["frameNum"]): r["balls"][0]["x"]
        for r in _records()
        if r.get("balls") and r["balls"][0]["x"] is not None
    }
    sign = 1.0 if row["home_attacks_right"] else -1.0
    assert ball and all(r["x"] == raw[(1, r["frame_id"])] * sign for r in ball)
    made = [r for r in match.tables["events"].to_pylist() if 910_000 <= _made_id(r) < 910_000 + MIN_VOTES]
    assert made and {(r["x"], r["y"]) for r in made} == {(AT_BALL[0] * sign, AT_BALL[1] * sign)}


def test_the_event_lists_of_a_swapped_tracking_period_take_the_repaired_side_and_keep_the_label():
    match = _map(_records(), events=_swapped_events(1))
    rows = [r for r in match.tables["event_players_gradientsports"].to_pylist() if 910_000 <= _made_id(r) < 910_100]
    assert rows
    sides = {(r["playerId"], r["jerseyNum"]): r["side"] for r in rows}
    # The made records give 1002 in the home list and 2002 in the away list: each list is under the other team.
    assert sides == {("1002", 2): "away", ("2002", 2): "home"}


def test_a_label_given_twice_in_one_list_of_a_swapped_period_is_a_damaged_file():
    records = _records()
    first = next(r for r in records if r.get("period") == 1 and r["homePlayers"])
    first["homePlayers"].append(copy.deepcopy(first["homePlayers"][0]))
    with pytest.raises(GradientsportsFileError, match="held twice"):
        _map(records, events=_swapped_events(1))


def _made_voters(period: int, home_item: tuple[float, float] | None, away_item: tuple[float, float] | None) -> list:
    """The fixture events and MIN_VOTES made records of ``period`` (the home team acting, the ball at AT_BALL), each
    with its home and away item at the given positions (``None``: an empty list)."""
    events = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
    made = voters(template_of(events, period), period, MIN_VOTES, swapped=True, first_id=910_000)
    for record in made:
        for name, position in (("homePlayers", home_item), ("awayPlayers", away_item)):
            if position is None:
                record[name] = []
            else:
                record[name][0].update(x=position[0], y=position[1])
    return [*events, *made]


@pytest.mark.parametrize(("away_dx", "swapped"), [(3.0, 1), (3.0 + 1e-6, 0)])
def test_an_item_votes_within_3_m_of_the_ball_and_not_beyond(away_dx, swapped):
    far = (AT_BALL[0] + 40.0, AT_BALL[1])
    match = _map(_records(), events=_made_voters(1, far, (AT_BALL[0] + away_dx, AT_BALL[1])))
    assert match.report.swapped_periods == swapped


def test_of_two_items_at_the_same_distance_the_acting_teams_list_wins():
    # The swap test: a tie votes "own". Each made record has the home item and the away item 2 m from the ball.
    match = _map(_records(), events=_made_voters(1, (AT_BALL[0] - 2.0, AT_BALL[1]), (AT_BALL[0] + 2.0, AT_BALL[1])))
    assert match.report.swapped_periods == 0
    swapped = _map(_records(), events=_made_voters(1, (AT_BALL[0] - 2.5, AT_BALL[1]), (AT_BALL[0] + 2.0, AT_BALL[1])))
    assert swapped.report.swapped_periods == 1  # non-vacuity: the away item nearer by 0.5 m votes "other"


def test_a_record_with_an_empty_list_gives_no_vote():
    # The away item is at the ball, but the acting team's list is empty: no vote, so period 1 is not decided.
    match = _map(_records(), events=_made_voters(1, None, AT_BALL))
    assert match.report.swapped_periods == 0
    both = _map(_records(), events=_made_voters(1, (AT_BALL[0] + 40.0, AT_BALL[1]), AT_BALL))
    assert both.report.swapped_periods == 1  # non-vacuity: with both lists the same records decide "swapped"


def _with_shootout(events: list[dict]) -> list[dict]:
    """``events`` and a shoot-out: an END of period 4 after its last record, then one record of period 4 after the END
    (the provider's period of the shoot-out record, moved to period 5)."""
    last = max((r for r in events if r["gameEvents"]["period"] == 4), key=lambda r: r["startTime"])
    end, kick = copy.deepcopy(last), copy.deepcopy(last)
    end.update(gameEventId=980_000, possessionEventId=None, startTime=last["startTime"] + 5.0)
    end["gameEvents"].update(gameEventType="END", period=4)
    kick.update(gameEventId=980_001, possessionEventId=None, startTime=last["startTime"] + 15.0)
    kick["gameEvents"].update(gameEventType="OTB", period=4)
    return [*events, end, kick]


def _with_period_5_frames(records: list[dict]) -> list[dict]:
    """``records`` and three frame records that the provider gives as period 5 (copies of period 4's first ones)."""
    source = [r for r in records if r.get("period") == 4 and r.get("homePlayers")][:3]
    last_frame = max(r["frameNum"] for r in records)
    made = []
    for i, record in enumerate(source):
        frame = copy.deepcopy(record)
        frame.update(period=5, frameNum=last_frame + 1 + i)
        for key in ("game_event_id", "game_event", "possession_event_id", "possession_event"):
            frame.pop(key, None)
        made.append(frame)
    return [*records, *made]


@pytest.mark.parametrize(
    ("period_4_votes", "mark"),
    [("swapped", True), ("not_swapped", False), ("none", None)],
)
def test_the_frames_the_provider_gives_as_period_5_follow_the_shoot_out_source_period(period_4_votes, mark):
    # Period 5 takes the decision of the provider's period that its shoot-out records come from, in each table:
    # true, false, or null where period 4 has no votes and the test does not decide (the owner's decision of
    # 2026-12-13).
    source = {
        "swapped": lambda: _swapped_events(4),
        "not_swapped": lambda: _swapped_events(4, swapped=False),
        "none": _not_swapped_events,  # votes in periods 1 and 2 only
    }[period_4_votes]()
    match = _map(_with_period_5_frames(_records()), events=_with_shootout(source))
    (row,) = [p for p in match.tables["periods"].to_pylist() if p["period_id"] == 5]
    assert row["team_lists_swapped"] is mark
    source_swapped = mark is True
    players = [r for r in match.tables["tracking"].to_pylist() if r["period_id"] == 5 and r["player_id"] != "ball"]
    moved = [r for r in match.tables["tracking_unidentified"].to_pylist() if r["period_id"] == 5]
    smoothed = [
        r for r in match.tables["tracking_smoothed_unidentified_gradientsports"].to_pylist() if r["period_id"] == 5
    ]
    if source_swapped:
        assert players == [] and moved and smoothed
        assert any(r["period_id"] == 5 for r in match.tables["tracking"].to_pylist())  # the ball rows stay
    else:
        assert players and moved == [] and smoothed == []


@pytest.mark.parametrize("period_4_swapped", [True, False])
def test_a_period_5_that_the_provider_gives_itself_with_no_moved_record_has_a_null_mark(period_4_swapped):
    # Where the provider gives period 5 itself and moves no record, the swap test decides
    # nothing for it: its mark is null, also when period 4 is decided (true or false), and its frames stay as given.
    match = _map(_with_period_5_frames(_records()), events=_swapped_events(4, swapped=period_4_swapped))
    marks = {p["period_id"]: p["team_lists_swapped"] for p in match.tables["periods"].to_pylist()}
    assert marks[4] is period_4_swapped  # the precondition: period 4 is decided
    assert marks[5] is None
    players = [r for r in match.tables["tracking"].to_pylist() if r["period_id"] == 5 and r["player_id"] != "ball"]
    assert players  # the frames of period 5 stay as given
    assert not [r for r in match.tables["tracking_unidentified"].to_pylist() if r["period_id"] == 5]


def test_a_swapped_tracking_period_with_no_provider_direction_has_null_positions_in_each_table():
    meta = {**dict(read_metadata(META)), "homeTeamStartLeftExtraTime": None}
    match = _map(_records(), meta=meta, events=_swapped_events(3))
    (row,) = [p for p in match.tables["periods"].to_pylist() if p["period_id"] == 3]
    # No flag, and no keeper row that the period keeps: no direction, and the mark.
    assert (row["home_attacks_right"], row["direction_source"], row["team_lists_swapped"]) == (None, None, True)
    for name in ("tracking_unidentified", "tracking_smoothed_unidentified_gradientsports"):
        rows = [r for r in match.tables[name].to_pylist() if r["period_id"] == 3]
        assert rows and all(r["x"] is None and r["y"] is None for r in rows), name


def test_the_left_out_rows_of_the_tracking_file_come_before_those_of_the_events_file():
    # The order of the left_out table, as released: the tracking file's rows first, then the events file's.
    records = _records()
    records[3] = {**records[3], "period": None}
    events = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
    events[5] = {**events[5], "gameEvents": {**events[5]["gameEvents"], "period": 0}}
    match = _map(records, events=events)
    rows = [(r["source"], r["reason"], r["record_index"]) for r in match.tables["left_out"].to_pylist()]
    assert rows == [("gradientsports_tracking", "no_period", 3), ("gradientsports_events", "period_outside_domain", 5)]


def test_the_match_holds_each_common_table(match):
    # Each adapter gives each table of common_tables(), with no rows where the provider has none.
    for table in common_tables():
        assert table.name in match.tables, table.name
        assert_schema(match.tables[table.name], table)
