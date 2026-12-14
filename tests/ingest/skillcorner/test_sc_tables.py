"""SkillCorner tracking end to end on the open match 1886347 (forms A, B and C): T1-T6, T8 (each period's zero), T9,
T11, the keeper anchor and the damaged-file cases (ADR-142). The events of the match are read in S3."""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
from datetime import timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema, table_id_violations, to_pandas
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
from silly_kicks.ingest.skillcorner import (
    FRAMES_SKILLCORNER,
    MATCH_INFORMATION_SKILLCORNER,
    PERIODS_SKILLCORNER,
    PLAYER_PERIODS_SKILLCORNER,
    PLAYER_SEQUENCES_SKILLCORNER,
    PLAYERS_SKILLCORNER,
    SkillcornerFileError,
    read_skillcorner_match,
)
from silly_kicks.ingest.skillcorner._map import DECLARED_MATCH, DECLARED_TRACKING, map_match
from silly_kicks.ingest.skillcorner._read import read_match, read_tracking

OPEN = Path(__file__).resolve().parents[2] / "datasets" / "skillcorner" / "open_1886347"
MATCH = OPEN / "1886347_match.json"
FRAMES = OPEN / "1886347_tracking_extrapolated_cut.jsonl"
HOME, AWAY = "4177", "1805"
NOMINAL_ZERO_S = {1: 0, 2: 2700}

DECLARED = {
    t.name: t
    for t in (
        METADATA,
        TEAMS,
        PLAYERS,
        PLAYERS_SKILLCORNER,
        PLAYER_PERIODS_SKILLCORNER,
        PLAYER_SEQUENCES_SKILLCORNER,
        PERSONS,
        PERIODS,
        PERIODS_SKILLCORNER,
        TRACKING,
        TRACKING_ABSENT,
        TRACKING_REPEATS,
        TRACKING_UNIDENTIFIED,
        OFFICIALS_TRACKING,
        FRAMES_SKILLCORNER,
        MATCH_INFORMATION_SKILLCORNER,
        LEFT_OUT,
    )
}


def _cutter():
    spec = importlib.util.spec_from_file_location("_sc_cut", OPEN / "_cut_tracking.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def match():
    return read_skillcorner_match(MATCH, FRAMES)


def _records() -> list[dict]:
    return [dict(record) for _, record in read_tracking(FRAMES)]


def _meta() -> dict:
    return copy.deepcopy(dict(read_match(MATCH)))


def _map(records: list[dict] | None = None, meta: dict | None = None):
    return map_match(meta if meta is not None else _meta(), enumerate(records if records is not None else _records()))


def _seconds(clock: str) -> float:
    parts = [float(p) for p in clock.split(":")]
    return parts[-1] + 60 * parts[-2] + 3600 * (parts[-3] if len(parts) > 2 else 0)


# ------------------------------------------------------------------------------------------------- the fixture


def test_the_cut_is_the_frames_that_its_rule_names():
    """Each line of the cut is a frame that the committed events name in the first 10 minutes of its period, the first
    line of a period, or the first line of the published file (README; ``_cut_tracking.py``)."""
    named = _cutter().cut_frames(OPEN / "1886347_dynamic_events.csv")
    records = _records()
    firsts = {min(r["frame"] for r in records if r["period"] == p) for p in (1, 2)}
    assert {r["frame"] for r in records} == named | firsts | {0}
    assert (len(named), len(records)) == (809, 812)


def test_the_fixture_holds_each_case_that_the_map_reads():
    records = _records()
    assert records[0]["period"] is None  # a record with no period
    assert {r["period"] for r in records} == {None, 1, 2}
    assert any(r["possession"]["group"] is None for r in records[1:])
    assert any(r["possession"]["player_id"] is not None for r in records)
    assert any(r["ball_data"]["x"] is None for r in records[1:])  # a frame with no ball position
    assert any(p["is_detected"] is False for r in records for p in r["player_data"])
    assert any(r["image_corners_projection"]["x_top_left"] is not None for r in records)
    assert _meta()["home_team_side"] == ["right_to_left", "left_to_right"]


# ---------------------------------------------------------------------------------------------- T1, T2, T9


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t1_t2_t9_each_table_has_its_schema_domains_and_key(match, name):
    table = match.tables[name]
    assert_schema(table, DECLARED[name])
    assert_domain(table, DECLARED[name])
    assert_key(table, DECLARED[name])


def test_t9_each_frame_has_one_timestamp(match):
    stamps: dict[tuple[int, int], set] = {}
    for row in match.tables["tracking"].to_pylist():
        stamps.setdefault((row["period_id"], row["frame_id"]), set()).add(row["timestamp"])
    assert all(len(s) == 1 for s in stamps.values())


# ---------------------------------------------------------------------------------------------- T3


def _paths(value: object, declared: object, prefix: str = "") -> set[str]:
    out: set[str] = set()
    if isinstance(value, dict):
        assert isinstance(declared, dict), prefix
        for key, item in value.items():
            assert key in declared, f"{prefix}{key} has no home"
            out |= {f"{prefix}{key}"} | _paths(item, declared[key], f"{prefix}{key}.")
    elif isinstance(value, list):
        for item in value:
            out |= _paths(item, declared[0], prefix)  # type: ignore[index]
    return out


def test_t3_each_field_of_each_file_has_a_home():
    """Each key of the match file and of each frame record is in the declared structure, whose every leaf has a
    column (the map)."""
    seen = _paths(_meta(), DECLARED_MATCH)
    for record in _records():
        seen |= _paths(record, DECLARED_TRACKING)
    assert {"players.playing_time.by_period.minutes_tip", "home_team_kit.season.end_year"} <= seen
    assert {"image_corners_projection.y_top_right", "player_data.is_detected", "possession.group"} <= seen


def test_t3_each_record_is_a_row_or_a_left_out_row(match):
    records = len(_records())
    assert match.report.records_read == records
    left = [r for r in match.tables["left_out"].to_pylist() if r["source"] == "skillcorner_tracking"]
    assert match.tables["frames_skillcorner"].num_rows + len(left) == records
    assert [(r["reason"], r["record_index"]) for r in left] == [("no_period", 0)]
    assert match.tables["tracking_repeats"].num_rows == 0


# ---------------------------------------------------------------------------------------------- T4


def test_t4_the_frame_values_against_the_source(match):
    """Period 1 is recorded right to left (``home_team_side``): its rows are reflected; period 2 is as given."""
    records = {(r["period"], r["frame"]): r for r in _records() if r["period"] is not None}
    team_of = {str(p["id"]): str(p["team_id"]) for p in _meta()["players"]}
    for row in match.tables["tracking"].to_pylist():
        record = records[(row["period_id"], row["frame_id"])]
        sign = -1.0 if row["period_id"] == 1 else 1.0
        zero = NOMINAL_ZERO_S[row["period_id"]]
        assert row["timestamp"] == timedelta(seconds=_seconds(record["timestamp"]) - zero)
        group = record["possession"]["group"]
        assert row["ball_owning_team_id"] == {None: None, "home team": HOME, "away team": AWAY}[group]
        owner = record["possession"]["player_id"]
        assert row["ball_owning_player_id"] == (None if owner is None else str(owner))
        assert row["ball_state"] is None and row["confidence"] is None and row["speed"] is None
        if row["player_id"] == "ball":
            ball = record["ball_data"]
            expected = (None, None) if ball["x"] is None else (sign * ball["x"], sign * ball["y"])
            assert (row["x"], row["y"], row["z"], row["is_detected"]) == (*expected, ball["z"], ball["is_detected"])
            continue
        source = next(p for p in record["player_data"] if str(p["player_id"]) == row["player_id"])
        assert row["team_id"] == team_of[row["player_id"]]
        assert (row["x"], row["y"]) == (sign * source["x"] + 0.0, sign * source["y"] + 0.0)
        assert row["is_detected"] == source["is_detected"] and row["z"] is None
    counts = {(r["period"], r["frame"]): 1 + len(r["player_data"]) for r in records.values()}
    assert match.tables["tracking"].num_rows == sum(counts.values())


def test_t4_the_image_corners_are_oriented_as_tracking(match):
    records = {(r["period"], r["frame"]): r for r in _records() if r["period"] is not None}
    for row in match.tables["frames_skillcorner"].to_pylist():
        corners = records[(row["period_id"], row["frame_id"])]["image_corners_projection"]
        sign = -1.0 if row["period_id"] == 1 else 1.0
        for name, value in corners.items():
            got = row[f"image_corners_projection_{name}"]
            assert got == (None if value is None else sign * value + 0.0), name


def test_t4_the_match_file_tables(match):
    meta = _meta()
    (row,) = match.tables["metadata"].to_pylist()
    assert (row["game_id"], row["home_team_id"], row["away_team_id"]) == ("1886347", HOME, AWAY)
    assert (row["pitch_length"], row["pitch_width"], row["fps"]) == (meta["pitch_length"], meta["pitch_width"], None)
    assert str(row["game_date"]) == meta["date_time"][:10]
    assert (row["z_source"], row["speed_source"], row["orientation"]) == ("estimated", "absent", "static_home_away")
    players = {r["player_id"]: r for r in match.tables["players"].to_pylist()}
    assert len(players) == len(meta["players"])
    source = meta["players"][0]
    player = players[str(source["id"])]
    assert (player["first_name"], player["last_name"], player["nickname"]) == (
        source["first_name"] or None,
        source["last_name"] or None,
        source["short_name"],
    )
    assert player["jersey_number"] == source["number"] and player["position"] == source["player_role"]["acronym"]
    keepers = {r["player_id"] for r in players.values() if r["is_goalkeeper"]}
    assert keepers == {"51009", "285188"}  # player_role.acronym GK, one per team
    companion = {r["player_id"]: r for r in match.tables["players_skillcorner"].to_pylist()}[str(source["id"])]
    assert str(companion["birthday"]) == source["birthday"] and companion["team_player_id"] == str(
        source["team_player_id"]
    )
    by_period = match.tables["player_periods_skillcorner"].to_pylist()
    assert len(by_period) == sum(len(p["playing_time"]["by_period"] or []) for p in meta["players"])
    (info,) = match.tables["match_information_skillcorner"].to_pylist()
    assert (info["home_minutes_tip"], info["away_minutes_otip"]) == (
        meta["home_team_playing_time"]["minutes_tip"],
        meta["away_team_playing_time"]["minutes_otip"],
    )
    assert (info["home_score"], info["round_number"]) == (
        meta["home_team_score"],
        meta["competition_round"]["round_number"],
    )
    assert info["date_time"].isoformat() == meta["date_time"].replace("Z", "+00:00")
    sides = [
        (r["period_id"], r["home_team_side"], r["period_name"]) for r in match.tables["periods_skillcorner"].to_pylist()
    ]
    assert sides == [(1, "right_to_left", "period_1"), (2, "left_to_right", "period_2")]
    assert match.tables["persons"].num_rows == 0  # the coaches of this match file are null


def test_t4_a_coach_and_a_referee_are_persons():
    meta = _meta()
    meta["home_team_coach"] = {"id": 159, "first_name": "", "last_name": "Made"}  # made values: no held person record
    meta["referees"] = [{"id": 7, "first_name": "A", "last_name": "B"}]
    persons = {r["person_id"]: r for r in _map(meta=meta).tables["persons"].to_pylist()}
    assert (persons["159"]["person_kind"], persons["159"]["team_id"], persons["159"]["first_name"]) == (
        "coach",
        HOME,
        None,
    )
    assert (persons["7"]["person_kind"], persons["7"]["team_id"]) == ("referee", None)


def test_a_person_given_twice_keeps_the_first_row_and_sets_the_second_aside():
    """Held: 2 of 909 match files give one person as the coach of both teams. The first item in file order keeps its
    row; the second object goes to ``left_out`` with its field; the match keeps every table."""
    meta = _meta()
    coach = {"id": 82, "first_name": "Made", "last_name": "Coach"}  # made values: no held person record
    meta["home_team_coach"], meta["away_team_coach"] = dict(coach), dict(coach)
    match = _map(meta=meta)
    (person,) = match.tables["persons"].to_pylist()
    assert (person["person_id"], person["team_id"], person["person_kind"]) == ("82", HOME, "coach")
    rows = [r for r in match.tables["left_out"].to_pylist() if r["source"] == "skillcorner_match_person"]
    assert [(r["reason"], r["record_index"], json.loads(r["record"])) for r in rows] == [
        ("key_held_twice", 1, {"away_team_coach": coach})
    ]
    assert match.report.left_out == {"no_period": 1, "key_held_twice": 1}
    assert match.tables["tracking"].equals(_map().tables["tracking"])


# ---------------------------------------------------------------------------------------------- the three forms


def _in_record_order(kind: pa.DataType, samples: list) -> pa.DataType:
    """The inferred type, with the fields of each struct in the order in which the records first give the keys.

    pyarrow before 24 sorts the fields of a struct that ``Table.from_pylist`` infers (23.0.1: ``is_detected``, ``x``,
    ``y``, ``z``); 24 keeps the records' order. The Parquet file must hold the records' order on each version, so
    that a ``left_out`` record from form C is the record of form A.
    """
    if pa.types.is_struct(kind):
        dicts = [sample for sample in samples if isinstance(sample, dict)]
        names = list(dict.fromkeys(name for sample in dicts for name in sample))
        return pa.struct(
            [pa.field(n, _in_record_order(kind.field(n).type, [sample.get(n) for sample in dicts])) for n in names]
        )
    if pa.types.is_list(kind):
        items = [item for sample in samples if isinstance(sample, list) for item in sample]
        return pa.list_(_in_record_order(kind.value_type, items))
    return kind


def test_forms_b_and_c_give_the_tables_of_form_a(match, tmp_path):
    """Form B: the same records as a gzip JSON array; form C: the same records in Parquet (``frame`` int32,
    ``period`` int8, as the held form C files)."""
    records = _records()
    form_b = tmp_path / "tracking.json.gz"
    form_b.write_bytes(gzip.compress(json.dumps(records).encode("utf-8")))
    inferred = pa.Table.from_pylist(records).schema
    names = list(dict.fromkeys(name for record in records for name in record))
    schema = pa.schema(
        [pa.field(n, _in_record_order(inferred.field(n).type, [record.get(n) for record in records])) for n in names]
    )
    table = pa.Table.from_pylist(records, schema=schema)
    assert table.schema.names[:3] == ["frame", "timestamp", "period"]
    table = table.set_column(0, "frame", table["frame"].cast(pa.int32()))
    table = table.set_column(2, "period", table["period"].cast(pa.int8()))
    form_c = tmp_path / "tracking.parquet"
    pq.write_table(table, form_c)
    for path in (form_b, form_c):
        other = read_skillcorner_match(MATCH, path)
        assert other.report == match.report
        for name in DECLARED:
            assert other.tables[name].equals(match.tables[name]), (path.name, name)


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
        ({"timestamp": None}, "no_time"),
        ({"period": 7}, "period_outside_domain"),
        ({"possession": {"player_id": 51009.5, "group": "home team"}}, "id_not_integer"),
        ({"period": None, "extra": 1}, "no_period"),  # two reasons: the one that takes the row away
    ],
)
def test_t6_a_record_with_no_row_goes_whole_to_left_out(change, reason):
    records = _records()
    records[3] = {**records[3], **change}
    match = _map(records)
    rows = {(r["record_index"]): r for r in match.tables["left_out"].to_pylist()}
    assert (rows[3]["source"], rows[3]["reason"]) == ("skillcorner_tracking", reason)
    assert json.loads(rows[3]["record"]) == json.loads(json.dumps(records[3]))
    assert match.report.left_out == ({"no_period": 2} if reason == "no_period" else {"no_period": 1, reason: 1})
    assert records[3]["frame"] not in {r["frame_id"] for r in match.tables["tracking"].to_pylist()}


def test_t6_new_content_keeps_its_rows_and_goes_to_left_out():
    records = _records()
    records[4] = {**records[4], "frame_quality": 0.9}
    meta = _meta()
    meta["players"][0] = {**meta["players"][0], "nationality": "AUS"}
    match = _map(records, meta)
    rows = {(r["source"], r["record_index"]): r["reason"] for r in match.tables["left_out"].to_pylist()}
    assert rows == {
        ("skillcorner_tracking", 0): "no_period",
        ("skillcorner_tracking", 4): "undeclared_field",
        ("skillcorner_match", 0): "undeclared_field",
    }
    assert records[4]["frame"] in {r["frame_id"] for r in match.tables["tracking"].to_pylist()}


def test_a_repeated_record_goes_to_tracking_repeats_and_never_moves_its_periods_bounds():
    records = _records()
    last = records[-1]
    repeat = {**copy.deepcopy(records[5]), "timestamp": last["timestamp"]}
    match = _map([*records, repeat])
    repeats = match.tables["tracking_repeats"].to_pylist()
    assert repeats and {(r["frame_id"], r["copy_index"]) for r in repeats} == {(records[5]["frame"], 1)}
    assert (records[5]["period"], records[5]["frame"], 1) in {
        (r["period_id"], r["frame_id"], r["copy_index"]) for r in match.tables["frames_skillcorner"].to_pylist()
    }
    assert match.tables["periods"].equals(_map(records).tables["periods"])


# ---------------------------------------------------------------------------------------------- the direction


def test_the_side_gives_each_periods_direction_and_the_anchor_confirms_it(match):
    periods = [
        (r["period_id"], r["home_attacks_right"], r["direction_source"]) for r in match.tables["periods"].to_pylist()
    ]
    assert periods == [(1, False, "provider"), (2, True, "provider")]


def test_the_keeper_anchor_corrects_a_wrong_side():
    """With both sides given the wrong way, the home keeper sits on the half that home attacks in each period: the
    anchor reverses both periods and reflects their rows back to the positions of the true side."""
    records = _records()
    records = [*records, {**copy.deepcopy(records[5]), "timestamp": records[-1]["timestamp"]}]  # one repeat
    right = _map(records)
    meta = _meta()
    meta["home_team_side"] = ["left_to_right", "right_to_left"]
    wrong = _map(records, meta)
    periods = [
        (r["period_id"], r["home_attacks_right"], r["direction_source"]) for r in wrong.tables["periods"].to_pylist()
    ]
    assert periods == [(1, False, "keeper_anchor"), (2, True, "keeper_anchor")]
    assert right.tables["tracking_repeats"].num_rows > 0  # non-vacuity: each positioned table holds rows
    for name in ("tracking", "tracking_repeats", "frames_skillcorner"):  # each positioned table of the adapter
        assert wrong.tables[name].equals(right.tables[name]), name


def _without_players(*player_ids: int) -> list[dict]:
    records = _records()
    for record in records:
        record["player_data"] = [p for p in record["player_data"] if p["player_id"] not in player_ids]
    return records


def test_with_no_home_keeper_row_the_away_keeper_checks_the_side():
    """As the released guard (ADR-035): the away keeper decides where the home keeper has no row."""
    keepers = [r for r in _map().tables["players"].to_pylist() if r["is_goalkeeper"]]
    home_keeper = next(int(r["player_id"]) for r in keepers if r["team_id"] == HOME)
    right = _map(_without_players(home_keeper))
    meta = _meta()
    meta["home_team_side"] = ["left_to_right", "right_to_left"]
    wrong = _map(_without_players(home_keeper), meta)
    states = [
        [(r["home_attacks_right"], r["direction_source"]) for r in m.tables["periods"].to_pylist()]
        for m in (right, wrong)
    ]
    assert states == [[(False, "provider"), (True, "provider")], [(False, "keeper_anchor"), (True, "keeper_anchor")]]
    assert wrong.tables["tracking"].equals(right.tables["tracking"])


def test_a_period_with_no_keeper_of_either_team_keeps_the_side_and_is_counted():
    """The released guard warns; the read states ``provider_unchecked`` and counts the period in the report."""
    match = _map(_without_players(51009, 285188))  # the two keepers (above)
    periods = [(r["home_attacks_right"], r["direction_source"]) for r in match.tables["periods"].to_pylist()]
    assert periods == [(False, "provider_unchecked"), (True, "provider_unchecked")]
    assert match.report.unchecked_periods == 2


def test_a_period_with_no_side_takes_the_keepers_direction(match):
    """The owner's decision of 2026-12-12 23:29 EST (option A; it replaces ADR-034's geometry-only builder at
    ingestion): with no side for period 2 the keepers alone orient it (``keeper_only``), to the read with the side."""
    meta = _meta()
    meta["home_team_side"] = ["right_to_left"]
    blank = _map(meta=meta)
    periods = {
        r["period_id"]: (r["home_attacks_right"], r["direction_source"]) for r in blank.tables["periods"].to_pylist()
    }
    assert periods == {1: (False, "provider"), 2: (True, "keeper_only")}
    for name in ("tracking", "tracking_repeats", "frames_skillcorner"):
        assert blank.tables[name].equals(match.tables[name]), name
    assert any(r["period_id"] == 2 and r["x"] is not None for r in blank.tables["tracking"].to_pylist())
    assert (blank.report.unchecked_periods, blank.report.unoriented_periods) == (0, 0)


def test_a_period_with_no_side_and_no_keeper_has_null_positions_and_is_counted():
    meta = _meta()
    meta["home_team_side"] = ["right_to_left"]
    match = _map(_without_players(51009, 285188), meta)  # the two keepers
    periods = {
        r["period_id"]: (r["home_attacks_right"], r["direction_source"]) for r in match.tables["periods"].to_pylist()
    }
    assert periods == {1: (False, "provider_unchecked"), 2: (None, None)}
    rows = [r for r in match.tables["tracking"].to_pylist() if r["period_id"] == 2]
    assert rows and all(r["x"] is None and r["y"] is None for r in rows)
    assert (match.report.unchecked_periods, match.report.unoriented_periods) == (1, 1)


# ---------------------------------------------------------------------------------------------- T8, T11


def test_t8_each_period_starts_at_its_zero(match):
    """The first frame of each period is at the nominal start of the period on the match clock: 0.0 s."""
    tracking = match.tables["tracking"].to_pylist()
    for period in match.tables["periods"].to_pylist():
        stamps = [r["timestamp"] for r in tracking if r["period_id"] == period["period_id"]]
        assert min(stamps) == period["start_timestamp"] == timedelta(0)
        assert max(stamps) == period["end_timestamp"] == period["duration"]
        assert period["zero_source"] == "match_clock"


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_t11_each_id_has_its_declared_form(match, name):
    assert table_id_violations(match.tables[name], DECLARED[name], "skillcorner") == {}


# ---------------------------------------------------------------------------------------------- damaged files


def _damaged(records: list[dict] | None = None, meta: dict | None = None) -> str:
    with pytest.raises(SkillcornerFileError) as caught:
        _map(records, meta)
    return str(caught.value)


def _record_change(index: int, change):
    def apply(records: list[dict], meta: dict) -> None:
        records[index] = copy.deepcopy(records[index])
        change(records[index])

    return apply


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (_record_change(5, lambda r: r.update(frame=None)), "frame"),
        (_record_change(5, lambda r: r.update(timestamp="1:2:3")), "timestamp"),
        (_record_change(5, lambda r: r["player_data"][0].update(player_id=99)), "player_data[].player_id"),
        (_record_change(5, lambda r: r["player_data"].append(dict(r["player_data"][0]))), "player_data[].player_id"),
        (_record_change(5, lambda r: r["player_data"][0].update(x="1")), "player_data[].x"),
        (_record_change(5, lambda r: r["possession"].update(group="neutral")), "possession.group"),
        (_record_change(5, lambda r: r["possession"].update(player_id=99)), "possession.player_id"),
        (_record_change(5, lambda r: r["ball_data"].update(is_detected="yes")), "ball_data.is_detected"),
        (lambda records, meta: meta["players"][0].update(team_id=1), "team_id"),
        (lambda records, meta: meta["players"].append(dict(meta["players"][0])), "id"),
        (lambda records, meta: meta.update(home_team_side=["up", "down"]), "home_team_side[]"),
        (lambda records, meta: meta.update(pitch_length=None), "pitch_length"),
        (lambda records, meta: meta["match_periods"].append(dict(meta["match_periods"][0])), "period"),  # held 0
        (
            lambda records, meta: meta["players"][0]["playing_time"]["by_period"][0].update(name="half_1"),
            "playing_time.by_period[].name",
        ),
    ],
)
def test_a_file_that_does_not_read_is_a_damaged_file(change, field):
    records, meta = _records(), _meta()
    change(records, meta)
    assert f"field {field}" in _damaged(records, meta)


@pytest.mark.parametrize("content", [b"\x1f\x8b\x08damaged", b"PAR1damaged", b'{"frame": 1}\xff\n'])
def test_a_tracking_file_that_does_not_read_as_its_container_is_a_damaged_file(tmp_path, content):
    path = tmp_path / "tracking.bin"
    path.write_bytes(content)
    with pytest.raises(SkillcornerFileError, match="does not read") as caught:
        read_skillcorner_match(MATCH, path)
    assert caught.value.file == str(path)


def test_the_read_names_the_damaged_file(tmp_path):
    records = _records()
    records[1] = {**records[1], "frame": "x"}
    path = tmp_path / "tracking.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    with pytest.raises(SkillcornerFileError) as caught:
        read_skillcorner_match(MATCH, path)
    assert caught.value.file == str(path)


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
