"""The off-pitch mark for DFL (ADR-144): the codes of ``silly_kicks.ingest.dfl._spans`` on the idsse slice.

The slice is 30 s of a first half (frames from 13:30:12.600Z, the zero of ``tracking``). The tests add a
``Substitution`` or a ``Caution`` event to its events file at a known instant.
"""

from __future__ import annotations

import collections
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema
from silly_kicks.ingest._on_pitch import PROVIDER_CODE, TOLERANCE_US
from silly_kicks.ingest.dfl import read_dfl_match
from silly_kicks.ingest.schema import TRACKING, TRACKING_ABSENT
from tests._typed_matches import typed_match_with_false_mark

SLICE = Path(__file__).resolve().parents[2] / "datasets" / "sportec" / "idsse_slice"
INFO, EVENTS_XML, POSITIONS = SLICE / "info.xml", SLICE / "events.xml", SLICE / "positions.xml"
TEAM = "DFL-CLU-00000G"
STARTER = "DFL-OBJ-0000IA"  # a starter of TEAM with frames in the slice
SUBSTITUTE = "DFL-OBJ-0000LT"  # a substitute of TEAM, with no frame in the slice
ZERO = datetime.fromisoformat("2023-05-27T13:30:12.600+00:00")  # the first frame: the zero of tracking
S = 1_000_000


def _events_with(tmp_path: Path, seconds: float, tag: str, attributes: dict[str, str]) -> Path:
    root = ET.parse(EVENTS_XML).getroot()  # noqa: S314  # a repository fixture
    moment = ZERO + timedelta(seconds=seconds)
    event = ET.SubElement(root, "Event", {"EventId": "99", "EventTime": moment.isoformat(timespec="milliseconds")})
    ET.SubElement(event, tag, attributes)
    path = tmp_path / "events.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def _rows(tables: Mapping[str, pa.Table], player: str) -> list[tuple[int, bool | None, str | None]]:
    t = tables["tracking"]
    ts = t.column("timestamp").cast(pa.int64()).to_pylist()
    return [
        (time, mark, source)
        for time, pid, mark, source in zip(
            ts,
            t.column("player_id").to_pylist(),
            t.column("on_pitch").to_pylist(),
            t.column("on_pitch_source").to_pylist(),
            strict=True,
        )
        if pid == player
    ]


@pytest.fixture(scope="module")
def plain():
    return read_dfl_match(INFO, EVENTS_XML, POSITIONS).tables


def test_the_mark_columns_and_tracking_absent_pass_their_checks(plain):
    assert_schema(plain["tracking"], TRACKING)
    assert_domain(plain["tracking"], TRACKING)
    assert_schema(plain["tracking_absent"], TRACKING_ABSENT)
    assert_key(plain["tracking_absent"], TRACKING_ABSENT)


def test_with_no_code_each_starter_row_is_true_and_each_ball_row_null(plain):
    t = plain["tracking"]
    marks = list(
        zip(
            t.column("player_id").to_pylist(),
            t.column("on_pitch").to_pylist(),
            t.column("on_pitch_source").to_pylist(),
            strict=True,
        )
    )
    assert {(m, s) for pid, m, s in marks if pid != "ball"} == {(True, PROVIDER_CODE)}
    assert {(m, s) for pid, m, s in marks if pid == "ball"} == {(None, None)}


def test_with_no_code_a_substitute_is_never_absent(plain):
    assert SUBSTITUTE not in set(plain["tracking_absent"].column("player_id").to_pylist())


def test_substitution_out_is_false_after_the_band_true_before_and_null_in_it(tmp_path):
    seconds = 15.0
    events = _events_with(
        tmp_path, seconds, "Substitution", {"Team": TEAM, "PlayerIn": SUBSTITUTE, "PlayerOut": STARTER}
    )
    tables = read_dfl_match(INFO, events, POSITIONS).tables
    t0 = int(seconds * S)
    rows = _rows(tables, STARTER)
    before = {(m, s) for t, m, s in rows if t < t0 - TOLERANCE_US}
    inside = {(m, s) for t, m, s in rows if abs(t - t0) <= TOLERANCE_US}
    after = {(m, s) for t, m, s in rows if t > t0 + TOLERANCE_US}
    assert before == {(True, PROVIDER_CODE)}
    assert inside == {(None, None)}
    assert after == {(False, PROVIDER_CODE)}


def test_substitution_in_makes_the_new_player_absent_after_the_band_and_not_before(tmp_path):
    seconds = 15.0
    events = _events_with(
        tmp_path, seconds, "Substitution", {"Team": TEAM, "PlayerIn": SUBSTITUTE, "PlayerOut": STARTER}
    )
    tables = read_dfl_match(INFO, events, POSITIONS).tables
    t = tables["tracking"]
    ts = dict(zip(t.column("frame_id").to_pylist(), t.column("timestamp").cast(pa.int64()).to_pylist(), strict=False))
    absent = tables["tracking_absent"]
    frames = [
        f
        for f, pid in zip(absent.column("frame_id").to_pylist(), absent.column("player_id").to_pylist(), strict=True)
        if pid == SUBSTITUTE
    ]
    t0 = int(seconds * S)
    expected = sorted(f for f, time in ts.items() if time > t0 + TOLERANCE_US)
    assert sorted(frames) == expected
    assert expected  # non-vacuous: the slice has frames after the band
    assert set(absent.column("team_id").to_pylist()) == {TEAM}


@pytest.mark.parametrize(("color", "after"), [("red", False), ("yellow", True)])
def test_a_red_card_makes_the_player_false_after_the_band_and_a_yellow_does_not(tmp_path, color, after):
    seconds = 20.0
    events = _events_with(tmp_path, seconds, "Caution", {"Team": TEAM, "Player": STARTER, "CardColor": color})
    tables = read_dfl_match(INFO, events, POSITIONS).tables
    t0 = int(seconds * S)
    rows = _rows(tables, STARTER)
    assert {(m, s) for t, m, s in rows if t > t0 + TOLERANCE_US} == {(after, PROVIDER_CODE)}
    assert {m for t, m, _ in rows if abs(t - t0) <= TOLERANCE_US} == ({None} if color == "red" else {True})


def test_the_substitution_cut_marks_two_players_false():
    """The precondition of each test of a false mark (ADR-148): in the cut ``idsse_substitution/`` two players are in
    the positions after their substitution, and the reader marks 29 of their rows false, and no other row."""
    t = typed_match_with_false_mark("dfl")["tracking"]
    columns = (t["player_id"].to_pylist(), t["period_id"].to_pylist(), t["on_pitch"].to_pylist())
    marked = [(player, period) for player, period, mark in zip(*columns, strict=True) if mark is False]
    assert collections.Counter(player for player, _ in marked) == {"DFL-OBJ-002G89": 6, "DFL-OBJ-J015S4": 23}
    assert {period for _, period in marked} == {2}
