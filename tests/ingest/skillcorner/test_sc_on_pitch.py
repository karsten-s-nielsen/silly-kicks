"""The off-pitch mark for SkillCorner (ADR-144): the codes of ``skillcorner._spans`` on a built match.

The match file is the committed one (open match 1886347), with the playing times of the tested players set by each
test. The frame records are built: period 1 at match clock 0 to 47:30 (its added time runs past the nominal start of
period 2, 45:00), period 2 at match clock 45:00 to 60:00, 10 frames a second by frame id, with a frame 2 s inside
each break edge. So a clock time between 45:00 and 47:30 lies in both periods' clock ranges: the pair rule
decides it.
"""

from __future__ import annotations

import collections
import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema
from silly_kicks.ingest._on_pitch import PROVIDER_CODE
from silly_kicks.ingest.schema import TRACKING, TRACKING_ABSENT
from silly_kicks.ingest.skillcorner._map import map_match
from silly_kicks.ingest.skillcorner._read import read_match, read_tracking
from silly_kicks.ingest.skillcorner._spans import HALF_TIME_BAND_US, _Frames
from tests._typed_matches import SC_OFF_PLAYER, typed_match_with_false_mark

OPEN = Path(__file__).resolve().parents[2] / "datasets" / "skillcorner" / "open_1886347"
S = 1_000_000

# Players of the match file, each of team 4177 except NO_TIMES (team 1805).
EXIT, ENTRY, EXIT_2 = 133501, 43829, 50951
FRAMES_OFF, FRAMES_ON, FRAMES_EDGE = 38673, 31147, 51713
NO_TIMES = 966125

P1_CLOCK_S = (0, 2, 600, 1200, 1800, 2400, 2640, 2700, 2730, 2760, 2790, 2820, 2848, 2850)
P2_CLOCK_S = (2700, 2702, 2730, 2760, 2790, 2820, 2850, 3000, 3600)
PAIR_CLOCK = "00:46:00"  # 2760 s: inside period 1 (to 47:30) and period 2 (from 45:00)


def _frame(period: int, clock_s: int) -> int:
    return 10 + 10 * clock_s if period == 1 else 30_000 + 10 * (clock_s - 2700)


def _clock(clock_s: int) -> str:
    return f"{clock_s // 3600:02d}:{clock_s % 3600 // 60:02d}:{clock_s % 60:02d}.00"


def _meta(times: dict[int, tuple[str | None, str | None, list[tuple[str, int, int]]]]) -> dict[str, Any]:
    """The match file with each named player's ``start_time``, ``end_time`` and ``playing_time.by_period``."""
    meta: dict[str, Any] = copy.deepcopy(dict(read_match(OPEN / "1886347_match.json")))
    for player in meta["players"]:
        if player["id"] in times:
            start, end, by_period = times[player["id"]]
            player["start_time"], player["end_time"] = start, end
            player["playing_time"] = {
                **(player.get("playing_time") or {}),
                "by_period": [
                    {"name": name, "start_frame": a, "end_frame": b, "minutes_played": None} for name, a, b in by_period
                ],
            }
    return meta


def _records(rows: dict[int, set[tuple[int, int]]]) -> list[dict[str, Any]]:
    """One frame record per (period, clock second) of the built match; ``rows`` names each player's frames."""
    template = next(dict(r) for _, r in read_tracking(OPEN / "1886347_tracking_extrapolated_cut.jsonl") if r["period"])
    out = []
    for period, clocks in ((1, P1_CLOCK_S), (2, P2_CLOCK_S)):
        for clock_s in clocks:
            record = copy.deepcopy(template)
            record.update(frame=_frame(period, clock_s), timestamp=_clock(clock_s), period=period)
            record["possession"] = {"player_id": None, "group": None}
            record["player_data"] = [
                {"x": 1.0, "y": 2.0, "player_id": pid, "is_detected": True}
                for pid, keys in sorted(rows.items())
                if (period, clock_s) in keys
            ]
            out.append(record)
    return out


def _all(period: int, low: int = 0, high: int = 10**6) -> set[tuple[int, int]]:
    clocks = P1_CLOCK_S if period == 1 else P2_CLOCK_S
    return {(period, c) for c in clocks if low <= c < high}


def _read(times, rows) -> Mapping[str, pa.Table]:
    return map_match(_meta(times), enumerate(_records(rows))).tables


def _marks(tables: Mapping[str, pa.Table], player: int) -> dict[tuple[int, int], tuple[bool | None, str | None]]:
    """``(period, clock second)`` -> ``(on_pitch, on_pitch_source)`` of the player's rows."""
    t = tables["tracking"]
    zero = {1: 0, 2: 2700}
    return {
        (p, ts // S + zero[p]): (m, s)
        for p, ts, pid, m, s in zip(
            t.column("period_id").to_pylist(),
            t.column("timestamp").cast(pa.int64()).to_pylist(),
            t.column("player_id").to_pylist(),
            t.column("on_pitch").to_pylist(),
            t.column("on_pitch_source").to_pylist(),
            strict=True,
        )
        if pid == str(player)
    }


def _absent(tables: Mapping[str, pa.Table], player: int) -> set[int]:
    t = tables["tracking_absent"]
    return {
        f
        for f, pid in zip(t.column("frame_id").to_pylist(), t.column("player_id").to_pylist(), strict=True)
        if pid == str(player)
    }


ON, OFF, NULL = (True, PROVIDER_CODE), (False, PROVIDER_CODE), (None, None)

# The pair: EXIT leaves and ENTRY comes on at 46:00 of period 2. EXIT has rows in period 1 after
# 46:00, so the reading "period 1" is rejected; "period 2" is left.
PAIR_TIMES = {EXIT: ("00:00:00", PAIR_CLOCK, []), ENTRY: (PAIR_CLOCK, None, [])}
PAIR_ROWS = {EXIT: _all(1) | _all(2, high=2760), ENTRY: _all(2, low=2760)}


def test_the_tracking_tables_keep_their_schema_and_key():
    tables = _read(PAIR_TIMES, PAIR_ROWS)
    for name, declared in (("tracking", TRACKING), ("tracking_absent", TRACKING_ABSENT)):
        assert_schema(tables[name], declared)
        assert_domain(tables[name], declared)
        assert_key(tables[name], declared)


def test_the_pair_rule_decides_a_clock_time_that_fits_two_periods():
    """One reading is left, so both codes take it (period 2, 1:00 on its clock)."""
    tables = _read(PAIR_TIMES, PAIR_ROWS)
    assert set(_marks(tables, EXIT).values()) == {ON}  # every row, period 1 after 46:00 too
    entry = _marks(tables, ENTRY)
    assert entry.pop((2, 2760)) == NULL  # the band of the decided instant
    assert set(entry.values()) == {ON}
    assert _absent(tables, EXIT) == _absent(tables, ENTRY) == set()


def test_a_pair_with_two_readings_left_stays_undecided_between_them():
    """No row on the off side of either reading: each code keeps both readings, and no frame between them is a frame
    on the pitch (no ``tracking_absent`` row there)."""
    rows = {EXIT: _all(1, high=2760), ENTRY: _all(2, low=2760)}
    tables = _read(PAIR_TIMES, rows)
    exit_marks = _marks(tables, EXIT)
    assert {k: m for k, m in exit_marks.items() if m != ON} == {}
    entry = _marks(tables, ENTRY)
    assert entry.pop((2, 2760)) == NULL
    assert set(entry.values()) == {ON}
    p1_after = {_frame(1, c) for c in P1_CLOCK_S if c > 2760}
    p2_before = {_frame(2, c) for c in P2_CLOCK_S if c < 2760}
    assert _absent(tables, EXIT) & p1_after == set()  # EXIT has no row there: it is not decided on the pitch
    assert _absent(tables, ENTRY) & p2_before == set()


def test_a_code_with_two_partners_is_no_pair_and_keeps_both_readings():
    """Two exits at one clock time with one entry: the entry has two partners, so no code is decided. The rows of an
    exit between the two readings are null."""
    times = {**PAIR_TIMES, EXIT_2: ("00:00:00", PAIR_CLOCK, [])}
    rows = {**PAIR_ROWS, EXIT_2: _all(1) | _all(2, high=2760)}
    tables = _read(times, rows)
    for player in (EXIT, EXIT_2):
        marks = _marks(tables, player)
        assert {k for k, m in marks.items() if m == NULL} == {(1, c) for c in P1_CLOCK_S if c >= 2760} | {
            (2, c) for c in P2_CLOCK_S if c < 2760
        }
        assert {m for k, m in marks.items() if k[0] == 1 and k[1] < 2760} == {ON}


def test_a_player_with_frames_is_read_from_them():
    """FRAMES_OFF is on from the first frame to 40:00 of period 1; FRAMES_ON from 5:00 of period 2 (clock 50:00). The
    band of each instant holds its frame; a frame of a span with no row is a ``tracking_absent`` row."""
    times = {
        FRAMES_OFF: ("00:00:00", "00:40:00", [("period_1", 10, _frame(1, 2400))]),
        FRAMES_ON: ("00:50:00", None, [("period_2", _frame(2, 3000), 99_999)]),
    }
    rows = {FRAMES_OFF: _all(1) - {(1, 1200)}, FRAMES_ON: _all(1) | _all(2)}
    tables = _read(times, rows)
    off = _marks(tables, FRAMES_OFF)
    assert off.pop((1, 2400)) == NULL
    assert {m for k, m in off.items() if k[1] < 2400} == {ON}
    assert {m for k, m in off.items() if k[1] > 2400} == {OFF}
    assert _absent(tables, FRAMES_OFF) == {_frame(1, 1200)}
    on = _marks(tables, FRAMES_ON)
    assert on.pop((2, 3000)) == NULL
    assert on.pop((2, 3600)) == ON  # an end frame past the last frame reads as the last frame
    assert set(on.values()) == {OFF}


def test_an_edge_near_a_period_bound_snaps_to_it_and_has_no_band():
    """An edge within HALF_TIME_BAND_US (2 s) of its period's first or last frame time is a change at the break."""
    near = round(1.5 * 10)  # frame ids: 10 a second
    assert near * S // 10 < HALF_TIME_BAND_US
    times = {
        FRAMES_EDGE: (
            "00:00:00",
            None,
            [("period_1", 10 + near, _frame(1, 2850) - near), ("period_2", _frame(2, 2700) + near, 99_999)],
        )
    }
    tables = _read(times, {FRAMES_EDGE: _all(1) | _all(2)})
    assert set(_marks(tables, FRAMES_EDGE).values()) == {ON}


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param("00:45:30", "00:46:30", id="start_and_end_in_two_ranges"),
        pytest.param("00:20:00", "00:10:00", id="end_before_start"),
        pytest.param(PAIR_CLOCK, "00:47:29", id="end_at_the_break_between_the_start_readings"),
    ],
)
def test_a_clock_player_whose_codes_are_not_in_time_order_has_no_codes(start, end):
    """The readings that the file allows do not give one side, so every row of the player is null (no codes). The
    match read goes on, and the player has no ``tracking_absent`` row."""
    tables = _read({EXIT_2: (start, end, [])}, {EXIT_2: _all(1) | _all(2)})
    marks = _marks(tables, EXIT_2)
    assert len(marks) == len(P1_CLOCK_S) + len(P2_CLOCK_S)  # non-vacuity: the player's rows are read
    assert set(marks.values()) == {NULL}
    assert _absent(tables, EXIT_2) == set()


def test_an_inner_edge_of_the_frames_has_a_band():
    """FRAMES_OFF is on in period 1 to 40:00 and back on from 5:00 of period 2 (clock 50:00). The two inner edges are
    not at a break, so each has a band; the first start and the last end are at a break and have none."""
    times = {FRAMES_OFF: (None, None, [("period_1", 10, _frame(1, 2400)), ("period_2", _frame(2, 3000), 99_999)])}
    tables = _read(times, {FRAMES_OFF: _all(1) | _all(2)})
    marks = _marks(tables, FRAMES_OFF)
    assert marks.pop((1, 2400)) == NULL
    assert marks.pop((2, 3000)) == NULL
    assert {m for k, m in marks.items() if (k[0] == 1 and k[1] < 2400) or (k[0] == 2 and k[1] > 3000)} == {ON}
    assert {m for k, m in marks.items() if (k[0] == 1 and k[1] > 2400) or (k[0] == 2 and k[1] < 3000)} == {OFF}


def test_overlapping_frame_entries_read_as_their_union():
    """The format holds one entry per period, so entries can overlap only across periods: here the period-1 entry
    ends at a period-2 frame (clock 47:00) after the period-2 entry starts (45:30). On over each entry's frames, so on
    over their union, with one band at its last end (50:00); the read goes on."""
    times = {
        FRAMES_OFF: (
            None,
            None,
            [("period_1", 10, _frame(2, 2820)), ("period_2", _frame(2, 2730), _frame(2, 3000))],
        )
    }
    tables = _read(times, {FRAMES_OFF: _all(1) | _all(2)})
    marks = _marks(tables, FRAMES_OFF)
    assert marks.pop((2, 3000)) == NULL
    assert {m for k, m in marks.items() if k[0] == 1 or k[1] < 3000} == {ON}
    assert {m for k, m in marks.items() if k[0] == 2 and k[1] > 3000} == {OFF}


def test_a_clock_time_at_the_break_ends_the_earlier_period():
    """An end 1 s before the last clock time of period 1 (47:29): on through period 1, off in period 2, no band."""
    times = {EXIT: ("00:00:00", "00:47:29", [])}
    tables = _read(times, {EXIT: _all(1) | _all(2)})
    marks = _marks(tables, EXIT)
    assert {m for k, m in marks.items() if k[0] == 1} == {ON}
    assert {m for k, m in marks.items() if k[0] == 2} == {OFF}


def test_a_player_with_neither_frames_nor_a_start_time_has_null_rows():
    """No codes, so every row of the player is null, an end time or not; the ball row is null too."""
    tables = _read({NO_TIMES: (None, None, []), EXIT: (None, "00:40:00", [])}, {NO_TIMES: _all(1), EXIT: _all(1)})
    assert set(_marks(tables, EXIT).values()) == {NULL}
    assert set(_marks(tables, NO_TIMES).values()) == {NULL}
    t = tables["tracking"]
    ball = [
        m
        for pid, m in zip(t.column("player_id").to_pylist(), t.column("on_pitch").to_pylist(), strict=True)
        if pid == "ball"
    ]
    assert ball and set(ball) == {None}


def test_a_clock_time_in_no_period_gives_no_codes():
    """An end time after the last clock time of the data (and not near a bound) leaves the player with null rows."""
    times = {EXIT: ("00:00:00", "01:30:00", [])}
    tables = _read(times, {EXIT: _all(1) | _all(2)})
    assert set(_marks(tables, EXIT).values()) == {NULL}


def test_a_start_of_zero_is_on_from_the_start_of_the_data():
    tables = _read({ENTRY: ("00:00:00", None, [])}, {ENTRY: _all(1) | _all(2)})
    assert set(_marks(tables, ENTRY).values()) == {ON}


def test_the_frames_take_each_raw_frames_first_row_in_raw_frame_order():
    """Each raw frame is read at its first ``tracking`` row (its period and time), and the frames are in raw-frame
    order, whatever the row order."""
    tracking = pa.table(
        {
            "frame_id": pa.array([20, 10, 20, 10], type=pa.int64()),
            "period_id": pa.array([2, 1, 2, 1], type=pa.int64()),
            "timestamp": pa.array([5 * S, 1 * S, 6 * S, 2 * S], type=pa.duration("us")),
        }
    )
    frames = _Frames(tracking, {1: 0, 2: 2700 * S})
    assert frames.raw.tolist() == [10, 20]
    assert frames.period.tolist() == [1, 2]
    assert frames.time.tolist() == [1 * S, 5 * S]


def test_the_built_match_marks_the_player_who_went_off_false():
    """The precondition of each test of a false mark (ADR-148): in the built open match the player who went off at
    frame 30000 of period 2 stays in the tracking, and the reader marks the player's 216 rows after the band false, and
    no other row."""
    t = typed_match_with_false_mark("skillcorner")["tracking"]
    columns = (t["player_id"].to_pylist(), t["period_id"].to_pylist(), t["on_pitch"].to_pylist())
    marked = [(player, period) for player, period, mark in zip(*columns, strict=True) if mark is False]
    assert collections.Counter(marked) == {(str(SC_OFF_PLAYER), 2): 216}
