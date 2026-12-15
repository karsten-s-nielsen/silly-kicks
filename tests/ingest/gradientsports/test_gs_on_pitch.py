"""The off-pitch mark for Gradient Sports (ADR-144): the codes of ``gradientsports._spans`` on the delivered
synthetic match, with SUB, OFF and ON records added to its events at known video times.

The match: period 1 holds frames at video times 100.0 s to 103.97 s (period clock 0 to 3.97 s), period 2 from
2900.0 s, periods 3 and 4 from 6000.0 s and 7000.0 s. Home starter 1011 (jersey 11) has a row in each frame and no
own action in the fixture events; home substitute 1012 has no row. A code's instant is the frame nearest to its
video time, so each band is centred on that frame's period-clock time (:func:`_instant`), not on the code's time.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema
from silly_kicks.ingest._on_pitch import OWN_ACTION, PROVIDER_CODE, TOLERANCE_US
from silly_kicks.ingest.gradientsports._map import map_match
from silly_kicks.ingest.gradientsports._read import read_metadata, read_roster, read_tracking
from silly_kicks.ingest.gradientsports._spans import _FrameMap
from silly_kicks.ingest.schema import TRACKING, TRACKING_ABSENT

from ._swap_records import HOME, template_of

STEM = Path(__file__).resolve().parents[2] / "datasets" / "gradientsports" / "delivered" / "gradientsports_99998"
META, ROSTER, FRAMES, EVENTS_FILE = (
    Path(f"{STEM}_{k}") for k in ("metadata.json", "roster.json", "tracking.jsonl.bz2", "events.json")
)
STARTER, SUBSTITUTE = "1011", "1012"
P1_VIDEO_ZERO = 100.0  # s: the video time of the first frame of period 1, where the period clock is 0
S = 1_000_000


def _events() -> list[dict[str, Any]]:
    return json.loads(EVENTS_FILE.read_text(encoding="utf-8"))


def _code(period: int, video_s: float | None, kind: str, event_id: int, **ids: Any) -> dict[str, Any]:
    """A made game-event record of ``kind`` at ``video_s``, with no ball and no player lists (so no swap vote)."""
    record = copy.deepcopy(template_of(_events(), period))
    record.update(gameEventId=event_id, possessionEventId=None, startTime=video_s, eventTime=video_s or 0.0)
    record["possessionEvents"] = dict.fromkeys(record["possessionEvents"])
    record["gameEvents"].update(gameEventType=kind, period=period, teamId=int(HOME), playerId=None)
    record["gameEvents"].update({"playerOffId": None, "playerOnId": None, "playerOffType": None, **ids})
    record.update(ball=[], homePlayers=[], awayPlayers=[])
    return record


def _action(period: int, video_s: float, player: int, event_id: int) -> dict[str, Any]:
    record = _code(period, video_s, "OTB", event_id)
    record["gameEvents"]["playerId"] = player
    return record


def _read(extra: list[dict[str, Any]] | None, *, events: bool = True) -> Mapping[str, pa.Table]:
    return map_match(
        dict(read_metadata(META)),
        [dict(r) for r in read_roster(ROSTER)],
        enumerate(dict(record) for _, record in read_tracking(FRAMES)),
        [*_events(), *(extra or [])] if events else None,
    ).tables


def _rows(tables: Mapping[str, pa.Table], player: str) -> list[tuple[int, int, bool | None, str | None]]:
    t = tables["tracking"]
    return [
        (p, ts, m, s)
        for p, ts, pid, m, s in zip(
            t.column("period_id").to_pylist(),
            t.column("timestamp").cast(pa.int64()).to_pylist(),
            t.column("player_id").to_pylist(),
            t.column("on_pitch").to_pylist(),
            t.column("on_pitch_source").to_pylist(),
            strict=True,
        )
        if pid == player
    ]


def _p1(seconds_after_zero: float) -> float:
    return P1_VIDEO_ZERO + seconds_after_zero


def _instant(tables: Mapping[str, pa.Table], video_s: float) -> tuple[int, int]:
    """The period and period-clock time (µs) of the frame nearest to ``video_s``: the instant of a code there."""
    frames = tables["frames_gradientsports"]
    t = tables["tracking"]
    stamps = dict(
        zip(
            zip(t.column("period_id").to_pylist(), t.column("frame_id").to_pylist(), strict=True),
            t.column("timestamp").cast(pa.int64()).to_pylist(),
            strict=False,
        )
    )
    video = frames.column("video_time").cast(pa.int64()).to_pylist()
    keys = list(zip(frames.column("period_id").to_pylist(), frames.column("frame_id").to_pylist(), strict=True))
    nearest = min(range(len(keys)), key=lambda i: abs(video[i] - int(video_s * S)))
    return keys[nearest][0], stamps[keys[nearest]]


def _split(rows, period: int, t0: int):
    """The marks of rows of ``period`` before the band, inside it and after it, around ``t0`` (µs, period clock)."""
    before = {(m, s) for p, t, m, s in rows if p == period and t < t0 - TOLERANCE_US}
    inside = {(m, s) for p, t, m, s in rows if p == period and abs(t - t0) <= TOLERANCE_US}
    after = {(m, s) for p, t, m, s in rows if p == period and t > t0 + TOLERANCE_US}
    return before, inside, after


@pytest.fixture(scope="module")
def plain():
    return _read(None)


def test_the_mark_columns_and_tracking_absent_pass_their_checks(plain):
    assert_schema(plain["tracking"], TRACKING)
    assert_domain(plain["tracking"], TRACKING)
    assert_schema(plain["tracking_absent"], TRACKING_ABSENT)
    assert_key(plain["tracking_absent"], TRACKING_ABSENT)


def test_with_no_code_a_starter_is_true_the_ball_null_and_nobody_absent(plain):
    rows = _rows(plain, STARTER)
    assert rows
    assert {(m, s) for *_, m, s in rows} == {(True, PROVIDER_CODE)}
    assert {(m, s) for *_, m, s in _rows(plain, "ball")} == {(None, None)}
    assert plain["tracking_absent"].num_rows == 0


def test_with_no_events_file_every_row_is_null_and_nobody_absent():
    tables = _read(None, events=False)
    t = tables["tracking"]
    assert set(t.column("on_pitch").to_pylist()) == {None}
    assert set(t.column("on_pitch_source").to_pylist()) == {None}
    assert tables["tracking_absent"].num_rows == 0


def test_sub_off_is_false_after_the_band_true_before_and_null_in_it():
    tables = _read([_code(1, _p1(2.0), "SUB", 9001, playerOffId=int(STARTER), playerOnId=int(SUBSTITUTE))])
    rows = _rows(tables, STARTER)
    before, inside, after = _split(rows, *_instant(tables, _p1(2.0)))
    assert before == {(True, PROVIDER_CODE)}
    assert inside == {(None, None)}
    assert after == {(False, PROVIDER_CODE)}
    assert {(m, s) for p, _, m, s in rows if p > 1} == {(False, PROVIDER_CODE)}


def test_sub_on_makes_the_new_player_absent_after_the_band_and_not_before():
    tables = _read([_code(1, _p1(2.0), "SUB", 9001, playerOffId=int(STARTER), playerOnId=int(SUBSTITUTE))])
    t = tables["tracking"]
    stamps = {
        (p, f): ts
        for p, f, ts in zip(
            t.column("period_id").to_pylist(),
            t.column("frame_id").to_pylist(),
            t.column("timestamp").cast(pa.int64()).to_pylist(),
            strict=True,
        )
    }
    absent = tables["tracking_absent"]
    got = sorted(
        (p, f)
        for p, f, pid in zip(
            absent.column("period_id").to_pylist(),
            absent.column("frame_id").to_pylist(),
            absent.column("player_id").to_pylist(),
            strict=True,
        )
        if pid == SUBSTITUTE
    )
    _, t0 = _instant(tables, _p1(2.0))
    expected = sorted(k for k, ts in stamps.items() if k[0] > 1 or ts > t0 + TOLERANCE_US)
    assert got == expected
    assert any(p == 1 for p, _ in expected)  # non-vacuous: period 1 has frames after the band


def test_off_r_is_false_to_the_end_and_rows_before_keep_their_value():
    tables = _read([_code(1, _p1(2.0), "OFF", 9001, playerOffId=int(STARTER), playerOffType="R")])
    rows = _rows(tables, STARTER)
    before, _, after = _split(rows, *_instant(tables, _p1(2.0)))
    assert before == {(True, PROVIDER_CODE)}
    assert after == {(False, PROVIDER_CODE)}
    assert {(m, s) for p, _, m, s in rows if p > 1} == {(False, PROVIDER_CODE)}


def test_off_i_with_a_later_on_is_false_between_and_true_after_the_on():
    tables = _read(
        [
            _code(1, _p1(1.2), "OFF", 9001, playerOffId=int(STARTER), playerOffType="I"),
            _code(2, 2900.0 + 2.0, "ON", 9002, playerOnId=int(STARTER)),
        ]
    )
    rows = _rows(tables, STARTER)
    _, _, after_off = _split(rows, *_instant(tables, _p1(1.2)))
    before_on, inside_on, after_on = _split(rows, *_instant(tables, 2900.0 + 2.0))
    assert after_off == {(False, PROVIDER_CODE)}
    assert before_on == {(False, PROVIDER_CODE)}
    assert inside_on == {(None, None)}
    assert after_on == {(True, PROVIDER_CODE)}


def test_off_i_with_no_on_is_null_until_an_own_action_then_true_from_it():
    tables = _read(
        [
            _code(1, _p1(1.2), "OFF", 9001, playerOffId=int(STARTER), playerOffType="I"),
            _action(2, 2900.0 + 2.0, int(STARTER), 9002),
        ]
    )
    rows = _rows(tables, STARTER)
    _, _, after_off = _split(rows, *_instant(tables, _p1(1.2)))
    assert after_off == {(None, None)}
    _, action = _instant(tables, 2900.0 + 2.0)
    assert {(m, s) for p, t, m, s in rows if p == 2 and t < action - 40_000} == {(None, None)}
    assert {(m, s) for p, t, m, s in rows if p == 2 and t >= action} == {(True, OWN_ACTION)}


def test_an_off_of_another_type_with_no_on_is_null_after_the_band():
    tables = _read([_code(1, _p1(2.0), "OFF", 9001, playerOffId=int(STARTER), playerOffType="X")])
    rows = _rows(tables, STARTER)
    before, _, after = _split(rows, *_instant(tables, _p1(2.0)))
    assert before == {(True, PROVIDER_CODE)}
    assert after == {(None, None)}


@pytest.mark.parametrize(
    "video_s",
    [
        1100.0,  # nearest frame: the last of period 1, about 996 s before the code
        2800.0,  # nearest frame: the first of period 2, 100 s after the code
    ],
)
def test_a_sub_in_a_break_makes_no_row_null_and_decides_the_next_period(video_s):
    """No frame lies within 1 s of the code, so it has no band, and the order of each frame against it is certain."""
    tables = _read([_code(1, video_s, "SUB", 9001, playerOffId=int(STARTER), playerOnId=int(SUBSTITUTE))])
    rows = _rows(tables, STARTER)
    assert {(m, s) for p, _, m, s in rows if p == 1} == {(True, PROVIDER_CODE)}
    assert {(m, s) for p, _, m, s in rows if p == 2} == {(False, PROVIDER_CODE)}


def test_a_code_with_no_start_time_leaves_its_players_null_throughout():
    tables = _read([_code(1, None, "SUB", 9001, playerOffId=int(STARTER), playerOnId=int(SUBSTITUTE))])
    assert {(m, s) for *_, m, s in _rows(tables, STARTER)} == {(None, None)}
    assert SUBSTITUTE not in set(tables["tracking_absent"].column("player_id").to_pylist())


def test_the_tail_before_an_off_is_null_even_after_an_own_action():
    """Rule 1 comes first, so a row in the band is never made true by an own action. The OFF (I) leaves the
    player undecided; an own action at 2.3 s proves the rows from it; the OFF (R) at 3.5 s nulls its band."""
    tables = _read(
        [
            _code(1, _p1(1.2), "OFF", 9001, playerOffId=int(STARTER), playerOffType="I"),
            _action(1, _p1(2.3), int(STARTER), 9002),
            _code(1, _p1(3.5), "OFF", 9003, playerOffId=int(STARTER), playerOffType="R"),
        ]
    )
    rows = _rows(tables, STARTER)
    _, action = _instant(tables, _p1(2.3))
    _, t_off = _instant(tables, _p1(3.5))
    proven = {(m, s) for p, t, m, s in rows if p == 1 and action <= t < t_off - TOLERANCE_US}
    _, inside, _ = _split(rows, 1, t_off)
    assert proven == {(True, OWN_ACTION)}  # non-vacuous: the action proves the rows before the tail
    assert inside == {(None, None)}


def _times(rows: list[tuple[int, int, int | None]]) -> pa.Table:
    """``(period_id, frame_id, timestamp µs)`` rows: the columns of a tracking table that the frame map reads."""
    return pa.table(
        {
            "period_id": pa.array([r[0] for r in rows], type=pa.int64()),
            "frame_id": pa.array([r[1] for r in rows], type=pa.int64()),
            "timestamp": pa.array([r[2] for r in rows], type=pa.duration("us")),
        }
    )


def test_the_frame_map_reads_copy_zero_frames_with_a_video_time_and_a_frame_time_first_row_first():
    """A frame's time is its first row with a time, in ``tracking`` before ``tracking_unidentified``; only copy-0
    rows of ``frames_gradientsports`` with a video time and a frame time are read, in video-time order."""
    tables = {
        "tracking": _times([(1, 10, None), (1, 10, 100), (1, 10, 110)]),  # first row with a time: 100
        "tracking_unidentified": _times([(1, 10, 150), (1, 11, 200)]),  # 10: tracking first; 11: only here
        "frames_gradientsports": pa.table(
            {
                "period_id": pa.array([1, 1, 1, 1, 1, 1], type=pa.int64()),
                "frame_id": pa.array([11, 10, 10, 9, 13, 10], type=pa.int64()),
                "copy_index": pa.array([0, 0, 1, 0, 0, None], type=pa.int64()),
                "video_time": pa.array([6000, 5000, 1, 7000, None, 2], type=pa.duration("us")),
            }
        ),  # 10 copy 1 and copy null: not read; 9: no frame time; 13: no video time
    }
    frame_map = _FrameMap(tables)
    assert frame_map.at(1) == ((1, 100), 4999, False)
    assert frame_map.at(5000) == ((1, 100), 0, False)
    assert frame_map.at(6900) == ((1, 200), 900, True)
    assert frame_map.at(None) is None
