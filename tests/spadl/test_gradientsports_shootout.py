"""The Gradient Sports penalty shoot-out is period 5 (action-time repair spec r15 section 4.12).

The feed stores the shoot-out in period 4, after the ``END`` game event of period 4. When a penalty kick follows that
``END``, the converter gives those rows period 5, with the time from the first shoot-out event and no location: the
feed gives no position, or one stopped ball position, for these rows.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.spadl.test_gradientsports_event_time import _convert, _kick, _row, _time_of

_LOC = ["start_x", "start_y", "end_x", "end_y"]


def _end(period: int, t: float) -> dict:
    return _row(-100 - period, period, t, ge="END", pe=None)


def _pen(eid: int, period: int, t: float, *, x: float = 41.5, y: float = 0.0) -> dict:
    return _row(eid, period, t, pe="SH", set_piece_type="P", ball_x=x, ball_y=y)


def _period_of(actions, eid) -> int:
    return int(actions.loc[actions["original_event_id"] == eid, "period_id"].iloc[0])


def _loc_of(actions, eid) -> np.ndarray:
    return actions.loc[actions["original_event_id"] == eid, _LOC].to_numpy(dtype=float)[0]


def _shootout_rows(*, x2: float = 41.5, y2: float = 0.0) -> list[dict]:
    return [_kick(4), _row(1, 4, 7110.0), _end(4, 7200.0), _pen(2, 4, 7300.0), _pen(3, 4, 7360.0, x=x2, y=y2)]


def test_rows_after_period_4_end_with_a_penalty_become_period_5():
    a = _convert(_shootout_rows())
    assert _period_of(a, 1) == 4
    assert (_period_of(a, 2), _period_of(a, 3)) == (5, 5)


def test_period_5_time_is_from_the_first_shootout_event():
    a = _convert(_shootout_rows())
    assert _time_of(a, 2) == pytest.approx(0.0)
    assert _time_of(a, 3) == pytest.approx(60.0)


def test_period_5_rows_have_no_location():
    a = _convert(_shootout_rows())
    assert np.isnan(_loc_of(a, 2)).all() and np.isnan(_loc_of(a, 3)).all()
    assert np.isfinite(_loc_of(a, 1)[:2]).all()  # the in-match row keeps its place


def test_more_than_one_distinct_position_warns():
    with pytest.warns(UserWarning, match="distinct ball positions"):
        a = _convert(_shootout_rows(x2=40.9, y2=0.4))
    assert np.isnan(_loc_of(a, 3)).all()


def test_a_callers_period_5_has_no_location():
    a = _convert([_kick(4), _row(1, 4, 7110.0), _pen(2, 5, 7300.0), _pen(3, 5, 7330.0)])
    assert (_period_of(a, 2), _period_of(a, 3)) == (5, 5)
    assert np.isnan(_loc_of(a, 2)).all()
    assert _time_of(a, 3) == pytest.approx(30.0)


def test_in_match_penalty_before_end_stays():
    a = _convert([_kick(4), _pen(1, 4, 7150.0), _end(4, 7200.0), _pen(2, 4, 7300.0)])
    assert _period_of(a, 1) == 4
    assert np.isfinite(_loc_of(a, 1)[:2]).all()
    assert _time_of(a, 1) == pytest.approx(50.0)  # the in-match penalty keeps its time
    assert _period_of(a, 2) == 5


def test_no_end_marker_changes_nothing():
    a = _convert([_kick(4), _row(1, 4, 7110.0), _pen(2, 4, 7300.0)])
    assert _period_of(a, 2) == 4
    assert np.isfinite(_loc_of(a, 2)[:2]).all()
    assert _time_of(a, 2) == pytest.approx(200.0)  # its period-4 time


def test_rows_after_end_without_penalty_stay():
    a = _convert([_kick(4), _row(1, 4, 7110.0), _end(4, 7200.0), _row(2, 4, 7300.0)])
    assert _period_of(a, 2) == 4
    assert np.isfinite(_loc_of(a, 2)[:2]).all()  # and keeps its location
