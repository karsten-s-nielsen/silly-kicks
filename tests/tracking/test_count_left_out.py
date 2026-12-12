"""ADR-141, the mark: each place that leaves frame rows out and has no report counts
them by one warning from the one home (`warn_left_out`, ADR-141). The other side of the band: the complete input
warns nothing of the kind. Fails when a place leaves a row out silently, counts a row that it keeps, or counts on a
complete input."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import (
    add_off_ball_runs,
    compute_defensive_line,
    compute_team_shape,
    detect_ball_contacts,
    infer_ball_carrier,
    resolve_defended_goals,
)
from silly_kicks.tracking._collective import compute_collective_variables
from silly_kicks.tracking._das import estimate_das_cost
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match

_LEFT_OUT = "so they are left out"


def _frames() -> pd.DataFrame:
    # the fixture labels no attacking direction (""): the functions take it from the goal map or the home team
    return make_coordination_match(seconds=4.0, hz=10.0).drop(columns="team_attacking_direction")


def _player(f: pd.DataFrame) -> pd.Index:
    return f.index[pd.to_numeric(f["player_id"], errors="coerce").to_numpy(dtype=float) == 105.0][
        3:4
    ]  # team 1, outfield


def _frame_of_player(f: pd.DataFrame) -> pd.Index:
    # every row of the frame of `_player`'s row: a frame that holds no time when they miss it
    frame = f.groupby(["period_id", "frame_id"], sort=False).ngroup()
    return f.index[(frame == frame.loc[_player(f)[0]]).to_numpy()]


def _non_ball(rows: pd.DataFrame) -> int:
    return int((~rows["is_ball"].to_numpy(dtype=bool)).sum())


def _ball(f: pd.DataFrame) -> pd.Index:
    return f.index[f["is_ball"].to_numpy(dtype=bool)][3:4]


_GOALS = resolve_defended_goals(_frames())

# place: (the call, the column that R misses, R's rows, the count's words). The off-ball runs leave out the
# player rows of a frame that holds no time (ADR-141): R is a whole frame, and the count is its player rows.
PLACES = {
    "compute_team_shape": (lambda f: compute_team_shape(f, 1), "period_id", _player, "period_id"),
    "compute_collective_variables": (compute_collective_variables, "period_id", _player, "period_id"),
    "compute_defensive_line": (lambda f: compute_defensive_line(f, goal_map=_GOALS), "period_id", _player, "period_id"),
    "infer_ball_carrier": (infer_ball_carrier, "period_id", _player, "period_id"),
    "detect_ball_contacts": (detect_ball_contacts, "time_seconds", _ball, "period_id or no time_seconds"),
    "estimate_das_cost": (estimate_das_cost, "period_id", _player, "period_id"),
    "the off-ball runs": (
        lambda f: add_off_ball_runs(make_coordination_actions(_frames()), f, home_team_id=1),
        "time_seconds",
        _frame_of_player,
        "time_seconds",
    ),
}
_COUNTED = {"the off-ball runs": _non_ball}


def _counts(call, frames: pd.DataFrame) -> list[str]:
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        call(frames)
    return [str(w.message) for w in got if _LEFT_OUT in str(w.message)]


@pytest.mark.parametrize("place", sorted(PLACES))
def test_a_place_counts_the_row_that_it_leaves_out(place):
    call, column, pick, words = PLACES[place]
    frames = _frames()
    frames[column] = frames[column].astype("float64")
    rows = pick(frames)
    frames.loc[rows, column] = np.nan
    n = _COUNTED.get(place, len)(frames.loc[rows])
    assert n > 0, place  # non-vacuity: R holds a row that the place leaves out
    assert _counts(call, frames) == [f"{place}: {n} row(s) have no {words}, {_LEFT_OUT}."], place


@pytest.mark.parametrize("place", sorted(PLACES))
def test_a_complete_input_counts_nothing(place):
    assert _counts(PLACES[place][0], _frames()) == []


def test_the_off_ball_runs_keep_a_row_with_no_time_in_a_frame_that_holds_one():
    """The other half of the off-ball runs' count: a row with no time whose frame holds a time on its other rows takes
    its frame's time (ADR-141), so the runs do not count it. Fails when the runs count that row, or when the result
    is not the complete one. That the runs keep the row in a player's track is held by
    ``test_one_untimed_first_row_keeps_its_place_in_the_track``: on this input the row's absence changes no value."""
    call = PLACES["the off-ball runs"][0]
    frames = _frames()
    frames["time_seconds"] = frames["time_seconds"].astype("float64")
    want = call(frames)
    frames.loc[_player(frames), "time_seconds"] = np.nan
    assert want["n_off_ball_runners_pre_window"].notna().any()  # non-vacuity: the runs are counted
    assert _counts(call, frames) == []
    pd.testing.assert_frame_equal(call(frames), want)
