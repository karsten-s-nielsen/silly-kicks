import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking._occurrence_labels import _build_occurrence_labels
from silly_kicks.tracking._xcross_attempt import build_xcross_labels
from silly_kicks.tracking._xshot_occurrence import build_xshot_labels
from tests.invariants._no_time import actions


def _frames_index():
    # frames-side team column is `team_in_possession` (matches xS, line 299).
    return pd.DataFrame(
        {
            "game_id": ["g"] * 6,
            "period_id": [1] * 6,
            "frame_id": [10, 11, 12, 13, 14, 15],
            "time_seconds": [0.0, 0.4, 0.8, 1.2, 1.6, 2.0],
            "team_in_possession": ["A"] * 6,
        }
    )


def test_occurrence_label_within_horizon():
    fidx = _frames_index()
    events = pd.DataFrame({"game_id": ["g"], "period_id": [1], "team_id": ["A"], "time_seconds": [1.0]})
    y = _build_occurrence_labels(fidx, events, horizon=1.0, frame_team_col="team_in_possession")
    assert list(y) == [1, 1, 1, 0, 0, 0]


def test_occurrence_label_robust_to_frame_id_gap():
    fidx = _frames_index()
    fidx.loc[3:, "frame_id"] = [99, 100, 101]  # non-contiguous ids, intact time
    events = pd.DataFrame({"game_id": ["g"], "period_id": [1], "team_id": ["A"], "time_seconds": [1.0]})
    y = _build_occurrence_labels(fidx, events, horizon=1.0, frame_team_col="team_in_possession")
    assert list(y) == [1, 1, 1, 0, 0, 0]  # unchanged -> no frame_id arithmetic


def test_occurrence_label_no_period_bleed():
    fidx = _frames_index()
    fidx.loc[3:, "period_id"] = 2
    events = pd.DataFrame({"game_id": ["g"], "period_id": [2], "team_id": ["A"], "time_seconds": [1.3]})
    y = _build_occurrence_labels(fidx, events, horizon=1.0, frame_team_col="team_in_possession")
    assert list(y) == [0, 0, 0, 1, 0, 0]


def test_occurrence_label_nan_team_event_dropna_false():
    """M2: groupby(dropna=False) -- a NaN-team event labels nothing but must not raise."""
    fidx = _frames_index()
    events = pd.DataFrame({"game_id": ["g"], "period_id": [1], "team_id": [np.nan], "time_seconds": [0.5]})
    y = _build_occurrence_labels(fidx, events, horizon=1.0, frame_team_col="team_in_possession")
    assert list(y) == [0, 0, 0, 0, 0, 0]


def test_occurrence_label_dtype_is_int():
    """M2: preserve xS's platform-int dtype (np.zeros(dtype=int))."""
    fidx = _frames_index()
    events = pd.DataFrame({"game_id": ["g"], "period_id": [1], "team_id": ["A"], "time_seconds": [1.0]})
    y = _build_occurrence_labels(fidx, events, horizon=1.0, frame_team_col="team_in_possession")
    assert y.dtype == np.dtype(int)


@pytest.mark.parametrize(("kind", "label"), [("shot", build_xshot_labels), ("cross", build_xcross_labels)])
def test_a_label_of_0_is_open_where_an_event_with_no_time_can_be_in_the_window(kind, label):
    """The event is between 0.9 and 1.3 s: the frames at 0.4 and 0.8 s hold it at each place, that at 0 s at some."""
    fidx = _frames_index().assign(game_id=1, team_in_possession=1)
    table = actions("1 pass 0.9", f"1 {kind} ?", "2 pass 1.3")
    np.testing.assert_array_equal(label(fidx, table, horizon_seconds=1.0), [np.nan, 1, 1, np.nan, 0, 0])
    # with no other action the event can be anywhere in the period, so a caller gives the whole table
    assert label(fidx, table[table["type_name"].eq(kind)], horizon_seconds=1.0).isna().all()
    # a timed event gives 1 beside an open one
    timed = actions("1 pass 0", f"1 {kind} 0.9", f"1 {kind} ?", "2 pass 1.3")
    assert label(fidx, timed, horizon_seconds=1.0).tolist()[:3] == [1, 1, 1]
