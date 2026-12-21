"""A frame's game, period and time come from any row that holds them (ADR-141).

A per-frame function keys the goal map by its frame's game and period, and a table function reads each frame's period
and time. A row with a missing value does not take the frame's value away, wherever the row sits in the frame. The
missing-value gate makes one row in the middle of a table missing; these cases make each frame's first row missing,
the row that a first-row read takes. A frame in which no row holds a period has no goal end: the per-frame function
refuses with ``GoalEndUnresolvedError``, in every spelling, and the message names the function and the column. A table
function gives the complete result or the result without the rows R (the control's classes "equal", "row only" and
"as absent"). The cases run on the gate's own inputs. The gate cannot call ``prepare_xshot_training_data`` (no
builder for ``shots``): its case takes the gate's inputs of ``add_xshot_occurrence``, the actions as the shots.
The cases of a table function's time make the first row of every frame untimed: the answer is the complete result.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import GoalEndUnresolvedError
from silly_kicks.tracking._stoppages import stoppage_summary
from silly_kicks.tracking._xshot_occurrence import prepare_xshot_training_data
from tests.id_gate.test_missing_value_gate import MISSING, REFERENCE, _call_of, _norm, _outcome
from tests.tracking import _add_star_catalogue as cat

FRAME_KEYS = ["game_id", "period_id", "frame_id"]
TABLE_ENTRIES = (
    "silly_kicks.tracking.features.add_gk_influence",
    "silly_kicks.tracking.features.gk_closing_time_min_s",
    "silly_kicks.tracking.features.add_obso",
    "silly_kicks.tracking.features.add_press_commitment",
    "silly_kicks.tracking.features.add_cover_shadows",
    "silly_kicks.tracking._xcross_attempt.add_xcross_attempt",
    "silly_kicks.tracking._xcross_attempt.compute_xcross_attempt",
    "silly_kicks.tracking._xcross_attempt.prepare_xcross_training_data",
    "silly_kicks.tracking._xshot_occurrence.add_xshot_occurrence",
    "silly_kicks.tracking._xshot_occurrence.compute_xshot_occurrence",
    "silly_kicks.tracking._xshot_occurrence.prepare_xshot_training_data",
    "silly_kicks.tracking._ghost_gk.compute_ghost_gk",
    "silly_kicks.tracking._ghost_gk.prepare_ghost_gk_training_data",
    "silly_kicks.tracking._ghost_gk.serve_ghost_gk_positions",
    "silly_kicks.tracking._ghost_outfield.prepare_ghost_outfield_training_data",
    "silly_kicks.tracking._ghost_outfield.serve_ghost_outfield_positions",
)
#: The functions that took a frame's time from the frame's first row (the window of ``slice_around_event`` and of the
#: off-ball-run kernel, the sample of the positioning gap, the stoppage state): each gives the complete result.
FRAME_TIME_ENTRIES = (
    "silly_kicks.tracking.utils.slice_around_event",
    "silly_kicks.tracking.utils.link_actions_to_frames_elastic",
    "silly_kicks.tracking.features.actor_arc_length_pre_window",
    "silly_kicks.tracking.features.actor_displacement_pre_window",
    "silly_kicks.tracking.features.add_actor_pre_window",
    "silly_kicks.atomic.tracking.features.actor_arc_length_pre_window",
    "silly_kicks.atomic.tracking.features.actor_displacement_pre_window",
    "silly_kicks.atomic.tracking.features.add_actor_pre_window",
    "silly_kicks.tracking.features.add_off_ball_runs",
    "silly_kicks.tracking.features.add_off_ball_context",
    "silly_kicks.tracking.features.add_off_ball_run_values",
    "silly_kicks.tracking.features.add_elastic_sync",
    "silly_kicks.tracking._run_values.detect_off_ball_runs",
    "silly_kicks.tracking._run_features.run_tracking_features",
    "silly_kicks.positioning._compute.compute_positioning_gap",
    "silly_kicks.tracking._stoppages.with_stoppage_state",
)
PER_FRAME = (
    "silly_kicks.tracking._cover_shadows.lane_control",
    "silly_kicks.tracking._cover_shadows.compute_threat_pc",
    "silly_kicks.tracking._cover_shadows.compute_blocking_score",
    "silly_kicks.tracking._gk_influence.compute_gk_influence",
    "silly_kicks.tracking._packing.compute_packing_metrics",
)


def _no_period(frame: pd.DataFrame, how: str, rows: slice | list[int]) -> pd.DataFrame:
    """``frame`` with ``period_id`` missing in ``rows``, in the spelling ``how`` of the missing-value gate."""
    s = frame["period_id"]
    if how == REFERENCE:
        s = s.astype("float64")
    elif how == "extension-na":
        s = s.astype("Int64")
    else:
        s = s.astype(object)
    s.iloc[rows] = MISSING[how]
    return frame.assign(period_id=s)


@pytest.mark.parametrize("how", list(MISSING))
@pytest.mark.parametrize("key", PER_FRAME)
def test_a_frame_keeps_its_period_when_its_first_row_misses_it(key, how):
    """Fails when the function reads the frame's period from its first row: it then refuses a frame whose other rows
    hold the period, or answers for another period."""
    fn, kw = _call_of(key)
    want = _outcome(fn, kw)
    got = _outcome(fn, kw | {"frame": _no_period(kw["frame"], how, [0])})
    assert want.raised is None  # non-vacuity: the complete frame gives a result
    assert got.raised is None, f"{key} raises {got.raised} for a frame whose first row misses its period"
    assert _norm(got.value) == _norm(want.value)


@pytest.mark.parametrize("key", PER_FRAME)
def test_a_frame_with_no_period_refuses_and_names_the_function_and_the_column(key):
    """Fails when a frame with no period gets a goal end, or when the refusal changes class with the spelling or does
    not name the function and ``period_id``."""
    fn, kw = _call_of(key)
    name = key.rsplit(".", 1)[1]
    for how in MISSING:
        with pytest.raises(GoalEndUnresolvedError, match=rf"^{name}: .*; the frame has no period_id\.$"):
            fn(**(kw | {"frame": _no_period(kw["frame"], how, slice(None))}))


def _table_call(key: str):
    """(the callable, its complete inputs): the gate's, or for ``prepare_xshot_training_data`` its sibling's."""
    if not key.endswith("._xshot_occurrence.prepare_xshot_training_data"):
        return _call_of(key)
    _, kw = _call_of("silly_kicks.tracking._xshot_occurrence.add_xshot_occurrence")
    return prepare_xshot_training_data, {"frames": kw["frames"], "shots": kw["actions"], "home_team_id": cat._HOME}


def _by_position(value, keep=None):
    """A result in its normal form, a table by the position of its rows (``keep``: the rows to compare)."""
    if not isinstance(value, pd.DataFrame):
        return _norm(value)
    return _norm((value if keep is None else value[keep]).reset_index(drop=True))


@pytest.mark.parametrize("col", ["period_id", "time_seconds"])
@pytest.mark.parametrize("key", TABLE_ENTRIES)
def test_each_frame_keeps_its_key_when_its_first_row_misses_it(key, col):
    """Fails when a table function reads a frame's period or time from the frame's first row: the frame's other rows
    then lose their values, although they hold the frame's period and time. The answer is the complete result or the
    result without the rows R (R has no place in a period group or a time order, rule C1). A result that keeps the
    input's rows is compared on the other rows: a row R may show its own missing value (rule B)."""
    fn, kw = _table_call(key)
    frames = kw["frames"].assign(**{col: kw["frames"][col].astype("float64")})  # the missing value is the only change
    first = ~frames.duplicated(FRAME_KEYS).to_numpy()  # the first row of each frame: the rows R
    want = _outcome(fn, kw | {"frames": frames})
    got = _outcome(fn, kw | {"frames": frames.assign(**{col: frames[col].where(~first)})})
    absent = _outcome(fn, kw | {"frames": frames[~first]})
    assert first.sum() > 1 and want.raised is None  # non-vacuity: more than one frame, and a result to compare
    assert got.raised is None, f"{key} raises {got.raised}"
    aligned = all(isinstance(v, pd.DataFrame) and len(v) == len(frames) for v in (want.value, got.value))
    keep = ~first if aligned else None
    allowed = (_by_position(want.value, keep), _by_position(absent.value))
    assert _by_position(got.value, keep) in allowed, f"{key}: neither the complete result nor the result without R"


def test_one_game_spelled_two_ways_is_one_game_and_two_games_refuse():
    """Guards the raw read of frame_key: a column whose present raw values differ takes the
    canonical read, so one game spelled two ways is one game (ADR-019), and two games refuse by the name given."""
    from silly_kicks._missing import frame_key

    one = pd.DataFrame(
        {"game_id": pd.array([366, 366, 366, "366", "366"], dtype=object), "period_id": [None, 2.0, 2.0, 2.0, 2.0]}
    )
    assert frame_key(one, "probe") == (366, 2.0)
    assert frame_key(one.iloc[::-1].reset_index(drop=True), "probe") == ("366", 2.0)
    two = pd.DataFrame({"game_id": [366, 366, 367], "period_id": [1, 1, 1]})
    with pytest.raises(ValueError, match=r"^probe expects ONE frame"):
        frame_key(two, "probe")


def _first_rows_untimed(frames: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """``frames`` with its time as float64, the same frames with no time in the first row of each frame, and the mask
    of those first rows."""
    frames = frames.assign(time_seconds=frames["time_seconds"].astype("float64"))
    first = ~frames.duplicated(FRAME_KEYS).to_numpy()
    return frames, frames.assign(time_seconds=frames["time_seconds"].where(~first)), first


def _complete_form(got, want):
    """``got`` in the form that compares with ``want``. In a table of ``want``'s shape, a missing ``time_seconds`` cell
    takes ``want``'s: a first row keeps its own missing time in a result that carries the input's rows (rule B). In a
    report, each count of left-out rows is set aside: it counts the rows (their mark). A tuple is read item by item."""
    if isinstance(got, tuple) and isinstance(want, tuple) and len(got) == len(want):
        return tuple(_complete_form(g, w) for g, w in zip(got, want, strict=True))
    if dataclasses.is_dataclass(got) and not isinstance(got, type):
        return {
            f.name: _complete_form(getattr(got, f.name), getattr(want, f.name, None))
            for f in dataclasses.fields(got)
            if not f.name.endswith("_left_out")
        }
    if not isinstance(got, pd.DataFrame) or not isinstance(want, pd.DataFrame) or got.shape != want.shape:
        return got
    if "time_seconds" not in got.columns or "time_seconds" not in want.columns:
        return got
    g = got["time_seconds"].to_numpy(dtype="float64", na_value=np.nan)
    return got.assign(time_seconds=np.where(np.isnan(g), want["time_seconds"].to_numpy(dtype="float64"), g))


@pytest.mark.parametrize("key", FRAME_TIME_ENTRIES)
def test_a_frame_whose_first_row_has_no_time_keeps_the_time_of_its_other_rows(key):
    """Fails when a function takes a frame's time from the frame's first row: the frame then leaves its window, its
    sample or its stoppage span, although its other rows hold its time. The answer is the complete result; a first
    row may show its own missing time."""
    fn, kw = _call_of(key)
    frames, untimed, first = _first_rows_untimed(kw["frames"])
    want = _outcome(fn, kw | {"frames": frames})
    got = _outcome(fn, kw | {"frames": untimed})
    assert first.sum() > 1 and want.raised is None  # non-vacuity: more than one frame, and a result to compare
    assert got.raised is None, f"{key} raises {got.raised}"
    complete = _by_position(_complete_form(want.value, want.value))
    assert _by_position(_complete_form(got.value, want.value)) == complete, f"{key}: not the complete result"


def test_the_stoppage_summary_keeps_the_time_of_a_frame_whose_first_row_has_none():
    """Fails when ``stoppage_summary`` takes a frame's time from the frame's first row: the frame then falls out of its
    label horizon and its labels, although its other rows hold its time. Its input is the gate's frames with the
    columns of ``with_stoppage_state``, an unknown frame every 7th and a dead frame every 11th (the horizon binds), and
    labels at every fifth frame."""
    fn, kw = _call_of("silly_kicks.tracking._stoppages.with_stoppage_state")
    frames, untimed, first = _first_rows_untimed(fn(**kw))
    nth = frames.groupby(FRAME_KEYS, sort=False).ngroup().to_numpy()  # each row's frame, in the order of the frames
    state = np.where(nth % 7 == 3, "unknown", np.where(nth % 11 == 5, "dead", "live"))
    frames, untimed = frames.assign(stoppage_state=state), untimed.assign(stoppage_state=state)
    labels = frames[first][["period_id", "time_seconds"]].iloc[::5].reset_index(drop=True)
    want = stoppage_summary(frames, horizon_seconds=1.0, label_times=labels)
    got = stoppage_summary(untimed, horizon_seconds=1.0, label_times=labels)
    assert first.sum() > 1 and len(labels) > 1 and want["frames_horizon"] > 0  # non-vacuity: the horizon binds
    assert got == want


#: The run paths: each orders a player's track by time, so the case is one untimed row inside a track.
RUN_ENTRIES = (
    "silly_kicks.tracking.features.add_off_ball_runs",
    "silly_kicks.tracking.features.add_off_ball_run_values",
    "silly_kicks.tracking._run_values.detect_off_ball_runs",
)


@pytest.mark.parametrize("key", RUN_ENTRIES)
def test_one_untimed_first_row_keeps_its_place_in_the_track(key):
    """Fails when a run orders a player's track by the row's own time: one untimed row inside the track then sorts last
    and becomes the track's end. Each frame in turn has its first row untimed (the others keep their time); each call
    gives the complete result."""
    fn, kw = _call_of(key)
    frames, _, first = _first_rows_untimed(kw["frames"])
    want = _outcome(fn, kw | {"frames": frames})
    assert first.sum() > 1 and want.raised is None  # non-vacuity: more than one frame, and a result to compare
    complete = _by_position(_complete_form(want.value, want.value))
    wrong = []
    for row in np.flatnonzero(first):
        times = frames["time_seconds"].copy()
        times.iloc[int(row)] = np.nan
        got = _outcome(fn, kw | {"frames": frames.assign(time_seconds=times)})
        if got.raised is not None or _by_position(_complete_form(got.value, want.value)) != complete:
            wrong.append(frames["frame_id"].iloc[row])
    assert not wrong, f"{key}: not the complete result with the first row untimed in the frames {wrong[:10]}"
