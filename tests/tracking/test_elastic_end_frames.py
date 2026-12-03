"""Cycle 6, A5: the end frames of the ball-out and goal terminations, set after the solve (the rule: ADR-093)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from silly_kicks.spadl import config as spc
from silly_kicks.tracking import _elastic_sync as es
from silly_kicks.tracking import align_events_to_frames

_SLICE = "tests/datasets/elastic_sync/j03wmx_slice"


def _actions(types, results=None):
    """One period with an event every 4 s: frames 0, 100, 200, ... at 25 frames per second."""
    results = results or ["success"] * len(types)
    return pd.DataFrame(
        {"action_id": range(len(types)), "time_seconds": [4.0 * i for i in range(len(types))], "type_name": types,
         "type_id": [spc.actiontype_id[t] for t in types], "result_id": [spc.result_id[r] for r in results]}
    )  # fmt: skip


def _ends(types, start, inside, outside, *, results=None, receive=None):
    """The end frames after the solve (action id -> (frame, confidence, error)); the ball is inside the pitch on the
    frames of ``inside`` and outside on those of ``outside``, and has no row on any other frame."""
    boundary = {f: 1.0 for f in inside} | {f: -1.0 for f in outside}
    ends = dict(receive or {})
    es._end_terminations(_actions(types, results), start, ends, boundary, 25.0, 0.0, 125.0)  # 25 fps, a 5 s margin
    return ends


def test_a_ball_out_ends_where_the_ball_leaves_the_pitch():
    inside, outside = [*range(40), *range(60, 80)], [*range(40, 60), *range(80, 101)]  # it leaves at 40, then at 80
    ends = _ends(["pass", "throw_in"], {0: (0,), 1: (100,)}, inside, outside, receive={0: (90, 0.8, 2.5)})
    frame, confidence, error = ends[0]
    assert (frame, confidence) == (40, 1.0) and math.isnan(error)  # the solve's frame 90 is replaced


@pytest.mark.parametrize(
    ("kind", "result"), [("shot", "success"), ("shot_penalty", "success"), ("bad_touch", "owngoal")]
)
def test_a_goal_ends_where_the_ball_crosses_the_line(kind, result):
    types, results = [kind, "pass"], [result, "success"]
    assert _ends(types, {0: (0,), 1: (100,)}, range(30), range(30, 101), results=results)[0][:2] == (30, 1.0)


@pytest.mark.parametrize(
    ("start", "inside", "outside"),
    [
        ({0: (0,), 1: (100,)}, range(101), ()),  # the ball stays on the pitch
        ({0: (0,), 2: (200,)}, range(210), range(210, 300)),  # it leaves after the next aligned start frame (200),
        # though before the next action's expected frame plus the margin (225)
        ({0: (0,), 1: (100,)}, range(40), range(41, 101)),  # no ball row on frame 40: a gap is no leaving frame
        ({0: (0,), 1: (100,)}, (), range(101)),  # outside from the window's first frame on
    ],
)
def test_no_end_frame_where_the_ball_does_not_leave_the_pitch_in_the_window(start, inside, outside):
    ends = _ends(["pass", "throw_in", "pass"], start, inside, outside, receive={0: (90, 0.8, 2.5)})
    assert 0 not in ends  # the solve's frame goes too


@pytest.mark.parametrize(("leaves", "end"), [(130, (130, 1.0)), (240, None)])  # its window ends 5 s past it (225)
def test_a_goal_that_ends_its_period_ends_in_a_window(leaves, end):
    ends = _ends(["pass", "shot_penalty"], {0: (0,), 1: (100,)}, range(leaves), range(leaves, 300))
    assert (ends[1][:2] if 1 in ends else None) == end


@pytest.fixture(scope="module")
def oracle():
    actions, frames = pd.read_parquet(f"{_SLICE}/actions.parquet"), pd.read_parquet(f"{_SLICE}/frames.parquet")
    return actions, frames, align_events_to_frames(actions, frames).set_index("action_id")


def test_the_end_frames_leave_the_start_frames_alone(oracle, monkeypatch):
    actions, frames, aligned = oracle
    monkeypatch.setattr(es, "_end_terminations", lambda *args: None)
    bypassed = align_events_to_frames(actions, frames).set_index("action_id")
    pd.testing.assert_series_equal(aligned["elastic_frame_id"].dropna(), bypassed["elastic_frame_id"].dropna())


@pytest.mark.parametrize("action_id", [154, 166])  # the slice's goal and a ball out
def test_the_end_frames_meet_the_truth(oracle, action_id):
    truth = pd.read_parquet(f"{_SLICE}/gt.parquet").set_index("action_id")["receive_frame_id"][action_id]
    assert abs(int(oracle[2].at[action_id, "elastic_receive_frame_id"]) - int(truth)) <= 2
