"""The time of a DFL action from the tracking: the private step of the DFL branch of ``to_actions`` (ADR-147).

The cases of spec 3.5 (F1): the step reads one match, and it never returns times that were not set without an error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.bridge import to_actions, to_frames
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import SHOOTOUT_PERIOD
from silly_kicks.tracking import align_events_to_frames
from silly_kicks.tracking._action_time import sync_action_times
from tests._typed_matches import tables


def _match() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The DFL actions of the committed slice on the event clock, and its frames."""
    return to_actions(tables("dfl")), to_frames(tables("dfl"))


def test_the_step_sets_elastic_times_and_marks():
    actions, frames = _match()
    before = actions.copy()
    out = sync_action_times(actions, frames)
    pd.testing.assert_frame_equal(actions, before)  # pure
    aligned = align_events_to_frames(actions, frames)
    start = dict(zip(aligned["action_id"], aligned["elastic_frame_id"], strict=True))
    when = frames.drop_duplicates(["period_id", "frame_id"]).set_index(["period_id", "frame_id"])["time_seconds"]
    old = before.set_index("original_event_id")
    elastic = out[out["time_source"].eq("elastic")]
    assert len(elastic) == before["time_source"].eq("event").sum()  # each row of the slice has a start frame
    moved = 0
    for row in elastic.itertuples():
        was = old.loc[row.original_event_id]
        assert row.time_seconds == when[(row.period_id, int(start[was.action_id]))]
        moved += bool(row.time_seconds != was.time_seconds)
    assert moved > 0  # non-vacuity: the step moved a time


def test_frames_of_another_key_form_are_refused_with_both_ids():
    actions, frames = _match()
    bare = frames.assign(game_id=frames["game_id"].str.removeprefix("DFL-MAT-"))
    with pytest.raises(ValueError, match=r"'DFL-MAT-J03WMX'.*'J03WMX'"):
        sync_action_times(actions, bare)
    # the other side: the same frames with the id of the actions pass
    assert sync_action_times(actions, frames)["time_source"].eq("elastic").any()


def test_empty_frames_are_refused():
    actions, frames = _match()
    with pytest.raises(ValueError, match="frames were given and hold no row of the match"):
        sync_action_times(actions, frames.iloc[0:0])


def test_a_row_with_no_start_frame_keeps_its_time_and_event():
    """Two rows in a period that the frames do not hold have no start frame."""
    actions, frames = _match()
    extra = actions[actions["time_source"].eq("event")].head(2).assign(period_id=2, action_id=[100, 101])
    out = sync_action_times(pd.concat([actions, extra], ignore_index=True), frames)
    kept = out[out["period_id"].eq(2)]
    assert kept["time_seconds"].tolist() == extra["time_seconds"].tolist()
    assert kept["time_source"].eq("event").all()
    assert out.loc[out["period_id"].eq(1), "time_source"].eq("elastic").any()  # the other side: period 1 moves


def test_actions_of_two_games_are_refused():
    actions, frames = _match()
    two = pd.concat([actions, actions.assign(game_id="DFL-MAT-OTHER")], ignore_index=True)
    with pytest.raises(ValueError, match="reads one match"):
        sync_action_times(two, frames)


def test_actions_with_no_time_source_are_refused():
    actions, frames = _match()
    with pytest.raises(ValueError, match="time_source"):
        sync_action_times(actions.drop(columns="time_source"), frames)


def test_a_dribble_lies_between_its_neighbours_and_the_ids_follow_the_time():
    """Rules 2 and 3: a synthetic dribble takes the mean time of its neighbours; ``action_id`` counts the new order."""
    out = sync_action_times(*_match())
    assert out["action_id"].tolist() == list(range(len(out)))
    assert np.all(np.diff(out["time_seconds"].to_numpy()) >= 0)
    t = out["time_seconds"].to_numpy()
    dribble = (out["type_id"].eq(spadlconfig.actiontype_id["dribble"]) & out["time_source"].eq("derived")).to_numpy()
    assert dribble.any()
    for i in np.flatnonzero(dribble):
        assert t[i] == pytest.approx((t[i - 1] + t[i + 1]) / 2)


def test_a_table_with_no_event_row_comes_back_unchanged():
    actions, frames = _match()
    marked = actions.assign(time_source="kick")
    pd.testing.assert_frame_equal(sync_action_times(marked, frames), marked)


def test_shootout_rows_keep_their_event_time_and_place():
    """The tracking holds no shootout frames: the shootout rows keep their times and ``"event"``, after the match."""
    actions, frames = _match()
    shootout = actions[actions["time_source"].eq("event")].head(3)
    shootout = shootout.assign(period_id=SHOOTOUT_PERIOD, time_seconds=[1.0, 2.0, 3.0], action_id=[200, 201, 202])
    out = sync_action_times(pd.concat([actions, shootout], ignore_index=True), frames)
    last = out.tail(3)
    assert last["period_id"].eq(SHOOTOUT_PERIOD).all()
    assert last["time_seconds"].tolist() == [1.0, 2.0, 3.0]
    assert last["time_source"].eq("event").all()
