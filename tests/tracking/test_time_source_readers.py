"""Each reader of an action's time, on a restart whose time is a limit (``time_source`` ``"reception"``; ADR-146).

Such a time is the first touch after the restart, not the kick. Each test compares with the same rows without the mark,
so a reader that stops to read the mark fails.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks.atomic.spadl import config as atomicconfig
from silly_kicks.atomic.spadl import convert_to_atomic
from silly_kicks.bridge import to_actions, to_frames
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.base import _RESTART_TYPE_IDS
from silly_kicks.tracking import add_ball_contacts, add_off_ball_runs, link_actions_to_frames
from silly_kicks.tracking._gk_geometry import resolve_restart_geometry
from silly_kicks.tracking._xcross_attempt import build_xcross_labels
from silly_kicks.tracking._xshot_occurrence import build_xshot_labels
from silly_kicks.tracking.utils import slice_around_event
from tests._typed_matches import tables

_GOALKICK = spadlconfig.actiontype_id["goalkick"]


@functools.cache
def _match() -> tuple[pd.DataFrame, pd.DataFrame]:
    given = tables("skillcorner")
    frames = to_frames(given)
    return to_actions(given, frames), frames


@functools.cache
def _scene() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows and the frames of ten minutes, which hold limits, measured times and one goal kick or more."""
    actions, frames = _match()
    rows = actions[(actions["period_id"] == 1) & (actions["time_seconds"] < 590)]
    assert {"event", "derived", "reception"} <= set(rows["time_source"])
    assert (rows["type_id"] == _GOALKICK).any()
    return rows.reset_index(drop=True), frames[frames["period_id"] == 1].reset_index(drop=True)


def _limits(actions: pd.DataFrame) -> np.ndarray:
    return actions["time_source"].eq("reception").to_numpy()


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_the_linker_gives_a_limit_no_frame():
    actions, frames = _scene()

    def linked(table: pd.DataFrame) -> np.ndarray:
        links = link_actions_to_frames(table, frames)[0].sort_values("action_row")
        return links["frame_id"].notna().to_numpy()

    limit, with_the_mark = _limits(actions), linked(actions)
    without_the_mark = linked(actions.drop(columns="time_source"))
    assert not with_the_mark[limit].any()
    assert without_the_mark[limit].any()
    np.testing.assert_array_equal(with_the_mark[~limit], without_the_mark[~limit])


def test_the_window_of_a_limit_is_empty():
    actions, frames = _scene()
    limits = set(actions.loc[_limits(actions), "action_id"])
    ids = set(slice_around_event(actions, frames, pre_seconds=0.5)["action_id"])
    assert not ids & limits
    without_the_mark = set(
        slice_around_event(actions.drop(columns="time_source"), frames, pre_seconds=0.5)["action_id"]
    )
    assert without_the_mark & limits
    assert ids == without_the_mark - limits


def test_the_runs_before_a_limit_are_missing_and_not_zero():
    actions, frames = _scene()
    limit = _limits(actions)

    def runners(table: pd.DataFrame) -> pd.Series:
        return add_off_ball_runs(table, frames, home_team_id=table["team_id"].iloc[0])["n_off_ball_runners_pre_window"]

    with_the_mark, without_the_mark = runners(actions), runners(actions.drop(columns="time_source"))
    assert with_the_mark[limit].isna().all()
    assert without_the_mark[limit].notna().any()
    pd.testing.assert_series_equal(with_the_mark[~limit], without_the_mark[~limit])


def test_a_goal_kick_with_a_limit_gets_the_rule_point():
    """At the limit the keeper stands where the first touch finds it, not where it kicked the ball."""
    actions, frames = _scene()
    frames = frames.assign(visibility=True)  # so that the keeper is seen at each limit
    kicks = (actions["type_id"] == _GOALKICK).to_numpy()
    assert _limits(actions)[kicks].all()
    source = resolve_restart_geometry(actions, frames=frames, distrust_native_origin=True)["start_coord_source"]
    without_the_mark = resolve_restart_geometry(
        actions.drop(columns="time_source"), frames=frames, distrust_native_origin=True
    )["start_coord_source"]
    assert set(source[kicks]) == {"restart_prior"}
    assert "tracking_gk" in set(without_the_mark[kicks])


def test_a_limit_has_no_first_contact_and_ends_the_window_before_it():
    actions, frames = _scene()
    limit = _limits(actions)
    contact = add_ball_contacts(actions, frames)["first_contact_time"]
    without_the_mark = add_ball_contacts(actions.drop(columns="time_source"), frames)["first_contact_time"]
    assert contact[limit].isna().all()
    assert without_the_mark[limit].notna().any()
    pd.testing.assert_series_equal(contact[~limit], without_the_mark[~limit])


@pytest.mark.parametrize(
    ("build", "kind"), [(build_xshot_labels, "shot_penalty"), (build_xcross_labels, "cross")], ids=["xshot", "xcross"]
)
def test_the_label_of_a_frame_does_not_read_a_limit(build, kind):
    """The second before the first touch after a penalty is not the second before the shot."""
    key = {"game_id": ["1"] * 2, "period_id": [1] * 2}
    index = pd.DataFrame({**key, "time_seconds": [19.5, 39.5], "team_in_possession": ["A"] * 2})
    action = {**key, "time_seconds": [19.98, 40.0], "team_id": ["A"] * 2, "type_id": spadlconfig.actiontype_id[kind]}
    actions = pd.DataFrame(action | {"time_source": ["reception", "event"]})
    assert build(index, actions).tolist() == [0, 1]
    assert build(index, actions.drop(columns="time_source")).tolist() == [1, 1]


def test_the_atomic_rows_keep_the_mark():
    actions, _ = _match()
    atomic = convert_to_atomic(actions)
    marks, given = (table["time_source"].value_counts() for table in (atomic, actions))
    assert atomic.columns[-1] == "time_source"
    assert (atomic["time_source"].notna() == atomic["time_seconds"].notna()).all()
    assert marks["event"] == given["event"] and marks["reception"] == given["reception"]
    assert set(marks.index) == set(given.index) == {"event", "derived", "reception"}  # a row made here is derived


def test_no_atomic_dribble_ends_at_a_restart():
    """Two rows of one team with the restart some metres away. The control: a pass at that place gets a dribble."""
    actions, _ = _match()
    restarts = [
        atomicconfig.actiontype_id[name] for name in ("corner", "freekick", "goalkick", "throw_in", "shot_penalty")
    ]
    dribble = atomicconfig.actiontype_id["dribble"]

    for table in (actions, actions.drop(columns="time_source")):
        atomic = convert_to_atomic(table)
        assert not (atomic["type_id"].eq(dribble) & atomic["type_id"].shift(-1).isin(restarts)).any()
        is_restart = table["type_id"].isin(_RESTART_TYPE_IDS)
        passes = table.assign(type_id=table["type_id"].mask(is_restart, spadlconfig.actiontype_id["pass"]))
        assert convert_to_atomic(passes)["type_id"].eq(dribble).sum() > atomic["type_id"].eq(dribble).sum()


def test_a_table_with_no_mark_has_the_atomic_columns_of_before():
    actions, _ = _match()
    atomic = convert_to_atomic(actions.drop(columns="time_source"))
    assert "time_source" not in atomic.columns
    assert list(convert_to_atomic(actions, preserve_native=["time_source"]).columns) == [*atomic.columns, "time_source"]
