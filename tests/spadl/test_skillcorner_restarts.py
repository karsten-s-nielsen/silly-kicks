"""A row for each restart of a SkillCorner match, from the markers of the possessions around it (ADR-146)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.vaep import features as fs
from tests.spadl.test_restart_kicks import _AWAY, _HOME, _actions, _flight, _frames, _possession

_NAME = dict(enumerate(spadlconfig.actiontypes))
_RESTARTS = ["corner_crossed", "corner_short", "freekick_crossed", "freekick_short", "goalkick", "throw_in"]


def _rows(possessions, frames=None):
    """The restart rows with the name of their type."""
    actions = _actions(possessions, frames)
    actions["kind"] = actions["type_id"].map(_NAME)
    return actions[actions["kind"].isin([*_RESTARTS, "shot_penalty"])]


def _gap(after, before, *, last=(60.0, 10.0), team=_HOME, first=(70.0, 20.0), **scores):
    """A possession of the home team, a stoppage of 10 s, and a possession of ``team``."""
    return [
        _possession(0, 100, _HOME, after=after, last=last) | scores,
        _possession(200, 230, team, before=before, first=first) | scores,
    ]


@pytest.mark.parametrize(
    ("after", "before", "team", "kind", "taker", "result"),
    [
        ("throw_in_for", "throw_in_for", _HOME, "throw_in", _HOME, 1),
        (None, "throw_in_for", _HOME, "throw_in", _HOME, 1),  # one marker is enough
        ("throw_in_for", "throw_in_against", _AWAY, "throw_in", _HOME, 0),  # the other team has the first touch
        ("corner_for", "corner_against", _AWAY, "corner_crossed", _HOME, 0),
        ("free_kick_against", "free_kick_for", _AWAY, "freekick_short", _AWAY, 1),
        ("goal_kick_against", "goal_kick_for", _AWAY, "goalkick", _AWAY, 1),
    ],
)
def test_a_marker_is_one_row_of_the_team_that_it_names(after, before, team, kind, taker, result):
    first = (50.0, 60.0) if kind == "freekick_short" else (70.0, 20.0)  # (60, 10) is (45, 58) for the away team
    rows = _rows(_gap(after, before, team=team, first=first))
    assert rows[["kind", "team_id", "result_id"]].to_numpy().tolist() == [[kind, str(taker), result]]
    row = rows.iloc[0]
    assert row["time_source"] == "reception" and row["time_seconds"] == 19.98
    assert pd.isna(row["player_id"]) and row["action_provenance"] == "derived"


def test_the_place_of_each_restart():
    """The throw-in and the free kick are where the possession before ended, in the direction of the restart's team."""
    for kind, place in (("throw_in", (60.0, 0.0)), ("free_kick", (60.0, 10.0)), ("goal_kick", (5.5, 34.0))):
        row = _rows(_gap(f"{kind}_for", f"{kind}_for")).iloc[0]
        assert (row["start_x"], row["start_y"]) == place and (row["end_x"], row["end_y"]) == (70.0, 20.0)
    row = _rows(_gap("throw_in_against", "throw_in_for", team=_AWAY)).iloc[0]
    assert (row["start_x"], row["start_y"]) == (45.0, 68.0)  # the same touchline, seen by the other team
    assert (row["end_x"], row["end_y"]) == (70.0, 20.0)


def test_the_side_of_a_corner_comes_from_the_ball_and_not_from_the_possession_before():
    gap = _gap("corner_for", "corner_for", last=(104.0, 60.0))  # the ball went out on the left
    row = _rows(gap).iloc[0]
    assert row["start_x"] == 105.0 and np.isnan(row["start_y"])
    rest = _frames({(150, 180): (104.6, 0.4)})
    unseen = [*range(101, 184), *range(190, 200)]
    flight = _frames(_flight(180, seen=range(184, 190)), undetected=unseen)
    for frames in (rest, flight):
        row = _rows(gap, frames).iloc[0]
        assert (row["start_x"], row["start_y"], row["time_source"]) == (105.0, 0.0, "kick")


def test_a_corner_with_no_known_side_is_short_by_the_nearer_flag():
    for first, kind in (
        ((98.0, 6.0), "corner_short"),
        ((98.0, 62.0), "corner_short"),
        ((94.0, 34.0), "corner_crossed"),
    ):
        assert _rows(_gap("corner_for", "corner_for", first=first))["kind"].tolist() == [kind]


def test_a_marker_at_the_end_of_a_period_is_no_restart():
    assert _rows([_possession(0, 100, _HOME, after="corner_for")]).empty
    assert _rows([_possession(0, 100, _HOME, after="corner_for"), _possession(700, 730, _HOME, period=2)]).empty


def test_two_restarts_in_one_gap_are_two_rows_and_the_first_has_no_time():
    rows = _rows(_gap("corner_for", "throw_in_for"))
    assert rows["kind"].tolist() == ["corner_crossed", "throw_in"]
    assert rows["time_source"].isna().tolist() == [True, False] and rows["time_seconds"].isna().tolist() == [
        True,
        False,
    ]
    throw_in = rows.iloc[1]
    assert np.isnan(throw_in["start_x"]) and np.isnan(
        throw_in["start_y"]
    )  # it was after the corner: no file says where


@pytest.mark.parametrize(
    ("gap", "ball", "kinds", "time"),
    [
        # the ball crosses the line at 17.0 s, and at the first frame of the gap
        (("goal_kick_for", "throw_in_for"), {(155, 170): (60.0, -0.5)}, ["goalkick", "throw_in"], 17.0),
        (("goal_kick_for", "throw_in_for"), {(90, 100): (60.0, -0.5)}, ["goalkick", "throw_in"], 10.0),
        # the last rest at the flag ends at 18.0 s
        (("throw_in_for", "corner_for"), {(150, 180): (104.6, 0.4)}, ["throw_in", "corner_crossed"], 18.0),
    ],
)
def test_the_first_of_two_restarts_stands_before_the_kick_of_the_second(gap, ball, kinds, time):
    """The ball gives the second restart its kick, seconds before its first touch. The first one stays before it."""
    before, after = _gap(*gap)
    if time == 10.0:  # the possession has no length, and the touch is near enough to its end
        before, after = before | {"time_start": before["time_end"]}, _possession(140, 170, _HOME, before=gap[1])
    actions = _actions([before, after], _frames(ball))
    actions["kind"] = actions["type_id"].map(_NAME)
    assert actions["kind"].tolist()[:3] == ["pass", *kinds]
    assert (actions["time_seconds"].isna().tolist()[:3], actions["time_seconds"][2]) == ([False, True, False], time)


@pytest.mark.parametrize(("score", "result"), [(0, 0), (1, 1)])
def test_a_penalty_is_a_goal_when_the_score_of_its_team_rises(score, result):
    """After a goal the other team has the ball, and the penalty has no possession of its own."""
    before = _possession(0, 100, _HOME, after="penalty_for") | {"team_score": 0, "opponent_team_score": 0}
    after = _possession(200, 230, _AWAY) | {"team_score": 0, "opponent_team_score": score}
    row = _rows([before, after]).iloc[0]
    assert (row["kind"], row["team_id"], row["result_id"]) == ("shot_penalty", str(_HOME), result)
    assert (row["start_x"], row["start_y"], row["end_x"], row["end_y"]) == (94.0, 34.0, 94.0, 34.0)
    assert np.isnan(row["time_seconds"])


def test_a_penalty_with_a_first_touch_is_no_goal():
    rows = _rows(_gap("penalty_for", "penalty_against", team=_AWAY, team_score=0, opponent_team_score=0))
    assert rows[["kind", "result_id", "time_source"]].to_numpy().tolist() == [["shot_penalty", 0, "reception"]]


def test_a_throw_in_after_a_goal_keeps_its_first_touch():
    """The score has risen at that touch, but only a penalty gives a goal with no touch of its own."""
    before, after = _gap("goal_for", "throw_in_against", team=_AWAY, team_score=0, opponent_team_score=0)
    row = _rows([before, after | {"opponent_team_score": 1}]).iloc[0]
    assert (row["kind"], row["result_id"], row["time_source"]) == ("throw_in", 0, "reception")


def test_a_possession_with_no_time_does_not_repeat_the_restarts():
    """The steps of the converter run one more time for each action with no time."""
    two = [
        *_gap("throw_in_for", "throw_in_for"),
        _possession(300, 330, _AWAY, before="goal_kick_for"),
        _possession(340, 350, _HOME) | {"time_start": None, "time_end": None},
    ]
    assert _rows(two)["kind"].tolist() == ["throw_in", "goalkick"]


def test_no_dribble_ends_at_a_restart():
    """The last pass ends 10 m from the throw-in. A carry from there to the line would be a ball out of play."""
    target = {"player_targeted_x_reception": 60.0 - 52.5, "player_targeted_y_reception": 10.0 - 34.0}
    last_pass = _possession(0, 100, _HOME, after="throw_in_for", last=(60.0, 10.0)) | target
    throw_in = _possession(200, 230, _HOME, before="throw_in_for", first=(70.0, 4.0), last=(80.0, 10.0))
    actions = _actions([last_pass, throw_in])
    assert actions["type_id"].map(_NAME).tolist() == ["pass", "throw_in", "dribble", "pass"]
    carry = actions.iloc[2]
    assert (carry["start_x"], carry["start_y"], carry["time_source"]) == (70.0, 4.0, "derived")
    assert pd.notna(carry["player_id"])


def test_the_time_features_read_measured_times_only():
    """The limit of a throw-in is 0.02 s before the touch, so the time to the next action is not known."""
    actions = _actions(_gap("throw_in_for", "throw_in_for", first=(70.0, 4.0)))
    i = int(np.flatnonzero(actions["type_id"].map(_NAME) == "throw_in")[0])
    states = fs.gamestates(actions, 2)
    for feature in (fs.time_delta(states).iloc[:, 0], fs.speed(states).iloc[:, 0]):
        assert feature.isna()[[i, i + 1]].all()
    every_time = fs.time_delta(fs.gamestates(actions.drop(columns="time_source"), 2)).iloc[:, 0]
    assert every_time[[i, i + 1]].notna().all()
