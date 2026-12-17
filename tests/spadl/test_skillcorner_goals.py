"""The goals of a SkillCorner match that no possession shows as one (ADR-146)."""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import goal_mask, match_goal_counts
from silly_kicks.spadl.skillcorner import convert_to_actions
from tests.spadl.test_restart_kicks import _AWAY, _HOME, _META, _possession

_NAME = dict(enumerate(spadlconfig.actiontypes))
_TAKER = 10 * _HOME


def _match(home: int | None, away: int | None, *own_goals: int, goals: int | None = 1) -> dict:
    """The match file with a result, one own goal of player ``team + 1`` for each team in ``own_goals``, and the goals
    of the taker of each possession."""
    players = [{"id": team + 1, "team_id": team, "own_goal": 1} for team in own_goals]
    players += [{"id": _TAKER, "team_id": _HOME, "goal": goals, "own_goal": None}]
    score = {"home_team_score": home, "away_team_score": away}
    return _META | {"away_team": {"id": _AWAY}, "players": players} | score


def _attack(*, after=None, before=None, end_type="pass", home_score=0):
    """The home team attacks, the ball is dead for 30 s, and the away team has the next possession."""
    attack = _possession(0, 100, _HOME, after=after) | {"end_type": end_type, "team_score": 0, "opponent_team_score": 0}
    next_one = _possession(400, 430, _AWAY, before=before) | {"team_score": 0, "opponent_team_score": home_score}
    return [attack, next_one]


def _goals(possessions, match):
    """The goals as ``[type, team, has a player, has a time]``, the count for each team, and all the types in order."""
    actions, _ = convert_to_actions(pd.DataFrame(possessions), match)
    counts = {str(team): goals for team, goals in match_goal_counts(actions).items() if goals}
    rows = actions[goal_mask(actions) | (actions["result_id"] == spadlconfig.result_id["owngoal"])]
    kind = rows["type_id"].map(_NAME)
    assert {type(player) for player in actions["player_id"].dropna()} == {str}
    facts = zip(kind, rows["team_id"], rows["player_id"].notna(), rows["time_seconds"].notna(), strict=True)
    return [list(f) for f in facts], counts, actions["type_id"].map(_NAME).tolist()


@pytest.mark.parametrize(("restart", "kind"), [("free_kick_for", "shot_freekick"), ("penalty_for", "shot_penalty")])
def test_a_restart_before_a_goal_marker_is_a_goal(restart, kind):
    """The score of the file has not risen yet. The marker of the next possession says that a goal came before it."""
    goals, counts, kinds = _goals(_attack(after=restart, before="goal_against"), _META)
    assert goals == [[kind, str(_HOME), False, False]]
    assert counts == {str(_HOME): 1} and kinds == ["pass", kind, "pass"]


def test_a_restart_before_a_goal_marker_of_the_other_team_is_no_goal():
    assert _goals(_attack(after="free_kick_for", before="goal_for"), _META)[0] == []


@pytest.mark.parametrize(("restart", "before"), [("penalty_for", "penalty_for"), ("free_kick_for", "goal_for")])
def test_a_goal_of_the_next_possession_is_not_the_restarts_goal_too(restart, before):
    """The penalty is saved and the team scores from the rebound. One file has ``goal_for`` before such a shot."""
    attack = _attack(after=restart)[0]
    rebound = _possession(400, 400, _HOME, before=before, after="goal_for") | {"end_type": "shot"}
    kick_off = _possession(800, 830, _AWAY, before="goal_against")
    possessions = [
        attack,
        rebound | {"team_score": 1, "opponent_team_score": 0},
        kick_off | {"team_score": 0, "opponent_team_score": 1},
    ]
    for match in (_META, _match(1, 0)):
        goals, counts, _ = _goals(possessions, match)
        assert goals == [["shot", str(_HOME), True, True]] and counts == {str(_HOME): 1}


@pytest.mark.parametrize("trace", [{"before": "goal_against"}, {"home_score": 1}])
def test_the_shot_beside_the_goal_is_the_goal_and_no_keeper_saved_it(trace):
    goals, counts, kinds = _goals(_attack(end_type="shot", **trace), _match(1, 0))
    assert goals == [["shot", str(_HOME), True, True]]
    assert counts == {str(_HOME): 1} and kinds == ["shot", "pass"]


@pytest.mark.parametrize("trace", [{"after": "goal_for"}, {"before": "goal_against"}, {"home_score": 1}, {}])
def test_a_goal_with_no_shot_is_a_row_with_no_place_and_no_time(trace):
    """The last case has no trace but the result: the goal came after the last possession."""
    possessions = _attack(**trace)
    goals, counts, kinds = _goals(possessions, _match(1, 0))
    assert goals == [["shot", str(_HOME), True, False]]
    assert counts == {str(_HOME): 1} and kinds == (["pass", "shot", "pass"] if trace else ["pass", "pass", "shot"])
    actions, _ = convert_to_actions(pd.DataFrame(possessions), _match(1, 0))
    assert actions.loc[actions["time_seconds"].isna(), ["start_x", "start_y", "end_x", "end_y"]].isna().all(axis=None)


def test_an_own_goal_is_a_row_of_the_team_whose_player_the_match_file_names():
    goals, counts, kinds = _goals(_attack(before="goal_against"), _match(1, 0, _AWAY))
    assert goals == [["bad_touch", str(_AWAY), True, False]]
    assert counts == {str(_HOME): 1} and kinds == ["pass", "bad_touch", "pass"]


@pytest.mark.parametrize("trace", [{"after": "goal_for"}, {"before": "goal_against"}, {"home_score": 1}])
def test_a_shot_of_a_player_with_no_goal_in_the_match_file_is_not_the_goal(trace):
    """The other team has an own goal, and that is the goal. The last two traces have no own goal either."""
    possessions = _attack(end_type="shot", **trace)
    goals, counts, kinds = _goals(possessions, _match(1, 0, _AWAY, goals=0))
    assert goals == [["bad_touch", str(_AWAY), True, False]]
    assert counts == {str(_HOME): 1} and kinds == ["shot", "bad_touch", "pass"]
    if "after" not in trace:
        assert _goals(possessions, _match(1, 0, goals=0))[0] == [["shot", str(_HOME), False, False]]


def test_with_no_goal_counts_in_the_match_file_the_marks_of_the_events_decide():
    match = _match(1, 0, _AWAY, goals=None)
    shot = _attack(after="goal_for", before="goal_against", end_type="shot", home_score=1)
    assert _goals(shot, match)[0] == [["shot", str(_HOME), True, True]]
    free_kick = _attack(after="free_kick_for", before="goal_against")
    assert _goals(free_kick, match)[0] == [["shot_freekick", str(_HOME), False, False]]


def test_a_goal_stays_with_its_player_when_the_match_file_gives_it_to_them():
    """The other team has an own goal too, and no possession shows it."""
    possessions = _attack(after="goal_for", before="goal_against", end_type="shot", home_score=1)
    goals, counts, _ = _goals(possessions, _match(2, 0, _AWAY))
    assert goals == [["shot", str(_HOME), True, True], ["bad_touch", str(_AWAY), True, False]]
    assert counts == {str(_HOME): 2}


@pytest.mark.parametrize(("restart", "kind"), [("free_kick_for", "shot_freekick"), ("penalty_for", "shot_penalty")])
def test_a_goal_with_no_player_gets_the_one_player_who_has_a_goal_left(restart, kind):
    possessions = _attack(after=restart, before="goal_against")
    assert _goals(possessions, _match(1, 0))[0] == [[kind, str(_HOME), True, False]]
    two = _match(1, 0)
    two["players"].append({"id": 5, "team_id": _HOME, "goal": 1, "own_goal": 0})
    assert _goals(possessions, two)[0] == [[kind, str(_HOME), False, False]]


def test_the_goal_of_a_free_kick_is_an_own_goal_when_no_player_of_the_team_has_a_goal_left():
    possessions = _attack(after="free_kick_for", before="goal_against")
    goals, counts, _ = _goals(possessions, _match(1, 0, _AWAY, goals=0))
    assert goals == [["bad_touch", str(_AWAY), True, False]] and counts == {str(_HOME): 1}


def test_a_goal_comes_after_the_restart_of_its_gap():
    kinds = _goals(_attack(after="corner_for", before="goal_against"), _match(1, 0))[2]
    assert kinds == ["pass", "corner_crossed", "shot", "pass"]


@pytest.mark.parametrize("match", [_match(0, 0), _match(None, None), _META])
def test_the_result_is_the_limit_and_with_no_result_no_goal_is_added(match):
    for end_type in ("pass", "shot"):
        assert _goals(_attack(before="goal_against", end_type=end_type), match)[0] == []


def test_a_goal_that_the_files_show_is_counted_one_time():
    """``goal_for`` after the shot, the marker of the kick-off and the rise of the score are one goal."""
    possessions = _attack(after="goal_for", before="goal_against", end_type="shot", home_score=1)
    for result in (1, 2):
        goals, counts, _ = _goals(possessions, _match(result, 0))
        assert goals[0] == ["shot", str(_HOME), True, True] and counts == {str(_HOME): result}
