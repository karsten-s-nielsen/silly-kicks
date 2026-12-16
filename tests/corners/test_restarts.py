"""The corners of a SkillCorner match from its restart markers, and the kick of each one from the ball (ADR-145)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.corners import add_corner_windows, compute_corner_chance_quality, identify_corners
from silly_kicks.spadl import config as spadlconfig

_HOME, _AWAY = 1, 2
_NO_ACTIONS = pd.DataFrame(
    columns=["game_id", "period_id", "time_seconds", "team_id", "start_x", "start_y", "type_id", "result_id"]
)


def _possession(start, end, team, *, before=None, after=None, period=1):
    return {
        "event_type": "player_possession",
        "match_id": 7,
        "period": period,
        "frame_start": start,
        "frame_end": end,
        "team_id": team,
        "player_id": 10 * team,
        "game_interruption_before": before,
        "game_interruption_after": after,
    }


def _frames(ball, *, periods=(1,), undetected=()):
    """10 frames a second for 60 s of each period. ``ball``: {(first, last frame): (x, y)}; elsewhere at midfield."""
    rows = []
    for k, period in enumerate(periods):
        for f in range(k * 600, (k + 1) * 600):
            x, y = next((xy for (lo, hi), xy in ball.items() if lo <= f <= hi), (52.5 + 3 * (f % 2), 34.0))
            base = {
                "game_id": 7,
                "period_id": period,
                "frame_id": f,
                "time_seconds": (f % 600) / 10,
                "frame_rate": 10.0,
            }
            rows.append({**base, "is_ball": True, "x": x, "y": y, "visibility": f not in undetected})
            for team in (_HOME, _AWAY):
                player = {"is_ball": False, "x": 50.0, "y": 30.0, "visibility": True, "team_id": team}
                rows.append({**base, **player, "player_id": 10 * team})
    return pd.DataFrame(rows)


def _corners(possessions, frames):
    return identify_corners(_NO_ACTIONS, provider="skillcorner", events=pd.DataFrame(possessions), frames=frames)


_GAP = [_possession(0, 100, _HOME, after="corner_for"), _possession(200, 230, _HOME, before="corner_for")]


def test_the_kick_is_the_last_frame_of_the_rest_at_the_flag():
    corner = _corners(_GAP, _frames({(150, 180): (104.6, 0.4)})).iloc[0]
    assert corner["t_kick"] == 18.0 and corner["attacking_team_id"] == _HOME
    assert corner["corner_source"] == "skillcorner_restart_marker"  # and not the source of the corners of the actions
    assert (corner["kick_x"], corner["kick_y"], corner["corner_side"]) == (104.6, 0.4, "right")


def test_the_place_is_in_the_frame_of_the_corners_team():
    corner = _corners(_GAP, _frames({(150, 180): (0.4, 0.4)})).iloc[0]
    assert (round(corner["kick_x"], 6), round(corner["kick_y"], 6), corner["corner_side"]) == (104.6, 67.6, "left")


@pytest.mark.parametrize(
    "ball",
    [
        {(150, 153): (104.6, 0.4)},  # 0.3 s is no rest
        {(150, 180): (100.0, 8.0)},  # not at the flag
        {(150, 180): (104.6, 0.4), (181, 200): (102.3, 1.5)},  # 2.5 m away is no release
        {(150, 180): (104.6, 0.4), (181, 195): (102.3, 1.5)},  # farther away after 1.6 s is no release
        {(50, 90): (104.6, 0.4)},  # before the gap
        {(210, 225): (104.6, 0.4)},  # in the possession after the gap
    ],
)
def test_a_corner_whose_kick_is_not_seen_has_no_time_no_window_and_no_count(ball):
    corners = _corners(_GAP, _frames(ball))
    contacts = pd.DataFrame(columns=["game_id", "period_id", "time_seconds", "player_id", "frame_id", "contact_source"])
    windowed = add_corner_windows(corners, _frames(ball), contacts)
    missing = ["t_kick", "kick_x", "kick_y", "corner_side", "t_init", "t_target", "t_outcome", "target_snapshot_source"]
    assert len(windowed) == 1 and windowed[missing].isna().all(axis=None)
    quality = compute_corner_chance_quality(windowed, _NO_ACTIONS)
    assert quality[["n_shots", "n_goals"]].isna().all(axis=None)


def test_a_rest_in_frames_without_a_detected_ball_is_no_kick():
    assert _corners(_GAP, _frames({(150, 180): (104.6, 0.4)}, undetected=range(150, 181)))["t_kick"].isna().all()


def test_a_rest_with_a_hole_in_it_is_no_rest():
    hole = _frames({(150, 180): (104.6, 0.4)}, undetected=range(153, 178))  # 0.3 s of rest on each side of it
    assert _corners(_GAP, hole)["t_kick"].isna().all()


def test_the_gap_of_the_first_possession_of_a_period_starts_with_the_period():
    possessions = [_possession(0, 100, _HOME), _possession(800, 830, _HOME, before="corner_for", period=2)]
    corners = _corners(possessions, _frames({(750, 780): (104.6, 0.4)}, periods=(1, 2)))
    assert corners[["period_id", "t_kick"]].to_numpy().tolist() == [[2, 18.0]]


def test_a_ball_that_rolls_away_from_the_pitch_is_no_kick():
    behind_the_line = {(150, 180): (104.6, 0.4), (181, 200): (105.4, -3.5)}
    assert _corners(_GAP, _frames(behind_the_line))["t_kick"].isna().all()


def test_a_ball_at_the_flag_again_had_a_later_kick():
    """The camera leaves after the first rest. The ball is at the flag again just before the reception."""
    again = {(120, 140): (104.6, 0.4), (195, 197): (104.2, 0.8)}
    unseen = range(155, 195)
    assert _corners(_GAP, _frames(again, undetected=unseen))["t_kick"].isna().all()
    assert _corners(_GAP, _frames({(120, 140): (104.6, 0.4)}, undetected=unseen))["t_kick"].tolist() == [14.0]


def test_a_possession_long_after_the_rest_follows_a_later_kick():
    """The camera leaves after the rest and is back in midfield."""
    frames = _frames({(120, 140): (104.6, 0.4)}, undetected=range(160, 230))
    for start, kick in ((240, [14.0]), (241, [])):
        gap = [_GAP[0], _possession(start, start + 30, _HOME, before="corner_for")]
        assert _corners(gap, frames)["t_kick"].dropna().tolist() == kick


def test_a_rest_whose_track_shakes_near_the_flag_is_a_rest():
    shakes = {(f, f): (102.4 + 0.7 * (f % 2), 0.4) for f in range(150, 181)}
    assert _corners(_GAP, _frames(shakes))["t_kick"].tolist() == [18.0]


@pytest.mark.parametrize(
    "after",
    [
        {(181, 181): (104.3, 1.5), (182, 193): (102.3, 1.5)},  # 1.1 m away, at the flag; it goes on after 1.4 s
        {(181, 200): (102.0, 2.4)},  # it stops 3.3 m away
    ],
)
def test_a_ball_that_leaves_slowly_was_kicked_at_the_end_of_the_rest(after):
    assert _corners(_GAP, _frames({(150, 180): (104.6, 0.4)} | after))["t_kick"].tolist() == [18.0]


def test_the_last_rest_at_the_flag_is_the_kick():
    twice = {(120, 140): (104.6, 0.4), (176, 180): (104.2, 0.8)}  # the last one is 0.5 s, the shortest
    assert _corners(_GAP, _frames(twice))["t_kick"].tolist() == [18.0]


@pytest.mark.parametrize(
    ("possessions", "teams"),
    [
        ([_possession(0, 100, _HOME), _possession(200, 230, _AWAY, before="corner_against")], [_HOME]),
        ([_possession(0, 100, _AWAY, after="corner_against"), _possession(200, 230, _HOME)], [_HOME]),
        ([_possession(0, 100, _HOME, after="corner_for")], []),  # the period ends before the kick
        ([_possession(0, 100, _HOME, after="corner_for"), _possession(700, 730, _HOME, period=2)], []),
        ([_possession(0, 100, _HOME, after="throw_in_for"), _possession(200, 230, _HOME, before="throw_in_for")], []),
    ],
)
def test_each_corner_marker_is_one_corner_of_the_team_that_it_names(possessions, teams):
    corners = _corners(possessions, _frames({}, periods=(1, 2)))
    assert corners["attacking_team_id"].tolist() == teams and corners["corner_id"].tolist() == list(range(len(teams)))


def test_a_corner_with_another_restart_in_its_gap_has_the_first_rest():
    gap = [_possession(0, 100, _HOME, after="corner_for"), _possession(300, 330, _AWAY, before="throw_in_for")]
    both = {(120, 140): (104.6, 0.4), (250, 280): (104.0, 0.2)}
    assert _corners(gap, _frames(both))["t_kick"].tolist() == [14.0]
    assert _corners(gap, _frames({(250, 280): (104.0, 0.2)}))["t_kick"].isna().all()  # one rest: whose is not known
    before = {(105, 115): (50.0, 60.0)} | both
    assert _corners(gap, _frames(before))["t_kick"].isna().all()  # the first rest of the gap is not at a flag


def test_a_corner_is_short_when_its_team_receives_near_the_flag():
    rest = {(150, 180): (104.6, 0.4)}
    near, far = rest | {(200, 200): (98.0, 6.0)}, rest | {(200, 200): (94.0, 34.0)}
    assert _corners(_GAP, _frames(near))["corner_kind"].tolist() == ["short"]
    assert _corners(_GAP, _frames(far))["corner_kind"].tolist() == ["direct"]
    against = [_GAP[0], _possession(200, 230, _AWAY, before="corner_against")]
    assert _corners(against, _frames(near))["corner_kind"].tolist() == ["direct"]
    other_restart = [_GAP[0], _possession(200, 230, _HOME, before="throw_in_for")]
    assert _corners(other_restart, _frames(near))["corner_kind"].tolist() == ["direct"]


def test_numeric_text_in_the_events_is_its_number():
    events = pd.DataFrame(_GAP).astype(dict.fromkeys(("match_id", "period", "frame_start", "frame_end"), str))
    frames = _frames({(150, 180): (104.6, 0.4)})
    got = identify_corners(_NO_ACTIONS, provider="skillcorner", events=events, frames=frames)
    pd.testing.assert_frame_equal(got, _corners(_GAP, frames))


@pytest.mark.parametrize("ids", [str, float])
def test_a_team_id_spelled_another_way_in_the_events_is_the_same_team(ids):
    frames = _frames({(150, 180): (104.6, 0.4)})
    for marker, team in (("corner_for", _HOME), ("corner_against", _AWAY)):
        events = pd.DataFrame([_possession(0, 100, _HOME, after=marker), _possession(200, 230, _HOME)])
        got = _corners(events.assign(team_id=events["team_id"].map(ids)), frames)
        assert got["attacking_team_id"].tolist() == [team]


@pytest.mark.parametrize("team_type", ["Int64", "category", object])
def test_each_id_has_the_type_that_the_frames_give_it(team_type):
    """Also when one corner has no team: 1 stays 1 and does not become 1.0."""
    no_team = {**_possession(400, 430, _AWAY, before="corner_for"), "team_id": None}
    frames = _frames({(150, 180): (104.6, 0.4), (350, 380): (104.6, 0.4)})
    frames = frames.astype({"team_id": "Int64", "player_id": "Int64"}).astype({"team_id": team_type})
    contact = {"game_id": 7, "period_id": 1, "time_seconds": 18.5, "player_id": 10, "frame_id": 185}
    contacts = pd.DataFrame([contact | {"contact_source": "rdp"}])
    corners = add_corner_windows(_corners([*_GAP, no_team], frames), frames, contacts)
    assert corners["attacking_team_id"].isna().tolist() == [False, True]
    for column in ("game_id", "attacking_team_id", "winner_team_id", "winner_player_id"):
        assert isinstance(corners[column].iloc[0], (int, np.integer)), column


@pytest.mark.parametrize("false", [None, float("nan"), pd.NA, "False", 0])
def test_a_flag_reads_by_its_meaning(false):
    true = "True" if isinstance(false, str) else True
    frames = _frames({(150, 180): (104.6, 0.4)}, undetected=range(170, 181))
    other = frames.assign(
        **{c: frames[c].map({True: true, False: false}).astype(object) for c in ("is_ball", "visibility")}
    )
    pd.testing.assert_frame_equal(_corners(_GAP, other), _corners(_GAP, frames))


@pytest.mark.parametrize("column", ["is_ball", "visibility"])
def test_flag_text_with_no_meaning_is_refused(column):
    with pytest.raises(ValueError, match="neither a true word"):
        _corners(_GAP, _frames({}).assign(**{column: "Y"}))


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_a_corner_with_no_period_stays_with_no_kick(missing):
    events = pd.DataFrame(_GAP).astype({"period": object})
    events.loc[1, "period"] = missing
    corners = _corners(events, _frames({(150, 180): (104.6, 0.4)}))
    assert len(corners) == 1 and corners[["period_id", "t_kick"]].isna().all(axis=None)


@pytest.mark.parametrize(
    "wrong",
    [
        {"provider": "sportec"},
        {"frames": None},
        {"gi": pd.DataFrame()},
        {"frames": pd.concat([_frames({}), _frames({}).assign(game_id=8)])},
    ],
)
def test_an_events_table_that_cannot_be_read_so_is_refused(wrong):
    given = {"provider": "skillcorner", "events": pd.DataFrame(_GAP), "frames": _frames({})}
    with pytest.raises(ValueError, match="one SkillCorner match"):
        identify_corners(_NO_ACTIONS, **(given | wrong))


def test_an_events_table_with_a_repeated_index_reads_the_same():
    frames = _frames({(150, 180): (104.6, 0.4)})
    pd.testing.assert_frame_equal(_corners(pd.DataFrame(_GAP, index=[0, 0]), frames), _corners(_GAP, frames))


@pytest.mark.parametrize(
    "events",
    [
        pd.DataFrame(_GAP).assign(match_id=8),
        pd.concat([pd.DataFrame(_GAP), pd.DataFrame(_GAP).assign(match_id=8)]),
        pd.concat([pd.DataFrame(_GAP), pd.DataFrame(_GAP).assign(match_id=float("nan"))]),
        pd.DataFrame(_GAP).drop(columns="match_id"),
    ],
)
def test_events_that_are_not_of_the_match_of_the_frames_are_refused(events):
    with pytest.raises(ValueError, match="the match_id of each events row"):
        identify_corners(_NO_ACTIONS, provider="skillcorner", events=events, frames=_frames({}))


def test_the_corners_of_the_actions_come_with_a_warning(recwarn):
    """Their time is the end of the first possession, and not each corner has an action."""
    corner = {"game_id": 7, "period_id": 1, "time_seconds": 23.0, "team_id": _HOME, "start_x": 98.0, "start_y": 6.0}
    actions = pd.DataFrame([{**corner, "type_id": spadlconfig.actiontype_id["corner_short"], "result_id": 1}])
    with pytest.warns(UserWarning, match="Give events and frames"):
        identify_corners(actions, provider="skillcorner")
    recwarn.clear()
    identify_corners(actions, provider="sportec")
    identify_corners(actions, provider="skillcorner", events=pd.DataFrame(_GAP), frames=_frames({}))
    assert not len(recwarn)


def test_the_inputs_stay_as_they_are():
    events, frames = pd.DataFrame(_GAP), _frames({(150, 180): (104.6, 0.4)})
    before = events.copy(deep=True), frames.copy(deep=True)
    identify_corners(_NO_ACTIONS, provider="skillcorner", events=events, frames=frames)
    pd.testing.assert_frame_equal(events, before[0])
    pd.testing.assert_frame_equal(frames, before[1])
