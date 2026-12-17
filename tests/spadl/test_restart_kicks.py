"""The kick of a SkillCorner corner, free kick and throw-in, read from the ball (ADR-145, ADR-146)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.corners import add_corner_windows, compute_corner_chance_quality, identify_corners
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.skillcorner import convert_to_actions

_HOME, _AWAY = 1, 2
_META = {"id": 7, "pitch_length": 105, "pitch_width": 68, "home_team": {"id": _HOME}}
_TYPE = spadlconfig.actiontype_id


def _clock(frame, period):
    """The match clock of a frame: each period of the frames starts 600 frames after the one before."""
    seconds = (frame - 600 * (period - 1)) / 10
    return f"{45 * (period - 1) + int(seconds // 60):02d}:{seconds % 60:04.1f}"


def _possession(start, end, team, *, before=None, after=None, period=1, first=(52.5, 34.0), last=(52.5, 34.0)):
    """A possession from frame ``start`` to frame ``end``; ``first`` and ``last`` are its places in SPADL metres."""
    return {
        "event_type": "player_possession",
        "event_id": f"e{start}",
        "period": period,
        "time_start": _clock(start, period),
        "time_end": _clock(end, period),
        "team_id": team,
        "player_id": 10 * team,
        "x_start": first[0] - 52.5,
        "y_start": first[1] - 34.0,
        "x_end": last[0] - 52.5,
        "y_end": last[1] - 34.0,
        "start_type": "unknown",
        "end_type": "pass",
        "player_targeted_x_reception": None,
        "player_targeted_y_reception": None,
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


def _actions(possessions, frames=None):
    return convert_to_actions(pd.DataFrame(possessions), _META, frames=frames)[0]


def _corners(possessions, frames):
    return identify_corners(_actions(possessions, frames), provider="skillcorner")


_GAP = [_possession(0, 100, _HOME, after="corner_for"), _possession(200, 230, _HOME, before="corner_for")]


def test_the_kick_is_the_last_frame_of_the_rest_at_the_flag():
    corner = _corners(_GAP, _frames({(150, 180): (104.6, 0.4)})).iloc[0]
    assert corner["t_kick"] == 18.0 and corner["attacking_team_id"] == str(_HOME)
    assert corner["corner_source"] == "skillcorner_restart_marker"  # and not the source of the corners of the actions
    assert (corner["kick_x"], corner["kick_y"], corner["corner_side"]) == (105.0, 0.0, "right")


def test_the_place_is_the_flag_of_the_kick_in_the_frame_of_the_corners_team():
    corner = _corners(_GAP, _frames({(150, 180): (0.4, 0.4)})).iloc[0]
    assert (corner["kick_x"], corner["kick_y"], corner["corner_side"]) == (105.0, 68.0, "left")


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
    missing = ["t_kick", "kick_y", "corner_side", "t_init", "t_target", "t_outcome", "target_snapshot_source"]
    assert len(windowed) == 1 and windowed[missing].isna().all(axis=None)
    quality = compute_corner_chance_quality(windowed, _actions(_GAP, _frames(ball)))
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
    assert corners["attacking_team_id"].tolist() == [str(t) for t in teams] and corners["corner_id"].tolist() == list(
        range(len(teams))
    )


def test_a_corner_with_another_restart_in_its_gap_has_the_first_rest():
    gap = [_possession(0, 100, _HOME, after="corner_for"), _possession(300, 330, _AWAY, before="throw_in_for")]
    both = {(120, 140): (104.6, 0.4), (250, 280): (104.0, 0.2)}
    assert _corners(gap, _frames(both))["t_kick"].tolist() == [14.0]
    assert _corners(gap, _frames({(250, 280): (104.0, 0.2)}))["t_kick"].isna().all()  # one rest: whose is not known
    before = {(105, 115): (50.0, 60.0)} | both
    assert _corners(gap, _frames(before))["t_kick"].isna().all()  # the first rest of the gap is not at a flag


def test_a_corner_is_short_when_its_team_receives_near_the_flag_of_the_kick():
    frames = _frames({(150, 180): (104.6, 0.4)})
    for first, team, marker, kind in (
        ((98.0, 6.0), _HOME, "corner_for", "short"),
        ((94.0, 34.0), _HOME, "corner_for", "direct"),
        ((98.0, 62.0), _HOME, "corner_for", "direct"),  # near the other flag
        ((98.0, 6.0), _AWAY, "corner_against", "direct"),
        ((98.0, 6.0), _HOME, "throw_in_for", "direct"),  # the first touch belongs to the throw-in
    ):
        corners = _corners([_GAP[0], _possession(200, 230, team, before=marker, first=first)], frames)
        assert corners["corner_kind"].tolist() == [kind], (first, team, marker)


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


def test_the_frames_of_another_match_are_refused():
    for frames in (_frames({}).assign(game_id=8), pd.concat([_frames({}), _frames({}).assign(game_id=8)])):
        with pytest.raises(ValueError, match="not those of the match"):
            _actions(_GAP, frames)
    assert len(_actions(_GAP, _frames({}).assign(game_id="7")))  # the same match, as text


def test_tokens_do_not_fit_a_table_with_its_own_corner_rows():
    with pytest.raises(ValueError, match="time_source"):
        identify_corners(_actions(_GAP), provider="skillcorner", gi=pd.DataFrame())


def test_the_corners_of_the_actions_come_with_a_warning(recwarn):
    """Their time is the end of the first possession, and not each corner has an action."""
    corner = {"game_id": 7, "period_id": 1, "time_seconds": 23.0, "team_id": _HOME, "start_x": 98.0, "start_y": 6.0}
    actions = pd.DataFrame([{**corner, "type_id": spadlconfig.actiontype_id["corner_short"], "result_id": 1}])
    with pytest.warns(UserWarning, match="silly_kicks.bridge.to_actions"):
        identify_corners(actions, provider="skillcorner")
    recwarn.clear()
    identify_corners(actions, provider="sportec")
    identify_corners(_actions(_GAP), provider="skillcorner")
    assert not len(recwarn)


def test_the_inputs_stay_as_they_are():
    events, frames = pd.DataFrame(_GAP), _frames({(150, 180): (104.6, 0.4)})
    before = events.copy(deep=True), frames.copy(deep=True)
    convert_to_actions(events, _META, frames=frames)
    pd.testing.assert_frame_equal(events, before[0])
    pd.testing.assert_frame_equal(frames, before[1])


def _flight(kick, *, seen, speed=20.0, flag=(105.0, 0.0), to=(94.0, 34.0)):
    """The ball of a corner kicked at frame ``kick`` on a straight line; only the frames in ``seen`` show it."""
    way = np.subtract(to, flag) / np.hypot(*np.subtract(to, flag))
    return {(f, f): tuple(np.add(flag, way * speed * (f - kick) / 10)) for f in seen}


def test_the_flight_gives_the_kick_when_no_frame_shows_the_rest():
    ball, unseen = _flight(180, seen=range(184, 190)), [*range(101, 184), *range(190, 200)]
    corner = _corners(_GAP, _frames(ball, undetected=unseen)).iloc[0]
    assert abs(corner["t_kick"] - 18.0) < 0.2
    assert (corner["kick_x"], corner["kick_y"], corner["corner_side"]) == (105.0, 0.0, "right")
    far = _flight(180, seen=range(197, 200))  # the first seen frame is more than 30 m from the flag
    assert _corners(_GAP, _frames(far, undetected=range(101, 197)))["t_kick"].isna().all()
    slow = _flight(180, seen=range(190, 196), speed=4.0)  # no kick leaves the flag so slowly
    assert _corners(_GAP, _frames(slow, undetected=[*range(101, 190), 196, 197, 198, 199]))["t_kick"].isna().all()


def test_a_flight_from_before_the_gap_is_no_kick_of_the_corner():
    """The line of the ball comes back to the flag at 18.0 s, and the possession before the corner ends at 18.3 s."""
    ball, unseen = _flight(180, seen=range(184, 190)), [*range(101, 184), *range(190, 200)]
    late = [_possession(0, 183, _HOME, after="corner_for"), _GAP[1]]
    assert _corners(late, _frames(ball, undetected=unseen))["t_kick"].isna().all()


def test_a_flight_belongs_to_no_corner_without_its_own_possession():
    ball, unseen = _flight(180, seen=range(184, 190)), [*range(101, 184), *range(190, 200)]
    lost = [_GAP[0], _possession(200, 230, _HOME, before="throw_in_for")]
    assert _corners(lost, _frames(ball, undetected=unseen))["t_kick"].isna().all()


_FREE_KICK = [
    _possession(0, 100, _HOME, after="free_kick_for", last=(60.0, 20.0)),
    _possession(200, 230, _HOME, before="free_kick_for", first=(80.0, 30.0)),
]


def _free_kick(actions):
    rows = actions[actions["type_id"].isin([_TYPE["freekick_crossed"], _TYPE["freekick_short"]])]
    assert len(rows) == 1
    return rows.iloc[0]


@pytest.mark.parametrize("spot", [(61.0, 21.0), (44.0, 47.0)])  # the same place in each direction of play
def test_the_kick_of_a_free_kick_is_the_last_rest_at_its_place(spot):
    row = _free_kick(_actions(_FREE_KICK, _frames({(110, 120): spot, (150, 180): spot})))
    assert (row["time_seconds"], row["time_source"]) == (18.0, "kick")
    assert (row["start_x"], row["start_y"]) == (60.0, 20.0)  # the place stays the one of the files


@pytest.mark.parametrize(
    "ball",
    [
        {(150, 180): (66.0, 20.0)},  # 6 m from the place
        {(130, 149): (60.0, 20.0)},  # the first touch is 5.1 s later
        {(150, 153): (60.0, 20.0)},  # 0.3 s is no rest
    ],
)
def test_a_free_kick_whose_kick_is_not_seen_keeps_its_limit(ball):
    row = _free_kick(_actions(_FREE_KICK, _frames(ball)))
    assert (row["time_seconds"], row["time_source"]) == (19.98, "reception")


@pytest.mark.parametrize("kind", ["goal_kick", "penalty"])
def test_the_ball_gives_no_time_to_the_other_restarts(kind):
    gap = [_possession(0, 100, _HOME, after=f"{kind}_for"), _possession(200, 230, _HOME, before=f"{kind}_for")]
    everywhere = _frames({(150, 180): (52.5, 34.0)})
    pd.testing.assert_frame_equal(_actions(gap, everywhere), _actions(gap))


_THROW_IN = [
    _possession(0, 100, _HOME, after="throw_in_for", last=(60.0, 1.0)),
    _possession(200, 230, _HOME, before="throw_in_for", first=(70.0, 10.0)),
]


def _throw_in(actions):
    rows = actions[actions["type_id"] == _TYPE["throw_in"]]
    assert len(rows) == 1
    return rows.iloc[0]


@pytest.mark.parametrize("spot", [(62.0, -0.5), (43.0, 68.5)])  # the same place in each direction of play
def test_a_throw_in_starts_when_the_ball_last_crosses_the_line(spot):
    without = _throw_in(_actions(_THROW_IN))
    row = _throw_in(_actions(_THROW_IN, _frames({(120, 130): spot, (155, 170): spot})))
    assert (row["time_seconds"], row["time_source"]) == (17.0, "kick")
    assert (row["start_x"], row["start_y"]) == (without["start_x"], without["start_y"])  # the place of the files


@pytest.mark.parametrize(
    ("ball", "undetected"),
    [
        ({(155, 170): (71.0, -0.5)}, ()),  # 11 m along the line from the place
        ({(155, 170): (60.0, -3.5)}, ()),  # outside the band of the line
        ({(120, 140): (60.0, -0.5)}, ()),  # the first touch is 5.98 s later
        ({(155, 170): (60.0, -0.5), (171, 176): (66.0, 0.4)}, range(177, 200)),  # it rolls along the line
    ],
)
def test_a_throw_in_that_the_ball_does_not_show_keeps_its_limit(ball, undetected):
    row = _throw_in(_actions(_THROW_IN, _frames(ball, undetected=undetected)))
    assert (row["time_seconds"], row["time_source"]) == (19.98, "reception")


def test_the_actions_stay_in_the_order_of_their_time():
    """An engagement in the gap lies after the kick and before the limit: the row of the corner moves before it."""
    frames = _frames({(150, 180): (104.6, 0.4)})
    actions = _actions(_GAP, frames)
    assert actions["time_seconds"].is_monotonic_increasing and actions["action_id"].tolist() == list(
        range(len(actions))
    )
    assert actions["time_source"].tolist()[:2] == ["event", "kick"] and actions["time_seconds"].tolist()[1] == 18.0
