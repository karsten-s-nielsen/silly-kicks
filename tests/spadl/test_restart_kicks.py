"""The kick of a SkillCorner corner, free kick and throw-in, read from the ball (ADR-145, ADR-146)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from silly_kicks.bridge import to_possession_starts
from silly_kicks.corners import (
    CORNER_IDENTIFY_COLUMNS,
    add_corner_windows,
    compute_corner_chance_quality,
    identify_corners,
)
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._restart_kicks import restart_kicks
from silly_kicks.spadl.skillcorner import convert_to_actions

_HOME, _AWAY = 1, 2
_META = {"id": 7, "pitch_length": 105, "pitch_width": 68, "home_team": {"id": _HOME}}
_KEEPERS = {10 * _HOME, 10 * _AWAY}  # the one player of each team
_TYPE = spadlconfig.actiontype_id


_CORNER_IDS = [spadlconfig.actiontype_id[t] for t in ("corner_crossed", "corner_short")]


def _clock(frame, period):
    """The match clock of a frame: each period of the frames starts 600 frames after the one before."""
    seconds = (frame - 600 * (period - 1)) / 10
    return f"{(0, 45, 90, 105)[period - 1] + int(seconds // 60):02d}:{seconds % 60:04.1f}"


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
    return convert_to_actions(pd.DataFrame(possessions), _META, goalkeeper_ids=_KEEPERS, frames=frames)[0]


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


@pytest.mark.parametrize(
    ("ball", "expected"),
    [({(150, 180): (104.6, 0.4)}, (18.0, "kick", None, None)), ({}, (None, "reception", 10.0, 20.0))],
)
def test_the_corner_table_says_where_the_kick_comes_from_and_bounds_one_that_is_not_seen(ball, expected):
    actions = _actions(_GAP, _frames(ball))
    row = identify_corners(actions, provider="skillcorner").iloc[0]
    names = ("t_kick", "kick_time_source", "t_kick_earliest", "t_kick_latest")
    assert tuple(None if pd.isna(row[c]) else row[c] for c in names) == expected
    own = actions.set_index("action_id").loc[row["action_id"], ["original_event_id", "action_provenance"]].tolist()
    assert own == row[["original_event_id", "action_provenance"]].tolist() == [own[0], "derived"]


@pytest.mark.parametrize("undetected", [(), range(150, 181)], ids=["kick", "estimated kick"])
def test_the_possessions_change_the_latest_kick_alone(undetected):
    """A corner with a kick has its first touch from the possessions alone, also when the kick is an estimate."""
    actions = _actions(_GAP, _frames({(150, 180): (104.6, 0.4)}, undetected=undetected))
    starts = to_possession_starts(_tables(_GAP))
    without = identify_corners(actions, provider="skillcorner")
    given = identify_corners(actions, provider="skillcorner", possessions=starts)
    assert (without["t_kick_latest"].tolist(), given["t_kick_latest"].tolist()) == (
        [pytest.approx(np.nan, nan_ok=True)],
        [20.0],
    )
    pd.testing.assert_frame_equal(without.drop(columns="t_kick_latest"), given.drop(columns="t_kick_latest"))


def test_the_limit_in_the_row_comes_before_the_possessions():
    late = to_possession_starts(_tables(_GAP)).assign(time_seconds=25.0)
    row = identify_corners(_actions(_GAP, _frames({})), provider="skillcorner", possessions=late).iloc[0]
    assert (row["kick_time_source"], row["t_kick_latest"]) == ("reception", 20.0)


def test_each_match_reads_its_own_possessions():
    """The two matches have the same event ids and other times."""
    actions = _actions(_GAP, _frames({(150, 180): (104.6, 0.4)}))
    starts = to_possession_starts(_tables(_GAP))
    later = starts.assign(game_id="8", time_seconds=starts["time_seconds"] + 1)
    both = pd.concat([actions, actions.assign(game_id="8")])
    corners = identify_corners(both, provider="skillcorner", possessions=pd.concat([later, starts]))
    assert dict(zip(corners["game_id"].astype(str), corners["t_kick_latest"], strict=True)) == {"7": 20.0, "8": 21.0}


@pytest.mark.parametrize("touch", [(95.0, 40.0), (105.0, 40.0)], ids=["in the box", "on the goal line"])
def test_the_first_touch_is_where_the_possession_starts(touch):
    possessions = [_GAP[0], _possession(200, 230, _HOME, before="corner_for", first=touch, last=(60.0, 10.0))]
    corner = _corners(possessions, _frames({(150, 180): (104.6, 0.4)})).iloc[0]
    assert (corner["touch_x"], corner["touch_y"]) == touch


@pytest.mark.parametrize("rests", [{}, {(120, 135): (104.6, 0.4), (150, 170): (60.0, 0.0)}], ids=["no kick", "seen"])
def test_a_corner_with_no_touch_of_its_own_has_no_first_touch(rests):
    """A throw-in follows the first corner before a touch, so the next possession is not its own."""
    possessions = [
        _possession(0, 100, _HOME, after="corner_for"),
        _possession(200, 230, _HOME, before="throw_in_for", after="corner_for"),
        _possession(400, 430, _HOME, before="corner_for", first=(95.0, 40.0)),
    ]
    actions, starts = _actions(possessions, _frames(rests)), to_possession_starts(_tables(possessions))
    corners = identify_corners(actions, provider="skillcorner", possessions=starts).set_index("original_event_id")
    names = ["touch_x", "touch_y", "t_kick_latest", "kick_time_source"]
    assert corners.loc[["e200"], names[:3]].isna().all(axis=None)
    assert corners.loc["e200", "kick_time_source"] == "kick" if rests else pd.isna(corners.loc["e200", "t_kick"])
    assert corners.loc[["e400"], names].to_numpy().tolist() == [[95.0, 40.0, 40.0, "reception"]]


def test_the_start_of_the_possession_gives_the_first_touch_after_a_kick():
    actions = _actions(_GAP, _frames({(150, 180): (104.6, 0.4)}))
    event = actions.loc[actions["type_id"].isin(_CORNER_IDS), "original_event_id"].iloc[0]
    starts = pd.DataFrame({"game_id": actions["game_id"].iloc[0], "original_event_id": [event], "time_seconds": [20.0]})
    corner = identify_corners(actions, provider="skillcorner", possessions=starts).iloc[0]
    assert (corner["t_kick"], corner["t_kick_latest"]) == (18.0, 20.0)


def _tables(possessions, **meta):
    """The typed tables of the possessions that the readers of the bridge take."""
    rows = pd.DataFrame(possessions).assign(copy_index=0)
    rows = rows.astype({"team_id": "Int64", "player_id": "Int64"}).astype({"team_id": "string", "player_id": "string"})
    rows = rows.assign(sequence=range(len(rows)), type=rows["event_type"], period_id=rows["period"])
    for column in ("time_start", "time_end"):
        rows[column] = pd.to_timedelta("00:" + rows[column])
    key, facts = ["event_id", "copy_index"], ["sequence", "period_id", "type", "team_id", "player_id"]
    pitch = {"pitch_length": 105.0, "pitch_width": 68.0}
    meta = {"game_id": "7", "provider": "skillcorner", "home_team_id": "1", "away_team_id": "2"} | pitch | meta
    own = rows.drop(columns=[*facts, "event_type", "period"])
    none = pd.DataFrame(columns=["source", "reason", "record", "record_index"], dtype=object)
    return {
        "metadata": pa.Table.from_pylist([meta]),
        "events": pa.Table.from_pandas(rows[[*key, *facts]], preserve_index=False),
        "events_skillcorner": pa.Table.from_pandas(own, preserve_index=False),
        "left_out": pa.Table.from_pandas(none, preserve_index=False),
    }


@pytest.mark.parametrize("undetected", [range(150, 181), range(153, 178)], ids=["the whole rest", "a hole in it"])
def test_a_rest_that_only_the_estimated_ball_shows_is_the_estimated_kick_of_the_row(undetected):
    """0.3 s of detected rest on each side of a hole is no rest, so the kick rests on the estimate there too."""
    actions, limit = (_actions(_GAP, _frames(ball, undetected=undetected)) for ball in ({(150, 180): (104.6, 0.4)}, {}))
    corner, names = actions["type_id"].isin(_CORNER_IDS), ["time_seconds", "start_y", "time_source"]
    assert actions.loc[corner, names].to_numpy().tolist() == [[18.0, 0.0, "kick_estimated"]]
    pd.testing.assert_frame_equal(actions[~corner], limit[~corner])
    pd.testing.assert_frame_equal(actions.drop(columns=names), limit.drop(columns=names))


def test_a_corner_whose_kick_the_estimated_ball_does_not_show_keeps_its_limit():
    actions = _actions(_GAP, _frames({(150, 180): (100.0, 8.0)}, undetected=range(150, 181)))
    row = actions[actions["type_id"].isin(_CORNER_IDS)].iloc[0]
    assert (row["time_seconds"], row["time_source"]) == (19.98, "reception") and pd.isna(row["start_y"])


def test_a_detected_kick_comes_before_an_estimated_one():
    """The estimate has a later rest at the flag. The kick stays where the detected ball shows it."""
    frames = _frames({(130, 150): (104.6, 0.4), (170, 185): (104.6, 67.6)}, undetected=range(166, 200))
    row = _corners(_GAP, frames).iloc[0]
    assert (row["t_kick"], row["corner_side"], row["kick_time_source"]) == (15.0, "right", "kick")


#: A throw-in follows the first corner before a touch, so the row of that corner has no touch.
_NO_TOUCH = [
    _possession(0, 100, _HOME, after="corner_for"),
    _possession(200, 230, _HOME, before="throw_in_for", after="corner_for"),
    _possession(400, 430, _HOME, before="corner_for"),
]
_NO_TOUCH_RESTS = {(120, 135): (104.6, 0.4), (150, 170): (60.0, 0.0), (330, 360): (104.6, 67.6)}


def test_an_estimated_kick_gives_a_corner_with_no_touch_its_time_and_the_side_of_its_two_ends():
    actions = _actions(_NO_TOUCH, _frames(_NO_TOUCH_RESTS, undetected=range(110, 200)))
    names = ["time_seconds", "time_source", "start_x", "start_y", "end_x", "end_y"]
    assert actions.loc[actions["type_id"].isin(_CORNER_IDS), names].to_numpy().tolist() == [
        [13.5, "kick_estimated", 105.0, 0.0, 105.0, 0.0],
        [36.0, "kick", 105.0, 68.0, 52.5, 34.0],
    ]


#: The corners of :data:`_GAP` and of :data:`_NO_TOUCH` as 4.163.0 gave them, with the kicks as a table of their own.
_CORNER = {
    "game_id": "7",
    "corner_id": 0,
    "period_id": 1,
    "attacking_team_id": "1",
    "kicker_player_id": pd.NA,
    "corner_side": "right",
    "kick_x": 105.0,
    "kick_y": 0.0,
    "corner_kind": "direct",
    "corner_source": "skillcorner_restart_marker",
    "kick_time_source": "kick_estimated",
    "t_kick_earliest": 10.0,
    "action_id": 1,
    "original_event_id": "e200",
    "action_provenance": "derived",
    "source_provider": "skillcorner",
}
_TOUCH, _NO_TOUCH_PLACE = {"touch_x": 52.5, "touch_y": 34.0}, {"touch_x": np.nan, "touch_y": np.nan}
_SEEN = {"kick_time_source": "kick", "t_kick_earliest": np.nan, "corner_side": "left", "kick_y": 68.0}
_SECOND = {"corner_id": 1, "action_id": 4, "original_event_id": "e400"}


@pytest.mark.parametrize(
    ("possessions", "frames", "expected"),
    [
        (
            _GAP,
            _frames({(150, 180): (104.6, 0.4)}, undetected=range(150, 181)),
            [_CORNER | _TOUCH | {"t_kick": 18.0, "t_kick_latest": 20.0}],
        ),
        (
            _NO_TOUCH,
            _frames(_NO_TOUCH_RESTS, undetected=range(110, 200)),
            [
                _CORNER | _NO_TOUCH_PLACE | {"t_kick": 13.5, "t_kick_latest": np.nan},
                _CORNER | _TOUCH | _SEEN | _SECOND | {"t_kick": 36.0, "t_kick_latest": 40.0},
            ],
        ),
    ],
    ids=["a touch of its own", "no touch"],
)
def test_the_corner_table_with_the_possessions_is_that_of_the_kicks_as_a_table_of_their_own(
    possessions, frames, expected
):
    starts = to_possession_starts(_tables(possessions))
    corners = identify_corners(_actions(possessions, frames), provider="skillcorner", possessions=starts)
    expected = pd.DataFrame(expected, columns=list(CORNER_IDENTIFY_COLUMNS)).astype(CORNER_IDENTIFY_COLUMNS)
    pd.testing.assert_frame_equal(corners, expected)


def test_the_key_names_the_same_corners_with_the_frames_and_without_them():
    """The kick gives a corner a time, so ``t_kick`` is no key across two builds. The key of the action is one."""
    frames = _frames(_NO_TOUCH_RESTS, undetected=range(110, 200))
    key = ["game_id", "original_event_id", "action_provenance"]
    tables = [identify_corners(_actions(_NO_TOUCH, given), provider="skillcorner") for given in (frames, None)]
    seen, unseen = (corners.set_index(key, verify_integrity=True) for corners in tables)
    assert set(seen.index) == set(unseen.index) and seen["t_kick"].notna().all() and unseen["t_kick"].isna().all()


def test_the_first_corner_of_a_match_has_no_lower_bound_from_another_match():
    first = _actions([_possession(200, 230, _HOME, before="corner_for")], _frames({})).assign(game_id="8")
    both = pd.concat([_actions(_GAP, _frames({})), first])
    corners = identify_corners(both, provider="skillcorner").set_index("game_id")
    assert corners.loc["7", "t_kick_earliest"] == 10.0 and pd.isna(corners.loc["8", "t_kick_earliest"])


def test_the_first_corner_of_a_period_has_no_lower_bound():
    possessions = [_possession(0, 100, _HOME), _possession(800, 830, _HOME, before="corner_for", period=2)]
    corner = _corners(possessions, _frames({}, periods=(1, 2))).iloc[0]
    assert pd.isna(corner["t_kick_earliest"]) and corner["t_kick_latest"] == 20.0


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


@pytest.mark.parametrize("undetected", [(), range(150, 181)], ids=["kick", "estimated kick"])
def test_a_corner_is_short_when_its_team_receives_near_the_flag_of_the_kick(undetected):
    frames = _frames({(150, 180): (104.6, 0.4)}, undetected=undetected)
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


@pytest.mark.parametrize("undetected", [(), range(150, 181)], ids=["kick", "estimated kick"])
def test_the_inputs_stay_as_they_are(undetected):
    events, frames = pd.DataFrame(_GAP), _frames({(150, 180): (104.6, 0.4)}, undetected=undetected)
    before = events.copy(deep=True), frames.copy(deep=True)
    convert_to_actions(events, _META, goalkeeper_ids=_KEEPERS, frames=frames)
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


def test_a_stay_at_the_flag_before_the_kick_leaves_it_to_the_flight():
    """The camera leaves while the ball waits at the flag. It shows the ball there again for three frames, which is no
    rest, and then in the flight of the kick at 18.0 s."""
    ball = {(120, 150): (104.6, 0.4), (176, 178): (104.4, 0.6)} | _flight(180, seen=range(184, 190))
    unseen = [*range(101, 120), *range(151, 176), *range(179, 184), *range(190, 200)]
    corner = _corners(_GAP, _frames(ball, undetected=unseen)).iloc[0]
    assert abs(corner["t_kick"] - 18.0) < 0.2 and corner["kick_time_source"] == "kick"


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


@pytest.mark.parametrize(
    ("ball", "expected"),
    [
        ({(150, 180): (60.0, 20.0)}, (18.0, "kick_estimated")),
        ({(110, 120): (60.0, 20.0), (150, 180): (60.0, 20.0)}, (18.0, "kick_estimated")),  # the last of two rests
        ({(130, 149): (60.0, 20.0)}, (19.98, "reception")),  # the first touch is 5.1 s later
    ],
)
@pytest.mark.parametrize(("first", "kind"), [((80.0, 30.0), "freekick_crossed"), ((70.0, 25.0), "freekick_short")])
def test_a_free_kick_that_only_the_estimated_ball_shows(first, kind, ball, expected):
    possessions = [_FREE_KICK[0], _possession(200, 230, _HOME, before="free_kick_for", first=first)]
    row = _free_kick(_actions(possessions, _frames(ball, undetected=range(101, 200))))
    assert (row["time_seconds"], row["time_source"], row["type_id"]) == (*expected, _TYPE[kind])


def test_a_free_kick_with_a_seen_kick_keeps_its_row():
    """The estimated ball rests at the place again, after the kick that the detected ball shows."""
    seen, later = {(150, 165): (60.0, 20.0)}, {(175, 190): (60.0, 20.0)}
    actions = _actions(_FREE_KICK, _frames(seen | later, undetected=range(170, 200)))
    assert tuple(_free_kick(actions)[["time_seconds", "time_source"]]) == (16.5, "kick")
    pd.testing.assert_frame_equal(actions, _actions(_FREE_KICK, _frames(seen)))


def test_a_free_kick_with_no_possession_of_its_own_is_not_searched():
    possessions = [_FREE_KICK[0], _possession(200, 230, _HOME, before="throw_in_for", first=(80.0, 30.0))]
    frames = _frames({(150, 180): (60.0, 20.0)}, undetected=range(101, 200))
    pd.testing.assert_frame_equal(_actions(possessions, frames), _actions(possessions))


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
    "ball",
    [
        {(155, 170): (71.0, -0.5)},  # 11 m along the line from the place
        {(155, 170): (60.0, -3.5)},  # outside the band of the line
        {(120, 140): (60.0, -0.5)},  # the first touch is 5.98 s later
        {(155, 170): (60.0, -0.5), (171, 176): (66.0, 0.4), (177, 199): (np.nan, np.nan)},  # it rolls along the line
    ],
)
def test_a_throw_in_that_the_ball_does_not_show_keeps_its_limit(ball):
    row = _throw_in(_actions(_THROW_IN, _frames(ball)))
    assert (row["time_seconds"], row["time_source"]) == (19.98, "reception")


#: The ball stands on the line at the first touch (20.0 s) and moves into the pitch after it.
_FROM_THE_TOUCH = {(200, 202): (60.0, -0.5), (203, 230): (66.0, 6.0)}


@pytest.mark.parametrize("undetected", [(), range(101, 231)], ids=["detected ball", "estimated ball"])
def test_a_throw_in_kick_is_before_the_touch(undetected):
    row = _throw_in(_actions(_THROW_IN, _frames(_FROM_THE_TOUCH, undetected=undetected)))
    assert (row["time_seconds"], row["time_source"]) == (19.98, "reception")


@pytest.mark.parametrize("touch", ["20.0", 20.0 - 4e-7, 20.0 + 4e-7])
def test_the_frame_of_the_touch_is_known_in_each_form_of_its_time(touch):
    x, y, end_x, end_y = 60.0, 0.0, 70.0, 10.0
    restart = {"period_id": 1, "time_seconds": 19.98, "time_source": "reception", "gap_start": 10.0, "touch": touch}
    place = {"start_x": x, "start_y": y, "end_x": end_x, "end_y": end_y, "type_id": _TYPE["throw_in"], "result_id": 1}
    restarts = pd.DataFrame([restart | place])
    pd.testing.assert_frame_equal(restart_kicks(restarts, _frames(_FROM_THE_TOUCH)), restarts)


@pytest.mark.parametrize(
    ("possessions", "ball"),
    [(_FREE_KICK, {(150, 180): (60.0, 20.0)}), (_THROW_IN, {(155, 170): (60.0, -0.5)})],
    ids=["free kick", "throw-in"],
)
def test_the_estimated_ball_gives_a_kick_to_a_free_kick_and_a_throw_in_too(possessions, ball):
    """Each cell is the one that the detected ball gives, but for the mark."""
    seen, unseen = (_actions(possessions, _frames(ball, undetected=u)) for u in ((), range(150, 181)))
    assert "kick" in seen["time_source"].tolist()
    pd.testing.assert_frame_equal(unseen, seen.replace({"time_source": {"kick": "kick_estimated"}}))


def test_the_actions_stay_in_the_order_of_their_time():
    """An engagement in the gap lies after the kick and before the limit: the row of the corner moves before it."""
    frames = _frames({(150, 180): (104.6, 0.4)})
    actions = _actions(_GAP, frames)
    assert actions["time_seconds"].is_monotonic_increasing and actions["action_id"].tolist() == list(
        range(len(actions))
    )
    assert actions["time_source"].tolist()[:2] == ["event", "kick"] and actions["time_seconds"].tolist()[1] == 18.0


_BOUNDS = ["t_kick", "kick_time_source", "t_kick_earliest", "t_kick_latest", "touch_x", "touch_y"]


def _given():
    return {"provider": "skillcorner", "possessions": to_possession_starts(_tables(_GAP))}


@pytest.mark.parametrize("change", ["turned", "two matches", "number ids", "action ids out of order"])
def test_the_corner_table_does_not_depend_on_the_form_of_its_inputs(change):
    frames = _frames({(150, 180): (104.6, 0.4)}, undetected=range(150, 181))
    actions, given = _actions(_GAP, frames), _given()
    names = [c for c in _BOUNDS if c in identify_corners(actions, **given).columns]
    expected = identify_corners(actions, **given)[names]
    if change == "turned":
        actions = actions.iloc[::-1]
    elif change == "two matches":
        actions = pd.concat([actions, actions.assign(game_id="8")])  # each index label two times
    elif change == "action ids out of order":  # a table stored before ADR-065
        actions = actions.assign(action_id=actions["action_id"].to_numpy()[::-1])
    else:
        given |= {"possessions": given["possessions"].assign(game_id=7)}
    got = identify_corners(actions, **given)
    pd.testing.assert_frame_equal(got[got["game_id"].astype(str) == "7"][names], expected)
    assert expected["t_kick_earliest"].tolist() == [10.0] and expected["t_kick_latest"].tolist() == [20.0]


@pytest.mark.parametrize("change", ["no column", "no value"])
@pytest.mark.parametrize("column", ["action_id", "action_provenance"])
def test_actions_with_no_order_or_no_provenance_give_no_lower_bound(column, change):
    actions = _actions(_GAP, _frames({})).drop(columns=column)
    actions = actions if change == "no column" else actions.assign(**{column: None})
    row = identify_corners(actions, provider="skillcorner").iloc[0]
    assert row[["t_kick_earliest", column]].isna().all() and row["t_kick_latest"] == 20.0


def test_actions_with_no_end_place_give_no_first_touch():
    """The end place is no required column, so such a table still gives its corners."""
    frames = _frames({(150, 180): (104.6, 0.4)})
    corners = identify_corners(_actions(_GAP, frames).drop(columns=["end_x", "end_y"]), **_given())
    assert corners["t_kick"].tolist() == [18.0]
    assert corners[["touch_x", "touch_y", "t_kick_latest"]].isna().all(axis=None)


@pytest.mark.parametrize("change", ["another provider", "an older table"])
def test_the_possessions_are_refused_with_other_actions(change):
    actions, starts = _actions(_GAP, _frames({})), to_possession_starts(_tables(_GAP))
    provider = "sportec" if change == "another provider" else "skillcorner"
    actions = actions if change == "another provider" else actions.drop(columns="time_source")
    with pytest.raises(ValueError, match="possessions fits SkillCorner actions with time_source"):
        identify_corners(actions, provider=provider, possessions=starts)


def test_the_possession_starts_of_another_provider_are_refused():
    with pytest.raises(ValueError, match=r"has no rule for the provider 'dfl'; it reads \['skillcorner'\]"):
        to_possession_starts(_tables(_GAP, provider="dfl"))


def test_only_a_possession_with_a_player_gives_a_start():
    others = [
        {**_possession(40, 60, _HOME), "event_type": "passing_option"},
        {**_possession(70, 90, _HOME), "player_id": None},
    ]
    assert to_possession_starts(_tables([*_GAP, *others]))["original_event_id"].tolist() == ["e0", "e200"]


def test_the_possession_starts_are_relative_to_each_period():
    possessions = [_possession(600 * k + 50, 600 * k + 80, _HOME, period=k + 1) for k in range(4)]
    starts = to_possession_starts(_tables(possessions))
    assert starts[["period_id", "time_seconds"]].to_numpy().tolist() == [[1, 5.0], [2, 5.0], [3, 5.0], [4, 5.0]]


def test_a_match_with_no_possession_gives_an_empty_table():
    starts = to_possession_starts(_tables([{**p, "event_type": "passing_option"} for p in _GAP]))
    assert starts.empty and list(starts) == ["game_id", "original_event_id", "period_id", "time_seconds"]


def test_the_possession_starts_are_those_of_the_native_rows():
    frames = _frames({})
    starts, actions = to_possession_starts(_tables(_GAP)), _actions(_GAP, frames)
    native = actions[actions["action_provenance"].eq("native")]
    assert starts["original_event_id"].tolist() == native["original_event_id"].tolist()
    assert starts["time_seconds"].tolist() == [0.0, 20.0]
