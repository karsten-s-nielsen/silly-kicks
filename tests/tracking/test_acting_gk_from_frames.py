"""Tests for silly_kicks.tracking._gk_resolve.acting_gk_from_frames (mirror of defending, CR 2026-07-01).

Resolves the ACTING team's GK (== team predicate) with an identity fallback so a goal-kick whose keeper
is undetected at the linked event frame still resolves (the keeper's identity is roster-stable post-4.38.0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.tracking._gk_resolve import acting_gk_from_frames, defending_gk_from_frames


def _row(pid, team, gk, x, *, frame_id, t, period=1, is_ball=False):
    return dict(
        game_id=1,
        period_id=period,
        frame_id=frame_id,
        time_seconds=t,
        frame_rate=25.0,
        player_id=pid,
        team_id=team,
        is_ball=is_ball,
        is_goalkeeper=gk,
        x=x,
        y=34.0,
        source_provider="sportec",
        team_attacking_direction="ltr",
    )


def _one_frame(*, include_home_gk=True):
    """Single frame at t=5: home GK 100, away GK 200, one outfield each, ball."""
    rows = [
        _row(np.nan, np.nan, False, 50.0, frame_id=10, t=5.0, is_ball=True),
        _row(200, 2, True, 100.0, frame_id=10, t=5.0),
        _row(101, 1, False, 40.0, frame_id=10, t=5.0),
        _row(201, 2, False, 60.0, frame_id=10, t=5.0),
    ]
    if include_home_gk:
        rows.append(_row(100, 1, True, 5.0, frame_id=10, t=5.0))
    return pd.DataFrame(rows)


def _actions(team_id=1, t=5.0, period=1, aid=1):
    return pd.DataFrame(
        {
            "action_id": [aid],
            "period_id": [period],
            "time_seconds": [t],
            "team_id": [team_id],
            "player_id": [101],
            "start_x": [40.0],
            "start_y": [30.0],
            "type_id": [0],
            "game_id": [1],
        }
    )


# --------------------------------------------------------------------------------------
# Mirror of defending -- the acting-team inversion
# --------------------------------------------------------------------------------------
def test_resolves_acting_gk_home():
    result = acting_gk_from_frames(_actions(team_id=1), _one_frame())
    assert result.iloc[0] == 100  # home acts -> home GK (not away 200)


def test_resolves_acting_gk_away():
    result = acting_gk_from_frames(_actions(team_id=2), _one_frame())
    assert result.iloc[0] == 200  # away acts -> away GK


def test_all_actions_each_own_team_gk():
    frames = _one_frame()
    actions = pd.DataFrame(
        {
            "action_id": [1, 2, 3],
            "period_id": [1, 1, 1],
            "time_seconds": [5.0, 5.0, 5.0],
            "team_id": [1, 1, 2],
            "player_id": [101, 101, 201],
            "start_x": [40.0, 40.0, 60.0],
            "start_y": [30.0, 30.0, 34.0],
            "type_id": [0, 5, 8],
            "game_id": [1, 1, 1],
        }
    )
    result = acting_gk_from_frames(actions, frames)
    assert result.iloc[0] == 100 and result.iloc[1] == 100 and result.iloc[2] == 200


def test_nan_when_no_acting_gk_identity_anywhere():
    # home has no GK identity in ANY frame -> NaN for home actions
    result = acting_gk_from_frames(_actions(team_id=1), _one_frame(include_home_gk=False))
    assert pd.isna(result.iloc[0])


def test_nan_when_team_id_nan():
    actions = _actions(team_id=1)
    actions["team_id"] = pd.array([pd.NA], dtype="Int64")
    result = acting_gk_from_frames(actions, _one_frame())
    assert pd.isna(result.iloc[0])


# --------------------------------------------------------------------------------------
# Identity fallback -- keeper undetected at the linked (goal-kick) frame
# --------------------------------------------------------------------------------------
def test_identity_fallback_when_gk_undetected_at_linked_frame():
    # home GK 100 detected at t=5 but ABSENT at t=20 (broadcast miss); a home action at t=20 links to
    # the t=20 frame (no home GK row) -> per-frame link NaN -> identity fallback -> 100 (not NaN).
    rows = [
        _row(np.nan, np.nan, False, 50.0, frame_id=10, t=5.0, is_ball=True),
        _row(100, 1, True, 5.0, frame_id=10, t=5.0),
        _row(101, 1, False, 40.0, frame_id=10, t=5.0),
        _row(200, 2, True, 100.0, frame_id=10, t=5.0),
        # t=20 frame: NO home GK row (undetected)
        _row(np.nan, np.nan, False, 60.0, frame_id=20, t=20.0, is_ball=True),
        _row(101, 1, False, 42.0, frame_id=20, t=20.0),
        _row(200, 2, True, 100.0, frame_id=20, t=20.0),
    ]
    frames = pd.DataFrame(rows)
    result = acting_gk_from_frames(_actions(team_id=1, t=20.0), frames)
    assert result.iloc[0] == 100  # resolved by identity fallback, not NaN


# --------------------------------------------------------------------------------------
# GK-sub -- two keeper identities -> time-appropriate one
# --------------------------------------------------------------------------------------
def _sub_frames():
    # home starter GK 100 at t=5; home sub GK 150 at t=60. Neither detected at the action frames below,
    # forcing the identity fallback to pick nearest-in-time.
    return pd.DataFrame(
        [
            _row(np.nan, np.nan, False, 50.0, frame_id=10, t=5.0, is_ball=True),
            _row(100, 1, True, 5.0, frame_id=10, t=5.0),
            _row(200, 2, True, 100.0, frame_id=10, t=5.0),
            _row(np.nan, np.nan, False, 50.0, frame_id=90, t=60.0, is_ball=True),
            _row(150, 1, True, 5.0, frame_id=90, t=60.0),
            _row(200, 2, True, 100.0, frame_id=90, t=60.0),
            # bare action frames (no home GK detected) at t=10 and t=55
            _row(101, 1, False, 40.0, frame_id=15, t=10.0),
            _row(101, 1, False, 40.0, frame_id=85, t=55.0),
        ]
    )


def test_gk_sub_returns_time_appropriate_keeper():
    frames = _sub_frames()
    early = acting_gk_from_frames(_actions(team_id=1, t=10.0, aid=1), frames)
    late = acting_gk_from_frames(_actions(team_id=1, t=55.0, aid=1), frames)
    assert early.iloc[0] == 100  # nearest-in-time to t=10 is the starter (t=5)
    assert late.iloc[0] == 150  # nearest-in-time to t=55 is the sub (t=60)


def _two_period_sub_frames():
    # home keeper 100 in period 1 and 150 in period 2, each at t=5 and t=40 (times count from each period's
    # start); the action frame at period 2, t=40 shows keeper 150.
    return pd.DataFrame(
        [
            _row(100, 1, True, 5.0, frame_id=10, t=5.0, period=1),
            _row(100, 1, True, 5.0, frame_id=11, t=40.0, period=1),
            _row(150, 1, True, 5.0, frame_id=20, t=5.0, period=2),
            _row(150, 1, True, 5.0, frame_id=21, t=40.0, period=2),
            _row(101, 1, False, 40.0, frame_id=21, t=40.0, period=2),
        ]
    )


def _without(actions, column):
    value = actions[column].astype("float64")
    value.iloc[0] = np.nan
    return actions.assign(**{column: value})


def test_gk_sub_keeper_of_an_action_with_no_time_or_period_is_missing():
    """With two keeper identities, which keeper acted needs the action's time, and its period when the keepers'
    frames span two periods (times count from each period's start). With that value missing the keeper is
    missing, not the team's first keeper (line B, ADR-141). Fails when such an action gets a keeper. With one
    keeper, or with the keepers' frames in one period and only the period missing, the keeper needs neither
    value and stays."""
    within = _sub_frames()
    late = _actions(team_id=1, t=55.0)
    assert acting_gk_from_frames(late, within).iloc[0] == 150  # non-vacuity: the complete keeper is the sub
    assert pd.isna(acting_gk_from_frames(_without(late, "time_seconds"), within).iloc[0])
    assert acting_gk_from_frames(_without(late, "period_id"), within).iloc[0] == 150
    across = _two_period_sub_frames()
    second = _actions(team_id=1, t=40.0, period=2)
    assert acting_gk_from_frames(second, across).iloc[0] == 150  # non-vacuity
    assert pd.isna(acting_gk_from_frames(_without(second, "period_id"), across).iloc[0])
    assert pd.isna(acting_gk_from_frames(_without(second, "time_seconds"), across).iloc[0])
    assert acting_gk_from_frames(_without(_actions(team_id=1), "time_seconds"), _one_frame()).iloc[0] == 100


def test_gk_sub_between_periods_takes_the_keeper_of_the_actions_period():
    """Times count from each period's start, so the nearest keeper row in time is searched in the action's own
    period first. Fails when an action of period 2, with no keeper in its frame, gets the period-1 keeper because
    a period-1 row is as near in time. An action of period 1 at the same time keeps the period-1 keeper."""
    frames = pd.concat(
        [_two_period_sub_frames(), pd.DataFrame([_row(101, 1, False, 40.0, frame_id=22, t=10.0, period=2)])],
        ignore_index=True,
    )
    assert acting_gk_from_frames(_actions(team_id=1, t=10.0, period=2), frames).iloc[0] == 150
    assert acting_gk_from_frames(_actions(team_id=1, t=10.0, period=1), frames).iloc[0] == 100


# --------------------------------------------------------------------------------------
# dtype
# --------------------------------------------------------------------------------------
def test_dtype_object_provider():
    frames = _one_frame()
    frames["player_id"] = frames["player_id"].astype(object)
    result = acting_gk_from_frames(_actions(team_id=1), frames)
    assert result.iloc[0] == 100


# --------------------------------------------------------------------------------------
# Regression: factoring the shared body leaves defending byte-identical
# --------------------------------------------------------------------------------------
def test_defending_unchanged_after_factor():
    frames = _one_frame()
    assert defending_gk_from_frames(_actions(team_id=1), frames).iloc[0] == 200  # home acts -> away GK
    assert defending_gk_from_frames(_actions(team_id=2), frames).iloc[0] == 100  # away acts -> home GK


def _keeper_time_frames():
    """Keeper 100 at 9.9 and 10.0 s, keeper 150 at 99.9 and 100.0 s, and a frame at 120 s with no keeper of team 1
    (so the link does not resolve an action at 120 s and the nearest-in-time search runs). Team 2's keeper 200 is in
    each frame."""
    rows = []
    for fid, (pid, t) in enumerate([(100, 9.9), (100, 10.0), (150, 99.9), (150, 100.0)], start=1):
        rows += [_row(pid, 1, True, 5.0, frame_id=fid, t=t), _row(200, 2, True, 100.0, frame_id=fid, t=t)]
    rows += [_row(101, 1, False, 40.0, frame_id=5, t=120.0), _row(200, 2, True, 100.0, frame_id=5, t=120.0)]
    return pd.DataFrame(rows)


def test_a_keeper_row_with_no_time_takes_its_frames_time():
    """ADR-141: a keeper row with no time takes its frame's time from another row of the frame, so the nearest keeper
    in time stays 150. Fails when the untimed row of keeper 100 decides the search (``argmin`` returns the first NaN:
    100, with no mark)."""
    frames = _keeper_time_frames()
    assert acting_gk_from_frames(_actions(team_id=1, t=120.0), frames).iloc[0] == 150  # non-vacuity: all rows timed
    frames.loc[0, "time_seconds"] = np.nan  # keeper 100's row at 9.9 s; keeper 200's row of that frame holds 9.9 s
    assert acting_gk_from_frames(_actions(team_id=1, t=120.0), frames).iloc[0] == 150


def test_a_keeper_row_whose_frame_has_no_time_takes_no_part():
    """A frame whose rows all have no time has no place in the time order: its keeper row takes no part. With no
    keeper row of the team left with a time, the keeper is missing, not the first keeper of the team."""
    frames = _keeper_time_frames()
    frames.loc[frames["frame_id"].isin([3, 4]), "time_seconds"] = np.nan  # keeper 150's two frames
    assert acting_gk_from_frames(_actions(team_id=1, t=120.0), frames).iloc[0] == 100
    frames.loc[frames["frame_id"].isin([1, 2]), "time_seconds"] = np.nan  # and keeper 100's two frames
    assert pd.isna(acting_gk_from_frames(_actions(team_id=1, t=120.0), frames).iloc[0])


def test_an_action_with_no_period_has_a_keeper_only_when_each_period_gives_it():
    """ADR-141 line B: a keeper row with no period is in no known period, so it does not count as one period with
    the others. An action with no period gets a keeper only when each period value gives that keeper."""
    frames = _keeper_time_frames()
    frames.loc[frames["player_id"] == 150, "period_id"] = np.nan  # keeper 150's rows have no period
    assert acting_gk_from_frames(_actions(team_id=1, t=120.0), frames).iloc[0] == 100  # period 1: keeper 100 only
    assert acting_gk_from_frames(_actions(team_id=1, t=120.0, period=2), frames).iloc[0] == 150  # no keeper row in 2
    late, early = _actions(team_id=1, t=120.0), _actions(team_id=1, t=10.0)
    late["period_id"] = early["period_id"] = np.nan  # the actions have no period
    assert pd.isna(acting_gk_from_frames(late, frames).iloc[0])  # period 1 gives 100, period 2 gives 150
    assert acting_gk_from_frames(early, frames).iloc[0] == 100  # each period value gives 100


def test_an_action_with_no_period_has_the_keeper_that_two_known_periods_both_give():
    """Keeper frames in two known periods: an action with no period gets the keeper that each period value gives,
    and stays missing when two period values give two keepers."""
    frames = _keeper_time_frames()  # period 1: keeper 100 at 9.9 and 10.0 s, keeper 150 at 99.9 and 100.0 s
    period_2 = [
        _row(100, 1, True, 5.0, frame_id=6, t=10.0, period=2),
        _row(200, 2, True, 100.0, frame_id=6, t=10.0, period=2),
    ]
    frames = pd.concat([frames, pd.DataFrame(period_2)], ignore_index=True)  # period 2: keeper 100 only
    assert acting_gk_from_frames(_actions(team_id=1, t=120.0), frames).iloc[0] == 150  # non-vacuity: period 1
    assert acting_gk_from_frames(_actions(team_id=1, t=120.0, period=2), frames).iloc[0] == 100  # period 2
    late, early = _actions(team_id=1, t=120.0), _actions(team_id=1, t=10.0)
    late["period_id"] = early["period_id"] = np.nan  # the actions have no period
    assert acting_gk_from_frames(early, frames).iloc[0] == 100  # periods 1 and 2 (and a third) each give 100
    assert pd.isna(acting_gk_from_frames(late, frames).iloc[0])  # period 1 gives 150, period 2 gives 100
