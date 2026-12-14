"""A pitch-control frame with a needed row that has no position or no velocity gets a NaN surface (ADR-143 point 7),
on all three backends, the batch and the cache.

Each rule is tested from both sides: the incomplete frame is NaN, and the complete frame beside it keeps its value.
The uniform 0.5 stays only for a complete frame with no player row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.pitch_control import (
    PitchControlCache,
    compute_pitch_control,
    compute_pitch_control_batch,
)

_METHODS = ("spearman", "fernandez_bornn", "voronoi")
_PLAYERS = [
    (1, 1, True, 8.0, 34.0, 0.0, 0.0),
    (2, 1, False, 40.0, 30.0, 1.0, 0.5),
    (3, 2, True, 97.0, 34.0, 0.0, 0.0),
    (4, 2, False, 60.0, 40.0, -1.0, 0.0),
]


def _frame(fid: int, players, ball=(50.0, 34.0)) -> pd.DataFrame:
    rows: list[dict[str, object]] = [
        dict(
            game_id=1,
            period_id=1,
            frame_id=fid,
            is_ball=False,
            is_goalkeeper=g,
            team_id=t,
            player_id=pid,
            x=x,
            y=y,
            vx=vx,
            vy=vy,
        )
        for (pid, t, g, x, y, vx, vy) in players
    ]
    if ball is not None:
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                is_ball=True,
                is_goalkeeper=False,
                team_id=np.nan,
                player_id=np.nan,
                x=ball[0],
                y=ball[1],
                vx=0.0,
                vy=0.0,
            )
        )
    return pd.DataFrame(rows)


def _with(players, k: int, **change) -> list[tuple]:
    """``players`` with player ``k`` changed (fields x, y, vx, vy by name)."""
    names = ("pid", "t", "g", "x", "y", "vx", "vy")
    row: dict[str, object] = dict(zip(names, players[k], strict=True))
    row.update(change)
    return [*players[:k], tuple(row[n] for n in names), *players[k + 1 :]]


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("blank", [{"x": np.nan}, {"y": np.nan}, {"x": np.nan, "y": np.nan}])
def test_a_player_row_with_no_position_gives_a_nan_surface(method, blank):
    """Fails when a frame with a player row that has no position gets a surface from the other rows."""
    complete = compute_pitch_control(_frame(1, _PLAYERS), 1, method=method)
    incomplete = compute_pitch_control(_frame(2, _with(_PLAYERS, 3, **blank)), 1, method=method)
    assert np.isfinite(complete.surface).all()
    assert np.isnan(incomplete.surface).all()
    assert np.isnan(incomplete.at_point(52.5, 34.0))
    assert np.isnan(incomplete.control_in_region(52.5, 105.0, 0.0, 68.0))


@pytest.mark.parametrize("method", _METHODS)
def test_a_frame_with_no_player_row_keeps_the_uniform_half(method):
    """The uniform 0.5 stays for a complete frame with no player row (only the ball row), and never reaches a frame
    whose only player rows have no position."""
    no_players = compute_pitch_control(_frame(1, []), 1, method=method)
    assert (no_players.surface == 0.5).all()
    all_blank = [_with(_PLAYERS, k, x=np.nan)[k] for k in range(len(_PLAYERS))]
    assert np.isnan(compute_pitch_control(_frame(2, all_blank), 1, method=method).surface).all()


@pytest.mark.parametrize(
    ("method", "reads_velocity"), [("spearman", True), ("fernandez_bornn", True), ("voronoi", False)]
)
def test_a_positioned_player_with_no_velocity_voids_a_method_that_reads_velocity(method, reads_velocity):
    """Fails when a method that reads velocity scores a player with no velocity as velocity 0 (the old
    ``nan_to_num``); Voronoi reads no velocity, so its surface keeps its value."""
    surface = compute_pitch_control(_frame(1, _with(_PLAYERS, 1, vx=np.nan, vy=np.nan)), 1, method=method).surface
    assert bool(np.isnan(surface).all()) == reads_velocity
    assert bool(np.isfinite(surface).all()) != reads_velocity


@pytest.mark.parametrize(("method", "reads_ball"), [("spearman", True), ("fernandez_bornn", True), ("voronoi", False)])
def test_a_ball_row_with_no_position_voids_a_method_that_reads_the_ball(method, reads_ball):
    """A ball row with no position voids a method that reads the ball, unless the caller gives the ball position;
    Voronoi reads no ball. A frame with no ball row at all keeps its value (no ball is not a blank ball)."""
    blank_ball = _frame(1, _PLAYERS, ball=(np.nan, np.nan))
    assert bool(np.isnan(compute_pitch_control(blank_ball, 1, method=method).surface).all()) == reads_ball
    given = compute_pitch_control(blank_ball, 1, method=method, ball_position=(50.0, 34.0))
    assert np.isfinite(given.surface).all()
    assert np.isfinite(compute_pitch_control(_frame(2, _PLAYERS, ball=None), 1, method=method).surface).all()


@pytest.mark.parametrize(("method", "reads_ball"), [("spearman", True), ("fernandez_bornn", True), ("voronoi", False)])
def test_a_blank_ball_row_voids_a_ball_reading_method_on_a_frame_with_no_player_row(method, reads_ball):
    """The ball rule does not depend on the player rows: a method that reads the ball gives NaN for a blank ball row
    on a frame with no player row too, so the two ball-reading methods agree. With players, a NaN ball also reaches
    the fernandez_bornn surface through each player's radius; with no player row only the rule of ``_complete``
    makes it NaN. A known ball keeps the uniform half."""
    blank_ball = compute_pitch_control(_frame(1, [], ball=(np.nan, np.nan)), 1, method=method).surface
    assert bool(np.isnan(blank_ball).all()) == reads_ball
    assert bool(np.isfinite(blank_ball).all()) != reads_ball
    known_ball = compute_pitch_control(_frame(1, [], ball=(50.0, 34.0)), 1, method=method).surface
    assert np.array_equal(known_ball, np.full_like(known_ball, 0.5))


@pytest.mark.parametrize("method", _METHODS)
def test_a_decomposed_incomplete_frame_has_nan_per_player_values(method):
    """Every value read from an incomplete surface is NaN, the per-player values too; a complete frame keeps them."""
    complete = compute_pitch_control(_frame(1, _PLAYERS), 1, method=method, decompose=True)
    incomplete = compute_pitch_control(_frame(2, _with(_PLAYERS, 3, x=np.nan)), 1, method=method, decompose=True)
    assert complete.per_player_influence is not None and np.isfinite(complete.per_player_influence).all()
    assert incomplete.per_player_influence is not None and np.isnan(incomplete.per_player_influence).all()
    assert np.isnan(incomplete.player_share(2))


@pytest.mark.parametrize("method", _METHODS)
def test_the_batch_gives_nan_for_the_incomplete_frame_and_keeps_the_complete_one(method):
    """The batch (and the vectorised spearman core, ADR-105) makes only the incomplete frame NaN: the complete frame
    beside it equals its per-frame surface exactly."""
    frames = pd.concat(
        [_frame(1, _PLAYERS), _frame(2, _with(_PLAYERS, 2, y=np.nan)), _frame(3, _with(_PLAYERS, 0, vx=np.nan))],
        ignore_index=True,
    )
    requests = [((1, 1, fid), 1, False) for fid in (1, 2, 3)]
    got = compute_pitch_control_batch(frames, requests, method=method)
    ref = compute_pitch_control(frames[frames["frame_id"] == 1], 1, method=method)
    assert np.array_equal(got[0].surface, ref.surface)
    assert np.isnan(got[1].surface).all()
    assert bool(np.isnan(got[2].surface).all()) == (method != "voronoi")


def test_the_cache_stores_the_nan_surface_of_an_incomplete_frame():
    """``PitchControlCache`` gives the NaN surface like any other, and the complete frame keeps its value."""
    cache = PitchControlCache()
    incomplete = _frame(2, _with(_PLAYERS, 3, x=np.nan))
    assert np.isnan(cache.surface(incomplete, 1, method="spearman").surface).all()
    assert np.isfinite(cache.surface(_frame(1, _PLAYERS), 1, method="spearman").surface).all()
