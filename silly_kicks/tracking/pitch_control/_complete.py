"""When a pitch-control frame is complete: the one rule of the three backends (ADR-143 point 7).

A frame is complete when no player row that the method reads lacks a position, and, for a method that reads
velocity, no player row with a position lacks a velocity. A method that reads the ball also needs the ball row's
position when it has a ball row and the caller gave no ball position. An incomplete frame gets a surface of NaN
(:func:`as_missing`), never the uniform 0.5: that value stays only for a complete frame with no player row at all.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import missing_rows

from ._surface import PitchControlSurface


def frame_is_incomplete(
    frame: pd.DataFrame,
    *,
    reads_velocity: bool,
    reads_ball: bool,
    ball_position: tuple[float, float] | None,
) -> bool:
    """Whether ``frame`` (one frame's rows) holds a needed row with no position or no velocity.

    ``reads_velocity``: the method reads each player's ``vx`` / ``vy`` (a frame with no ``vx`` column is outside this
    rule: the dispatcher refuses it or the provider has zero velocity, ADR-063). ``reads_ball``: the method reads the
    ball, so a ball row with no position counts when ``ball_position`` is ``None``.
    """
    is_ball = _flag(frame["is_ball"]).to_numpy()
    players = frame[~is_ball]
    if missing_rows(players, "x", "y").any():
        return True
    if reads_velocity and "vx" in frame.columns and missing_rows(players, "vx", "vy").any():
        return True
    if reads_ball and ball_position is None:
        ball = frame[is_ball]
        if len(ball) and missing_rows(ball.iloc[:1], "x", "y").any():
            return True
    return False


def as_missing(surface: PitchControlSurface) -> PitchControlSurface:
    """``surface`` with NaN in every cell, and in every per-player cell when it is decomposed: the surface of an
    incomplete frame, so every value read from it is NaN. The grid, method, team and player ids stay."""
    per_player = surface.per_player_influence
    return dataclasses.replace(
        surface,
        surface=np.full(surface.surface.shape, np.nan),
        per_player_influence=None if per_player is None else np.full(per_player.shape, np.nan),
    )
