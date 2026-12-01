"""Oracle reference (refit spec 5.8b, the pitch-control cache family): the per-frame player extraction of the Spearman
kernel and the cache key, as they stood before that change. Source: silly_kicks/tracking/pitch_control/_spearman.py
and _cache.py at main 6eee84ce (unchanged on this branch before the change), copied verbatim; only the names differ
and `_key` is a module-level function. Test-only: tests/oracles/test_pitch_control_cache_oracle.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.tracking.pitch_control._cache import _METHOD_TO_PARAMS_TYPE
from silly_kicks.tracking.pitch_control._params import Method, PitchControlParams


def extract_frame_players_reference(frame: pd.DataFrame):
    """Team-INDEPENDENT per-frame extraction: drop ball + NaN-position rows (in frame order), then
    return ``(pos, vel, is_gk, player_ids_arr, team_id_series)`` -- or ``None`` when no players survive.

    Team-independent so the batch kernel extracts each distinct frame ONCE and derives the per-request
    ``is_attacking`` from ``team_id_series``. The filter/order matches the historical inline code exactly.
    """
    players = frame[~frame["is_ball"].astype(bool)].copy()
    players = players.dropna(subset=["x", "y"])
    if players.empty:
        return None
    pos = players[["x", "y"]].to_numpy(dtype="float64")
    vel_cols = ["vx", "vy"] if "vx" in players.columns else []
    if vel_cols:
        vel = players[vel_cols].to_numpy(dtype="float64")
    else:
        vel = np.zeros_like(pos)
    vel = np.nan_to_num(vel, nan=0.0)
    is_gk = players["is_goalkeeper"].astype(bool).to_numpy()
    player_ids_arr = players["player_id"].to_numpy()
    return pos, vel, is_gk, player_ids_arr, players["team_id"]


def key_reference(
    frame: pd.DataFrame,
    attacking_team_id: int | str,
    method: Method,
    params: PitchControlParams | None,
    decompose: bool,
    ball_position: tuple[float, float] | None,
):
    """Build a hashable cache key, or None to bypass the cache.

    Returns None (compute uncached) when the method is unknown — so
    ``compute_pitch_control`` raises its own clear error — or when the frame
    does not resolve to a single ``(game_id, period_id, frame_id)``.
    """
    ptype = _METHOD_TO_PARAMS_TYPE.get(method)
    if ptype is None:
        return None  # invalid method -> bypass; let compute_pitch_control raise
    for col in ("game_id", "period_id", "frame_id"):
        if col not in frame.columns:
            return None
    gids = frame["game_id"].dropna().unique()
    pids = frame["period_id"].dropna().unique()
    fids = frame["frame_id"].dropna().unique()
    if len(gids) != 1 or len(pids) != 1 or len(fids) != 1:
        return None
    # Normalize None -> method default so a None caller and an explicit
    # default caller collide (compute_pitch_control treats them identically).
    params_norm = params if params is not None else ptype()
    try:
        hash(params_norm)
    except TypeError:
        return None
    return (
        gids[0],
        pids[0],
        int(fids[0]),
        attacking_team_id,
        method,
        params_norm,
        ball_position,
        bool(decompose),
    )
