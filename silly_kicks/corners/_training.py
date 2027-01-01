"""The training rows of the corner models (TF-46 Arm 1): the places of the attacking players in each corner window."""

from __future__ import annotations

from typing import Literal, overload

import numpy as np
import pandas as pd

from silly_kicks._missing import missing_rows
from silly_kicks.spadl.config import field_length, field_width
from silly_kicks.tracking import detect_ball_contacts
from silly_kicks.typed_ids import require_typed_ids, to_typed_ids

from ._encode import _snapshots_by_game
from ._identify import identify_corners
from ._windows import add_corner_windows
from ._zones import RunZoneModel

_PLACE_COLUMNS = ("game_id", "corner_id", "player_id", "moment", "x", "y", "detected")


@overload
def prepare_corner_routine_training_data(
    actions: pd.DataFrame, frames: pd.DataFrame | None, *, provider: str, return_left_out: Literal[False] = ...
) -> pd.DataFrame: ...


@overload
def prepare_corner_routine_training_data(
    actions: pd.DataFrame, frames: pd.DataFrame | None, *, provider: str, return_left_out: Literal[True]
) -> tuple[pd.DataFrame, dict[str, int]]: ...


def prepare_corner_routine_training_data(
    actions: pd.DataFrame, frames: pd.DataFrame | None, *, provider: str, return_left_out: bool = False
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, int]]:
    """The place of each attacking player at the start (``init``) and at the end (``target``) of each direct corner of
    one match, in the canonical corner frame.

    A direct corner with no match, no period or no kick time gives no place. Nor does a SkillCorner corner whose kick
    only the estimated ball shows (``kick_time_source`` is ``"kick_estimated"``): how near such a kick is to the true
    one is not measured, and the shipped models do not learn from it. With ``return_left_out=True`` the result is
    ``(rows, left_out)``, and ``left_out["kick"]`` counts these corners. With no frames there is no row and no count.

    Examples
    --------
    Places of one match::

        from silly_kicks.corners import prepare_corner_routine_training_data

        rows = prepare_corner_routine_training_data(actions, frames, provider="skillcorner")
    """
    actions, frames = require_typed_ids("prepare_corner_routine_training_data", actions, frames)
    rows: list[dict] = []
    left_out = {"kick": 0}
    if frames is not None and not frames.empty:
        corners = identify_corners(actions, provider=provider)
        corners = corners[corners["corner_kind"] == "direct"]
        out = missing_rows(corners, "game_id", "period_id", "t_kick") | corners["kick_time_source"].eq("kick_estimated")
        left_out["kick"] = int(out.sum())
        rows = _places(corners[~out], frames)
    places = to_typed_ids(pd.DataFrame(rows, columns=list(_PLACE_COLUMNS)))
    return (places, left_out) if return_left_out else places


def _places(corners: pd.DataFrame, frames: pd.DataFrame) -> list[dict]:
    """One row per attacking player and moment of each corner that has a kick time."""
    if corners.empty:
        return []
    windowed = add_corner_windows(corners, frames, detect_ball_contacts(frames))
    rows: list[dict] = []
    snapshots_of = _snapshots_by_game(frames)
    for _, c in windowed.iterrows():
        period, team, side = int(c["period_id"]), c["attacking_team_id"], str(c["corner_side"])
        for moment in ("init", "target"):
            # the encoder's own snapshot path, so that a fit and the encoder read a corner the same way
            places = snapshots_of(c["game_id"]).canonical(period, team, side, float(c[f"t_{moment}"]))
            for _, p in places.iterrows() if places is not None else ():
                rows.append(
                    {
                        "game_id": c["game_id"],
                        "corner_id": int(c["corner_id"]),
                        "player_id": p["player_id"],
                        "moment": moment,
                        "x": float(p["x"]),
                        "y": float(p["y"]),
                        "detected": bool(p["detected"]),
                    }
                )
    return rows


def corner_places_and_runs(
    snapshots: pd.DataFrame, places: str = "all"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The places at the start and at the end, and the runs (a player with both places of one corner). ``places``:
    ``"detected"`` takes the detected places alone. StatsBomb gives the corner taker one coded place, 0.06 m from the
    flag. No camera saw it, and a zone there would be a point: a place within 0.1 m of the flag is left out too.

    Examples
    --------
    From the rows of ``prepare_corner_routine_training_data``::

        init, target, runs = corner_places_and_runs(rows)
    """
    snapshots = require_typed_ids("corner_places_and_runs", snapshots)
    if places not in ("all", "detected"):
        raise ValueError(f"places must be 'all' or 'detected', got {places!r}")
    rows = snapshots
    if places == "detected":
        from_flag = np.hypot(field_length - rows["x"], field_width - rows["y"])
        rows = rows[rows["detected"] & (from_flag > 0.1)]
    init, target = (rows[rows["moment"] == m].drop(columns=["moment", "detected"]) for m in ("init", "target"))
    return init, target, init.merge(target, on=["game_id", "corner_id", "player_id"], suffixes=("_i", "_t"))


def corner_term_matrix(runs: pd.DataFrame, zone_model: RunZoneModel) -> np.ndarray:
    """The per-corner term matrix: each corner's aligned players encoded through the fitted zone model.

    Examples
    --------
    From the runs of :func:`corner_places_and_runs` and a fitted ``RunZoneModel``::

        matrix = corner_term_matrix(runs, zone_model)
    """
    runs = require_typed_ids("corner_term_matrix", runs)
    # Occupancy default (no active_mask): only players whose target is in the danger+approach region
    # contribute to the term matrix -- stay-back/short players are excluded (spec section 6, 2026-10-18).
    rows = [
        zone_model.encode_runs(grp[["x_i", "y_i"]].to_numpy(dtype=float), grp[["x_t", "y_t"]].to_numpy(dtype=float))
        for _, grp in runs.groupby(["game_id", "corner_id"], sort=False)
    ]
    return np.vstack(rows) if rows else np.zeros((0, len(zone_model.run_column_names())))
