"""What a shot shows before the ball leaves the foot: its place, and the players around it."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import time_range
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl import goal_mask, in_match_mask
from silly_kicks.tracking._kernels import _defenders_in_triangle_to_goal, _nearest_defender_distance
from silly_kicks.tracking._provider_visibility import seen_rows
from silly_kicks.tracking._xshot_occurrence import GOAL_WIDTH, _open_goal_fraction
from silly_kicks.tracking.utils import _resolve_action_frame_context
from silly_kicks.typed_ids import require_typed_ids

_PLACE = ("distance", "goal_angle", "distance_x_angle", "is_header", "is_free_kick", "after_set_piece")
_PLAYERS = (
    "keeper_line_distance",
    "keeper_lane_distance",
    "open_goal_fraction",
    "defenders_in_triangle",
    "nearest_defender_distance",
)

#: The features of each variant of the model, in the order of its weights.
XG_FEATURES: dict[str, tuple[str, ...]] = {"place": _PLACE, "players": (*_PLACE, *_PLAYERS)}

#: A shot at most this long after a corner or a crossed free kick of its team comes from a full penalty area.
SET_PIECE_SECONDS = 10.0
#: A defender who is farther away than this puts no pressure on the shot (metres).
FREE_SHOT_M = 30.0

_TYPE = spadlconfig.actiontype_id
#: The ids of the actions that are shots.
SHOTS = [_TYPE[name] for name in ("shot", "shot_freekick", "shot_penalty")]
_SET_PIECES = [_TYPE[name] for name in ("corner_crossed", "corner_short", "freekick_crossed")]
#: Wyscout has one mark for the head and the body.
_HEADERS = [spadlconfig.bodypart_id[name] for name in ("head", "head/other")]


def _mark(true, known) -> np.ndarray:
    """1 or 0, and NaN where the value behind the mark is not known."""
    return np.where(known, np.asarray(true, dtype=float), np.nan)


def xg_features(actions: pd.DataFrame, frames: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the features of each shot of ``actions``, on the index of its row.

    The place of the shot gives its distance to the centre of the goal, the angle between the posts, their product, and
    the marks header, direct free kick and "in the :data:`SET_PIECE_SECONDS` after a corner or a crossed free kick of
    the team". With ``frames``, the players at the time of the shot give five more: the distance of the keeper from the
    goal line and from the line between the ball and the centre of the goal, the share of the goal that no defender
    covers, the number of defenders between the ball and the two posts, and the distance of the nearest one.

    A shot with no body part has NaN in the mark that reads it, and so has a shot that the 10 seconds after a set piece
    hold at some seconds of an action with no time alone (ADR-141). A shot whose players are not known has NaN
    there: no frame, not one keeper with a place, a defender with no place, or a shot from the goal line. The
    estimated place of a defender counts as the place, and so does the one of the keeper where no camera saw them.
    ``xg_reads_estimate`` is true where the shot has other features without it, also for a penalty and for a shot
    whose keeper is not known. :func:`add_xg` marks neither.

    Args:
        actions: SPADL actions in the order of their ``action_id``. The set pieces are read from them, so give all
            actions of the match and not only its shots.
        frames: The tracking frames of the match, or the frames of its shots
            (:func:`silly_kicks.bridge.to_shot_frames`).

    Returns:
        A new DataFrame with the columns of ``XG_FEATURES["place"]`` or ``XG_FEATURES["players"]``, ``is_penalty`` and
        ``xg_reads_estimate``.

    Examples
    --------
    Collect the shots of some matches for a fit::

        rows = pd.concat([xg_features(actions, frames) for actions, frames in matches])
    """
    actions, frames = require_typed_ids("xg_features", actions, frames)
    own = [actions[key] for key in ("game_id", "period_id", "team_id")]
    first, last = (pd.Series(ends, index=actions.index) for ends in time_range(actions))
    is_kick = actions["type_id"].isin(_SET_PIECES)
    # the set piece before each action, at the shortest and at the longest time before it
    near, far = (
        (at - kick.where(is_kick).groupby(own, observed=True).ffill()).le(SET_PIECE_SECONDS)
        for at, kick in ((first, last), (last, first))
    )
    is_shot = actions["type_id"].isin(SHOTS)
    shots = actions[is_shot]
    x = spadlconfig.field_length - shots["start_x"].to_numpy(dtype=float)
    y = shots["start_y"].to_numpy(dtype=float) - spadlconfig.field_width / 2
    distance = np.hypot(x, y)
    angle = np.where(x > 0, np.arctan2(GOAL_WIDTH * x, distance**2 - (GOAL_WIDTH / 2) ** 2), 0 * distance)
    out = pd.DataFrame(
        {
            "distance": distance,
            "goal_angle": angle,
            "distance_x_angle": distance * angle,
            "is_header": _mark(shots["bodypart_id"].isin(_HEADERS), shots["bodypart_id"].notna()),
            "is_free_kick": shots["type_id"].eq(_TYPE["shot_freekick"]).astype(float),
            "after_set_piece": _mark(near, first.notna() & near.eq(far))[is_shot],
            "is_penalty": shots["type_id"].eq(_TYPE["shot_penalty"]),
            "xg_reads_estimate": pd.array([pd.NA] * len(shots), dtype="boolean"),
        },
        index=shots.index,
    )
    return out if frames is None or shots.empty else out.assign(**_players(shots, frames, x, y))


def _players(shots: pd.DataFrame, frames: pd.DataFrame, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """The features of the players. ``x`` and ``y`` are the place of each shot, from the centre of the goal."""
    context = _resolve_action_frame_context(shots, frames)
    rows = context.opposite_rows_per_action
    keeper, seen = _flag(rows["is_goalkeeper"]).to_numpy(), seen_rows(rows)

    def defence(which: np.ndarray) -> pd.DataFrame:
        part = dataclasses.replace(context, opposite_rows_per_action=rows[which])
        between = _defenders_in_triangle_to_goal(shots["start_x"], shots["start_y"], part)
        nearest = _nearest_defender_distance(shots["start_x"], shots["start_y"], part)
        open_goal = np.full(len(shots), np.nan)
        places = {i: r[["x", "y"]].to_numpy(dtype=float) for i, r in rows[which].groupby("action_row")}
        for i in np.flatnonzero(between.notna()):
            behind = places.get(i, np.empty((0, 2))) * [-1, 1] + [spadlconfig.field_length, 0]
            open_goal[i] = _open_goal_fraction((x[i], y[i] + spadlconfig.field_width / 2), behind)
        return pd.DataFrame(
            {
                "open_goal_fraction": open_goal,
                "defenders_in_triangle": between,
                "nearest_defender_distance": nearest.fillna(FREE_SHOT_M).clip(upper=FREE_SHOT_M).where(between.notna()),
            },
            index=shots.index,
        )

    every = defence(~keeper)
    counted = every["defenders_in_triangle"].notna()
    other = (every.fillna(-1).ne(defence(~keeper & seen).fillna(-1)).any(axis=1) & counted).astype("boolean")

    known = keeper & (seen | rows[["x", "y"]].notna().all(axis=1).to_numpy())
    one = rows[known].assign(estimated=~seen[known])
    one = one[one["estimated"].eq(one.groupby("action_row")["estimated"].transform("min"))]  # a seen keeper goes first
    one = one.drop_duplicates("action_row", keep=False).set_index("action_row").reindex(range(len(shots)))
    kx = spadlconfig.field_length - one["x"].to_numpy(dtype=float)
    ky = one["y"].to_numpy(dtype=float) - spadlconfig.field_width / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        along = np.clip((kx * x + ky * y) / (x**2 + y**2), 0, 1)
    return {
        "keeper_line_distance": kx,
        "keeper_lane_distance": np.hypot(kx - along * x, ky - along * y),
        **every,
        "xg_reads_estimate": (other | one["estimated"].eq(True).to_numpy()).where(counted | ~np.isnan(kx)),
    }


def prepare_xg_training_data(actions: pd.DataFrame, frames: pd.DataFrame | None) -> pd.DataFrame:
    """The features, the match and the goal of each shot of one match, without the penalty shoot-out.

    Examples
    --------
    The rows of one StatsBomb match::

        from silly_kicks.bridge import to_actions, to_shot_frames
        from silly_kicks.xg import prepare_xg_training_data

        rows = prepare_xg_training_data(to_actions(tables), to_shot_frames(tables))
    """
    actions = actions[in_match_mask(actions)].reset_index(drop=True)
    rows = xg_features(actions, frames).drop(columns="xg_reads_estimate")
    shots = actions.loc[rows.index]
    return rows.assign(game_id=shots["game_id"], goal=goal_mask(shots)).reset_index(drop=True)
