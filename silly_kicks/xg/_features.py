"""The xG features (the library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 5.2).

The geometric variant reads the event only: the shot location's distance to the attacked goal's centre, the angle
the goal mouth subtends, their product, and the header and free-kick flags. In the SPADL action-LTR frame the attacked
goal stands at ``x = field_length``, so the event location's offsets from its centre are the goal-relative
coordinates (ADR-028/051). The shot-context variant adds five features of the shot scene: the keeper's distance from
the goal line and from the ball-to-goal line, the open-goal fraction (the shared leaf ``silly_kicks._shot_geometry``),
the outfield defenders inside the shot cone, and the nearest outfield defender's distance (capped).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks._shot_geometry import open_goal_fraction
from silly_kicks.id_compat import canonical_id_series
from silly_kicks.xg._config import XGConfig

#: The geometric variant's features, in model order.
XG_GEOMETRIC_FEATURES = ("distance", "goal_angle", "distance_x_angle", "is_header", "is_free_kick")

#: The shot-context variant's features, in model order: the geometric ones, then the five of the shot scene.
XG_CONTEXT_FEATURES = (
    *XG_GEOMETRIC_FEATURES,
    "keeper_line_distance",
    "keeper_lane_distance",
    "open_goal_fraction",
    "defenders_in_cone",
    "nearest_defender_distance",
)

_SCENE_FEATURES = XG_CONTEXT_FEATURES[len(XG_GEOMETRIC_FEATURES) :]
_HEAD = spadlconfig.bodypart_id["head"]
_FREE_KICK = spadlconfig.actiontype_id["shot_freekick"]


def geometric_features(actions: pd.DataFrame, *, config: XGConfig | None = None) -> pd.DataFrame:
    """The geometric variant's features of every row of ``actions`` (SPADL, action-LTR), indexed like ``actions``.

    ``distance`` is the event location's distance to the attacked goal's centre; ``goal_angle`` is the angle the goal
    mouth subtends from it (0 on or behind the goal line, where the mouth has no view); ``distance_x_angle`` their
    product; ``is_header`` (body part ``head``) and ``is_free_kick`` (type ``shot_freekick``) are 0/1.

    Examples
    --------
    >>> import math
    >>> import pandas as pd
    >>> import silly_kicks.spadl.config as spadlconfig
    >>> shot = pd.DataFrame({"start_x": [94.0], "start_y": [34.0], "bodypart_id": [spadlconfig.bodypart_id["foot"]],
    ...                      "type_id": [spadlconfig.actiontype_id["shot"]]})
    >>> f = geometric_features(shot)
    >>> float(f["distance"].iloc[0]), round(float(f["goal_angle"].iloc[0]) - 2 * math.atan(3.66 / 11), 12)
    (11.0, 0.0)
    """
    cfg = config or XGConfig()
    dx = spadlconfig.field_length - actions["start_x"].to_numpy(dtype=np.float64)
    dy = spadlconfig.field_width / 2.0 - actions["start_y"].to_numpy(dtype=np.float64)
    distance = np.hypot(dx, dy)
    mouth = 2.0 * cfg.cone_half_width_m
    angle = np.arctan2(mouth * dx, dx * dx + dy * dy - cfg.cone_half_width_m**2)
    angle = np.where(angle < 0.0, angle + np.pi, angle)
    angle = np.where(dx <= 0.0, 0.0, angle)  # on or behind the goal line: no view of the mouth (NaN stays NaN)
    return pd.DataFrame(
        {
            "distance": distance,
            "goal_angle": angle,
            "distance_x_angle": distance * angle,
            "is_header": (actions["bodypart_id"].to_numpy() == _HEAD).astype(np.float64),
            "is_free_kick": (actions["type_id"].to_numpy() == _FREE_KICK).astype(np.float64),
        },
        index=actions.index,
    )


def _in_cone(points: np.ndarray, ball: tuple[float, float], half_width: float) -> np.ndarray:
    """Which goal-relative ``points`` lie inside the triangle from the ball to the two posts (edges included)."""
    centre = spadlconfig.field_width / 2.0
    corners = np.array([ball, (0.0, centre - half_width), (0.0, centre + half_width)])

    def side(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (p[:, 0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[:, 1] - b[1])

    s1, s2, s3 = (side(points, corners[i], corners[(i + 1) % 3]) for i in range(3))
    negative = (s1 < 0) | (s2 < 0) | (s3 < 0)
    positive = (s1 > 0) | (s2 > 0) | (s3 > 0)
    return ~(negative & positive)


def _scene_features(scene: pd.DataFrame, cfg: XGConfig) -> tuple[float, ...] | None:
    """The five scene features of one shot, or ``None`` when the scene is not usable."""
    role = scene["player_role"].to_numpy()
    xy = scene[["gr_x", "gr_y"]].to_numpy(dtype=np.float64)
    ball, keeper, defenders = xy[role == "ball"], xy[role == "keeper"], xy[role == "defender"]
    if len(ball) != 1 or len(keeper) != 1 or not np.isfinite(ball).all() or ball[0, 0] <= 0.0:
        return None  # no usable scene: no keeper, or the shot from on or behind the goal line
    bx, by = float(ball[0, 0]), float(ball[0, 1])
    kx = float(keeper[0, 0])
    goal = np.array([0.0, spadlconfig.field_width / 2.0])
    seg = goal - ball[0]
    t = float(np.clip(np.dot(keeper[0] - ball[0], seg) / np.dot(seg, seg), 0.0, 1.0))
    lane = float(np.hypot(*(keeper[0] - (ball[0] + t * seg))))
    open_goal = open_goal_fraction((bx, by), defenders)
    in_cone = float(np.count_nonzero(_in_cone(defenders, (bx, by), cfg.cone_half_width_m))) if len(defenders) else 0.0
    nearest = float(np.min(np.hypot(defenders[:, 0] - bx, defenders[:, 1] - by))) if len(defenders) else np.inf
    return kx, lane, open_goal, in_cone, min(nearest, cfg.nearest_defender_cap_m)


def context_features(actions: pd.DataFrame, scenes: pd.DataFrame, *, config: XGConfig | None = None) -> pd.DataFrame:
    """The shot-context variant's features of every row of ``actions``, indexed like ``actions``.

    The geometric features of :func:`geometric_features`, then the five scene features from ``scenes``
    (:data:`~silly_kicks.xg.SHOT_SCENE_COLUMNS`, matched by ``(game_id, action_id)``): ``keeper_line_distance`` and
    ``keeper_lane_distance`` read the scene's one keeper row; ``open_goal_fraction``, ``defenders_in_cone`` and
    ``nearest_defender_distance`` read the outfield ``defender`` rows only (the keeper is no occluder, as in xShot).
    The nearest-defender distance is capped at :attr:`XGConfig.nearest_defender_cap_m`, which a scene with no
    outfield defender takes. A row with no usable scene (none, no keeper, or a shot from on or behind the goal line)
    has NaN scene features.
    """
    cfg = config or XGConfig()
    out = geometric_features(actions, config=cfg)
    for name in _SCENE_FEATURES:
        out[name] = np.nan
    if scenes.empty or actions.empty:
        return out
    computed: dict[tuple[str, int], tuple[float, ...]] = {}
    keyed = scenes.assign(_g=canonical_id_series(scenes["game_id"]), _a=scenes["action_id"].astype("int64"))
    for (game, action), scene in keyed.groupby(["_g", "_a"], sort=False):
        values = _scene_features(scene, cfg)
        if values is not None:
            computed[(str(game), int(str(action)))] = values
    action_keys = zip(canonical_id_series(actions["game_id"]), actions["action_id"], strict=True)
    for row, (game, action) in zip(out.index, action_keys, strict=True):
        values = computed.get((str(game), int(action))) if pd.notna(action) else None
        if values is not None:
            out.loc[row, list(_SCENE_FEATURES)] = values
    return out
