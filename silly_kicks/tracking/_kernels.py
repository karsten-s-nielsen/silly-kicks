"""Schema-agnostic compute kernels for tracking-aware action_context features.

Private module. Public per-schema wrappers live in
silly_kicks.tracking.features (standard SPADL) and
silly_kicks.atomic.tracking.features (atomic SPADL).

All kernels accept anchor_x / anchor_y as pd.Series (caller-supplied, allowing
per-schema column choice: standard's start_x/y, atomic's x/y, or end-anchors)
and an ActionFrameContext built once via _resolve_action_frame_context.

See spec docs/superpowers/specs/2026-04-30-action-context-pr1-design.md s 4.3
for the kernel pattern.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import by_number, missing_rows
from silly_kicks.id_compat import align_join_keys, ids_differ, ids_equal

from ._action_orientation import acting_team_attacks_rtl, reproject_to_action_ltr
from ._gk_resolve import GoalMap
from ._link_identity import LinkedFrameRows, iter_games, pointers_by_action_row, require_links_bound
from .feature_framework import ActionFrameContext

if TYPE_CHECKING:
    from .pressure import AndrienkoParams, BekkersParams, LinkParams

# Goal-mouth coordinates per spadl.config (105 x 68 m pitch, goal post-to-post 7.32 m centered on y=34)
_GOAL_X = 105.0
_GOAL_Y_CENTER = 34.0
_GOAL_LEFT_POST_Y = 30.34
_GOAL_RIGHT_POST_Y = 37.66


def _inscribed_disk(cx: float, cy: float, r: float, n: int = 20) -> np.ndarray:
    """An ``n``-gon INSCRIBED in the circle of radius ``r`` centred at ``(cx, cy)``.

    Its vertices lie ON the circle, so the polygon area ``0.5 n r^2 sin(2*pi/n)`` is strictly LESS
    than ``pi r^2``. Coverage of a radial region-of-interest therefore UNDER-reports, never
    over-reports -- the honesty invariant the observed-region seam exists to hold (a fabricated
    "fully observed" is exactly the failure it prevents).
    """
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta)])


def _write_rows(out: pd.Series, by_row: pd.Series) -> pd.Series:
    """``out`` (float64, one value per action row) with ``by_row``'s values written at its index (action rows)."""
    values = out.to_numpy(dtype="float64", copy=True)
    values[by_row.index.to_numpy(dtype=np.int64)] = by_row.to_numpy(dtype="float64")
    return pd.Series(values, index=out.index, dtype="float64")


def _write_positional(out: pd.Series, rows, anchor_finite: np.ndarray, value: float) -> None:
    """Write ``value`` to each of the ``rows`` positions of ``out`` whose OWN anchor is finite.

    The kernels key on ``action_row``, the position of the action in ``ctx.actions`` (spec 2026-11-08
    tracking-batch §4.9 W9.4). They never key on ``action_id``: it repeats across games, and it repeats in a VAEP
    gamestate matrix, where the shifted slots copy the boundary action (ADR-020).

    NaN-anchor rows stay NaN, per the ADR-003 contract: pressure is undefined when the anchor
    position is unknown, which is distinct from "linked but no defenders" 0.0.
    """
    keep = [int(pos) for pos in rows if anchor_finite[int(pos)]]
    if keep:
        out.iloc[keep] = value


def _void_incomplete_actions(out: pd.Series, rows: pd.DataFrame) -> pd.Series:
    """Set NaN for each action whose defending rows hold one with no position (ADR-143 point 7).

    The kernel contract of ``_pressure_bekkers``: any defender with a NaN position gives NaN. Each other kernel of the
    family takes it here, once, after it has written its value: ``min`` would skip the row (nearest defender), a NaN
    distance would count as outside the radius (zone density) or inside the triangle (a NaN sign test), and a NaN
    pressure term would read 0 (andrienko, link). An action with an unresolved direction has every geometry column
    nulled by the context, so it is NaN here too.
    """
    lost = missing_rows(rows, "x", "y")
    if lost.any():
        out.iloc[np.unique(rows["action_row"].to_numpy()[lost].astype(np.int64))] = np.nan
    return out


def _nearest_defender_distance(
    anchor_x: pd.Series,
    anchor_y: pd.Series,
    ctx: ActionFrameContext,
) -> pd.Series:
    """Per action: distance from (anchor_x, anchor_y) to nearest opposite-team frame row.

    Returns NaN for actions with no opposite rows in ctx (unlinked or no defenders).
    """
    n = len(ctx.actions)
    out = pd.Series(np.full(n, np.nan), index=ctx.actions.index, dtype="float64")

    if len(ctx.opposite_rows_per_action) == 0:
        return out

    a_xy = pd.DataFrame(
        {
            "action_row": np.arange(len(ctx.actions)),
            "anchor_x": anchor_x.to_numpy(),
            "anchor_y": anchor_y.to_numpy(),
        }
    )
    merged = ctx.opposite_rows_per_action.merge(a_xy, on="action_row", how="left")
    dx = merged["x"] - merged["anchor_x"]
    dy = merged["y"] - merged["anchor_y"]
    dist = np.sqrt(dx * dx + dy * dy)
    merged["_dist"] = dist
    min_per_action = merged.groupby("action_row")["_dist"].min()
    return _void_incomplete_actions(_write_rows(out, min_per_action), merged)


def _actor_speed_from_ctx(ctx: ActionFrameContext) -> pd.Series:
    """Per action: actor's speed from the linked frame row.

    NaN where action couldn't link, actor's player_id missing, or speed itself is NaN.
    """
    out = pd.Series(np.full(len(ctx.actions), np.nan), index=ctx.actions.index, dtype="float64")
    if len(ctx.actor_rows) == 0 or "speed" not in ctx.actor_rows.columns:
        return out
    for _, row in ctx.actor_rows.iterrows():
        speed = row["speed"]
        if pd.notna(speed):
            out.iloc[int(row["action_row"])] = float(speed)
    return out


def _receiver_zone_density(
    anchor_x: pd.Series,
    anchor_y: pd.Series,
    ctx: ActionFrameContext,
    *,
    radius: float,
) -> pd.Series:
    """Per action: count of opposite-team frame rows within radius of (anchor_x, anchor_y).

    Returns NaN for unlinked actions (no pointer); 0 for linked actions with no defenders
    in radius (genuine count-zero distinction).
    """
    out = pd.Series(np.full(len(ctx.actions), np.nan), index=ctx.actions.index, dtype="float64")

    out.iloc[np.flatnonzero(ctx.linked_rows)] = 0.0

    if len(ctx.opposite_rows_per_action) == 0:
        return out

    a_xy = pd.DataFrame(
        {
            "action_row": np.arange(len(ctx.actions)),
            "anchor_x": anchor_x.to_numpy(),
            "anchor_y": anchor_y.to_numpy(),
        }
    )
    merged = ctx.opposite_rows_per_action.merge(a_xy, on="action_row", how="left")
    dx = merged["x"] - merged["anchor_x"]
    dy = merged["y"] - merged["anchor_y"]
    dist = np.sqrt(dx * dx + dy * dy)
    in_radius = dist <= radius
    merged["_in"] = in_radius.astype("int64")
    counts = merged.groupby("action_row")["_in"].sum()
    return _void_incomplete_actions(_write_rows(out, counts), merged)


def _defenders_in_triangle_to_goal(
    anchor_x: pd.Series,
    anchor_y: pd.Series,
    ctx: ActionFrameContext,
) -> pd.Series:
    """Per action: count of opposite-team frame rows inside the triangle
    (anchor, left_goalpost, right_goalpost).

    NaN for unlinked actions; 0 for linked-but-no-defenders-in-triangle.
    Triangle vertices: (anchor_x, anchor_y), (105, 30.34), (105, 37.66).
    Vectorized point-in-triangle via sign-of-cross-product test.
    """
    out = pd.Series(np.full(len(ctx.actions), np.nan), index=ctx.actions.index, dtype="float64")

    out.iloc[np.flatnonzero(ctx.linked_rows)] = 0.0

    if len(ctx.opposite_rows_per_action) == 0:
        return out

    a_xy = pd.DataFrame(
        {
            "action_row": np.arange(len(ctx.actions)),
            "ax": anchor_x.to_numpy(),
            "ay": anchor_y.to_numpy(),
        }
    )
    merged = ctx.opposite_rows_per_action.merge(a_xy, on="action_row", how="left")

    ax = merged["ax"].to_numpy()
    ay = merged["ay"].to_numpy()
    bx = np.full_like(ax, _GOAL_X)
    by = np.full_like(ay, _GOAL_LEFT_POST_Y)
    cx = np.full_like(ax, _GOAL_X)
    cy = np.full_like(ay, _GOAL_RIGHT_POST_Y)
    px = merged["x"].to_numpy(dtype="float64")
    py = merged["y"].to_numpy(dtype="float64")

    def _sign(x1, y1, x2, y2, x3, y3):
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)

    d1 = _sign(px, py, ax, ay, bx, by)
    d2 = _sign(px, py, bx, by, cx, cy)
    d3 = _sign(px, py, cx, cy, ax, ay)
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    in_triangle = ~(has_neg & has_pos)

    merged["_in"] = in_triangle.astype("int64")
    counts = merged.groupby("action_row")["_in"].sum()
    return _void_incomplete_actions(_write_rows(out, counts), merged)


def _pre_shot_gk_position(
    anchor_x: pd.Series,
    anchor_y: pd.Series,
    ctx: ActionFrameContext,
    *,
    shot_type_ids: frozenset[int],
) -> pd.DataFrame:
    """Per shot action: defending GK's x/y at the linked frame + 2 derived distances.

    Returns
    -------
    pd.DataFrame
        Indexed identically to ctx.actions with 4 columns:
        - pre_shot_gk_x (float64)
        - pre_shot_gk_y (float64)
        - pre_shot_gk_distance_to_goal (float64) — Euclidean to goal-mouth center (105, 34)
        - pre_shot_gk_distance_to_shot (float64) — Euclidean to (anchor_x, anchor_y)

    All NaN for: non-shot rows; rows with no defending_gk_row in ctx
    (covers unlinked / pre-engagement / GK-absent-from-frame cases).

    Schema-agnostic per ADR-005 s 3 — caller supplies anchor columns and shot_type_ids.

    See NOTICE for full bibliographic citations (Anzer & Bauer 2021).
    """
    actions = ctx.actions
    out = pd.DataFrame(
        {
            "pre_shot_gk_x": np.full(len(actions), np.nan, dtype="float64"),
            "pre_shot_gk_y": np.full(len(actions), np.nan, dtype="float64"),
            "pre_shot_gk_distance_to_goal": np.full(len(actions), np.nan, dtype="float64"),
            "pre_shot_gk_distance_to_shot": np.full(len(actions), np.nan, dtype="float64"),
        },
        index=actions.index,
    )
    if "type_id" not in actions.columns:
        return out
    is_shot = actions["type_id"].isin(shot_type_ids).to_numpy()
    if not is_shot.any():
        return out

    # Left-join GK x/y on action_row; non-shot/pre-engagement/GK-absent rows have NaN gk x/y.
    if len(ctx.defending_gk_rows) > 0:
        gk = ctx.defending_gk_rows[["action_row", "x", "y"]].rename(columns={"x": "_gk_x", "y": "_gk_y"})
        gk = gk.drop_duplicates("action_row", keep="first")
        per_action = pd.DataFrame({"action_row": np.arange(len(actions))}).merge(gk, on="action_row", how="left")
    else:
        per_action = pd.DataFrame({"action_row": np.arange(len(actions))}).assign(_gk_x=np.nan, _gk_y=np.nan)
    per_action.index = actions.index

    shot_mask = pd.Series(is_shot, index=actions.index)
    gk_present_mask = per_action["_gk_x"].notna()
    valid = shot_mask & gk_present_mask

    if valid.any():
        gx = per_action.loc[valid, "_gk_x"].astype("float64")
        gy = per_action.loc[valid, "_gk_y"].astype("float64")
        ax = anchor_x.loc[valid].astype("float64")
        ay = anchor_y.loc[valid].astype("float64")

        out.loc[valid, "pre_shot_gk_x"] = gx
        out.loc[valid, "pre_shot_gk_y"] = gy
        out.loc[valid, "pre_shot_gk_distance_to_goal"] = np.sqrt((_GOAL_X - gx) ** 2 + (_GOAL_Y_CENTER - gy) ** 2)
        out.loc[valid, "pre_shot_gk_distance_to_shot"] = np.sqrt((ax - gx) ** 2 + (ay - gy) ** 2)
    return out


def _pre_shot_gk_angle(
    anchor_x: pd.Series,
    anchor_y: pd.Series,
    ctx: ActionFrameContext,
    *,
    shot_type_ids: frozenset[int],
) -> pd.DataFrame:
    """Per shot action: GK angle vs shot trajectory and goal-line normal.

    Returns
    -------
    pd.DataFrame
        Indexed identically to ctx.actions with 2 columns:
        - pre_shot_gk_angle_to_shot_trajectory (float64, radians, signed)
        - pre_shot_gk_angle_off_goal_line (float64, radians, signed)

    All NaN for non-shot rows or rows with no defending_gk_row in ctx.

    See NOTICE for full bibliographic citations (Anzer & Bauer 2021).
    """
    actions = ctx.actions
    out = pd.DataFrame(
        {
            "pre_shot_gk_angle_to_shot_trajectory": np.full(len(actions), np.nan, dtype="float64"),
            "pre_shot_gk_angle_off_goal_line": np.full(len(actions), np.nan, dtype="float64"),
        },
        index=actions.index,
    )
    if "type_id" not in actions.columns:
        return out
    is_shot = actions["type_id"].isin(shot_type_ids).to_numpy()
    if not is_shot.any():
        return out

    if len(ctx.defending_gk_rows) > 0:
        gk = ctx.defending_gk_rows[["action_row", "x", "y"]].rename(columns={"x": "_gk_x", "y": "_gk_y"})
        gk = gk.drop_duplicates("action_row", keep="first")
        per_action = pd.DataFrame({"action_row": np.arange(len(actions))}).merge(gk, on="action_row", how="left")
    else:
        per_action = pd.DataFrame({"action_row": np.arange(len(actions))}).assign(_gk_x=np.nan, _gk_y=np.nan)
    per_action.index = actions.index

    shot_mask = pd.Series(is_shot, index=actions.index)
    gk_present_mask = per_action["_gk_x"].notna()
    valid = shot_mask & gk_present_mask
    if not valid.any():
        return out

    gx = per_action.loc[valid, "_gk_x"].astype("float64").to_numpy()
    gy = per_action.loc[valid, "_gk_y"].astype("float64").to_numpy()
    ax = anchor_x.loc[valid].astype("float64").to_numpy()
    ay = anchor_y.loc[valid].astype("float64").to_numpy()

    v1x = _GOAL_X - ax
    v1y = _GOAL_Y_CENTER - ay
    v2x = gx - ax
    v2y = gy - ay
    cross = v1x * v2y - v1y * v2x
    dot = v1x * v2x + v1y * v2y
    out.loc[valid, "pre_shot_gk_angle_to_shot_trajectory"] = np.arctan2(cross, dot)

    out.loc[valid, "pre_shot_gk_angle_off_goal_line"] = np.arctan2(gy - _GOAL_Y_CENTER, _GOAL_X - gx)
    return out


# ---------------------------------------------------------------------------
# PR-S25 -- TF-2: pressure_on_actor multi-flavor kernels
# ---------------------------------------------------------------------------


def _pressure_andrienko(
    anchor_x: pd.Series,
    anchor_y: pd.Series,
    ctx: ActionFrameContext,
    *,
    params: AndrienkoParams,
    goal_x: float = _GOAL_X,
    goal_y: float = _GOAL_Y_CENTER,
) -> pd.Series:
    """Andrienko et al. 2017 directional-oval pressure (sum-of-pressers).

    Per defender:
        vec_to_threat = (goal - anchor) normalized
        vec_presser   = (defender - anchor) normalized
        cos_theta     = dot(vec_to_threat, vec_presser)
        z             = (1 + cos_theta) / 2
        L             = d_back + (d_front - d_back) * (z^3 + 0.3*z) / 1.3
        d             = ||defender - anchor||
        pr_i          = (1 - d/L)^q * 100   if d < L else 0.0

    Aggregation: sum across all opp-team defenders. NaN unlinked actions;
    0.0 for linked-but-no-defenders or all-defenders-outside-zone.

    See spec section 4.4, NOTICE (Andrienko et al. 2017).
    """
    out = pd.Series(np.full(len(ctx.actions), np.nan), index=ctx.actions.index, dtype="float64")

    # Track which actions have a finite anchor; NaN-anchor actions stay NaN
    # in output (per ADR-003 NaN-safe contract -- pressure is undefined when
    # anchor position is unknown, distinct from "linked but no defenders" 0.0).
    anchor_finite = np.isfinite(anchor_x.to_numpy()) & np.isfinite(anchor_y.to_numpy())

    _write_positional(out, np.flatnonzero(ctx.linked_rows), anchor_finite, 0.0)

    if len(ctx.opposite_rows_per_action) == 0:
        return out

    a_xy = pd.DataFrame(
        {
            "action_row": np.arange(len(ctx.actions)),
            "ax": anchor_x.to_numpy(),
            "ay": anchor_y.to_numpy(),
        }
    )
    merged = ctx.opposite_rows_per_action.merge(a_xy, on="action_row", how="left")

    ax = merged["ax"].to_numpy()
    ay = merged["ay"].to_numpy()
    px = merged["x"].to_numpy(dtype="float64")
    py = merged["y"].to_numpy(dtype="float64")

    threat_dx = goal_x - ax
    threat_dy = goal_y - ay
    threat_mag = np.sqrt(threat_dx**2 + threat_dy**2) + 1e-12
    threat_unit_x = threat_dx / threat_mag
    threat_unit_y = threat_dy / threat_mag

    presser_dx = px - ax
    presser_dy = py - ay
    d = np.sqrt(presser_dx**2 + presser_dy**2)
    presser_mag = d + 1e-12
    presser_unit_x = presser_dx / presser_mag
    presser_unit_y = presser_dy / presser_mag

    cos_theta = threat_unit_x * presser_unit_x + threat_unit_y * presser_unit_y
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    z = (1.0 + cos_theta) / 2.0
    # Andrienko Eq 1: L is the directional zone half-extent (paper's symbol).
    L = params.d_back + (params.d_front - params.d_back) * (z**3 + 0.3 * z) / 1.3  # noqa: N806

    in_zone = d < L
    pr_per_defender = np.where(in_zone, np.power(np.maximum(0.0, 1.0 - d / L), params.q) * 100.0, 0.0)

    merged["_pr"] = pr_per_defender
    sums = merged.groupby("action_row")["_pr"].sum()
    for row, pr_total in sums.items():
        _write_positional(out, (row,), anchor_finite, float(pr_total))
    return _void_incomplete_actions(out, merged)


def _pressure_link(
    anchor_x: pd.Series,
    anchor_y: pd.Series,
    ctx: ActionFrameContext,
    *,
    params: LinkParams,
    goal_x: float = _GOAL_X,
    goal_y: float = _GOAL_Y_CENTER,
) -> pd.Series:
    """Link, Lang & Seidenschwarz 2016 piecewise-zone saturating-aggregation.

    Per defender:
        d            = ||defender - anchor||
        cos_theta    = dot(unit(goal - anchor), unit(defender - anchor))
        alpha_deg    = degrees(arccos(clip(cos_theta, -1, 1)))   # in [0, 180]
        r_zo         = r_hoz if alpha_deg < angle_hoz_lz_deg
                      else r_lz if alpha_deg < angle_lz_hz_deg
                      else r_hz
        pr_i         = max(0, 1 - d/r_zo)   if d < r_zo else 0.0

    Aggregation:
        PR(x) = 1 - exp(-k3 * x)   where x = sum(pr_i)

    See spec section 4.4, NOTICE (Link et al. 2016).
    """
    out = pd.Series(np.full(len(ctx.actions), np.nan), index=ctx.actions.index, dtype="float64")
    anchor_finite = np.isfinite(anchor_x.to_numpy()) & np.isfinite(anchor_y.to_numpy())

    _write_positional(out, np.flatnonzero(ctx.linked_rows), anchor_finite, 0.0)

    if len(ctx.opposite_rows_per_action) == 0:
        return out

    a_xy = pd.DataFrame(
        {
            "action_row": np.arange(len(ctx.actions)),
            "ax": anchor_x.to_numpy(),
            "ay": anchor_y.to_numpy(),
        }
    )
    merged = ctx.opposite_rows_per_action.merge(a_xy, on="action_row", how="left")

    ax = merged["ax"].to_numpy()
    ay = merged["ay"].to_numpy()
    px = merged["x"].to_numpy(dtype="float64")
    py = merged["y"].to_numpy(dtype="float64")

    presser_dx = px - ax
    presser_dy = py - ay
    d = np.sqrt(presser_dx**2 + presser_dy**2)

    threat_dx = goal_x - ax
    threat_dy = goal_y - ay
    threat_mag = np.sqrt(threat_dx**2 + threat_dy**2) + 1e-12
    presser_mag = d + 1e-12
    cos_theta = (threat_dx * presser_dx + threat_dy * presser_dy) / (threat_mag * presser_mag)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    alpha_deg = np.degrees(np.arccos(cos_theta))

    r_zo = np.where(
        alpha_deg < params.angle_hoz_lz_deg,
        params.r_hoz,
        np.where(alpha_deg < params.angle_lz_hz_deg, params.r_lz, params.r_hz),
    )

    in_zone = d < r_zo
    pr_per_defender = np.where(in_zone, np.maximum(0.0, 1.0 - d / r_zo), 0.0)

    merged["_pr"] = pr_per_defender
    sums = merged.groupby("action_row")["_pr"].sum()
    for row, x_total in sums.items():
        agg = 1.0 - math.exp(-params.k3 * float(x_total))
        _write_positional(out, (row,), anchor_finite, agg)
    return _void_incomplete_actions(out, merged)


def _bekkers_tti(
    *,
    p1: np.ndarray,
    p2: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    reaction_time: float,
    max_object_speed: float,
) -> np.ndarray:
    """Bekkers/Spearman/Shaw/Pleuler time-to-intercept matrix.

    Re-implementation of UnravelSports/unravelsports
    unravel/soccer/models/utils.py:time_to_intercept (BSD-3-Clause).
    See NOTICE for full attribution.

    Parameters
    ----------
    p1 : (n, 2) ndarray
        Pressing-player positions.
    p2 : (m, 2) ndarray
        Target positions (attackers / ball).
    v1 : (n, 2) ndarray
        Pressing-player velocities.
    v2 : (m, 2) ndarray
        Target velocities.
    reaction_time : float
        Pressing-player reaction time before accelerating (s).
    max_object_speed : float
        Pressing-player maximum running speed (m/s).

    Returns
    -------
    (m, n) ndarray
        TTI matrix; element [i, j] = time for pressing-player j to intercept
        target i.
    """
    u = v1
    d2 = p2 + v2
    v = d2[:, None, :] - p1[None, :, :]

    u_mag = np.linalg.norm(u, axis=-1)
    v_mag = np.linalg.norm(v, axis=-1)
    dot = np.sum(u * v, axis=-1)

    eps = 1e-10
    angle = np.arccos(np.clip(dot / (u_mag * v_mag + eps), -1.0, 1.0))

    r_reaction = p1 + v1 * reaction_time
    d = d2[:, None, :] - r_reaction[None, :, :]

    t = u_mag * angle / np.pi + reaction_time + np.linalg.norm(d, axis=-1) / max_object_speed
    return t


def _bekkers_p_intercept(
    *,
    tti: np.ndarray,
    sigma: float,
    time_threshold: float,
) -> np.ndarray:
    """Logistic transform of TTI to per-pair intercept probability.

    Re-implementation of unravel/soccer/models/utils.py:probability_to_intercept
    (BSD-3-Clause). See NOTICE.
    """
    exponent = -math.pi / math.sqrt(3.0) / sigma * (time_threshold - tti)
    exponent = np.clip(exponent, -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(exponent))


def _pressure_bekkers(
    anchor_x: pd.Series,
    anchor_y: pd.Series,
    ctx: ActionFrameContext,
    *,
    params: BekkersParams,
    ball_xy_v_per_action: pd.DataFrame,
) -> pd.Series:
    """Bekkers 2025 Pressing Intensity probabilistic model.

    Per defender: TTI -> p via logistic. Optional ball-carrier-max
    (max of p_to_player and p_to_ball per defender). Aggregation:
    1 - prod(1 - p_i_final).

    See spec section 4.4, NOTICE (Bekkers 2025; BSD-3-Clause UnravelSports).
    """
    out = pd.Series(np.full(len(ctx.actions), np.nan), index=ctx.actions.index, dtype="float64")
    anchor_finite = np.isfinite(anchor_x.to_numpy()) & np.isfinite(anchor_y.to_numpy())

    _write_positional(out, np.flatnonzero(ctx.linked_rows), anchor_finite, 0.0)

    if len(ctx.opposite_rows_per_action) == 0:
        return out

    # Build per-action arrays: actor pos+v, ball pos+v (if used), defenders pos+v+speed.
    # ctx.actor_rows can have duplicate action_row rows in real-data slim slices when
    # the linked frame happens to contain multiple rows tagged with the actor's
    # player_id (rare but observed). Collapse to first per action.
    actor_per_action = ctx.actor_rows.drop_duplicates(subset=["action_row"], keep="first").set_index("action_row")[
        ["x", "y", "vx", "vy"]
    ]

    if params.use_ball_carrier_max:
        # Mirror the actor_per_action dedup above: a duplicated frame record (e.g. Gradient Sports
        # ships some (period, frame) records up to 16x) yields >1 ball row for one action_row, so
        # ball_per_action_indexed.loc[row] would return a DataFrame and ball_pos would become 3-D,
        # crashing _bekkers_tti with a broadcast error. Collapse to first per action.
        ball_per_action_indexed = (
            ball_xy_v_per_action.drop_duplicates(subset=["action_row"], keep="first").set_index("action_row")
            if len(ball_xy_v_per_action)
            else pd.DataFrame()
        )

    grouped = ctx.opposite_rows_per_action.groupby("action_row")
    for row_key, defender_group in grouped:
        row = int(row_key)  # type: ignore[arg-type]  # groupby key typed Scalar (pandas-stubs); action_row is int
        if not anchor_finite[row]:
            # NaN anchor -> output stays NaN (set at init); don't compute.
            continue
        if row not in actor_per_action.index:
            continue
        actor_row = actor_per_action.loc[row]
        actor_pos = np.array([[actor_row["x"], actor_row["y"]]], dtype="float64")
        actor_vel = np.array([[actor_row["vx"], actor_row["vy"]]], dtype="float64")
        if pd.isna(actor_pos).any() or pd.isna(actor_vel).any():
            _write_positional(out, (row,), anchor_finite, float("nan"))
            continue

        defender_pos = defender_group[["x", "y"]].to_numpy(dtype="float64")
        defender_vel = defender_group[["vx", "vy"]].to_numpy(dtype="float64")
        defender_speed = defender_group["speed"].to_numpy(dtype="float64")

        if np.isnan(defender_pos).any() or np.isnan(defender_vel).any() or np.isnan(defender_speed).any():
            # a missing speed would read "not pressing" below (`NaN < threshold` is False keeps p; ADR-143 point 7)
            _write_positional(out, (row,), anchor_finite, float("nan"))
            continue

        tti_to_actor = _bekkers_tti(
            p1=defender_pos,
            p2=actor_pos,
            v1=defender_vel,
            v2=actor_vel,
            reaction_time=params.reaction_time,
            max_object_speed=params.max_player_speed,
        )
        p_to_actor = _bekkers_p_intercept(
            tti=tti_to_actor,
            sigma=params.sigma,
            time_threshold=params.time_threshold,
        )[0, :]  # shape (n_defenders,)

        p_per_defender = p_to_actor.copy()

        # ball-carrier-max (Bekkers 2025 section 2.4): per defender, take
        # max(p_to_actor, p_to_ball) when this action's linked frame has a finite ball
        # position. When the linked frame has NO ball row, fall back PER ACTION to the
        # Bekkers base model (pressure-on-player only) -- a documented variant (3.30.0).
        # A ball row that is PRESENT with no position or no velocity is a missing value,
        # not an absent ball: the action is NaN (ADR-143 point 7),
        # never the base model, which would answer a different question with no mark.
        if params.use_ball_carrier_max and row in ball_per_action_indexed.index:
            ball_row = ball_per_action_indexed.loc[row]
            ball_pos = np.array([[ball_row["x"], ball_row["y"]]], dtype="float64")
            ball_vel = np.array([[ball_row["vx"], ball_row["vy"]]], dtype="float64")
            if np.isnan(ball_pos).any() or np.isnan(ball_vel).any():
                _write_positional(out, (row,), anchor_finite, float("nan"))
                continue
            tti_to_ball = _bekkers_tti(
                p1=defender_pos,
                p2=ball_pos,
                v1=defender_vel,
                v2=ball_vel,
                reaction_time=params.reaction_time,
                max_object_speed=params.max_player_speed,
            )
            p_to_ball = _bekkers_p_intercept(
                tti=tti_to_ball,
                sigma=params.sigma,
                time_threshold=params.time_threshold,
            )[0, :]
            p_per_defender = np.maximum(p_to_actor, p_to_ball)
        # else: no ball row for this action (or use_ball_carrier_max=False) ->
        # keep p_per_defender = p_to_actor (base model).

        # Active-pressing filter: defenders below speed_threshold contribute 0
        below_thresh = defender_speed < params.speed_threshold
        p_per_defender = np.where(below_thresh, 0.0, p_per_defender)

        # Aggregation: 1 - prod(1 - p)
        agg = 1.0 - float(np.prod(1.0 - p_per_defender))
        _write_positional(out, (row,), anchor_finite, agg)

    return out


# ---------------------------------------------------------------------------
# PR-S25 -- TF-3: actor_*_pre_window kernel
# ---------------------------------------------------------------------------


def _actor_pre_window_kernel(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    pre_seconds: float,
) -> pd.DataFrame:
    """TF-3 shared kernel: emits both arc-length and displacement, indexed identically to ``actions``.

    The pre-window is a TIME window of frames, not a pointer join, so it runs once per game
    (``iter_games``; spec 2026-11-08 tracking-batch section 4.9 W9.4): a window never reads another
    game's frames, and an ``action_id`` that two games share cannot cross over.
    """
    out = pd.DataFrame(
        {
            "actor_arc_length_pre_window": np.full(len(actions), np.nan, dtype="float64"),
            "actor_displacement_pre_window": np.full(len(actions), np.nan, dtype="float64"),
        },
        index=actions.index,
    )
    if len(actions) == 0 or len(frames) == 0:
        return out
    for rows, game_actions, game_frames in iter_games(actions, frames):
        game_out = _actor_pre_window_one_game(game_actions, game_frames, pre_seconds=pre_seconds)
        out.iloc[rows] = game_out.to_numpy()
    return out


def _actor_pre_window_one_game(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    pre_seconds: float,
) -> pd.DataFrame:
    """The pre-window kernel for the actions and frames of ONE game.

    REQUIREMENT per spec section 3.3: sort frames by (action_id, time_seconds ASC)
    inside each (action, actor_player_id) group BEFORE computing segments or
    selecting first/last.

    A sample with no position is a missing value, never bridged (ADR-143 point 7):
    the arc sums each step, so one blank sample makes it NaN; the displacement reads the first and last sample only,
    so it is NaN when one of them is blank and a middle blank keeps it.

    Returns DataFrame with columns:
        - actor_arc_length_pre_window (float64, m)
        - actor_displacement_pre_window (float64, m)
    indexed identically to ``actions``.
    """
    from .utils import slice_around_event

    out = pd.DataFrame(
        {
            "actor_arc_length_pre_window": np.full(len(actions), np.nan, dtype="float64"),
            "actor_displacement_pre_window": np.full(len(actions), np.nan, dtype="float64"),
        },
        index=actions.index,
    )

    if len(actions) == 0 or len(frames) == 0:
        return out

    sliced = slice_around_event(actions, frames, pre_seconds=pre_seconds, post_seconds=0.0)
    if len(sliced) == 0:
        return out

    # Cast is_ball to bool explicitly: slim-parquet providers store it as object
    # dtype where Python `~` yields -1 / -2 ints rather than logical negation.
    sliced = sliced[~_flag(sliced["is_ball"])].copy()
    actor_id_per_action = actions[["action_id", "player_id"]].rename(columns={"player_id": "actor_player_id"})
    sliced = sliced.merge(actor_id_per_action, on="action_id", how="left")
    sliced = sliced[ids_equal(sliced["player_id"], sliced["actor_player_id"]).to_numpy()].copy()
    if len(sliced) == 0:
        return out

    # Sort by (action_id, time_seconds ASC) per kernel requirement. Rows with no position stay (the pre-window is a
    # track).
    samples = sliced.sort_values(["action_id", "time_seconds"], kind="mergesort", key=by_number)

    action_to_idx = pd.Series(actions.index.values, index=actions["action_id"].values)
    grouped = samples.groupby("action_id", sort=False)
    for aid, group in grouped:
        if len(group) < 2:
            continue
        xs = group["x"].to_numpy(dtype="float64")
        ys = group["y"].to_numpy(dtype="float64")
        blank = np.isnan(xs) | np.isnan(ys)
        dx = np.diff(xs)
        dy = np.diff(ys)
        arc = float("nan") if blank.any() else float(np.sqrt(dx * dx + dy * dy).sum())
        disp = float("nan") if blank[0] or blank[-1] else float(math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
        if aid in action_to_idx.index:
            row_idx = action_to_idx.loc[aid]
            out.loc[row_idx, "actor_arc_length_pre_window"] = arc
            out.loc[row_idx, "actor_displacement_pre_window"] = disp
    return out


def _defensive_line_at_actions(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    goal_map: GoalMap,
    n: int | Literal["adaptive"] = 4,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """All 6 defensive-line columns for the defending team at each action's linked frame.

    Calls compute_defensive_line ONCE on the full frames DataFrame, then
    joins on (game_id, period_id, frame_id, opposing_team_id) per action. Each action's pointer is found by
    its action ROW (``pointers_by_action_row``, spec 2026-11-08 W9.4), never by ``action_id``: one
    ``action_id`` names one action only inside a game.

    Returns DataFrame aligned with actions.index.
    """
    from ._defensive_line import compute_defensive_line
    from .utils import link_actions_to_frames

    feature_cols = [
        "defensive_line_x",
        "back_line_high_x",
        "compactness_x",
        "lateral_width",
        "max_lateral_gap",
        "back_n_count",
    ]
    n_actions = len(actions)
    empty = pd.DataFrame(
        {col: np.full(n_actions, np.nan) for col in feature_cols},
        index=actions.index,
    )
    empty["back_n_count"] = pd.array([pd.NA] * n_actions, dtype="Int64")

    if n_actions == 0 or len(frames) == 0:
        return empty

    # Compute defensive line for all frames (ONCE)
    dl = compute_defensive_line(frames, goal_map=goal_map, n=n)
    if dl.empty:
        return empty

    # Link actions to frames. Each action row takes its OWN pointer, by position (spec W9.4): a re-attach on
    # action_id read the other game's frame on a two-game input (the W9.6 real-data run, 2026-11-12).
    if links is not None:
        pointers = links
    else:
        pointers, _report = link_actions_to_frames(actions, frames)
    # an unlinked action has an Int64 <NA> frame id: na_value keeps the declared pandas floor (2.1 raises without it)
    frame_ids = pointers_by_action_row(actions, pointers)["frame_id"].to_numpy(dtype="float64", na_value=np.nan)
    linked = actions[["team_id", "period_id", "game_id"]].reset_index(drop=True)  # the caller's id dtypes
    linked.insert(0, "_row_idx", np.arange(n_actions))
    linked["frame_id"] = frame_ids
    linked = linked[~np.isnan(frame_ids)].reset_index(drop=True)
    if linked.empty:
        return empty
    linked["frame_id_int"] = linked["frame_id"].astype("int64")

    # Align id-valued join keys (incl. the differently-named frame_id_int<->frame_id pair) so a
    # string-id caller does not raise on the merge (ADR-019; replaces the ad-hoc astype(str)).
    linked, dl = align_join_keys(linked, dl, ["game_id", "period_id", ("frame_id_int", "frame_id")])

    # Join with defensive-line data: match on (period_id, frame_id) then filter to opposing team
    merged = linked.merge(
        dl,
        left_on=["game_id", "period_id", "frame_id_int"],
        right_on=["game_id", "period_id", "frame_id"],
        how="left",
        suffixes=("_action", "_dl"),
    )
    # Keep only rows where dl team != action team (opposing team's line)
    opposing = merged[ids_differ(merged["team_id_dl"], merged["team_id_action"])]

    # One result per _row_idx (positional, always unique)
    opposing = opposing.drop_duplicates("_row_idx", keep="first")

    # Map back to actions index by position
    out = empty.copy()
    for _, row in opposing.iterrows():
        pos = int(row["_row_idx"])
        idx = actions.index[pos]
        for col in feature_cols:
            out.at[idx, col] = row[col]

    out["back_n_count"] = out["back_n_count"].astype("Int64")

    # ADR-028: re-project the two x-positions into each action's LTR frame.
    # compactness_x / lateral_width / max_lateral_gap / back_n_count are spans/counts
    # (flip-invariant) and are left unchanged.
    #
    # PER-COLUMN on an unresolved direction (4.80.0), and the split is the SAME one the comment
    # above already draws: the two ABSOLUTE x-positions cannot be placed without a convention and
    # go NaN; the spans and the count are invariant under the flip and are emitted as measured.
    # `reflect_columns` takes a plain bool mask -- it cannot represent the third state -- so the
    # unresolved rows are nulled here rather than pushed into the reflection seam.
    flip = acting_team_attacks_rtl(actions, frames)
    unresolved = flip.isna().to_numpy()
    out = reproject_to_action_ltr(out, flip.fillna(False), x_cols=["defensive_line_x", "back_line_high_x"], y_cols=[])
    if unresolved.any():
        out.loc[unresolved, ["defensive_line_x", "back_line_high_x"]] = np.nan
    return out


def resolve_frame_ids_by_position(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    links: pd.DataFrame | None = None,
) -> np.ndarray:
    """Float64 array (len == len(actions)): linked frame_id per action ROW, NaN if
    unlinked. Robust to NON-UNIQUE action_id (VAEP shifted gamestate slots repeat the
    boundary action) and to more than one game.

    Each pointer finds its action through ``action_row`` (``pointers_by_action_row``; spec
    2026-11-08 tracking-batch section 4.9 W9.4), for caller ``links`` and for the internal link
    alike. ``links`` must be built from exactly this ``actions`` frame, in this row order.
    """
    require_links_bound(actions, links)  # W9.5: caller links bind to `actions`
    from .utils import link_actions_to_frames

    if len(actions) == 0:
        return np.full(0, np.nan)
    pointers = links if links is not None else link_actions_to_frames(actions, frames)[0]
    # an unlinked action has an Int64 <NA> frame id: na_value keeps the declared pandas floor (2.1 raises without it)
    return pointers_by_action_row(actions, pointers)["frame_id"].to_numpy(dtype="float64", na_value=np.nan)


def _structural_pass_at_actions(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    params=None,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """structural_lbs / structural_sgm / structural_sdi for each pass/cross action at
    its linked frame. Returns a DataFrame aligned with actions.index (3 columns).

    Shared by add_structural_pass and structural_pass_xfns (DRY + 3x-not-9x budget).
    Non-pass/cross rows and unlinked/degenerate rows -> NaN. Robust to non-unique
    action_id in shifted VAEP gamestate slots (frame_id resolved by position).
    """
    from ._structural_pass import StructuralPassParams, compute_structural_pass_metrics

    if params is None:
        params = StructuralPassParams()

    n = len(actions)
    out = pd.DataFrame(
        {
            "structural_lbs": np.full(n, np.nan),
            "structural_sgm": np.full(n, np.nan),
            "structural_sdi": np.full(n, np.nan),
        },
        index=actions.index,
    )
    if n == 0 or len(frames) == 0:
        return out

    fid_by_pos = resolve_frame_ids_by_position(actions, frames, links=links)

    col_lbs = np.full(n, np.nan)
    col_sgm = np.full(n, np.nan)
    col_sdi = np.full(n, np.nan)
    # Direction per ACTION, resolved ONCE at this edge from the single orientation authority
    # (ADR-028/041). `compute_structural_pass_metrics` serves ONE team, so it receives the
    # resolved bool rather than a GoalMap (the ADR-051 D3 rule).
    # Kept as the NULLABLE boolean it is: pd.NA marks an action whose direction the frames do
    # not resolve, and the loop leaves that action's three columns NaN rather than guessing.
    _sp_flip = acting_team_attacks_rtl(actions, frames).to_numpy(dtype=object)  # by action ROW (W9.4)
    frame_rows = LinkedFrameRows(actions, frames)  # the frame of the action's own game and period

    for j, (_idx, row) in enumerate(actions.iterrows()):
        if row.get("type_id") not in (0, 1):  # 0=pass, 1=cross (SPADL type ids)
            continue
        tid = row["team_id"]
        if pd.isna(tid) or np.isnan(fid_by_pos[j]):
            continue
        frame_data = frame_rows.get(j, int(fid_by_pos[j]))
        if frame_data.empty:
            continue

        _flip = _sp_flip[j]
        if pd.isna(_flip):
            # Unresolved direction -> leave lbs/sgm/sdi NaN for this action. LBS is only clean
            # in attack-positive coords, so a guessed direction does not degrade the number, it
            # inverts the inequality that defines it.
            continue

        m = compute_structural_pass_metrics(
            frame_data,
            attacking_team_id=tid,
            attacks_rtl=bool(_flip),
            passer_xy=(float(row["start_x"]), float(row["start_y"])),
            receiver_xy=(float(row["end_x"]), float(row["end_y"])),
            params=params,
        )
        col_lbs[j] = m["structural_lbs"]
        col_sgm[j] = m["structural_sgm"]
        col_sdi[j] = m["structural_sdi"]

    out["structural_lbs"] = col_lbs
    out["structural_sgm"] = col_sgm
    out["structural_sdi"] = col_sdi
    return out


def _packing_at_actions(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    goal_map: GoalMap,
    params=None,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """packing_made / packing_net / packing_goal_threat / line_x for each in-domain
    action (type in params.action_types AND result success) at its linked frame.

    GEOMETRY-ONLY (TF-49 review major 7): the event-side assembly (receiver /
    secured / require_secured) lives in add_packing -- packing_xfns calls this
    kernel on shifted gamestate slots where next-row relationships are
    meaningless. Degenerate DRIBBLES (start == end, placeholder-indistinguishable,
    spec s5.6) -> NaN row; degenerate pass-class -> honest geometric 0. Off-domain
    / failed / NaN-team / non-finite-coords / unlinked rows -> NaN. Aligned to
    actions.index; robust to non-unique action_id (positional frame resolution).
    """
    import silly_kicks.spadl.config as spadlconfig

    from ._packing import PackingParams, compute_packing_metrics

    if params is None:
        params = PackingParams()

    n = len(actions)
    out = pd.DataFrame(
        {
            "packing_made": np.full(n, np.nan),
            "packing_net": np.full(n, np.nan),
            "packing_goal_threat": np.full(n, np.nan),
            "line_x": np.full(n, np.nan),
        },
        index=actions.index,
    )
    if n == 0 or len(frames) == 0:
        return out

    domain_type_ids = frozenset(spadlconfig.actiontype_id[name] for name in params.action_types)
    success_id = spadlconfig.result_id["success"]
    dribble_id = spadlconfig.actiontype_id["dribble"]

    fid_by_pos = resolve_frame_ids_by_position(actions, frames, links=links)

    col_made = np.full(n, np.nan)
    col_net = np.full(n, np.nan)
    col_gt = np.full(n, np.nan)
    col_line = np.full(n, np.nan)
    frame_rows = LinkedFrameRows(actions, frames)  # the frame of the action's own game and period (W9.4)

    for j, (_idx, row) in enumerate(actions.iterrows()):
        type_id = row.get("type_id")
        if type_id not in domain_type_ids or row.get("result_id") != success_id:
            continue
        tid = row["team_id"]
        if pd.isna(tid) or np.isnan(fid_by_pos[j]):
            continue
        sx, sy = float(row["start_x"]), float(row["start_y"])
        ex, ey = float(row["end_x"]), float(row["end_y"])
        if type_id == dribble_id and sx == ex and sy == ey:
            continue  # placeholder end (pre-PR-S116 corpora; period-last carries) -> unattested
        frame_data = frame_rows.get(j, int(fid_by_pos[j]))
        if frame_data.empty:
            continue

        m = compute_packing_metrics(
            frame_data,
            attacking_team_id=tid,
            goal_map=goal_map,
            passer_xy=(sx, sy),
            receiver_xy=(ex, ey),
            params=params,
        )
        col_made[j] = m["packing_made"]
        col_net[j] = m["packing_net"]
        col_gt[j] = m["packing_goal_threat"]
        col_line[j] = m["line_x"]

    out["packing_made"] = col_made
    out["packing_net"] = col_net
    out["packing_goal_threat"] = col_gt
    out["line_x"] = col_line
    return out
