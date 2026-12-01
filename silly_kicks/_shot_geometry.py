"""Shot geometry shared by the xShot occurrence model and the library xG: the goal mouth in goal-relative coordinates
and the open-goal fraction of a shot scene.

A neutral leaf: it imports neither ``silly_kicks.tracking`` nor ``silly_kicks.xg``, so both can import it (the library
xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 5.1). ``tracking/_xshot_occurrence.py``
re-exports these names, and its feature contract declares ``goal_width`` from them.
"""

from __future__ import annotations

import math

import numpy as np

# Goal geometry (goal-relative coords: defended goal at x=0, centre y=34).
GOAL_WIDTH = 7.32
GOAL_Y_CENTRE = 34.0
GOAL_Y_MIN = GOAL_Y_CENTRE - GOAL_WIDTH / 2.0  # 30.34
GOAL_Y_MAX = GOAL_Y_CENTRE + GOAL_WIDTH / 2.0  # 37.66
DEFENDER_RADIUS = 0.375  # 75 cm diameter (paper Appendix A)


def open_goal_fraction(ball: tuple[float, float], defenders: np.ndarray) -> float:
    """Unobstructed share of the goal mouth from the ball (paper Appendix A).

    Each defender between the ball and the goal line is a circle of radius
    ``DEFENDER_RADIUS``; the ball->defender tangent pair projects an obstructed
    interval onto the goal line. Intervals are UNIONed (overlaps not double
    counted). The GK is not passed in (excluded as an occluder).

    Parameters
    ----------
    ball : (x, y)
        Ball position in goal-relative coords (goal line at x=0).
    defenders : np.ndarray
        Shape (n, 2) of non-GK defender (x, y) in goal-relative coords.

    Returns
    -------
    float
        Open fraction in [0, 1]; NaN if the ball position is NaN/behind goal.

    Examples
    --------
    >>> import numpy as np
    >>> open_goal_fraction((20.0, 34.0), np.empty((0, 2)))
    1.0
    """
    bx, by = ball
    if math.isnan(bx) or math.isnan(by):
        return float("nan")
    if bx <= 0:
        return float("nan")  # ball on/behind goal line --- undefined

    intervals: list[tuple[float, float]] = []
    for dx, dy in defenders:
        if math.isnan(dx) or math.isnan(dy):
            continue
        # Only defenders strictly between ball and goal line cast a shadow.
        if dx >= bx or dx <= 0:
            continue
        d_bd = math.hypot(dx - bx, dy - by)
        if d_bd <= DEFENDER_RADIUS:
            # Ball essentially on the defender --- full obstruction of the mouth.
            intervals.append((GOAL_Y_MIN, GOAL_Y_MAX))
            continue
        half = math.asin(DEFENDER_RADIUS / d_bd)
        base = math.atan2(dy - by, dx - bx)  # ball -> defender bearing
        ys: list[float] = []
        for ang in (base - half, base + half):
            cos_a = math.cos(ang)
            if abs(cos_a) < 1e-12:
                continue
            t = (0.0 - bx) / cos_a  # param to reach x=0 along the tangent ray
            if t <= 0:
                continue
            ys.append(by + t * math.sin(ang))
        if len(ys) < 2:
            continue
        lo, hi = sorted(ys)
        lo = max(lo, GOAL_Y_MIN)
        hi = min(hi, GOAL_Y_MAX)
        if hi > lo:
            intervals.append((lo, hi))

    if not intervals:
        return 1.0
    intervals.sort()
    merged_len = 0.0
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            merged_len += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    merged_len += cur_hi - cur_lo
    return max(0.0, 1.0 - merged_len / GOAL_WIDTH)
