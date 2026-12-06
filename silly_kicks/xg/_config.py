"""The one source of the xG package's constants (the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 5): the scene, the features and the compute
read them from :class:`XGConfig`, never as literals."""

from __future__ import annotations

import dataclasses

from silly_kicks._shot_geometry import GOAL_WIDTH


@dataclasses.dataclass(frozen=True)
class XGConfig:
    """The xG package's constants.

    Attributes
    ----------
    cone_half_width_m : float
        Half the goal-mouth width: the shot cone runs from the ball to the two posts.
    link_tolerance_s : float
        The backward window of the shot scene: the last frame at or before the shot's time, at most this many
        seconds before it (the linking tolerance of ``link_actions_to_frames``).
    nearest_defender_cap_m : float
        The nearest-defender distance is capped here, and a scene with no outfield defender takes the cap (a
        logistic model takes no NaN feature).
    positive_rate_band : tuple of float
        The band the fit population's goal rate must fall in (the fit's sanity bar).

    Examples
    --------
    >>> XGConfig().cone_half_width_m
    3.66
    """

    cone_half_width_m: float = GOAL_WIDTH / 2.0
    link_tolerance_s: float = 0.2
    nearest_defender_cap_m: float = 30.0
    positive_rate_band: tuple[float, float] = (0.05, 0.15)
