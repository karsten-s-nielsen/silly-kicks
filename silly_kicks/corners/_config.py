"""Frozen params for the TF-46 corner offence pipeline (Arm 1).

Mirrors ``shot_stopping.ShotStoppingParams`` / ``restdefense.RestDefenseParams``: each is a frozen
dataclass with ``.default`` / ``.for_provider`` / ``.is_default`` and an EMPTY per-provider override map
until an ADR-009 apply-gate clears. The knobs here are STRUCTURAL (window leads, encoder/cluster
settings), not calibratable tunes.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CornerWindowParams:
    """Window geometry for the snapshot timing of a corner (spec §6.2).

    Attributes
    ----------
    init_lead_s: Seconds before the kick for the initial snapshot (Shaw: the speed-rise onset).
    target_contact_lead_s: Seconds after first contact for the target snapshot.
    target_cap_s: Hard cap after the kick for the target snapshot (the ``whichever occurs first`` bound).
    outcome_window_s: Seconds after the kick for the shot/goal outcome window (Shaw §5.2).

    Examples
    --------
    >>> from silly_kicks.corners import CornerWindowParams
    >>> CornerWindowParams().target_cap_s
    2.0
    """

    init_lead_s: float = 2.0
    target_contact_lead_s: float = 1.0
    target_cap_s: float = 2.0
    outcome_window_s: float = 6.0
    _is_universal_default: bool = field(default=False, compare=False, repr=False)

    @classmethod
    def default(cls, *, force_universal: bool = False) -> CornerWindowParams:
        """Universal-safe defaults; ``force_universal=True`` is the escape hatch.

        >>> CornerWindowParams.default().is_default()
        True
        >>> CornerWindowParams.default(force_universal=True).is_default()
        False
        """
        return cls(_is_universal_default=not force_universal)

    @classmethod
    def for_provider(cls, provider: str) -> CornerWindowParams:
        """Per-provider params; the base config for an unlisted provider (ADR-009).

        Examples
        --------
        The override map ships EMPTY, so every provider resolves to the base config:

        >>> CornerWindowParams.for_provider("skillcorner") == CornerWindowParams()
        True
        """
        return dataclasses.replace(cls(), **_PROVIDER_WINDOW_PARAMS.get(provider, {}))

    def is_default(self) -> bool:
        """True iff built by :meth:`default` without ``force_universal=True``.

        >>> CornerWindowParams().is_default()
        False
        >>> CornerWindowParams.default().is_default()
        True
        """
        return self._is_universal_default


@dataclass(frozen=True)
class RunEncodingParams:
    """Settings for the probabilistic (initial x target)-zone run encoder.

    The active-player rule is OCCUPANCY of the danger+approach region, owned by the fitted
    ``RunZoneModel`` (its ``goal_radius_m``), not an encoder-side displacement threshold -- so the
    stationary second-ball/edge holder is counted (spec §6 amendment 2026-10-18). The encoder
    therefore currently exposes no per-provider knob; this class is retained for config-API symmetry
    with the other families and as the seam for future encoder settings.

    Examples
    --------
    >>> from silly_kicks.corners import RunEncodingParams
    >>> RunEncodingParams.default().is_default()
    True
    """

    _is_universal_default: bool = field(default=False, compare=False, repr=False)

    @classmethod
    def default(cls, *, force_universal: bool = False) -> RunEncodingParams:
        """Universal-safe defaults.

        >>> RunEncodingParams.default().is_default()
        True
        """
        return cls(_is_universal_default=not force_universal)

    @classmethod
    def for_provider(cls, provider: str) -> RunEncodingParams:
        """Per-provider params; base config for an unlisted provider.

        >>> RunEncodingParams.for_provider("sportec") == RunEncodingParams()
        True
        """
        return dataclasses.replace(cls(), **_PROVIDER_ENCODING_PARAMS.get(provider, {}))

    def is_default(self) -> bool:
        """True iff built by :meth:`default`.

        >>> RunEncodingParams.default().is_default()
        True
        """
        return self._is_universal_default


@dataclass(frozen=True)
class CornerKeeperParams:
    """How :func:`add_corner_gk` reads a place around a moment.

    Each value is a default of the library; no published source. What supports three of them, on 16 SkillCorner, 7 DFL
    and 10 Gradient Sports matches: at 113 detected kicks of SkillCorner, 3 of 6 frames give 71 places of the keeper and
    the nearest frame alone gives 65. With a margin of 1, 2 or 3 m the two bounds are equal on 65, 55 or 45 of these 71.
    Of 219 places at the first touch, 5 lie more than 4 m from the goal line; at the kick none does.

    Attributes
    ----------
    window_frames: The number of frames nearest to the moment that a reading takes.
    window_s: The farthest that such a frame can lie from the moment, in seconds.
    min_frames: The camera must detect a player in this many of them, else the player has no place.
    near_m: An attacker at most this far from the keeper is near.
    hidden_margin_m: An attacker whom the camera does not show counts in the upper bound when the provider's estimate
        lies at most ``near_m`` and this margin from the keeper.
    off_line_m: A keeper farther than this from the goal line has the mark ``computed_off_line``: at a corner the
        provider's keeper can be another player.
    detected_before_s, detected_after_s: The window around the first touch, in seconds, in which
        ``gk_detected_fraction`` counts the frames that show the keeper.
    no_touch_s: A corner with no first touch has this window around the time this many seconds after its kick.

    Examples
    --------
    >>> from silly_kicks.corners import CornerKeeperParams
    >>> CornerKeeperParams().min_frames
    3
    """

    window_frames: int = 6
    window_s: float = 0.5
    min_frames: int = 3
    near_m: float = 2.0
    hidden_margin_m: float = 2.0
    off_line_m: float = 4.0
    detected_before_s: float = 3.0
    detected_after_s: float = 1.0
    no_touch_s: float = 2.0


@dataclass(frozen=True)
class RoutineParams:
    """Settings for the agglomerative routine-clustering primitive.

    Attributes
    ----------
    linkage: scipy linkage method.
    n_clusters: Fixed cluster count (``None`` = cut by ``distance_threshold``).
    distance_threshold: Cophenetic cut distance when ``n_clusters`` is ``None``.

    Examples
    --------
    >>> from silly_kicks.corners import RoutineParams
    >>> RoutineParams().linkage
    'ward'
    """

    linkage: str = "ward"
    n_clusters: int | None = None
    distance_threshold: float = 1.0
    _is_universal_default: bool = field(default=False, compare=False, repr=False)

    @classmethod
    def default(cls, *, force_universal: bool = False) -> RoutineParams:
        """Universal-safe defaults.

        >>> RoutineParams.default().is_default()
        True
        """
        return cls(_is_universal_default=not force_universal)

    @classmethod
    def for_provider(cls, provider: str) -> RoutineParams:
        """Per-provider params; base config for an unlisted provider.

        >>> RoutineParams.for_provider("skillcorner") == RoutineParams()
        True
        """
        return dataclasses.replace(cls(), **_PROVIDER_ROUTINE_PARAMS.get(provider, {}))

    def is_default(self) -> bool:
        """True iff built by :meth:`default`.

        >>> RoutineParams.default().is_default()
        True
        """
        return self._is_universal_default


@dataclass(frozen=True)
class ChanceQualityParams:
    """Settings for the descriptive per-routine chance-quality primitive.

    Attributes
    ----------
    include_own_goals: Whether own goals count toward conceded/created goals (default False).

    Examples
    --------
    >>> from silly_kicks.corners import ChanceQualityParams
    >>> ChanceQualityParams().include_own_goals
    False
    """

    include_own_goals: bool = False
    _is_universal_default: bool = field(default=False, compare=False, repr=False)

    @classmethod
    def default(cls, *, force_universal: bool = False) -> ChanceQualityParams:
        """Universal-safe defaults.

        >>> ChanceQualityParams.default().is_default()
        True
        """
        return cls(_is_universal_default=not force_universal)

    @classmethod
    def for_provider(cls, provider: str) -> ChanceQualityParams:
        """Per-provider params; base config for an unlisted provider.

        >>> ChanceQualityParams.for_provider("statsbomb") == ChanceQualityParams()
        True
        """
        return dataclasses.replace(cls(), **_PROVIDER_CHANCE_PARAMS.get(provider, {}))

    def is_default(self) -> bool:
        """True iff built by :meth:`default`.

        >>> ChanceQualityParams.default().is_default()
        True
        """
        return self._is_universal_default


#: EMPTY until an ADR-009 apply-gate clears (a per-provider tune is a separate gated PR, never this cycle).
_PROVIDER_WINDOW_PARAMS: dict[str, dict] = {}
_PROVIDER_ENCODING_PARAMS: dict[str, dict] = {}
_PROVIDER_ROUTINE_PARAMS: dict[str, dict] = {}
_PROVIDER_CHANCE_PARAMS: dict[str, dict] = {}
