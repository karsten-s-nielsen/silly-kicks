"""Observed-region primitives for partial-visibility providers (ADR-055).

A freeze-frame provider does not see the whole pitch. StatsBomb 360 ships a ``visible_area``
polygon per event; SkillCorner's broadcast tracking has the same shape. Everything downstream --
a defender count, a zone density, a nearest-defender distance -- silently treats "nobody there"
and "nobody VISIBLE there" as the same observation, and they are not.

This module ships the two primitives that let a consumer tell them apart, plus one aggregator
that answers the only question needing no consumer choice (how much of the PITCH was observed).
Wiring coverage INTO the count features is deliberately not here: it would change existing values
and decide, on the consumer's behalf, what a partial observation means (ADR-110).

Provider-agnostic on arrival: ``silly_kicks.bridge.to_visible_area`` already yields SPADL coordinates, so these
take SPADL vertices and know nothing about StatsBomb. They live in ``tracking/`` rather than
``providers/`` because a parse port must not gain an ``add_*`` -- that inverts the dependency
direction the ports exist to hold.

See NOTICE for full bibliographic citations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import missing_rows
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks._polygon import (
    MIN_VERTICES,
    as_polygon,
    clip_to_convex,
    counter_clockwise,
    covered_fraction,
    point_in_polygon,
    shoelace_area,
)
from silly_kicks._visible_area import polygons_by_action_row
from silly_kicks.id_compat import align_join_keys, ids_differ, ids_equal
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking._link_identity import (
    frame_join_keys,
    iter_game_positions,
    pointers_by_action_row,
    require_links_bound,
    resolve_link_positions,
)
from silly_kicks.tracking._provider_visibility import (
    _FULLY_OBSERVED_PROVIDERS,
    DETECTION_AWARE_PROVIDERS,
    seen_rows,
)

#: Closed vocabulary for ``visible_area_source`` (the ``DAS_SOURCE_VALUES`` /
#: ``GHOST_GK_SOURCE_VALUES`` pattern). Each token is exported so a consumer enum pins to this
#: set rather than to string literals.
#: The action's 360 polygon is present and has enough vertices to bound an area.
VISIBLE_AREA_OBSERVED = "observed"
#: The action has no 360 record at all -- nothing was published about what the camera saw.
VISIBLE_AREA_NO_POLYGON = "no_polygon"
#: A polygon arrived but carries fewer than 3 vertices, so it bounds no region. Distinct from
#: ``no_polygon``: something WAS published and it is unusable, which is a different data-quality
#: finding from nothing having been published.
VISIBLE_AREA_DEGENERATE_POLYGON = "degenerate_polygon"
#: The action reached no frame. Representable only because the aggregator accepts ``links``;
#: ``ghost_gk_source`` carries this same token for the same reason.
VISIBLE_AREA_UNLINKED = "unlinked"
VISIBLE_AREA_SOURCE_VALUES: tuple[str, ...] = (
    VISIBLE_AREA_OBSERVED,
    VISIBLE_AREA_NO_POLYGON,
    VISIBLE_AREA_DEGENERATE_POLYGON,
    VISIBLE_AREA_UNLINKED,
)

#: A region-of-interest with no area -- a zero-radius disk, a collinear triangle. The observed
#: polygon is fine; the QUESTION has no denominator, which is a different fact from a missing or
#: degenerate polygon and gets its own token.
REGION_OBSERVATION_DEGENERATE_REGION = "degenerate_region"
#: Closed vocabulary for a per-region ``*_observed_source`` companion (Task 4 count features).
#: It REUSES the polygon tokens and ADDS ``degenerate_region``; it is a FEATURE-level superset,
#: deliberately NOT a widening of the pinned :data:`VISIBLE_AREA_SOURCE_VALUES`. ``unlinked`` is
#: absent here -- that is an action<->frame property the caller overlays, not a polygon-vs-region
#: outcome.
REGION_OBSERVATION_SOURCE_VALUES: tuple[str, ...] = (
    VISIBLE_AREA_OBSERVED,
    VISIBLE_AREA_NO_POLYGON,
    VISIBLE_AREA_DEGENERATE_POLYGON,
    REGION_OBSERVATION_DEGENERATE_REGION,
)

#: Closed vocabulary for ``detection_coverage_source``. ``provider_flag``: the provider says for each player if a camera
#: saw them. ``all_seen``: the provider sees each player. ``freeze_frame``: a StatsBomb 360 picture lists only whom it
#: shows, so there is no share, and :func:`add_visible_area_coverage` answers the question. ``unlinked``: no frame.
DETECTION_COVERAGE_SOURCE_VALUES: tuple[str, ...] = (
    "provider_flag",
    "all_seen",
    "freeze_frame",
    "unlinked",
    "provider_not_classified",
)


def point_observed(polygon, x: float, y: float) -> bool | None:
    """Was ``(x, y)`` inside the observed region? ``None`` when that cannot be answered.

    ``False`` is a CLAIM -- "the camera did not see this point" -- and a missing or degenerate
    polygon supports no such claim. Returning ``False`` there would make an absence of data
    indistinguishable from a negative observation, which is the confusion this whole module
    exists to remove.

    Parameters
    ----------
    polygon : array-like or None
        ``(N, 2)`` SPADL vertices of the observed region, e.g. from
        :func:`silly_kicks.bridge.to_visible_area`. Need not be convex.
    x, y : float
        SPADL point.

    Returns
    -------
    bool or None
        ``None`` if the polygon is absent, has fewer than 3 vertices, or is non-finite; also
        ``None`` for a non-finite query point, for the same reason.

    Examples
    --------
    A point inside the observed half, one outside it, and the unanswerable case:

    >>> import numpy as np
    >>> from silly_kicks.tracking import point_observed
    >>> half = np.array([[0.0, 0.0], [52.5, 0.0], [52.5, 68.0], [0.0, 68.0]])
    >>> point_observed(half, 20.0, 30.0)
    True
    >>> point_observed(half, 90.0, 30.0)
    False
    >>> point_observed(None, 20.0, 30.0) is None
    True

    See NOTICE for full bibliographic citations.
    """
    poly = as_polygon(polygon)
    if len(poly) < MIN_VERTICES or not np.isfinite([x, y]).all():
        return None
    return point_in_polygon(poly, x, y)


def region_observed_fraction(polygon, region) -> float:
    """What share of ``region`` the observed ``polygon`` covers, in ``[0, 1]``.

    ``region`` is a POLYGON, never a bounding box. The motivating consumers ask about a triangle
    to goal, a radius around a receiver, and pitch-control cells; a bounding box can only
    OVER-report coverage for a triangle, i.e. fabricate observation -- the exact failure this
    seam exists to prevent.

    Parameters
    ----------
    polygon : array-like or None
        ``(N, 2)`` observed region. May be non-convex.
    region : array-like
        ``(M, 2)`` region of interest. **Must be convex** -- see Raises.

    Returns
    -------
    float
        ``area(region ∩ polygon) / area(region)``. ``nan`` when the polygon is absent or
        degenerate (nothing is known), and ``nan`` when the region itself has no area (the
        question has no denominator). Never silently ``0.0`` for either.

    Raises
    ------
    ValueError
        If ``region`` is not convex. Sutherland-Hodgman clips against a CONVEX region only, and
        a non-convex one yields a wrong area rather than an error -- so this refuses instead of
        returning a plausible number. Split a concave region and sum the parts.

    Examples
    --------
    A triangle covering the whole pitch, observed only on the left half, is exactly three
    quarters visible -- the clipped trapezoid is 2677.5 m² against the triangle's 3570 m²:

    >>> import numpy as np
    >>> from silly_kicks.tracking import region_observed_fraction
    >>> left_half = np.array([[0.0, 0.0], [52.5, 0.0], [52.5, 68.0], [0.0, 68.0]])
    >>> triangle = np.array([[0.0, 0.0], [105.0, 0.0], [0.0, 68.0]])
    >>> round(region_observed_fraction(left_half, triangle), 6)
    0.75

    See NOTICE for full bibliographic citations.
    """
    return covered_fraction(polygon, region)


def classify_region_observation(polygon, region) -> tuple[float, str]:
    """Classify how a region of interest sits inside an observed polygon: ``(fraction, source)``.

    The higher-level companion to :func:`region_observed_fraction`: it returns the same fraction
    but ALSO the reason, over the closed :data:`REGION_OBSERVATION_SOURCE_VALUES`. The fraction is
    NaN for every non-``observed`` source -- never ``0.0`` (observed and empty) and never ``1.0``.

    Parameters
    ----------
    polygon : array-like or None
        ``(N, 2)`` observed region (need not be convex). ``None`` means no polygon was published
        (``no_polygon``); a present-but-sub-triangle polygon is ``degenerate_polygon``.
    region : array-like
        ``(M, 2)`` region of interest. **Must be convex** (the callers pass triangles and inscribed
        disks). A zero-area or non-finite region is ``degenerate_region`` -- it is NEVER passed to
        :func:`region_observed_fraction`, so the concave-region ``ValueError`` is unreachable here.

    Returns
    -------
    tuple[float, str]
        ``(fraction, source)`` where ``source`` is one of
        :data:`REGION_OBSERVATION_SOURCE_VALUES`.

    Examples
    --------
    The left half observes three quarters of a pitch-spanning triangle; a zero-area region has no
    denominator and is refused rather than raised on:

    >>> import numpy as np
    >>> from silly_kicks.tracking import classify_region_observation
    >>> left = np.array([[0.0, 0.0], [52.5, 0.0], [52.5, 68.0], [0.0, 68.0]])
    >>> tri = np.array([[0.0, 0.0], [105.0, 0.0], [0.0, 68.0]])
    >>> frac, source = classify_region_observation(left, tri)
    >>> round(frac, 6), source
    (0.75, 'observed')
    >>> classify_region_observation(None, tri)[1]
    'no_polygon'

    See NOTICE for full bibliographic citations.
    """
    if polygon is None:
        return float("nan"), VISIBLE_AREA_NO_POLYGON
    poly = as_polygon(polygon)
    if len(poly) < MIN_VERTICES:
        return float("nan"), VISIBLE_AREA_DEGENERATE_POLYGON
    reg = as_polygon(region)
    if len(reg) < MIN_VERTICES or not np.isfinite(reg).all() or abs(shoelace_area(reg)) == 0.0:
        return float("nan"), REGION_OBSERVATION_DEGENERATE_REGION
    return region_observed_fraction(poly, reg), VISIBLE_AREA_OBSERVED


@nan_safe_enrichment
def add_visible_area_coverage(
    actions: pd.DataFrame,
    *,
    visible_area: pd.DataFrame,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Enrich actions with how much of the PITCH the provider observed, plus provenance.

    Emits ``visible_area_fraction`` -- the observed polygon CLIPPED to the pitch, over the pitch
    area -- and ``visible_area_source`` over :data:`VISIBLE_AREA_SOURCE_VALUES`.

    The frame-level pitch fraction is shipped because it is the only coverage question that
    needs no consumer choice. "Which region?" -- the triangle to goal, a radius, the pass lane --
    is a different feature's question each time, so the library ships
    :func:`region_observed_fraction` for the consumer's own region instead of picking one
    (ADR-110).

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions; only ``action_id`` is read.
    visible_area : pd.DataFrame
        ``action_id`` -> ``polygon`` ``(N, 2)`` SPADL vertices, as produced by
        ``silly_kicks.bridge.to_visible_area``.
    links : pd.DataFrame or None
        Optional ``link_actions_to_frames`` pointers. When given, an action with no linked frame
        is tagged ``unlinked`` rather than ``no_polygon`` -- two different facts with two
        different remedies.

    Returns
    -------
    pd.DataFrame
        A copy of ``actions`` with the two columns added. ``visible_area_fraction`` is NaN for
        every non-``observed`` token -- **never 1.0 and never 0.0**, both of which are
        measurements this function did not make.

    Examples
    --------
    Attach coverage to a match's actions::

        from silly_kicks.bridge import to_visible_area
        from silly_kicks.tracking import add_visible_area_coverage

        enriched = add_visible_area_coverage(actions, visible_area=to_visible_area(match.tables, actions))
        enriched[["action_id", "visible_area_fraction", "visible_area_source"]].head()

    See NOTICE for full bibliographic citations.
    """
    require_links_bound(actions, links)  # W9.5: caller links bind to `actions`
    out = actions.copy()
    pitch = np.array(
        [
            [0.0, 0.0],
            [spadlconfig.field_length, 0.0],
            [spadlconfig.field_length, spadlconfig.field_width],
            [0.0, spadlconfig.field_width],
        ]
    )
    pitch_area = shoelace_area(pitch)

    # ADR-019 + spec W9.4: the ONE visible-area join, by action ROW (`silly_kicks._visible_area`). A raw-id
    # dict MISSES SILENTLY across dtypes: measured, an int64 `actions.action_id` against an object
    # `visible_area.action_id` reported `no_polygon` for EVERY row while every polygon had been supplied. An
    # `action_id`-only dict also lets one game's polygon stand in for another's in a multi-game call.
    polygons = polygons_by_action_row(actions, visible_area)

    # Spec W9.4: an action's link status is its OWN pointer's, read by action ROW. An `action_id` set pools
    # the games of a multi-game call: game 1's unlinked action 2 read `observed` because game 2's action 2
    # had a frame (measured, W9.6 on whole gradientsports matches).
    linked: np.ndarray | None = None
    if links is not None and len(links) > 0:
        has_frame = links["frame_id"].notna().to_numpy() if "frame_id" in links.columns else np.ones(len(links), bool)
        linked = np.zeros(len(out), dtype=bool)
        linked[resolve_link_positions(actions, links)[has_frame]] = True

    fractions = np.full(len(out), np.nan)
    sources: list[str] = []
    for i, polygon in enumerate(polygons):
        if linked is not None and not linked[i]:
            sources.append(VISIBLE_AREA_UNLINKED)
            continue
        if polygon is None:
            sources.append(VISIBLE_AREA_NO_POLYGON)
            continue
        poly = as_polygon(polygon)
        if len(poly) < MIN_VERTICES:
            sources.append(VISIBLE_AREA_DEGENERATE_POLYGON)
            continue
        # The polygon is deliberately UNCLIPPED on arrival (a camera legitimately sees past the
        # touchline, ADR-054 D5), so the clip happens here -- where the quantity being reported
        # is a share OF THE PITCH and off-pitch area would inflate it above 1.
        clipped = clip_to_convex(poly, counter_clockwise(pitch))
        fractions[i] = min(1.0, shoelace_area(clipped) / pitch_area)
        sources.append(VISIBLE_AREA_OBSERVED)

    out["visible_area_fraction"] = fractions
    out["visible_area_source"] = sources

    # Closed-vocabulary post-condition (the DAS_SOURCE_VALUES / GHOST_GK_SOURCE_VALUES pattern).
    # A vocabulary described as closed but unenforced is a comment, not a contract.
    emitted = set(pd.unique(out["visible_area_source"].dropna()))
    if not emitted <= set(VISIBLE_AREA_SOURCE_VALUES):
        raise ValueError(
            f"visible_area_source emitted values outside its closed vocabulary: "
            f"{sorted(emitted - set(VISIBLE_AREA_SOURCE_VALUES))}"
        )
    return out


def _coverage_source(frames: pd.DataFrame) -> str:
    """The ``detection_coverage_source`` of the frames of one match, by their provider."""
    names = frames["source_provider"].dropna().unique() if "source_provider" in frames.columns else ()
    providers = {str(name).lower() for name in names}
    if providers & DETECTION_AWARE_PROVIDERS:
        return "provider_flag"
    if providers == {"snapshot"}:
        return "freeze_frame"
    return "all_seen" if providers and providers <= _FULLY_OBSERVED_PROVIDERS else "provider_not_classified"


@nan_safe_enrichment
def add_detection_coverage(
    actions: pd.DataFrame, frames: pd.DataFrame, *, links: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Enrich actions with the share of the players whom a camera saw in the linked frame, plus provenance.

    Gradient Sports and SkillCorner also give a place to a player whom no camera saw. The features of this package read
    such a place as each other one. This table says for each action how much of its frame is seen, so that a consumer
    can decide which actions to use. It changes no other column.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions, of one match or of more.
    frames : pd.DataFrame
        Long-form tracking frames (``TRACKING_FRAMES_COLUMNS``). The provider is read for each match.
    links : pd.DataFrame or None
        Optional ``link_actions_to_frames`` pointers of exactly these actions.

    Returns
    -------
    pd.DataFrame
        A copy of ``actions`` with seven columns:

        - ``detected_share_own_outfield``, ``detected_share_opponent_outfield``: the seen outfield players of the acting
          team and of the other team, over those with a row in the frame. A player with a row and no place was not seen.
        - ``own_keeper_detected``, ``opponent_keeper_detected``, ``actor_detected``, ``ball_detected``: nullable
          booleans, missing when the frame has no such row, or two.
        - ``detection_coverage_source``, over :data:`DETECTION_COVERAGE_SOURCE_VALUES`.

        An action with no team has no side, so its shares and its keepers are missing.

    Raises
    ------
    ValueError
        When a provider that has a flag for each player gives a match with no flag at all (ADR-109).

    Examples
    --------
    Keep the actions for which a camera saw 8 of 10 outfield players of each team::

        from silly_kicks.tracking import add_detection_coverage

        seen = add_detection_coverage(actions, frames)
        shares = seen[["detected_share_own_outfield", "detected_share_opponent_outfield"]]
        well_seen = seen[shares.min(axis=1, skipna=False) >= 0.8]
    """
    from silly_kicks.tracking.utils import link_actions_to_frames  # utils reads this module

    if links is None:
        links, _report = link_actions_to_frames(actions, frames)
    n, keys = len(actions), frame_join_keys(actions, frames)
    source, seen = np.empty(n, dtype=object), ~missing_rows(frames, "x", "y")
    for rows, at in iter_game_positions(actions, frames):  # one match at a time: a match with no flag at all raises
        game, at = (frames, slice(None)) if at is None else (frames.iloc[at], at)
        source[rows] = _coverage_source(game)
        seen[at] &= seen_rows(game)

    ids = ["team_id", "player_id"]
    asked = actions[[*keys[:-1], *ids]].reset_index(drop=True).assign(row=np.arange(n))
    asked["frame_id"] = pointers_by_action_row(actions, links)["frame_id"]
    there = frames[[*keys, *ids, "is_ball", "is_goalkeeper"]].assign(seen=seen)
    asked, there = align_join_keys(asked[asked["frame_id"].notna()], there, keys)
    in_frame = asked.merge(there, on=keys, suffixes=("", "_there"))
    row, seen = in_frame["row"].to_numpy(), in_frame["seen"].to_numpy(dtype=bool)
    ball, keeper = (_flag(in_frame[c]).to_numpy(dtype=bool) for c in ("is_ball", "is_goalkeeper"))
    own, other = (
        same(in_frame["team_id"], in_frame["team_id_there"]).to_numpy() & ~ball for same in (ids_equal, ids_differ)
    )
    actor = ids_equal(in_frame["player_id"], in_frame["player_id_there"]).to_numpy() & ~ball

    def count(rows: np.ndarray) -> np.ndarray:
        return np.bincount(row[rows], minlength=n)

    source[np.bincount(row, minlength=n) == 0] = "unlinked"
    out = actions.copy()
    has_share = np.isin(source, ("provider_flag", "all_seen"))
    for name, side in (("own", own & ~keeper), ("opponent", other & ~keeper)):
        share, players = np.full(n, np.nan), count(side)
        np.divide(count(side & seen), players, out=share, where=has_share & (players > 0))
        out[f"detected_share_{name}_outfield"] = share
    for name, one in (
        ("own_keeper", own & keeper),
        ("opponent_keeper", other & keeper),
        ("actor", actor),
        ("ball", ball),
    ):
        missing = (count(one) != 1) | (source == "provider_not_classified")
        out[f"{name}_detected"] = pd.arrays.BooleanArray(count(one & seen) > 0, missing)
    out["detection_coverage_source"] = source
    return out
