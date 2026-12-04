"""Resolved GK-distribution geometry (ADR-036 amendment, 4.46.0).

The GK-distribution domain's canonical SPADL coords are NOT trustworthy:

* **Gradient Sports** -- ~60% of goal-kicks carry a NaN origin (the taker is not in the raw event).
* **SkillCorner** -- the native goal-kick origin is the broadcast BALL detection, not the keeper
  (ADR-024 / PR-S104): PRESENT, finite, and ~10-20 m wrong.

The retired v1 xT-GK (ADR-121) resolved both via its own geometry helper, and the lakehouse persists
the result as ``fct_action_context.xt_gk_origin_x/_y`` + ``xt_gk_dest_x/_y`` (PR-S101). v2 never read
them. This module is the ONE callable that injects them, so the rule lives in a single place rather
than as a prose contract two consumers must each re-derive -- which is exactly how the bug happened.

Policy lives at the EDGE: the metric engine stays provenance-free and reads exactly
``start_x``/``end_x``. This is a **transient scoring-time view** -- canonical coordinates are never
written back, so ADR-025's never-mutate-canonical fence is intact.

The PRODUCER of those columns is :func:`resolve_gk_distribution_geometry` (refit 4.144.0, owner rulings 33 and 38;
ADR-121 amendment): v1's composition rebuilt on the parts ADR-121 kept (``resolve_restart_geometry``,
``gk_distribution_mask``), so the retention cohort is built from tracking frames, not from the lakehouse. It is the one
function of this module that reads ``silly_kicks.tracking`` (the direction xtgk -> tracking);
:func:`apply_resolved_gk_geometry` stays tracking-free.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.tracking import gk_distribution_mask, link_actions_to_frames, resolve_restart_geometry
from silly_kicks.tracking.utils import resolve_link_positions

#: The providers whose native GK-distribution origin is a real keeper position (v1's rule, ``native_origin_is_trusted``
#: at 2e9e646f): an allowlist, so an unknown provider -- or none -- DISTRUSTS and routes its goal-kick origins through
#: the detection-aware keeper ladder (a broadcast source's ``start_x`` is the ball, 10-20 m downfield).
NATIVE_ORIGIN_TRUSTED_PROVIDERS = frozenset({"gradientsports", "idsse", "metrica", "sportec", "statsbomb", "wyscout"})

#: The columns :func:`resolve_gk_distribution_geometry` returns: the domain flag, then the six columns
#: :func:`apply_resolved_gk_geometry` reads.
GK_DISTRIBUTION_GEOMETRY_COLUMNS = (
    "is_gk_distribution",
    "xt_gk_origin_x",
    "xt_gk_origin_y",
    "xt_gk_origin_source",
    "xt_gk_dest_x",
    "xt_gk_dest_y",
    "xt_gk_dest_source",
)

_GOALKICK = spadlconfig.actiontype_id["goalkick"]

GK_GEOMETRY_SOURCE_COLUMN = "gk_geometry_source"

#: The seven stamp values. ``unresolved`` WINS over any ``resolved_*``/``native`` when a coordinate
#: is still non-finite -- it answers "will this row score?", pairing with the metric's NaN guard.
GK_GEOMETRY_SOURCES = (
    "off_domain",
    "native",
    "resolved_origin",
    "resolved_dest",
    "resolved_both",
    "unresolved",
    "unattested",
)


def _changed(raw: np.ndarray, res: np.ndarray) -> np.ndarray:
    """True where the resolved value EXISTS and differs from the raw one (a NaN raw counts as a
    difference, so a rescue registers as a change)."""
    return np.isfinite(res) & ~np.isclose(raw, res, atol=1e-9, rtol=0.0, equal_nan=True)


def apply_resolved_gk_geometry(
    actions: pd.DataFrame,
    *,
    domain_column: str = "is_gk_distribution",
    origin_columns: tuple[str, str] = ("xt_gk_origin_x", "xt_gk_origin_y"),
    dest_columns: tuple[str, str] = ("xt_gk_dest_x", "xt_gk_dest_y"),
) -> pd.DataFrame:
    """OVERRIDE the GK-distribution rows' coords with gold's resolved keeper geometry; stamp provenance.

    PURE: returns a NEW frame, never mutates ``actions``.

    **Override, not coalesce.** A ``fillna`` would rescue Gradient Sports' NaN origins and silently
    leave SkillCorner's *present-and-wrong* broadcast-ball origins in place.

    Parameters
    ----------
    actions : pd.DataFrame
        Attack-LTR SPADL with ``start_x``/``start_y``/``end_x``/``end_y`` and ``domain_column``.
    domain_column : str
        The GK-distribution domain flag. **Required** -- absent raises, because treating every row
        as in-domain would overwrite open-play coordinates with keeper geometry.
    origin_columns, dest_columns : tuple[str, str]
        The resolved coordinates. If any are absent this is an observable no-op (warn) and every
        in-domain row is stamped ``unattested`` -- never ``native``, which would suppress the
        metric's warn-once while the origins were still raw.

    Returns
    -------
    pd.DataFrame
        A copy with the overridden coordinates plus a ``gk_geometry_source`` column.

    Examples
    --------
    >>> import pandas as pd
    >>> a = pd.DataFrame(
    ...     {"is_gk_distribution": [True], "start_x": [25.0], "start_y": [40.0],
    ...      "end_x": [40.0], "end_y": [34.0], "xt_gk_origin_x": [4.29],
    ...      "xt_gk_origin_y": [34.0], "xt_gk_dest_x": [40.0], "xt_gk_dest_y": [34.0]}
    ... )
    >>> out = apply_resolved_gk_geometry(a)
    >>> float(out.loc[0, "start_x"]), out.loc[0, "gk_geometry_source"]
    (4.29, 'resolved_origin')
    """
    if domain_column not in actions.columns:
        raise ValueError(
            f"apply_resolved_gk_geometry requires the domain column {domain_column!r}. Without it "
            "every row would be treated as a GK distribution and open-play coordinates would be "
            "overwritten with keeper geometry. Supply fct_action_context.is_gk_distribution."
        )

    out = actions.copy()
    domain = out[domain_column].fillna(False).to_numpy(dtype=bool)
    source = np.where(domain, "unattested", "off_domain").astype(object)

    ox, oy = origin_columns
    dx_c, dy_c = dest_columns
    missing = [c for c in (ox, oy, dx_c, dy_c) if c not in out.columns]
    if missing:
        warnings.warn(
            f"apply_resolved_gk_geometry: resolved-coordinate columns {missing} are absent -- "
            "no-op; GK-distribution origins remain RAW (Gradient Sports NaN / SkillCorner "
            "broadcast-ball). Rows stamped 'unattested'. Add xt_gk_origin_x/_y + xt_gk_dest_x/_y "
            "to the fct_action_context projection (silly-kicks >= 4.36.0).",
            stacklevel=2,
        )
        out[GK_GEOMETRY_SOURCE_COLUMN] = source
        return out

    def _num(col: str) -> np.ndarray:
        return pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)

    sx, sy, ex, ey = _num("start_x"), _num("start_y"), _num("end_x"), _num("end_y")
    rox, roy, rdx, rdy = _num(ox), _num(oy), _num(dx_c), _num(dy_c)

    origin_changed = domain & (_changed(sx, rox) | _changed(sy, roy))
    dest_changed = domain & (_changed(ex, rdx) | _changed(ey, rdy))

    # Apply wherever a resolved value exists (not only where it differs) -- idempotent.
    apply_o = domain & np.isfinite(rox) & np.isfinite(roy)
    apply_d = domain & np.isfinite(rdx) & np.isfinite(rdy)
    sx = np.where(apply_o, rox, sx)
    sy = np.where(apply_o, roy, sy)
    ex = np.where(apply_d, rdx, ex)
    ey = np.where(apply_d, rdy, ey)
    out["start_x"], out["start_y"], out["end_x"], out["end_y"] = sx, sy, ex, ey

    finite = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(ex) & np.isfinite(ey)
    both = origin_changed & dest_changed
    # S2: a row whose resolved coords are ALL null was never attested by the mart. Stamping it
    # `native` would assert "raw already equalled resolved" -- false, nothing attested it -- and
    # would suppress the metric's warn-once. Such rows keep the initial `unattested`.
    attested = np.isfinite(rox) | np.isfinite(roy) | np.isfinite(rdx) | np.isfinite(rdy)
    source = np.where(domain & attested & origin_changed & ~dest_changed, "resolved_origin", source)
    source = np.where(domain & attested & dest_changed & ~origin_changed, "resolved_dest", source)
    source = np.where(domain & attested & both, "resolved_both", source)
    source = np.where(domain & attested & ~origin_changed & ~dest_changed, "native", source)
    # R3 precedence: `unresolved` wins over every resolved_*/native when a coord is still non-finite.
    source = np.where(domain & ~finite, "unresolved", source)
    out[GK_GEOMETRY_SOURCE_COLUMN] = source
    return out


def _require_chronological(actions: pd.DataFrame) -> None:
    """Raise unless ``actions`` is in chronological order within each ``(game_id, period_id)``: the rows' positional
    order is their ``action_id`` order over the rows with an id, and ``time_seconds`` does not decrease over the
    finite rows (a tie is allowed). A missing id or a NaN time is left out of its check and keeps its place. The
    engine's next-event shift is positional."""
    group = actions.groupby(["game_id", "period_id"], sort=False, dropna=False).ngroup().to_numpy()
    order = np.argsort(group, kind="stable")  # each group's rows, in their positional order
    g = group[order]
    action_id = pd.to_numeric(actions["action_id"]).to_numpy(dtype=np.float64, na_value=np.nan)[order]
    # a missing action id is left out of the id check and keeps its place, as a NaN time is (ADR-003)
    has_id = np.isfinite(action_id)
    ids, gi = action_id[has_id], g[has_id]
    if not (np.diff(ids)[gi[1:] == gi[:-1]] > 0).all():
        raise ValueError(
            "resolve_gk_distribution_geometry: actions are not in chronological order -- within a (game_id, "
            "period_id) the rows' positional order must be their action_id order (sort_actions_chronologically)"
        )
    t = pd.to_numeric(actions["time_seconds"]).to_numpy(dtype=np.float64)[order]
    finite = np.isfinite(t)
    tf, gf = t[finite], g[finite]
    if not (np.diff(tf)[gf[1:] == gf[:-1]] >= 0).all():
        raise ValueError(
            "resolve_gk_distribution_geometry: actions are not in chronological order -- time_seconds decreases "
            "within a (game_id, period_id) in action_id order"
        )


def _single_provider(frames: pd.DataFrame) -> str | None:
    """The frames' one real provider, lowercased (``snapshot`` left out); ``None`` when no tag is present. More than
    one raises: one call is one match is one provider (v1's ``_resolve_single_provider``)."""
    if "source_provider" not in frames.columns:
        return None
    provs = sorted({str(p).lower() for p in pd.unique(frames["source_provider"].dropna())} - {"snapshot"})
    if len(provs) > 1:
        raise ValueError(
            f"resolve_gk_distribution_geometry: the frames span several real providers {provs}; one call is one "
            "match is one provider"
        )
    return provs[0] if provs else None


def resolve_gk_distribution_geometry(
    actions: pd.DataFrame, frames: pd.DataFrame, *, links: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The resolved geometry of each GK distribution: the columns :func:`apply_resolved_gk_geometry` reads.

    Returns a NEW frame indexed like ``actions`` with ``is_gk_distribution`` (bool:
    ``gk_distribution_mask(resolve_gk="robust")``, the retention cohort's domain) and, on those rows, the resolved
    keeper geometry of v1 (2e9e646f, ``resolve_gk_geometry`` as ``compute_xt_gk`` ran it):

    * ``xt_gk_origin_x`` / ``xt_gk_origin_y`` / ``xt_gk_origin_source`` -- only goal kicks are imputed. A trusted
      provider (:data:`NATIVE_ORIGIN_TRUSTED_PROVIDERS`) keeps a finite native origin (``native``); a NaN one takes the
      keeper in the goal area (``tracking_gk``) or the rule point (5.5, 34.0) (``goalkick_prior``). A distrusted
      provider (any other, or none) always takes the DETECTED keeper in the goal area (``tracking_gk``), else the rule
      point (``goalkick_prior``). A GK pass and a GK throw-in keep their native origin (``native``). A derived restart
      row (``time_source`` ``kick`` / ``placeholder`` / ``order_only``, ADR-135) takes its own start
      (``tracking_ball`` for a measured kick, ``goalkick_prior`` for an unmeasured time).
    * ``xt_gk_dest_x`` / ``xt_gk_dest_y`` / ``xt_gk_dest_source`` -- the native end (``native``); a goal kick's NaN end
      takes the in-period next event's start (``next_event``); otherwise ``unresolved`` (NaN).

    Every other row holds NaN coordinates and ``None`` sources. A row with a NaN ``time_seconds`` links to no frame:
    it is out of the domain, and it keeps its place in the positional next-event order. The values are the engine
    :func:`~silly_kicks.tracking.resolve_restart_geometry` with ``impute_types=(goalkick,)``, renamed, with
    ``restart_prior`` relabelled ``goalkick_prior``.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions of ONE match (one provider), in chronological order within each ``(game_id, period_id)``: the
        rows' positional order is their ``action_id`` order and ``time_seconds`` does not decrease over the finite
        rows. Input that breaks it raises ``ValueError``. Never mutated.
    frames : pd.DataFrame
        The match's long-form tracking frames (``TRACKING_FRAMES_COLUMNS``); ``source_provider`` names the provider
        (``snapshot`` is left out; more than one real provider raises ``ValueError``). Never mutated.
    links : pd.DataFrame, optional
        Pre-computed links of the rows with a finite ``time_seconds``:
        ``link_actions_to_frames(actions[np.isfinite(actions["time_seconds"])], frames)[0]`` (the linker refuses a
        NaN time, and an infinite time is no clock; with neither, this is
        ``link_actions_to_frames(actions, frames)[0]``). Links built from another frame raise ``ValueError``. ``None``
        links once here.

    Returns
    -------
    pd.DataFrame
        Columns :data:`GK_DISTRIBUTION_GEOMETRY_COLUMNS`, index of ``actions``.

    Examples
    --------
    A distrusted provider's goal kick takes the rule point when no keeper is detected:

    >>> import pandas as pd
    >>> from silly_kicks.xtgk import resolve_gk_distribution_geometry
    >>> actions = pd.DataFrame({
    ...     "game_id": [1, 1], "period_id": [1, 1], "action_id": [0, 1], "time_seconds": [10.0, 11.0],
    ...     "team_id": [5, 5], "player_id": [1, 10], "type_id": [22, 0], "result_id": [1, 1], "bodypart_id": [0, 0],
    ...     "start_x": [20.0, 40.0], "start_y": [34.0, 30.0], "end_x": [40.0, 55.0], "end_y": [30.0, 25.0]})
    >>> frames = pd.DataFrame({
    ...     "game_id": [1], "period_id": [1], "frame_id": [250], "time_seconds": [10.0], "player_id": [10],
    ...     "team_id": [5], "is_ball": [False], "is_goalkeeper": [False], "x": [40.0], "y": [30.0],
    ...     "team_attacking_direction": ["ltr"], "visibility": [True], "source_provider": ["skillcorner"]})
    >>> out = resolve_gk_distribution_geometry(actions, frames)
    >>> r = out.loc[0]
    >>> r["xt_gk_origin_source"], float(r["xt_gk_origin_x"]), float(r["xt_gk_origin_y"])
    ('goalkick_prior', 5.5, 34.0)
    >>> bool(out.loc[1, "is_gk_distribution"])
    False
    """
    _require_chronological(actions)
    provider = _single_provider(frames)
    distrust = provider is None or provider not in NATIVE_ORIGIN_TRUSTED_PROVIDERS
    # A NaN-time row cannot link to a frame (the linker's as-of merge refuses it): the domain and the links are built
    # on the timed rows, and the engine runs on every row so the next-event shift keeps each row in its place.
    timed_mask = np.isfinite(pd.to_numeric(actions["time_seconds"]).to_numpy(dtype=np.float64))
    timed = actions if timed_mask.all() else actions[timed_mask]
    if links is not None:
        resolve_link_positions(timed, links)  # caller links bind to the timed rows; raises before any work
    scope = np.zeros(len(actions), dtype=bool)
    scope[timed_mask] = gk_distribution_mask(timed, frames, resolve_gk="robust").to_numpy(dtype=bool)
    if links is None:
        links = link_actions_to_frames(timed, frames)[0]
    if not timed_mask.all() and "action_row" in links.columns:
        # The engine reads every row, so the timed rows' pointers move to their rows in `actions`; a pointer's
        # fingerprint is its row's own record, and the engine verifies the moved pointers against `actions`.
        links = links.assign(action_row=np.flatnonzero(timed_mask)[links["action_row"].to_numpy(dtype=np.int64)])
    g = resolve_restart_geometry(
        actions, frames=frames, links=links, impute_types=(_GOALKICK,), distrust_native_origin=distrust
    )
    out = pd.DataFrame({"is_gk_distribution": scope}, index=actions.index)
    for col, src in (
        ("xt_gk_origin_x", "enriched_start_x"),
        ("xt_gk_origin_y", "enriched_start_y"),
        ("xt_gk_dest_x", "enriched_end_x"),
        ("xt_gk_dest_y", "enriched_end_y"),
    ):
        out[col] = np.where(scope, g[src].to_numpy(dtype=np.float64), np.nan)
    origin = g["start_coord_source"].to_numpy(dtype=object)
    origin = np.where(origin == "restart_prior", "goalkick_prior", origin)
    out["xt_gk_origin_source"] = np.where(scope, origin, None)
    out["xt_gk_dest_source"] = np.where(scope, g["end_coord_source"].to_numpy(dtype=object), None)
    return out[list(GK_DISTRIBUTION_GEOMETRY_COLUMNS)]
