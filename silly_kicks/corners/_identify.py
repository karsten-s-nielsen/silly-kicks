"""identify_corners -- provider-aware corner anchoring (TF-46 Arm 1, spec §7).

Anchors every corner on its SPADL ``corner_crossed`` / ``corner_short`` action (present for every
provider -- the converters map a ``corner_for`` restart to one of these). ``corner_short`` -> a short
corner; ``corner_crossed`` -> a direct corner. For SkillCorner, an optional ``gi`` frame carrying the
first-possession ``start_type`` after the restart refines the classification: a ``corner_for`` whose
start type is not ``corner_reception`` / ``corner_interception`` is ``unclear`` (spec amendment (a)). The GI row
is joined on the possession after the corner's gap (ADR-135, action-time repair spec section 4.18).

A SkillCorner corner whose time is not measured (``time_source`` ``"placeholder"`` / ``"order_only"``) has no
kick time, place or side: ``t_kick``, ``kick_x``, ``kick_y`` and ``corner_side`` are missing, and the corner stays
in the table with its kind (ADR-135, action-time repair spec section 5.2).

PURE -- never mutates ``actions``. Returns the per-``(game_id, corner_id)`` identification table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.id_compat import canonical_id_series
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.schema import is_time_unmeasured

from ._columns import CORNER_IDENTIFY_COLUMNS
from ._config import CornerWindowParams

_DEFAULT_WINDOW_PARAMS = CornerWindowParams()

_CORNER_CROSSED_ID = spadlconfig.actiontype_id["corner_crossed"]
_CORNER_SHORT_ID = spadlconfig.actiontype_id["corner_short"]
_CORNER_TYPE_IDS = frozenset({_CORNER_CROSSED_ID, _CORNER_SHORT_ID})

_REQUIRED = ("game_id", "period_id", "time_seconds", "team_id", "start_x", "start_y", "type_id")

#: The GI columns of the refinement: one row per SkillCorner possession, keyed by ``(game_id, event_id)``.
_GI_REQUIRED = ("game_id", "event_id", "game_interruption_before", "start_type")

#: GI start types that confirm a direct corner reception (SkillCorner amendment (a)).
_CONFIRMING_START_TYPES = frozenset({"corner_reception", "corner_interception"})

_SOURCE_BY_PROVIDER = {
    "skillcorner": "skillcorner_gi",
    "statsbomb": "sb360_event",
    "sb360": "sb360_event",
}


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in CORNER_IDENTIFY_COLUMNS.items()})


def identify_corners(
    actions: pd.DataFrame,
    *,
    provider: str,
    params: CornerWindowParams = _DEFAULT_WINDOW_PARAMS,
    gi: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-corner identification table at grain ``(game_id, corner_id)``.

    Parameters
    ----------
    actions: SPADL actions (one or more games).
    provider: the source provider; sets ``corner_source`` and whether ``gi`` refinement applies.
    params: window params (only ``short_corner_max_m`` consulted here; timing is in ``add_corner_windows``).
    gi: optional SkillCorner possessions with columns ``game_id``, ``event_id`` (the possession id),
        ``game_interruption_before`` and ``start_type``, one row per possession. A corner row joins the possession
        after its gap, which is its ``original_event_id`` (ADR-135, action-time repair spec section 4.18), so
        ``actions`` must then carry ``original_event_id``.

    Returns
    -------
    A new DataFrame; short/unclear corners are KEPT (``corner_kind``), never silently dropped (ADR-042).

    Examples
    --------
    Anchor the corners in a SPADL action stream::

        from silly_kicks.corners import identify_corners
        corners = identify_corners(actions, provider="sportec")
    """
    missing = [c for c in _REQUIRED if c not in actions.columns]
    if missing:
        raise KeyError(f"identify_corners: actions is missing required column(s) {missing}.")

    is_corner = actions["type_id"].isin(_CORNER_TYPE_IDS)
    if not bool(is_corner.any()):
        return _empty()

    refine = provider == "skillcorner" and gi is not None and len(gi) > 0
    if refine and "original_event_id" not in actions.columns:
        raise KeyError(
            "identify_corners: the gi refinement joins each corner on its original_event_id (the possession after "
            "its gap, ADR-135); actions has no original_event_id column."
        )
    extra = [col for col in ("original_event_id", "time_source") if col in actions.columns]
    c = actions.loc[is_corner, [*_REQUIRED, *extra]].copy()
    c = c.sort_values(["game_id", "period_id", "time_seconds"], kind="stable")
    # ADR-135 (spec section 5.2): a placeholder or order-only time is not the kick, nor is that row's start its spot.
    unmeasured = is_time_unmeasured(c)

    out = pd.DataFrame(index=c.index)
    out["game_id"] = c["game_id"].to_numpy()
    out["corner_id"] = c.groupby("game_id", sort=False).cumcount().to_numpy()
    out["period_id"] = c["period_id"].to_numpy()
    out["t_kick"] = np.where(unmeasured, np.nan, c["time_seconds"].astype("float64").to_numpy())
    out["attacking_team_id"] = c["team_id"].to_numpy()

    midline = float(spadlconfig.field_width) / 2.0
    kick_x = np.where(unmeasured, np.nan, c["start_x"].astype("float64").to_numpy())
    kick_y = np.where(unmeasured, np.nan, c["start_y"].astype("float64").to_numpy())
    side = np.where(kick_y >= midline, "left", "right").astype(object)
    side[~np.isfinite(kick_y)] = None  # no measured place, no side: never a guessed flag
    out["corner_side"] = side
    out["kick_x"] = kick_x
    out["kick_y"] = kick_y

    kind = np.where(c["type_id"].to_numpy() == _CORNER_SHORT_ID, "short", "direct")
    out["corner_kind"] = kind
    out["corner_source"] = _SOURCE_BY_PROVIDER.get(provider, "spadl_corner")

    if refine and gi is not None:
        out = _apply_gi_refinement(out, c["original_event_id"], gi)

    out = out.reset_index(drop=True)
    return out.reindex(columns=list(CORNER_IDENTIFY_COLUMNS)).astype(CORNER_IDENTIFY_COLUMNS)


def _apply_gi_refinement(out: pd.DataFrame, event_ids: pd.Series, gi: pd.DataFrame) -> pd.DataFrame:
    """Mark a corner ``unclear`` when its GI first-possession start type does not confirm a reception.

    The join key is ADR-135's (action-time repair spec section 4.18): ``(game_id, original_event_id)`` of the corner
    row, which is the possession after its gap, against ``(game_id, event_id)`` of the GI possession. One possession
    can be the first possession of one corner gap and the possession before the next one, so a join on the time
    (missing for an unmeasured corner) or on the first possession alone could take the wrong gap's GI row.
    """
    missing = [col for col in _GI_REQUIRED if col not in gi.columns]
    if missing:
        raise KeyError(f"identify_corners: gi is missing required column(s) {missing}.")
    g = pd.DataFrame(
        {
            "_game": canonical_id_series(gi["game_id"]).to_numpy(),
            "_possession": canonical_id_series(gi["event_id"]).to_numpy(),
            "_before": gi["game_interruption_before"].to_numpy(),
            "_start_type": gi["start_type"].to_numpy(),
        }
    )
    if g.duplicated(["_game", "_possession"]).any():
        raise ValueError("identify_corners: gi must hold one row per (game_id, event_id) possession.")
    key = pd.DataFrame(
        {
            "_game": canonical_id_series(out["game_id"]).to_numpy(),
            "_possession": canonical_id_series(event_ids).to_numpy(),
        }
    )
    merged = key.merge(g, on=["_game", "_possession"], how="left", validate="many_to_one")
    start_type = merged["_start_type"]
    unclear = (merged["_before"] == "corner_for") & start_type.notna() & ~start_type.isin(_CONFIRMING_START_TYPES)
    refined = out.copy()
    refined.loc[unclear.to_numpy(dtype=bool), "corner_kind"] = "unclear"
    return refined
