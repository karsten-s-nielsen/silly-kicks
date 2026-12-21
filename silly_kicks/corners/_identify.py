"""identify_corners -- provider-aware corner anchoring (TF-46 Arm 1, spec §7).

Anchors every corner on its SPADL ``corner_crossed`` / ``corner_short`` action (present for every
provider -- the converters map a ``corner_for`` restart to one of these). ``corner_short`` -> a short
corner; ``corner_crossed`` -> a direct corner. For SkillCorner, an optional ``gi`` frame carrying the
first-possession ``start_type`` after the restart refines the classification: a ``corner_for`` whose
start type is not ``corner_reception`` / ``corner_interception`` is ``unclear`` (spec amendment (a)).

The files of SkillCorner have no corner event. Its actions have a row for each corner, with the mark ``time_source``
(ADR-146). A corner whose kick the ball does not show has no ``t_kick`` and no side. A table with no such column is an
old one: its corner action is the first possession after the corner, and its time is the end of that possession.

PURE -- never mutates ``actions``. Returns the per-``(game_id, corner_id)`` identification table.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from silly_kicks._missing import float_columns, float_values, measured_times, numeric_key
from silly_kicks.spadl import config as spadlconfig

from ._columns import CORNER_IDENTIFY_COLUMNS

_CORNER_CROSSED_ID = spadlconfig.actiontype_id["corner_crossed"]
_CORNER_SHORT_ID = spadlconfig.actiontype_id["corner_short"]
_CORNER_TYPE_IDS = frozenset({_CORNER_CROSSED_ID, _CORNER_SHORT_ID})

_REQUIRED = ("game_id", "period_id", "time_seconds", "team_id", "start_x", "start_y", "type_id")

#: GI start types that confirm a direct corner reception (SkillCorner amendment (a)).
_CONFIRMING_START_TYPES = frozenset({"corner_reception", "corner_interception"})

_SOURCE_BY_PROVIDER = {
    "skillcorner": "skillcorner_gi",
    "statsbomb": "sb360_event",
    "sb360": "sb360_event",
}


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in CORNER_IDENTIFY_COLUMNS.items()})


def _typed(out: pd.DataFrame) -> pd.DataFrame:
    """``out`` with the columns and dtypes of the table; ``period_id`` is nullable when a corner has no period."""
    dtypes = CORNER_IDENTIFY_COLUMNS | ({"period_id": "Int64"} if out["period_id"].isna().any() else {})
    return out.reindex(columns=list(CORNER_IDENTIFY_COLUMNS)).astype(dtypes)


def identify_corners(
    actions: pd.DataFrame,
    *,
    provider: str,
    gi: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-corner identification table at grain ``(game_id, corner_id)``.

    Parameters
    ----------
    actions: SPADL actions (one or more games).
    provider: the source provider; sets ``corner_source`` and whether ``gi`` refinement applies.
    gi: optional SkillCorner first-possession tokens with columns ``game_id``, ``period_id``,
        ``time_seconds`` (aligned to the corner action time), ``game_interruption_before``, ``start_type``. Only for
        SkillCorner actions with no ``time_source``: a corner row of its own has no time in common with a token. Any
        other provider ignores it.

    Returns
    -------
    A new DataFrame; short/unclear corners are KEPT (``corner_kind``), never silently dropped (ADR-042).

    Examples
    --------
    Anchor the corners in a SPADL action stream::

        from silly_kicks.corners import identify_corners
        corners = identify_corners(actions, provider="sportec")

    All corners of a SkillCorner match, with the time of each kick that the ball shows::

        from silly_kicks.bridge import on_pitch_view, to_actions, to_frames
        actions = to_actions(tables, on_pitch_view(to_frames(tables), tables))
        corners = identify_corners(actions, provider="skillcorner")
    """
    missing = [c for c in _REQUIRED if c not in actions.columns]
    if missing:
        raise KeyError(f"identify_corners: actions is missing required column(s) {missing}.")

    # SkillCorner's own corner rows; DFL actions carry the mark too, and it changes nothing for them (ADR-147)
    own_rows = provider == "skillcorner" and "time_source" in actions.columns
    if own_rows and gi is not None:
        raise ValueError("identify_corners: gi does not fit actions with time_source: a corner is a row of its own.")
    is_corner = actions["type_id"].isin(_CORNER_TYPE_IDS)
    if not bool(is_corner.any()):
        return _empty()
    if provider == "skillcorner" and not own_rows:
        warnings.warn(
            "identify_corners: a SkillCorner action has the time of the end of the first possession and not of the "
            "kick, and not each corner has an action. Actions with time_source, from silly_kicks.bridge.to_actions "
            "with the frames, have all corners and their kick (ADR-146).",
            UserWarning,
            stacklevel=2,
        )

    c = actions.loc[is_corner, [*_REQUIRED, *(x for x in ("player_id", "time_source") if x in actions.columns)]].copy()
    # A corner with no period stays (ADR-003, ADR-141): it sorts last in its game, and `period_id` is then nullable.
    c["period_id"] = float_values(c["period_id"])
    # the time restarts in each period, so it does not order corners that have no period: they keep the caller's order
    c = c.assign(_t=numeric_key(c["time_seconds"]).where(c["period_id"].notna()))
    c = c.sort_values(["game_id", "period_id", "_t"], kind="stable").drop(columns="_t")

    out = pd.DataFrame(index=c.index)
    out["game_id"] = c["game_id"].to_numpy()
    out["corner_id"] = c.groupby("game_id", sort=False).cumcount().to_numpy()
    out["period_id"] = c["period_id"].to_numpy()
    out["t_kick"] = measured_times(c).to_numpy()
    out["attacking_team_id"] = c["team_id"].to_numpy()
    named = "player_id" in c.columns and provider != "skillcorner"
    out["kicker_player_id"] = c["player_id"].to_numpy() if named else pd.NA

    midline = float(spadlconfig.field_width) / 2.0
    out["kick_x"] = c["start_x"].astype("float64").to_numpy()
    out["kick_y"] = c["start_y"].astype("float64").to_numpy()
    out["corner_side"] = np.where(out["kick_y"].isna(), None, np.where(out["kick_y"] >= midline, "left", "right"))

    kind = np.where(c["type_id"].to_numpy() == _CORNER_SHORT_ID, "short", "direct")
    out["corner_kind"] = kind
    marker = provider == "skillcorner" and own_rows
    out["corner_source"] = "skillcorner_restart_marker" if marker else _SOURCE_BY_PROVIDER.get(provider, "spadl_corner")

    if provider == "skillcorner" and gi is not None and len(gi) > 0:
        out = _apply_gi_refinement(out, gi)

    return _typed(out.reset_index(drop=True))


def _apply_gi_refinement(out: pd.DataFrame, gi: pd.DataFrame) -> pd.DataFrame:
    """Mark a corner ``unclear`` when its GI first-possession start type does not confirm a reception."""
    cols = ["game_id", "period_id", "time_seconds", "game_interruption_before", "start_type"]
    g = float_columns(gi.loc[:, cols], "period_id", "time_seconds").rename(columns={"time_seconds": "t_kick"})
    g = g.assign(period_id=numeric_key(g["period_id"]), t_kick=numeric_key(g["t_kick"]))  # numeric text: its number
    # A token with no period or time matches no corner (ADR-141); a merge pairs a missing key with a missing key.
    g = g[g["period_id"].notna() & g["t_kick"].notna()]
    merged = out.merge(g, on=["game_id", "period_id", "t_kick"], how="left")
    unclear = (
        (merged["game_interruption_before"] == "corner_for")
        & merged["start_type"].notna()
        & ~merged["start_type"].isin(_CONFIRMING_START_TYPES)
    )
    merged.loc[unclear, "corner_kind"] = "unclear"
    return merged.drop(columns=["game_interruption_before", "start_type"])
