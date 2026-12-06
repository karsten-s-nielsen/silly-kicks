"""Oracle reference (refit spec 5.8b and 9): ``_nearest_frame_xy`` as it stands before the per-match index (one
full-table scan per call). Source: silly_kicks/corners/_encode.py on this branch after the action-time repair (the missing-time rule),
copied verbatim with its name. Test-only: tests/oracles/test_nearest_frame_oracle.py and
scripts/oracles/nearest_frame.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.id_compat import ids_match


def _nearest_frame_xy(frames: pd.DataFrame, period: int, t: float, team) -> pd.DataFrame | None:
    """The attacking team's player (player_id, x, y) at the frame nearest ``t`` in ``period``.

    ``None`` for a missing ``t``: a corner with no measured kick has no window (ADR-135, action-time repair spec
    section 5.2), and the nearest frame to a missing time would be an arbitrary one.
    """
    if not np.isfinite(t):
        return None
    # NA-safe id compare (ADR-019): the ball row carries a <NA> team_id, so a raw ``==`` yields an
    # NA-bearing mask that crashes under boolean indexing. Both masks are positional numpy arrays --
    # ids_match returns a fresh-RangeIndex Series, so never ``&`` it with a label-indexed Series.
    period_mask = (frames["period_id"] == period).to_numpy()
    team_mask = ids_match(frames["team_id"], team).to_numpy()
    sub = frames[period_mask & team_mask]
    sub = sub[~sub.get("is_ball", pd.Series(False, index=sub.index)).astype(bool)] if "is_ball" in sub.columns else sub
    if sub.empty:
        return None
    fid = sub.iloc[(sub["time_seconds"] - t).abs().to_numpy().argmin()]["frame_id"]
    snap = sub[sub["frame_id"] == fid][["player_id", "x", "y"]].reset_index(drop=True)
    return snap if not snap.empty else None
