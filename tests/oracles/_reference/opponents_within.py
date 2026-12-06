"""Oracle reference (refit spec 5.8b, the defensive-credit family's opponent lookup): ``opponents_within`` as it stood
before that change (a copy of every opponent row through ``opponents_action_ltr``). Source:
silly_kicks/tracking/_opponent_resolution.py at main 6eee84ce, copied verbatim; only the name differs. Test-only:
tests/oracles/test_opponents_within_oracle.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.tracking._opponent_resolution import _empty, opponents_action_ltr


def opponents_within_reference(
    frame_slice: pd.DataFrame,
    *,
    anchor_x: float,
    anchor_y: float,
    acting_team_id,
    threshold_m: float,
    flip: bool,
    exclude_goalkeeper: bool = False,
) -> pd.DataFrame:
    """Opponents within ``threshold_m`` of the action-LTR ``(anchor_x, anchor_y)``, sorted by distance.

    Columns: ``player_id``, ``team_id``, ``distance_m`` (ascending). Empty when none within threshold.
    """
    opp = opponents_action_ltr(frame_slice, acting_team_id, flip, exclude_goalkeeper=exclude_goalkeeper)
    if opp.empty:
        return _empty()
    dist = np.hypot(opp["_px"].to_numpy() - anchor_x, opp["_py"].to_numpy() - anchor_y)
    within = dist <= threshold_m
    if not within.any():
        return _empty()
    return (
        pd.DataFrame(
            {
                "player_id": opp["player_id"].to_numpy()[within],
                "team_id": opp["team_id"].to_numpy()[within],
                "distance_m": dist[within],
            }
        )
        .sort_values("distance_m", kind="stable")
        .reset_index(drop=True)
    )
