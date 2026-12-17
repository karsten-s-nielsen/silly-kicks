"""The two directions in which a table of frames can show a match, and the check that a table fits the one named.

Frames of a match show both teams of a period in one picture: the home team attacks toward x = 105, the away team toward
x = 0 (``match_ltr``). Frames of ``snapshot_to_tracking_frames`` show each action as its own team sees it, so both teams
carry one label (``per_action_ltr``). A reader that takes one for the other reads one of the teams at the wrong end.
"""

from __future__ import annotations

import pandas as pd

from silly_kicks._missing import float_values
from silly_kicks.id_compat import canonical_id_series

FRAME_CONVENTIONS = ("per_action_ltr", "match_ltr")


def one_direction_by_period(frames: pd.DataFrame) -> dict[float, bool]:
    """For each period in which two teams carry a label: whether both labels are the same direction."""
    columns = ["period_id", "team_id", "team_attacking_direction"]
    if not set(columns) <= set(frames.columns):
        return {}
    rows = frames[columns].drop_duplicates().dropna()
    rows = rows.assign(period_id=float_values(rows["period_id"]), team_id=canonical_id_series(rows["team_id"]))
    return {
        float(str(period)): group["team_attacking_direction"].nunique() == 1
        for period, group in rows.groupby("period_id")
        if group["team_id"].nunique() > 1
    }


def require_frame_convention(frames: pd.DataFrame, frame_convention: str, *, caller: str) -> None:
    """Refuse a ``frame_convention`` that the labels of ``frames`` contradict. Frames with no label pass."""
    if frame_convention not in FRAME_CONVENTIONS:
        raise ValueError(f"{caller}: frame_convention={frame_convention!r} not in {FRAME_CONVENTIONS}.")
    one = frame_convention == "per_action_ltr"
    wrong = sorted(period for period, same in one_direction_by_period(frames).items() if same != one)
    if wrong:
        shown, fits = (
            ("each team its own direction", "match_ltr") if one else ("both teams one direction", "per_action_ltr")
        )
        raise ValueError(
            f"{caller}: the frames give {shown} in period(s) {wrong}, so frame_convention={frame_convention!r} would "
            f"read one team at the wrong end. Pass frame_convention={fits!r}."
        )
