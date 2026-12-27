"""Shared time-windowed occurrence label for trained-frame models (xS, xCross).

A frame is positive iff an event by the same (game, period, team) occurs with
``time_seconds`` in ``[t, t + horizon]``. No ``frame_id`` arithmetic (providers are
not frame-contiguous); per-period ``searchsorted`` over sorted ``time_seconds``.

The frames-side team column (``team_in_possession``) and the events-side team column
(``team_id``) differ in the house schema, so both are parameters. ``groupby(dropna=False)``
+ platform-int output mirror the pre-extraction ``build_xshot_labels`` byte-for-byte (R2-L2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values, measured_times, time_range, whole_micros
from silly_kicks.id_compat import canonical_id_series


def _build_occurrence_labels(
    frames_index: pd.DataFrame,
    events: pd.DataFrame,
    *,
    horizon: float,
    frame_team_col: str,
    event_team_col: str = "team_id",
    is_event: pd.Series | None = None,
) -> np.ndarray:
    """The label of each frame. ``is_event`` marks the events among the rows of ``events``; by default each row is one.

    An event with no time lies between the rows beside it, so a caller gives the whole table and not its events alone.
    A frame whose window can hold such an event, and holds no event for certain, has the label NaN.
    """
    y = np.zeros(len(frames_index), dtype=int)  # platform int -- matches xS exactly
    if len(events) == 0:
        return y
    unknown = np.zeros(len(y), dtype=bool)
    ev_groups: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    # The keys compare by canonical value: a key spelled one way in the events and another in the frames is one key
    # (ADR-019). An event with a missing key is in no group (ADR-141, C1), in every spelling.
    cols = ["game_id", "period_id", event_team_col]
    # The time read once (ADR-141): each group takes its rows of it. A time that is a limit marks no frame (ADR-146).
    limit = measured_times(events).isna() & events["time_seconds"].notna()
    first, last = (whole_micros(np.where(limit, np.nan, edge)) for edge in time_range(events))
    ev = events[cols].assign(**{c: canonical_id_series(events[c]) for c in cols}, first=first, last=last)
    for key, grp in (ev if is_event is None else ev[is_event]).groupby(cols, dropna=True):
        ev_groups[key] = np.sort(grp["first"]), np.sort(grp["last"])
    gids, pids, tcol = (
        canonical_id_series(frames_index[c]).to_numpy() for c in ("game_id", "period_id", frame_team_col)
    )
    ts, ahead = whole_micros(float_values(frames_index["time_seconds"])), whole_micros(horizon)
    for i in range(len(frames_index)):
        edges = ev_groups.get((gids[i], pids[i], tcol[i]))
        if edges is None:
            continue
        first, last = edges
        lo = float(ts[i])
        left = np.searchsorted(first, lo, side="left")  # the first event that is not before the frame at any place
        if left < len(last) and last[left] <= lo + ahead:
            y[i] = 1
            continue
        left = np.searchsorted(last, lo, side="left")  # the first event that can be at the frame or after it
        unknown[i] = left < len(first) and first[left] <= lo + ahead
    return np.where(unknown, np.nan, y) if unknown.any() else y
