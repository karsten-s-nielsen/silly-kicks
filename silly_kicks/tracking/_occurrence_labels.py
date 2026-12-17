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

from silly_kicks._missing import float_values, measured_times, whole_micros
from silly_kicks.id_compat import canonical_id_series


def _build_occurrence_labels(
    frames_index: pd.DataFrame,
    events: pd.DataFrame,
    *,
    horizon: float,
    frame_team_col: str,
    event_team_col: str = "team_id",
) -> np.ndarray:
    y = np.zeros(len(frames_index), dtype=int)  # platform int -- matches xS exactly
    if len(events) == 0:
        return y
    ev_groups: dict[tuple, np.ndarray] = {}
    # The keys compare by canonical value: a key spelled one way in the events and another in the frames is one key
    # (ADR-019). An event with a missing key is in no group (ADR-141, C1), in every spelling.
    cols = ["game_id", "period_id", event_team_col]
    # The time read once (ADR-141): each group takes its rows of it. A time that is a limit marks no frame (ADR-146).
    ev = events[[*cols, "time_seconds"]].assign(
        **{c: canonical_id_series(events[c]) for c in cols}, time_seconds=measured_times(events)
    )
    for key, grp in ev.groupby(cols, dropna=True):
        ev_groups[key] = np.sort(whole_micros(grp["time_seconds"]))
    gids, pids, tcol = (
        canonical_id_series(frames_index[c]).to_numpy() for c in ("game_id", "period_id", frame_team_col)
    )
    ts, ahead = whole_micros(float_values(frames_index["time_seconds"])), whole_micros(horizon)
    for i in range(len(frames_index)):
        arr = ev_groups.get((gids[i], pids[i], tcol[i]))
        if arr is None:
            continue
        lo = float(ts[i])
        left = np.searchsorted(arr, lo, side="left")
        if left < len(arr) and arr[left] <= lo + ahead:
            y[i] = 1
    return y
