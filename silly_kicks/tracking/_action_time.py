"""The time of a DFL action from the tracking, where the tracking shows it (ADR-147).

The event clock of DFL is not the clock of its tracking: the event time of a shot lies a median 0.8 s after the strike
that the provider's own ``CalculatedFrame`` marks, and no one shift of a period fits all families.
:func:`sync_action_times` gives each row on the event clock (``time_source`` ``"event"``) the time of its frame from
ELASTIC (:func:`~silly_kicks.tracking.align_events_to_frames`); the mark then says ``"elastic"``.

The step is private to the DFL branch of :func:`silly_kicks.bridge.to_actions`, which gives it one match. The DFL time
base is a provider difference, so it is solved once in the DFL reader. The SkillCorner and Gradient
Sports times are native kick times (ADR-133), so their branches do not call it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.id_compat import canonical_id_series, ids_match
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.base import sort_actions_chronologically

from ._elastic_sync import ElasticSyncParams, align_events_to_frames

_DRIBBLE = spadlconfig.actiontype_id["dribble"]


def sync_action_times(
    actions: pd.DataFrame, frames: pd.DataFrame, *, params: ElasticSyncParams | None = None
) -> pd.DataFrame:
    """Set the time of each action of one match on the event clock from the frame that ELASTIC aligns it to.

    The rules, in order:

    1. ELASTIC runs once, on all rows of the match (they are its context). A row with ``time_source`` ``"event"``
       and a start frame takes the time of that frame, and its mark becomes ``"elastic"``. A row with no start frame
       keeps its time and ``"event"``. A row with no frame of its period within 1.0 s of its time is no event of
       ELASTIC (it has no start frame, and it moves no other row), so frames that end early move only the rows
       that they show. Within 30 s of an edge of the frames a time can differ from the time that the full
       frames give: on the 7 DFL matches of the standing sample, cut once in each period, 2 of 177 such rows
       differ, the largest by 1.48 s.
    2. A synthetic dribble (``"derived"``) takes the mean time of the rows before and after it in its period, as
       :func:`~silly_kicks.spadl.base._add_dribbles` sets it.
    3. The rows are sorted by period and time, ties by the old ``action_id`` (ADR-065), and ``action_id`` counts the
       rows again.

    A table with no ``"event"`` row comes back unchanged.

    Parameters
    ----------
    actions : pd.DataFrame
        The SPADL actions of one match, with ``time_source``. They are not changed.
    frames : pd.DataFrame
        The tracking frames of the match (:func:`silly_kicks.bridge.to_frames`). Rows of another match are not read.
    params : ElasticSyncParams, optional
        The ELASTIC parameters; the default when ``None``.

    Returns
    -------
    pd.DataFrame
        A new table with the same columns.

    Raises
    ------
    ValueError
        If ``actions`` has no ``time_source`` column (each row would be read as ``"event"``); if ``actions`` holds more
        than one game; if ``frames`` holds no row of the match (no row at all, another key form of the id, or another
        match): the message names the game ids of both sides. The ids compare through
        :func:`~silly_kicks.id_compat.canonical_id_series`, so ``7`` and ``"7"`` are one game, and
        ``"DFL-MAT-J03WMX"`` and ``"J03WMX"`` are not.
    """
    if "time_source" not in actions.columns:
        raise ValueError("sync_action_times: the actions have no `time_source`; each row would be read as 'event'.")
    games = canonical_id_series(actions["game_id"]).dropna().unique()
    if len(games) > 1:
        raise ValueError(f"sync_action_times reads one match, as the bridge does; the actions hold {sorted(games)}.")
    out = actions.copy()
    if len(games) == 0:
        return out
    game = games[0]
    here = frames.loc[ids_match(frames["game_id"], game).to_numpy()] if len(frames) else frames
    if len(here) == 0:
        held = sorted(canonical_id_series(frames["game_id"]).dropna().unique()) if len(frames) else []
        raise ValueError(
            f"sync_action_times: frames were given and hold no row of the match {game!r}; they hold the games {held}."
        )
    event = out["time_source"].eq("event").fillna(False).to_numpy(dtype=bool)
    if not event.any():
        return out
    aligned = align_events_to_frames(out, here, params=params)
    start = aligned.loc[aligned["elastic_frame_id"].notna(), ["action_id", "elastic_frame_id"]]
    when = here.drop_duplicates(subset=["period_id", "frame_id"]).set_index(["period_id", "frame_id"])["time_seconds"]
    target = out.loc[event, ["action_id", "period_id"]].reset_index().merge(start, on="action_id", how="inner")
    keys = pd.MultiIndex.from_arrays([target["period_id"], target["elastic_frame_id"].astype("int64")])
    target["t"] = when.reindex(keys).to_numpy()
    target = target[target["t"].notna()]
    out.loc[target["index"], "time_seconds"] = target["t"].to_numpy(dtype="float64")
    out.loc[target["index"], "time_source"] = "elastic"
    _dribbles_between(out)
    out = sort_actions_chronologically(out, by=("period_id", "time_seconds"), tiebreak=("action_id",))
    out = out.reset_index(drop=True)
    out["action_id"] = np.arange(len(out), dtype="int64")
    return out


def _dribbles_between(out: pd.DataFrame) -> None:
    """Rule 2, in place: a synthetic dribble takes the mean time of its neighbours in its period."""
    dribble = (out["time_source"].eq("derived") & out["type_id"].eq(_DRIBBLE)).fillna(False).to_numpy(dtype=bool)
    if not dribble.any():
        return
    order = np.lexsort((out["action_id"].to_numpy(), out["period_id"].to_numpy()))
    t = out["time_seconds"].to_numpy(dtype="float64")[order]
    period, d = out["period_id"].to_numpy()[order], dribble[order]
    inner = np.zeros(len(order), dtype=bool)
    inner[1:-1] = (period[:-2] == period[1:-1]) & (period[2:] == period[1:-1])
    take = d & inner
    mid = (np.roll(t, 1) + np.roll(t, -1)) / 2
    out.loc[out.index[order[take]], "time_seconds"] = mid[take]
