"""compute_corner_run_encoding -- per-corner probabilistic run vector (TF-46 Arm 1, Shaw §3.1).

For each DIRECT corner, slice the attacking team's player positions at ``t_init`` and ``t_target`` from
the tracking frames, reflect them to the canonical side (Y-flip for right-flag corners), align the two
snapshots by player, and encode via ``RunZoneModel`` into the ``n_initial x n_target`` run vector. Short
and unclear corners are skipped (kept as NaN rows, ADR-042). The columns are the NMF term-matrix columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._frame_index import group_rows
from silly_kicks._missing import float_values
from silly_kicks.id_compat import canonical_id
from silly_kicks.spadl import config as spadlconfig

from ._columns import CORNER_KEYS
from ._config import RunEncodingParams
from ._zones import RunZoneModel

_DEFAULT_ENCODING_PARAMS = RunEncodingParams()
_FIELD_WIDTH = float(spadlconfig.field_width)


def _run_column_names(model: RunZoneModel) -> list[str]:
    """The ``run_<i><t>`` column names (initial 1..n, target a..g), Shaw's alphanumeric run code."""
    return [f"run_{i + 1}{chr(97 + t)}" for i in range(model.n_initial_zones) for t in range(model.n_target_zones)]


class FrameSnapshots:
    """A match's player snapshots by (period, team), indexed once (ADR-068): the corner run encoder's lookup.

    Build it once per match and ask :meth:`nearest` for a team's players at the frame nearest a time. It is pure: it
    never mutates ``frames``. It keeps a reference to ``frames``, not a copy (L1A-IMPL-08: a copy doubled the memory),
    so the frames must not change while the object is in use; ``compute_corner_run_encoding`` and the corner scripts
    build and use it inside one call. The flags of all rows are read once, at build, through the flag seam (ADR-139),
    so an unreadable ``is_ball`` value anywhere in ``frames`` is refused here. A ball row is in no snapshot, and its
    period and time are never read. The player rows' ``period_id`` and ``time_seconds`` are read through the
    missing-value reader (ADR-141): a row with a missing period is in no snapshot; a row with a
    missing time stays in its frame's snapshot but takes no part in the search by time, so a frame whose rows all miss
    their time is never the nearest frame. A row with a missing ``frame_id`` is in no frame, and a nearest row without
    one gives no snapshot. A team spelled two ways (``7`` and ``"7"``) is one team (ADR-019).

    Parameters
    ----------
    frames : pd.DataFrame
        Tracking frames with ``period_id``, ``frame_id``, ``time_seconds``, ``team_id``, ``player_id``, ``x``, ``y``
        and, optionally, ``is_ball``.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.corners import FrameSnapshots
    >>> frames = pd.DataFrame(
    ...     {"period_id": [1, 1, 1, 1], "frame_id": [1, 1, 2, 2], "time_seconds": [0.0, 0.0, 0.1, 0.1],
    ...      "team_id": [7, 7, 7, 7], "player_id": [3, 4, 3, 4], "x": [90.0, 95.0, 91.0, 96.0],
    ...      "y": [30.0, 34.0, 30.0, 34.0]}
    ... )
    >>> FrameSnapshots(frames).nearest(1, 0.08, 7)
       player_id     x     y
    0          3  91.0  30.0
    1          4  96.0  34.0
    """

    def __init__(self, frames: pd.DataFrame) -> None:
        ball = _flag(frames["is_ball"]).to_numpy() if "is_ball" in frames.columns else np.zeros(len(frames), dtype=bool)
        rows = np.flatnonzero(~ball)
        period, self._time = np.full(len(frames), np.nan), np.full(len(frames), np.nan)
        period[rows] = float_values(frames["period_id"].iloc[rows])  # a ball row's period and time are never read
        self._time[rows] = float_values(frames["time_seconds"].iloc[rows])
        keys = pd.DataFrame({"period_id": period, "team_id": frames["team_id"].array}, copy=False)
        self._groups = group_rows(keys, ("period_id", "team_id"))  # a NaN period (a ball row, no period): no group
        self._frame = pd.factorize(frames["frame_id"])[0]  # every missing frame id spelling is code -1: no frame
        self._frames = frames

    def nearest(self, period: int, t: float, team_id: object) -> pd.DataFrame | None:
        """``team_id``'s players (``player_id``, ``x``, ``y``) at its frame nearest ``t`` in ``period``; None when
        there is no such frame or ``t`` is missing (NaN, None or ``pd.NA``).

        Examples
        --------
        >>> import pandas as pd
        >>> from silly_kicks.corners import FrameSnapshots
        >>> frames = pd.DataFrame(
        ...     {"period_id": [1], "frame_id": [1], "time_seconds": [0.0], "team_id": [7], "player_id": [3],
        ...      "x": [90.0], "y": [30.0]}
        ... )
        >>> FrameSnapshots(frames).nearest(1, None, 7) is None
        True
        """
        if canonical_id(team_id) is pd.NA or pd.isna(t):  # every missing spelling of the team or the time
            return None
        pos = self._groups.positions(period, team_id)
        timed = pos[np.isfinite(self._time[pos])]  # a row with no time takes no part in the search
        if len(timed) == 0:
            return None
        at = timed[np.abs(self._time[timed] - t).argmin()]
        if self._frame[at] < 0:  # the nearest row has no frame id: no snapshot, as 4.153.0
            return None
        rows = pos[self._frame[pos] == self._frame[at]]  # the frame's rows, a timeless row included
        return self._frames.iloc[rows][["player_id", "x", "y"]].reset_index(drop=True)


def _reflect_y(snap: pd.DataFrame, side: str) -> pd.DataFrame:
    """Canonical-side Y-reflection of a snapshot (x invariant; right-flag corners flip y)."""
    if side == "left":
        return snap
    out = snap.copy()
    out["y"] = _FIELD_WIDTH - out["y"].to_numpy(dtype=np.float64)
    return out


def _encode_one(
    corner: pd.Series,
    snapshots: FrameSnapshots,
    model: RunZoneModel,
    params: RunEncodingParams,
    period: int,
    init_t: float,
    target_t: float,
):
    team = corner["attacking_team_id"]
    init = snapshots.nearest(period, init_t, team)
    target = snapshots.nearest(period, target_t, team)
    if init is None or target is None:
        return None
    side = str(corner["corner_side"])
    init, target = _reflect_y(init, side), _reflect_y(target, side)
    # align the two snapshots by player (a run is one player's init -> target)
    merged = init.merge(target, on="player_id", suffixes=("_i", "_t"))
    if merged.empty:
        return None
    init_xy = merged[["x_i", "y_i"]].to_numpy(dtype=np.float64)
    target_xy = merged[["x_t", "y_t"]].to_numpy(dtype=np.float64)
    # Active players follow the model's OCCUPANCY rule (target in the danger+approach region); no
    # displacement threshold, so a stationary second-ball/edge holder is counted (spec §6, 2026-10-18).
    return model.encode_runs(init_xy, target_xy)


def compute_corner_run_encoding(
    corners: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    model: RunZoneModel,
    params: RunEncodingParams = _DEFAULT_ENCODING_PARAMS,
) -> pd.DataFrame:
    """Per-corner run vector at grain ``(game_id, corner_id)``. Pure (new frame).

    Examples
    --------
    Encode corner routines once a RunZoneModel is fitted::

        from silly_kicks.corners import compute_corner_run_encoding
        encoding = compute_corner_run_encoding(windowed_corners, frames, model=run_zone_model)
    """
    run_cols = _run_column_names(model)
    cols = [*CORNER_KEYS, *run_cols]
    if corners.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c in run_cols else "object") for c in cols})
    needs = ~corners["corner_kind"].astype(str).isin(("short", "unclear")).to_numpy()  # a corner that needs frames
    snapshots = FrameSnapshots(frames) if needs.any() else None  # one index per call (ADR-068), only when needed
    periods = float_values(corners["period_id"])  # each time and period read once (ADR-141)
    if not np.isfinite(periods).all():
        raise ValueError("compute_corner_run_encoding: a corner row has no period_id")
    # SB360 (freeze-frame only): the initial snapshot is the KICK freeze frame (t_kick), not the -2s
    # continuous snapshot -- consistent with the fit driver (spec §7; divergence measured in §12.7).
    has_t_init = "t_init" in corners.columns  # an absent column is no missing value: 4.153.0's KeyError below
    init_ts = float_values(corners["t_init"]) if has_t_init else np.full(len(corners), np.nan)
    sb360 = np.zeros(len(corners), dtype=bool)
    if "corner_source" in corners.columns:
        sb360 = (corners["corner_source"].astype(str) == "sb360_event").to_numpy()
        if sb360.any():
            init_ts = np.where(sb360, float_values(corners["t_kick"]), init_ts)
    target_ts = float_values(corners["t_target"])
    rows: list[dict] = []
    for i, (_, c) in enumerate(corners.iterrows()):
        row: dict = {"game_id": c["game_id"], "corner_id": int(c["corner_id"])}
        skip = not needs[i]
        if not (skip or sb360[i] or has_t_init):
            raise KeyError("t_init")
        vec = (
            None
            if skip or snapshots is None
            else _encode_one(c, snapshots, model, params, int(periods[i]), init_ts[i], target_ts[i])
        )
        if vec is None:
            row.update(dict.fromkeys(run_cols, np.nan))
        else:
            row.update(dict(zip(run_cols, vec, strict=True)))
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)
