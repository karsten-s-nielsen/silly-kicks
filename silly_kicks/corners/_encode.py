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
    """A match's player snapshots by (period, team), indexed ONCE (refit 4.144.0; ADR-068): every corner's two
    lookups read their group instead of scanning the whole frame table. Pure: never mutates ``frames``.

    The rows are the non-ball rows of ``frames`` (all rows when it has no ``is_ball``), grouped by ``period_id`` and
    ``team_id`` with the ADR-019 canonical keys -- the same match as ``ids_match`` (a ball row carries a ``<NA>``
    team id, or the team's own; it is never a player).

    Examples
    --------
    >>> import pandas as pd
    >>> frames = pd.DataFrame({"period_id": [1, 1, 1], "team_id": ["h", "h", "h"], "player_id": [4, 9, 4],
    ...                        "frame_id": [10, 10, 11], "time_seconds": [0.0, 0.0, 0.1],
    ...                        "x": [50.0, 60.0, 51.0], "y": [30.0, 40.0, 31.0], "is_ball": [False] * 3})
    >>> len(FrameSnapshots(frames).nearest(1, 0.08, "h"))  # frame 11 is nearest 0.08 s: one player
    1
    """

    def __init__(self, frames: pd.DataFrame) -> None:
        players = frames[~_flag(frames["is_ball"]).to_numpy()] if "is_ball" in frames.columns else frames
        self._players = players
        self._groups = group_rows(players, ("period_id", "team_id"))
        self._time = players["time_seconds"].to_numpy()
        self._frame = players["frame_id"].to_numpy()

    def nearest(self, period: int, t: float, team) -> pd.DataFrame | None:
        """``team``'s players (player_id, x, y) at its frame nearest ``t`` in ``period`` (the first on a tie); None
        when the team has no row in the period.

        Examples
        --------
        >>> import pandas as pd
        >>> frames = pd.DataFrame({"period_id": [1, 1], "team_id": ["h", "h"], "player_id": [4, 9],
        ...                        "frame_id": [10, 10], "time_seconds": [0.0, 0.0], "x": [50.0, 60.0],
        ...                        "y": [30.0, 40.0], "is_ball": [False, False]})
        >>> FrameSnapshots(frames).nearest(1, 0.0, "h")["player_id"].tolist()
        [4, 9]
        >>> FrameSnapshots(frames).nearest(2, 0.0, "h") is None  # no row in period 2
        True
        """
        if team is None or pd.isna(team):
            return None
        pos = self._groups.positions(period, team)
        if len(pos) == 0:
            return None
        at = pos[np.abs(self._time[pos] - t).argmin()]
        rows = pos[self._frame[pos] == self._frame[at]]
        return self._players.take(rows)[["player_id", "x", "y"]].reset_index(drop=True)


def _nearest_frame_xy(
    frames: pd.DataFrame, period: int, t: float, team, *, snapshots: FrameSnapshots | None = None
) -> pd.DataFrame | None:
    """The attacking team's player (player_id, x, y) at the frame nearest ``t`` in ``period``.

    ``None`` for a missing ``t``: a corner with no measured kick has no window (ADR-135, action-time repair spec
    section 5.2), and the nearest frame to a missing time would be an arbitrary one. ``snapshots`` is the match's
    index (:class:`FrameSnapshots`); a caller that looks up many corners builds it once.
    """
    if not np.isfinite(t):
        return None
    return (snapshots if snapshots is not None else FrameSnapshots(frames)).nearest(period, t, team)


def _reflect_y(snap: pd.DataFrame, side: str) -> pd.DataFrame:
    """Canonical-side Y-reflection of a snapshot (x invariant; right-flag corners flip y)."""
    if side == "left":
        return snap
    out = snap.copy()
    out["y"] = _FIELD_WIDTH - out["y"].to_numpy(dtype=np.float64)
    return out


def _encode_one(
    corner: pd.Series,
    frames: pd.DataFrame,
    model: RunZoneModel,
    params: RunEncodingParams,
    snapshots: FrameSnapshots | None = None,
):
    if pd.isna(corner["corner_side"]):
        return None  # no measured side to reflect by (ADR-135, spec 5.2); never the text "nan"
    period = int(corner["period_id"])
    team = corner["attacking_team_id"]
    # SB360 (freeze-frame only): the initial snapshot is the KICK freeze frame (t_kick), not the -2s
    # continuous snapshot -- consistent with the fit driver (spec §7; divergence measured in §12.7).
    sb360 = "corner_source" in corner and str(corner["corner_source"]) == "sb360_event"
    init_t = float(corner["t_kick"]) if sb360 else float(corner["t_init"])
    snapshots = snapshots if snapshots is not None else FrameSnapshots(frames)
    init = _nearest_frame_xy(frames, period, init_t, team, snapshots=snapshots)
    target = _nearest_frame_xy(frames, period, float(corner["t_target"]), team, snapshots=snapshots)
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
    rows: list[dict] = []
    snapshots = FrameSnapshots(frames) if len(corners) else None  # one index per call, not a scan per corner
    for _, c in corners.iterrows():
        row: dict = {"game_id": c["game_id"], "corner_id": int(c["corner_id"])}
        skip = str(c["corner_kind"]) in ("short", "unclear")
        vec = None if skip else _encode_one(c, frames, model, params, snapshots)
        if vec is None:
            row.update(dict.fromkeys(run_cols, np.nan))
        else:
            row.update(dict(zip(run_cols, vec, strict=True)))
        rows.append(row)
    cols = [*CORNER_KEYS, *run_cols]
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c in run_cols else "object") for c in cols})
    return pd.DataFrame(rows, columns=cols)
