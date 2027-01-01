"""compute_corner_run_encoding -- per-corner probabilistic run vector (TF-46 Arm 1, Shaw §3.1).

For each DIRECT corner, slice the attacking team's player positions at ``t_init`` and ``t_target`` from
the tracking frames, put them in the canonical corner frame (the team attacks toward x = 105, ADR-028; Y-flip
for right-flag corners), align the two snapshots by player, and encode via ``RunZoneModel`` into the
``n_initial x n_target`` run vector. Short and unclear corners are skipped (kept as NaN rows, ADR-042), and so are
StatsBomb corners: a 360 record names no player, so no run connects two pictures (ADR-146). The columns are the NMF
term-matrix columns.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._frame_convention import one_direction_by_period
from silly_kicks._frame_index import group_rows
from silly_kicks._missing import float_values, missing_rows, whole_micros
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import detected_mask, detection_aware_provider
from silly_kicks.tracking._action_orientation import acting_team_attacks_rtl, reproject_to_action_ltr
from silly_kicks.tracking._warnings import OrientationUnresolvedWarning
from silly_kicks.typed_ids import require_typed_ids, to_typed_ids

from ._columns import CORNER_ENCODING_MARKS, CORNER_KEYS
from ._config import RunEncodingParams
from ._zones import RunZoneModel

_DEFAULT_ENCODING_PARAMS = RunEncodingParams()
_FIELD_WIDTH = float(spadlconfig.field_width)
_SNAPSHOT_S = 0.2  # the farthest frame that still shows a snapshot's time: the tolerance of link_actions_to_frames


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
    one gives no snapshot. Each id is text (:mod:`silly_kicks.typed_ids`), in the frames and as an argument.

    :meth:`canonical_pair` gives a team's players at two times in the canonical corner frame. It is the one snapshot
    path of the run encoder and of the two corner scripts. It reads the direction of each (period, team) from the
    frames' ``team_attacking_direction`` once, at its first call, through the library's direction seam (ADR-028).

    Parameters
    ----------
    frames : pd.DataFrame
        Tracking frames with ``period_id``, ``frame_id``, ``time_seconds``, ``team_id``, ``player_id``, ``x``, ``y``
        and, optionally, ``is_ball``. :meth:`canonical_pair` also reads ``team_attacking_direction``.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.corners import FrameSnapshots
    >>> frames = pd.DataFrame(
    ...     {"period_id": [1, 1, 1, 1], "frame_id": [1, 1, 2, 2], "time_seconds": [0.0, 0.0, 0.1, 0.1],
    ...      "team_id": "7", "player_id": ["3", "4", "3", "4"], "x": [90.0, 95.0, 91.0, 96.0],
    ...      "y": [30.0, 34.0, 30.0, 34.0]}
    ... )
    >>> FrameSnapshots(frames).nearest(1, 0.08, "7")
      player_id     x     y
    0         3  91.0  30.0
    1         4  96.0  34.0
    """

    def __init__(self, frames: pd.DataFrame) -> None:
        frames = require_typed_ids("FrameSnapshots", frames)
        ball = _flag(frames["is_ball"]).to_numpy() if "is_ball" in frames.columns else np.zeros(len(frames), dtype=bool)
        rows = np.flatnonzero(~ball)
        period, self._time = np.full(len(frames), np.nan), np.full(len(frames), np.nan)
        period[rows] = float_values(frames["period_id"].iloc[rows])  # a ball row's period and time are never read
        self._time[rows] = float_values(frames["time_seconds"].iloc[rows])
        keys = pd.DataFrame({"period_id": period, "team_id": frames["team_id"].array}, copy=False)
        self._groups = group_rows(keys, ("period_id", "team_id"))  # a NaN period (a ball row, no period): no group
        self._frame = pd.factorize(frames["frame_id"])[0]  # every missing frame id spelling is code -1: no frame
        self._frames = frames
        self._players = rows
        # the resolved direction of each (period, team); read at the first canonical_pair call
        self._rtl: dict[tuple[float, object], bool] | None = None

    def nearest(self, period: int, t: float, team_id: object) -> pd.DataFrame | None:
        """``team_id``'s players (``player_id``, ``x``, ``y``) at its frame nearest ``t`` in ``period``; None when
        there is no such frame or ``t`` is missing (NaN, None or ``pd.NA``). SkillCorner and Gradient Sports: no
        ``visibility`` column raises a ``KeyError``, a frame with positions and no value in it a ``ValueError``.

        Examples
        --------
        >>> import pandas as pd
        >>> from silly_kicks.corners import FrameSnapshots
        >>> frames = pd.DataFrame(
        ...     {"period_id": [1], "frame_id": 1, "time_seconds": 0.0, "team_id": "7", "player_id": "3",
        ...      "x": 90, "y": 30}
        ... )
        >>> FrameSnapshots(frames).nearest(1, None, "7") is None
        True
        """
        found = self._at(period, t, team_id)
        return None if found is None else found[1].drop(columns="detected")

    def shown(self, period: int, t: float, team_id: object) -> tuple[float, float]:
        """The time of ``team_id``'s frame nearest ``t``, and the share of its players there whom the camera detected.

        Both are NaN where :meth:`nearest` is None. The share is 1.0 for a provider that gives no detection flag.

        Examples
        --------
        >>> import pandas as pd
        >>> from silly_kicks.corners import FrameSnapshots
        >>> frames = pd.DataFrame(
        ...     {"period_id": 1, "frame_id": 1, "time_seconds": 0.0, "team_id": "7", "player_id": ["3", "4"],
        ...      "x": [90.0, 95.0], "y": 30.0, "source_provider": "skillcorner", "visibility": [True, False]}
        ... )
        >>> FrameSnapshots(frames).shown(1, 0.5, "7")
        (0.0, 0.5)
        """
        found = self._at(period, t, team_id)
        if found is None:
            return np.nan, np.nan
        return found[0], float(found[1]["detected"].mean())

    def _at(self, period: int, t: float, team_id: object) -> tuple[float, pd.DataFrame] | None:
        """The time and the snapshot of ``team_id``'s frame nearest ``t``, with the mark ``detected``; or None."""
        require_typed_ids("FrameSnapshots", team_id=team_id)
        if not isinstance(team_id, str) or pd.isna(t):  # every missing spelling of the team or the time
            return None
        pos = self._groups.positions(period, team_id)
        timed = pos[np.isfinite(self._time[pos])]  # a row with no time takes no part in the search
        if len(timed) == 0:
            return None
        at = timed[np.abs(whole_micros(self._time[timed]) - whole_micros(t)).argmin()]
        if self._frame[at] < 0:  # the nearest row has no frame id: no snapshot, as 4.153.0
            return None
        rows = self._frames.iloc[pos[self._frame[pos] == self._frame[at]]]  # a timeless row included
        provider = detection_aware_provider(rows)
        seen = True if provider is None else detected_mask(rows["visibility"], provider=provider, x=rows["x"])
        return float(self._time[at]), rows[["player_id", "x", "y"]].assign(detected=seen).reset_index(drop=True)

    def canonical(self, period: int, team_id: object, side: str, t: float) -> pd.DataFrame | None:
        """``team_id``'s players at its frame nearest ``t``, in the canonical corner frame of :meth:`canonical_pair`.

        None where :meth:`nearest` is None, where that frame lies more than 0.2 s from ``t``, where a player has no
        position, or with no direction. It raises as :meth:`nearest`. ``detected`` is False for an estimated place.

        Examples
        --------
        >>> import pandas as pd
        >>> from silly_kicks.corners import FrameSnapshots
        >>> frames = pd.DataFrame(
        ...     {"period_id": [1], "frame_id": [1], "time_seconds": [0.0], "team_id": ["7"], "player_id": ["3"],
        ...      "x": [15.0], "y": [40.0], "team_attacking_direction": ["rtl"]}
        ... )
        >>> FrameSnapshots(frames).canonical(1, "7", "left", 0.0)
          player_id     x     y  detected
        0         3  90.0  28.0      True
        """
        found = self._at(period, t, team_id)
        if found is None or abs(whole_micros(found[0]) - whole_micros(t)) > whole_micros(_SNAPSHOT_S):
            return None
        snap = found[1]
        if missing_rows(snap, "x", "y").any():
            return None
        rtl = self._attacks_rtl(period, team_id)
        if rtl is None:
            return None
        return _reflect_y(_turn_to_attack_frame(snap) if rtl else snap, side)

    def canonical_pair(
        self, period: int, team_id: object, side: str, t_first: float, t_second: float
    ) -> pd.DataFrame | None:
        """``team_id``'s players at two times of ``period``, in the canonical corner frame: the team attacks toward
        x = 105 and the corner is on the canonical side (a ``"right"`` corner is Y-flipped).

        One row for each player who is in both snapshots: ``player_id``, ``x_i``, ``y_i`` (at ``t_first``), ``x_t``,
        ``y_t`` (at ``t_second``), and ``detected_i`` and ``detected_t`` as in :meth:`canonical`. The frames may show
        the team in either direction: where the frames'
        ``team_attacking_direction`` says that the team attacks right to left, both snapshots are turned by 180
        degrees first (ADR-028). None when a snapshot is missing, when no player is in both, or when the frames do
        not say in which direction the team attacks: no label, or one label for both teams of the period, as in
        freeze frames. A direction is never guessed: a guess would give real numbers for the wrong end of the pitch.
        None also when a player of the team has a row with no position in one of the two snapshots (ADR-145): the
        runs of the other players would read as the runs of the team.

        Examples
        --------
        Team 7 attacks right to left in these frames, so its positions are turned to the canonical frame:

        >>> import pandas as pd
        >>> from silly_kicks.corners import FrameSnapshots
        >>> frames = pd.DataFrame(
        ...     {"period_id": [1, 1], "frame_id": [1, 2], "time_seconds": [0.0, 2.0], "team_id": ["7", "7"],
        ...      "player_id": ["3", "3"], "x": [15.0, 5.0], "y": [40.0, 30.0], "team_attacking_direction": "rtl"}
        ... )
        >>> FrameSnapshots(frames).canonical_pair(1, "7", "left", 0.0, 2.0)
          player_id   x_i   y_i  detected_i    x_t   y_t  detected_t
        0         3  90.0  28.0        True  100.0  38.0        True
        """
        first, second = (self.canonical(period, team_id, side, t) for t in (t_first, t_second))
        if first is None or second is None:
            return None
        # align the two snapshots by player (a run is one player's first -> second position)
        merged = first.merge(second, on="player_id", suffixes=("_i", "_t"))
        return None if merged.empty else merged

    def _attacks_rtl(self, period: int, team_id: object) -> bool | None:
        """True where ``team_id`` attacks right to left in ``period`` of the frames, False where it attacks left to
        right, None where the frames do not say (unresolved is its own answer, never a guess)."""
        if self._rtl is None:
            self._rtl = self._read_directions()
        return self._rtl.get((float(period), team_id))

    def _read_directions(self) -> dict[tuple[float, object], bool]:
        """The resolved direction of each (period, team) of the player rows, read once through
        ``acting_team_attacks_rtl``. A (period, team) that the seam does not resolve has no entry, and a period in
        which both teams carry one direction has none.

        The seam gets one row for each (period, team, direction label) of the player rows, not the frames: it copies
        the rows that it reads, and its answer for a (period, team) is the first label that is not null, which this
        reduction keeps.
        """
        cols = [c for c in ("period_id", "team_id", "team_attacking_direction") if c in self._frames.columns]
        labelled = self._frames[cols].iloc[self._players].drop_duplicates()
        # the caller's row labels can repeat or carry a column's name: they take no part here
        labelled = labelled.reset_index(drop=True).assign(is_ball=False)
        # one spelling for each period, as in the index: two spellings would be two rows of one key
        labelled["period_id"] = float_values(labelled["period_id"])
        teams = labelled[["period_id", "team_id"]].drop_duplicates()
        flip = acting_team_attacks_rtl(teams, labelled)
        resolved = flip.notna().to_numpy()
        directions = {
            (float(p), t): bool(f)
            for p, t, f, known in zip(teams["period_id"], teams["team_id"], flip, resolved, strict=True)
            if known and np.isfinite(p)
        }
        # Freeze frames (``snapshot_to_tracking_frames``): each frame is in the direction of its own event's team,
        # and both teams carry one label. Such a label does not say where one team attacks.
        one_way = {p for p, one in one_direction_by_period(labelled).items() if one}
        if one_way:
            warnings.warn(
                f"the frames give both teams one direction in period(s) {sorted(one_way)}, as freeze frames do: "
                "where the corner's team attacks is not known, so its run vector is missing",
                OrientationUnresolvedWarning,
                stacklevel=2,
            )
        return {key: f for key, f in directions.items() if key[0] not in one_way}


def _reflect_y(snap: pd.DataFrame, side: str) -> pd.DataFrame:
    """Canonical-side Y-reflection of a snapshot (x invariant; right-flag corners flip y)."""
    if side == "left":
        return snap
    out = snap.copy()
    out["y"] = _FIELD_WIDTH - out["y"].to_numpy(dtype=np.float64)
    return out


def _turn_to_attack_frame(snap: pd.DataFrame) -> pd.DataFrame:
    """A snapshot of a team that attacks right to left, turned by 180 degrees (x -> 105 - x, y -> 68 - y)."""
    out = snap.astype({"x": "float64", "y": "float64"})  # float32 storage, float64 compute (ADR-106)
    return reproject_to_action_ltr(out, pd.Series(True, index=out.index), x_cols=["x"], y_cols=["y"])


def _encode_one(
    corner: pd.Series,
    snapshots: FrameSnapshots,
    model: RunZoneModel,
    params: RunEncodingParams,
    period: int,
    init_t: float,
    target_t: float,
):
    merged = snapshots.canonical_pair(period, corner["attacking_team_id"], str(corner["corner_side"]), init_t, target_t)
    if merged is None:
        return None
    init_xy = merged[["x_i", "y_i"]].to_numpy(dtype=np.float64)
    target_xy = merged[["x_t", "y_t"]].to_numpy(dtype=np.float64)
    # Active players follow the model's OCCUPANCY rule (target in the danger+approach region); no
    # displacement threshold, so a stationary second-ball/edge holder is counted (spec §6, 2026-10-18).
    return model.encode_runs(init_xy, target_xy)


def _snapshots_by_game(frames: pd.DataFrame) -> Callable[[object], FrameSnapshots]:
    """The snapshots that a corner reads: the frames of its own game, one index per game (ADR-068)."""
    games = group_rows(frames, "game_id") if "game_id" in frames.columns else None
    return functools.cache(
        lambda game: FrameSnapshots(  # the table of one match is not copied
            frames if games is None or len(games.positions(game)) == len(frames) else games.get(game)
        )
    )


def compute_corner_run_encoding(
    corners: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    model: RunZoneModel,
    params: RunEncodingParams = _DEFAULT_ENCODING_PARAMS,
) -> pd.DataFrame:
    """Per-corner run vector at grain ``(game_id, corner_id)``. Pure (new frame).

    The run vector does not depend on the direction in which tracking frames show the corner's team. The run zones
    are in the canonical corner frame (the team attacks toward x = 105). ``frames`` may hold either direction: their
    ``team_attacking_direction`` says where each team attacks, and the positions of a team that attacks right to
    left are turned by 180 degrees first (ADR-028). A corner whose team has no direction in ``frames`` gets a NaN
    row, and the direction seam warns (``OrientationUnresolvedWarning``) when no direction resolves at all: orient
    the frames first (``bridge.to_frames`` gives them oriented; ``tracking.orient_frames_to_ltr`` orients others).

    A StatsBomb corner (``corner_source == "sb360_event"``) has a NaN row. A 360 record names no player, and a pairing
    of the players of two pictures did not keep enough of the run vector (ADR-146). Other freeze frames
    (``tracking.snapshot_to_tracking_frames``) give a NaN row with the same warning: each one is in the direction of its
    own event's team, and both teams carry one label, so they do not say where the corner's team attacks.

    The vector is NaN where no frame of the corner's match lies within 0.2 s of the start or of the end. With a
    ``game_id`` in ``frames`` a missing id is of no match. The three marks before the vector say what the frames show.

    Examples
    --------
    Encode corner routines once a RunZoneModel is fitted::

        from silly_kicks.corners import compute_corner_run_encoding
        encoding = compute_corner_run_encoding(windowed_corners, frames, model=run_zone_model)
    """
    corners, frames = require_typed_ids("compute_corner_run_encoding", corners, frames)
    run_cols = model.run_column_names()
    cols = [*CORNER_KEYS, *CORNER_ENCODING_MARKS, *run_cols]
    if corners.empty:
        return pd.DataFrame({c: pd.Series(dtype="object" if c in CORNER_KEYS else "float64") for c in cols})
    periods = float_values(corners["period_id"])  # each time and period read once (ADR-141)
    # a corner that needs frames; a corner with no period is in no frame, so its row is NaN
    needs = ~corners["corner_kind"].astype(str).isin(("short", "unclear")).to_numpy() & np.isfinite(periods)
    if "corner_source" in corners.columns:
        needs &= corners["corner_source"].astype(str).ne("sb360_event").to_numpy()
    snapshots_of = _snapshots_by_game(frames if needs.any() else pd.DataFrame())  # with no need, frames may be None
    has_t_init = "t_init" in corners.columns  # an absent column is no missing value: 4.153.0's KeyError below
    init_ts = float_values(corners["t_init"]) if has_t_init else np.full(len(corners), np.nan)
    target_ts = float_values(corners["t_target"])
    rows: list[dict] = []
    for i, (_, c) in enumerate(corners.iterrows()):
        row: dict = {"game_id": c["game_id"], "corner_id": int(c["corner_id"])}
        vec, marks = None, (np.nan, np.nan, np.nan)
        if needs[i]:
            if not has_t_init:
                raise KeyError("t_init")
            snapshots = snapshots_of(c["game_id"])
            vec = _encode_one(c, snapshots, model, params, int(periods[i]), init_ts[i], target_ts[i])
            first, second = (
                snapshots.shown(int(periods[i]), t, c["attacking_team_id"]) for t in (init_ts[i], target_ts[i])
            )
            marks = (*first, second[1])
        row.update(zip(CORNER_ENCODING_MARKS, marks, strict=True))
        if vec is None:
            row.update(dict.fromkeys(run_cols, np.nan))
        else:
            row.update(dict(zip(run_cols, vec, strict=True)))
        rows.append(row)
    return to_typed_ids(pd.DataFrame(rows, columns=cols))
