"""ELASTIC v2 event-tracking synchronization (Kim et al. 2026).

Aligns SPADL events to tracking frames as a GLOBAL, order-preserving sequence
alignment (an extended Needleman-Wunsch DP) between the event sequence -- enriched
with virtual termination events so each event's end (reception / out) is found
jointly with its start -- and a sparse set of physically-plausible ball-touch candidate
frames. Clean-room reimplementation of the published method; no neural nets (scipy peak
detection + a numpy DP). See spec ``docs/superpowers/specs/2026-09-11-tf57-elastic-nw-sync-design.md``.
After the solve, ``_end_terminations`` sets each ball-out and goal termination's end frame at the ball's leaving frame.

Two surfaces over one pure engine:
- ``align_events_to_frames`` / ``add_elastic_sync`` / ``elastic_sync_xfns`` -- the elastic
  columns (``elastic_frame_id`` + reception frame).
- ``link_actions_to_frames_elastic`` (in ``utils``) -- the canonical ``(pointers, LinkReport)``
  contract, an alternative to the guarded time-based ``link_actions_to_frames`` (which stays
  the default; this does NOT replace it).

See NOTICE for full bibliographic citations.

References
----------
Kim, H., Kim, J., & Kim, H. (2026). "ELASTIC: Event-Level Alignment of STreaming data
Including Coordinates." CIKM 2026. arXiv:2608.30227. (Extends the MLSA-2025 version,
arXiv:2508.09238, with the extended-Needleman-Wunsch alignment + virtual termination events.)
"""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, find_peaks

from silly_kicks._flags import _flag
from silly_kicks._frame_index import group_rows
from silly_kicks._missing import _places, by_number, float_columns, float_values, frame_step, numeric_key, time_range
from silly_kicks.id_compat import canonical_id, canonical_id_series, same_id
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import goal_mask, owngoal_mask

#: A physically-plausible ball-touch candidate frame: ``players`` is the tuple of canonical
#: player ids within ``touch_distance_m`` of the ball at that frame (the paper's set P_c).
Candidate = namedtuple("Candidate", "game_id period_id frame_id players")


@dataclass(frozen=True)
class ElasticSyncParams:
    """Parameters for the ELASTIC v2 (extended Needleman-Wunsch) sync.

    All values are the paper's intent-set constants (Kim et al. 2026,
    arXiv:2608.30227); ``for_provider`` is intentionally absent (ADR-009).

    Examples
    --------
    >>> params = ElasticSyncParams()
    >>> params.min_confidence
    0.5
    """

    #: Frames per second. ``None`` (the default) reads the rate of each game and period from the frames (ADR-148):
    #: their ``frame_rate`` column, else the median step of their ``time_seconds``. A given rate is taken where it
    #: agrees with the frames' rate within 1%, or where the frames give none; a rate that differs by more is refused.
    #: The kloppy and Metrica adapters write 25.0 into ``frame_rate`` where their source gives no rate, and the
    #: rule reads that column before the times.
    frame_rate: float | None = None
    #: Feasibility + PBD/KD/OD clip upper bound (m): a candidate (frame, player) is
    #: retained only where player-ball distance <= this.
    touch_distance_m: float = 3.0
    #: Feasibility upper bound on ball height (m); NO-OP where ``z`` is NaN.
    ball_height_max_m: float = 4.0
    #: s_BA clip upper bound (m/s^2).
    accel_clip_max: float = 30.0
    #: Slope window h for the pre/post player-ball-distance-slope features (s).
    slope_window_seconds: float = 0.2
    #: PBDS clip bound (m/s).
    slope_clip_mps: float = 7.0
    #: Down-match repeat penalty r (Eq. 14): cost of one candidate frame serving two
    #: consecutive events (one-touch actions).
    repeat_penalty: float = -0.1
    #: Event-gap penalty g_e (Eq. 14): cost of leaving an event unmatched.
    event_gap_penalty: float = 0.0
    #: Candidate-gap penalty g_c (Eq. 14): cost of leaving a candidate frame unused.
    candidate_gap_penalty: float = 0.0
    #: Post-processing rejection threshold: a matched score below this is unsynchronized.
    min_confidence: float = 0.5


def _col_f64(df: pd.DataFrame, col: str) -> np.ndarray:
    """Extract column as float64 numpy array."""
    return np.asarray(df[col].values, dtype=np.float64)


#: A given ``frame_rate`` agrees with the frames' rate where the two differ by at most this fraction (ADR-148).
_RATE_AGREEMENT = 0.01

#: The clock of one game and period (ADR-148): ``step`` the time of one frame (s), and ``rate`` the frames per second.
_Clock = namedtuple("_Clock", "step rate")


def _period_clocks(frames: pd.DataFrame, params: ElasticSyncParams) -> dict[tuple, _Clock]:
    """The clock of each ``(canonical game_id, period_id)`` of ``frames`` (ADR-148).

    The frames' step is the one reading of :func:`frame_step` over one row per frame: the ``frame_rate`` column, else
    the median positive step of ``time_seconds``. ``params.frame_rate`` of ``None`` takes it. A given rate is taken
    where it agrees with the frames' rate within ``_RATE_AGREEMENT``, or where the frames give no step.

    Raises
    ------
    ValueError
        A given rate that differs from the frames' rate by more than ``_RATE_AGREEMENT``, or a period whose frames
        give no rate when no rate is given.
    """
    out: dict[tuple, _Clock] = {}
    if frames.empty:
        return out
    keys = ["game_id", "period_id", "frame_id"]
    held = keys + [c for c in ("frame_rate", "time_seconds") if c in frames.columns]
    # One game spelled two ways is one game (ADR-019): the frames of 7 and "7" form one clock.
    per_frame = frames[held].assign(game_id=canonical_id_series(frames["game_id"]))
    # A frame's rate and time come from any of its rows that holds one (ADR-141): its first row may hold none.
    per_frame = per_frame.groupby(keys, sort=False, dropna=False).first().reset_index()
    per_frame = per_frame.sort_values(keys, key=by_number).reset_index(drop=True)
    # each column is read once, and each period takes its rows of it (ADR-141)
    rates, times = (
        float_values(per_frame[c]) if c in held else np.full(len(per_frame), np.nan)
        for c in ("frame_rate", "time_seconds")
    )
    given = params.frame_rate
    for (gid, pid), grp in per_frame.groupby(["game_id", "period_id"], sort=False):
        key = (gid, int(pid))  # type: ignore[arg-type]  # groupby key Hashable (pandas-stubs)
        step = frame_step(rates[grp.index], times[grp.index])
        if given is None:
            if np.isnan(step):
                raise ValueError(
                    f"the frames of game {key[0]!r}, period {key[1]} give no frame rate: no finite positive "
                    "`frame_rate` and no positive step of `time_seconds`; give ElasticSyncParams(frame_rate=...)"
                )
            out[key] = _Clock(step, 1.0 / step)
            continue
        if not np.isnan(step) and abs(float(given) * step - 1.0) > _RATE_AGREEMENT:
            raise ValueError(
                f"ElasticSyncParams(frame_rate={given!r}) contradicts the rate {1.0 / step!r} of the frames of game "
                f"{key[0]!r}, period {key[1]}; give a rate within 1% of it, or None to read it from the frames"
            )
        out[key] = _Clock(1.0 / float(given), float(given))
    return out


def _rate(params: ElasticSyncParams) -> float:
    """The frame rate of one game and period, which the caller of a private reader resolves (ADR-148)."""
    if params.frame_rate is None:
        raise ValueError("a private reader of ELASTIC needs the frame rate of its game and period: resolve it first")
    return float(params.frame_rate)


def _known_accel(accel: np.ndarray) -> np.ndarray:
    """The ball acceleration as the alignment reads it (ADR-148).

    A sample with no acceleration reads 0.0, as a frame with no ball sample does.
    """
    return np.where(np.isnan(accel), 0.0, accel)


def _ball_kinematics(
    frames: pd.DataFrame,
    *,
    params: ElasticSyncParams,
) -> pd.DataFrame:
    """Per-(game_id, period_id, frame_id) ball kinematics + distance to nearest boundary.

    Velocity/speed/acceleration via per-period finite differences over the time of one frame of the game and period
    (``_period_clocks``); ``boundary_dist`` = distance to the nearest pitch line (``min(x, L-x, y, W-y)``); ``ball_z``
    passes through (NaN where the provider has no height). Backs both ``extract_ball_features`` and
    ``_detect_candidate_frames``. One row per ball sample with a position (ADR-148). Two samples are neighbours where
    their frame ids differ by 1. A sample with no neighbour before it (the first of a period, or the first after a
    frame with no ball position) has no speed; a sample with no neighbour before it or none after it has no
    acceleration.
    """
    out_cols = pd.Index(
        [
            "game_id",
            "period_id",
            "frame_id",
            "ball_x",
            "ball_y",
            "ball_z",
            "ball_speed",
            "ball_accel",
            "boundary_dist",
        ]
    )
    if frames.empty:
        return pd.DataFrame(columns=out_cols)

    ball_mask = _flag(frames["is_ball"])
    has_z = "z" in frames.columns
    sel = ["game_id", "period_id", "frame_id", "x", "y"] + (["z"] if has_z else [])
    b = frames.loc[ball_mask, sel].copy()
    b = b.dropna(subset=["x", "y"])
    b = b.drop_duplicates(subset=["game_id", "period_id", "frame_id"])
    b = b.sort_values(["game_id", "period_id", "frame_id"], key=by_number).reset_index(drop=True)
    if b.empty:
        return pd.DataFrame(columns=out_cols)

    clocks = _period_clocks(frames, params)
    dt = np.full(len(b), np.nan)
    for gp, rows in b.groupby(["game_id", "period_id"], sort=False).indices.items():
        gid, pid = gp  # type: ignore[misc]  # groupby key Hashable (pandas-stubs)
        dt[rows] = clocks[(canonical_id(gid), int(pid))].step
    bx = _col_f64(b, "x")
    by = _col_f64(b, "y")
    game_ids = b.groupby("game_id", sort=False, dropna=False).ngroup().to_numpy()  # a missing id is comparable
    period_ids = float_values(b["period_id"])
    frame_ids = float_values(b["frame_id"])

    # Two samples in a row are neighbours where they share the game and the period and their frame ids differ by 1: a
    # frame id is a frame number. The difference to a sample that is not a neighbour is the mean motion over the frames
    # between, not the value at this frame, so a sample with no neighbour before it has no speed (ADR-148). Frames
    # numbered in steps of more than 1 (a kloppy load with a sample rate below 1) give no speed: missing, never wrong.
    neighbours = (
        (game_ids[1:] == game_ids[:-1]) & (period_ids[1:] == period_ids[:-1]) & (frame_ids[1:] - frame_ids[:-1] == 1.0)
    )
    vx = np.full(len(b), np.nan)
    vy = np.full(len(b), np.nan)
    vx[1:] = np.where(neighbours, (bx[1:] - bx[:-1]) / dt[1:], np.nan)
    vy[1:] = np.where(neighbours, (by[1:] - by[:-1]) / dt[1:], np.nan)
    speed = np.sqrt(vx**2 + vy**2)
    # Acceleration = magnitude of the ball's velocity-VECTOR change, computed as the CENTRAL second
    # difference of position a[i] = (x[i+1] - 2*x[i] + x[i-1]) / dt**2 -- the paper's "acceleration
    # directly from position differences" (arXiv:2608.30227 Eq. 3). Two properties are load-bearing:
    #  (1) VECTOR (not speed-magnitude): a touch that redirects the ball at ~constant speed has |dv|
    #      large but |d|v|| ~ 0, so the speed-difference form peaked on decelerations/bounces and
    #      MISSED the direction-change touches (the dominant s_BA mis-peak).
    #  (2) CENTRAL (not a double backward difference): a backward a[i] = (v[i]-v[i-1])/dt is centred
    #      at i-1, so its peak lands one frame AFTER the true touch. On the CC-BY 3-match corpus the
    #      signed offset (pred-gt) was bimodal at 0 and +1; the central form collapses the +1 spike
    #      into exact-frame (pooled exact 0.335 -> 0.583, W2 0.835 -> 0.845). See ADR-093 / spec 16.
    # A sample with a neighbour on each side has an acceleration; one with no neighbour before it or none after it
    # has none (ADR-148).
    ax = np.full(len(b), np.nan)
    ay = np.full(len(b), np.nan)
    both = neighbours[1:] & neighbours[:-1]
    ax[1:-1] = np.where(both, (bx[2:] - 2.0 * bx[1:-1] + bx[:-2]) / dt[1:-1] ** 2, np.nan)
    ay[1:-1] = np.where(both, (by[2:] - 2.0 * by[1:-1] + by[:-2]) / dt[1:-1] ** 2, np.nan)
    accel = np.sqrt(ax**2 + ay**2)

    length = float(spadlconfig.field_length)
    width = float(spadlconfig.field_width)
    boundary = np.minimum.reduce([bx, length - bx, by, width - by])

    result = b[["game_id", "period_id", "frame_id"]].copy()
    result["ball_x"] = bx
    result["ball_y"] = by
    result["ball_z"] = _col_f64(b, "z") if has_z else np.nan
    result["ball_speed"] = speed
    result["ball_accel"] = accel
    result["boundary_dist"] = boundary
    return result


def extract_ball_features(
    frames: pd.DataFrame,
    *,
    params: ElasticSyncParams | None = None,
) -> pd.DataFrame:
    """Extract ball speed + acceleration per (game_id, period_id, frame_id).

    The public projection of :func:`_ball_kinematics`, with one row for each frame of ``frames`` (ADR-148).

    Returns
    -------
    pd.DataFrame
        Columns: ``game_id``, ``period_id``, ``frame_id``, ``ball_x``, ``ball_y``,
        ``ball_speed``, ``ball_accel``. One row for each ``(game_id, period_id, frame_id)`` of ``frames``,
        in that order. ``ball_x`` and ``ball_y`` are missing where the frame has no ball position (no ball row,
        or a ball row with no ``x`` or ``y``). ``ball_speed`` is missing for a sample with no neighbour before
        it: the first sample of a period, and the first sample after a frame with no ball position. Two samples
        are neighbours where their frame ids differ by 1 (a frame id is a frame number), so frames numbered in
        steps of more than 1, as a kloppy load with a sample rate below 1 numbers them, give no speed.
        ``ball_accel`` is missing for a sample with no neighbour before it or none after it. A game spelled two
        ways (``7`` and ``"7"``) is one game (ADR-019): each of its rows holds the first spelling of the game
        in ``frames``.

    Raises
    ------
    ValueError
        ``params.frame_rate`` differs from the rate of the frames of a game and period by more than 1%, or
        neither gives a rate (no ``frame_rate`` column, and no positive step of ``time_seconds``).

    Examples
    --------
    Extract per-frame ball kinematics from a match's frames::

        bf = extract_ball_features(frames)
        bf.columns.tolist()
        # ['game_id', 'period_id', 'frame_id', 'ball_x', 'ball_y', 'ball_speed', 'ball_accel']
    """
    if params is None:
        params = ElasticSyncParams()
    cols = pd.Index(["game_id", "period_id", "frame_id", "ball_x", "ball_y", "ball_speed", "ball_accel"])
    if frames.empty:
        return pd.DataFrame(columns=cols)
    keys = ["game_id", "period_id", "frame_id"]
    # One game spelled two ways is one game (ADR-019): the kinematics read the canonical game id, and each row
    # of the result holds the caller's first spelling of its game.
    canon = canonical_id_series(frames["game_id"]).to_numpy(dtype=object)
    kin = _ball_kinematics(frames.assign(game_id=canon), params=params).rename(columns={"game_id": "_g"})
    inner = ["_g", "period_id", "frame_id"]
    grain = frames[keys].assign(_g=canon).drop_duplicates(inner)
    grain = grain.assign(game_id=grain.groupby("_g", sort=False, dropna=False)["game_id"].transform("first"))
    grain = grain.sort_values(inner, key=by_number).reset_index(drop=True)
    if kin.empty:
        return grain.assign(**{c: np.nan for c in cols[3:]})[cols]
    return grain.merge(kin[["_g", *cols[1:]]], on=inner, how="left", validate="one_to_one")[cols]


def _detect_candidate_frames(
    frames: pd.DataFrame,
    *,
    params: ElasticSyncParams,
) -> dict[tuple, list[Candidate]]:
    """Sparse ball-touch candidate frames per ``(canonical game_id, period_id)``.

    A candidate is a local minimum of nearest-player-ball distance, a local minimum of
    ball-to-boundary distance, or a local maximum of ball acceleration. ``players`` = canonical
    ids within ``touch_distance_m`` of the ball at that frame, gated by ball height <=
    ``ball_height_max_m`` (no-op where ``z`` is NaN). Frames with no feasible player are dropped.
    """
    if frames.empty:
        return {}
    ball = _ball_kinematics(frames, params=params)
    if ball.empty:
        return {}

    ball_mask = _flag(frames["is_ball"])
    pl = frames.loc[~ball_mask, ["game_id", "period_id", "frame_id", "player_id", "x", "y"]].copy()
    pl = pl.dropna(subset=["x", "y", "player_id"])
    if pl.empty:
        return {}
    merged = pl.merge(
        ball[["game_id", "period_id", "frame_id", "ball_x", "ball_y", "ball_z"]],
        on=["game_id", "period_id", "frame_id"],
        how="inner",
    )
    if merged.empty:
        return {}
    dist = np.hypot(
        merged["x"].to_numpy(dtype=float) - merged["ball_x"].to_numpy(dtype=float),
        merged["y"].to_numpy(dtype=float) - merged["ball_y"].to_numpy(dtype=float),
    )
    merged["dist"] = dist
    zc = merged["ball_z"].to_numpy(dtype=float)
    z_ok = np.isnan(zc) | (zc <= params.ball_height_max_m)
    feas = merged.loc[(dist <= params.touch_distance_m) & z_ok].copy()
    # The feasible players' canonical ids in ONE pass per call (H15): `canonical_id_series` is
    # element-wise, so a frame's slice of this column holds the ids its rows would canonicalize to on their own.
    feas["_pcanon"] = canonical_id_series(feas["player_id"])
    feas_groups = group_rows(feas, ("game_id", "period_id", "frame_id"))
    mpd = merged.groupby(["game_id", "period_id", "frame_id"])["dist"].min().reset_index()
    mpd_lookup = {
        (canonical_id(g), int(p), int(f)): float(v)
        for g, p, f, v in zip(mpd["game_id"], mpd["period_id"], mpd["frame_id"], mpd["dist"], strict=True)
    }

    out: dict[tuple, list[Candidate]] = {}
    for (gid, pid), bgrp in ball.groupby(["game_id", "period_id"], sort=False):
        bgrp = bgrp.sort_values("frame_id", key=by_number)
        fids = numeric_key(bgrp["frame_id"]).to_numpy()
        accel = _known_accel(bgrp["ball_accel"].to_numpy(dtype=float))
        boundary = bgrp["boundary_dist"].to_numpy(dtype=float)
        gcanon = canonical_id(gid)
        pnum = int(pid)  # type: ignore[arg-type]  # groupby key Hashable (pandas-stubs)
        nearest = np.array([mpd_lookup.get((gcanon, pnum, int(f)), np.inf) for f in fids], dtype=float)
        boundary_pos = set(argrelextrema(boundary, np.less)[0].tolist())
        cand_pos: set[int] = set(boundary_pos)
        cand_pos.update(argrelextrema(nearest, np.less)[0].tolist())
        cand_pos.update(find_peaks(accel)[0].tolist())
        cands: list[Candidate] = []
        for i in sorted(cand_pos):
            fid = int(fids[i])
            sub = feas_groups.get(gid, pid, fid)
            players = tuple(sub["_pcanon"].tolist()) if len(sub) else ()
            # Player-touch candidates need a feasible player; boundary-local-min candidates are
            # kept regardless (they anchor the ball-out / goal virtual termination events, which
            # have no acting player). See _score's "out"/"goal" branch.
            if not players and i not in boundary_pos:
                continue
            cands.append(Candidate(gcanon, pnum, fid, players))
        if cands:
            out[(gcanon, pnum)] = cands
    return out


#: Per-(game, period) scoring lookups (built once by the assembler, threaded into ``_score``):
#: ``accel`` frame->ball acceleration; ``dist`` (frame, canon player)->player-ball distance;
#: ``frame_players`` frame->list of canon player ids present; ``player_team`` canon player->canon team;
#: ``boundary`` frame->ball distance to the nearest pitch line (used by the out/goal branch only).
_FrameLookups = namedtuple("_FrameLookups", "accel dist frame_players player_team boundary", defaults=(None,))


def _clip_linear(x: float, x0: float, x1: float) -> float:
    """Clipped linear map ``f(x; x0, x1)`` (spec 3.1 Eq. 2): 0 below x0, 1 above x1, linear between."""
    if x1 == x0:
        return 1.0 if x >= x1 else 0.0
    return float(min(1.0, max(0.0, (x - x0) / (x1 - x0))))


def _win_max_dist(lk: _FrameLookups, actor: str, lo: int, hi: int, fallback: float) -> float:
    """Max player-ball distance for ``actor`` over present frames in ``[lo, hi]`` (else ``fallback``)."""
    vals = [lk.dist[(fr, actor)] for fr in range(lo, hi + 1) if (fr, actor) in lk.dist]
    return max(vals) if vals else fallback


def _score(event, candidate: Candidate, lookups: _FrameLookups, *, params: ElasticSyncParams) -> float:
    """Pairwise event-candidate compatibility ``s(e, c) in [0, 1]`` (spec 3.1; scoring refined, ADR-093).

    Hard gate: 0.0 if the acting player is not among the candidate's feasible players ``P_c``.
    Category-dispatched WEIGHTED blend (``w_ba=0.6, w_pbd=1.6, w_kd=0.8, w_dyn=1.0``): proximity
    (s_PBD) is UP-weighted as the strongest true-touch localiser, while acceleration (s_BA) and
    kick-distance (s_KD) are DAMPENED because decoys (hard control touches, carries, bounces) inflate
    them. Outgoing/incoming carry a directional slope term (s_dyn) rewarding the ball DEPARTING
    (outgoing) or ARRIVING (incoming) across the touch -- separating the true touch from a
    stationary-carry decoy. The virtual ``out``/``goal`` termination events have no acting player and
    are scored purely by ball-to-boundary proximity.

    The weights + the directional term were derived by an OpenEvolve LLM code-search over this
    formulation on the WC2022 CC-BY 3-match corpus (ADR-093 / spec 16): vs the uniform-0.25 baseline
    they lift the white-box score-peak (0.728 -> 0.745) and W2 (0.856 -> 0.862) on ALL THREE folds
    without regressing the min-fold W2 or coverage. The blend of clipped-linear [0,1] terms with
    positive weights keeps ``s`` in [0, 1].
    """
    tc = int(candidate.frame_id)
    touch = params.touch_distance_m

    if event.category in ("out", "goal"):
        bd = (lookups.boundary or {}).get(tc)
        return 0.0 if bd is None else 1.0 - _clip_linear(bd, 0.0, touch)

    actor = canonical_id(event.player_id)
    if not isinstance(actor, str) or actor not in candidate.players:
        return 0.0
    h_frames = max(1, round(params.slope_window_seconds * _rate(params)))
    h = params.slope_window_seconds

    s_ba = _clip_linear(lookups.accel.get(tc, 0.0), 0.0, params.accel_clip_max)
    d_tc = lookups.dist.get((tc, actor), touch)
    s_pbd = 1.0 - _clip_linear(d_tc, 0.0, touch)

    # Evolve-derived weights (ADR-093): up-weight proximity (the cleanest true-touch cue), dampen
    # accel + kick-distance (decoys inflate them). See the module/function attribution above.
    w_ba, w_pbd, w_kd, w_dyn = 0.6, 1.6, 0.8, 1.0
    w_sum = w_ba + w_pbd + w_kd + w_dyn

    if event.category == "outgoing":
        s_kd = _clip_linear(_win_max_dist(lookups, actor, tc, tc + h_frames, d_tc), 0.0, touch)
        v_pre = (d_tc - lookups.dist.get((tc - h_frames, actor), d_tc)) / h
        s_pbds = 1.0 - _clip_linear(v_pre, 0.0, params.slope_clip_mps)
        # directional: at the true outgoing touch the ball is close AND about to leave -> reward the
        # forward-window departure slope, separating it from a stationary-carry decoy.
        v_after = (lookups.dist.get((tc + h_frames, actor), d_tc) - d_tc) / h
        s_leave = _clip_linear(v_after, 0.0, params.slope_clip_mps)
        s_dyn = 0.5 * (s_pbds + s_leave)
        return (w_ba * s_ba + w_pbd * s_pbd + w_kd * s_kd + w_dyn * s_dyn) / w_sum
    if event.category == "incoming":
        s_kd = _clip_linear(_win_max_dist(lookups, actor, tc - h_frames, tc, d_tc), 0.0, touch)
        v_post = (lookups.dist.get((tc + h_frames, actor), d_tc) - d_tc) / h
        s_pbds = _clip_linear(v_post, -params.slope_clip_mps, 0.0)
        # directional: at the true incoming touch the ball is close AND was arriving -> reward the
        # backward-window approach slope, separating it from a following carry/control decoy.
        v_before = (d_tc - lookups.dist.get((tc - h_frames, actor), d_tc)) / h
        s_arrive = _clip_linear(-v_before, 0.0, params.slope_clip_mps)
        s_dyn = 0.5 * (s_pbds + s_arrive)
        return (w_ba * s_ba + w_pbd * s_pbd + w_kd * s_kd + w_dyn * s_dyn) / w_sum
    # minor (contested): symmetric kick distance + nearest-opponent proximity
    s_kd = _clip_linear(_win_max_dist(lookups, actor, tc - h_frames, tc + h_frames, d_tc), 0.0, touch)
    actor_team = lookups.player_team.get(actor)
    opp_dists = [
        lookups.dist.get((tc, q), touch)
        for q in lookups.frame_players.get(tc, ())
        if lookups.player_team.get(q) != actor_team
    ]
    min_opp = min(opp_dists) if opp_dists else touch
    s_od = 1.0 - _clip_linear(min_opp, 0.0, touch)
    return (w_ba * s_ba + w_pbd * s_pbd + w_kd * s_kd + w_dyn * s_od) / w_sum


#: An event in the alignment sequence. Virtual termination events carry ``action_id = pd.NA`` and
#: ``kind != "real"``. ``category`` is the scoring category ("outgoing"/"incoming"/"minor" for real
#: events + receptions, "out"/"goal" for the ball-boundary termination events).
Event = namedtuple("Event", "action_id player_id category kind expected_time")

#: SPADL type_name -> ELASTIC scoring category (spec section 7). Set-pieces use the "outgoing"
#: composition. ``dribble`` (synthetic carry) and ``non_action``/cards map to None (excluded).
_OUTGOING_TYPES = frozenset(
    {
        "pass",
        "cross",
        "shot",
        "shot_freekick",
        "clearance",
        "take_on",
        "keeper_punch",
        "throw_in",
        "freekick_crossed",
        "freekick_short",
        "corner_crossed",
        "corner_short",
        "goalkick",
        "shot_penalty",
    }
)
_INCOMING_TYPES = frozenset({"interception", "keeper_save", "keeper_claim", "keeper_pick_up"})
_MINOR_TYPES = frozenset({"foul", "tackle", "bad_touch"})
#: A following action of one of these types means the ball went out of play before it (spec section 7).
_OUT_TRIGGER_TYPES = frozenset({"throw_in", "goalkick", "corner_crossed", "corner_short"})


def _map_category(type_name) -> str | None:
    """SPADL ``type_name`` -> scoring category, or None if the event is not a ball touch (spec 7)."""
    if type_name in _OUTGOING_TYPES:
        return "outgoing"
    if type_name in _INCOMING_TYPES:
        return "incoming"
    if type_name in _MINOR_TYPES:
        return "minor"
    return None


def _virtual_between(cur, nxt) -> Event | None:
    """The virtual termination event to insert between consecutive real events, or None (spec 7).

    No virtual goal event, for any input (owner ruling 139): its end frame came seconds late with full confidence.
    The measured repair sets the end frames of the ball-out and goal terminations after the solve, at the ball's
    leaving frame (``_end_terminations``); the scorer's out/goal branch serves the ball-out event only."""
    et = (float(cur.time_seconds) + float(nxt.time_seconds)) / 2.0
    if getattr(nxt, "type_name", None) in _OUT_TRIGGER_TYPES:
        return Event(pd.NA, cur.player_id, "out", "out", et)
    same_possession = getattr(cur, "possession_id", None) == getattr(nxt, "possession_id", None)
    if (
        same_possession
        and pd.notna(cur.player_id)
        and pd.notna(nxt.player_id)
        and not same_id(cur.player_id, nxt.player_id)
    ):
        # reception ("control"): scored as the NEXT actor receiving the ball (incoming).
        return Event(pd.NA, nxt.player_id, "incoming", "reception", et)
    return None


def _enrich_events(actions_period: pd.DataFrame, *, params: ElasticSyncParams | None = None) -> list[Event]:
    """Enrich a period's chronological, possession-tagged SPADL actions with virtual termination
    events (reception / out; no goal event: owner ruling 139), returning the alternating sequence (spec 2.1 / 7).

    ``actions_period`` must carry ``action_id``, ``player_id``, ``type_name``, ``possession_id``,
    ``time_seconds``.
    Excluded types (``_map_category`` None) are dropped. ``params`` is accepted for call-site uniformity (unused here).
    """
    del params  # accepted for a uniform engine call signature; enrichment has no thresholds
    # One read of the column (ADR-141): the casts below then work on floats.
    actions_period = float_columns(actions_period, "time_seconds")
    reals = [r for r in actions_period.itertuples() if _map_category(getattr(r, "type_name", None)) is not None]
    events: list[Event] = []
    for k, r in enumerate(reals):
        events.append(
            Event(
                int(r.action_id),  # type: ignore[arg-type]  # itertuples attr typed Scalar; pandas-stubs limitation
                r.player_id,
                _map_category(r.type_name),
                "real",
                float(r.time_seconds),  # type: ignore[arg-type]  # itertuples attr typed Scalar; pandas-stubs limitation
            )
        )
        if k + 1 < len(reals):
            virt = _virtual_between(r, reals[k + 1])
            if virt is not None:
                events.append(virt)
    return events


def _nw_fill_numpy(sm: np.ndarray, ge: float, gc: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """The DP table ``F`` (Eq. 14) and the back-pointers of the extended Needleman-Wunsch fill: the numpy reference of
    the numba kernel ``_elastic_sync_numba._nw_fill_numba`` (the same additions and comparisons, so the two tables
    are bit-identical)."""
    m, n = sm.shape
    neg = float("-inf")
    dp = np.full((m + 1, n + 1), neg, dtype=float)  # DP table F in Eq. 14
    # move codes: 0 none, 1 diag-match, 2 candidate-gap, 3 event-gap, 4 down-match
    bp = np.zeros((m + 1, n + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 and j == 0:
                continue
            best = neg
            move = 0
            # gaps first so a tie prefers NOT matching (the s<=0 case stays unmatched)
            if j > 0:
                v = dp[i, j - 1] + gc
                if v > best:
                    best, move = v, 2
            if i > 0:
                v = dp[i - 1, j] + ge
                if v > best:
                    best, move = v, 3
            if i > 0 and j > 0:
                v = dp[i - 1, j - 1] + sm[i - 1, j - 1]
                if v > best:
                    best, move = v, 1
                v = dp[i - 1, j] + sm[i - 1, j - 1] + r  # down-match: c_j serves e_{i-1} and e_i
                if v > best:
                    best, move = v, 4
            dp[i, j] = best
            bp[i, j] = move
    return dp, bp


def _nw_fill(sm: np.ndarray, ge: float, gc: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """The Needleman-Wunsch fill: the numba kernel, unless ``SILLY_KICKS_ELASTIC_SYNC_FORCE_NUMPY=1`` selects the
    numpy reference (numba is core; a missing numba raises, never a silent fallback; H15)."""
    from silly_kicks import _numba_dispatch

    if not _numba_dispatch.use_numba("ELASTIC_SYNC"):
        return _nw_fill_numpy(sm, ge, gc, r)
    kernel = _numba_dispatch.import_kernels("silly_kicks.tracking._elastic_sync_numba")._nw_fill_numba
    return kernel(sm, float(ge), float(gc), float(r))


def _needleman_wunsch(score_matrix: np.ndarray, *, params: ElasticSyncParams) -> list[int | None]:
    """Extended Needleman-Wunsch alignment (spec 3.1 Eq. 14) of ``m`` events to ``n`` candidates.

    ``score_matrix[i, j]`` is ``s(e_i, c_j) in [0, 1]``. Returns a length-``m`` list mapping each
    event to a candidate column index, or ``None`` where the event is gapped (unmatched). Moves:
    diag-match, candidate-gap (g_c), event-gap (g_e), and the down-match (a candidate serving two
    consecutive events at cost ``repeat_penalty``). Order-preserving by construction. Ties prefer
    gaps over matches, so a zero-information (s<=0) match is left unmatched rather than fabricated.
    """
    sm = np.ascontiguousarray(score_matrix, dtype=float)
    m, n = sm.shape
    if m == 0:
        return []
    _dp, bp = _nw_fill(sm, params.event_gap_penalty, params.candidate_gap_penalty, params.repeat_penalty)
    assign: list[int | None] = [None] * m
    i, j = m, n
    while i > 0 or j > 0:
        move = int(bp[i, j])
        if move == 1:  # diag-match: e_i <-> c_j
            assign[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif move == 2:  # candidate-gap
            j -= 1
        elif move == 3:  # event-gap
            i -= 1
        elif move == 4:  # down-match: e_i <-> c_j (j unchanged; c_j reused)
            assign[i - 1] = j - 1
            i -= 1
        elif i > 0:  # move == 0 only at an edge; step toward the origin
            i -= 1
        else:
            j -= 1
    return assign


def _fit_frame_time_relationship(
    frames: pd.DataFrame,
) -> dict[tuple, tuple[float, float]]:
    """Per-(game_id, period_id) linear fit ``frame_id ~= slope * time + intercept``.

    fps is constant, so ``frame_id`` is linear in ``time_seconds``. Deriving the
    fit from the frames' own ``(frame_id, time_seconds)`` pairs handles both
    0-based providers (Metrica/StatsBomb, where ``frame_id == time * rate``) and
    native-frame-numbered providers (IDSSE/Sportec, where ``frame_id`` is offset
    from 0 — e.g. period 1 from 10000). Groups lacking >=2 distinct usable
    ``time_seconds`` values are omitted; the caller falls back to
    ``time * frame_rate`` for those.

    Returns
    -------
    dict
        Maps ``(canonical game id, period number)``, the key of the candidate frames, to ``(slope, intercept)``.
    """
    fits: dict[tuple, tuple[float, float]] = {}
    if "time_seconds" not in frames.columns:
        return fits

    for (gid, pid), grp in frames.groupby(["game_id", "period_id"]):
        pairs = grp[["frame_id", "time_seconds"]].dropna().drop_duplicates()
        if len(pairs) < 2:
            continue
        t = np.asarray(pairs["time_seconds"].values, dtype=np.float64)
        f = np.asarray(pairs["frame_id"].values, dtype=np.float64)
        if float(np.ptp(t)) < 1e-9:
            continue  # degenerate (no time spread) -> caller falls back
        slope, intercept = np.polyfit(t, f, 1)
        if abs(slope) < 1e-9:
            continue
        # the candidates' key: a game or period spelled one way here and another in the actions is one key (ADR-019)
        fits[(canonical_id(gid), int(pid))] = (float(slope), float(intercept))  # type: ignore[arg-type]

    return fits


#: Candidate-window half-margin (s) around an episode's event time span; covers the provider
#: misalignment the sync must correct. Wide enough for the observed offsets, narrow enough to keep
#: each episode's DP small.
_WINDOW_MARGIN_SECONDS = 5.0
#: An action with no frame of its period within this many seconds of its time is not covered by the frames (ADR-147).
#: Basis: on the full frames of the 48 matches of the standing sample, no DFL or SkillCorner action lies farther from
#: a frame of its period, and 21 Gradient Sports actions do (each outside the frames, none linked).
_COVER_SECONDS = 1.0

_ALIGN_COLUMNS = pd.Index(
    [
        "action_id",
        "elastic_frame_id",
        "elastic_confidence",
        "elastic_error_seconds",
        "elastic_receive_frame_id",
        "elastic_receive_confidence",
        "elastic_receive_error_seconds",
    ]
)


def _empty_alignment() -> pd.DataFrame:
    df = pd.DataFrame(columns=_ALIGN_COLUMNS)
    df["action_id"] = df["action_id"].astype("int64")
    for c in ("elastic_frame_id", "elastic_receive_frame_id"):
        df[c] = df[c].astype("Int64")
    for c in (
        "elastic_confidence",
        "elastic_error_seconds",
        "elastic_receive_confidence",
        "elastic_receive_error_seconds",
    ):
        df[c] = df[c].astype("float64")
    return df


def _build_frame_lookups(frames: pd.DataFrame, *, params: ElasticSyncParams) -> dict[tuple, _FrameLookups]:
    """Per-(canonical game_id, period_id) :class:`_FrameLookups` for ``_score`` (built once/match)."""
    ball = _ball_kinematics(frames, params=params)
    out: dict[tuple, _FrameLookups] = {}
    if ball.empty:
        return out
    ball_mask = _flag(frames["is_ball"])
    pl = frames.loc[~ball_mask, ["game_id", "period_id", "frame_id", "player_id", "team_id", "x", "y"]].copy()
    pl = pl.dropna(subset=["x", "y", "player_id"])
    merged = pl.merge(
        ball[["game_id", "period_id", "frame_id", "ball_x", "ball_y"]],
        on=["game_id", "period_id", "frame_id"],
        how="inner",
    )
    if not merged.empty:
        merged["dist"] = np.hypot(
            merged["x"].to_numpy(dtype=float) - merged["ball_x"].to_numpy(dtype=float),
            merged["y"].to_numpy(dtype=float) - merged["ball_y"].to_numpy(dtype=float),
        )
        merged["pcanon"] = canonical_id_series(merged["player_id"])
        merged["tcanon"] = canonical_id_series(merged["team_id"])
    merged_groups = group_rows(merged, ("game_id", "period_id")) if not merged.empty else None

    for (gid, pid), bgrp in ball.groupby(["game_id", "period_id"], sort=False):
        gcanon = canonical_id(gid)
        pnum = int(pid)  # type: ignore[arg-type]  # groupby key Hashable (pandas-stubs)
        known = _known_accel(bgrp["ball_accel"].to_numpy(dtype=float))
        accel = {int(f): float(a) for f, a in zip(bgrp["frame_id"], known, strict=True)}
        boundary = {int(f): float(b) for f, b in zip(bgrp["frame_id"], bgrp["boundary_dist"], strict=True)}
        dist: dict[tuple, float] = {}
        frame_players: dict[int, list] = {}
        player_team: dict = {}
        mg = merged_groups.get(gid, pid) if merged_groups is not None else None
        if mg is not None and len(mg):
            # The rows' values as Python scalars in one pass each: the frame as an int, the distance as a
            # float, the canonical ids as they are; then the maps from them (a repeated key keeps its last value,
            # each frame's players keep their row order).
            frames_i = mg["frame_id"].to_numpy().astype(np.int64).tolist()
            players_c = mg["pcanon"].tolist()
            dist = dict(
                zip(zip(frames_i, players_c, strict=True), mg["dist"].to_numpy(dtype=float).tolist(), strict=True)
            )
            player_team = dict(zip(players_c, mg["tcanon"].tolist(), strict=True))
            for fi, pc in zip(frames_i, players_c, strict=True):
                frame_players.setdefault(fi, []).append(pc)
        out[(gcanon, pnum)] = _FrameLookups(accel, dist, frame_players, player_team, boundary)
    return out


def _ensure_type_name(actions: pd.DataFrame) -> pd.DataFrame:
    """Guarantee a ``type_name`` column (deriving from ``type_id`` if needed)."""
    if "type_name" in actions.columns:
        return actions
    if "type_id" in actions.columns:
        id2name = spadlconfig.actiontypes_df().set_index("type_id")["type_name"]
        out = actions.copy()
        out["type_name"] = out["type_id"].map(id2name)
        return out
    raise KeyError("align_events_to_frames requires a 'type_name' or 'type_id' column on actions")


def _partition_episodes(events: list[Event], real_possessions: list) -> list[list[Event]]:
    """Split the enriched sequence into per-possession episodes; a trailing out/goal virtual event
    stays with the episode it terminates (it is emitted before the next possession's first real event)."""
    episodes: list[list[Event]] = []
    cur: list[Event] = []
    cur_poss: object = object()  # sentinel distinct from any real possession_id
    ri = 0
    for ev in events:
        if ev.kind == "real":
            poss = real_possessions[ri]
            ri += 1
            if cur and poss != cur_poss:
                episodes.append(cur)
                cur = []
            cur_poss = poss
        cur.append(ev)
    if cur:
        episodes.append(cur)
    return episodes


def _aligned_error(frame: int, expected_time: float, fit, params: ElasticSyncParams) -> float:
    """|aligned frame time - the action's nominal time| (the provider misalignment the sync corrects)."""
    if fit is not None:
        slope, intercept = fit
        aligned = (frame - intercept) / slope if slope else float(frame) / _rate(params)
    else:
        aligned = float(frame) / _rate(params)
    return abs(aligned - expected_time)


def _end_terminations(agrp: pd.DataFrame, start: dict, receive: dict, boundary, slope, intercept, margin) -> None:
    """Set the end frames of one period's ball-out and goal terminations in ``receive`` after its solve (``start`` is
    only read): the ball's first leaving frame in the termination's window, with confidence 1.0 and error NaN, or no
    end frame. The rule in full (the terminations, the window, the outcomes, the scale): ADR-093."""
    reals = agrp[[_map_category(t) is not None for t in agrp["type_name"]]]
    ids, types = reals["action_id"].astype(int).tolist(), reals["type_name"].tolist()
    times, scored = float_values(reals["time_seconds"]), (goal_mask(reals) | owngoal_mask(reals)).to_numpy()
    next_start: list = [None] * (len(ids) + 1)  # the start frame of the first real event at or after i that has one
    for i in range(len(ids) - 1, -1, -1):
        next_start[i] = start[ids[i]][0] if ids[i] in start else next_start[i + 1]
    for i in range(len(ids)):  # the last real event of its period: its window ends at its start frame + margin
        if (i + 1 == len(ids) or types[i + 1] not in _OUT_TRIGGER_TYPES) and not scored[i]:
            continue
        receive.pop(ids[i], None)  # a termination's end frame is the ball's leaving frame or none
        nxt = slope * times[i + 1] + intercept if i + 1 < len(ids) else start.get(ids[i], (np.nan,))[0]
        expected = nxt + margin
        bounds = [b for b in (next_start[i + 1], expected) if b is not None and np.isfinite(b)]
        if ids[i] not in start or not bounds:
            continue
        lo, hi = start[ids[i]][0], int(min(bounds))
        f = next((f for f in range(lo + 1, hi + 1) if boundary.get(f, 1.0) <= 0.0 < boundary.get(f - 1, -1.0)), None)
        if f is not None:  # a missing frame or ball row reads as no pair, so no leaving frame is read across a gap
            receive[ids[i]] = (f, 1.0, float("nan"))


def _inplay_segments(frames: pd.DataFrame) -> dict[tuple, np.ndarray]:
    """Per ``(canonical game_id, period_id)`` maximal ``ball_state=="alive"`` run time intervals.

    The paper's alignment episodes are *consecutive in-play frames* (arXiv:2608.30227), NOT
    ``spadl.add_possessions`` possessions. Returns a dict mapping ``(canonical game_id, period_id)``
    to a float ``(k, 2)`` array of ``[time_lo, time_hi]`` for each maximal run of consecutive alive
    frames (sorted by ``frame_id``). A group with no alive frame is omitted; missing ``ball_state``
    or an empty frame set yields ``{}``. ``ball_state`` is frame-level, so the value is taken once
    per ``frame_id``.
    """
    out: dict[tuple, np.ndarray] = {}
    if frames.empty or "ball_state" not in frames.columns:
        return out
    # The columns that the runs read, with the time read once (ADR-141): each group takes its rows of them.
    work = frames[["game_id", "period_id", "frame_id", "ball_state"]].assign(
        time_seconds=float_values(frames["time_seconds"])
    )
    for (gid, pid), grp in work.groupby(["game_id", "period_id"], sort=False):
        per_frame = grp.drop_duplicates("frame_id")
        per_frame = per_frame.iloc[np.argsort(numeric_key(per_frame["frame_id"]).to_numpy(), kind="stable")]
        alive = (per_frame["ball_state"] == "alive").to_numpy()
        if not alive.any():
            continue
        times = per_frame["time_seconds"].to_numpy()
        pos = np.flatnonzero(alive)
        # split the alive positions into maximal runs of consecutive frames (a dead frame, which is
        # absent from ``pos``, leaves a gap > 1 between adjacent alive positions).
        splits = np.flatnonzero(np.diff(pos) > 1) + 1
        runs = np.split(pos, splits)
        out[(canonical_id(gid), int(pid))] = np.array(  # type: ignore[arg-type]  # groupby key Hashable
            [[times[r[0]], times[r[-1]]] for r in runs], dtype=np.float64
        )
    return out


def _frame_seconds(frames: pd.DataFrame, *, clocks: dict[tuple, _Clock]) -> pd.DataFrame:
    """Each second ``frame_t`` that a frame of a game ``g`` and a period ``p`` has. Frames with no ``time_seconds`` give
    ``frame_id / rate``, with the rate of their game and period (``clocks``, ADR-148), the fallback of the alignment."""
    # One game spelled two ways is one game (ADR-019): the frames are keyed by the canonical game id.
    held = pd.DataFrame(
        {
            "g": canonical_id_series(frames["game_id"]).reset_index(drop=True),
            "p": float_values(frames["period_id"]),
        }
    )
    if "time_seconds" in frames.columns:
        held["frame_t"] = float_values(frames["time_seconds"])
    else:
        rate = np.full(len(frames), np.nan)
        for gp, rows in held.groupby(["g", "p"], sort=False).indices.items():
            gid, pid = gp  # type: ignore[misc]  # groupby key Hashable (pandas-stubs)
            rate[rows] = clocks[(gid, int(pid))].rate
        held["frame_t"] = float_values(frames["frame_id"]) / rate
    return held.dropna().drop_duplicates()


def _covered(actions: pd.DataFrame, frames: pd.DataFrame, *, clocks: dict[tuple, _Clock]) -> np.ndarray:
    """Whether a frame of the action's game and period lies within ``_COVER_SECONDS`` of its time (ADR-147).

    An action that the frames do not cover (outside them, or in a hole) is no event of the alignment: it gets no frame,
    and it is no neighbour. An action with no time, or with no frame of its game and period, is not covered.
    """
    held = _frame_seconds(frames, clocks=clocks)
    asked = pd.DataFrame(
        {
            "g": canonical_id_series(actions["game_id"]).reset_index(drop=True),
            "p": float_values(actions["period_id"]),
            "t": float_values(actions["time_seconds"]),
            "row": np.arange(len(actions)),
        }
    ).dropna()
    nearest = pd.merge_asof(
        asked.sort_values("t", kind="stable"),
        held.sort_values("frame_t", kind="stable"),
        left_on="t",
        right_on="frame_t",
        by=["g", "p"],
        direction="nearest",
    )
    gap = (nearest["t"] - nearest["frame_t"]).abs().to_numpy()  # NaN where the game and period have no frame
    out = np.zeros(len(actions), dtype=bool)
    out[nearest["row"].to_numpy()] = gap <= _COVER_SECONDS
    return out


def _assign_segments(times: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Nearest alive-segment index per time (spec §3.1 in-play episode assignment).

    ``segments`` is a sorted, non-overlapping ``(k, 2)`` array of ``[time_lo, time_hi]``. A time
    inside a segment maps to that segment; a time in a dead span / outside every segment maps to the
    nearest segment by boundary distance. Empty ``segments`` -> all zeros (one implicit episode).
    Nearest-by-time is monotone in a sorted ``times``, so episode ids are non-decreasing along the
    chronological action order the assembler scores on.
    """
    n = len(times)
    if len(segments) == 0:
        return np.zeros(n, dtype=np.int64)
    lo = segments[:, 0][None, :]
    hi = segments[:, 1][None, :]
    t = np.asarray(times, dtype=np.float64)[:, None]
    inside = (t >= lo) & (t <= hi)
    dist = np.where(inside, 0.0, np.minimum(np.abs(t - lo), np.abs(t - hi)))
    return np.argmin(dist, axis=1).astype(np.int64)


def _inplay_episode_ids(actions: pd.DataFrame, frames: pd.DataFrame, *, params: ElasticSyncParams) -> pd.Series:
    """Per-action episode id = the nearest ``ball_state=="alive"`` segment (spec §3.1 / §7).

    Replaces ``add_possessions`` as the episode/partition key: the paper's episodes are consecutive
    in-play frames, and the "control (reception)" virtual event fires for same-*episode*
    different-player actions, so this id feeds BOTH ``_partition_episodes`` and ``_virtual_between``.
    A ``(game, period)`` with no alive segment (or absent from ``frames``) maps all its actions to
    episode 0. The returned Series is index-aligned to ``actions``.
    """
    del params  # episodes come from ball_state directly; accepted for call-site uniformity
    segs = _inplay_segments(frames)
    ids = np.zeros(len(actions), dtype=np.int64)
    if segs and not actions.empty and "time_seconds" in actions.columns:
        # reset to a positional RangeIndex so group -> positions is robust to a non-unique caller
        # index; iterate the groupby directly (the file's idiom -- ``.indices`` types its key as a
        # bare Hashable, which does not unpack).
        a = actions.reset_index(drop=True)
        a_times = float_values(a["time_seconds"])  # read once (ADR-141); each group takes its rows by position
        for (gid, pid), grp in a.groupby(["game_id", "period_id"], sort=False):
            s = segs.get((canonical_id(gid), int(pid)))  # type: ignore[arg-type]  # groupby key Hashable
            if s is None or len(s) == 0:
                continue
            pos = np.asarray(grp.index, dtype=np.intp)
            ids[pos] = _assign_segments(a_times[pos], s)
    return pd.Series(ids, index=actions.index, dtype="int64")


def _agreed_links(places: Sequence[dict[int, tuple]]) -> dict[int, tuple]:
    """The links whose frame is the same at each place. A confidence or an error that differs is missing."""
    out = {}
    for aid in places[0]:
        if not all(aid in links for links in places):
            continue
        frame, *rest = (set(values) for values in zip(*(links[aid] for links in places), strict=True))
        if len(frame) == 1:
            out[aid] = (*frame, *(value.pop() if len(value) == 1 else np.nan for value in rest))
    return out


def _align_periods(
    work: pd.DataFrame, frames: pd.DataFrame, *, clocks, candidates, lookups, fits, params
) -> dict[tuple, tuple[dict, dict]]:
    """The start link and the reception link of each action of ``work`` that has one, for each game and period. Each
    action has a time here (:func:`align_events_to_frames` places those with none)."""
    # Episodes = consecutive in-play (ball_state=="alive") segments (arXiv:2608.30227), assigned via
    # _inplay_episode_ids and carried on ``possession_id`` so both the episode partition
    # (_partition_episodes) and the same-episode reception rule (_virtual_between) key on it. The
    # copy guards the caller's DataFrame (ADR-033).
    # An action that the frames do not cover is no event of the alignment (ADR-147): no frame, no neighbour.
    work = work[_covered(work, frames, clocks=clocks)].copy()
    work["possession_id"] = _inplay_episode_ids(work, frames, params=params)
    out: dict[tuple, tuple[dict, dict]] = {}
    for (gid, pid), agrp in work.groupby(["game_id", "period_id"], sort=False):
        gp = (canonical_id(gid), int(pid))  # type: ignore[arg-type]  # groupby key Hashable (pandas-stubs)
        cand_list = candidates.get(gp)
        lk = lookups.get(gp)
        if not cand_list or lk is None:
            continue
        fit = fits.get(gp)
        # The rate of this game and period, for each reader below (ADR-148).
        rate = clocks[gp].rate
        gp_params = replace(params, frame_rate=rate)
        margin = rate * _WINDOW_MARGIN_SECONDS
        slope = fit[0] if fit is not None else rate
        intercept = fit[1] if fit is not None else 0.0

        agrp = agrp.sort_values(["time_seconds", "action_id"], key=by_number)
        events = _enrich_events(agrp, params=params)
        real_poss = [
            getattr(r, "possession_id", 0)
            for r in agrp.itertuples()
            if _map_category(getattr(r, "type_name", None)) is not None
        ]
        episodes = _partition_episodes(events, real_poss)
        start, receive = out[gp] = ({}, {})
        cand_frames = np.array([c.frame_id for c in cand_list], dtype=np.int64)

        for ep in episodes:
            times = [ev.expected_time for ev in ep]
            f_lo = slope * min(times) + intercept - margin
            f_hi = slope * max(times) + intercept + margin
            lo = int(np.searchsorted(cand_frames, f_lo, side="left"))
            hi = int(np.searchsorted(cand_frames, f_hi, side="right"))
            ep_cands = cand_list[lo:hi]
            if not ep_cands:
                continue
            sm = np.array([[_score(ev, c, lk, params=gp_params) for c in ep_cands] for ev in ep], dtype=float)
            if sm.size == 0:
                continue
            assign = _needleman_wunsch(sm, params=params)
            for k, ci in enumerate(assign):
                if ci is None:
                    continue
                conf = float(sm[k, ci])
                if conf < params.min_confidence:
                    continue
                ev = ep[k]
                frame = int(ep_cands[ci].frame_id)
                err = _aligned_error(frame, ev.expected_time, fit, gp_params)
                if ev.kind == "real":
                    start[int(ev.action_id)] = (frame, round(conf, 4), round(err, 4))
                elif k > 0 and ep[k - 1].kind == "real":
                    receive[int(ep[k - 1].action_id)] = (frame, round(conf, 4), round(err, 4))
        _end_terminations(agrp, start, receive, lk.boundary or {}, slope, intercept, margin)
    return out


def align_events_to_frames(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    params: ElasticSyncParams | None = None,
    _candidates: dict[tuple, list] | None = None,
) -> pd.DataFrame:
    """ELASTIC v2 alignment: each action's start (and reception/termination) frame with confidence.

    Global, order-preserving extended-Needleman-Wunsch alignment (Kim et al. 2026) between the
    virtual-termination-enriched SPADL event sequence and sparse ball-touch candidate frames, run
    per possession-episode. Requires continuous tracking with player identity + ``team_id`` (for
    possession); SB360 freeze-frames are not supported.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions with ``action_id``, ``game_id``, ``period_id``, ``time_seconds``,
        ``player_id``, ``team_id``, and ``type_id`` or ``type_name``.
    frames : pd.DataFrame
        Long-form tracking frames.
    params : ElasticSyncParams or None
        Algorithm parameters.

    Returns
    -------
    pd.DataFrame
        Columns: ``action_id``, ``elastic_frame_id``, ``elastic_confidence``,
        ``elastic_error_seconds``, ``elastic_receive_frame_id``, ``elastic_receive_confidence``,
        ``elastic_receive_error_seconds``. One row per action that matched a start or a reception;
        unmatched actions are absent (callers left-merge and NaN-fill).

    Notes
    -----
    A game spelled two ways (``7`` and ``"7"``) in the actions or the frames is one game (ADR-019). An
    action with no ``action_id``, or with no frame of its game and period within
    1.0 s of its time (ADR-147), is no event of the alignment: it gets no frame, and it is no neighbour of the
    other actions. So an action outside the frames, or in a hole of them, moves no other link. On
    the full frames of the 48 matches of the standing sample this changes 0 links. Within 30 s of
    an edge of the frames a link can still differ from the link that more frames give.

    An action with no time lies between the actions beside it (ADR-141). Its period is aligned three times, with the
    action at its earliest second, in the middle and at its latest one. A row keeps a frame that the three give; else
    it has no frame and no confidence. An error in seconds that differs is missing. With no action after it, it can
    also be after the last frame, so it has no frame itself. Three places show that the alignment agrees there. They
    do not prove it for each second between them.

    The episodes are the runs of frames whose ``ball_state`` is ``"alive"``. A period with no such frame is one
    episode: each of its actions gets episode 0. The bridge frames of SkillCorner and Gradient Sports hold no ball
    state, so each of their periods is one episode, as with the stored frames of 4.157.0, which said ``"alive"``
    on each row. On the standing sample, with the frames of this release, 1,758 of 44,132 links of these two providers
    lie more than 5 s from the provider's own time, and 8 more at 5.0 s exactly: SkillCorner 992 of 32,934, and the 8
    (the largest 404.8 s), Gradient Sports 766 of 11,198 (the largest 174.875 s).

    Examples
    --------
    Align a match's actions to frames (start + reception) via ELASTIC-NW::

        result = align_events_to_frames(actions, frames)
        result.columns.tolist()
        # ['action_id', 'elastic_frame_id', 'elastic_confidence', 'elastic_error_seconds',
        #  'elastic_receive_frame_id', 'elastic_receive_confidence', 'elastic_receive_error_seconds']
    """
    from silly_kicks.tracking.schema import POSITIONAL_ONLY
    from silly_kicks.tracking.utils import validate_velocity_regime

    if params is None:
        params = ElasticSyncParams()
    if actions.empty or frames.empty:
        return _empty_alignment()

    # ELASTIC-NW requires CONTINUOUS tracking: candidate detection needs a ball TRAJECTORY sampled
    # densely over time. Freeze-frame providers (StatsBomb-360) declare themselves
    # velocity-unavailable-BY-DESIGN (the POSITIONAL_ONLY regime) -- a single snapshot per event, no
    # trajectory -- so there is nothing to synchronise. Return an honest empty alignment rather than
    # fabricate one from disconnected snapshots (ADR-063 discipline: a DECLARED-unavailable regime
    # degrades honestly, it does not crash a mixed-provider pipeline). NOTE this gates on
    # velocity-unavailable-BY-DESIGN, not on velocity absence per se: a velocity-less but CONTINUOUS
    # provider is VELOCITY_MISSING (not POSITIONAL_ONLY) and DOES run here, because the engine derives
    # acceleration from positions and never reads vx/vy.
    # on_mismatch="ignore": READ the regime, never raise. A VELOCITY_MISSING frame set (continuous
    # positions, vx/vy not derived) is FINE for elastic (it uses positions, not velocity), so the
    # default raise-on-VELOCITY_MISSING must not fire here; only the declared POSITIONAL_ONLY
    # freeze-frame regime causes a refusal.
    if validate_velocity_regime(frames, on_mismatch="ignore").regime == POSITIONAL_ONLY:
        return _empty_alignment()
    # One game spelled two ways is one game (ADR-019): the engine reads the canonical game id of both inputs. The
    # result holds no game id, so no spelling of the caller is lost.
    actions = actions.assign(game_id=canonical_id_series(actions["game_id"]).to_numpy(dtype=object))
    frames = frames.assign(game_id=canonical_id_series(frames["game_id"]).to_numpy(dtype=object))

    # ``_candidates`` (private) lets a caller that already ran _detect_candidate_frames (e.g.
    # link_actions_to_frames_elastic, which needs them for n_candidate_frames) thread them in to avoid
    # a second full-frame detection pass -- byte-identical to detecting here (same call, same params).
    # The clock of each game and period: a given rate that contradicts the frames, or frames with no rate, are
    # refused here, before any work (ADR-148).
    clocks = _period_clocks(frames, params)
    candidates = _candidates if _candidates is not None else _detect_candidate_frames(frames, params=params)
    if not candidates:
        return _empty_alignment()
    lookups = _build_frame_lookups(frames, params=params)
    fits = _fit_frame_time_relationship(frames)

    work = _ensure_type_name(actions)
    keyed = work["action_id"].notna().to_numpy()  # an action with no action_id is no event: its row would have no key
    first, last = time_range(work)
    place, period = _places(work), float_values(work["period_id"])
    opened = np.isin(place, place[keyed & (first < last)])  # the periods with an action with no time (ADR-141)

    def links_at(at: np.ndarray, rows: np.ndarray, seen: pd.DataFrame) -> dict[tuple, tuple[dict, dict]]:
        rows = rows & keyed & np.isfinite(at)  # an action after the last frame is no event
        placed = work[rows].assign(time_seconds=at[rows])
        return _align_periods(
            placed, seen, clocks=clocks, candidates=candidates, lookups=lookups, fits=fits, params=params
        )

    links = links_at(first, ~opened, frames)
    if opened.any():
        seen = frames[np.isin(float_values(frames["period_id"]), period[opened])]
        end = _frame_seconds(seen, clocks=clocks).groupby(["g", "p"])["frame_t"].max()
        end = end.reindex(pd.MultiIndex.from_arrays([work["game_id"], period])).to_numpy()
        middle = (first + np.where(np.isinf(last), np.fmax(first, end), last)) / 2  # of the frames, with no end
        three = [links_at(at, opened, seen) for at in (first, middle, last)]
        for gp in three[0]:
            starts, receptions = zip(*(found.get(gp, ({}, {})) for found in three), strict=True)
            links[gp] = (_agreed_links(starts), _agreed_links(receptions))
    start = {aid: link for found, _ in links.values() for aid, link in found.items()}
    receive = {aid: link for _, found in links.values() for aid, link in found.items()}

    if not start and not receive:
        return _empty_alignment()

    rows = []
    for aid in sorted(set(start) | set(receive)):
        sf, sc, se = start.get(aid, (pd.NA, np.nan, np.nan))
        rf, rc, re_ = receive.get(aid, (pd.NA, np.nan, np.nan))
        rows.append(
            {
                "action_id": aid,
                "elastic_frame_id": sf,
                "elastic_confidence": sc,
                "elastic_error_seconds": se,
                "elastic_receive_frame_id": rf,
                "elastic_receive_confidence": rc,
                "elastic_receive_error_seconds": re_,
            }
        )
    df = pd.DataFrame(rows, columns=_ALIGN_COLUMNS)
    df["action_id"] = df["action_id"].astype("int64")
    for c in ("elastic_frame_id", "elastic_receive_frame_id"):
        df[c] = df[c].astype("Int64")
    for c in (
        "elastic_confidence",
        "elastic_error_seconds",
        "elastic_receive_confidence",
        "elastic_receive_error_seconds",
    ):
        df[c] = df[c].astype("float64")
    return df
