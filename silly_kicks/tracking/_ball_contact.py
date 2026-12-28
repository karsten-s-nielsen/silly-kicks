"""Ball-contact detection primitive (TF-79).

Candidate touches from a ball trajectory (RDP structural breaks UNION velocity
breaks), z-aware 3D proximity attribution to a player, confidence, aerial flag,
and provenance. Pure (pandas in, pandas out; no I/O, no global-state mutation).

This is the candidate-touch stage only: the Needleman-Wunsch event alignment and
inserted touch events stay in the deferred PathCRF item (that code is never
lifted; RDP here is the classical Ramer-Douglas-Peucker algorithm, implemented
fresh). See the design at
``docs/superpowers/specs/2026-10-14-tf79-ball-contact-detection-design.md`` and
``NOTICE`` for citations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from typing import Final, Literal, NamedTuple

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import (
    by_number,
    float_value,
    float_values,
    frame_times,
    measured_times,
    missing_rows,
    numeric_key,
    scan_rows,
    time_range,
    warn_left_out,
    whole_micros,
)
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.tracking._velocity_availability import velocity_unavailable_by_design
from silly_kicks.tracking.schema import Z_SOURCE_VALUES


@dataclass(frozen=True)
class BallContactParams:
    """Fixed, pre-registered detection parameters (spec sec. 3).

    Defaults are derived from physics / geometry and the TF-48 contact priors;
    they are NEVER selected against the real accuracy corpus (spec sec. 14
    no-leakage rule), only against the synthetic-recovery fixture.
    """

    rdp_epsilon_m: float = 0.3
    """RDP tolerance: ~2-3x optical ball positional noise (above noise, below a real deflection)."""
    speed_drop_frac: float = 0.40
    """Velocity-break: fractional per-second speed drop."""
    heading_turn_deg: float = 35.0
    """Velocity-break: heading change, degrees."""
    contact_radius_m: float = 2.0
    """Attribution radius (TF-48 prior ``_CONTACT_RADIUS_M``)."""
    contact_exist_radius_m: float = 5.0
    """Looser existence bar (TF-48 prior ``_CONTACT_EXIST_RADIUS_M``)."""
    contact_max_z_m: float = 2.6
    """Playable ball height (TF-48 prior ``_CONTACT_MAX_Z_M``)."""
    aerial_z_m: float = 1.8
    """``is_aerial`` threshold (chest/head boundary); ``aerial_source`` says if the height is measured or estimated."""
    merge_window_s: float = 0.12
    """Dedup window; applied as ``max(merge_window_s, 2 * frame_period)``."""
    min_candidate_speed_ms: float = 2.0
    """Ignore near-dead-ball jitter below this incoming speed."""
    dv_scale_ms: float = 5.0
    """Soft scale for folding the contact's velocity-vector change |Δv| into ``confidence``
    (``1 - exp(-|Δv| / dv_scale_ms)``); ~a firm touch. NOT a hard cut."""
    min_velocity_change_ms: float = 0.0
    """OPT-IN hard floor on |Δv| (m/s). Default 0.0 = keep EVERY candidate (no data loss); a
    consumer that wants fewer candidates raises it or thresholds on ``velocity_change_ms``/``confidence``."""

    def __post_init__(self) -> None:
        if self.contact_radius_m > self.contact_exist_radius_m:
            raise ValueError("contact_radius_m must be <= contact_exist_radius_m")
        if not (0.0 < self.speed_drop_frac <= 1.0):
            raise ValueError("speed_drop_frac must be in (0, 1]")
        if self.heading_turn_deg <= 0.0:
            raise ValueError("heading_turn_deg must be > 0")


#: Shared immutable default; a frozen dataclass is safe as a module singleton (avoids a B008 call in
#: a parameter default).
_DEFAULT_PARAMS = BallContactParams()


def _rdp(xy: np.ndarray, epsilon_m: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification.

    Returns a boolean keep-mask over ``xy`` rows: endpoints always kept, and an
    interior point kept iff its perpendicular distance to the current segment
    exceeds ``epsilon_m``. Classical algorithm (Ramer 1972; Douglas & Peucker
    1973), implemented fresh -- no third-party code.

    Parameters
    ----------
    xy:
        ``(n, 2)`` float array of successive points.
    epsilon_m:
        Simplification tolerance in metres.
    """
    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    keep = np.zeros(n, dtype=bool)
    if n == 0:
        return keep
    keep[0] = True
    keep[-1] = True
    if n <= 2:
        return keep
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        a = xy[i0]
        b = xy[i1]
        ab = b - a
        denom = float(np.hypot(ab[0], ab[1]))
        seg = xy[i0 + 1 : i1] - a
        if denom == 0.0:
            dist = np.hypot(seg[:, 0], seg[:, 1])
        else:
            dist = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / denom
        k = int(np.argmax(dist))
        if dist[k] > epsilon_m:
            idx = i0 + 1 + k
            keep[idx] = True
            stack.append((i0, idx))
            stack.append((idx, i1))
    return keep


def _velocity_breaks(xy: np.ndarray, t: np.ndarray, params: BallContactParams) -> tuple[np.ndarray, np.ndarray]:
    """Kinematic break detection over a single ball segment.

    Returns ``(break_mask, break_magnitude)`` over the ``n`` input points.
    A point fires when the incoming per-second speed drops by at least
    ``speed_drop_frac`` OR the heading turns by at least ``heading_turn_deg``,
    provided the incoming speed is at least ``min_candidate_speed_ms``. Speed is
    computed per second (``dx/dt``), so thresholds are frame-rate independent.
    ``break_magnitude`` is ``max(drop / speed_drop_frac, turn / heading_turn_deg)``
    -- used later as the merged-cluster representative-frame selector and as a
    confidence input.
    """
    xy = np.asarray(xy, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n = len(xy)
    mask = np.zeros(n, dtype=bool)
    mag = np.zeros(n, dtype=np.float64)
    if n < 3:
        return mask, mag
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = np.where(dt > 0, dt, np.nan)
        vel = np.diff(xy, axis=0) / dt[:, None]  # per-second velocity
    speed = np.hypot(vel[:, 0], vel[:, 1])
    for i in range(1, n - 1):
        s0 = speed[i - 1]
        s1 = speed[i]
        if not (np.isfinite(s0) and np.isfinite(s1)):
            continue
        if s0 < params.min_candidate_speed_ms:
            continue
        drop = (s0 - s1) / s0 if s0 > 0 else 0.0
        if s0 > 0 and s1 > 0:
            cos = float(np.clip(np.dot(vel[i - 1], vel[i]) / (s0 * s1), -1.0, 1.0))
            turn_deg = float(np.degrees(np.arccos(cos)))
        else:
            turn_deg = 0.0
        fired_drop = drop >= params.speed_drop_frac
        fired_turn = turn_deg >= params.heading_turn_deg
        if fired_drop or fired_turn:
            mask[i] = True
            mag[i] = max(drop / params.speed_drop_frac, turn_deg / params.heading_turn_deg)
    return mask, mag


@dataclass(frozen=True)
class _Candidate:
    """A merged candidate contact (internal)."""

    frame_pos: int  # position into the segment's ball-row arrays
    time: float
    source: str  # one of {"rdp", "velocity_break", "both"}
    magnitude: float


def _attribute_xy(cand_pos, bx, by, bz, px, py, params: BallContactParams) -> tuple[int | None, float]:
    """Attribute a candidate frame to the nearest playable player, on the frame's player arrays.

    ``bx``/``by``/``bz`` are the ball coordinate arrays for the segment and ``cand_pos`` indexes the candidate frame.
    ``px``/``py`` are the frame's player coordinates, sliced by position (``RowGroups.positions``), so no frame is built
    per candidate. Returns ``(position, distance)``: the position in ``px``/``py`` of the nearest player within the
    attribution radius (or, with none there, within the existence radius), else ``(None, nan)``. A ball above
    ``contact_max_z_m`` (and not NaN) is overhead -- not a contact (returns None).
    """
    z = bz[cand_pos]
    playable = bool(np.isnan(z) or z <= params.contact_max_z_m)
    if not playable or len(px) == 0:
        return None, float("nan")
    d = np.hypot(px - float(bx[cand_pos]), py - float(by[cand_pos]))
    finite = np.isfinite(d)
    if not finite.any():
        return None, float("nan")
    near = finite & (d <= params.contact_radius_m)
    pool = near if near.any() else (finite & (d <= params.contact_exist_radius_m))
    if not pool.any():
        return None, float("nan")
    cand_idx = np.where(pool)[0]
    best = int(cand_idx[int(np.argmin(d[cand_idx]))])
    return best, float(d[best])


def _merge_clusters(cands, mag, source, t, params: BallContactParams, *, frame_period: float = 0.0) -> list[_Candidate]:
    """Collapse candidate frames that fall within the merge window.

    ``cands`` is a list of frame positions; ``mag``/``source``/``t`` map a frame
    position to its velocity-break magnitude, source token, and time.
    ``frame_period`` is the ball-track SAMPLING interval (seconds), NOT candidate
    spacing -- candidates are sparse events, so the window must come from the real
    sample rate. Candidates within ``max(merge_window_s, 2 * frame_period)`` of
    each other collapse to one contact whose representative frame is the
    maximum-magnitude frame (ties -> the earliest). A cluster with no
    velocity-break member (all magnitudes 0, i.e. an RDP-only cluster) keeps its
    earliest RDP vertex frame. The cluster source is ``"both"`` when it mixes rdp
    and velocity_break signals (or contains a frame already tagged ``both``), else
    the single source.
    """
    if not cands:
        return []
    ordered = sorted(cands, key=lambda p: t[p])
    threshold = max(params.merge_window_s, 2.0 * float(frame_period))

    out: list[_Candidate] = []
    cluster = [ordered[0]]
    for prev, cur in pairwise(ordered):
        if (t[cur] - t[prev]) <= threshold:
            cluster.append(cur)
        else:
            out.append(_representative(cluster, mag, source, t))
            cluster = [cur]
    out.append(_representative(cluster, mag, source, t))
    return out


def _representative(cluster, mag, source, t) -> _Candidate:
    mags = [mag[p] for p in cluster]
    if any(m > 0 for m in mags):
        # velocity-break present: max magnitude, ties -> earliest
        best = max(cluster, key=lambda p: (mag[p], -t[p]))
    else:
        # RDP-only cluster: earliest vertex
        best = min(cluster, key=lambda p: t[p])
    signals = {source[p] for p in cluster}
    if "both" in signals or {"rdp", "velocity_break"} <= signals:
        src = "both"
    else:
        src = next(iter(signals))
    return _Candidate(frame_pos=best, time=float(t[best]), source=src, magnitude=float(mag[best]))


CONTACT_SOURCE_VALUES: tuple[str, ...] = ("rdp", "velocity_break", "both", "unresolved")
"""Closed vocabulary for ``contact_source`` / ``first_contact_source`` (category dtype)."""

_CONTACT_COLUMNS: tuple[str, ...] = (
    "period_id",
    "frame_id",
    "time_seconds",
    "player_id",
    "contact_x",
    "contact_y",
    "velocity_change_ms",
    "confidence",
    "is_aerial",
    "aerial_source",
    "contact_source",
)


def _time_window(tt: np.ndarray, gp: int, span_s: float) -> tuple[int, int]:
    """``[lo, hi)`` index range of samples within +/- ``span_s`` seconds of ``tt[gp]``.

    Derived from ``tt`` by ``searchsorted``, NOT a fixed frame count: after duplicate-frame
    dedup the sampling is sparse and non-uniform, so a frame-count window would span the wrong
    number of seconds and silently corrupt |dv| / detection-quality. On a dense uniform sampling
    it reduces to the equivalent +/- round(span/frame_period) frames.
    """
    lo = int(np.searchsorted(tt, tt[gp] - span_s, side="left"))
    hi = int(np.searchsorted(tt, tt[gp] + span_s, side="right"))
    return lo, hi


def _velocity_change_at(bx, by, tt, gp: int, span_s: float) -> float:
    """|Δv| (m/s) of the ball's velocity VECTOR across ``gp``, over +/- ``span_s`` SECONDS.

    A touch changes the ball's velocity vector (accel, decel, OR turn) well above passive drag
    (<~1 m/s over 0.1 s); this is the single physical signal that separates a touch from flight
    noise. The window is time-based (``_time_window``), so it spans the intended seconds on the
    sparse post-dedup sampling. NaN if no sample lies within the window on a side, or a side has
    zero duration.
    """
    lo, hi = _time_window(tt, gp, span_s)
    i0, i1 = lo, hi - 1
    if gp - i0 < 1 or i1 - gp < 1:
        return float("nan")
    dt_b = tt[gp] - tt[i0]
    dt_a = tt[i1] - tt[gp]
    if dt_b <= 0 or dt_a <= 0:
        return float("nan")
    vbx, vby = (bx[gp] - bx[i0]) / dt_b, (by[gp] - by[i0]) / dt_b
    vax, vay = (bx[i1] - bx[gp]) / dt_a, (by[i1] - by[gp]) / dt_a
    return float(np.hypot(vax - vbx, vay - vby))


def _confidence(
    dv_ms: float, source_weight: float, proximity: float, detection_quality: float, *, dv_scale_ms: float
) -> float:
    """Monotone, bounded ``[0, 1]`` ranking score for a candidate contact.

    Increasing in the velocity-vector change ``|Δv|`` (via ``1 - exp(-|Δv| / dv_scale_ms)``, so a
    flight-curvature candidate lands near 0 and a real touch near 1), in source agreement
    (``both`` > a single signal), proximity, and detection quality. Weights sum to 1. This RANKS
    candidates (the consumer picks an operating point); it never drops one.
    """
    dv_norm = 1.0 - float(np.exp(-max(dv_ms, 0.0) / dv_scale_ms)) if dv_scale_ms > 0 else 0.0
    sw = min(max(source_weight, 0.0), 1.0)
    pr = min(max(proximity, 0.0), 1.0)
    dq = min(max(detection_quality, 0.0), 1.0)
    return float(min(1.0, 0.45 * dv_norm + 0.20 * sw + 0.20 * pr + 0.15 * dq))


def _empty_contacts(frames: pd.DataFrame) -> pd.DataFrame:
    pid_dtype = frames["player_id"].dtype if "player_id" in frames else "Int64"
    game = {"game_id": pd.Series([], dtype=frames["game_id"].dtype)} if "game_id" in frames else {}
    return pd.DataFrame(
        {
            **game,
            "period_id": pd.Series([], dtype="int64"),
            "frame_id": pd.Series([], dtype="int64"),
            "time_seconds": pd.Series([], dtype="float64"),
            "player_id": pd.Series([], dtype=pid_dtype),
            "contact_x": pd.Series([], dtype="float64"),
            "contact_y": pd.Series([], dtype="float64"),
            "velocity_change_ms": pd.Series([], dtype="float64"),
            "confidence": pd.Series([], dtype="float64"),
            "is_aerial": pd.Series([], dtype="boolean"),
            "aerial_source": pd.Categorical([], categories=Z_SOURCE_VALUES),
            "contact_source": pd.Categorical([], categories=CONTACT_SOURCE_VALUES),
        }
    )


def _frame_step(frame_rate: np.ndarray, times: np.ndarray) -> float:
    """The time step of one frame (s), or NaN where neither array gives one (ADR-148).

    ``1 / rate`` where the first finite ``frame_rate`` is positive, else the median positive step of ``times``. Each
    caller passes the arrays that it reads, and keeps its own answer to NaN.
    """
    finite_fr = frame_rate[np.isfinite(frame_rate)] if len(frame_rate) else np.array([])
    if len(finite_fr) and finite_fr[0] > 0:
        return 1.0 / float(finite_fr[0])
    dt = np.diff(times)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    return float(np.median(dt)) if len(dt) else float("nan")


def _segments(finite: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous ``[lo, hi)`` runs where ``finite`` is True (detection gaps split segments)."""
    segs: list[tuple[int, int]] = []
    n = len(finite)
    i = 0
    while i < n:
        if finite[i]:
            j = i
            while j < n and finite[j]:
                j += 1
            segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def detect_ball_contacts(frames: pd.DataFrame, *, params: BallContactParams = _DEFAULT_PARAMS) -> pd.DataFrame:
    """Detect candidate ball contacts from tracking frames (TF-79 primitive).

    Pure: does not mutate ``frames``. Returns one row per candidate contact with
    columns ``period_id, frame_id, time_seconds, player_id, contact_x, contact_y,
    confidence, is_aerial, contact_source``. "Unresolved" candidates (a motion
    break with no playable player in range, or an undetected ball) are KEPT as
    rows with ``player_id=<NA>``, ``confidence=NaN``, ``contact_source="unresolved"``
    (E7 -- never a guess). ``is_aerial`` is ``<NA>`` where ``z`` is NaN or has no source;
    ``aerial_source`` marks an estimated height.

    Frames that hold ``game_id`` give one ball track for each game and period, and the result then holds a
    ``game_id`` column first, in the frames' dtype: a table of two games never pools their ball rows.
    """
    from silly_kicks._frame_index import group_rows
    from silly_kicks.id_compat import restore_id_dtype
    from silly_kicks.tracking.preprocess._dedup import trajectory_dedup_mask

    required = {"is_ball", "period_id", "frame_id", "time_seconds", "x", "y"}
    missing = required - set(frames.columns)
    if missing:
        raise ValueError(f"detect_ball_contacts requires frame columns {sorted(missing)}")

    ball = frames.loc[_flag(frames["is_ball"]).to_numpy()]
    players = frames.loc[~_flag(frames["is_ball"]).to_numpy()]
    # a ball row with no period or no time is no sample of the track, and a player row with no period is in no frame
    # (ADR-141): the caller is told how many
    ball_lost = missing_rows(ball, "period_id") | np.isnan(float_values(ball["time_seconds"]))
    warn_left_out(
        np.concatenate([ball_lost, missing_rows(players, "period_id")]),
        "period_id",
        "time_seconds",
        where="detect_ball_contacts",
    )
    if len(ball) == 0:
        return _empty_contacts(frames)

    # The time read once (ADR-141): each period's track takes its rows of it.
    ball = ball.assign(_time_value=float_values(ball["time_seconds"]))
    has_game = "game_id" in frames.columns  # one track for each game and period: two games never pool
    # A table of one game (one present raw value) groups by period as 4.154.0 did: the game key adds id work and no
    # split.
    by_game = has_game and (frames["game_id"].nunique(dropna=False) > 1 or bool(frames["game_id"].isna().any()))
    one_game = frames["game_id"].iloc[0] if has_game and not by_game else None
    ball_by_period = group_rows(ball, ("game_id", "period_id") if by_game else "period_id")
    players_by_frame = group_rows(
        players, ("game_id", "period_id", "frame_id") if by_game else ("period_id", "frame_id")
    )
    # the player columns the attribution reads, as arrays once; each candidate slices them by position
    players_x = players["x"].to_numpy(dtype=np.float64, copy=True)
    players_y = players["y"].to_numpy(dtype=np.float64, copy=True)
    players_id = players["player_id"]

    rows: list[dict] = []
    for key in ball_by_period.keys():
        game, pid = key if by_game else (one_game, key)
        seg = ball_by_period.get(*key) if by_game else ball_by_period.get(key)
        in_game = (game,) if by_game else ()
        seg_df = seg.sort_values("frame_id", key=by_number)
        tt = seg_df["_time_value"].to_numpy(dtype=np.float64, copy=True)
        seg_df, tt = seg_df[~np.isnan(tt)], tt[~np.isnan(tt)]  # a ball row with no time is no sample of the track
        fid = seg_df["frame_id"].to_numpy(dtype=np.int64, copy=True)
        bx = seg_df["x"].to_numpy(dtype=np.float64, copy=True)
        by = seg_df["y"].to_numpy(dtype=np.float64, copy=True)
        bz = seg_df["z"].to_numpy(dtype=np.float64, copy=True) if "z" in seg_df else np.full(len(seg_df), np.nan)
        # z_source (ADR-125): provenance of the ball z -- "measured" | "estimated" | "absent". FAIL-SAFE
        # default "absent" when the column is missing (a legacy/synthetic caller) -> honest-NaN is_aerial,
        # never a false boolean.
        zsrc = (
            seg_df["z_source"].astype(object).to_numpy()
            if "z_source" in seg_df
            else np.full(len(seg_df), "absent", dtype=object)
        )
        fr = seg_df["frame_rate"].to_numpy(dtype=np.float64, copy=True) if "frame_rate" in seg_df else np.array([])
        # Collapse consecutive-duplicate ball positions before any consecutive-frame differencing:
        # a duplicate frame gives velocity 0, so a run of duplicates makes a 0<->real velocity
        # sawtooth that masks real breaks (the GS under-detection; provider-agnostic, harmless where
        # there are no duplicates). Original frame_ids are preserved -> player attribution unchanged.
        keep = trajectory_dedup_mask(bx, by)
        fid, tt, bx, by, bz, zsrc = fid[keep], tt[keep], bx[keep], by[keep], bz[keep], zsrc[keep]
        frame_period = _frame_step(fr, tt)
        if np.isnan(frame_period):
            frame_period = 0.0

        finite = np.isfinite(bx) & np.isfinite(by)
        for lo, hi in _segments(finite):
            if hi - lo < 2:
                continue
            sxy = np.column_stack([bx[lo:hi], by[lo:hi]])
            st = tt[lo:hi]
            rdp_keep = _rdp(sxy, params.rdp_epsilon_m)
            rdp_keep[0] = rdp_keep[-1] = False  # endpoints are not contacts
            vmask, vmag = _velocity_breaks(sxy, st, params)

            cand_local = sorted(set(np.where(rdp_keep)[0].tolist()) | set(np.where(vmask)[0].tolist()))
            if not cand_local:
                continue
            mag = {}
            source = {}
            tmap = {}
            for p in cand_local:
                is_rdp = bool(rdp_keep[p])
                is_vel = bool(vmask[p])
                source[p] = "both" if (is_rdp and is_vel) else ("rdp" if is_rdp else "velocity_break")
                mag[p] = float(vmag[p]) if is_vel else 0.0
                tmap[p] = float(st[p])
            merged = _merge_clusters(cand_local, mag, source, tmap, params, frame_period=frame_period)

            for cand in merged:
                gp = lo + cand.frame_pos
                dv = _velocity_change_at(bx, by, tt, gp, 0.12)
                # OPT-IN hard floor (default 0.0 -> never drops; preserves every candidate).
                if np.isfinite(dv) and dv < params.min_velocity_change_ms:
                    continue
                here = players_by_frame.positions(*in_game, pid, int(fid[gp]))
                best, dist = _attribute_xy(gp, bx, by, bz, players_x[here], players_y[here], params)
                attr_id = pd.NA if best is None else players_id.iloc[int(here[best])]
                z_here = bz[gp]
                # ADR-125: is_aerial reads each finite height that has a source, and aerial_source says if the height
                # is measured or estimated. "absent" (SB360, or no z_source column) -> <NA>.
                z_src_here = str(zsrc[gp])
                if z_src_here not in ("measured", "estimated") or np.isnan(z_here):
                    is_aerial = pd.NA
                else:
                    is_aerial = bool(z_here > params.aerial_z_m)
                a, b = _time_window(tt, gp, 0.2)
                detection_quality = float(finite[a:b].mean())
                if pd.isna(attr_id):
                    conf = float("nan")
                    src = "unresolved"
                else:
                    proximity = 1.0 - (dist / params.contact_exist_radius_m)
                    source_weight = 1.0 if cand.source == "both" else 0.5
                    dv_for_conf = dv if np.isfinite(dv) else 0.0
                    conf = _confidence(
                        dv_for_conf, source_weight, proximity, detection_quality, dv_scale_ms=params.dv_scale_ms
                    )
                    src = cand.source
                rows.append(
                    {
                        "game_id": game,
                        "period_id": int(pid),
                        "frame_id": int(fid[gp]),
                        "time_seconds": float(tt[gp]),
                        "player_id": attr_id,
                        "contact_x": float(bx[gp]),
                        "contact_y": float(by[gp]),
                        "velocity_change_ms": float(dv) if np.isfinite(dv) else float("nan"),
                        "confidence": conf,
                        "is_aerial": is_aerial,
                        "aerial_source": z_src_here,
                        "contact_source": src,
                    }
                )

    if not rows:
        return _empty_contacts(frames)

    out = pd.DataFrame(rows, columns=[*(("game_id",) if has_game else ()), *_CONTACT_COLUMNS])
    order = ["period_id", "frame_id"]
    if has_game:
        out["game_id"] = restore_id_dtype(out["game_id"].to_numpy(dtype=object), frames["game_id"].dtype).array
        order = ["game_id", *order]
    out = out.sort_values(order, kind="stable").reset_index(drop=True)
    out["player_id"] = restore_id_dtype(out["player_id"].to_numpy(dtype=object), frames["player_id"].dtype)
    out["is_aerial"] = out["is_aerial"].astype("boolean")
    out["aerial_source"] = pd.Categorical(out["aerial_source"], categories=Z_SOURCE_VALUES)
    out["contact_source"] = pd.Categorical(out["contact_source"], categories=CONTACT_SOURCE_VALUES)
    return out


_FIRST_CONTACT_COLUMNS: tuple[str, ...] = (
    "first_contact_time",
    "first_contact_player_id",
    "first_contact_x",
    "first_contact_y",
    "first_contact_velocity_change_ms",
    "first_contact_confidence",
    "first_contact_is_aerial",
    "first_contact_aerial_source",
    "first_contact_source",
    "first_contact_state",
)


#: The three answers of :func:`first_contact_in_window` (ADR-124): the first contact is known, the window holds no
#: contact and no ball sample with no position, or the first contact is not known.
FIRST_CONTACT_STATES: tuple[str, ...] = ("contact", "no_contact", "not_known")


class FirstContact(NamedTuple):
    """The answer of :func:`first_contact_in_window`: ``state`` and ``contact``.

    ``state`` is one of :data:`FIRST_CONTACT_STATES`. ``contact`` is the contact row (a Series) when ``state`` is
    ``"contact"``, and ``None`` for the two other answers. A reader compares ``state``: no answer is missing, so no
    truth test raises.

    Examples
    --------
    >>> from silly_kicks.tracking import FirstContact
    >>> FirstContact("not_known", None).state
    'not_known'
    """

    state: str
    contact: pd.Series | None


class _BallStatement(Enum):
    """The caller's statement that the ball has a position in each frame (the one member)."""

    BALL_HAS_EACH_POSITION = "ball_has_each_position"


#: The caller's explicit statement, in place of the table of :func:`ball_gap_samples`, that the ball has a position in
#: each frame of the window: :func:`first_contact_in_window` then reads no ball sample with no position.
BALL_HAS_EACH_POSITION: Final = _BallStatement.BALL_HAS_EACH_POSITION

_GAP_KEYS: tuple[str, ...] = ("period_id", "frame_id")


def ball_gap_samples(frames: pd.DataFrame) -> pd.DataFrame:
    """The ball samples with no position: one row for each ball row of ``frames`` that has no ``x`` or no ``y``.

    Columns ``game_id`` (where ``frames`` holds it), ``period_id``, ``frame_id`` and ``time_seconds``, in the row
    order of ``frames``. It is the ``ball_gaps`` table of :func:`first_contact_in_window`: a contact can lie in such a
    sample, where :func:`detect_ball_contacts` finds none. A player row with no position is not a ball sample, and a
    frame with no ball row holds no ball sample. ``is_ball`` is read as a flag (ADR-139). Frames that declare no
    temporal history (every row's ``speed_source`` is ``"unavailable"``, the freeze-frame shape) hold no ball track:
    their table is empty, and a caller must not read "no contact" from it.

    A ball row takes the time of its frame from any row of the frame that holds one (ADR-141). A ball row with no
    period, or whose frame holds no time, is in no window: it is left out, and a warning gives the count. Frames that
    lack one of ``is_ball``, ``period_id``, ``frame_id``, ``time_seconds``, ``x`` and ``y`` are refused by a named
    ``ValueError``. Pure: ``frames`` does not change.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from silly_kicks.tracking import ball_gap_samples
    >>> frames = pd.DataFrame(
    ...     {"period_id": [1, 1, 1], "frame_id": [1, 2, 2], "time_seconds": [0.04, 0.08, 0.08],
    ...      "is_ball": [True, True, False], "x": [50.0, np.nan, 40.0], "y": [30.0, np.nan, 20.0]}
    ... )
    >>> ball_gap_samples(frames)
       period_id  frame_id  time_seconds
    0          1         2          0.08
    """
    columns = ("is_ball", *_GAP_KEYS, "time_seconds", "x", "y")
    missing = [c for c in columns if c not in frames.columns]
    if missing:
        raise ValueError(f"ball_gap_samples requires frame columns {missing}")
    keys = [*(["game_id"] if "game_id" in frames.columns else []), *_GAP_KEYS]
    times = np.array(float_values(frames["time_seconds"]), dtype=np.float64)  # a copy: float_values is read-only
    if np.isnan(times).any():  # a row with no time takes the time of its frame (ADR-141); a row with no frame does not
        placed = ~missing_rows(frames, "frame_id")
        times[placed] = frame_times(frames.loc[placed], keys, times[placed])
    gap = _flag(frames["is_ball"]).to_numpy() & missing_rows(frames, "x", "y")
    lost = gap & (missing_rows(frames, "period_id") | np.isnan(times))
    warn_left_out(lost, "period_id", "time_seconds", where="ball_gap_samples", what="ball row(s) with no position")
    keep = gap & ~lost
    return frames.loc[keep, keys].assign(time_seconds=times[keep]).reset_index(drop=True)


def _gap_times(gaps: pd.DataFrame, period: float, t0: float, t1: float, game_id: object) -> np.ndarray:
    """The times, in whole microseconds, of the samples of ``gaps`` in the game, in ``period`` and in ``[t0, t1)``.

    A table of more than one game with no ``game_id`` is refused, as for the contacts."""
    from silly_kicks.id_compat import canonical_id_series, ids_match

    missing = [c for c in ("period_id", "time_seconds") if c not in gaps.columns]
    if missing:
        raise ValueError(f"first_contact_in_window: ball_gaps requires the columns {missing}")
    in_game = np.ones(len(gaps), dtype=bool)
    if "game_id" in gaps.columns:
        if game_id is not None:
            in_game = ids_match(gaps["game_id"], game_id).to_numpy(dtype=bool)
        elif canonical_id_series(gaps["game_id"]).nunique(dropna=False) > 1:  # one game in any spelling
            raise ValueError("first_contact_in_window: the ball gaps hold more than one game; pass game_id")
    at = whole_micros(float_values(gaps["time_seconds"]))
    mask = (
        (float_values(gaps["period_id"]) == period)  # any spelling of a missing period is in no period
        & in_game
        & (at >= whole_micros(t0))
        & (at < whole_micros(t1))
    )
    return at[mask]


def first_contact_in_window(
    contacts: pd.DataFrame,
    period_id: int,
    t0: float,
    t1: float,
    *,
    ball_gaps: pd.DataFrame | Literal[_BallStatement.BALL_HAS_EACH_POSITION],
    game_id: object = None,
) -> FirstContact:
    """The first contact in ``period_id`` with ``t0 <= time_seconds < t1``, as one of three answers (ADR-124).

    ``ball_gaps`` (keyword-only, required) is the table of :func:`ball_gap_samples` for the frames of the contacts,
    or :data:`BALL_HAS_EACH_POSITION`, the caller's statement that the ball has a position in each frame. A contact
    can lie in a ball sample with no position, where no contact is found. So the answer is:

    - ``"contact"``: the earliest RESOLVED contact of the window, with no ball sample with no position of the window
      at or before it. ``contact`` is its row (a Series).
    - ``"not_known"``: such a sample lies at or before the earliest contact, or the window holds no contact and such a
      sample. ``contact`` is ``None``.
    - ``"no_contact"``: the window holds no contact and no such sample. ``contact`` is ``None``.

    The function does not get the frames. So the caller must know that the frames show the window: a window outside
    them gives ``"no_contact"`` here, where :func:`add_ball_contacts` gives ``"not_known"``.

    The low-level query the TF-46 corner logic calls directly. A table in which no contact has a period and a time is
    refused by name (ADR-141); a gap with no time is in no window.

    ``game_id`` (keyword-only) names the game whose contacts and gaps are read when the table holds a ``game_id``
    column. Such a table of more than one game with no ``game_id`` is refused by a named ``ValueError``: the
    earliest contact of another game is not this game's.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.tracking import BALL_HAS_EACH_POSITION, first_contact_in_window
    >>> contacts = pd.DataFrame(
    ...     {"period_id": [1], "frame_id": [25], "time_seconds": [1.0], "player_id": [7], "contact_source": ["rdp"]}
    ... )
    >>> found = first_contact_in_window(contacts, 1, 0.5, 2.0, ball_gaps=BALL_HAS_EACH_POSITION)
    >>> found.state, int(found.contact["player_id"])
    ('contact', 7)
    >>> gaps = pd.DataFrame({"period_id": [1], "frame_id": [20], "time_seconds": [0.8]})
    >>> first_contact_in_window(contacts, 1, 0.5, 2.0, ball_gaps=gaps).state
    'not_known'
    """
    period = float_value(period_id)  # the period that the caller names, read once
    if ball_gaps is BALL_HAS_EACH_POSITION:
        gap_at = np.array([], dtype=np.float64)
    elif isinstance(ball_gaps, pd.DataFrame):
        gap_at = _gap_times(ball_gaps, period, t0, t1, game_id)
    else:
        raise TypeError(
            "first_contact_in_window: ball_gaps is the table of ball_gap_samples(frames) or BALL_HAS_EACH_POSITION, "
            f"not {type(ball_gaps).__name__}"
        )
    found = _earliest_contact(contacts, period, t0, t1, game_id)
    first_gap = float(gap_at.min()) if len(gap_at) else np.inf
    if found is None:
        return FirstContact(_first_contact_state(None, first_gap), None)
    contact, contact_at = found
    state = _first_contact_state(contact_at, first_gap)
    return FirstContact(state, contact if state == "contact" else None)


def _first_contact_state(contact_at: float | None, first_gap_at: float) -> str:
    """The rule of the three answers of :func:`first_contact_in_window` (ADR-124), in one place.

    ``contact_at`` is the time of the earliest resolved contact of the window, or ``None`` where the window holds
    none. ``first_gap_at`` is the time of the earliest ball sample with no position in the window, or ``inf`` where
    the window holds none. Both are in whole microseconds. :func:`add_ball_contacts` reads the same rule."""
    if contact_at is None:
        return "no_contact" if first_gap_at == np.inf else "not_known"
    return "not_known" if first_gap_at <= contact_at else "contact"


def _no_frame_shows(seen: np.ndarray, start: np.ndarray | float, end: np.ndarray | float) -> np.ndarray:
    """Whether no frame shows the window from ``start`` to ``end`` (ADR-124): ``seen``, the times of the frames of its
    period, is empty, or the window lies before the first one or after the last one. All in whole microseconds."""
    seen = seen[~np.isnan(seen)]
    first, last = (seen.min(), seen.max()) if len(seen) else (np.inf, -np.inf)
    return np.asarray((start > last) | ((start < first) & (end <= first)))


def _earliest_contact(
    contacts: pd.DataFrame, period: float, t0: float, t1: float, game_id: object
) -> tuple[pd.Series, float] | None:
    """The earliest RESOLVED contact in ``period`` with ``t0 <= time_seconds < t1`` and its time in whole microseconds,
    or ``None``: the released query of :func:`first_contact_in_window`, with its two refusals."""
    from silly_kicks.id_compat import canonical_id_series, ids_match

    if contacts is None or len(contacts) == 0:
        return None
    if missing_rows(contacts, "period_id", "time_seconds").all():
        raise ValueError("first_contact_in_window: no contact has a period_id and a time_seconds (ADR-141)")
    in_game = np.ones(len(contacts), dtype=bool)
    if "game_id" in contacts.columns:
        if game_id is not None:
            in_game = ids_match(contacts["game_id"], game_id).to_numpy(dtype=bool)
        elif canonical_id_series(contacts["game_id"]).nunique(dropna=False) > 1:  # one game in any spelling
            raise ValueError("first_contact_in_window: the contacts hold more than one game; pass game_id")
    src = contacts["contact_source"].astype(object)
    at = whole_micros(float_values(contacts["time_seconds"]))
    mask = (
        (numeric_key(contacts["period_id"]) == period)
        & in_game
        & (src != "unresolved")
        & contacts["player_id"].notna()
        & (at >= whole_micros(t0))
        & (at < whole_micros(t1))
    )
    rows = np.flatnonzero(np.asarray(mask, dtype=bool))
    if len(rows) == 0:
        return None
    times = contacts["time_seconds"].iloc[rows].reset_index(drop=True)
    first = int(rows[times.sort_values(kind="stable", key=by_number).index[0]])
    return contacts.iloc[first], float(at[first])


@nan_safe_enrichment
def add_ball_contacts(
    actions: pd.DataFrame, frames: pd.DataFrame, *, params: BallContactParams = _DEFAULT_PARAMS
) -> pd.DataFrame:
    """Additive action enricher: the first ball contact in each action's window.

    Pure: returns a copy of ``actions`` with the ``first_contact_*`` columns added. The window is
    ``[action.time_seconds, next_action.time_seconds)`` within a period (the last
    action runs to ``+inf``). ``frames`` is positional-or-keyword; ``params`` is
    keyword-only (ADR-078). Fails loud if ``actions`` carries no time base.

    ``first_contact_state`` gives the answer of :func:`first_contact_in_window` for the window, by the same rule:
    ``"contact"``, ``"no_contact"`` or ``"not_known"`` (:data:`FIRST_CONTACT_STATES`). A contact can lie in a ball
    sample with no position, where no contact is found. So the first contact is ``"not_known"`` where such a sample
    of the window lies at or before the earliest contact found, or where the window holds such a sample and no
    contact. Frames that declare no temporal history (every row's ``speed_source`` is ``"unavailable"``, the
    freeze-frame shape) hold no ball track, so each window's first contact is ``"not_known"``. So is the first contact
    of a window that no frame shows: its period has no frame, or it starts before the first frame of its period and
    ends at or before it, or it starts after the last one. There the query, which does not get the frames, gives
    ``"no_contact"``. The function reads the ball rows: it does not see a frame that holds no ball row, so such a
    frame is not a ball sample with no position.
    The value columns are NaN/``<NA>`` unless the state is ``"contact"``. The state is ``<NA>`` for an action that
    opens no window: the action has no period, or its time is a limit and not a measured time.
    An action with no time stands between its neighbours, so the window before it ends there and its own window starts
    there. A first contact that is in one of the two at some of these seconds alone is ``"not_known"`` (ADR-141).

    A multi-game input runs one game at a time (spec 2026-11-08 tracking-batch section 4.9 W9.6, the
    game-split property): a period's ball trajectory and an action's window never mix two games.

    Examples
    --------
    The first ball contact after each action::

        from silly_kicks.tracking import add_ball_contacts
        enriched = add_ball_contacts(actions, frames)
        enriched[["action_id", "first_contact_time", "first_contact_player_id"]].head()
    """
    from ._link_identity import assemble_by_game, iter_games

    parts = [
        (rows, _add_ball_contacts_one_game(game_actions, game_frames, params=params))
        for rows, game_actions, game_frames in iter_games(actions, frames)
    ]
    return assemble_by_game(parts)


def _add_ball_contacts_one_game(
    actions: pd.DataFrame, frames: pd.DataFrame, *, params: BallContactParams = _DEFAULT_PARAMS
) -> pd.DataFrame:
    """The body of :func:`add_ball_contacts` for the actions and frames of ONE game.

    Pure: returns a copy of ``actions`` with the ``first_contact_*`` columns added (see :func:`add_ball_contacts`).
    """
    from silly_kicks.id_compat import restore_id_dtype

    if "period_id" not in actions.columns:
        raise ValueError("add_ball_contacts requires 'period_id' in actions")
    if "time_seconds" in actions.columns:
        tcol = "time_seconds"
    elif "start_time" in actions.columns:
        tcol = "start_time"
    else:
        raise ValueError("add_ball_contacts requires a time base in actions: 'time_seconds' or 'start_time'")

    contacts = detect_ball_contacts(frames, params=params)
    out = actions.copy()
    n = len(out)
    ft = np.full(n, np.nan)
    fx = np.full(n, np.nan)
    fy = np.full(n, np.nan)
    fdv = np.full(n, np.nan)
    fconf = np.full(n, np.nan)
    fpid = np.empty(n, dtype=object)
    fpid[:] = pd.NA
    faer = np.empty(n, dtype=object)
    faer[:] = pd.NA
    faersrc = np.empty(n, dtype=object)
    faersrc[:] = pd.NA
    fsrc = np.empty(n, dtype=object)
    fsrc[:] = pd.NA
    fstate = np.empty(n, dtype=object)
    fstate[:] = pd.NA
    gaps = ball_gap_samples(frames)
    g_per, g_at = float_values(gaps["period_id"]), whole_micros(float_values(gaps["time_seconds"]))
    # Frames that declare no temporal history hold no ball track: the ball lacks a sample from the start of each window.
    no_track = velocity_unavailable_by_design(frames)
    f_per, f_at = float_values(frames["period_id"]), whole_micros(float_values(frames["time_seconds"]))

    if n:
        src = contacts["contact_source"].astype(object)
        res = contacts.loc[(src != "unresolved") & contacts["player_id"].notna()]
        tvals = float_values(out[tcol])
        pvals = float_values(out["period_id"])
        # A time that is a limit ends the window before it and opens none: the first touch is the next row's (ADR-146).
        limits = np.zeros(n, dtype=bool)
        if tcol == "time_seconds":
            limits = measured_times(out).isna().to_numpy() & ~np.isnan(tvals)
        first, last = time_range(out.assign(time_seconds=tvals))
        order = np.argsort(first, kind="stable") if first is last else scan_rows(out, first)
        for period in pd.unique(pvals[~np.isnan(pvals)]):
            a_sorted = order[pvals[order] == period]
            # A window starts between a_t and a_from, and it ends between a_until and a_end. These differ where an
            # action has no time (ADR-141).
            a_t, a_from = whole_micros(first[a_sorted]), whole_micros(last[a_sorted])
            a_until, a_end = np.append(a_t[1:], np.inf), np.append(a_from[1:], np.inf)
            cper = res.loc[numeric_key(res["period_id"]) == period].sort_values(
                "time_seconds", kind="stable", key=by_number
            )
            c_t = whole_micros(cper["time_seconds"])
            gp = np.sort(g_at[g_per == period])
            seen = f_at[f_per == period]
            unseen = no_track | _no_frame_shows(seen, a_t, a_until) | _no_frame_shows(seen, a_from, a_until)
            for j, ai in enumerate(a_sorted):
                if limits[ai]:
                    continue
                pos = np.searchsorted(c_t, a_t[j], side="left")
                g = np.searchsorted(gp, a_t[j], side="left")
                contact_at = float(c_t[pos]) if pos < len(c_t) and c_t[pos] < a_end[j] else None
                if unseen[j]:
                    first_gap = float(a_t[j])
                else:
                    first_gap = float(gp[g]) if g < len(gp) and gp[g] < a_end[j] else np.inf
                fstate[ai] = _first_contact_state(contact_at, first_gap)
                if fstate[ai] == "contact" and not a_from[j] <= contact_at < a_until[j]:
                    fstate[ai] = "not_known"
                if fstate[ai] == "contact":
                    row = cper.iloc[pos]
                    ft[ai] = row["time_seconds"]
                    fx[ai] = row["contact_x"]
                    fy[ai] = row["contact_y"]
                    fdv[ai] = row["velocity_change_ms"]
                    fconf[ai] = row["confidence"]
                    fpid[ai] = row["player_id"]
                    faer[ai] = row["is_aerial"]
                    faersrc[ai] = row["aerial_source"]
                    fsrc[ai] = row["contact_source"]

    pid_dtype = contacts["player_id"].dtype if len(contacts) else "Int64"
    out["first_contact_time"] = ft
    # `.array`: positional. restore_id_dtype returns a fresh RangeIndex Series, which would align on the
    # index and turn every id NA on an actions frame indexed otherwise.
    out["first_contact_player_id"] = restore_id_dtype(fpid, pid_dtype).array
    out["first_contact_x"] = fx
    out["first_contact_y"] = fy
    out["first_contact_velocity_change_ms"] = fdv
    out["first_contact_confidence"] = fconf
    out["first_contact_is_aerial"] = pd.array(faer, dtype="boolean")
    out["first_contact_aerial_source"] = pd.Categorical(faersrc, categories=Z_SOURCE_VALUES)
    out["first_contact_source"] = pd.Categorical(fsrc, categories=CONTACT_SOURCE_VALUES)
    out["first_contact_state"] = pd.Categorical(fstate, categories=FIRST_CONTACT_STATES)
    return out
