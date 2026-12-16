"""derive_velocities -- vx/vy/speed columns via Savitzky-Golay derivative.

PR-S24 lakehouse review S4: requires smoothed positions on input. Raises
``ValueError`` if ``_preprocessed_with``/``x_smoothed``/``y_smoothed`` are
absent -- principle-of-least-surprise (no hidden schema mutation).

TF-65 §4.1b -- the internal dense-grid reindex here handles MISSING ROWS (non-detections); the
standalone ``interpolate_frames`` fills NaN-position runs between existing rows. Same ``max_gap_seconds``
cap, order ``interpolate_frames`` -> smooth/derive, reindex idempotent on filled frames -> no double-fill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..schema import SPEED_SOURCE_UNAVAILABLE
from ._config_dataclass import PreprocessConfig
from ._densify import bridge_small, entity_order, segments, sorted_group_slices
from ._guard import apply_plausibility_guard
from ._kalman import KalmanOut, kalman_ca, kalman_ca_many

# game_id in the key so a two-game frame never derives velocity across the game boundary (TF-65 §4.1a;
# mirrors the A-31 fix in _smoothing.py). Single-game frames are byte-identical (game_id is constant).
_GROUP_KEYS = ["game_id", "period_id", "is_ball", "player_id"]

#: How each served velocity was derived: the closed domain of the ``velocity_source`` column (ADR-143).
#: ``savgol_centred`` a full centred Savitzky-Golay window; ``one_sided_fit`` the same polynomial fitted on one side
#: (the first and last ``window // 2`` rows of a fitted segment: a track end or a gap edge); ``finite_difference``
#: ``np.gradient`` of the positions as the smoother left them (a segment shorter than the window, or the
#: butterworth / ema methods); ``kalman`` the Kalman/RTS state. A row with no velocity has no mark (``<NA>``).
VELOCITY_SOURCE_VALUES: tuple[str, ...] = ("savgol_centred", "one_sided_fit", "finite_difference", "kalman")


def _parse_method(frames: pd.DataFrame, cfg: PreprocessConfig) -> str:
    """Which smoother produced x_smoothed (from the _preprocessed_with tag), else the config default."""
    if "_preprocessed_with" in frames.columns and len(frames):
        tag = str(frames["_preprocessed_with"].iloc[0])
        for part in tag.split("|"):
            if part.startswith("method="):
                return part.split("=", 1)[1]
    return cfg.smoothing_method or "savgol"


#: Groups whose two coordinates share one batched Kalman pass in ``derive_velocities`` (two series per group).
_KALMAN_GROUPS_PER_PASS = 8


def _grid(fids) -> tuple[np.ndarray, int, int, np.ndarray, np.ndarray]:
    """A group's dense frame grid: ``(fids, f0, n, first_idx, pos_unique)`` (duplicate frames keep the first row)."""
    fids = np.asarray(fids, dtype=int)
    f0, f1 = int(fids.min()), int(fids.max())
    _, first_idx = np.unique(fids, return_index=True)
    return fids, f0, f1 - f0 + 1, first_idx, fids[first_idx] - f0


def _on_grid(vals, n: int, first_idx: np.ndarray, pos_unique: np.ndarray) -> np.ndarray:
    d = np.full(n, np.nan)
    d[pos_unique] = np.asarray(vals, dtype=float)[first_idx]
    return d


def _raw_dense(fids, raw_x, raw_y) -> tuple[np.ndarray, np.ndarray]:
    """The group's RAW positions on its dense grid: the Kalman's input."""
    _fids, _f0, n, first_idx, pos_unique = _grid(fids)
    return _on_grid(raw_x, n, first_idx, pos_unique), _on_grid(raw_y, n, first_idx, pos_unique)


def _derive_group_dense(
    fids,
    xs_sm,
    ys_sm,
    raw_x,
    raw_y,
    method,
    window,
    poly,
    cfg,
    hz,
    *,
    kalman: tuple[KalmanOut, KalmanOut] | None = None,
):
    """Per-group velocity/acceleration + per-frame uncertainty on the dense frame grid (TF-65).

    Velocity/acceleration come from the active smoother (savgol derivative, or finite differences of
    a butterworth/ema-smoothed series, or the coherent Kalman state); the uncertainty always comes
    from a constant-acceleration Kalman/RTS pass on the RAW positions. At a gap-adjacent segment boundary
    (ADR-143), a fitted savgol segment keeps its one-sided velocity and loses only its acceleration; an
    unfitted segment (finite difference) loses velocity and acceleration on the ``r`` rows next to the gap.
    A contiguous group's natural start/end is byte-identical to the row-order path. Returns arrays aligned
    to the input rows (duplicate-frame-safe keep-first), the last one the per-row ``velocity_source`` mark.
    ``kalman`` is the group's (x, y) Kalman output when the caller ran it batched (:func:`kalman_ca_many` on
    :func:`_raw_dense`).
    """
    fids, f0, n, first_idx, pos_unique = _grid(fids)

    def _dense(vals):
        return _on_grid(vals, n, first_idx, pos_unique)

    xd_sm, yd_sm = _dense(xs_sm), _dense(ys_sm)
    xd_r, yd_r = _dense(raw_x), _dense(raw_y)
    dt = 1.0 / hz
    maxg = round(cfg.max_gap_seconds * hz)

    # Always-run CA Kalman/RTS on the RAW positions: the uncertainty source (decoupled from the point
    # smoother), and the coherent point estimate when smoothing_method="kalman".
    kx, ky = kalman if kalman is not None else (kalman_ca(xd_r, dt, cfg), kalman_ca(yd_r, dt, cfg))
    pos_var = kx.pos_var + ky.pos_var
    vel_var = kx.vel_var + ky.vel_var
    acc_var = kx.acc_var + ky.acc_var

    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    ax = np.full(n, np.nan)
    ay = np.full(n, np.nan)
    src = np.full(n, "kalman" if method == "kalman" else "finite_difference", dtype=object)
    if method == "kalman":
        vx, vy, ax, ay = kx.vel.copy(), ky.vel.copy(), kx.acc.copy(), ky.acc.copy()
    else:
        valid = ~(np.isnan(xd_sm) | np.isnan(yd_sm))
        r = window // 2
        for s, e in segments(valid, maxg):
            length = e - s
            xb = bridge_small(xd_sm[s:e], maxg)
            yb = bridge_small(yd_sm[s:e], maxg)
            sv = valid[s:e]
            if method == "savgol" and length >= window:
                vsx = savgol_filter(xb, window, poly, deriv=1, delta=dt)
                vsy = savgol_filter(yb, window, poly, deriv=1, delta=dt)
                asx = savgol_filter(xb, window, poly, deriv=2, delta=dt)
                asy = savgol_filter(yb, window, poly, deriv=2, delta=dt)
            else:  # butterworth / ema, or a short savgol segment: finite differences
                vsx = np.gradient(xb, dt) if length >= 2 else np.full(length, np.nan)
                vsy = np.gradient(yb, dt) if length >= 2 else np.full(length, np.nan)
                asx = np.gradient(np.gradient(xb, dt), dt) if length >= 3 else np.full(length, np.nan)
                asy = np.gradient(np.gradient(yb, dt), dt) if length >= 3 else np.full(length, np.nan)
            vsx, vsy = np.asarray(vsx, float).copy(), np.asarray(vsy, float).copy()
            asx, asy = np.asarray(asx, float).copy(), np.asarray(asy, float).copy()
            # ADR-143 (amends ADR-120 Decision point 1): a gap-adjacent row of a FITTED (savgol) segment keeps its
            # one-sided velocity, marked ``one_sided_fit``, as the segment's natural start and end always did. A
            # finite-difference segment's gap-adjacent rows have no measured error and stay NaN. Acceleration at a
            # gap edge stays NaN (ADR-143 names velocity only). The group's natural start/end is kept, as before.
            fitted = method == "savgol" and length >= window
            if fitted:
                src[s:e] = "savgol_centred"
                src[s : s + r] = "one_sided_fit"
                src[e - r : e] = "one_sided_fit"
            head = min(r, length) if s > 0 else 0
            tail = min(r, length) if e < n else 0
            for seg in (asx, asy) if fitted else (vsx, vsy, asx, asy):
                if head:
                    seg[:head] = np.nan
                if tail:
                    seg[length - tail :] = np.nan
            for seg in (vsx, vsy, asx, asy):
                seg[~sv] = np.nan
            vx[s:e], vy[s:e], ax[s:e], ay[s:e] = vsx, vsy, asx, asy

    dense_idx = fids - f0
    return (
        vx[dense_idx],
        vy[dense_idx],
        ax[dense_idx],
        ay[dense_idx],
        pos_var[dense_idx],
        vel_var[dense_idx],
        acc_var[dense_idx],
        src[dense_idx],
    )


def derive_velocities(
    frames: pd.DataFrame,
    *,
    config: PreprocessConfig | None = None,
) -> pd.DataFrame:
    """Add ``vx``, ``vy``, ``speed`` columns from smoothed positions.

    REQUIRES ``_preprocessed_with`` (and ``x_smoothed``/``y_smoothed``) on
    ``frames`` -- call :func:`smooth_frames` first. Lakehouse-review S4 fix:
    earlier drafts auto-invoked ``smooth_frames`` here, but that meant a
    caller asking for vx/vy/speed got back a DataFrame with FIVE new columns
    instead of the documented three. Loud raise is the principle-of-least-surprise
    choice.

    Output schema additions (all float32 storage; TF-65): ``vx``, ``vy``, ``speed`` (m/s); ``accel_x``,
    ``accel_y``, ``accel`` (m/s^2); and the always-on constant-acceleration Kalman/RTS uncertainty columns
    ``pos_var``, ``vel_var``, ``accel_var`` (decoupled from the point smoother). Velocity/acceleration
    come from the smoother named in ``_preprocessed_with`` (savgol derivative; butterworth/ema finite
    differences; or the coherent Kalman state); a soft plausibility guard then NaNs implausible values.

    ``velocity_source`` (ADR-143) says how each velocity was derived: a ``category`` over
    :data:`VELOCITY_SOURCE_VALUES`. ``savgol_centred`` = a savgol fit with a full centred window;
    ``one_sided_fit`` = the savgol fit on one side, on the first and last ``r`` rows of a fitted segment
    (a track end or a gap edge); ``finite_difference`` = ``np.gradient`` of the positions as the smoother
    left them (raw where the group was too short): a segment shorter than the window, or method
    butterworth/ema; ``kalman`` = the Kalman/RTS state. It is ``<NA>`` on every row with no velocity (no
    velocity, no mark). Under butterworth and ema a gap edge has no velocity; under kalman the smoother's
    value is served, also on a row that is present with no position. Acceleration at a gap edge stays NaN.

    ``speed_source``, where the table has it, follows the speed: ``derived`` where this step wrote one, missing where it
    left none (ADR-145). A row that declares ``unavailable`` keeps that word.

    Examples
    --------
    >>> # See tests/test_derive_velocities.py for runnable example.
    """
    cfg = config or PreprocessConfig.default()
    missing = [c for c in ("_preprocessed_with", "x_smoothed", "y_smoothed") if c not in frames.columns]
    if missing:
        raise ValueError(
            f"derive_velocities: frames missing required column(s) {missing}. "
            "Call silly_kicks.tracking.preprocess.smooth_frames(frames, ...) first."
        )

    sort_cols = ["game_id", "period_id", "is_ball", "player_id", "frame_id"]  # game_id first (TF-65 §4.1a)
    ordered, ball = entity_order(frames, sort_cols)  # is_ball read through the flag seam (ADR-139)
    sorted_frames = ordered.reset_index()
    original_index = sorted_frames["index"].to_numpy()
    sorted_frames = sorted_frames.drop(columns="index")

    # an empty frame has no rate to read: it runs through and returns empty, with this function's columns
    has_rate = "frame_rate" in sorted_frames.columns and len(sorted_frames) > 0
    if has_rate and sorted_frames["frame_rate"].isna().all():  # no rate to read: refused (owner ruling 2026-12-04)
        raise ValueError("derive_velocities: frame_rate is all missing; set it, or drop the column for 25.0 Hz")
    hz = float(sorted_frames["frame_rate"].dropna().iloc[0]) if has_rate else 25.0
    window_frames = max(round(cfg.sg_window_seconds * hz) | 1, cfg.sg_poly_order + 2)
    if window_frames % 2 == 0:
        window_frames += 1

    method_used = _parse_method(frames, cfg)
    x_sm = sorted_frames["x_smoothed"].to_numpy(dtype=float)
    y_sm = sorted_frames["y_smoothed"].to_numpy(dtype=float)
    raw_x = sorted_frames["x"].to_numpy(dtype=float)
    raw_y = sorted_frames["y"].to_numpy(dtype=float)
    fid_all = sorted_frames["frame_id"].to_numpy()
    n = len(sorted_frames)
    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    ax = np.full(n, np.nan)
    ay = np.full(n, np.nan)
    pos_var = np.full(n, np.nan)
    vel_var = np.full(n, np.nan)
    acc_var = np.full(n, np.nan)
    mark = np.full(n, None, dtype=object)

    # W7.3 (spec 2026-11-08 tracking-batch): each group is one contiguous slice of the sorted frames. H10: the
    # Kalman of every group runs batched, shortest dense grid first, a block of _KALMAN_GROUPS_PER_PASS groups at a
    # time; each group's outputs are written to its own rows, so the order is free.
    groups = list(sorted_group_slices(sorted_frames, _GROUP_KEYS, ball=ball))
    spans = [int(fid_all[g].max()) - int(fid_all[g].min()) for g in groups]
    order = sorted(range(len(groups)), key=lambda g: spans[g])
    for start in range(0, len(order), _KALMAN_GROUPS_PER_PASS):
        block = order[start : start + _KALMAN_GROUPS_PER_PASS]
        raw = [_raw_dense(fid_all[groups[g]], raw_x[groups[g]], raw_y[groups[g]]) for g in block]
        kal = kalman_ca_many([s for pair in raw for s in pair], 1.0 / hz, cfg, chunk=2 * len(block))
        for j, g in enumerate(block):
            rows = groups[g]
            gvx, gvy, gax, gay, gpv, gvv, gav, gsrc = _derive_group_dense(
                fid_all[rows],
                x_sm[rows],
                y_sm[rows],
                raw_x[rows],
                raw_y[rows],
                method_used,
                window_frames,
                cfg.sg_poly_order,
                cfg,
                hz,
                kalman=(kal[2 * j], kal[2 * j + 1]),
            )
            vx[rows], vy[rows] = gvx, gvy
            ax[rows], ay[rows] = gax, gay
            pos_var[rows], vel_var[rows], acc_var[rows] = gpv, gvv, gav
            mark[rows] = gsrc

    # F1b (ADR-106): kinematic STORAGE is float32 (compute upcasts at kernel boundaries). NaN preserved.
    sorted_frames["vx"] = np.asarray(vx, dtype=np.float32)
    sorted_frames["vy"] = np.asarray(vy, dtype=np.float32)
    sorted_frames["speed"] = np.sqrt(vx * vx + vy * vy).astype(np.float32)
    # accel COMPONENT columns are accel_x/accel_y (NOT ax/ay -- _kernels.py uses ax/ay as triangle
    # anchor-coordinate columns in add_action_context's merge; a frame "ax"/"ay" collides there).
    sorted_frames["accel_x"] = np.asarray(ax, dtype=np.float32)
    sorted_frames["accel_y"] = np.asarray(ay, dtype=np.float32)
    sorted_frames["accel"] = np.sqrt(ax * ax + ay * ay).astype(np.float32)
    sorted_frames["pos_var"] = np.asarray(pos_var, dtype=np.float32)
    sorted_frames["vel_var"] = np.asarray(vel_var, dtype=np.float32)
    sorted_frames["accel_var"] = np.asarray(acc_var, dtype=np.float32)
    # Soft plausibility guard (TF-65 §4.3): NaN implausible velocity/accel + warn, never raise.
    sorted_frames = apply_plausibility_guard(sorted_frames, cfg)
    # ADR-143: one mark on every row, written AFTER the guard; a row with no velocity (the guard, a missing
    # position, a segment of one row, a finite-difference gap edge) has no mark.
    sorted_frames["velocity_source"] = pd.Categorical(mark, categories=VELOCITY_SOURCE_VALUES)
    sorted_frames.loc[sorted_frames["vx"].isna(), "velocity_source"] = pd.NA
    if "speed_source" in sorted_frames.columns:
        written = np.where(sorted_frames["speed"].notna(), "derived", None)
        declared = sorted_frames["speed_source"].eq(SPEED_SOURCE_UNAVAILABLE).fillna(False).to_numpy(dtype=bool)
        label = np.where(declared, SPEED_SOURCE_UNAVAILABLE, written)
        sorted_frames["speed_source"] = pd.Series(label, index=sorted_frames.index, dtype="object")
    sorted_frames = sorted_frames.iloc[np.argsort(original_index)].reset_index(drop=True)
    return sorted_frames
