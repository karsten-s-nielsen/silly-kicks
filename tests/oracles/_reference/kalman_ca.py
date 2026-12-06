"""Oracle reference (refit spec 5.8b and 9): the constant-acceleration Kalman as it stood before the batched form,
with its two callers -- ``kalman_ca`` (one series per call), ``_derive_group_dense`` / ``derive_velocities`` and
``_smooth_positions_dense`` / ``smooth_frames`` (one Kalman call per group and coordinate). Source:
silly_kicks/tracking/preprocess/_kalman.py, _velocity.py and _smoothing.py at main 6eee84ce (unchanged on this branch
before the batched form), copied verbatim with their names, so they call one another; the one change is the function-local
``from ._kalman import kalman_ca`` of ``_smooth_positions_dense``, dropped so it calls this module's ``kalman_ca``.
The helpers the batched form does not change are imported from the live modules. Test-only:
tests/oracles/test_kalman_ca_oracle.py and scripts/oracles/kalman_ca.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.tracking.preprocess._config_dataclass import PreprocessConfig
from silly_kicks.tracking.preprocess._densify import bridge_small, densify_group, segments
from silly_kicks.tracking.preprocess._guard import apply_plausibility_guard
from silly_kicks.tracking.preprocess._kalman import KalmanOut
from silly_kicks.tracking.preprocess._savgol import savgol_filter_exact
from silly_kicks.tracking.preprocess._smoothing import _provenance_tag, _smooth_one
from silly_kicks.tracking.preprocess._velocity import _GROUP_KEYS, _parse_method


def kalman_ca(values: np.ndarray, dt: float, config: PreprocessConfig | None = None) -> KalmanOut:
    """Constant-acceleration Kalman + RTS smoother over a 1-D measurement series.

    ``values`` is one coordinate on a (dense) frame grid; NaN entries are treated as non-detections
    (predict-only). Returns position / velocity / acceleration and the position-variance trace.
    """
    cfg = config or PreprocessConfig.default()
    z = np.asarray(values, dtype=np.float64)
    n = len(z)
    nan = np.full(n, np.nan)
    valid = ~np.isnan(z)
    if int(valid.sum()) < 3:
        return KalmanOut(nan.copy(), nan.copy(), nan.copy(), nan.copy(), nan.copy(), nan.copy())

    f_mat = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    h_vec = np.array([1.0, 0.0, 0.0])
    sj = cfg.kalman_jerk_std
    q_mat = (
        sj
        * sj
        * np.array(
            [
                [dt**5 / 20.0, dt**4 / 8.0, dt**3 / 6.0],
                [dt**4 / 8.0, dt**3 / 3.0, dt**2 / 2.0],
                [dt**3 / 6.0, dt**2 / 2.0, dt],
            ]
        )
    )
    r_scalar = cfg.kalman_meas_noise_m**2
    eye3 = np.eye(3)

    xs_f = np.zeros((n, 3))
    ps_f = np.zeros((n, 3, 3))
    xp_a = np.zeros((n, 3))
    pp_a = np.zeros((n, 3, 3))
    x = np.array([z[int(np.argmax(valid))], 0.0, 0.0])
    p = np.diag([1.0, 10.0, 10.0])
    for k in range(n):
        xp = f_mat @ x
        pp = f_mat @ p @ f_mat.T + q_mat
        xp_a[k], pp_a[k] = xp, pp
        if valid[k]:
            s = pp[0, 0] + r_scalar
            gain = pp[:, 0] / s
            x = xp + gain * (z[k] - xp[0])
            p = (eye3 - np.outer(gain, h_vec)) @ pp
        else:
            x, p = xp, pp
        xs_f[k], ps_f[k] = x, p

    xs_s = xs_f.copy()
    ps_s = ps_f.copy()
    for k in range(n - 2, -1, -1):
        c_mat = ps_f[k] @ f_mat.T @ np.linalg.inv(pp_a[k + 1])
        xs_s[k] = xs_f[k] + c_mat @ (xs_s[k + 1] - xp_a[k + 1])
        ps_s[k] = ps_f[k] + c_mat @ (ps_s[k + 1] - pp_a[k + 1]) @ c_mat.T

    return KalmanOut(
        pos=xs_s[:, 0],
        vel=xs_s[:, 1],
        acc=xs_s[:, 2],
        pos_var=ps_s[:, 0, 0],
        vel_var=ps_s[:, 1, 1],
        acc_var=ps_s[:, 2, 2],
    )


def _derive_group_dense(fids, xs_sm, ys_sm, raw_x, raw_y, method, window, poly, cfg, hz):
    """Per-group velocity/acceleration + per-frame uncertainty on the dense frame grid (TF-65).

    Velocity/acceleration come from the active smoother (savgol derivative, or finite differences of
    a butterworth/ema-smoothed series, or the coherent Kalman state); the uncertainty always comes
    from a constant-acceleration Kalman/RTS pass on the RAW positions. Edge-NaN is applied only at
    gap-adjacent segment boundaries, so a contiguous group's natural start/end is byte-identical to
    the row-order path. Returns arrays aligned to the input rows (duplicate-frame-safe keep-first).
    """
    fids = np.asarray(fids, dtype=int)
    f0, f1 = int(fids.min()), int(fids.max())
    n = f1 - f0 + 1
    _, first_idx = np.unique(fids, return_index=True)
    pos_unique = fids[first_idx] - f0

    def _dense(vals):
        d = np.full(n, np.nan)
        d[pos_unique] = np.asarray(vals, dtype=float)[first_idx]
        return d

    xd_sm, yd_sm = _dense(xs_sm), _dense(ys_sm)
    xd_r, yd_r = _dense(raw_x), _dense(raw_y)
    dt = 1.0 / hz
    maxg = round(cfg.max_gap_seconds * hz)

    # Always-run CA Kalman/RTS on the RAW positions: the uncertainty source (decoupled from the point
    # smoother), and the coherent point estimate when smoothing_method="kalman".
    kx = kalman_ca(xd_r, dt, cfg)
    ky = kalman_ca(yd_r, dt, cfg)
    pos_var = kx.pos_var + ky.pos_var
    vel_var = kx.vel_var + ky.vel_var
    acc_var = kx.acc_var + ky.acc_var

    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    ax = np.full(n, np.nan)
    ay = np.full(n, np.nan)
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
                # The exact-weight Savitzky-Golay on BOTH sides of the Kalman oracle (the oracle rule holds every other
                # change equal; refit 4.144.0, the cross-machine finding).
                vsx = savgol_filter_exact(xb, window, poly, deriv=1, delta=dt)
                vsy = savgol_filter_exact(yb, window, poly, deriv=1, delta=dt)
                asx = savgol_filter_exact(xb, window, poly, deriv=2, delta=dt)
                asy = savgol_filter_exact(yb, window, poly, deriv=2, delta=dt)
            else:  # butterworth / ema, or a short savgol segment: finite differences
                vsx = np.gradient(xb, dt) if length >= 2 else np.full(length, np.nan)
                vsy = np.gradient(yb, dt) if length >= 2 else np.full(length, np.nan)
                asx = np.gradient(np.gradient(xb, dt), dt) if length >= 3 else np.full(length, np.nan)
                asy = np.gradient(np.gradient(yb, dt), dt) if length >= 3 else np.full(length, np.nan)
            vsx, vsy = np.asarray(vsx, float).copy(), np.asarray(vsy, float).copy()
            asx, asy = np.asarray(asx, float).copy(), np.asarray(asy, float).copy()
            # Edge-NaN ONLY at gap-adjacent boundaries (s>0 / e<n); the group's natural start/end is kept.
            if r > 0 and s > 0:
                for seg in (vsx, vsy, asx, asy):
                    seg[: min(r, length)] = np.nan
            if r > 0 and e < n:
                for seg in (vsx, vsy, asx, asy):
                    seg[max(0, length - r) :] = np.nan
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
    sorted_frames = frames.sort_values(sort_cols, kind="mergesort").reset_index()
    original_index = sorted_frames["index"].to_numpy()
    sorted_frames = sorted_frames.drop(columns="index")

    hz = float(sorted_frames["frame_rate"].dropna().iloc[0]) if "frame_rate" in sorted_frames.columns else 25.0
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

    for _key, idx in sorted_frames.groupby(_GROUP_KEYS, dropna=False).groups.items():
        idx_arr = np.asarray(list(idx), dtype=int)
        gvx, gvy, gax, gay, gpv, gvv, gav = _derive_group_dense(
            fid_all[idx_arr],
            x_sm[idx_arr],
            y_sm[idx_arr],
            raw_x[idx_arr],
            raw_y[idx_arr],
            method_used,
            window_frames,
            cfg.sg_poly_order,
            cfg,
            hz,
        )
        vx[idx_arr], vy[idx_arr] = gvx, gvy
        ax[idx_arr], ay[idx_arr] = gax, gay
        pos_var[idx_arr], vel_var[idx_arr], acc_var[idx_arr] = gpv, gvv, gav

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
    sorted_frames = sorted_frames.iloc[np.argsort(original_index)].reset_index(drop=True)
    return sorted_frames


def _smooth_positions_dense(
    frame_ids: np.ndarray,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    method: str,
    window: int,
    poly: int,
    cfg: PreprocessConfig,
    hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth one group on its dense ``frame_id`` grid (TF-65 §4.1).

    Densify -> bridge small gaps -> smooth per segment (split at runs > max_gap) -> map back to the
    group's rows by ``frame_id`` (duplicate-frame-safe). Kalman handles gaps natively (whole-series).
    Byte-identical to the row-order path on a contiguous single-detection-run group.
    """
    g = pd.DataFrame(
        {"frame_id": np.asarray(frame_ids), "x": np.asarray(x_vals, float), "y": np.asarray(y_vals, float)}
    )
    full, xd, yd, _real = densify_group(g)
    f0 = int(full[0])
    dense_idx = np.asarray(frame_ids, dtype=int) - f0
    if method == "kalman":
        dt = 1.0 / hz
        xs = kalman_ca(xd, dt, cfg).pos
        ys = kalman_ca(yd, dt, cfg).pos
        return xs[dense_idx], ys[dense_idx]
    maxg = round(cfg.max_gap_seconds * hz)
    valid = ~(np.isnan(xd) | np.isnan(yd))
    xs = np.full(len(xd), np.nan)
    ys = np.full(len(yd), np.nan)
    for s, e in segments(valid, maxg):
        xb = bridge_small(xd[s:e], maxg)
        yb = bridge_small(yd[s:e], maxg)
        sv = valid[s:e]
        xss = np.asarray(_smooth_one(xb, method, window, poly, cfg, hz), dtype=float).copy()
        yss = np.asarray(_smooth_one(yb, method, window, poly, cfg, hz), dtype=float).copy()
        xss[~sv] = np.nan
        yss[~sv] = np.nan
        xs[s:e] = xss
        ys[s:e] = yss
    return xs[dense_idx], ys[dense_idx]


def smooth_frames(
    frames: pd.DataFrame,
    *,
    config: PreprocessConfig | None = None,
    method: str | None = None,
) -> pd.DataFrame:
    """Smooth player/ball position columns; emit additive ``x_smoothed``/``y_smoothed``.

    Raw ``x``/``y`` columns are preserved unchanged. The chosen method + key
    parameters are recorded in a per-row ``_preprocessed_with`` column.

    Parameters
    ----------
    frames : pd.DataFrame
        Long-form tracking frames matching TRACKING_FRAMES_COLUMNS.
    config : PreprocessConfig or None
        Smoothing config. Defaults to ``PreprocessConfig.default()``.
    method : {"savgol", "ema", "butterworth", "kalman"} or None
        Override ``config.smoothing_method`` for this call.

    Returns
    -------
    pd.DataFrame
        Frames with additional ``x_smoothed``, ``y_smoothed``, ``_preprocessed_with``
        columns. Original ``x``/``y`` are bit-identical to the input.

    Idempotent: a re-call with the same config returns equal output (detected via
    the existing ``_preprocessed_with`` column).

    Examples
    --------
    >>> # See tests/test_smooth_frames.py for runnable example.
    """
    cfg = config or PreprocessConfig.default()
    method_used = method or cfg.smoothing_method or "savgol"
    tag = _provenance_tag(cfg, method_used)

    if "_preprocessed_with" in frames.columns and (frames["_preprocessed_with"] == tag).all():
        out = frames.copy()
        if "x_smoothed" in out.columns and "y_smoothed" in out.columns:
            return out

    sort_cols = ["game_id", "period_id", "is_ball", "player_id", "frame_id"]  # game_id first (A-31)
    sorted_frames = frames.sort_values(sort_cols, kind="mergesort").reset_index()
    original_index = sorted_frames["index"].to_numpy()
    sorted_frames = sorted_frames.drop(columns="index")

    hz = float(sorted_frames["frame_rate"].dropna().iloc[0]) if "frame_rate" in sorted_frames.columns else 25.0
    # SG requires odd window_length >= poly_order + 2.
    # `int(round(x)) | 1` forces odd, but `max(odd, even)` can still yield even
    # when poly_order + 2 (the lower bound) is even -- re-odd-ify after the max.
    window_frames = max(round(cfg.sg_window_seconds * hz) | 1, cfg.sg_poly_order + 2)
    if window_frames % 2 == 0:
        window_frames += 1

    x_smoothed = np.full(len(sorted_frames), np.nan)
    y_smoothed = np.full(len(sorted_frames), np.nan)

    if method_used not in ("savgol", "ema", "butterworth", "kalman"):
        raise ValueError(f"smooth_frames: unsupported method={method_used!r}")

    # Each group is smoothed on its dense frame_id grid (TF-65 §4.1): a non-detection becomes a
    # NaN-position run the max_gap cap handles, and segments split at runs > max_gap so no window
    # spans a big gap. Contiguous single-detection-run groups are byte-identical to the old row path.
    for _key, idx in sorted_frames.groupby(_GROUP_KEYS, dropna=False).groups.items():
        idx_arr = np.asarray(list(idx), dtype=int)
        fids = sorted_frames.loc[idx_arr, "frame_id"].to_numpy()
        x_vals = sorted_frames.loc[idx_arr, "x"].to_numpy(dtype=float)
        y_vals = sorted_frames.loc[idx_arr, "y"].to_numpy(dtype=float)
        xs, ys = _smooth_positions_dense(fids, x_vals, y_vals, method_used, window_frames, cfg.sg_poly_order, cfg, hz)
        x_smoothed[idx_arr] = xs
        y_smoothed[idx_arr] = ys

    # F1b (ADR-106): smoothed-position STORAGE is float32, matching the float32 coordinate columns.
    sorted_frames["x_smoothed"] = x_smoothed.astype(np.float32)
    sorted_frames["y_smoothed"] = y_smoothed.astype(np.float32)

    sorted_frames = sorted_frames.iloc[np.argsort(original_index)].reset_index(drop=True)
    # ADR-103 F1a: `category` -- a match-constant string across every row (the single biggest object
    # column, ~210 MB on a GS half). Static/set-once (only re-stamped whole-column by an idempotent
    # re-run; reflect leaves it as an "invariant" kind), so `category` is safe here (unlike the dynamic
    # team_attacking_direction/speed_source/visibility). See feedback_category_dtype_only_for_static_columns.
    sorted_frames["_preprocessed_with"] = pd.Categorical([tag] * len(sorted_frames))
    sorted_frames.attrs["preprocess"] = tag
    return sorted_frames
