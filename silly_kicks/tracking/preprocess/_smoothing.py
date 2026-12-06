"""smooth_frames -- Savitzky-Golay or EMA smoothing of player/ball positions.

References
----------
Savitzky, A., & Golay, M. J. E. (1964). "Smoothing and Differentiation of Data
by Simplified Least Squares Procedures." Analytical Chemistry, 36(8), 1627-1639.

See NOTICE for full bibliographic citation.

TF-65 §4.1b -- two gap-fill stages, complementary not overlapping: this function's internal dense-grid
reindex handles MISSING ROWS (non-detections); the standalone ``interpolate_frames`` fills NaN-position
runs BETWEEN existing rows. Both honour the same ``max_gap_seconds`` cap. Default-pipeline order is
``interpolate_frames`` -> ``smooth_frames``/``derive_velocities``; the reindex is idempotent w.r.t.
already-filled frames, so there is no double-fill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema as _schema
from ._config_dataclass import PreprocessConfig
from ._densify import bridge_small, densify_group, entity_order, segments, sorted_group_slices

# game_id in the key so a two-game frame never smooths one entity's series across the game boundary (review A-31;
# the defect fixed in resample_frames this cycle). Single-game frames are byte-identical (game_id is constant).
_GROUP_KEYS = ["game_id", "period_id", "is_ball", "player_id"]


def _provenance_tag(config: PreprocessConfig, method_used: str) -> str:
    # butterworth gets its OWN tag so the savgol/ema tags stay byte-identical (Hyrum's law).
    if method_used == "butterworth":
        return f"method=butterworth|bw_cutoff_hz={config.butterworth_cutoff_hz}|bw_order={config.butterworth_order}"
    return (
        f"method={method_used}|sg_window_s={config.sg_window_seconds}|"
        f"sg_poly={config.sg_poly_order}|ema_alpha={config.ema_alpha}"
    )


def _butterworth_per_group(values: np.ndarray, hz: float, config: PreprocessConfig) -> np.ndarray:
    # Mirror _savgol_per_group's NaN handling: interior NaN bridged, filtered, then restored. A group shorter
    # than sosfiltfilt's pad passes through unchanged.
    from ._butterworth import butterworth_lowpass, butterworth_min_length

    if len(values) < butterworth_min_length(hz, config.butterworth_cutoff_hz, config.butterworth_order):
        return values.copy()
    nan_idx = np.flatnonzero(np.isnan(values))
    valid_idx = np.flatnonzero(~np.isnan(values))
    if len(valid_idx) == 0:
        return values.copy()
    out = values.copy()
    if len(nan_idx) > 0:
        idx = np.arange(len(values))
        out[nan_idx] = np.interp(idx[nan_idx], idx[valid_idx], values[valid_idx])
    smoothed = butterworth_lowpass(out, hz, config.butterworth_cutoff_hz, config.butterworth_order)
    if len(nan_idx) > 0:
        smoothed[nan_idx] = np.nan
    return smoothed


def _savgol_per_group(values: np.ndarray, window_frames: int, poly_order: int) -> np.ndarray:
    if len(values) < window_frames or window_frames < poly_order + 2:
        return values.copy()  # too short -- pass through
    # Use integer-index assignment via np.flatnonzero so pyright's stricter numpy stubs
    # accept the SetIndex argument (bool-mask NDArray[Any] is not assignable to SetIndex
    # in numpy 2.x stubs; integer-array indexing is always assignable).
    nan_idx = np.flatnonzero(np.isnan(values))
    valid_idx = np.flatnonzero(~np.isnan(values))
    out = values.copy()
    if len(valid_idx) == 0:
        return out
    if len(nan_idx) > 0:
        idx = np.arange(len(values))
        out[nan_idx] = np.interp(idx[nan_idx], idx[valid_idx], values[valid_idx])
    # The exact-weight Savitzky-Golay (`_savgol`): scipy's savgol_filter solves its weights with LAPACK, whose bits
    # vary by machine and library version (refit 4.144.0, the cross-machine finding).
    from ._savgol import savgol_filter_exact

    smoothed: np.ndarray = savgol_filter_exact(out, window_frames, poly_order)
    if len(nan_idx) > 0:
        smoothed[nan_idx] = np.nan
    return smoothed


def _ema_per_group(values: np.ndarray, alpha: float) -> np.ndarray:
    nan_idx = np.flatnonzero(np.isnan(values))
    # Newer pandas Series.ewm(...).to_numpy() returns a read-only view on Python 3.11+;
    # explicit copy makes the result writeable for the NaN-restore step below.
    out = np.array(pd.Series(values).ewm(alpha=alpha, adjust=False).mean().to_numpy(), copy=True)
    if len(nan_idx) > 0:
        out[nan_idx] = np.nan
    return out


def _smooth_one(
    values: np.ndarray, method: str, window: int, poly: int, cfg: PreprocessConfig, hz: float
) -> np.ndarray:
    """Smooth a single contiguous (bridged) segment via the chosen method."""
    if method == "savgol":
        return _savgol_per_group(values, window, poly)
    if method == "ema":
        return _ema_per_group(values, cfg.ema_alpha)
    if method == "butterworth":
        return _butterworth_per_group(values, hz, cfg)
    raise ValueError(f"smooth_frames: unsupported method={method!r}")


#: Groups whose two coordinates share one batched Kalman pass in ``smooth_frames`` (two series per group).
_KALMAN_GROUPS_PER_PASS = 8


def _dense_positions(frame_ids: np.ndarray, x_vals: np.ndarray, y_vals: np.ndarray):
    """A group's positions on its dense ``frame_id`` grid, and each row's place on it: ``(xd, yd, dense_idx)``."""
    g = pd.DataFrame(
        {"frame_id": np.asarray(frame_ids), "x": np.asarray(x_vals, float), "y": np.asarray(y_vals, float)}
    )
    full, xd, yd, _real = densify_group(g)
    return xd, yd, np.asarray(frame_ids, dtype=int) - int(full[0])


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
    xd, yd, dense_idx = _dense_positions(frame_ids, x_vals, y_vals)
    if method == "kalman":
        from ._kalman import kalman_ca_many

        kx, ky = kalman_ca_many([xd, yd], 1.0 / hz, cfg)
        return kx.pos[dense_idx], ky.pos[dense_idx]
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
    ordered, ball = entity_order(frames, sort_cols)  # is_ball read through the flag seam (ADR-139)
    sorted_frames = ordered.reset_index()
    original_index = sorted_frames["index"].to_numpy()
    sorted_frames = sorted_frames.drop(columns="index")

    # an empty frame has no rate to read: it runs through and returns empty, with this function's columns
    has_rate = "frame_rate" in sorted_frames.columns and len(sorted_frames) > 0
    if has_rate and sorted_frames["frame_rate"].isna().all():  # no rate to read: refused (owner ruling 2026-12-04)
        raise ValueError("smooth_frames: frame_rate is all missing; set it, or drop the column for 25.0 Hz")
    hz = float(sorted_frames["frame_rate"].dropna().iloc[0]) if has_rate else 25.0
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
    # W7.3 (spec 2026-11-08 tracking-batch): the frames are sorted on the group keys, so each group is one
    # contiguous slice -- no groupby, no per-group index list (a NA key is its own group, as groupby(dropna=False)).
    groups = list(sorted_group_slices(sorted_frames, _GROUP_KEYS, ball=ball))
    fid_all = sorted_frames["frame_id"].to_numpy()
    x_all = sorted_frames["x"].to_numpy(dtype=float)
    y_all = sorted_frames["y"].to_numpy(dtype=float)
    if method_used == "kalman":
        # Every group's Kalman runs batched: shortest dense grid first, a block of groups per pass.
        from ._kalman import kalman_ca_many

        spans = [int(fid_all[g].max()) - int(fid_all[g].min()) for g in groups]
        order = sorted(range(len(groups)), key=lambda g: spans[g])
        for start in range(0, len(order), _KALMAN_GROUPS_PER_PASS):
            block = order[start : start + _KALMAN_GROUPS_PER_PASS]
            dense = [_dense_positions(fid_all[groups[g]], x_all[groups[g]], y_all[groups[g]]) for g in block]
            kal = kalman_ca_many([s for xd, yd, _i in dense for s in (xd, yd)], 1.0 / hz, cfg, chunk=2 * len(block))
            for j, g in enumerate(block):
                dense_idx = dense[j][2]
                x_smoothed[groups[g]] = kal[2 * j].pos[dense_idx]
                y_smoothed[groups[g]] = kal[2 * j + 1].pos[dense_idx]
    else:
        for idx_arr in groups:
            xs, ys = _smooth_positions_dense(
                fid_all[idx_arr], x_all[idx_arr], y_all[idx_arr], method_used, window_frames, cfg.sg_poly_order, cfg, hz
            )
            x_smoothed[idx_arr] = xs
            y_smoothed[idx_arr] = ys

    # F1b (ADR-106): smoothed-position STORAGE is the one frame storage dtype (float32; owner ruling 17), read now.
    storage = np.dtype(_schema.FRAME_FLOAT_STORAGE_DTYPE)
    sorted_frames["x_smoothed"] = x_smoothed.astype(storage)
    sorted_frames["y_smoothed"] = y_smoothed.astype(storage)

    sorted_frames = sorted_frames.iloc[np.argsort(original_index)].reset_index(drop=True)
    # ADR-103 F1a: `category` -- a match-constant string across every row (the single biggest object
    # column, ~210 MB on a GS half). Static/set-once (only re-stamped whole-column by an idempotent
    # re-run; reflect leaves it as an "invariant" kind), so `category` is safe here (unlike the dynamic
    # team_attacking_direction/speed_source/visibility). See feedback_category_dtype_only_for_static_columns.
    sorted_frames["_preprocessed_with"] = pd.Categorical([tag] * len(sorted_frames))
    sorted_frames.attrs["preprocess"] = tag
    return sorted_frames
