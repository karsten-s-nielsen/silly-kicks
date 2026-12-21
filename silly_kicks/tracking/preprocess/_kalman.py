"""Constant-acceleration Kalman + RTS smoother (TF-65).

State ``[position, velocity, acceleration]`` per coordinate; a forward Kalman pass followed by a
Rauch-Tung-Striebel backward smoother. A missing frame (NaN measurement) skips the update step
(predict only), so the position variance GROWS through an occlusion gap -- honest uncertainty
rather than a fabricated through-gap value. Used both as the ``smoothing_method="kalman"`` point
estimator and as the always-run per-frame uncertainty source (decoupled from the point smoother).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._config_dataclass import PreprocessConfig


@dataclass(frozen=True)
class KalmanOut:
    """Smoothed 1-D kinematics + the RTS state-variance diagonal (confidence)."""

    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    pos_var: np.ndarray
    vel_var: np.ndarray
    acc_var: np.ndarray


#: Series stacked per batched pass: bounds the (series x frames x 3 x 3) state arrays (16 x 75k frames ~ 260 MB).
KALMAN_STACK = 16


def _model(dt: float, cfg: PreprocessConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """The constant-acceleration model: transition F, measurement h, process noise Q, measurement variance r, I."""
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
    return f_mat, h_vec, q_mat, cfg.kalman_meas_noise_m**2, np.eye(3)


def _nan_out(n: int) -> KalmanOut:
    nan = np.full(n, np.nan)
    return KalmanOut(nan.copy(), nan.copy(), nan.copy(), nan.copy(), nan.copy(), nan.copy())


def _kalman_ca_stack(zs: list[np.ndarray], dt: float, cfg: PreprocessConfig) -> list[KalmanOut]:
    """The forward Kalman pass and the RTS smoother over a STACK of series at once (each with >= 3 valid samples).

    The series are left-aligned on one step axis: series ``i`` occupies steps ``0 .. n_i - 1`` (NaN after, never
    read back). Each step runs every series' predict and update as one ``np.matmul`` over the stack, the update kept
    where the measurement is valid (``np.where``) -- per series the same operations, in the same order, as the
    one-series pass. The output equals the one-series pass within an absolute 1e-10 (the owner's decision 103),
    not in each bit: a BLAS kernel can sum a stacked product in another order by where the row sits in memory
    (numpy 1.26 with OpenBLAS on its generic kernel). The largest difference seen is 2.2e-13. The backward pass
    updates a series only at its own steps ``k <= n_i - 2`` (its last step keeps the filtered state, as in the
    one-series pass).
    """
    m = len(zs)
    lengths = np.array([len(z) for z in zs])
    n = int(lengths.max())
    z_mat = np.full((m, n), np.nan)
    for i, z in enumerate(zs):
        z_mat[i, : len(z)] = z
    valid = ~np.isnan(z_mat)
    f_mat, h_vec, q_mat, r_scalar, eye3 = _model(dt, cfg)

    xs_f = np.zeros((m, n, 3))
    ps_f = np.zeros((m, n, 3, 3))
    xp_a = np.zeros((m, n, 3))
    pp_a = np.zeros((m, n, 3, 3))
    x = np.zeros((m, 3))
    x[:, 0] = z_mat[np.arange(m), np.argmax(valid, axis=1)]
    p = np.broadcast_to(np.diag([1.0, 10.0, 10.0]), (m, 3, 3)).copy()
    for k in range(n):
        xp = (f_mat @ x[:, :, None])[:, :, 0]
        pp = f_mat @ p @ f_mat.T + q_mat
        xp_a[:, k], pp_a[:, k] = xp, pp
        s = pp[:, 0, 0] + r_scalar
        gain = pp[:, :, 0] / s[:, None]
        x_upd = xp + gain * (z_mat[:, k] - xp[:, 0])[:, None]
        p_upd = (eye3 - gain[:, :, None] * h_vec[None, None, :]) @ pp
        v = valid[:, k]
        x = np.where(v[:, None], x_upd, xp)
        p = np.where(v[:, None, None], p_upd, pp)
        xs_f[:, k], ps_f[:, k] = x, p

    xs_s = xs_f.copy()
    ps_s = ps_f.copy()
    for k in range(n - 2, -1, -1):
        active = k <= lengths - 2
        c_mat = ps_f[:, k] @ f_mat.T @ np.linalg.inv(pp_a[:, k + 1])
        x_new = xs_f[:, k] + (c_mat @ (xs_s[:, k + 1] - xp_a[:, k + 1])[:, :, None])[:, :, 0]
        p_new = ps_f[:, k] + c_mat @ (ps_s[:, k + 1] - pp_a[:, k + 1]) @ c_mat.transpose(0, 2, 1)
        xs_s[:, k] = np.where(active[:, None], x_new, xs_s[:, k])
        ps_s[:, k] = np.where(active[:, None, None], p_new, ps_s[:, k])

    return [
        KalmanOut(
            pos=xs_s[i, :ni, 0].copy(),
            vel=xs_s[i, :ni, 1].copy(),
            acc=xs_s[i, :ni, 2].copy(),
            pos_var=ps_s[i, :ni, 0, 0].copy(),
            vel_var=ps_s[i, :ni, 1, 1].copy(),
            acc_var=ps_s[i, :ni, 2, 2].copy(),
        )
        for i, ni in enumerate(lengths.tolist())
    ]


def kalman_ca_many(
    series: list[np.ndarray], dt: float, config: PreprocessConfig | None = None, *, chunk: int | None = None
) -> list[KalmanOut]:
    """:func:`kalman_ca` of every series of ``series`` (any lengths), run ``chunk`` series per batched pass.

    A series with fewer than 3 valid samples gets the all-NaN output, as in :func:`kalman_ca`; the others are
    stacked shortest first, so a pass holds series of similar length. The outputs are in the input order. ``chunk``
    None means :data:`KALMAN_STACK`.
    """
    cfg = config or PreprocessConfig.default()
    chunk = KALMAN_STACK if chunk is None else chunk
    zs = [np.asarray(s, dtype=np.float64) for s in series]
    out: list[KalmanOut | None] = [None] * len(zs)
    enough = []
    for i, z in enumerate(zs):
        if int((~np.isnan(z)).sum()) < 3:
            out[i] = _nan_out(len(z))
        else:
            enough.append(i)
    order = sorted(enough, key=lambda i: len(zs[i]))
    for start in range(0, len(order), chunk):
        part = order[start : start + chunk]
        for i, res in zip(part, _kalman_ca_stack([zs[i] for i in part], dt, cfg), strict=True):
            out[i] = res
    return [o for o in out if o is not None]


def kalman_ca(values: np.ndarray, dt: float, config: PreprocessConfig | None = None) -> KalmanOut:
    """Constant-acceleration Kalman + RTS smoother over a 1-D measurement series.

    ``values`` is one coordinate on a (dense) frame grid; NaN entries are treated as non-detections
    (predict-only). Returns position / velocity / acceleration and the position-variance trace. One series through
    the batched pass of :func:`kalman_ca_many` (one implementation).
    """
    return kalman_ca_many([values], dt, config)[0]
