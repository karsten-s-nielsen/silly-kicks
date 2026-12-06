"""Pure-numpy calibration metrics (ECE + reliability slope). No optuna, no ``[calibration]`` extra
-- importable by the xtgk retention model + the v2 validation suite + the pass/win-probability trainers.

Bodies single-sourced here (one implementation shared across the drivers). See ADR-036
§Part 3 (the rho calibration gate).

A public module (cycle 3a, renamed from the private ``_calibration_metrics``): ``silly_kicks.calibration`` imports
the ``[calibration]`` extra at once, so these two metrics have their own module, which a core install imports.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ece", "reliability_slope"]


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error (binned |mean_pred - mean_obs|, weighted by bin mass).

    Examples
    --------
    A calibrated forecast has no error; a forecast of 0.9 for events that happen half the time is 0.4 off:

    >>> from silly_kicks.calibration_metrics import ece
    >>> ece([0, 1], [0.0, 1.0])
    0.0
    >>> round(ece([0, 0, 1, 1], [0.9, 0.9, 0.9, 0.9]), 2)
    0.4
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += abs(p[m].mean() - y[m].mean()) * (m.mean())
    return float(e)


def reliability_slope(y, p, n_bins: int = 10) -> float:
    """Reliability-diagram slope: weighted linear fit of binned mean-observed on binned
    mean-predicted. ~1 = calibrated; <1 over-confident; >1 under-confident. NaN if predictions
    don't span >1 occupied bin (slope undefined). Complements ECE (magnitude) with a shape check.

    Examples
    --------
    Two bins whose observed rates equal their forecasts give a slope of 1; one occupied bin gives no slope:

    >>> from silly_kicks.calibration_metrics import reliability_slope
    >>> round(reliability_slope([0, 0, 0, 1, 1, 1, 1, 0], [0.25] * 4 + [0.75] * 4), 2)
    1.0
    >>> import math
    >>> math.isnan(reliability_slope([0, 1], [0.5, 0.5]))
    True
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    mp, mo, w = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            mp.append(p[m].mean())
            mo.append(y[m].mean())
            w.append(m.sum())
    if len(mp) < 2 or np.ptp(mp) < 1e-9:
        return float("nan")
    coef = np.polyfit(np.asarray(mp), np.asarray(mo), 1, w=np.sqrt(np.asarray(w, float)))
    return float(coef[0])
