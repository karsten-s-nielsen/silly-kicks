"""What the two causal harnesses share (``validate_xshot_causal.py``, ``validate_xcross_causal.py``)."""

from __future__ import annotations

import numpy as np


def _sensitivity_block(Z, X, Y, *, seed: int, **kwargs) -> dict:
    """TF-71 unmeasured-confounding sensitivity for the harness memo (JSON-safe). The matched ATT stays
    the headline; this is the ZSB IPW-MSM + E-value companion, with the construct-validity caveat.
    `**kwargs` (gammas / n_boot / alpha / reg_adjust) pass through; the harness uses the defaults."""
    import dataclasses
    import math

    from silly_kicks.causal.sensitivity import sensitivity_analysis

    r = sensitivity_analysis(
        np.asarray(Z, dtype=int), np.asarray(X, dtype=float), np.asarray(Y, dtype=float), seed=seed, **kwargs
    )
    d = dataclasses.asdict(r)
    if not math.isfinite(d["gamma_star"]):
        d["gamma_star"] = "inf"  # JSON-safe (never emit a bare Infinity token)
    d["caveat"] = (
        "MSM on the IPW-ATT (faithful ZSB); gamma_star is a property of the IPW-ATT, NOT a certificate "
        "for the matched ATT (point agreement is necessary, not sufficient). E-value on the IPW RR. Does "
        "not establish causality or detect model misspecification."
    )
    return d


def _col_means_ignoring_missing(X: np.ndarray, miss: np.ndarray) -> np.ndarray:
    """Per-column mean over the finite entries; an ALL-missing column -> 0.0 (no nanmean-of-empty
    warning -- a fully-missing confounder carries no information, so 0 is the neutral fill)."""
    masked = np.where(miss, np.nan, X)
    has = np.isfinite(masked).any(axis=0)
    cm = np.zeros(X.shape[1], dtype=float)
    if has.any():
        cm[has] = np.nanmean(masked[:, has], axis=0)
    return cm


def _impute_with_indicator(X_gk: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Missing-indicator method (M2): a ``gk_missing`` column (1 if ANY GK col is NaN) + mean
    imputation. The indicator carries the missingness signal so imputation doesn't fabricate the
    confounder-of-interest. Returns (X_gk_imputed_with_indicator, indicator, nan_fraction)."""
    if X_gk.size == 0:
        return X_gk, np.zeros(len(X_gk)), 0.0
    miss = ~np.isfinite(X_gk)
    indicator = miss.any(axis=1).astype(float)
    nan_fraction = float(miss.any(axis=1).mean())
    col_mean = _col_means_ignoring_missing(X_gk, miss)
    imp = X_gk.copy()
    imp[miss] = np.take(col_mean, np.where(miss)[1])
    return np.hstack([imp, indicator.reshape(-1, 1)]), indicator, nan_fraction


def _mean_impute(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return X
    miss = ~np.isfinite(X)
    cm = _col_means_ignoring_missing(X, miss)
    out = X.copy()
    out[miss] = np.take(cm, np.where(miss)[1])
    return out


def _overlap_fraction(ps: np.ndarray, Z: np.ndarray) -> float:
    """Fraction of treated whose PS lies within [min, max] of the control PS (common support;
    a RANGE check -- no density trimming, stated in the report, R3-L4)."""
    t, c = ps[Z == 1], ps[Z == 0]
    if len(t) == 0 or len(c) == 0:
        return 0.0
    return float(((t >= c.min()) & (t <= c.max())).mean())
