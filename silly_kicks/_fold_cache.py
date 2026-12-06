"""The prepared-fold cache of the HPO studies and the one fold scorer they share (refit spec 5.1).

A study evaluates the same CV folds in every trial. Preparing a fold (the row slice, the same-seed negative
subsample, the float arrays and the xgboost quantile input) is the same work each time, so a pool child keeps each
prepared fold once (:func:`prepared_fold`). The key holds every input of the preparation, ``(corpus digest, rows
digest, plan digest, fold, negative_subsample, seed)``: a changed input cannot hit a stale entry. The cache is bounded
to one unit: an entry of another unit (another corpus, rows or plan) clears it, which is the case when the child is
leased to a new unit.

The scorer fits ``xgboost.XGBClassifier`` itself; only the construction of its training matrix reads the cache
(:class:`_PreparedInputClassifier`), so a fit on a cached fold is the classifier's own fit, bit for bit.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

#: ``(corpus digest, rows digest, plan digest, fold, negative_subsample, seed)``.
FoldCacheKey = tuple[str, str, str, int, float, int]


@dataclasses.dataclass
class PreparedFold:
    """One fold, ready to fit: the train and test arrays, and the classifier's quantile input once it is built."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    #: ``(n_jobs, max_bin) -> the training matrix`` the classifier built on the first fit.
    dtrain: dict[tuple[Any, Any], Any] = dataclasses.field(default_factory=dict)


_CACHE: dict[FoldCacheKey, PreparedFold | None] = {}
_CACHE_UNIT: tuple[str, str, str] | None = None


def prepared_fold(key: FoldCacheKey, build: Callable[[], PreparedFold | None]) -> PreparedFold | None:
    """The fold of ``key``, built by ``build`` the first time. A key of another unit clears the cache first."""
    global _CACHE_UNIT
    unit = (key[0], key[1], key[2])
    if unit != _CACHE_UNIT:
        _CACHE.clear()
        _CACHE_UNIT = unit
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def clear_fold_cache() -> None:
    global _CACHE_UNIT
    _CACHE.clear()
    _CACHE_UNIT = None


def fold_cache_keys() -> list[FoldCacheKey]:
    return list(_CACHE)


def prepare_fold(
    x: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    fold_i: int,
    tr: np.ndarray,
    te: np.ndarray,
    *,
    negative_subsample: float | None = None,
    subsample_seed: int = 42,
) -> PreparedFold | None:
    """Fold ``fold_i`` ready to fit, or None for a fold that is not evaluated (a one-class train fold).

    ``negative_subsample`` thins the negatives of the TRAIN fold only (``subsample_seed + fold_i``); the test fold is
    never subsampled. A DataFrame is read as float64 arrays, an array is used as it is.
    """
    y = np.asarray(y)
    if len(np.unique(y[tr])) < 2:
        return None
    if not isinstance(x, pd.DataFrame):
        if negative_subsample:
            raise ValueError("negative_subsample thins a DataFrame fold")
        return PreparedFold(x_train=np.asarray(x[tr]), y_train=y[tr], x_test=np.asarray(x[te]), y_test=y[te])
    x_tr, y_tr = x.iloc[tr], y[tr]
    if negative_subsample:
        from silly_kicks.tracking._two_arm_training import subsample_negatives

        x_tr, y_tr, _ = subsample_negatives(x_tr, y_tr, y_tr, fraction=negative_subsample, seed=subsample_seed + fold_i)
        if len(np.unique(y_tr)) < 2:
            return None
    return PreparedFold(
        x_train=x_tr.to_numpy(dtype=float),
        y_train=np.asarray(y_tr),
        x_test=x.iloc[te].to_numpy(dtype=float),
        y_test=y[te],
    )


@functools.cache
def _prepared_input_classifier() -> type:
    import xgboost as xgb

    class _PreparedInputClassifier(xgb.XGBClassifier):
        """``XGBClassifier`` whose training matrix comes from the prepared fold: built on the first fit, then reused.
        Every other step is the classifier's own ``fit``."""

        _fold: PreparedFold | None = None

        def _create_dmatrix(self, ref: Any, **kwargs: Any) -> Any:
            fold = self._fold
            if fold is None or ref is not None or kwargs.get("data") is not fold.x_train:
                return super()._create_dmatrix(ref, **kwargs)
            key = (self.n_jobs, self.max_bin)
            if key not in fold.dtrain:
                fold.dtrain[key] = super()._create_dmatrix(ref, **kwargs)
            return fold.dtrain[key]

    return _PreparedInputClassifier


def fit_prepared_fold(pf: PreparedFold, xgb_params: dict) -> Any:
    """The classifier fitted on ``pf`` (``xgb_params`` are the classifier's arguments, already pinned)."""
    clf = _prepared_input_classifier()(**xgb_params)
    clf._fold = pf
    clf.fit(pf.x_train, pf.y_train)
    return clf


def score_prepared_fold(pf: PreparedFold, xgb_params: dict) -> tuple[float, float | None, float]:
    """``(log_loss, pr_auc | None, brier)`` of the classifier fitted on ``pf`` and scored on its test fold."""
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

    p = fit_prepared_fold(pf, xgb_params).predict_proba(pf.x_test)[:, 1]
    pr = float(average_precision_score(pf.y_test, p)) if len(np.unique(pf.y_test)) == 2 else None
    return float(log_loss(pf.y_test, p, labels=[0, 1])), pr, float(brier_score_loss(pf.y_test, p))
