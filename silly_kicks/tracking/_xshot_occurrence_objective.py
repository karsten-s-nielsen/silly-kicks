"""ruthless CachedObjective for xShotOccurrence HPO (ADR-009 pattern).

prepare(): build the trial-invariant (X, y, groups) per provider once.
evaluate_patch(): fit XGBoost with the candidate hyperparams + GroupKFold CV,
return held-out log-loss (+ PR-AUC/Brier diagnostics).
evaluate(): independent monolith (recompute), so assert_cache_equivalence is
non-tautological to 1e-9.

NOT imported by silly_kicks/__init__ or by the inference path. Requires the
[train] extra (ruthless-efficiency[optuna] + xgboost).

Note (spec S2): unlike TF-24 (where feature extraction is the per-trial cost the
cache eliminates), here feature extraction happens upstream in the trainer, so
prepare() only concats pre-built X and the expensive XGB fit+CV runs per-trial in
BOTH paths. The CachedObjective shape is kept for consistency with the house
pattern + the assert_cache_equivalence correctness gate, not for a speedup.

See NOTICE for full bibliographic citations.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
import pandas as pd
from ruthless.result import Candidate, Metrics

# These live in _two_arm_training (the one home of both objectives' folds); the names marked F401 stay bound
# here for the TwoArmTraining fields and the tests.
from silly_kicks.tracking._two_arm_training import (
    _SEARCH_KEYS,
    _cv_logloss,
    _pinned_params,  # noqa: F401
)
from silly_kicks.tracking._two_arm_training import _combine_folds as combine_folds
from silly_kicks.tracking._two_arm_training import _cv_fold_plan as cv_fold_plan  # noqa: F401
from silly_kicks.tracking._two_arm_training import _eval_fold as eval_fold  # noqa: F401


@dataclasses.dataclass
class _Invariant:
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray


class XShotOccurrenceObjective:
    """CachedObjective: minimize held-out log-loss over XGBoost hyperparameters.

    Examples
    --------
    >>> # obj = XShotOccurrenceObjective(fold={"synthetic": [(X, y, groups)]})
    >>> # inv = obj.prepare(); obj.evaluate_patch(inv, candidate)["logloss"]
    """

    patch_params = frozenset(_SEARCH_KEYS)

    def __init__(
        self,
        *,
        fold: dict[str, list[tuple]],
        negative_subsample: float | None = None,
        subsample_seed: int = 42,
        fold_map: Callable[[dict], dict[str, tuple | None]] | None = None,
    ) -> None:
        self._fold = fold
        # ADR-128 ruling 4: ``fold_map(params) -> {int_key(fold_i): eval_fold result}`` evaluates the
        # trial's folds in parallel (an InnerPool); combined in SORTED key order, so numerics are unchanged.
        self._fold_map = fold_map
        # TRAIN-fold-only negative subsampling (PR-S80 M3); off by default. Never touches eval folds.
        self._negative_subsample = negative_subsample
        self._subsample_seed = subsample_seed

    def prepare(self) -> _Invariant:
        """Build the trial-independent (X, y, groups) invariant once.

        Examples
        --------
        >>> # inv = obj.prepare()
        """
        Xs, ys, gs = [], [], []
        for matches in self._fold.values():
            for X, y, groups in matches:
                Xs.append(X)
                ys.append(np.asarray(y, dtype=int))
                gs.append(np.asarray(groups))
        return _Invariant(
            pd.concat(Xs, ignore_index=True),
            np.concatenate(ys),
            np.concatenate(gs),
        )

    def _params(self, candidate: Candidate) -> dict:
        return {k: candidate.params[k] for k in _SEARCH_KEYS if k in candidate.params}

    def evaluate_patch(self, invariant: _Invariant, candidate: Candidate) -> Metrics:
        """Cheap per-trial CV log-loss on the cached invariant (+ diagnostics).

        Examples
        --------
        >>> # obj.evaluate_patch(inv, candidate)["logloss"]
        """
        if self._fold_map is not None:
            res = self._fold_map(self._params(candidate))
            ll, pr, br = combine_folds([res[k] for k in sorted(res)])
        else:
            ll, pr, br = _cv_logloss(
                invariant.X,
                invariant.y,
                invariant.groups,
                self._params(candidate),
                negative_subsample=self._negative_subsample,
                subsample_seed=self._subsample_seed,
            )
        return {"logloss": ll, "pr_auc": pr, "brier": br}

    def evaluate(self, candidate: Candidate) -> Metrics:
        """Full from-scratch CV (independent recompute; H1).

        Examples
        --------
        >>> # obj.evaluate(candidate)["logloss"]  # == evaluate_patch to 1e-9
        """
        inv = self.prepare()
        ll, pr, br = _cv_logloss(
            inv.X,
            inv.y,
            inv.groups,
            self._params(candidate),
            negative_subsample=self._negative_subsample,
            subsample_seed=self._subsample_seed,
        )
        return {"logloss": ll, "pr_auc": pr, "brier": br}
