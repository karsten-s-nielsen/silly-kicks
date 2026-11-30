"""The public training interface of the two-arm family: xShot (``XSHOT_TRAINING``) and xCross (``XCROSS_TRAINING``).

A trainer script (``scripts/train_xshot_occurrence.py``, ``scripts/train_xcross_attempt.py``, their shared
``scripts/_two_arm_trainer.py``) reads all it needs from the library through one ``TwoArmTraining`` and keeps only
the stages, the stores and the files. The fields from ``name`` to ``skill_gates`` are what every trained model needs;
the rest belong to the two-arm family (a public and a broader arm compared on common public held-out folds).

This module imports no model module at module level: each instance lives with its model (``XSHOT_TRAINING`` in
``_xshot_occurrence``, ``XCROSS_TRAINING`` in ``_xcross_eval``), so a change to xCross code never reaches xShot.
xgboost and sklearn are imported inside the functions (the ``train`` extra stays optional).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _gate_fold_plan(y, groups) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """The acceptance-gate fold construction (``random_state=42``), shared by both models so the trainers' ``cv``
    stage fold units walk the SAME folds as their gate CV (ADR-128). ``StratifiedGroupKFold.split`` reads ``X`` only
    for its length, so a zeros column stands in for it."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups).astype(str)
    n_splits = max(2, min(5, len(np.unique(groups))))
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)  # gate's fold construction
    return [(i, tr, te) for i, (tr, te) in enumerate(skf.split(np.zeros((len(y), 1)), y, groups))]


def _gate_fold(
    X,
    y,
    fold_i: int,
    tr: np.ndarray,
    te: np.ndarray,
    params: dict,
    *,
    pinned_params: Callable[[dict | None], dict],
    seed: int = 42,
    negative_subsample: float | None = None,
    return_oof: bool = False,
):
    """One gate fold: ``(log_loss, brier, pr_auc | None)``, or None for a skipped fold. ``pinned_params`` is the
    model's own pinning function (no default). ``seed`` drives ONLY ``negative_subsample`` (``seed + fold_i``). With
    ``return_oof`` (ADR-131): ``(that tuple, held-out predictions, the training rows' TRUE positive rate)``."""
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

    from silly_kicks.tracking._xshot_occurrence import subsample_negatives

    y = np.asarray(y, dtype=int)
    if len(np.unique(y[tr])) < 2:
        return None
    Xtr, ytr = X.iloc[tr], y[tr]
    if negative_subsample:  # TRAIN fold only; the eval fold keeps the true balance
        Xtr, ytr, _ = subsample_negatives(Xtr, ytr, ytr, fraction=negative_subsample, seed=seed + fold_i)
        if len(np.unique(ytr)) < 2:
            return None
    p_ = dict(pinned_params(params))
    p_["base_score"] = float(ytr.mean())
    clf = xgb.XGBClassifier(**p_)
    clf.fit(Xtr.to_numpy(float), ytr)
    p = clf.predict_proba(X.iloc[te].to_numpy(float))[:, 1]
    pr = float(average_precision_score(y[te], p)) if len(np.unique(y[te])) == 2 else None
    res = (float(log_loss(y[te], p, labels=[0, 1])), float(brier_score_loss(y[te], p)), pr)
    return (res, p, float(y[tr].mean())) if return_oof else res


@dataclass(frozen=True)
class TwoArmTraining:
    """What a trainer of the two-arm family needs from the library for one model (ADR-128 amendment).

    Every callable field is a module-level function, so an instance pickles (the InnerPool sends it to its
    children); the two mapping fields are left out of the hash. ``model_class``, ``prepare_training_data``,
    ``objective_class``, ``cv_fold_plan`` and ``eval_fold`` resolve when called: the model class and the training-data
    function are read from their module at call time, and the objective modules (which import ``ruthless``) load only
    then.

    Examples
    --------
    >>> from silly_kicks.tracking import XSHOT_TRAINING
    >>> XSHOT_TRAINING.name
    'xshot_occurrence'
    >>> sorted(XSHOT_TRAINING.feature_names)
    ['faithful', 'position_only']
    """

    # common to every trained model
    name: str
    model_class: Callable[[], type]
    feature_names: Mapping[str, tuple[str, ...]] = field(hash=False)
    prepare_training_data: Callable[..., Any]
    default_action_types: tuple[str, ...]
    pinned_params: Callable[[dict | None], dict]
    skill_gates: Callable[[Mapping[str, Any]], dict[str, bool]]
    # the two-arm family
    objective_class: Callable[[], type]
    cv_fold_plan: Callable[..., list]
    eval_fold: Callable[..., Any]
    gate_fold_plan: Callable[..., list]
    gate_fold: Callable[..., Any]
    gate_combine: Callable[..., dict]
    carrier_params: Mapping[str, Any] = field(hash=False)
    require_stoppage_state: Callable[..., Any]

    def fit_scores(self, X_tr, y_tr, X_te, y_te, params, *, slices=None, negative_subsample=None, seed=42):
        """Fit XGBoost at ``params`` on (X_tr, y_tr) from ONE fit; return ``(pooled PR-AUC, {name: slice PR-AUC})``
        on the held-out fold (ADR-132: the per-provider deltas). A degenerate fit, held-out fold or slice (one
        class) gives NaN; negatives are thinned in TRAIN only; ``base_score`` is the train balance.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> from silly_kicks.tracking import XSHOT_TRAINING
        >>> X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
        >>> XSHOT_TRAINING.fit_scores(X, np.array([0, 0, 0, 0]), X, np.array([0, 1, 0, 1]), {})
        (nan, {})
        """
        slices = dict(slices or {})
        nan = float("nan")
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            return nan, {name: nan for name in slices}
        import xgboost as xgb
        from sklearn.metrics import average_precision_score

        from silly_kicks.tracking._xshot_occurrence import subsample_negatives

        if negative_subsample:  # TRAIN only; the held-out fold (X_te, y_te) is never subsampled
            X_tr, y_tr, _ = subsample_negatives(X_tr, y_tr, y_tr, fraction=negative_subsample, seed=seed)
            if len(np.unique(y_tr)) < 2:
                return nan, {name: nan for name in slices}
        p_ = dict(self.pinned_params(params))
        p_["base_score"] = float(y_tr.mean())  # XGBoost's default base_score is wrong for this balance
        clf = xgb.XGBClassifier(**p_)
        clf.fit(X_tr.to_numpy(float), y_tr)
        proba = clf.predict_proba(X_te.to_numpy(float))[:, 1]
        y_te = np.asarray(y_te)
        by = {
            name: float(average_precision_score(y_te[sel], proba[sel])) if len(np.unique(y_te[sel])) == 2 else nan
            for name, sel in slices.items()
        }
        return float(average_precision_score(y_te, proba)), by

    def fit_score(self, X_tr, y_tr, X_te, y_te, params, *, negative_subsample=None, seed=42) -> float:
        """The pooled PR-AUC of :meth:`fit_scores` (one path for the nested and the shared-params protocols).

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> from silly_kicks.tracking import XCROSS_TRAINING
        >>> X = pd.DataFrame({"a": [0.0, 1.0]})
        >>> XCROSS_TRAINING.fit_score(X, np.array([1, 1]), X, np.array([0, 1]), {})
        nan
        """
        return self.fit_scores(X_tr, y_tr, X_te, y_te, params, negative_subsample=negative_subsample, seed=seed)[0]

    @staticmethod
    def public_folds(X, y, groups, is_public):
        """The public held-out CV split: ``(Xp, yp, [(te_idx, trainable_mask), ...])``. Single-sourced so a parallel
        study worker and the serial paired loop derive the SAME fold-k ``trainable`` mask (fold-k public games are
        dropped from ALL arms).

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> from silly_kicks.tracking import TwoArmTraining
        >>> g = np.repeat(["a", "b", "c", "d"], 2)
        >>> _, _, folds = TwoArmTraining.public_folds(pd.DataFrame({"x": range(8)}), np.tile([0, 1], 4), g, g != "")
        >>> len(folds)
        4
        """
        from sklearn.model_selection import StratifiedGroupKFold

        Xp, yp, gp = X[is_public], y[is_public], groups[is_public]
        k = max(2, min(5, len(np.unique(gp))))
        skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
        folds = []
        for _fold, (_tr, te) in enumerate(skf.split(Xp, yp, gp)):
            te_games = set(np.asarray(gp)[te].tolist())
            trainable = ~(is_public & np.isin(groups, list(te_games)))  # drop fold-k public games from ALL arms
            folds.append((te, trainable))
        return Xp, yp, folds

    def paired_data_effect(
        self, X, y, groups, is_public, *, candidates, params_for, negative_subsample=None, seed=42, providers=None
    ) -> dict:
        """Nested paired comparison on the common public held-out folds (spec 4.1).

        For each outer fold k, every candidate (``candidates``: name -> row mask) is fitted at the params that
        ``params_for(name, k, rows)`` gives for its OWN trainable rows (fold k's public games excluded), and scored
        on fold k. Returns, per candidate, the per-fold PR-AUC deltas against ``public``: ``"nested"`` (PRIMARY, at
        its own params), ``"shared_params"`` (reported, at the public params) and, with ``providers``,
        ``"by_provider"`` (ADR-132: per provider, the nested delta on its public held-out rows; reported).

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> from silly_kicks.tracking import XSHOT_TRAINING
        >>> g = np.repeat(["a", "b", "c", "d"], 2)
        >>> XSHOT_TRAINING.paired_data_effect(
        ...     pd.DataFrame({"x": range(8)}), np.zeros(8, int), g, g != "",
        ...     candidates={"public": g != ""}, params_for=lambda name, fold, rows: {},
        ... )  # one class only: every fold is degenerate, so no fit runs
        {'public': {'nested': [], 'shared_params': []}}
        """
        Xp, yp, folds = self.public_folds(X, y, groups, is_public)
        out: dict[str, dict] = {name: {"nested": [], "shared_params": []} for name in candidates}
        prov_p = None if providers is None else np.asarray(providers).astype(str)[is_public]
        prov_names = [] if prov_p is None else sorted(set(prov_p.tolist()))
        if prov_p is not None:
            for name in candidates:
                if name != "public":
                    out[name]["by_provider"] = {pv: [] for pv in prov_names}

        for fold, (te, trainable) in enumerate(folds):
            X_te, y_te = Xp.iloc[te], yp[te]  # the PUBLIC held-out fold (positional)
            slices = {} if prov_p is None else {pv: prov_p[te] == pv for pv in prov_names}
            fold_params = {name: params_for(name, fold, mask & trainable) for name, mask in candidates.items()}
            pub = candidates["public"] & trainable
            d_pub, s_pub = self.fit_scores(
                X[pub],
                y[pub],
                X_te,
                y_te,
                fold_params["public"],
                slices=slices,
                negative_subsample=negative_subsample,
                seed=seed,
            )
            for name, mask in candidates.items():
                if name == "public":
                    continue
                m = mask & trainable
                d_nested, s_nested = self.fit_scores(
                    X[m],
                    y[m],
                    X_te,
                    y_te,
                    fold_params[name],
                    slices=slices,
                    negative_subsample=negative_subsample,
                    seed=seed,
                )
                for pv in slices:
                    out[name]["by_provider"][pv].append(float(s_nested[pv] - s_pub[pv]))
                d_shared = self.fit_score(
                    X[m], y[m], X_te, y_te, fold_params["public"], negative_subsample=negative_subsample, seed=seed
                )
                if not (np.isnan(d_pub) or np.isnan(d_nested)):
                    out[name]["nested"].append(float(d_nested - d_pub))
                if not (np.isnan(d_pub) or np.isnan(d_shared)):
                    out[name]["shared_params"].append(float(d_shared - d_pub))
        return out


@dataclass(frozen=True)
class XCrossTraining(TwoArmTraining):
    """The xCross interface: the two-arm fields plus the three reported GK validations of the shipped candidate
    (PR-B; TF-19). There is no general public eval API: these are xCross's own.

    Examples
    --------
    >>> from silly_kicks.tracking import XCROSS_TRAINING, XCrossTraining
    >>> isinstance(XCROSS_TRAINING, XCrossTraining)
    True
    """

    gk_block_ablation: Callable[..., dict]
    permutation_importance_report: Callable[..., dict]
    gk_substitution_probe: Callable[..., dict]
