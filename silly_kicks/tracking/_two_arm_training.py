"""The public training interface of the two-arm family: xShot (``XSHOT_TRAINING``) and xCross (``XCROSS_TRAINING``).

A trainer script (``scripts/train_xshot_occurrence.py``, ``scripts/train_xcross_attempt.py``, their shared
``scripts/_two_arm_trainer.py``) reads all it needs from the library through one ``TwoArmTraining`` and keeps only
the stages, the stores and the files. The fields from ``name`` to ``skill_gates`` are what every trained model needs;
the rest belong to the two-arm family (a public and a broader arm compared on common public held-out folds).

This module imports no model module at module level: each instance lives with its model (``XSHOT_TRAINING`` in
``_xshot_occurrence``, ``XCROSS_TRAINING`` in ``_xcross_eval``), so a change to xCross code never reaches xShot.
xgboost and sklearn are imported inside the functions (the ``train`` extra stays optional). It is also the one home of
the code that both models share: the pinned parameters, the train-only negative thinning and the objective
folds, which each model and objective module binds by its old name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

_INT_PARAMS = ("n_estimators", "max_depth", "min_child_weight")


def _pinned_params(overrides: dict | None) -> dict:
    """Deterministic XGBoost params (matches the calibration house standard).

    Optuna FloatRange feeds floats; XGBoost wants ints for n_estimators/max_depth/
    min_child_weight --- round those so the search space can be all-float.
    """
    base = {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.3,
        "tree_method": "hist",
        "n_jobs": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "random_state": 42,
        "eval_metric": "logloss",
        "verbosity": 0,
    }
    if overrides:
        base.update(overrides)
    for k in _INT_PARAMS:
        if base.get(k) is not None:
            base[k] = round(float(base[k]))
    return base


def subsample_negatives(
    features: pd.DataFrame,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    fraction: float,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Drop ``fraction`` of the negative-label rows (deterministic given ``seed``).

    **TRAIN-ONLY.** Apply this to a *training* split for wall-clock/memory control on large
    corpora. NEVER apply it to a held-out / evaluation fold: subsampling the eval set fakes its
    class balance and distorts log-loss / PR-AUC / Brier *and* the ``positive_rate`` /
    ``base_rate_brier`` baselines those gates compare against. ``positive`` rows are always kept.

    Returns a new ``(features, labels, groups)`` with the negatives thinned; a no-op (returns the
    inputs unchanged) when ``fraction`` is falsy/<=0 or there is nothing to drop.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from silly_kicks.tracking import subsample_negatives
    >>> X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    >>> Xs, ys, gs = subsample_negatives(X, np.array([0, 0, 0, 1]), np.arange(4), fraction=0.5, seed=0)
    >>> ys.tolist()  # two of the three negatives dropped; the positive kept
    [0, 1]
    """
    if not fraction or fraction <= 0.0:
        return features, labels, groups
    labels = np.asarray(labels)
    neg_idx = np.flatnonzero(labels == 0)
    n_drop = round(len(neg_idx) * float(fraction))
    if n_drop <= 0:
        return features, labels, groups
    rng = np.random.default_rng(seed)
    drop = rng.choice(neg_idx, size=n_drop, replace=False)
    keep = np.ones(len(labels), dtype=bool)
    keep[drop] = False
    return features.iloc[keep].reset_index(drop=True), labels[keep], np.asarray(groups)[keep]


# scale_pos_weight deliberately EXCLUDED (PR-S80 M2): xShot and xCross are consumed as calibrated
# probabilities, so we keep log-loss (a proper score) and do NOT reweight. The natural base
# rate stands (XGBoost base_score). Imbalance handling is calibration, not recall-trading.
_SEARCH_KEYS = (
    "n_estimators",
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "reg_lambda",
)


def _cv_fold_plan(y, groups) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """The seeded StratifiedGroupKFold split `_cv_logloss` uses -- single-sourced so a fold-parallel
    evaluation (ADR-128 ruling 4) and the serial one walk the SAME folds.

    ``StratifiedGroupKFold.split`` reads ``X`` only for its length, so a zeros column stands in for it.
    """
    # game_id dtype is provider-asymmetric (kloppy str vs Gradient Sports int); a mixed cross-provider
    # groups array breaks np.unique/StratifiedGroupKFold's sort, so groups are normalised to str.
    from sklearn.model_selection import StratifiedGroupKFold

    groups = np.asarray(groups).astype(str)
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        n_splits = 2
    gkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y = np.asarray(y)
    return [(i, tr, te) for i, (tr, te) in enumerate(gkf.split(np.zeros((len(y), 1)), y, groups))]


def _eval_fold(
    X: pd.DataFrame,
    y: np.ndarray,
    fold_i: int,
    tr: np.ndarray,
    te: np.ndarray,
    params: dict,
    *,
    negative_subsample: float | None = None,
    subsample_seed: int = 42,
) -> tuple[float, float | None, float] | None:
    """One fold of `_cv_logloss`: ``(log_loss, pr_auc | None, brier)``, or None for a skipped fold.

    ``negative_subsample`` thins negatives in the TRAIN fold only (``subsample_seed + fold_i``); the
    held-out fold ``te`` is never subsampled.
    """
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    from xgboost.sklearn import XGBClassifier

    y = np.asarray(y)
    if len(np.unique(y[tr])) < 2:
        return None
    Xtr, ytr = X.iloc[tr], y[tr]
    if negative_subsample:  # TRAIN fold only; eval fold (te) is never subsampled
        Xtr, ytr, _ = subsample_negatives(Xtr, ytr, ytr, fraction=negative_subsample, seed=subsample_seed + fold_i)
        if len(np.unique(ytr)) < 2:
            return None
    clf = XGBClassifier(**_pinned_params(params))
    clf.fit(Xtr.to_numpy(dtype=float), ytr)
    p = clf.predict_proba(X.iloc[te].to_numpy(dtype=float))[:, 1]
    # PR-AUC from float64 scores: scikit-learn 1.10 computes it in the scores' float32 (XGBoost's), earlier releases
    # in float64, so the value moved with the release (the scores are exact in float64)
    pr = float(average_precision_score(y[te], p.astype(np.float64))) if len(np.unique(y[te])) == 2 else None
    return (float(log_loss(y[te], p, labels=[0, 1])), pr, float(brier_score_loss(y[te], p)))


def _combine_folds(results) -> tuple[float, float, float]:
    """Means over the evaluated folds, in FOLD order (the caller passes them in fold order)."""
    kept = [r for r in results if r is not None]
    if not kept:
        return float("inf"), float("nan"), float("nan")
    prs = [r[1] for r in kept if r[1] is not None]
    return (
        float(np.mean([r[0] for r in kept])),
        float(np.mean(prs)) if prs else float("nan"),
        float(np.mean([r[2] for r in kept])),
    )


def _cv_logloss(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    params: dict,
    *,
    negative_subsample: float | None = None,
    subsample_seed: int = 42,
) -> tuple[float, float, float]:
    """Label-stratified, match-grouped CV -> (mean log-loss, mean PR-AUC, mean Brier).

    StratifiedGroupKFold (PR-S80 M1) keeps per-fold positive counts stable under the ~0.02
    base rate; plain GroupKFold left fold-assignment noise in the cross-fold spread.

    ``negative_subsample`` thins negatives in the **TRAIN fold only** (the held-out fold is never
    touched, so log-loss/PR-AUC/Brier stay on the true balance — PR-S80 M3). Deterministic per fold
    (``subsample_seed + fold_index``) so the cache-equivalence gate (evaluate vs evaluate_patch)
    still holds.
    """
    return _combine_folds(
        [
            _eval_fold(X, y, i, tr, te, params, negative_subsample=negative_subsample, subsample_seed=subsample_seed)
            for i, tr, te in _cv_fold_plan(y, groups)
        ]
    )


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
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    from xgboost.sklearn import XGBClassifier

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
    clf = XGBClassifier(**p_)
    clf.fit(Xtr.to_numpy(float), ytr)
    p = clf.predict_proba(X.iloc[te].to_numpy(float))[:, 1]
    pr = float(average_precision_score(y[te], p.astype(np.float64))) if len(np.unique(y[te])) == 2 else None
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
    stoppage_side_prefix: ClassVar[str] = "_st_"  # the extract side columns of the stoppage counts (ADR-130)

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
        from sklearn.metrics import average_precision_score
        from xgboost.sklearn import XGBClassifier

        if negative_subsample:  # TRAIN only; the held-out fold (X_te, y_te) is never subsampled
            X_tr, y_tr, _ = subsample_negatives(X_tr, y_tr, y_tr, fraction=negative_subsample, seed=seed)
            if len(np.unique(y_tr)) < 2:
                return nan, {name: nan for name in slices}
        p_ = dict(self.pinned_params(params))
        p_["base_score"] = float(y_tr.mean())  # XGBoost's default base_score is wrong for this balance
        clf = XGBClassifier(**p_)
        clf.fit(X_tr.to_numpy(float), y_tr)
        proba = clf.predict_proba(X_te.to_numpy(float))[:, 1].astype(np.float64)  # PR-AUC in float64 (_eval_fold)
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

    @staticmethod
    def stoppage_side_columns(frames: pd.DataFrame, *, horizon_seconds: float, label_times: pd.DataFrame) -> dict:
        """The per-match stoppage counts as extract side columns (``_st_<key>``), on every row of the match.

        Examples
        --------
        >>> import pandas as pd
        >>> from silly_kicks.tracking import TwoArmTraining
        >>> fr = pd.DataFrame({"game_id": 1, "period_id": 1, "frame_id": [1, 2], "time_seconds": [0.0, 1.0],
        ...     "stoppage_state": ["live", "dead"], "stoppage_source": ["events", "events"]})
        >>> lt = pd.DataFrame({"period_id": [1], "time_seconds": [1.2]})
        >>> side = TwoArmTraining.stoppage_side_columns(fr, horizon_seconds=0.5, label_times=lt)
        >>> side["_st_frames_dead"], side["_st_labels_in_dropped"]
        (1, 1)
        """
        from silly_kicks.tracking._stoppages import stoppage_summary

        counts = stoppage_summary(frames, horizon_seconds=horizon_seconds, label_times=label_times)
        return {f"{TwoArmTraining.stoppage_side_prefix}{k}": int(v) for k, v in counts.items()}

    @staticmethod
    def stoppage_block(combined: pd.DataFrame) -> dict:
        """The trained model's stoppage record (``metrics.json`` and ``metadata.json``; ADR-130): the rule version
        and, per provider, the summed per-match counts of the extract side columns (one row per match, so a count is
        not multiplied by the match's row count).

        Examples
        --------
        >>> import pandas as pd
        >>> from silly_kicks.tracking import TwoArmTraining
        >>> side = TwoArmTraining.stoppage_side_columns(pd.DataFrame(), horizon_seconds=0.5, label_times=pd.DataFrame())
        >>> rows = pd.DataFrame([{"_provider": "sportec", "_match_id": m, **side, "_st_frames_dead": 2} for m in "aab"])
        >>> TwoArmTraining.stoppage_block(rows)["providers"]["sportec"]["frames_dead"]  # matches a and b, once each
        4
        """
        from silly_kicks.tracking._stoppages import STOPPAGE_RULE_VERSION, STOPPAGE_SUMMARY_KEYS

        cols = [f"{TwoArmTraining.stoppage_side_prefix}{k}" for k in STOPPAGE_SUMMARY_KEYS]
        per_match = combined.drop_duplicates(["_provider", "_match_id"])
        providers = (
            {
                str(p): {k: int(g[f"{TwoArmTraining.stoppage_side_prefix}{k}"].sum()) for k in STOPPAGE_SUMMARY_KEYS}
                for p, g in per_match.groupby("_provider", sort=True)
            }
            if set(cols) <= set(combined.columns)
            else {}
        )
        return {"rule_version": STOPPAGE_RULE_VERSION, "providers": providers}

    @staticmethod
    def cv_skill(units: list[dict], *, nested: bool) -> dict | None:
        """The ADR-131 ``skill`` dict of one arm from its cv units in FOLD order (the list position is the gate
        fold). The usable folds' held-out rows are pooled in ascending arm-row order, so the result does not depend on
        the order the units completed in. None when no fold was usable (the skill gates then fail closed). ADR-132:
        plus ``skill["by_provider"]`` (``provider_skill`` against each row's own provider training-fold rate) when
        every usable unit carries its providers.

        Examples
        --------
        >>> import numpy as np
        >>> from silly_kicks.tracking import TwoArmTraining
        >>> u = {"fold": (0.5, 0.2, 0.8), "y": np.array([0, 1]), "p": np.array([0.3, 0.6]), "train_rate": 0.5}
        >>> units = [{**u, "te": np.array([0, 1]), "groups": np.array(["a", "a"])}, {"fold": None},
        ...          {**u, "te": np.array([2, 3]), "groups": np.array(["b", "b"])}]
        >>> skill = TwoArmTraining.cv_skill(units, nested=True)  # the unusable middle fold is left out
        >>> skill["n_oof_rows"], skill["n_matches"]
        (4, 2)
        >>> TwoArmTraining.cv_skill([{"fold": None}], nested=True) is None  # no usable fold: the gates fail closed
        True
        """
        from silly_kicks.tracking._artifact_integrity import forecast_skill, provider_skill

        usable = [(k, u) for k, u in enumerate(units) if u["fold"] is not None]
        if not usable:
            return None
        te = np.concatenate([u["te"] for _, u in usable])
        order = np.argsort(te, kind="stable")
        y = np.concatenate([u["y"] for _, u in usable])[order]
        p = np.concatenate([u["p"] for _, u in usable])[order]
        r = np.concatenate([np.full(len(u["te"]), u["train_rate"], dtype=np.float64) for _, u in usable])[order]
        fold = np.concatenate([np.full(len(u["te"]), k) for k, u in usable])[order]
        groups = np.concatenate([u["groups"] for _, u in usable])[order]
        skill = forecast_skill(y, p, r, fold, groups, nested=nested)
        if all("providers" in u for _, u in usable):
            prov = np.concatenate([u["providers"] for _, u in usable])[order]
            r_prov = np.concatenate(
                [np.array([u["train_rate_by_provider"][v] for v in u["providers"].tolist()]) for _, u in usable]
            ).astype(np.float64)[order]
            skill["by_provider"] = provider_skill(y, p, r_prov, prov, groups, fold)
        return skill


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
