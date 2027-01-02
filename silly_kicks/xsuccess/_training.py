"""The public training interface of xSuccess (``XSUCCESS_TRAINING``).

The trainer script (``scripts/train_xsuccess.py``) reads all it needs from the library through one
``XSuccessTraining`` and keeps only the stages, the stores, the worker pool and the files. The fit steps are the ones
``XSuccessModel.fit`` composes (``_model``), so the trainer and the library run one composition and give the same
bytes. Each engine reads the ``_model`` steps as module attributes at call time.

xgboost and sklearn are imported inside the functions (the ``train`` extra stays optional); the objective module
loads only when ``objective_class``, ``cv_fold_plan`` or ``eval_fold`` is called.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.typed_ids import require_typed_ids

from . import _model as xmodel
from ._features import FEATURE_NAMES, xsuccess_features

#: The unit grid of the trainer's ``fit`` stage (HFU fit-units spec 3.2). One calibrated fit is 6 xgboost fits: the
#: model (``main``) and one per calibration split (``cal0``..``cal4``). The stage runs 6 calibrated fits: the final
#: fit and one per GroupKFold-by-match fold. So one unit is one xgboost fit. The grid is fixed; a unit that the corpus
#: does not have gives ``None``.
_FITS: tuple[str, ...] = ("final", "fold0", "fold1", "fold2", "fold3", "fold4")
_PARTS: tuple[str, ...] = ("main", "cal0", "cal1", "cal2", "cal3", "cal4")
_SEED = 42  # `XSuccessModel.fit`'s default seed, the one the serial fit used


def _model_class() -> type:
    """``XSuccessModel`` as ``_model`` holds it at call time (a patch of the attribute reaches it)."""
    return xmodel.XSuccessModel


def _objective_class() -> type:
    from ._objective import XSuccessObjective

    return XSuccessObjective


def _cv_fold_plan(y, groups) -> list[tuple[np.ndarray, np.ndarray]]:
    from ._objective import _cv_splits

    return _cv_splits(y, groups)


def _eval_fold(X, y, tr, te, params):
    from ._objective import _fold_score

    return _fold_score(X, y, tr, te, params)


def _search_space(trial) -> dict:
    """The Optuna search space of the HPO study: one candidate's XGBoost parameters, drawn from ``trial``."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }


def _training_rows(actions: pd.DataFrame, match_id: str) -> pd.DataFrame:
    """The rows of one match that a fit reads (pure, no end place), with ``match_id`` in ``game_id``."""
    columns = ["period_id", "type_id", "result_id", "bodypart_id", "start_x", "start_y", "time_seconds"]
    rows = xmodel._on_ball_rows(actions)[columns].copy()
    require_typed_ids("training_rows", match_id=match_id)
    rows.insert(0, "game_id", match_id)
    return rows.reset_index(drop=True)


def _labels(pooled: pd.DataFrame) -> np.ndarray:
    return (pooled["result_id"].to_numpy() == spadlconfig.result_id["success"]).astype(int)


def _study_arrays(pooled: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(X, y, groups)`` of the HPO study over every pooled row (groups are the match ids)."""
    pooled = require_typed_ids("study_arrays", pooled)
    return xsuccess_features(pooled), _labels(pooled), pooled["game_id"].fillna("nan").to_numpy()


def _match_folds(pooled: pd.DataFrame) -> tuple[np.ndarray, list]:
    """The labels and the GroupKFold-by-match folds over ALL pooled rows (none for fewer than 2 matches)."""
    from sklearn.model_selection import GroupKFold

    pooled = require_typed_ids("match_folds", pooled)
    y = _labels(pooled)
    groups = pooled["game_id"].fillna("nan").to_numpy()  # the rows with no match are one group
    n_splits = min(5, len(np.unique(groups)))
    return y, (list(GroupKFold(n_splits=n_splits).split(pooled, y, groups)) if n_splits >= 2 else [])


def _oof_metrics(pooled: pd.DataFrame, y: np.ndarray, oof: np.ndarray) -> dict:
    """Out-of-fold AUC / Brier / calibration-in-the-large + per-type reliability (pure)."""
    from sklearn.metrics import roc_auc_score

    from silly_kicks.calibration_metrics import ece

    keep = np.isfinite(oof)
    yk, ok = y[keep], oof[keep]
    auc = float(cast(float, roc_auc_score(yk, ok))) if len(np.unique(yk)) > 1 else float("nan")
    brier = float(np.mean((ok - yk) ** 2)) if len(ok) else float("nan")
    # per-type reliability (predicted vs observed) + calibration-in-the-large
    per_type = {}
    tnames = spadlconfig.actiontypes
    types_k = pooled["type_id"].to_numpy()[keep]
    for t in np.unique(types_k):
        m = types_k == t
        if m.sum() >= 20:
            per_type[tnames[int(t)]] = {"pred": float(ok[m].mean()), "obs": float(yk[m].mean()), "n": int(m.sum())}
    return {
        "auc": auc,
        "brier": brier,
        "ece": ece(yk, ok) if len(ok) else float("nan"),
        "base_rate": float(yk.mean()) if len(yk) else float("nan"),
        "calibration_in_the_large": {"sum_pred": float(ok.sum()), "n_success": int(yk.sum())},
        "per_type_reliability": per_type,
        "n_oof": len(ok),
    }


def _npy(values: np.ndarray) -> bytes:
    import io

    buf = io.BytesIO()
    np.save(buf, values)
    return buf.getvalue()


def _from_npy(data: bytes) -> np.ndarray:
    import io

    return np.load(io.BytesIO(data))


def _fit_rows(splits: list, fit: str, n: int) -> np.ndarray | None:
    """The pooled row positions that calibrated fit ``fit`` trains on: every row for ``final``, fold ``i``'s
    train rows for ``fold<i>``; ``None`` when the corpus has no such fold."""
    if fit == "final":
        return np.arange(n)
    i = int(fit.removeprefix("fold"))
    return splits[i][0] if i < len(splits) else None


def _fit_unit(pooled: pd.DataFrame, key: str, *, family: str, params: dict | None, splits: list):
    """One unit ``<fit>-<part>`` of the grid over the folds ``splits`` (computed on ALL pooled rows; the
    finite-feature filter runs after the fold selection, inside the fit steps).

    - ``<fit>-cal<j>``: calibration split ``j`` of the fit: a one-column frame ``p`` (xgboost's float32).
    - ``fold<i>-main``: the booster of the fold; a one-column frame ``raw``, its prediction on the fold's test
      rows BEFORE the isotonic step (NaN for a row with a non-finite feature).
    - ``final-main``: the files ``{"model.json", "probe_raw.npy"}`` (the saved model; the raw prediction on the
      chirality probe, from the in-memory booster); with no folds also ``in_sample_raw.npy``.
    - a unit that the input does not have: ``None``.

    The ``per_type_logistic`` family has no calibration: its ``main`` units fit the whole model and return final
    predictions; its ``cal`` units are ``None``."""
    import tempfile
    from pathlib import Path

    fit, _, part = key.partition("-")
    rows = _fit_rows(splits, fit, len(pooled))
    if rows is None:
        return None
    train = pooled.iloc[rows]
    test = None if fit == "final" else pooled.iloc[splits[int(fit.removeprefix("fold"))][1]]

    if family != "xgboost":
        if part != "main":
            return None
        model = xmodel.XSuccessModel().fit(train, family=family, params=params)
        if test is not None:
            return pd.DataFrame({"raw": model.predict_success(test)})
        with tempfile.TemporaryDirectory() as tmp:
            model.save(Path(tmp))
            files = {"model.json": (Path(tmp) / "model.json").read_bytes()}
        files["probe_raw.npy"] = _npy(model.predict_success(xmodel._chirality_probe_actions()))
        if not splits:
            files["in_sample_raw.npy"] = _npy(model.predict_success(pooled))
        return files

    X, y, _tid = xmodel._training_arrays(train)
    p = xmodel._xgb_params(params, _SEED)
    if part != "main":
        cal = xmodel._calibration_splits(X, y, _SEED)
        j = int(part.removeprefix("cal"))
        if j >= len(cal):
            return None
        return pd.DataFrame({"p": xmodel._calibration_fold_proba(X, y, p, *cal[j])})
    booster = xmodel._fit_booster(X, y, p)
    if test is not None:
        return pd.DataFrame({"raw": xmodel._raw_predict(booster, xsuccess_features(test))})
    with tempfile.TemporaryDirectory() as tmp:
        booster.save_model(str(Path(tmp) / "model.json"))
        files = {"model.json": (Path(tmp) / "model.json").read_bytes()}
    files["probe_raw.npy"] = _npy(xmodel._raw_predict(booster, xsuccess_features(xmodel._chirality_probe_actions())))
    if not splits:
        files["in_sample_raw.npy"] = _npy(xmodel._raw_predict(booster, xsuccess_features(pooled)))
    return files


def _fit_reduce(
    pooled: pd.DataFrame,
    results: Mapping,
    *,
    family: str,
    params: dict | None,
    y: np.ndarray,
    splits: list,
) -> tuple[dict, dict, str]:
    """The out-of-fold metrics, the model files (``model.json``, ``metadata.json``, ``SHA256SUMS``) and the feature
    set from the unit results (``final-main`` as its files). It fits the isotonic regression of each calibrated fit
    from its ``cal`` units, calibrates each fold's raw predictions, and assembles the out-of-fold vector over ALL
    pooled rows in fold order: the composition of the serial fit, so the bytes are the same. It never loads a
    booster."""
    import tempfile
    from pathlib import Path

    xgboost_family = family == "xgboost"

    def thresholds(fit: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not xgboost_family:
            return None, None
        rows = _fit_rows(splits, fit, len(pooled))
        if rows is None:  # the reduce asks only for `final` and the folds that `splits` has
            raise ValueError(f"the corpus has no fit {fit!r}")
        X, yk, _tid = xmodel._training_arrays(pooled.iloc[rows])
        cal = xmodel._calibration_splits(X, yk, _SEED)
        if not cal:
            return None, None
        probas = [results[f"{fit}-cal{j}"]["p"].to_numpy() for j in range(len(cal))]
        return xmodel._isotonic_thresholds(xmodel._calibration_oof(len(yk), cal, probas), yk)

    final = results["final-main"]
    iso_x, iso_y = thresholds("final")
    if splits:
        oof = np.full(len(y), np.nan)
        for i, (_tr, te) in enumerate(splits):
            oof[te] = xmodel._calibrate(results[f"fold{i}-main"]["raw"].to_numpy(), *thresholds(f"fold{i}"))
    else:  # fewer than 2 matches: the final model scored in sample, as the serial fit did
        oof = xmodel._calibrate(_from_npy(final["in_sample_raw.npy"]), iso_x, iso_y)
    metrics = _oof_metrics(pooled, y, oof)

    payload = xmodel._metadata_payload(
        feature_names=FEATURE_NAMES,
        feature_set=family,
        params=xmodel._xgb_params(params, _SEED) if xgboost_family else dict(xmodel._DEFAULT_PARAMS),
        iso_x=iso_x,
        iso_y=iso_y,
        probe_prediction=xmodel._calibrate(_from_npy(final["probe_raw.npy"]), iso_x, iso_y).tolist(),
    )
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "model.json").write_bytes(final["model.json"])
        xmodel._write_metadata_and_sums(Path(tmp), payload)
        files = {f.name: f.read_bytes() for f in sorted(Path(tmp).iterdir()) if f.is_file()}
    return metrics, files, family


@dataclass(frozen=True)
class XSuccessTraining:
    """What the xSuccess trainer needs from the library (ADR-128 amendment).

    Every callable field is a module-level function, so an instance pickles (the InnerPool sends work to its
    children). ``model_class``, ``objective_class``, ``cv_fold_plan`` and ``eval_fold`` resolve when called.

    - ``training_rows(actions, match_id)``: the fit rows of one match.
    - ``study_arrays``, ``search_space``, ``objective_class``, ``cv_fold_plan``, ``eval_fold``: the HPO study (one
      trial's CV folds may run in parallel; the fold scores in fold order equal the serial ones).
    - ``match_folds``, ``fit_units``, ``fit_unit``, ``fit_reduce``, ``oof_metrics``: the fit and its out-of-fold
      metrics, one xgboost fit per unit; ``fit_reduce`` gives the bundle files and never loads a booster.

    Examples
    --------
    >>> from silly_kicks.xsuccess import XSUCCESS_TRAINING
    >>> XSUCCESS_TRAINING.name
    'xsuccess'
    >>> len(XSUCCESS_TRAINING.fit_units), XSUCCESS_TRAINING.fit_units[0]
    (36, 'final-cal0')
    """

    # common to every trained model
    name: str
    model_class: Callable[[], type]
    feature_names: tuple[str, ...]
    features: Callable[[pd.DataFrame], np.ndarray]
    training_rows: Callable[[pd.DataFrame, str], pd.DataFrame]
    # the HPO study
    study_arrays: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray, np.ndarray]]
    search_space: Callable[..., dict]
    objective_class: Callable[[], type]
    cv_fold_plan: Callable[..., list]
    eval_fold: Callable[..., object]
    # the fit
    match_folds: Callable[[pd.DataFrame], tuple[np.ndarray, list]]
    fit_units: tuple[str, ...]
    fit_unit: Callable[..., object]
    fit_reduce: Callable[..., tuple[dict, dict, str]]
    oof_metrics: Callable[[pd.DataFrame, np.ndarray, np.ndarray], dict]


XSUCCESS_TRAINING = XSuccessTraining(
    name="xsuccess",
    model_class=_model_class,
    feature_names=tuple(FEATURE_NAMES),
    features=xsuccess_features,
    training_rows=_training_rows,
    study_arrays=_study_arrays,
    search_space=_search_space,
    objective_class=_objective_class,
    cv_fold_plan=_cv_fold_plan,
    eval_fold=_eval_fold,
    match_folds=_match_folds,
    fit_units=tuple(sorted(f"{fit}-{part}" for fit in _FITS for part in _PARTS)),
    fit_unit=_fit_unit,
    fit_reduce=_fit_reduce,
    oof_metrics=_oof_metrics,
)
