"""The public training interface of the pass-completion model (``PASS_COMPLETION_TRAINING``).

The trainer script (``scripts/train_pass_completion.py``) keeps the stages, the shard format, the bundle files and the
model card. It reads from one ``PassCompletionTraining`` the model class, the feature names and the GroupKFold-by-match
out-of-fold metrics. sklearn loads only inside the metrics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.typed_ids import require_typed_ids

from . import _model as pmodel
from ._features import FEATURE_NAMES


def _model_class() -> type:
    """``PassCompletionModel`` as ``_model`` holds it at call time (a patch of the attribute reaches it)."""
    return pmodel.PassCompletionModel


def _training_rows(actions: pd.DataFrame, match_id: str) -> pd.DataFrame:
    """The rows of one match that a fit reads (pure), with ``match_id`` in ``game_id``."""
    rows = pmodel._pass_rows(actions)[["type_id", "result_id", "start_x", "start_y", "end_x", "end_y"]].copy()
    require_typed_ids("training_rows", match_id=match_id)
    rows.insert(0, "game_id", match_id)
    return rows.reset_index(drop=True)


def _predict(model, rows: pd.DataFrame) -> np.ndarray:
    return np.asarray(
        model.predict_completion(
            rows["start_x"].to_numpy(),
            rows["start_y"].to_numpy(),
            rows["end_x"].to_numpy(),
            rows["end_y"].to_numpy(),
        ),
        dtype=float,
    )


def _cross_val_metrics(pooled: pd.DataFrame, *, on_fold=None) -> dict:
    """GroupKFold-by-match out-of-fold AUC / ECE / Brier + the held-out base rate (pure).

    The base rate is the label mean over the finite-prediction rows -- the ``brier_noskill`` a Brier skill score is
    measured against downstream (spec PLAN-09). ``on_fold(k, n)`` is called once per fold.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    from silly_kicks.calibration_metrics import ece
    from silly_kicks.expected_passing import PassCompletionModel

    pooled = require_typed_ids("cross_val_metrics", pooled)
    success = spadlconfig.result_id["success"]
    y = (pooled["result_id"].to_numpy() == success).astype(int)
    groups = pooled["game_id"].fillna("nan").to_numpy()  # the rows with no match are one group
    n_splits = min(5, len(np.unique(groups)))
    oof = np.full(len(y), np.nan)
    if n_splits < 2:
        oof = _predict(PassCompletionModel().fit(pooled), pooled)
    else:
        for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(pooled, y, groups), start=1):
            m = PassCompletionModel().fit(pooled.iloc[tr])
            oof[te] = _predict(m, pooled.iloc[te])
            if on_fold is not None:
                on_fold(k, n_splits)

    keep = np.isfinite(oof)
    yk = y[keep]
    ok = oof[keep]
    auc = float(cast(float, roc_auc_score(yk, ok))) if len(np.unique(yk)) > 1 else float("nan")
    brier = float(np.mean((ok - yk) ** 2)) if len(ok) else float("nan")
    base_rate = float(yk.mean()) if len(yk) else float("nan")
    return {
        "auc": auc,
        "ece": float(ece(yk, ok)) if len(ok) else float("nan"),
        "brier": brier,
        "base_rate": base_rate,
        "n_oof": len(ok),
    }


@dataclass(frozen=True)
class PassCompletionTraining:
    """What the pass-completion trainer reads from the library (the cycle 4 form: one record, module-level fields).

    Every callable field is a module-level function, so an instance pickles. ``model_class`` resolves when called.
    ``training_rows(actions, match_id)`` gives the fit rows of one match.
    ``cross_val_metrics`` takes ``on_fold(k, n)``, called once per fold (the trainer prints a progress line).

    Examples
    --------
    >>> from silly_kicks.expected_passing import PASS_COMPLETION_TRAINING, PassCompletionModel
    >>> PASS_COMPLETION_TRAINING.name, PASS_COMPLETION_TRAINING.model_class() is PassCompletionModel
    ('pass_completion', True)
    >>> PASS_COMPLETION_TRAINING.feature_names[:2]
    ('distance', 'angle')
    """

    name: str
    model_class: Callable[[], type]
    feature_names: tuple[str, ...]
    training_rows: Callable[[pd.DataFrame, str], pd.DataFrame]
    cross_val_metrics: Callable[..., dict]


PASS_COMPLETION_TRAINING = PassCompletionTraining(
    name="pass_completion",
    model_class=_model_class,
    feature_names=tuple(FEATURE_NAMES),
    training_rows=_training_rows,
    cross_val_metrics=_cross_val_metrics,
)
