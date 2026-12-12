"""The lightgbm adapter of ``VAEP.fit`` (``silly_kicks.vaep.learners._fit_lightgbm``) passes ``LGBMClassifier.fit``
only keywords that lightgbm 4 takes. lightgbm 4 (the versions that the ``lightgbm`` extra allows) takes no
``verbose`` and no ``early_stopping_rounds``; 4.154.0 passed both, so each ``VAEP.fit(learner="lightgbm")`` failed
with ``TypeError``. CI holds no lightgbm: the first test puts a stand-in with the ``fit`` keywords of lightgbm 4 in
place of the module, so it runs in every CI leg; the second fits and rates with lightgbm itself and is skipped where
lightgbm is not installed."""

import types
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from silly_kicks.atomic.spadl import convert_to_atomic
from silly_kicks.atomic.vaep import AtomicVAEP
from silly_kicks.vaep import VAEP, learners


class _Lightgbm4Classifier:
    """A stand-in for ``lightgbm.LGBMClassifier``: ``fit`` takes the keywords of lightgbm 4 (4.0 to 4.7) and no
    others, so a keyword that lightgbm 4 does not take raises the ``TypeError`` of lightgbm 4."""

    fits: ClassVar[list[dict]] = []

    def __init__(self, **params):
        self.params = params

    def fit(
        self,
        x,
        y,
        sample_weight=None,
        init_score=None,
        eval_set=None,
        eval_names=None,
        eval_sample_weight=None,
        eval_class_weight=None,
        eval_init_score=None,
        eval_metric=None,
        feature_name="auto",
        categorical_feature="auto",
        callbacks=None,
        init_model=None,
        *,
        eval_X=None,  # noqa: N803 - the keyword of lightgbm 4.7
        eval_y=None,
    ):
        type(self).fits.append({"eval_set": eval_set, "eval_metric": eval_metric, "callbacks": callbacks})
        return self

    def predict_proba(self, x):
        return np.full((len(x), 2), 0.5)


@pytest.fixture
def lightgbm4(monkeypatch):
    _Lightgbm4Classifier.fits = []
    stand_in = types.SimpleNamespace(
        LGBMClassifier=_Lightgbm4Classifier,
        early_stopping=lambda stopping_rounds, **_: ("early_stopping", stopping_rounds),
        log_evaluation=lambda period=1, **_: ("log_evaluation", period),
    )
    monkeypatch.setattr(learners, "lightgbm", stand_in)
    return _Lightgbm4Classifier


@pytest.mark.parametrize("val_size", [0.25, 0.0], ids=["validation set", "no validation set"])
def test_lightgbm_fit_takes_only_the_keywords_of_lightgbm_4(lightgbm4, game, actions, val_size) -> None:
    """``VAEP.fit(learner="lightgbm")`` and ``rate`` run against the ``fit`` keywords of lightgbm 4. Fails on
    4.154.0 with ``TypeError: ... got an unexpected keyword argument 'verbose'``. With a validation set the early stop
    (10 rounds) is a callback and ``fit`` gets the set; without one there is no early stop."""
    v = VAEP()
    X, y = v.compute_features(game, actions), v.compute_labels(game, actions)
    v.fit(X, y, learner="lightgbm", val_size=val_size, random_state=0)
    assert len(lightgbm4.fits) == len(y.columns) == 2  # one model for each label: non-vacuity
    for fit in lightgbm4.fits:
        assert fit["eval_metric"] == "auc"
        assert ("log_evaluation", 1) in fit["callbacks"]
        assert (("early_stopping", 10) in fit["callbacks"]) == (val_size > 0)
        assert (fit["eval_set"] is not None) == (val_size > 0)
    assert len(v.rate(game, actions)) == len(actions)


def test_lightgbm_fit_takes_fit_params_with_no_callbacks(lightgbm4, game, actions) -> None:
    """A caller's ``fit_params`` with ``callbacks=None`` and a validation set run: the early stop is the one callback.
    Fails when the adapter unpacks ``None`` (``TypeError``)."""
    v = VAEP()
    X, y = v.compute_features(game, actions), v.compute_labels(game, actions)
    v.fit(X, y, learner="lightgbm", val_size=0.25, fit_params={"eval_metric": "auc", "callbacks": None}, random_state=0)
    assert [fit["callbacks"] for fit in lightgbm4.fits] == [[("early_stopping", 10)]] * 2


@pytest.mark.parametrize("val_size", [0.25, 0.0], ids=["validation set", "no validation set"])
@pytest.mark.parametrize("level", ["standard", "atomic"])
def test_lightgbm_fits_and_rates(game, actions, level, val_size) -> None:
    """With lightgbm installed, ``VAEP.fit(learner="lightgbm")`` and ``rate`` run, standard and atomic, with and
    without a validation set, and give a value for each action. Skipped where lightgbm is not installed (each CI
    leg)."""
    pytest.importorskip("lightgbm")
    if level == "standard":
        v, acts = VAEP(), actions
    else:  # convert_to_atomic reads original_event_id, which the shared fixture leaves out
        v, acts = AtomicVAEP(), convert_to_atomic(actions.assign(original_event_id=[None] * len(actions)))
    X, y = v.compute_features(game, acts), v.compute_labels(game, acts)
    v.fit(X, y, learner="lightgbm", val_size=val_size, random_state=0)
    rated = v.rate(game, acts)
    assert len(rated) == len(acts)
    assert pd.Series(rated["vaep_value"]).notna().all()
