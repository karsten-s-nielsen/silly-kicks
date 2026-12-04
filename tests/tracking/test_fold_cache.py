"""The prepared-fold cache of the HPO studies (refit spec 5.1, 5.9).

A study evaluates the same CV folds in every trial. A pool child keeps each fold prepared once (the row slice, the
same-seed subsample and the xgboost quantile input), keyed by ``(corpus digest, rows digest, plan digest, fold,
negative_subsample, seed)``, so a changed input cannot hit a stale entry. The cache is bounded to the leased unit:
an entry of another unit clears it. A fit on a cached fold is the fit on a freshly built fold, bit for bit, and both
are the ``XGBClassifier.fit`` the scorer replaces.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

from silly_kicks._fold_cache import (
    FoldCacheKey,
    clear_fold_cache,
    fit_prepared_fold,
    fold_cache_keys,
    prepare_fold,
    prepared_fold,
    score_prepared_fold,
)

_PARAMS = {
    "n_estimators": 30,
    "max_depth": 3,
    "learning_rate": 0.2,
    "tree_method": "hist",
    "n_jobs": 1,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "random_state": 42,
    "eval_metric": "logloss",
    "verbosity": 0,
}


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 600
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    y = (rng.random(n) < 1 / (1 + np.exp(-(X["f0"].to_numpy() - 1.5)))).astype(int)
    tr, te = np.arange(0, 450), np.arange(450, n)
    return X, y, tr, te


def _key(rows: str = "rows-1", fold: int = 0) -> FoldCacheKey:
    return ("corpus-1", rows, "plan-1", fold, 0.5, 42)


@pytest.fixture(autouse=True)
def _empty_cache():
    clear_fold_cache()
    yield
    clear_fold_cache()


def _builder(counter: list[int], fold: int = 0):
    X, y, tr, te = _data()

    def build():
        counter.append(fold)
        return prepare_fold(X, y, fold, tr, te, negative_subsample=0.5, subsample_seed=42)

    return build


def test_same_key_builds_once():
    built: list[int] = []
    a = prepared_fold(_key(), _builder(built))
    b = prepared_fold(_key(), _builder(built))
    assert a is b and built == [0]


def test_changed_rows_digest_misses():
    built: list[int] = []
    a = prepared_fold(_key("rows-1"), _builder(built))
    b = prepared_fold(_key("rows-2"), _builder(built))  # another input: never the stale entry
    assert a is not b and built == [0, 0]


def test_cache_cleared_on_new_lease():
    built: list[int] = []
    prepared_fold(_key("rows-1", 0), _builder(built, 0))
    prepared_fold(_key("rows-1", 1), _builder(built, 1))
    assert set(fold_cache_keys()) == {_key("rows-1", 0), _key("rows-1", 1)}
    prepared_fold(_key("rows-2", 0), _builder(built, 0))  # the child now serves another unit
    assert set(fold_cache_keys()) == {_key("rows-2", 0)}


def test_a_skipped_fold_is_cached_as_skipped():
    X, y, _tr, te = _data()
    one_class = np.flatnonzero(y == 0)[:200]
    built: list[int] = []

    def build():
        built.append(0)
        return prepare_fold(X, y, 0, one_class, te)  # a one-class train fold is not evaluated

    assert prepared_fold(_key(), build) is None
    assert prepared_fold(_key(), build) is None and built == [0]  # the skip is cached too


def test_cached_fold_gives_bitwise_equal_fit():
    import xgboost as xgb

    X, y, tr, te = _data()
    cached = prepare_fold(X, y, 0, tr, te, negative_subsample=0.5, subsample_seed=42)
    assert cached is not None
    first = fit_prepared_fold(cached, _PARAMS).get_booster().save_raw("json")
    again = fit_prepared_fold(cached, _PARAMS).get_booster().save_raw("json")  # reuses the quantile input
    fresh = prepare_fold(X, y, 0, tr, te, negative_subsample=0.5, subsample_seed=42)
    assert fresh is not None
    rebuilt = fit_prepared_fold(fresh, _PARAMS).get_booster().save_raw("json")
    plain = xgb.XGBClassifier(**_PARAMS)
    plain.fit(cached.x_train, cached.y_train)  # the fit the scorer replaces
    assert first == again == rebuilt == plain.get_booster().save_raw("json")
    assert len(cached.dtrain) == 1  # one quantile input for both fits


def test_the_prepared_scorer_equals_the_fold_scorers_it_replaces():
    """The xShot, xCross and xSuccess fold scorers give the same numbers through the shared prepared fold."""
    from silly_kicks.tracking._xcross_attempt_objective import eval_fold as xcross_eval_fold
    from silly_kicks.tracking._xshot_occurrence import _pinned_params as xshot_params
    from silly_kicks.tracking._xshot_occurrence_objective import eval_fold as xshot_eval_fold
    from silly_kicks.xsuccess._objective import _fold_score, _pinned

    X, y, tr, te = _data()
    pf = prepare_fold(X, y, 2, tr, te, negative_subsample=0.5, subsample_seed=42)
    assert pf is not None
    want = score_prepared_fold(pf, xshot_params({"max_depth": 3}))
    assert xshot_eval_fold(X, y, 2, tr, te, {"max_depth": 3}, negative_subsample=0.5, subsample_seed=42) == want
    assert xcross_eval_fold(X, y, 2, tr, te, {"max_depth": 3}, negative_subsample=0.5, subsample_seed=42) == want
    Xa = X.to_numpy(dtype=float)
    plain = prepare_fold(Xa, y, 0, tr, te)
    assert plain is not None
    assert _fold_score(Xa, y, tr, te, {"max_depth": 3}) == score_prepared_fold(plain, _pinned({"max_depth": 3}))


@pytest.mark.parametrize("model", ["xshot_occurrence", "xcross_attempt"])
def test_a_fold_scorer_given_a_cache_key_prepares_the_fold_once(model, monkeypatch):
    """A pool child scores one study's folds in every trial: with a ``cache_key`` the model's ``eval_fold`` prepares
    each fold once and gives the numbers it gives without the key (the shared trainer passes the key; 4.148.0 moved
    the pool child there, refit spec 5.1)."""
    import importlib

    from silly_kicks import _fold_cache

    mod = importlib.import_module(f"silly_kicks.tracking._{model}_objective")
    built: list[int] = []
    real = _fold_cache.prepare_fold
    monkeypatch.setattr(_fold_cache, "prepare_fold", lambda *a, **k: built.append(1) or real(*a, **k))
    X, y, tr, te = _data()
    kw = {"negative_subsample": 0.5, "subsample_seed": 42}
    first = mod.eval_fold(X, y, 2, tr, te, {"max_depth": 3}, cache_key=_key(fold=2), **kw)
    again = mod.eval_fold(X, y, 2, tr, te, {"max_depth": 4}, cache_key=_key(fold=2), **kw)
    assert len(built) == 1 and fold_cache_keys() == [_key(fold=2)]
    assert first == mod.eval_fold(X, y, 2, tr, te, {"max_depth": 3}, **kw)  # no key: a fresh fold, same numbers
    assert again == mod.eval_fold(X, y, 2, tr, te, {"max_depth": 4}, **kw)
    assert len(built) == 3  # the two calls without a key prepared their own folds


def test_the_xsuccess_record_given_a_cache_key_prepares_the_fold_once(monkeypatch):
    """The xSuccess trainer's pool child scores through ``XSUCCESS_TRAINING.eval_fold`` (4.149.0): with a
    ``cache_key`` it prepares each fold once and gives the numbers of the keyless fold score (refit spec 5.1)."""
    from silly_kicks import _fold_cache
    from silly_kicks.xsuccess import XSUCCESS_TRAINING

    built: list[int] = []
    real = _fold_cache.prepare_fold
    monkeypatch.setattr(_fold_cache, "prepare_fold", lambda *a, **k: built.append(1) or real(*a, **k))
    X, y, tr, te = _data()
    Xa = X.to_numpy(dtype=float)
    first = XSUCCESS_TRAINING.eval_fold(Xa, y, tr, te, {"max_depth": 3}, cache_key=_key(fold=1))
    again = XSUCCESS_TRAINING.eval_fold(Xa, y, tr, te, {"max_depth": 4}, cache_key=_key(fold=1))
    assert len(built) == 1 and fold_cache_keys() == [_key(fold=1)]
    assert first == XSUCCESS_TRAINING.eval_fold(Xa, y, tr, te, {"max_depth": 3})  # no key: the plain fold score
    assert again == XSUCCESS_TRAINING.eval_fold(Xa, y, tr, te, {"max_depth": 4})
