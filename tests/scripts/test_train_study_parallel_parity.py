"""Task 6 guard: an F1b study run on the shared-mmap corpus == the in-memory study, byte-identical.

ADR-128: the serial-vs-parallel ASSEMBLE equality (xshot and xcross) moved to
tests/scripts/test_parity_xshot_occurrence.py and tests/scripts/test_parity_xcross_attempt.py -- the 5c
study fan-out is gone, and every stage output is compared at W2N2 there.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("ruthless")

from scripts import train_xshot_occurrence as tr
from scripts._corpus_mmap import load_design_matrix, persist_design_matrix


@pytest.mark.slow
def test_study_from_shared_corpus_matches_in_memory_booster_bytes(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((400, 3)).astype(np.float64), columns=["a", "b", "c"])
    y = (X["a"] > 0).to_numpy().astype(np.int8)
    groups = np.arange(400) % 6

    s_params, s_booster = tr._fit_study_for_test(X, y, groups, "full_f0", n_trials=5, seed=42)

    p = tmp_path / "dm"
    persist_design_matrix(X, y, groups, p)
    Xs, ys, gs = load_design_matrix(p)
    p_params, p_booster = tr._fit_study_for_test(Xs, ys, gs, "full_f0", n_trials=5, seed=42)

    assert s_params == p_params
    assert s_booster.save_raw("json") == p_booster.save_raw("json")  # byte-identical model
    assert s_booster.feature_names == p_booster.feature_names == ["a", "b", "c"]


def test_the_pool_child_keys_its_prepared_fold_by_the_unit(monkeypatch):
    """`study_fold_task` (the shared pool child since 4.148.0) passes the model's `eval_fold` the fold cache key
    ``(prep token, rows digest, plan digest, fold, negative_subsample, seed)``, so every later trial of the study
    reuses the prepared fold (refit spec 5.1); no subsample keys 0.0."""
    from types import SimpleNamespace

    from scripts import _two_arm_trainer as tat

    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    y = np.array([0, 1, 0, 1])
    monkeypatch.setattr(tat, "_FOLD_DATA", {("corpus", "rows.npy"): (X, y)})
    monkeypatch.setattr(tat, "_FOLD_PLAN", {"plan.npz": {1: (np.array([0, 1]), np.array([2, 3]))}})
    seen: list[dict] = []
    training = SimpleNamespace(eval_fold=lambda *a, **k: seen.append(k) or (0.1, 0.2, 0.3))
    unit = ("prep", "rows", "plan")
    assert tat.study_fold_task(training, "corpus", "rows.npy", "plan.npz", 1, {}, 0.5, 7, unit) == (0.1, 0.2, 0.3)
    tat.study_fold_task(training, "corpus", "rows.npy", "plan.npz", 1, {}, None, 7, unit)
    assert [k["cache_key"] for k in seen] == [(*unit, 1, 0.5, 7), (*unit, 1, 0.0, 7)]
    assert (seen[0]["negative_subsample"], seen[0]["subsample_seed"]) == (0.5, 7)
