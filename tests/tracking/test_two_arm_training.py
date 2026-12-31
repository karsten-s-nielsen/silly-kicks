"""The public training interface of the two-arm family (xShot, xCross): each field resolves to its model's own
library object, the model class is read at call time (so a patch of the model module reaches it), an instance pickles
(it rides into InnerPool children), the shared gate fold uses the pinned parameters it is given, and the package
import loads neither the HPO stack nor the new module's heavy dependencies at module level."""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import pickle
import subprocess
import sys
from typing import cast

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import XCROSS_TRAINING, XSHOT_TRAINING, TwoArmTraining, XCrossTraining
from silly_kicks.tracking import _two_arm_training as tat_lib
from silly_kicks.tracking import _xcross_attempt as xc
from silly_kicks.tracking import _xcross_eval as ev
from silly_kicks.tracking import _xshot_occurrence as xs
from silly_kicks.tracking._two_arm_objective import TwoArmObjective


def test_each_instance_carries_its_own_models_objects():
    assert isinstance(XSHOT_TRAINING, TwoArmTraining) and isinstance(XCROSS_TRAINING, XCrossTraining)
    assert XSHOT_TRAINING.pinned_params is tat_lib._pinned_params
    assert XCROSS_TRAINING.pinned_params is tat_lib._pinned_params
    assert XSHOT_TRAINING.default_action_types == xs._DEFAULT_SHOT_TYPES
    assert XCROSS_TRAINING.default_action_types == xc._DEFAULT_CROSS_TYPES
    assert list(XSHOT_TRAINING.feature_names["position_only"]) == xs.XSHOT_FEATURE_NAMES_POSITION_ONLY
    assert list(XCROSS_TRAINING.feature_names["faithful"]) == xc.XCROSS_FEATURE_NAMES_FAITHFUL
    assert XCROSS_TRAINING.gk_substitution_probe is ev.gk_substitution_probe
    assert XSHOT_TRAINING.objective_class() is XCROSS_TRAINING.objective_class() is TwoArmObjective


def test_the_model_class_and_the_training_data_function_are_read_when_called(monkeypatch):
    fake = type("Fake", (), {})
    monkeypatch.setattr(xs, "XShotOccurrenceModel", fake)
    monkeypatch.setattr(xc, "XCrossAttemptModel", fake)
    monkeypatch.setattr(xs, "prepare_xshot_training_data", lambda *a, **k: "xs")
    monkeypatch.setattr(xc, "prepare_xcross_training_data", lambda *a, **k: "xc")
    assert XSHOT_TRAINING.model_class() is fake and XCROSS_TRAINING.model_class() is fake
    assert (XSHOT_TRAINING.prepare_training_data(), XCROSS_TRAINING.prepare_training_data()) == ("xs", "xc")


def test_an_instance_pickles():
    # An in-process round trip of our own object: the InnerPool sends it to its children by pickle (no file, no
    # untrusted input; trained artifacts stay pickle-free).
    for training in (XSHOT_TRAINING, XCROSS_TRAINING):
        assert pickle.loads(pickle.dumps(training)) == training  # noqa: S301 -- our own object, in process
        assert hash(training) == hash(pickle.loads(pickle.dumps(training)))  # noqa: S301


def test_the_shared_fold_uses_the_pinned_parameters_it_gets():
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=40)})
    y = np.array([0, 1] * 20)
    seen = []

    def marker(params):
        seen.append(dict(params))
        return {"n_estimators": 2, "max_depth": 1, "random_state": 0, "n_jobs": 1}

    tr, te = np.arange(30), np.arange(30, 40)
    tat_lib._gate_fold(X, y, 0, tr, te, {"marker": 1}, pinned_params=marker)
    assert seen == [{"marker": 1}]


@pytest.mark.parametrize(("training", "module"), [(XSHOT_TRAINING, xs), (XCROSS_TRAINING, ev)], ids=["xs", "xc"])
def test_each_gate_fold_passes_its_own_models_pinned_parameters(training, module, monkeypatch):
    pytest.importorskip("xgboost")
    seen = []
    monkeypatch.setattr(module, "_pinned_params", lambda p: (seen.append(p), {"n_estimators": 2, "n_jobs": 1})[1])
    X, y = pd.DataFrame({"a": np.arange(40.0)}), np.array([0, 1] * 20)
    training.gate_fold(X, y, 0, np.arange(30), np.arange(30, 40), {"mine": 1})
    assert seen == [{"mine": 1}]


def test_no_hpo_stack_at_package_import():
    code = "import sys, silly_kicks.tracking; print(sorted(m for m in ('ruthless', 'optuna') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout  # noqa: S603
    assert out.strip() == "[]"


@pytest.mark.repo_guard
def test_the_new_module_has_no_module_level_heavy_import():
    tree = ast.parse(pathlib.Path(tat_lib.__file__).read_text(encoding="utf-8"))
    top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {(n.module or "").split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert not top & {"xgboost", "optuna", "ruthless"}
    models = {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert not {m for m in models if m.startswith("silly_kicks.tracking._x")}, "the neutral module imports a model"


@pytest.mark.repo_guard
def test_the_neutral_module_imports_no_model_module_anywhere():
    # B3 (C's ruling 4): the home of the twins imports no model module, function-local imports included.
    paths = []
    for n in ast.walk(ast.parse(pathlib.Path(tat_lib.__file__).read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom):
            base = f"silly_kicks.tracking.{n.module or ''}".rstrip(".") if n.level else (n.module or "")
            paths += [(n.lineno, base)] + [(n.lineno, f"{base}.{a.name}") for a in n.names]
        elif isinstance(n, ast.Import):
            paths += [(n.lineno, a.name) for a in n.names]
    assert sorted({ln for ln, p in paths if p.startswith("silly_kicks.tracking._x")}) == []


def test_xcross_gate_combine_takes_the_positive_rate_in_the_trainer_key_order():
    # The owner's word: XCROSS_TRAINING.gate_combine takes (folds, positive_rate), as xShot's does; the keys keep the
    # order that the xCross trainer writes today.
    folds = [(0.5, 0.2, 0.7), None, (0.4, 0.1, None)]
    got = XCROSS_TRAINING.gate_combine(folds, 0.25)
    keys = ["pr_auc", "brier", "log_loss", "pr_auc_std", "n_usable_folds", "positive_rate", "base_rate_brier"]
    assert list(got) == keys
    assert got == {**ev._cv_score_combine(folds), "positive_rate": 0.25, "base_rate_brier": 0.25 * 0.75}


def test_the_fold_pr_auc_is_the_average_precision_of_float64_scores():
    # scikit-learn 1.10 computes the average precision in the scores' own float32 (XGBoost's): both fold functions read
    # them as float64, as earlier releases did, so the fold PR-AUC does not move with the release
    pytest.importorskip("xgboost")
    from sklearn.metrics import average_precision_score
    from xgboost.sklearn import XGBClassifier

    rng = np.random.default_rng(5)
    a = rng.normal(size=240)
    X, y = pd.DataFrame({"a": a, "b": rng.normal(size=240)}), (a + 0.8 * rng.normal(size=240) > 0.4).astype(int)
    tr, te = np.arange(160), np.arange(160, 240)
    out = tat_lib._gate_fold(X, y, 0, tr, te, {}, pinned_params=XSHOT_TRAINING.pinned_params, return_oof=True)
    assert out is not None
    res, p, _ = cast("tuple[tuple[float, float, float | None], np.ndarray, float]", out)  # the return_oof shape
    assert p.dtype == np.float32  # the precondition: XGBoost's scores are float32 (and the fold returns them so)
    assert res[2] == float(average_precision_score(y[te], p.astype(np.float64)))
    clf = XGBClassifier(**tat_lib._pinned_params({})).fit(X.iloc[tr].to_numpy(dtype=float), y[tr])
    q = clf.predict_proba(X.iloc[te].to_numpy(dtype=float))[:, 1]
    fold = tat_lib._eval_fold(X, y, 0, tr, te, {})
    assert fold is not None
    assert fold[1] == float(average_precision_score(y[te], q.astype(np.float64)))


def test_public_folds_gives_fixed_fold_rows():
    # B3 value test: the fold rows of a fixed input (5 public groups; group "f" is not public and is never dropped)
    # are the seeded StratifiedGroupKFold split of the public rows 0-9 (the oracle; the fold order differs by sklearn).
    from sklearn.model_selection import StratifiedGroupKFold

    g, y = np.repeat(["a", "b", "c", "d", "e", "f"], 2), np.tile([0, 1], 6)
    _, _, folds = TwoArmTraining.public_folds(pd.DataFrame({"x": range(12)}), y, g, g != "f")
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    want = [te.tolist() for _, te in skf.split(y[:10], y[:10], g[:10])]
    assert [te.tolist() for te, _ in folds] == want
    assert [np.flatnonzero(~tr).tolist() for _, tr in folds] == want


def test_fit_scores_gives_fixed_pooled_and_slice_values():
    # B3 value test: the held-out PR-AUC (pooled, per slice) of a fixed noisy input, without and with the train-only
    # thinning (its seed changes the values), each fit at the instance's pinned parameters (the spy).
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    a = rng.normal(size=32)
    X, y = pd.DataFrame({"a": a, "b": rng.normal(size=32)}), (a + rng.normal(size=32) > 0.5).astype(int)
    slices = {"low": X["b"].to_numpy()[24:] < 0, "high": X["b"].to_numpy()[24:] >= 0}
    seen: list = []
    training = dataclasses.replace(
        XSHOT_TRAINING, pinned_params=lambda p: seen.append(p) or XSHOT_TRAINING.pinned_params(p)
    )
    got = [
        training.fit_scores(X[:24], y[:24], X[24:], y[24:], {}, slices=slices, negative_subsample=ns, seed=3)
        for ns in (None, 0.5)
    ]
    assert got == [(10 / 21, {"low": 0.75, "high": 1 / 3}), (0.42499999999999993, {"low": 0.45, "high": 0.5})]
    assert seen == [{}, {}]
