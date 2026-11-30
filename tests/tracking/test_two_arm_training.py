"""The public training interface of the two-arm family (xShot, xCross): each field resolves to its model's own
library object, the model class is read at call time (so a patch of the model module reaches it), an instance pickles
(it rides into InnerPool children), the shared gate fold uses the pinned parameters it is given, and the package
import loads neither the HPO stack nor the new module's heavy dependencies at module level."""

from __future__ import annotations

import ast
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import XCROSS_TRAINING, XSHOT_TRAINING, TwoArmTraining, XCrossTraining
from silly_kicks.tracking import _two_arm_training as tat_lib
from silly_kicks.tracking import _xcross_attempt as xc
from silly_kicks.tracking import _xcross_eval as ev
from silly_kicks.tracking import _xshot_occurrence as xs


def test_each_instance_carries_its_own_models_objects():
    assert isinstance(XSHOT_TRAINING, TwoArmTraining) and isinstance(XCROSS_TRAINING, XCrossTraining)
    assert XSHOT_TRAINING.pinned_params is xs._pinned_params
    assert XCROSS_TRAINING.pinned_params is xc._pinned_params
    assert XSHOT_TRAINING.default_action_types == xs._DEFAULT_SHOT_TYPES
    assert XCROSS_TRAINING.default_action_types == xc._DEFAULT_CROSS_TYPES
    assert list(XSHOT_TRAINING.feature_names["position_only"]) == xs.XSHOT_FEATURE_NAMES_POSITION_ONLY
    assert list(XCROSS_TRAINING.feature_names["faithful"]) == xc.XCROSS_FEATURE_NAMES_FAITHFUL
    assert XCROSS_TRAINING.gk_substitution_probe is ev.gk_substitution_probe
    assert XSHOT_TRAINING.objective_class().__name__ == "XShotOccurrenceObjective"
    assert XCROSS_TRAINING.objective_class().__name__ == "XCrossAttemptObjective"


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


def test_the_new_module_has_no_module_level_heavy_import():
    tree = ast.parse(pathlib.Path(tat_lib.__file__).read_text(encoding="utf-8"))
    top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {(n.module or "").split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert not top & {"xgboost", "optuna", "ruthless"}
    models = {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert not {m for m in models if m.startswith("silly_kicks.tracking._x")}, "the neutral module imports a model"
