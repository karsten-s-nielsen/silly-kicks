"""`XGModel`: fit, serve, and the parameters-only, pickle-free artifact that fails closed (the library xG spec,
sections 5.1 and 5.3). No weights ship: every test fits or builds its own model."""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from silly_kicks.xg import XG_CONTEXT_FEATURES, XG_GEOMETRIC_FEATURES
from silly_kicks.xg._model import IntegrityError, XGModel

_XG = pathlib.Path(__file__).resolve().parents[2] / "silly_kicks" / "xg"


def _data(features: tuple[str, ...], n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, len(features))), columns=list(features))
    logit = -2.0 + 1.2 * x.iloc[:, 0] - 0.8 * x.iloc[:, 1]
    goals = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return x, goals


def _rewrite(path: pathlib.Path, edit) -> None:
    """Edit model.json and re-sign SHA256SUMS, so only the later checks can catch the edit."""
    payload = json.loads((path / "model.json").read_text(encoding="utf-8"))
    edit(payload)
    body = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (path / "model.json").write_bytes(body)
    lines = [ln for ln in (path / "SHA256SUMS").read_bytes().decode().splitlines() if not ln.endswith("model.json")]
    lines.insert(0, f"{hashlib.sha256(body).hexdigest()}  model.json")
    (path / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode())


@pytest.mark.parametrize("form", ["logistic", "boosted"])
def test_save_load_round_trip_both_forms(tmp_path, form):
    if form == "boosted":
        pytest.importorskip("xgboost")
    x, goals = _data(XG_CONTEXT_FEATURES)
    model = XGModel("shot_context").fit(x, goals, form=form)
    model.penalty_rate = 0.76
    model.save(tmp_path / "m")
    loaded = XGModel.load(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict_proba(x), model.predict_proba(x))
    assert (loaded.variant, loaded.form, loaded.penalty_rate) == ("shot_context", form, 0.76)
    assert loaded.feature_names == XG_CONTEXT_FEATURES
    p = loaded.predict_proba(x)
    assert ((p > 0) & (p < 1)).all()


@pytest.mark.parametrize("form", ["logistic", "boosted"])
def test_nan_feature_gives_nan(form):
    """Never a fabricated probability: XGBoost would score a NaN as a missing value, so the guard is the model's."""
    if form == "boosted":
        pytest.importorskip("xgboost")
    x, goals = _data(XG_CONTEXT_FEATURES)
    model = XGModel("shot_context").fit(x, goals, form=form)
    x.iloc[3, 1] = np.nan
    p = model.predict_proba(x)
    assert np.isnan(p[3]) and np.isfinite(np.delete(p, 3)).all()


def test_tampered_artifact_is_refused(tmp_path):
    x, goals = _data(XG_GEOMETRIC_FEATURES)
    XGModel("geometric").fit(x, goals, form="logistic").save(tmp_path / "m")
    raw = (tmp_path / "m" / "model.json").read_bytes()
    (tmp_path / "m" / "model.json").write_bytes(raw.replace(b'"logistic"', b'"logistik"'))
    with pytest.raises(IntegrityError, match="SHA"):
        XGModel.load(tmp_path / "m")


def test_feature_contract_mismatch_is_refused(tmp_path):
    x, goals = _data(XG_GEOMETRIC_FEATURES)
    XGModel("geometric").fit(x, goals, form="logistic").save(tmp_path / "m")
    _rewrite(tmp_path / "m", lambda d: d["feature_contract"]["constants"].update(nearest_defender_cap_m=25.0))
    with pytest.raises(IntegrityError, match="feature contract"):
        XGModel.load(tmp_path / "m")


def test_chirality_is_verified(tmp_path):
    x, goals = _data(XG_GEOMETRIC_FEATURES)
    XGModel("geometric").fit(x, goals, form="logistic").save(tmp_path / "m")

    def nudge(d):  # a parameter change the SHA no longer sees: only the served fingerprint can
        d["params"]["coef"][0] += 0.5

    _rewrite(tmp_path / "m", nudge)
    with pytest.raises(IntegrityError, match="chirality"):
        XGModel.load(tmp_path / "m")
    _rewrite(tmp_path / "m", lambda d: d.pop("chirality"))
    with pytest.raises(IntegrityError, match="chirality"):
        XGModel.load(tmp_path / "m")


def test_the_package_ships_no_weights():
    shipped = [p for p in _XG.rglob("*") if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts]
    assert shipped == []
    assert not hasattr(XGModel, "from_variant") and not hasattr(XGModel, "from_hub")


def test_boosted_model_without_xgboost_names_the_extra(tmp_path, monkeypatch):
    x, goals = _data(XG_CONTEXT_FEATURES)
    monkeypatch.setitem(sys.modules, "xgboost", None)  # the import fails, as without the extra
    with pytest.raises(ImportError, match=r"silly-kicks\[xgboost\]"):
        XGModel("shot_context").fit(x, goals, form="boosted")


def test_logistic_model_needs_no_extra(tmp_path, monkeypatch):
    x, goals = _data(XG_GEOMETRIC_FEATURES)
    monkeypatch.setitem(sys.modules, "xgboost", None)
    model = XGModel("geometric").fit(x, goals, form="logistic")
    model.save(tmp_path / "m")
    np.testing.assert_array_equal(XGModel.load(tmp_path / "m").predict_proba(x), model.predict_proba(x))


def test_logistic_predict_is_pure_numpy():
    """scikit-learn is imported inside the logistic fit only; the serve path (predict, load) never imports it."""
    tree = ast.parse((_XG / "_model.py").read_text(encoding="utf-8"))
    owners = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any(n.startswith("sklearn") for n in names):
                    owners.append(fn.name)
    module_level = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and "sklearn" in ast.unparse(n)]
    assert owners == ["_fit_logistic"] and not module_level, (owners, module_level)


def test_model_json_bytes_equal_on_every_platform(tmp_path):
    model = XGModel(
        "geometric",
        "logistic",
        params={"coef": [0.5, -1.0, 0.25, -0.75, 0.3], "intercept": -2.0, "mean": [0.0] * 5, "scale": [1.0] * 5},
        penalty_rate=0.76,
        feature_names=XG_GEOMETRIC_FEATURES,
    )
    model.save(tmp_path / "m")
    body = (tmp_path / "m" / "model.json").read_bytes()
    assert b"\r\n" not in body and body.endswith(b"\n")
    sums = (tmp_path / "m" / "SHA256SUMS").read_bytes()
    assert sums == f"{hashlib.sha256(body).hexdigest()}  model.json\n".encode()
    assert hashlib.sha256(body).hexdigest() == PINNED_SHA256


#: The SHA-256 of the fixed model's model.json (the same bytes on every platform).
PINNED_SHA256 = "a5fb5c94ce27afb407e60f848a9e4307ebc1d23d332709de1d74f09a6700cd13"
