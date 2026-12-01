"""Oracle of the PAUSA family's OBSO reuse (refit spec 5.8b and 9): when ``add_obso`` ran earlier in the same producer
pass, ``add_pausa`` reads its OBSO columns instead of computing OBSO a second time. The enriched actions and the report
equal the pass without the reuse, bit for bit; the reuse really happens (OBSO is computed once) and adds no warning.
"""

from __future__ import annotations

import warnings

import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.tracking import _run_features, features
from silly_kicks.tracking._run_features import run_tracking_features
from tests.tracking._space_creation_mirror_fixture import build_mirror_fixture
from tests.tracking.test_obso_xt_wiring import _fitted_xt


def _inputs():
    actions, frames = build_mirror_fixture()
    return actions, frames, _fitted_xt()


def _counting(monkeypatch):
    calls = {"n": 0}
    real = features.add_obso

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(features, "add_obso", spy)  # the name add_pausa calls; the family call holds the original
    return calls


@pytest.mark.parametrize("families", [["add_obso", "add_pausa"], ["add_pausa", "add_obso"], ["add_pausa"]])
def test_the_pass_equals_the_pass_without_reuse(families, monkeypatch):
    actions, frames, xt = _inputs()
    with monkeypatch.context() as m:
        m.setattr(_run_features, "_REUSED_COLUMNS", {})
        old, old_report = run_tracking_features(actions, frames, xt=xt, families=families)
    new, new_report = run_tracking_features(actions, frames, xt=xt, families=families)
    assert first_difference(old, new) is None
    assert old_report.family_status == new_report.family_status
    assert new["pausa_composite"].notna().any()  # non-vacuous: PAUSA ran and valued passes


def test_obso_is_computed_once_and_without_a_warning(monkeypatch):
    actions, frames, xt = _inputs()
    calls = _counting(monkeypatch)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _enriched, report = run_tracking_features(actions, frames, xt=xt, families=["add_obso", "add_pausa"])
    assert report.family_status == {"add_obso": "ran", "add_pausa": "ran"}
    assert calls["n"] == 0  # add_pausa did not call add_obso again
    assert not [w for w in seen if w.category.__name__ == "IgnoredSurfaceInputsWarning"]
    calls["n"] = 0
    with monkeypatch.context() as m:
        m.setattr(_run_features, "_REUSED_COLUMNS", {})
        run_tracking_features(actions, frames, xt=xt, families=["add_obso", "add_pausa"])
    assert calls["n"] == 1  # non-vacuous: without the reuse PAUSA computes OBSO itself


def test_caller_supplied_obso_columns_keep_the_reference_path(monkeypatch):
    actions, frames, xt = _inputs()
    first, _ = run_tracking_features(actions, frames, xt=xt, families=["add_obso"])
    supplied = actions.assign(**{c: first[c] for c in ("obso_actual", "obso_peak", "obso_optimal")})
    with monkeypatch.context() as m:
        m.setattr(_run_features, "_REUSED_COLUMNS", {})
        with warnings.catch_warnings(record=True) as old_seen:
            warnings.simplefilter("always")
            old, _ = run_tracking_features(supplied, frames, xt=xt, families=["add_obso", "add_pausa"])
    with warnings.catch_warnings(record=True) as new_seen:
        warnings.simplefilter("always")
        new, _ = run_tracking_features(supplied, frames, xt=xt, families=["add_obso", "add_pausa"])
    assert first_difference(old, new) is None
    names = [w.category.__name__ for w in new_seen]
    assert names.count("IgnoredSurfaceInputsWarning") == 1
    assert [w.category.__name__ for w in old_seen] == names


def test_the_oracle_has_teeth(monkeypatch):
    actions, frames, xt = _inputs()
    with monkeypatch.context() as m:
        m.setattr(_run_features, "_REUSED_COLUMNS", {})
        old, _ = run_tracking_features(actions, frames, xt=xt, families=["add_obso", "add_pausa"])
    new, _ = run_tracking_features(actions, frames, xt=xt, families=["add_obso", "add_pausa"])
    col = next(c for c in new.columns if c.startswith("pausa_") and new[c].notna().any())
    new.loc[new[col].notna().idxmax(), col] = new[col].dropna().iloc[0] + 1e-9
    assert first_difference(old, new) is not None
