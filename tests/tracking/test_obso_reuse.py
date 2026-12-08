"""The OBSO reuse of ``run_tracking_features`` (spec 3.3, 3.4): in one pass with ``add_obso`` and ``add_pausa``,
``add_pausa`` receives the OBSO columns that ``add_obso`` added and does not compute them again. The result, the family
status and the warnings equal the run with ``_REUSED_COLUMNS`` emptied; the reuse adds no
``IgnoredSurfaceInputsWarning``; a column the caller supplied is not reused (``add_pausa`` keeps its own path and its
warning). The guard fails when ``add_pausa`` computes the OBSO of each pass again (4.153.0: twice per pass action)."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from silly_kicks.tracking import _obso, _run_features, run_tracking_features
from tests._perf_structural import call_counter
from tests.tracking.test_obso import _make_pass_actions_and_frames


def test_one_pass_computes_each_obso_surface_once(monkeypatch, fitted_xt):
    calls = call_counter(monkeypatch, _obso, "compute_pass_obso")
    for families in (["add_obso"], ["add_obso", "add_pausa"]):
        n = calls["n"]
        run_tracking_features(*_make_pass_actions_and_frames(), xt=fitted_xt, families=families)
    assert calls["n"] - n == n > 0


def _run(actions: pd.DataFrame, frames: pd.DataFrame, xt) -> tuple:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out, report = run_tracking_features(actions, frames, xt=xt, families=["add_obso", "add_pausa"])
    return out, report.family_status, [(type(x.message).__name__, str(x.message)) for x in w]


@pytest.mark.parametrize("supplied", [False, True])
def test_the_reuse_changes_no_value_and_no_warning(monkeypatch, fitted_xt, supplied):
    actions, frames = _make_pass_actions_and_frames()
    if supplied:  # a caller-supplied column is not reused: add_pausa keeps its own path and its warning
        actions = actions.assign(obso_actual=0.5, obso_peak=0.5, obso_optimal=0.5)
    reused = _run(actions, frames, fitted_xt)
    monkeypatch.setattr(_run_features, "_REUSED_COLUMNS", {})
    plain = _run(actions, frames, fitted_xt)
    pd.testing.assert_frame_equal(reused[0], plain[0])
    assert reused[1:] == plain[1:]
    assert any(w[0] == "IgnoredSurfaceInputsWarning" for w in reused[2]) == supplied
