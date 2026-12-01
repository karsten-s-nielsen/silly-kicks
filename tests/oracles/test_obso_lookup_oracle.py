"""Oracle of the OBSO family's pass-window precompute (refit spec 5.8b and 9): ``_precompute_obso_lookup`` without one
``groupby.get_group`` per window frame equals the reference on the SkillCorner, Gradient Sports and Sportec fixtures,
bit for bit: the same window frames (rows, index, dtypes) and event frame reach ``compute_pass_obso``, the lookups are
equal, and the family's ``run_tracking_features`` output equals the reference run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.tracking import _obso, features
from silly_kicks.tracking.pitch_control import PitchControlCache
from tests.oracles._family_run import (
    PROVIDERS,
    assert_family_equals_reference_run,
    fitted_xt,
    has_value,
    provider_inputs,
)
from tests.oracles._reference.obso_lookup import precompute_obso_lookup_reference


def _epv():
    from silly_kicks.xthreat import physical_grid

    return physical_grid(fitted_xt(), np.linspace(0.0, 105.0, 50), np.linspace(0.0, 68.0, 32))


def _windows(fn, monkeypatch, actions, frames, **kw):
    """Run ``fn`` with ``compute_pass_obso`` spied: returns the lookup and every (window, event index) it received."""
    seen = []
    real = _obso.compute_pass_obso

    def spy(window, *args, **kwargs):
        seen.append(([w.copy() for w in window], kwargs["event_frame_idx"]))
        return real(window, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(_obso, "compute_pass_obso", spy)
        lookup = fn(actions, frames, epv_grid=_epv(), pitch_control_cache=PitchControlCache(), **kw)
    return lookup, seen


def _same_lookup(a: dict, b: dict) -> bool:
    if list(a) != list(b):
        return False
    for k in a:
        if list(a[k]) != list(b[k]):
            return False
        for name in a[k]:
            x, y = a[k][name], b[k][name]
            if not (x == y or (math.isnan(x) and math.isnan(y))) or type(x) is not type(y):
                return False
    return True


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(("pre", "post"), [(3.0, 1.0), (0.5, 0.25)])
def test_the_lookup_and_its_windows_equal_the_reference(provider, pre, post, monkeypatch):
    actions, frames = provider_inputs(provider)
    kw = dict(pre_seconds=pre, post_seconds=post)
    old, old_windows = _windows(precompute_obso_lookup_reference, monkeypatch, actions, frames, **kw)
    new, new_windows = _windows(features._precompute_obso_lookup, monkeypatch, actions, frames, **kw)
    assert _same_lookup(old, new)
    assert len(old_windows) == len(new_windows) > 0  # non-vacuous: passes reached compute_pass_obso
    for (old_w, old_idx), (new_w, new_idx) in zip(old_windows, new_windows, strict=True):
        assert old_idx == new_idx
        assert len(old_w) == len(new_w)
        for a, b in zip(old_w, new_w, strict=True):
            assert first_difference(a, b) is None


def test_the_precompute_calls_no_get_group(monkeypatch):
    actions, frames = provider_inputs("skillcorner")

    def refuse(self, *a, **k):
        raise AssertionError("_precompute_obso_lookup called get_group per window frame")

    from pandas.core.groupby import DataFrameGroupBy

    monkeypatch.setattr(DataFrameGroupBy, "get_group", refuse)
    assert features._precompute_obso_lookup(actions, frames, epv_grid=_epv())


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_obso_family_equals_the_reference_run(provider, monkeypatch):
    out = assert_family_equals_reference_run(
        monkeypatch,
        provider_inputs(provider),
        "add_obso",
        [(features, "_precompute_obso_lookup", precompute_obso_lookup_reference)],
        value_column="obso_actual",
    )
    assert has_value(out, "obso_actual")


def test_the_oracle_has_teeth():
    actions, frames = provider_inputs("skillcorner")
    old = precompute_obso_lookup_reference(actions, frames, epv_grid=_epv())
    new = features._precompute_obso_lookup(actions, frames, epv_grid=_epv())
    key = next(iter(new))
    new[key] = {**new[key], "peak_obso": float(np.nextafter(new[key]["peak_obso"], np.inf))}
    assert not _same_lookup(old, new)
