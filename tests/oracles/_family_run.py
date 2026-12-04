"""The family-level half of a family oracle (refit spec 5.8b and 9): one family through ``run_tracking_features`` on
the provider fixtures, live and with the reference functions patched back in; the enriched actions and the report
are compared bit for bit. Test-only helper of ``tests/oracles/test_*_oracle.py``.
"""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from scripts.oracles.compare import first_difference
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking._run_features import run_tracking_features
from silly_kicks.xthreat import ExpectedThreat
from tests.tracking._provider_inputs import load_provider_frames, synthesize_actions

PROVIDERS = ("skillcorner", "gradientsports", "sportec")


@functools.cache
def provider_inputs(provider: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The fixture frames with velocities (derived where the provider has none) and 30 actions on them; shots carry
    an ``xg`` column for the families that size by xG."""
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    frames = load_provider_frames(provider)
    if "vx" not in frames.columns or not frames["vx"].notna().any():
        frames = derive_velocities(smooth_frames(frames))
    actions = synthesize_actions(frames, n_actions=30)
    actions["xg"] = np.where(actions["type_id"] == spadlconfig.actiontype_id["shot"], 0.15, np.nan)
    return actions, frames


def fitted_xt() -> ExpectedThreat:
    """A fitted-looking xT that varies on both axes (a y-symmetric grid would hide a y-mirror)."""
    xt = ExpectedThreat(l=16, w=12)
    xt.xT = np.outer(np.linspace(1.0, 2.0, 12), np.linspace(0.01, 0.4, 16))
    return xt


def assert_family_equals_reference_run(
    monkeypatch, inputs: tuple[pd.DataFrame, pd.DataFrame], family: str, patches, *, value_column: str
) -> pd.DataFrame:
    """Run ``family`` on ``inputs`` (actions, frames) live and with ``patches`` (``(target, attribute, reference)``
    triples) applied; assert the two runs equal bit for bit and the family ran in both. Returns the live run; the
    caller asserts non-vacuity over its scenes with :func:`has_value`."""
    actions, frames = inputs
    xt = fitted_xt()
    new, new_report = run_tracking_features(actions, frames, xt=xt, xg_column="xg", families=[family])
    with monkeypatch.context() as m:
        for target, attribute, reference in patches:
            m.setattr(target, attribute, reference)
        old, old_report = run_tracking_features(actions, frames, xt=xt, xg_column="xg", families=[family])
    assert new_report.family_status == {family: "ran"}, new_report.family_status
    assert old_report.family_status == new_report.family_status
    assert first_difference(old, new) is None
    assert value_column in new.columns, (family, value_column)
    return new


def has_value(out: pd.DataFrame, column: str) -> bool:
    """True when ``column`` holds a non-NaN, non-zero value (the run exercised the family)."""
    values = pd.to_numeric(out[column], errors="coerce")
    return bool((values.notna() & (values != 0)).any())
