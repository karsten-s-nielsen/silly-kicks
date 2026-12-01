"""TF-71 gate 11: both causal harnesses emit a JSON-safe sensitivity block (no corpus; synthetic)."""

from __future__ import annotations

import json
from importlib import import_module

import numpy as np
import pytest


def _binary_fixture(seed=0, n=400):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    Z = (rng.uniform(size=n) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    Y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.3 * Z + X[:, 0])))).astype(float)
    return Z, X, Y


@pytest.mark.parametrize("driver", ["validate_xcross_causal", "validate_xshot_causal"])
def test_a_degenerate_bootstrap_is_the_blocks_status(driver):
    """Owner ruling 78: with 2 treated rows of 142 (the xShot toy on the idsse half) a seeded resample holds no treated
    row; the block reports the library's named refusal as its status, with the counts, and the harness runs on."""
    rng = np.random.default_rng(0)
    Z = np.zeros(142, dtype=int)
    Z[:2] = 1
    X, Y = rng.normal(size=(142, 2)), (rng.uniform(size=142) < 0.1).astype(float)
    blk = import_module(driver)._sensitivity_block(Z, X, Y, seed=0, gammas=(0.0, 0.5), n_boot=50)
    json.dumps(blk)
    assert blk["status"] == "degenerate_bootstrap" and blk["missing"] == "treated"
    assert (blk["n_treated"], blk["n_control"], blk["n_boot"]) == (2, 140, 50) and 0 <= blk["resample"] < 50
    assert "2 treated / 140 control" in blk["reason"]


@pytest.mark.parametrize("driver", ["validate_xcross_causal", "validate_xshot_causal"])
def test_a_treated_arm_without_an_event_shows_the_e_value_note(driver):
    """Owner ruling 84: no treated Y = 1 -- the block keeps the MSM band, its E-value fields are null, and its
    `e_value_note` says why (it raised ZeroDivisionError)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    Z = (rng.uniform(size=200) < 0.5).astype(int)
    Y = ((rng.uniform(size=200) < 0.3) & (Z == 0)).astype(float)
    blk = import_module(driver)._sensitivity_block(Z, X, Y, seed=0, gammas=(0.0, 0.5), n_boot=20)
    json.dumps(blk)
    assert blk["e_value_point"] is None and blk["msm_lo"] and "gamma_star" in blk
    assert "no treated row has Y = 1" in blk["e_value_note"]


@pytest.mark.parametrize("driver", ["validate_xcross_causal", "validate_xshot_causal"])
def test_a_control_arm_without_an_event_writes_no_nan(driver):
    """Owner ruling 85: no control Y = 1 -- the block wrote a bare NaN token for the E-value into metrics.json (not
    JSON); now its E-value fields are null, its `e_value_note` says why, and a strict dump passes."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    Z = (rng.uniform(size=200) < 0.5).astype(int)
    Y = ((rng.uniform(size=200) < 0.3) & (Z == 1)).astype(float)
    blk = import_module(driver)._sensitivity_block(Z, X, Y, seed=0, gammas=(0.0, 0.5), n_boot=20)
    json.dumps(blk, allow_nan=False)
    assert blk["e_value_point"] is None and blk["msm_lo"] and "gamma_star" in blk
    assert "no control row has Y = 1" in blk["e_value_note"]


@pytest.mark.parametrize("driver", ["validate_xcross_causal", "validate_xshot_causal"])
def test_an_infinite_risk_ratio_limit_is_written_as_text(driver):
    """Owner ruling 86: with one control event, more than 2.5 % of the resamples hold none, so the upper `rr_ci` limit
    is +inf; the block writes it as "inf" (like `gamma_star`), never a bare Infinity token."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    Z = (rng.uniform(size=200) < 0.5).astype(int)
    Y = ((rng.uniform(size=200) < 0.3) & (Z == 1)).astype(float)
    Y[np.flatnonzero(Z == 0)[0]] = 1.0
    blk = import_module(driver)._sensitivity_block(Z, X, Y, seed=0, gammas=(0.0, 0.5), n_boot=100)
    json.dumps(blk, allow_nan=False)
    assert blk["rr_ci"][1] == "inf" and isinstance(blk["rr_ci"][0], float)


@pytest.mark.parametrize("driver", ["validate_xcross_causal", "validate_xshot_causal"])
def test_an_infinite_e_value_limit_is_written_as_text(driver):
    """Owner ruling 87: with few resamples (n_boot 5, seed 1, one control event) both `rr_ci` limits are +inf, so the
    E-value confidence limit is +inf too; the block writes it as "inf" for every `n_boot`, never a bare Infinity."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    Z = (rng.uniform(size=200) < 0.5).astype(int)
    Y = ((rng.uniform(size=200) < 0.3) & (Z == 1)).astype(float)
    Y[np.flatnonzero(Z == 0)[0]] = 1.0
    blk = import_module(driver)._sensitivity_block(Z, X, Y, seed=1, gammas=(0.0, 0.5), n_boot=5)
    json.dumps(blk, allow_nan=False)
    assert blk["e_value_ci"] == "inf" and blk["rr_ci"][0] == "inf"


@pytest.mark.parametrize("driver", ["validate_xcross_causal", "validate_xshot_causal"])
def test_a_zero_risk_ratio_limit_is_written_as_text(driver):
    """Owner ruling 88: one treated event and 5 resamples (seed 19) give rr_ci (0, 0), which raised ZeroDivisionError;
    the E-value limit is now +inf, and the block writes it as "inf" (ruling 87)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    Z = (rng.uniform(size=200) < 0.5).astype(int)
    Y = ((rng.uniform(size=200) < 0.3) & (Z == 0)).astype(float)
    Y[np.flatnonzero(Z == 1)[0]] = 1.0
    blk = import_module(driver)._sensitivity_block(Z, X, Y, seed=19, gammas=(0.0, 0.5), n_boot=5)
    json.dumps(blk, allow_nan=False)
    assert blk["e_value_ci"] == "inf" and list(blk["rr_ci"]) == [0.0, 0.0]


@pytest.mark.parametrize("driver", ["validate_xcross_causal", "validate_xshot_causal"])
def test_sensitivity_block_is_json_safe(driver):
    Z, X, Y = _binary_fixture()
    blk = import_module(driver)._sensitivity_block(Z, X, Y, seed=0, gammas=(0.0, 0.5), n_boot=20)
    json.dumps(blk)  # must not raise (gamma_star inf -> "inf"; tuples -> arrays)
    assert {"ipw_att", "gamma_star", "msm_go", "agreement_gap", "caveat"} <= set(blk)
    assert blk["e_value_note"] is None  # owner ruling 84: set only when the E-value is not estimable
