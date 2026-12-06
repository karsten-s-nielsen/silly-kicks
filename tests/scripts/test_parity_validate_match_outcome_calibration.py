"""ADR-128 W1N1-vs-W2N2 parity for `validate_match_outcome_calibration`
(refit 4.144.0: the HF move; toy = the toy open data, served by the toy server)."""

from __future__ import annotations

import os

import pytest

from scripts._toy_corpora import TOY_PARAMS, toy_session
from tests.scripts._parity import artifact, outputs, run_fanned, run_serial

pytest.importorskip("statsbombpy")  # the open-data pin needs it (the hfjobs group: CI goldens job, HF)
MODULE = "scripts.validate_match_outcome_calibration"
ARGS = list(TOY_PARAMS[MODULE])


@pytest.mark.slow  # two pipeline runs in subprocesses
def test_w1n1_equals_w2n2(tmp_path):
    with toy_session(MODULE, tmp_path / "data") as (data, extra_env):
        env = {**os.environ, **extra_env}
        run_serial(MODULE, tmp_path / "s1", data, ARGS, tmp_path / "o1", env=env)
        run_fanned(MODULE, tmp_path / "s2", data, ARGS, tmp_path / "o2", env=env)
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
