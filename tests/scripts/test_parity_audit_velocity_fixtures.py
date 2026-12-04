"""ADR-128 W1N1-vs-W2N2 parity for `audit_velocity_fixtures`
(refit 4.144.0: the HF move; toy = its TOY_BUILDERS test tree, named by `--tests-root`)."""

from __future__ import annotations

import pytest

from scripts._toy_corpora import toy_session
from tests.scripts._parity import artifact, outputs, run_fanned, run_serial

MODULE = "scripts.audit_velocity_fixtures"


@pytest.mark.slow  # two pipeline runs in subprocesses
def test_w1n1_equals_w2n2(tmp_path):
    with toy_session(MODULE, tmp_path / "data") as (data, _env):
        args = ["--tests-root", str(data / "audit_tree" / "tests")]
        run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1")
        run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2")
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
