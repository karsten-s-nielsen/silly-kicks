"""ADR-128 W1N1-vs-W2N2 parity for `validate_shot_goalmouth_sb`
(refit 4.144.0: the HF move; toy = its TOY_BUILDERS tree)."""

from __future__ import annotations

import pytest

pytest.importorskip("statsbombpy")  # the sb_matches stage reads the open data through it (the `hfjobs` group only)

from scripts._toy_corpora import TOY_BUILDERS, TOY_PARAMS
from tests.scripts._parity import artifact, outputs, run_fanned, run_serial

MODULE = "scripts.validate_shot_goalmouth_sb"
ARGS = list(TOY_PARAMS[MODULE])


@pytest.mark.slow  # two pipeline runs in subprocesses
def test_w1n1_equals_w2n2(tmp_path):
    data = TOY_BUILDERS[MODULE](tmp_path / "data")
    run_serial(MODULE, tmp_path / "s1", data, ARGS, tmp_path / "o1")
    run_fanned(MODULE, tmp_path / "s2", data, ARGS, tmp_path / "o2")
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
