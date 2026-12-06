"""ADR-128 W1N1-vs-W2N2 parity for `scripts.train_gk_retention` (refit 4.144.0): the cohort
stage fans out over 2 jobs, and the fit's bundle and metrics are byte-equal to the serial run's. Its six toy units are
small, so they may finish in key order on a fast machine: the non-vacuity check is the fan-out (the scaffold's).
"""

from __future__ import annotations

import pytest

from scripts._toy_corpora import TOY_BUILDERS, TOY_PARAMS
from tests.scripts._parity import artifact, fanned_jobs, outputs, plan, run_fanned, run_serial

MODULE = "scripts.train_gk_retention"


@pytest.mark.slow
def test_w1n1_equals_w2n2(tmp_path):
    data = TOY_BUILDERS[MODULE](tmp_path / "data")
    args = list(TOY_PARAMS[MODULE])
    run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1")
    run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2")
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
    assert {"model.json", "SHA256SUMS", "metrics.json", "MODEL_CARD.md"} <= set(artifact(tmp_path / "o1"))
    gens = {s["name"]: s["generation"] for s in plan(MODULE, tmp_path / "s2", data, args)["stages"]}
    assert fanned_jobs(tmp_path / "s2", gens["cohort"]) == 2  # non-vacuity: the cohort really fanned out
