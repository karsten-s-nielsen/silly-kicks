"""The moved entry point `calibrate_coordination` (refit 4.144.0, group E).

Its pipeline on the toy (a staged TF-58 corpus and a declared D1 derivation.json) gives the D2 calibration and
generated module its main's fourteen layer runs wrote for the same matches (the golden of `tests/scripts/goldens/`):
the projected read of every level member equals main's combined level tables at the toy's scale (spec 6)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "calibrate_coordination"


def test_the_toy_reaches_the_objective_and_the_hypotheses():
    """Spec 6's precondition on the toy: main's calibration (the golden) scores the baseline with a finite reliability
    (the objective's folds are finite) and records every hypothesis."""
    art = json.loads((H.GOLDENS / NAME / "calibration.json").read_text(encoding="utf-8"))
    assert all(np.isfinite(s["incumbent"]["mean"]) for s in art["selections"].values())
    assert set(art["hypotheses"]) == {f"H{i}" for i in range(1, 8)}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return G.toy_run(NAME, tmp_path_factory.mktemp(NAME))


def test_the_pipeline_gives_the_golden(run):
    e = G.ENTRIES[NAME]
    H.assert_matches_golden(NAME, run[2], rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)


def test_the_toy_run_marks_no_level_unscoreable(run):
    """The golden compare ignores ``unscoreable`` (main wrote no such key; owner ruling 57). The toy's own list is
    empty: a level marked here by mistake would leave the golden green."""
    assert json.loads((run[2] / "calibration.json").read_text(encoding="utf-8"))["unscoreable"] == {}


def test_mains_combine_gives_the_runs_artifacts(run):
    """The production oracle's check (spec section 6, last bullet), on the toy run: the last stages again, with main's
    combine in place of the read projection, write the run's own artifacts byte for byte."""
    from scripts.calibrate_coordination import PIPELINE
    from tests.oracles._coordination_production import check_calibration
    from tests.scripts._stage_harness import recorded_context

    store, data, _out = run
    check_calibration(recorded_context(PIPELINE, store, data_root=data))
