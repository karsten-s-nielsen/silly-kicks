"""Group E's production-scale oracle on the full-corpus stores (refit 4.144.0, owner ruling 55; spec
docs/superpowers/specs/2026-11-23-group-e-map-side-projection-design.md section 6, last bullet, and section 7).

    SILLY_KICKS_GROUP_E_RUNS     a folder with ``<pipeline>/store`` for each group E pipeline, each ONE finished run
    SILLY_KICKS_STAGED_DATA_ROOT the data root that holds the staged corpus those runs read

Each test runs the last stages of one pipeline again with main's combine in place of the read projection
(`_coordination_production`) and compares every artifact with the stored one byte for byte. Main's combine needs up to
95 GB (measured: the D2 and D3 checks): run one test at a time, on the DGX. CI skips this module; the same checks run
there on the toy runs of the pipeline golden tests."""

from __future__ import annotations

import os
import pathlib

import pytest

import scripts.calibrate_coordination as d2
import scripts.derive_coordination_params as d1
import scripts.validate_coordination_numerics as dn
import scripts.validate_team_coordination as d3
from tests.oracles import _coordination_production as production
from tests.scripts._stage_harness import recorded_context

pytestmark = pytest.mark.e2e


def _run(pipeline):
    runs, data = os.environ.get("SILLY_KICKS_GROUP_E_RUNS"), os.environ.get("SILLY_KICKS_STAGED_DATA_ROOT")
    if not (runs and data):
        pytest.skip("SILLY_KICKS_GROUP_E_RUNS and SILLY_KICKS_STAGED_DATA_ROOT not set (the full-corpus runs: the DGX)")
    return recorded_context(pipeline, pathlib.Path(runs) / pipeline.name / "store", data_root=pathlib.Path(data))


def test_mains_reducers_give_the_full_corpus_derivation():
    production.check_derivation(_run(d1.PIPELINE))


def test_mains_combine_gives_the_full_corpus_calibration():
    production.check_calibration(_run(d2.PIPELINE))


def test_mains_combine_gives_the_full_corpus_report():
    production.check_report(_run(d3.PIPELINE))


def test_mains_combine_gives_the_full_corpus_numerics_verdict():
    production.check_numerics(_run(dn.PIPELINE))
