"""The joint pass of `calibrate_coordination` (refit 4.144.0, group E; owner ruling 47).

On the toy whose OAT moves TWO parameters (every ``vc_epsilon`` x 20: ``butterworth_cutoff_hz`` and
``welch_segment_s`` move), the joint pass runs. Its pipeline gives the calibration and generated module main's layer
runs wrote for the same matches (the golden of `tests/scripts/goldens/calibrate_coordination_joint`): the joint point,
its confirmation and the hypotheses on the joint member. The golden does not see every row of the joint member
(calibration.json records the confirmation's verdict, not its score);
`test_calibrate_coordination.test_the_joint_unit_applies_every_move_of_the_joint_point` pins how the unit is built."""

from __future__ import annotations

import json

import pytest

from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "calibrate_coordination_joint"


def test_the_toy_moves_two_parameters_so_the_joint_pass_runs():
    """The fixture's precondition (ADR-056): main's calibration (the golden) moves two parameters, one of them a
    preparation parameter, so the joint pass and its own preparation pass run."""
    from scripts.calibrate_coordination import PREPARATION_PARAMS, needs_joint_pass

    art = json.loads((H.GOLDENS / NAME / "calibration.json").read_text(encoding="utf-8"))
    moved = sorted(p for p, s in art["selections"].items() if s["moved"])
    assert needs_joint_pass(art["joint_point"]) and set(moved) & set(PREPARATION_PARAMS), moved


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
