"""The moved entry point `validate_team_coordination` (refit 4.144.0).

Its pipeline on the toy (a staged TF-58 corpus and a D1 derivation.json declared as a campaign input) gives the D3
report its main's four passes wrote for the same matches and file (the golden of `tests/scripts/goldens/`)."""

from __future__ import annotations

import pytest

from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "validate_team_coordination"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return G.toy_run(NAME, tmp_path_factory.mktemp(NAME))


def test_the_pipeline_gives_the_golden(run):
    e = G.ENTRIES[NAME]
    H.assert_matches_golden(NAME, run[2], rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)


def test_mains_combine_gives_the_runs_artifacts(run):
    """The production oracle's check (spec section 6, last bullet), on the toy run: the last stages again, with main's
    combine in place of the read projection, write the run's own artifacts byte for byte."""
    from scripts.validate_team_coordination import PIPELINE
    from tests.oracles._coordination_production import check_report
    from tests.scripts._stage_harness import recorded_context

    store, data, _out = run
    check_report(recorded_context(PIPELINE, store, data_root=data))
