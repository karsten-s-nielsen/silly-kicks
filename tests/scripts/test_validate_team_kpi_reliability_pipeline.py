"""The moved entry point `validate_team_kpi_reliability` (refit 4.144.0).

Its Wyscout leg on the toy Pappalardo release (two public competitions, staged as a snapshot dataset) gives what its
folder-reading main wrote for the same release files (the golden of `tests/scripts/goldens/`)."""

from __future__ import annotations

import os

import pytest

from scripts._toy_corpora import toy_session
from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H
from tests.scripts._parity import run_serial

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "validate_team_kpi_reliability"


def test_the_pipeline_gives_the_golden(tmp_path):
    e = G.ENTRIES[NAME]
    out = tmp_path / "out"
    with toy_session(e.module, tmp_path / "data") as (data, extra_env):
        run_serial(e.module, tmp_path / "store", data, list(e.new_argv), out, env={**os.environ, **extra_env})
    H.assert_matches_golden(NAME, out, rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)
