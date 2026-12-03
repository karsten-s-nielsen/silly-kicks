"""The moved entry point `build_sb360_coverage` (refit 4.144.0).

Its pipeline on the toy open data (served by the toy server) gives the rows its current main wrote on the same data
(its shards, concatenated in key order: the golden of `tests/scripts/goldens/`)."""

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

NAME = "build_sb360_coverage"


def test_the_pipeline_gives_the_golden(tmp_path):
    # the open-data pin needs statsbombpy (the hfjobs group: CI goldens job, HF). The skip is in the body, so every
    # environment collects this node (tests/test_ci_golden_job_wired.py::test_no_golden_module_skips_at_import).
    pytest.importorskip("statsbombpy")
    e = G.ENTRIES[NAME]
    out = tmp_path / "out"
    with toy_session(e.module, tmp_path / "data") as (data, extra_env):
        run_serial(e.module, tmp_path / "store", data, list(e.new_argv), out, env={**os.environ, **extra_env})
    H.assert_matches_golden(NAME, out, rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)
